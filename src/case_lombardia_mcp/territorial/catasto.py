"""Official Italian Cadastre service: AdE INSPIRE WMS 1.3.0 + RL CatastoRL enrichment."""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlencode

from bs4 import BeautifulSoup

from case_lombardia_mcp.db import Database
from case_lombardia_mcp.geo_math import (
    point_in_ring,
    utm32n_to_wgs84,
    validate_lombardia_coords,
    wgs84_to_utm32n,
)
from case_lombardia_mcp.http_client import HttpClient, RedactedHttpError
from case_lombardia_mcp.lombardia import (
    ATTRIBUTIONS,
    OMI_PROVINCE_BBOXES,
    normalize_province_code,
)
from case_lombardia_mcp.models import CadastreInfo
from case_lombardia_mcp.shared_utils import fold_italian, parse_finite_float

logger = logging.getLogger(__name__)

ADE_WMS_URL = "https://wms.cartografia.agenziaentrate.gov.it/inspire/wms/ows01.php"
RL_CATASTO_BASE_URL = (
    "https://www.cartografia.servizirl.it/arcgis/rest/services/catasto/catastoRL/MapServer"
)
RL_GEOMETRY_UPDATED_AT = "2021-06-30"
CATASTO_CACHE_TTL_S = 30 * 86400

# Match both official 11-char refs (A794A001200.45, F205_038900.97) and 12-char variants (G388A_001200.45)
NATIONAL_REF_RE = re.compile(r"^([A-Z]\d{3})([A-Z_])_?(\d{4})(\w{2})\.(.+)$")
ZONING_REF_RE = re.compile(r"^([A-Z]\d{3})([A-Z_])_?(\d{4})(\w{2})$")
_INSPIRE_PLA_RE = re.compile(r"IT\.AGE\.PLA\.([A-Z]\d{3}[A-Z_]_?\d{4}\w{2}\.[^\s<\"']+)")
_INSPIRE_MAP_RE = re.compile(r"IT\.AGE\.MAP\.([A-Z]\d{3}[A-Z_]_?\d{4}\w{2})")

ROAD_OFFSETS: tuple[tuple[float, float], ...] = (
    (0.00005, 0.0),
    (-0.00005, 0.0),
    (0.0, 0.00005),
    (0.0, -0.00005),
)


def _norm_sezione(value: Any) -> str:
    """Normalize cadastral sezione ('_' and None/empty map to '')."""
    if value is None:
        return ""
    s = str(value).strip().upper()
    return "" if s in ("", "_", "-") else s


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            return None
        return int(value)
    s = str(value).strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        try:
            f = float(s)
        except ValueError:
            return None
        if not math.isfinite(f) or not f.is_integer():
            return None
        return int(f)


def _norm_particella(raw: Any) -> str:
    """Normalize cadastral particella (strip integral '.0' and leading zeros on numeric IDs)."""
    if raw is None or isinstance(raw, bool):
        return ""
    if isinstance(raw, float):
        if not math.isfinite(raw):
            return ""
        s = str(int(raw)) if raw.is_integer() else str(raw).strip().upper()
    else:
        s = str(raw).strip().upper()
        if re.fullmatch(r"\d+\.0+", s):
            s = s.split(".", 1)[0]
    if not s:
        return ""
    if s.isascii() and s.isdigit():
        return s.lstrip("0") or "0"
    return s


def build_getmap_url(
    lat: float,
    lon: float,
    *,
    delta: float = 0.001,
    width: int = 512,
    height: int = 512,
) -> str:
    """Build a ready-to-use AdE INSPIRE WMS 1.3.0 GetMap PNG URL (EPSG:6706, lat,lon BBOX)."""
    bbox = f"{lat - delta:.6f},{lon - delta:.6f},{lat + delta:.6f},{lon + delta:.6f}"
    params = {
        "SERVICE": "WMS",
        "VERSION": "1.3.0",
        "REQUEST": "GetMap",
        "LAYERS": "CP.CadastralParcel,fabbricati,codice_plla",
        "STYLES": ",,",
        "CRS": "EPSG:6706",
        "BBOX": bbox,
        "WIDTH": str(width),
        "HEIGHT": str(height),
        "FORMAT": "image/png",
        "TRANSPARENT": "TRUE",
    }
    return f"{ADE_WMS_URL}?{urlencode(params, safe=':,')}"


_GENERIC_KV_HEADER_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("campo", "valore"),
        ("attributo", "valore"),
        ("proprieta", "valore"),
        ("nome", "valore"),
        ("chiave", "valore"),
        ("attribute", "value"),
        ("field", "value"),
        ("key", "value"),
        ("name", "value"),
        ("property", "value"),
    }
)


def _extract_kv_pairs_from_html(soup: BeautifulSoup) -> list[tuple[str, str]]:
    """Extract (key, value) pairs from MapServer HTML tables (vertical KV or horizontal header)."""
    pairs: list[tuple[str, str]] = []
    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        if not rows:
            continue
        # Enter horizontal-header branch ONLY when data rows contain no <th> key cells
        # and first row is not a generic 2-column KV header (e.g., Campo/Valore, Attribute/Value).
        first_ths = rows[0].find_all("th")
        first_tds = rows[0].find_all("td")
        headers = [th.get_text(" ", strip=True) for th in first_ths]
        is_generic_kv_header = (
            len(headers) == 2
            and (fold_italian(headers[0]), fold_italian(headers[1])) in _GENERIC_KV_HEADER_PAIRS
        )
        data_rows_have_th = any(row.find("th") is not None for row in rows[1:])
        if (
            len(first_ths) >= 2
            and not first_tds
            and len(rows) >= 2
            and not data_rows_have_th
            and not is_generic_kv_header
        ):
            for row in rows[1:]:
                cell_texts = [c.get_text(" ", strip=True) for c in row.find_all(["td", "th"])]
                for hdr, val in zip(headers, cell_texts, strict=False):
                    if hdr and val:
                        pairs.append((hdr, val))
            continue

        vertical_rows = rows[1:] if (is_generic_kv_header and not first_tds) else rows
        for row in vertical_rows:
            cell_tags = row.find_all(["th", "td"])
            if len(cell_tags) >= 2:
                key = cell_tags[0].get_text(" ", strip=True)
                val = cell_tags[1].get_text(" ", strip=True)
                if key and val:
                    pairs.append((key, val))
    return pairs


def parse_ade_getfeatureinfo_html(html: str) -> dict[str, Any]:
    """Parse AdE INSPIRE WMS 1.3.0 GetFeatureInfo text/html payload into structured fields."""
    result: dict[str, Any] = {
        "has_parcel": False,
        "has_zoning": False,
        "service_exception": False,
        "error_message": None,
        "codice_belfiore": None,
        "sezione": None,
        "foglio": None,
        "allegato_sviluppo": None,
        "particella": None,
        "national_cadastral_ref": None,
        "national_cadastral_zoning_ref": None,
        "inspire_local_id": None,
    }
    if not html or not html.strip():
        return result

    html_lower = html.lower()
    if "serviceexception" in html_lower or "exceptionreport" in html_lower:
        result["service_exception"] = True
        soup_err = BeautifulSoup(html, "html.parser")
        exc_el = (
            soup_err.find("serviceexception")
            or soup_err.find("ows:exceptiontext")
            or soup_err.find("exceptiontext")
            or soup_err.find("ows:exception")
            or soup_err.find("exception")
        )
        msg = exc_el.get_text(" ", strip=True) if exc_el else ""
        result["error_message"] = msg or "WMS ServiceException"
        return result

    soup = BeautifulSoup(html, "html.parser")
    kv_pairs = _extract_kv_pairs_from_html(soup)

    parcel_ref: str | None = None
    zoning_ref: str | None = None
    parcel_local_id: str | None = None
    zoning_local_id: str | None = None

    for raw_k, raw_v in kv_pairs:
        k = raw_k.strip().lower().replace("_", " ")
        v = raw_v.strip()
        if not v:
            continue
        k_compact = k.replace(" ", "")
        if "nationalcadastralreference" in k_compact and "zoning" not in k:
            if parcel_ref is None and NATIONAL_REF_RE.match(v):
                parcel_ref = v
            elif zoning_ref is None and ZONING_REF_RE.match(v):
                zoning_ref = v
        elif "nationalcadastralzoningreference" in k_compact:
            if zoning_ref is None and ZONING_REF_RE.match(v):
                zoning_ref = v
        elif "localid" in k_compact:
            if parcel_local_id is None and v.startswith("IT.AGE.PLA."):
                parcel_local_id = v
            elif zoning_local_id is None and v.startswith("IT.AGE.MAP."):
                zoning_local_id = v

    # Regex fallback across full document text in case AdE template markup changes
    full_text = soup.get_text(" ", strip=True)
    if not parcel_local_id:
        m_pla = _INSPIRE_PLA_RE.search(full_text)
        if m_pla:
            parcel_local_id = f"IT.AGE.PLA.{m_pla.group(1)}"
            if not parcel_ref and NATIONAL_REF_RE.match(m_pla.group(1)):
                parcel_ref = m_pla.group(1)
    if not parcel_ref and parcel_local_id and parcel_local_id.startswith("IT.AGE.PLA."):
        cand = parcel_local_id[len("IT.AGE.PLA.") :]
        if NATIONAL_REF_RE.match(cand):
            parcel_ref = cand

    if not zoning_local_id:
        m_map = _INSPIRE_MAP_RE.search(full_text)
        if m_map:
            zoning_local_id = f"IT.AGE.MAP.{m_map.group(1)}"
            if not zoning_ref and ZONING_REF_RE.match(m_map.group(1)):
                zoning_ref = m_map.group(1)
    if not zoning_ref and zoning_local_id and zoning_local_id.startswith("IT.AGE.MAP."):
        cand = zoning_local_id[len("IT.AGE.MAP.") :]
        if ZONING_REF_RE.match(cand):
            zoning_ref = cand

    if parcel_ref:
        m = NATIONAL_REF_RE.match(parcel_ref)
        if m:
            sez = _norm_sezione(m.group(2))
            result.update(
                {
                    "has_parcel": True,
                    "has_zoning": bool(zoning_ref or zoning_local_id),
                    "codice_belfiore": m.group(1),
                    "sezione": sez or None,
                    "foglio": int(m.group(3)),
                    "allegato_sviluppo": m.group(4),
                    "particella": m.group(5).strip(),
                    "national_cadastral_ref": parcel_ref,
                    "national_cadastral_zoning_ref": zoning_ref,
                    "inspire_local_id": parcel_local_id or f"IT.AGE.PLA.{parcel_ref}",
                }
            )
            return result

    if zoning_ref:
        mz = ZONING_REF_RE.match(zoning_ref)
        if mz:
            sez = _norm_sezione(mz.group(2))
            result.update(
                {
                    "has_parcel": False,
                    "has_zoning": True,
                    "codice_belfiore": mz.group(1),
                    "sezione": sez or None,
                    "foglio": int(mz.group(3)),
                    "allegato_sviluppo": mz.group(4),
                    "national_cadastral_zoning_ref": zoning_ref,
                    "inspire_local_id": zoning_local_id or f"IT.AGE.MAP.{zoning_ref}",
                }
            )
    return result


def _choose_rl_layers(lat: float, lon: float, provincia: str | None) -> tuple[int, int]:
    """Select primary and fallback RL catastoRL layer IDs (16 standard, 17 for PV/SO)."""
    norm_prov = normalize_province_code(provincia)
    if norm_prov in ("PV", "SO"):
        return (17, 16)

    in_pv_so = False
    in_other = False
    for prov, (min_lat, min_lon, max_lat, max_lon) in OMI_PROVINCE_BBOXES.items():
        if min_lat <= lat <= max_lat and min_lon <= lon <= max_lon:
            if prov in ("PV", "SO"):
                in_pv_so = True
            else:
                in_other = True
    if in_pv_so and not in_other:
        return (17, 16)
    return (16, 17)


def _sanitize_ring(raw_ring: Any) -> list[list[float]] | None:
    """Sanitize ring vertices to finite [lon, lat] floats and enforce GeoJSON ring closure."""
    if not isinstance(raw_ring, list):
        return None
    pts: list[list[float]] = []
    for pt in raw_ring:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            continue
        x_raw, y_raw = pt[0], pt[1]
        if isinstance(x_raw, bool) or isinstance(y_raw, bool):
            continue
        try:
            x, y = float(x_raw), float(y_raw)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        pts.append([x, y])
    if len(pts) < 3:
        return None
    if pts[0] != pts[-1]:
        pts.append([pts[0][0], pts[0][1]])
    if len(pts) < 4:
        return None
    return pts


def _ring_signed_area(ring: list[Any]) -> float:
    """Shoelace signed area in WGS84 (lon, lat): < 0 is CW (ArcGIS exterior / GeoJSON hole), > 0 is CCW.

    Shifts vertices relative to the first valid vertex to avoid float64 cancellation on
    Lombardia WGS84 coordinates.
    """
    pts: list[tuple[float, float]] = []
    for p in ring:
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            continue
        x_raw, y_raw = p[0], p[1]
        if isinstance(x_raw, bool) or isinstance(y_raw, bool):
            continue
        try:
            x, y = float(x_raw), float(y_raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            pts.append((x, y))
    n = len(pts)
    if n < 3:
        return 0.0
    x0, y0 = pts[0]
    area2 = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area2 += (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    return 0.5 * area2


def _ensure_ccw(ring: list[list[float]], signed_area: float) -> list[list[float]]:
    """Return ring oriented counter-clockwise (RFC 7946 §3.1.6 exterior, signed area > 0)."""
    return list(reversed(ring)) if signed_area < 0 else list(ring)


def _ensure_cw(ring: list[list[float]], signed_area: float) -> list[list[float]]:
    """Return ring oriented clockwise (RFC 7946 §3.1.6 hole, signed area < 0)."""
    return list(reversed(ring)) if signed_area > 0 else list(ring)


def _ring_interior_point(ring: list[list[float]]) -> tuple[float, float] | None:
    """Return a (lon, lat) point inside `ring` (area centroid if inside, else convex-ear centroid)."""
    verts = ring[:-1] if len(ring) >= 2 and ring[0] == ring[-1] else ring
    n = len(verts)
    if n < 3:
        return None
    x0, y0 = verts[0][0], verts[0][1]
    area2 = 0.0
    cx_num = 0.0
    cy_num = 0.0
    for i in range(n):
        dx1, dy1 = verts[i][0] - x0, verts[i][1] - y0
        dx2, dy2 = verts[(i + 1) % n][0] - x0, verts[(i + 1) % n][1] - y0
        cross = dx1 * dy2 - dx2 * dy1
        area2 += cross
        cx_num += (dx1 + dx2) * cross
        cy_num += (dy1 + dy2) * cross
    if abs(area2) > 1e-15:
        cx = x0 + cx_num / (3.0 * area2)
        cy = y0 + cy_num / (3.0 * area2)
        if point_in_ring(cy, cx, ring):
            return (cx, cy)
    # Fallback for concave rings whose centroid lies outside the ring itself
    for i in range(n):
        p_prev = verts[(i - 1) % n]
        p_curr = verts[i]
        p_next = verts[(i + 1) % n]
        cross = (p_curr[0] - p_prev[0]) * (p_next[1] - p_prev[1]) - (
            p_curr[1] - p_prev[1]
        ) * (p_next[0] - p_prev[0])
        if cross * area2 > 0:
            tx = (p_prev[0] + p_curr[0] + p_next[0]) / 3.0
            ty = (p_prev[1] + p_curr[1] + p_next[1]) / 3.0
            if point_in_ring(ty, tx, ring):
                return (tx, ty)
    return None


def _ring_contained_in(
    inner: list[list[float]],
    inner_abs_area: float,
    outer: list[list[float]],
    outer_abs_area: float,
) -> bool:
    """Return True iff `inner` is strictly smaller than and contained in/on `outer`."""
    if inner_abs_area >= outer_abs_area:
        return False
    verts = inner[:-1] if len(inner) >= 2 and inner[0] == inner[-1] else inner
    for lon, lat in verts:
        if not point_in_ring(lat, lon, outer):
            return False
    n = len(verts)
    for i in range(n):
        lon1, lat1 = verts[i]
        lon2, lat2 = verts[(i + 1) % n]
        if not point_in_ring((lat1 + lat2) * 0.5, (lon1 + lon2) * 0.5, outer):
            return False
    interior = _ring_interior_point(inner)
    return not (interior is not None and not point_in_ring(interior[1], interior[0], outer))


def _arcgis_rings_to_geojson(geometry: dict[str, Any] | None) -> dict[str, Any] | None:
    """Convert ArcGIS JSON rings into RFC 7946 §3.1.6 GeoJSON Polygon or MultiPolygon.

    In ArcGIS REST JSON, clockwise rings (signed area < 0) are exterior rings and
    counter-clockwise rings (signed area > 0) are interior holes. Output rings are
    normalized to RFC 7946 §3.1.6 (CCW exterior = positive area, CW hole = negative area).
    """
    if not geometry or not isinstance(geometry, dict):
        return None
    rings = geometry.get("rings")
    if not rings or not isinstance(rings, list):
        return None

    valid_rings: list[tuple[list[list[float]], float]] = []
    for r in rings:
        sanitized = _sanitize_ring(r)
        if sanitized is None:
            continue
        area = _ring_signed_area(sanitized)
        if abs(area) <= 1e-15:
            continue
        valid_rings.append((sanitized, area))

    if not valid_rings:
        return None
    if len(valid_rings) == 1:
        ring0, area0 = valid_rings[0]
        return {"type": "Polygon", "coordinates": [_ensure_ccw(ring0, area0)]}

    exteriors: list[tuple[list[list[float]], float]] = []
    holes: list[tuple[list[list[float]], float]] = []
    for ring, area in valid_rings:
        if area < 0:
            exteriors.append((ring, area))
        else:
            holes.append((ring, area))

    if not exteriors:
        # All rings are CCW (non-ArcGIS orientation): resolve exteriors vs holes via even-odd containment.
        n_rings = len(valid_rings)
        abs_areas = [abs(a) for _, a in valid_rings]
        depths = [0] * n_rings
        for i in range(n_rings):
            ri, ai = valid_rings[i][0], abs_areas[i]
            for j in range(n_rings):
                if i == j:
                    continue
                if _ring_contained_in(ri, ai, valid_rings[j][0], abs_areas[j]):
                    depths[i] += 1
        ext_entries = [
            (valid_rings[i][0], valid_rings[i][1], abs_areas[i])
            for i in range(n_rings)
            if depths[i] % 2 == 0
        ]
        hole_entries = [
            (valid_rings[i][0], valid_rings[i][1], abs_areas[i])
            for i in range(n_rings)
            if depths[i] % 2 == 1
        ]
        ext_entries.sort(key=lambda item: item[2])
        polygons: list[list[list[list[float]]]] = [
            [_ensure_ccw(ext, ext_area)] for ext, ext_area, _ in ext_entries
        ]
        for h_ring, h_area, h_abs in hole_entries:
            for idx, (ext, _, ext_abs) in enumerate(ext_entries):
                if _ring_contained_in(h_ring, h_abs, ext, ext_abs):
                    polygons[idx].append(_ensure_cw(h_ring, h_area))
                    break
        if not polygons:
            return None
        if len(polygons) == 1:
            return {"type": "Polygon", "coordinates": polygons[0]}
        return {"type": "MultiPolygon", "coordinates": polygons}

    # Sort exteriors by ascending area so island-in-hole topologies attach holes to the smallest containing exterior.
    exteriors.sort(key=lambda item: abs(item[1]))

    polygons = [[_ensure_ccw(ext, ext_area)] for ext, ext_area in exteriors]
    for hole, hole_area in holes:
        hole_abs = abs(hole_area)
        for idx, (ext, ext_area) in enumerate(exteriors):
            if _ring_contained_in(hole, hole_abs, ext, abs(ext_area)):
                polygons[idx].append(_ensure_cw(hole, hole_area))
                break

    if len(polygons) == 1:
        return {"type": "Polygon", "coordinates": polygons[0]}
    return {"type": "MultiPolygon", "coordinates": polygons}


def _convert_utm32n_features_to_wgs84(features: Sequence[Any]) -> list[dict[str, Any]]:
    """Convert ArcGIS polygon ring vertices from UTM32N (EPSG:32632) to WGS84 [lon, lat]."""
    converted: list[dict[str, Any]] = []
    for feat in features:
        if not isinstance(feat, dict):
            continue
        geom = feat.get("geometry")
        if isinstance(geom, dict) and isinstance(geom.get("rings"), list):
            new_rings: list[list[list[float]]] = []
            for ring in geom["rings"]:
                if not isinstance(ring, list):
                    continue
                new_ring: list[list[float]] = []
                for pt in ring:
                    if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                        continue
                    e_raw, n_raw = pt[0], pt[1]
                    if isinstance(e_raw, bool) or isinstance(n_raw, bool):
                        continue
                    try:
                        easting, northing = float(e_raw), float(n_raw)
                    except (TypeError, ValueError):
                        continue
                    if not (math.isfinite(easting) and math.isfinite(northing)):
                        continue
                    try:
                        pt_lat, pt_lon = utm32n_to_wgs84(easting, northing)
                    except (TypeError, ValueError, OverflowError):
                        continue
                    if not (math.isfinite(pt_lat) and math.isfinite(pt_lon)):
                        continue
                    new_ring.append([pt_lon, pt_lat])
                if new_ring:
                    new_rings.append(new_ring)
            new_feat = dict(feat)
            new_feat["geometry"] = {**geom, "rings": new_rings}
            converted.append(new_feat)
        else:
            converted.append(feat)
    return converted


class CatastoService:
    """Authoritative AdE INSPIRE WMS 1.3.0 + RL CatastoRL parcel lookup service."""

    def __init__(self, http: HttpClient, db: Database) -> None:
        self.http = http
        self.db = db

    async def _query_ade_wms(
        self,
        lat: float,
        lon: float,
        *,
        layers: str = "CP.CadastralParcel,CP.CadastralZoning",
        styles: str = ",",
        delta: float = 0.0002,
    ) -> dict[str, Any]:
        bbox = f"{lat - delta:.6f},{lon - delta:.6f},{lat + delta:.6f},{lon + delta:.6f}"
        params = {
            "SERVICE": "WMS",
            "VERSION": "1.3.0",
            "REQUEST": "GetFeatureInfo",
            "LAYERS": layers,
            "QUERY_LAYERS": layers,
            "STYLES": styles,
            "CRS": "EPSG:6706",
            "BBOX": bbox,
            "WIDTH": "101",
            "HEIGHT": "101",
            "I": "50",
            "J": "50",
            "INFO_FORMAT": "text/html",
            "FEATURE_COUNT": "5",
        }
        html = await self.http.get_text(ADE_WMS_URL, params=params)
        return parse_ade_getfeatureinfo_html(html)

    async def lookup_zoning_codcom(
        self,
        lat: float,
        lon: float,
        *,
        allow_border_override: bool = False,
    ) -> str | None:
        """Lightweight AdE CP.CadastralZoning lookup returning 4-char Belfiore code (codcom)."""
        lat, lon = validate_lombardia_coords(
            lat, lon, allow_border_override=allow_border_override
        )
        cache_key = f"v1:catasto:zoning_codcom:{lat:.5f},{lon:.5f}"
        cached = await self.db.get_cache(cache_key)
        if isinstance(cached, dict) and "codice_belfiore" in cached:
            val = cached["codice_belfiore"]
            return str(val) if val else None

        try:
            parsed = await self._query_ade_wms(
                lat,
                lon,
                layers="CP.CadastralZoning",
                styles="",
                delta=0.0002,
            )
        except RedactedHttpError as exc:
            logger.warning("AdE zoning lookup failed: %s", exc)
            return None

        codcom = parsed.get("codice_belfiore")
        if codcom:
            await self.db.set_cache(
                cache_key,
                "ade_wms",
                "zoning_codcom",
                {"codice_belfiore": codcom},
                ttl_seconds=CATASTO_CACHE_TTL_S,
            )
        return str(codcom) if codcom else None

    async def _query_rl_catasto(
        self,
        lat: float,
        lon: float,
        *,
        provincia: str | None = None,
    ) -> tuple[list[dict[str, Any]], int | None, bool]:
        """Query RL catastoRL Layer 16/17 (primary inSR=32632/outSR=4326, fallback 4326/4326 -> 32632/32632).

        Returns (features, layer_used, rl_failed).
        """
        easting, northing = wgs84_to_utm32n(lat, lon)
        primary_layer, fallback_layer = _choose_rl_layers(lat, lon, provincia)
        base_params = {
            "geometryType": "esriGeometryPoint",
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": "*",
            "returnGeometry": "true",
            "f": "json",
        }
        sr_variants: tuple[tuple[dict[str, str], bool], ...] = (
            (
                {
                    "geometry": f"{easting:.2f},{northing:.2f}",
                    "inSR": "32632",
                    "outSR": "4326",
                    **base_params,
                },
                False,
            ),
            (
                {
                    "geometry": f"{lon:.6f},{lat:.6f}",
                    "inSR": "4326",
                    "outSR": "4326",
                    **base_params,
                },
                False,
            ),
            (
                {
                    "geometry": f"{easting:.2f},{northing:.2f}",
                    "inSR": "32632",
                    "outSR": "32632",
                    **base_params,
                },
                True,
            ),
        )

        rl_failed = False
        for layer in (primary_layer, fallback_layer):
            url = f"{RL_CATASTO_BASE_URL}/{layer}/query"
            layer_succeeded = False
            for variant_params, needs_utm_convert in sr_variants:
                try:
                    data = await self.http.get_json(
                        url,
                        params=variant_params,
                        allow_text_plain_json=True,
                    )
                except RedactedHttpError as exc:
                    logger.warning(
                        "RL catastoRL layer %s (inSR=%s, outSR=%s) failed: %s",
                        layer,
                        variant_params["inSR"],
                        variant_params["outSR"],
                        exc,
                    )
                    continue

                if not isinstance(data, dict) or data.get("error"):
                    continue

                layer_succeeded = True
                features = data.get("features") or []
                if features:
                    if needs_utm_convert:
                        features = _convert_utm32n_features_to_wgs84(features)
                    return features, layer, False
                break

            if not layer_succeeded:
                rl_failed = True

        return [], None, rl_failed

    async def lookup_parcel(
        self,
        lat: float,
        lon: float,
        *,
        provincia: str | None = None,
        allow_border_override: bool = False,
    ) -> CadastreInfo:
        """Look up authoritative parcel identity via AdE WMS and enrich with RL CatastoRL."""
        lat, lon = validate_lombardia_coords(
            lat, lon, allow_border_override=allow_border_override
        )
        prov_key = normalize_province_code(provincia) or ""
        cache_key = f"v1:catasto:parcel:{lat:.5f},{lon:.5f}:{prov_key}"
        cached = await self.db.get_cache(cache_key)
        if isinstance(cached, dict):
            return CadastreInfo.model_validate(cached)

        degraded: list[str] = []
        attributions = [ATTRIBUTIONS["ade_catasto"]]
        getmap_url = build_getmap_url(lat, lon)

        ade_failed = False
        offset_retry_used = False
        zoning_only = False
        query_lat, query_lon = lat, lon

        try:
            ade = await self._query_ade_wms(lat, lon)
            if ade.get("service_exception"):
                ade_failed = True
                degraded.append("ade_wms_service_exception")
        except RedactedHttpError as exc:
            logger.warning("AdE INSPIRE WMS lookup failed: %s", exc)
            ade = {}
            ade_failed = True
            degraded.append("ade_wms_unavailable")

        # Road-offset retry if AdE returned zoning only (no parcel)
        if not ade_failed and not ade.get("has_parcel") and ade.get("has_zoning"):
            found_offset = False
            offset_errors = 0
            for dlat, dlon in ROAD_OFFSETS:
                off_lat, off_lon = lat + dlat, lon + dlon
                try:
                    off_ade = await self._query_ade_wms(off_lat, off_lon)
                except RedactedHttpError as exc:
                    logger.warning("AdE INSPIRE WMS offset lookup failed: %s", exc)
                    offset_errors += 1
                    continue
                if off_ade.get("service_exception"):
                    offset_errors += 1
                    continue
                if off_ade.get("has_parcel"):
                    ade = off_ade
                    query_lat, query_lon = off_lat, off_lon
                    offset_retry_used = True
                    found_offset = True
                    break
            if not found_offset:
                if offset_errors > 0:
                    if "ade_wms_unavailable" not in degraded:
                        degraded.append("ade_wms_unavailable")
                else:
                    zoning_only = True

        info = CadastreInfo(
            lat=lat,
            lon=lon,
            codice_belfiore=ade.get("codice_belfiore"),
            sezione=ade.get("sezione"),
            foglio=ade.get("foglio"),
            particella=ade.get("particella"),
            national_cadastral_ref=ade.get("national_cadastral_ref"),
            inspire_local_id=ade.get("inspire_local_id"),
            zoning_only=zoning_only,
            offset_retry_used=offset_retry_used,
            geometry_updated_at=None,
            getmap_url=getmap_url,
            degraded_features=degraded,
            attributions=attributions,
        )

        # Enrich with RL CatastoRL vector polygon/area/qualita unless point was strictly zoning-only
        # or AdE already confirmed zoning-without-parcel (road point) and offset retries hit transient errors.
        ade_zoning_without_parcel = bool(
            not ade_failed and ade.get("has_zoning") and not ade.get("has_parcel")
        )
        if not zoning_only and not ade_zoning_without_parcel:
            features, rl_layer, rl_failed = await self._query_rl_catasto(
                query_lat,
                query_lon,
                provincia=provincia,
            )
            if features:
                ade_has_parcel = bool(info.codice_belfiore and info.foglio is not None and info.particella)
                ade_key = (
                    (info.codice_belfiore or "").upper(),
                    _norm_sezione(info.sezione),
                    info.foglio,
                    _norm_particella(info.particella),
                )

                selected_feat: dict[str, Any] | None = None
                identity_matched = False

                if ade_has_parcel:
                    for feat in features:
                        attrs = feat.get("attributes") or {}
                        rl_key = (
                            str(attrs.get("CODICE_BELFIORE") or "").strip().upper(),
                            _norm_sezione(attrs.get("SEZIONE")),
                            _safe_int(attrs.get("FOGLIO")),
                            _norm_particella(attrs.get("NUMERO")),
                        )
                        if rl_key == ade_key:
                            selected_feat = feat
                            identity_matched = True
                            break
                    if selected_feat is None:
                        selected_feat = features[0]
                else:
                    # AdE unavailable or returned empty -> fallback to RL feature
                    selected_feat = features[0]
                    identity_matched = True

                attrs = selected_feat.get("attributes") or {}
                info.rl_layer_used = rl_layer
                rl_belfiore = str(attrs.get("CODICE_BELFIORE") or "").strip().upper() or None

                if ade_has_parcel and not identity_matched:
                    # Post-2021 parcel split or stale RL geometry: NEVER attach mismatched polygon/area!
                    info.geometry_stale_or_split = True
                    if rl_belfiore and rl_belfiore == (info.codice_belfiore or "").upper():
                        info.comune = attrs.get("NOME_COMUNE") or None
                        raw_prov = attrs.get("PROVINCIA")
                        info.provincia = normalize_province_code(str(raw_prov) if raw_prov else None)
                    if ATTRIBUTIONS["rl_catasto"] not in info.attributions:
                        info.attributions.append(ATTRIBUTIONS["rl_catasto"])
                    if "rl_parcel_geometry_mismatch" not in info.degraded_features:
                        info.degraded_features.append("rl_parcel_geometry_mismatch")
                else:
                    if not ade_has_parcel:
                        info.codice_belfiore = rl_belfiore
                        sez_rl = _norm_sezione(attrs.get("SEZIONE"))
                        info.sezione = sez_rl or None
                        info.foglio = _safe_int(attrs.get("FOGLIO"))
                        num_rl = _norm_particella(attrs.get("NUMERO"))
                        info.particella = num_rl or None
                    info.comune = attrs.get("NOME_COMUNE") or None
                    raw_prov = attrs.get("PROVINCIA")
                    info.provincia = normalize_province_code(str(raw_prov) if raw_prov else None)
                    info.desc_qualita = attrs.get("DESC_QUALITA") or None
                    info.parcel_area_sqm = parse_finite_float(attrs.get("Shape_Area"))
                    info.parcel_perimeter_m = parse_finite_float(attrs.get("Shape_Length"))
                    info.parcel_geometry_geojson = _arcgis_rings_to_geojson(
                        selected_feat.get("geometry")
                    )
                    info.geometry_updated_at = RL_GEOMETRY_UPDATED_AT
                    if ATTRIBUTIONS["rl_catasto"] not in info.attributions:
                        info.attributions.append(ATTRIBUTIONS["rl_catasto"])
            elif rl_failed:
                info.degraded_features.append("rl_catasto_unavailable")
            else:
                info.degraded_features.append("rl_parcel_not_found")

        # Cache only when AdE succeeded and no transient outage flag is present
        has_transient_outage = any(
            flag.endswith(("_unavailable", "_timeout")) for flag in info.degraded_features
        )
        if not ade_failed and not has_transient_outage:
            await self.db.set_cache(
                cache_key,
                "catasto",
                "lookup_parcel",
                info.model_dump(),
                ttl_seconds=CATASTO_CACHE_TTL_S,
            )

        return info
