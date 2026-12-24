"""Official Italian Cadastre service: AdE INSPIRE WMS 1.3.0 + RL CatastoRL enrichment."""

from __future__ import annotations

import logging
import math
import re
from typing import Any
from urllib.parse import urlencode

from bs4 import BeautifulSoup

from case_lombardia_mcp.db import Database
from case_lombardia_mcp.geo_math import (
    point_in_geojson,
    utm32n_to_wgs84,
    validate_lombardia_coords,
    wgs84_to_utm32n,
)
from case_lombardia_mcp.http_client import HttpClient, RedactedHttpError
from case_lombardia_mcp.lombardia import ATTRIBUTIONS, OMI_PROVINCE_BBOXES, resolve_province
from case_lombardia_mcp.models import CadastreInfo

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


def _safe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (ValueError, TypeError):
        return None
    return f if math.isfinite(f) else None


def _norm_provincia(raw: Any) -> str | None:
    if not raw:
        return None
    text = str(raw).strip()
    if not text:
        return None
    info = resolve_province(text)
    return info.sigla if info is not None else text.upper()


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


def _extract_kv_pairs_from_html(soup: BeautifulSoup) -> list[tuple[str, str]]:
    """Extract (key, value) pairs from MapServer HTML tables (vertical KV or horizontal header)."""
    pairs: list[tuple[str, str]] = []
    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        if not rows:
            continue
        # Check horizontal header table: first row has >= 2 <th> and subsequent rows have <td>
        first_ths = rows[0].find_all("th")
        first_tds = rows[0].find_all("td")
        if len(first_ths) >= 2 and not first_tds and len(rows) >= 2:
            headers = [th.get_text(" ", strip=True) for th in first_ths]
            for row in rows[1:]:
                cells = [c.get_text(" ", strip=True) for c in row.find_all(["td", "th"])]
                for hdr, val in zip(headers, cells, strict=False):
                    if hdr and val:
                        pairs.append((hdr, val))
            continue

        for row in rows:
            cells = row.find_all(["th", "td"])
            if len(cells) >= 2:
                key = cells[0].get_text(" ", strip=True)
                val = cells[1].get_text(" ", strip=True)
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

    if "<ServiceException" in html or "ServiceExceptionReport" in html:
        result["service_exception"] = True
        soup_err = BeautifulSoup(html, "html.parser")
        exc_el = soup_err.find("serviceexception")
        result["error_message"] = (
            exc_el.get_text(" ", strip=True) if exc_el else "WMS ServiceException"
        )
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
        if "nationalcadastralreference" in k.replace(" ", "") and "zoning" not in k:
            if parcel_ref is None and NATIONAL_REF_RE.match(v):
                parcel_ref = v
        elif "nationalcadastralzoningreference" in k.replace(" ", ""):
            if zoning_ref is None and ZONING_REF_RE.match(v):
                zoning_ref = v
        elif "localid" in k.replace(" ", ""):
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
    norm_prov = _norm_provincia(provincia)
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
    """Shoelace signed area in WGS84 (lon, lat): < 0 is clockwise (ArcGIS exterior), > 0 is CCW (hole)."""
    if len(ring) < 3:
        return 0.0
    area2 = 0.0
    n = len(ring)
    for i in range(n):
        p1 = ring[i]
        p2 = ring[(i + 1) % n]
        if not (
            isinstance(p1, (list, tuple))
            and isinstance(p2, (list, tuple))
            and len(p1) >= 2
            and len(p2) >= 2
        ):
            continue
        area2 += float(p1[0]) * float(p2[1]) - float(p2[0]) * float(p1[1])
    return 0.5 * area2


def _arcgis_rings_to_geojson(geometry: dict[str, Any] | None) -> dict[str, Any] | None:
    """Convert ArcGIS JSON rings into GeoJSON Polygon or MultiPolygon using ring signed area.

    In ArcGIS REST JSON, clockwise rings (signed area < 0) are exterior rings and
    counter-clockwise rings (signed area > 0) are interior holes.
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
        return {"type": "Polygon", "coordinates": [valid_rings[0][0]]}

    exteriors: list[tuple[list[list[float]], float]] = []
    holes: list[list[list[float]]] = []
    for ring, area in valid_rings:
        if area < 0:
            exteriors.append((ring, abs(area)))
        else:
            holes.append(ring)

    if not exteriors:
        # Fallback if all rings have positive signed area (non-ArcGIS CCW orientation)
        return {"type": "Polygon", "coordinates": [r for r, _ in valid_rings]}

    # Sort exteriors by ascending area so island-in-hole topologies attach holes to the smallest containing exterior.
    exteriors.sort(key=lambda item: item[1])

    polygons: list[list[list[list[float]]]] = [[ext] for ext, _ in exteriors]
    for hole in holes:
        assigned = False
        h_lon, h_lat = hole[0][0], hole[0][1]
        for poly in polygons:
            if point_in_geojson(h_lat, h_lon, {"type": "Polygon", "coordinates": [poly[0]]}):
                poly.append(hole)
                assigned = True
                break
        if not assigned:
            polygons[0].append(hole)

    if len(polygons) == 1:
        return {"type": "Polygon", "coordinates": polygons[0]}
    return {"type": "MultiPolygon", "coordinates": polygons}


def _convert_utm32n_features_to_wgs84(features: list[dict[str, Any]]) -> list[dict[str, Any]]:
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
                    if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                        pt_lat, pt_lon = utm32n_to_wgs84(float(pt[0]), float(pt[1]))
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
        prov_key = (provincia or "").strip().upper()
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
                        info.provincia = _norm_provincia(attrs.get("PROVINCIA"))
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
                    info.provincia = _norm_provincia(attrs.get("PROVINCIA"))
                    info.desc_qualita = attrs.get("DESC_QUALITA") or None
                    info.parcel_area_sqm = _safe_float(attrs.get("Shape_Area"))
                    info.parcel_perimeter_m = _safe_float(attrs.get("Shape_Length"))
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
