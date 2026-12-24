"""Lombardia Quotazioni OMI (2026/1) service with bbox PiP, Milano CKAN & AdE GeoPOI fallbacks."""

from __future__ import annotations

import csv
import gzip
import io
import json
import logging
import math
import re
import zlib
from datetime import UTC, datetime, timedelta
from typing import Any

from bs4 import BeautifulSoup

from case_lombardia_mcp.db import Database
from case_lombardia_mcp.geo_math import (
    geojson_bbox,
    point_in_geojson,
    validate_lombardia_coords,
)
from case_lombardia_mcp.http_client import HttpClient, RedactedHttpError
from case_lombardia_mcp.lombardia import (
    ATTRIBUTIONS,
    LOMBARDIA_PROVINCE_CODES,
    OMI_PROVINCE_CODES,
    candidate_omi_provinces,
    normalize_province_code,
    to_omi_province,
)
from case_lombardia_mcp.models import ContractType, OmiBand, OmiValuation
from case_lombardia_mcp.shared_utils import normalize_istat_code, validate_positive_float
from case_lombardia_mcp.territorial.catasto import CatastoService

logger = logging.getLogger(__name__)

OMI_PORTALE_BASE = "https://raw.githubusercontent.com/freidrichs-web/omi-portale/main/dati"
OMI_PORTALE_STATO_URL = f"{OMI_PORTALE_BASE}/stato.json"
OMI_PORTALE_QUOT_URL_TMPL = f"{OMI_PORTALE_BASE}/quotazioni/OMI_{{sem}}.csv.gz"
OMI_PORTALE_PERIM_URL_TMPL = f"{OMI_PORTALE_BASE}/perimetri/{{prov}}.geojson.gz"

MILANO_CKAN_GEOJSON_URL = (
    "https://dati.comune.milano.it/dataset/02d8344e-9d79-4048-99bc-a5fbbd68e846/"
    "resource/ad93f018-fa80-4b6f-844f-e07936db1b94/download/zone_omi_2025_2.geojson"
)
# Tight bbox for Comune di Milano (F205) so Milano CKAN fallback is skipped for outer MI/MB towns
MILANO_COMUNE_BBOX: tuple[float, float, float, float] = (45.38, 9.03, 45.55, 9.30)

ADE_GEOPOI_BASE = "https://www1.agenziaentrate.gov.it/servizi/geopoi_omi"
ADE_GEOPOI_REFERER = "https://www1.agenziaentrate.gov.it/servizi/geopoi_omi/index.htm"

DEFAULT_SEMESTRE = "20261"
OMI_META_TTL_DAYS = 30

_DEST_TO_GEOPOI: dict[str, str] = {
    "residenziale": "R",
    "commerciale": "C",
    "terziaria": "T",
    "produttiva": "P",
}
_GEOPOI_TO_DEST: dict[str, str] = {
    "R": "Residenziale",
    "C": "Commerciale",
    "T": "Terziaria",
    "P": "Produttiva",
}

_RANGE_RE = re.compile(r"([\d.,]+)\s*[-–—]\s*([\d.,]+)")
_IT_THOUSANDS_RE = re.compile(r"^-?[1-9]\d{0,2}(?:\.\d{3})+$")


def _parse_it_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else None
    s = str(raw).strip()
    if not s or s in ("-", "n.d.", "N/A", "null", "None"):
        return None
    # Handle Italian decimal comma vs thousands dot (e.g. "8.700" -> 8700.0, "1.234,56" -> 1234.56)
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".")
    elif "," in s:
        s = s.replace(",", ".")
    elif _IT_THOUSANDS_RE.match(s):
        s = s.replace(".", "")
    try:
        val = float(s)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _hydrate_omi_metadata_from_row(
    row: dict[str, Any],
    *,
    comune: str | None,
    provincia: str | None,
    prov_omi: str | None,
    codice_istat: str | None,
    fascia: str | None = None,
    descrizione: str | None = None,
    link_zona: str | None = None,
    include_zone_fields: bool = False,
    update_prov_omi: bool = True,
) -> tuple[str | None, str | None, str | None, str | None, str | None, str | None, str | None]:
    """Hydrate OMI location & zone metadata from a DB quotation row without clobbering existing values."""
    new_comune = comune or row.get("comune") or None
    raw_prov = row.get("provincia")
    new_prov = provincia or (normalize_province_code(str(raw_prov)) if raw_prov else None)
    new_prov_omi = prov_omi
    if update_prov_omi and new_prov and new_prov in LOMBARDIA_PROVINCE_CODES:
        new_prov_omi = to_omi_province(new_prov)
    new_istat = codice_istat or row.get("codice_istat") or None
    new_fascia = (fascia or row.get("fascia") or None) if include_zone_fields else fascia
    new_desc = (
        (descrizione or row.get("descrizione_zona") or row.get("descrizione") or None)
        if include_zone_fields
        else descrizione
    )
    new_link = (link_zona or row.get("link_zona") or None) if include_zone_fields else link_zona
    return new_comune, new_prov, new_prov_omi, new_istat, new_fascia, new_desc, new_link


def _filter_latest_semestre(
    rows: list[dict[str, Any]],
) -> tuple[str | None, list[dict[str, Any]]]:
    """Select only rows belonging to the newest semestre so multiple semesters are never mixed."""
    if not rows:
        return None, []
    semestres = [str(r["semestre"]).strip() for r in rows if r.get("semestre")]
    if not semestres:
        return None, rows
    active_sem = max(semestres)
    return active_sem, [r for r in rows if str(r.get("semestre") or "").strip() == active_sem]


def _is_meta_fresh(meta: dict[str, str] | None, ttl_days: int = OMI_META_TTL_DAYS) -> bool:
    if not meta or not meta.get("updated_at"):
        return False
    try:
        updated = datetime.fromisoformat(meta["updated_at"])
        if updated.tzinfo is None:
            updated = updated.replace(tzinfo=UTC)
        return (datetime.now(UTC) - updated) < timedelta(days=ttl_days)
    except ValueError:
        return False


def _is_stato_prevalente(raw_stato: str) -> bool:
    letters = [ch for ch in raw_stato if ch.isalpha()]
    return bool(letters) and all(ch.isupper() for ch in letters)


def _has_requested_destinazione(rows: list[dict[str, Any]], destinazione: str | None) -> bool:
    dest_low = destinazione.strip().lower() if destinazione else ""
    if not dest_low:
        return bool(rows)
    return any(str(r.get("destinazione") or "").strip().lower() == dest_low for r in rows)


def _compute_fairness(
    bands: list[OmiBand],
    *,
    asking_price_eur: float | None,
    sqm: float | None,
    contract_type: ContractType = "sale",
    destinazione: str = "Residenziale",
    tipologia: str | None = None,
) -> tuple[float | None, float | None, float | None, str | None]:
    """Compute (asking_price_per_sqm, omi_mid_eur_sqm, fair_price_ratio, verdict)."""
    if (
        asking_price_eur is None
        or sqm is None
        or isinstance(asking_price_eur, bool)
        or isinstance(sqm, bool)
        or not math.isfinite(asking_price_eur)
        or not math.isfinite(sqm)
        or asking_price_eur <= 0
        or sqm <= 0
    ):
        return None, None, None, None

    asking_per_sqm = round(asking_price_eur / sqm, 2)
    if not math.isfinite(asking_per_sqm) or asking_per_sqm <= 0:
        return None, None, None, None

    if contract_type == "rent":
        valid = [
            b
            for b in bands
            if b.loc_min is not None
            and b.loc_max is not None
            and math.isfinite(b.loc_min)
            and math.isfinite(b.loc_max)
            and b.loc_min > 0
            and b.loc_max > 0
        ]
    else:
        valid = [
            b
            for b in bands
            if b.compr_min is not None
            and b.compr_max is not None
            and math.isfinite(b.compr_min)
            and math.isfinite(b.compr_max)
            and b.compr_min > 0
            and b.compr_max > 0
        ]
    if not valid:
        return asking_per_sqm, None, None, None

    dest_low = destinazione.strip().lower() if destinazione else ""
    if dest_low:
        dest_matches = [b for b in valid if b.destinazione.strip().lower() == dest_low]
        if not dest_matches:
            return asking_per_sqm, None, None, None
        pool = dest_matches
    else:
        pool = valid

    selected: list[OmiBand] = []
    if tipologia and tipologia.strip():
        t_low = tipologia.strip().lower()
        selected = [b for b in pool if t_low in b.tipologia.strip().lower()]
        if not selected:
            return asking_per_sqm, None, None, None
    else:
        for pref in ("abitazioni civili", "abitazioni di tipo economico", "abitazioni signorili"):
            selected = [b for b in pool if pref in b.tipologia.strip().lower()]
            if selected:
                break
        if not selected:
            selected = pool

    # Prefer prevalent conservation state, else NORMALE
    prev = [b for b in selected if b.stato_prevalente]
    if prev:
        selected = prev
    else:
        norm = [b for b in selected if b.stato_conservativo.strip().upper() == "NORMALE"]
        if norm:
            selected = norm

    if contract_type == "rent":
        mids = [
            (float(b.loc_min) + float(b.loc_max)) / 2.0
            for b in selected
            if b.loc_min is not None
            and b.loc_max is not None
            and b.loc_min > 0
            and b.loc_max > 0
        ]
    else:
        mids = [
            (float(b.compr_min) + float(b.compr_max)) / 2.0
            for b in selected
            if b.compr_min is not None
            and b.compr_max is not None
            and b.compr_min > 0
            and b.compr_max > 0
        ]
    if not mids:
        return asking_per_sqm, None, None, None

    omi_mid = round(sum(mids) / len(mids), 2)
    if omi_mid <= 0:
        return asking_per_sqm, None, None, None

    ratio = round(asking_per_sqm / omi_mid, 4)
    if ratio < 0.85:
        verdict = "undervalued"
    elif ratio <= 1.15:
        verdict = "fair"
    elif ratio <= 1.35:
        verdict = "overpriced"
    else:
        verdict = "severely_overpriced"

    return asking_per_sqm, omi_mid, ratio, verdict


def parse_stampaomi_html(html: str, destinazione: str = "Residenziale") -> list[OmiBand]:
    """Parse live AdE geopoi_omi stampaomi.php HTML quotation table into OmiBand list."""
    if not html or not html.strip():
        return []
    soup = BeautifulSoup(html, "html.parser")
    bands: list[OmiBand] = []

    for row in soup.find_all("tr"):
        cells = [td.get_text(" ", strip=True) for td in row.find_all("td", recursive=False)]
        if len(cells) < 4:
            continue
        tipologia = cells[0].strip()
        stato_raw = cells[1].strip()
        if not tipologia or tipologia.lower().startswith("tipologia"):
            continue
        if not any(ch.isalpha() for ch in tipologia):
            continue

        stato_prev = _is_stato_prevalente(stato_raw)
        stato_norm = stato_raw.upper() if stato_raw else "NORMALE"

        compr_min: float | None = None
        compr_max: float | None = None
        sup_compr: str | None = None
        loc_min: float | None = None
        loc_max: float | None = None
        sup_loc: str | None = None

        # Format A: 8 columns (Tipologia, Stato, CMin, CMax, SupC, LMin, LMax, SupL)
        if len(cells) >= 7 and _RANGE_RE.search(cells[2]) is None:
            compr_min = _parse_it_float(cells[2])
            compr_max = _parse_it_float(cells[3])
            sup_compr = cells[4].strip() or None
            loc_min = _parse_it_float(cells[5])
            loc_max = _parse_it_float(cells[6])
            sup_loc = cells[7].strip() if len(cells) >= 8 and cells[7].strip() else None
        else:
            # Format B: combined range cells (Tipologia, Stato, "8700-11400", Sup, "26,0-35,0", Sup)
            m_c = _RANGE_RE.search(cells[2])
            if m_c:
                compr_min = _parse_it_float(m_c.group(1))
                compr_max = _parse_it_float(m_c.group(2))
            if len(cells) >= 4:
                sup_compr = cells[3].strip() or None
            if len(cells) >= 5:
                m_l = _RANGE_RE.search(cells[4])
                if m_l:
                    loc_min = _parse_it_float(m_l.group(1))
                    loc_max = _parse_it_float(m_l.group(2))
            if len(cells) >= 6:
                sup_loc = cells[5].strip() or None

        if compr_min is None and compr_max is None and loc_min is None and loc_max is None:
            continue

        bands.append(
            OmiBand(
                destinazione=destinazione,
                tipologia=tipologia,
                stato_conservativo=stato_norm,
                stato_prevalente=stato_prev,
                compr_min=compr_min,
                compr_max=compr_max,
                sup_compr=sup_compr,
                loc_min=loc_min,
                loc_max=loc_max,
                sup_loc=sup_loc,
            )
        )
    return bands


def _row_to_band(row: dict[str, Any]) -> OmiBand:
    return OmiBand(
        destinazione=str(row["destinazione"]),
        tipologia=str(row["tipologia"]),
        stato_conservativo=str(row["stato_conservativo"]),
        stato_prevalente=bool(row.get("stato_prevalente")),
        compr_min=row.get("compr_min"),
        compr_max=row.get("compr_max"),
        sup_compr=row.get("sup_compr"),
        loc_min=row.get("loc_min"),
        loc_max=row.get("loc_max"),
        sup_loc=row.get("sup_loc"),
    )


class OmiService:
    """Lombardia 2026/1 OMI valuation service with multi-tier official fallbacks."""

    def __init__(
        self,
        http: HttpClient,
        db: Database,
        catasto: CatastoService | None = None,
    ) -> None:
        self.http = http
        self.db = db
        self.catasto = catasto if catasto is not None else CatastoService(http, db)

    async def _discover_latest_semestre(self) -> str:
        try:
            stato = await self.http.get_json(OMI_PORTALE_STATO_URL, allow_text_plain_json=True)
            if isinstance(stato, dict):
                sem = stato.get("ultimo_semestre_pubblicato")
                if sem:
                    return str(sem).strip()
        except RedactedHttpError as exc:
            logger.debug("omi-portale stato.json unavailable: %s", exc)
        return DEFAULT_SEMESTRE

    async def ensure_quotations_loaded(
        self,
        semestre: str | None = None,
        *,
        force: bool = False,
    ) -> tuple[str, bool]:
        """Lazy-load Lombardia OMI quotations (single-flight locked).

        Historical semester requests are tracked under `omi_quotations:{sem}` and NEVER
        overwrite `dataset_meta['omi_quotations']` (reserved strictly for the latest semester).
        Returns (semestre, mirror_ok).
        """
        req_sem = semestre.strip() if semestre and semestre.strip() else None
        async with self.db.dataset_lock("omi_quotations"):
            latest_meta = await self.db.get_dataset_meta("omi_quotations")
            count = await self.db.count_omi_quotations()

            if req_sem is None:
                if not force and count > 0 and latest_meta and _is_meta_fresh(latest_meta):
                    return latest_meta["value"], True
                latest_sem = await self._discover_latest_semestre()
                target_sem = latest_sem
                is_latest = True
            else:
                sem_meta = await self.db.get_dataset_meta(f"omi_quotations:{req_sem}")
                if not force and (
                    (sem_meta and _is_meta_fresh(sem_meta))
                    or (
                        count > 0
                        and latest_meta
                        and latest_meta["value"] == req_sem
                        and _is_meta_fresh(latest_meta)
                    )
                ):
                    return req_sem, True
                latest_sem = (
                    latest_meta["value"]
                    if latest_meta and _is_meta_fresh(latest_meta)
                    else await self._discover_latest_semestre()
                )
                target_sem = req_sem
                is_latest = req_sem == latest_sem

            url = OMI_PORTALE_QUOT_URL_TMPL.format(sem=target_sem)
            try:
                raw_gz = await self.http.get_bytes(url)
                csv_text = gzip.decompress(raw_gz).decode("utf-8-sig", errors="replace")
            except (RedactedHttpError, OSError, gzip.BadGzipFile, EOFError, zlib.error) as exc:
                logger.warning("Failed to download OMI quotations %s: %s", url, exc)
                if req_sem is None and count > 0 and latest_meta:
                    return latest_meta["value"], False
                return target_sem, False

            first_line = csv_text.splitlines()[0] if csv_text else ""
            delimiter = ";" if first_line.count(";") > first_line.count(",") else ","
            reader = csv.DictReader(io.StringIO(csv_text), delimiter=delimiter)

            lombardia_rows: list[dict[str, Any]] = []
            for row in reader:
                prov = (
                    row.get("sigla_provincia") or row.get("provincia") or ""
                ).strip().upper()
                if prov not in LOMBARDIA_PROVINCE_CODES:
                    continue
                cod_cat = (row.get("codice_catastale") or "").strip().upper()
                zona = (row.get("zona") or "").strip().upper()
                comune = (row.get("comune") or "").strip()
                dest = (row.get("destinazione") or "").strip()
                tip = (row.get("tipologia") or "").strip()
                raw_stato = (row.get("stato_conservativo") or "NORMALE").strip()
                if not (cod_cat and zona and dest and tip):
                    continue

                prev_flag = (
                    str(row.get("stato_prevalente")).strip().lower() in ("1", "true", "si", "yes")
                    if "stato_prevalente" in row and row.get("stato_prevalente") not in (None, "")
                    else _is_stato_prevalente(raw_stato)
                )
                lombardia_rows.append(
                    {
                        "semestre": (row.get("semestre") or target_sem).strip(),
                        "codice_catastale": cod_cat,
                        "codice_istat": normalize_istat_code(row.get("codice_istat")),
                        "comune": comune,
                        "provincia": prov,
                        "zona": zona,
                        "link_zona": (row.get("link_zona") or "").strip() or None,
                        "fascia": (row.get("fascia") or "").strip() or None,
                        "descrizione_zona": (row.get("descrizione_zona") or "").strip() or None,
                        "destinazione": dest,
                        "tipologia": tip,
                        "stato_conservativo": raw_stato.upper(),
                        "stato_prevalente": prev_flag,
                        "compr_min": _parse_it_float(
                            row.get("compravendita_min") or row.get("compr_min")
                        ),
                        "compr_max": _parse_it_float(
                            row.get("compravendita_max") or row.get("compr_max")
                        ),
                        "sup_compr": (
                            row.get("superficie_compravendita") or row.get("sup_compr") or ""
                        ).strip()
                        or None,
                        "loc_min": _parse_it_float(
                            row.get("locazione_min") or row.get("loc_min")
                        ),
                        "loc_max": _parse_it_float(
                            row.get("locazione_max") or row.get("loc_max")
                        ),
                        "sup_loc": (
                            row.get("superficie_locazione") or row.get("sup_loc") or ""
                        ).strip()
                        or None,
                    }
                )

            if lombardia_rows:
                if is_latest:
                    await self.db.replace_omi_quotations(target_sem, lombardia_rows)
                else:
                    await self.db.upsert_omi_quotations(lombardia_rows)
                await self.db.set_dataset_meta(f"omi_quotations:{target_sem}", target_sem)
                return target_sem, True
            return target_sem, False

    async def ensure_province_zones_loaded(
        self,
        prov_sigla: str,
        semestre: str,
        *,
        force: bool = False,
    ) -> bool:
        """Lazy-load WGS84 OMI zone polygons for a province (mapping MB -> MI, single-flight)."""
        prov_omi = to_omi_province(prov_sigla)
        lock_key = f"omi_zones:{prov_omi}"
        async with self.db.dataset_lock(lock_key):
            meta = await self.db.get_dataset_meta(lock_key)
            if not force and meta and _is_meta_fresh(meta):
                return True

            url = OMI_PORTALE_PERIM_URL_TMPL.format(prov=prov_omi)
            try:
                raw_gz = await self.http.get_bytes(url)
                fc = json.loads(gzip.decompress(raw_gz).decode("utf-8"))
            except (
                RedactedHttpError,
                OSError,
                gzip.BadGzipFile,
                EOFError,
                zlib.error,
                ValueError,
            ) as exc:
                logger.warning("Failed to download OMI polygons for %s: %s", prov_omi, exc)
                # Only treat province as loaded if full-province meta exists (never poisoned by F205 CKAN!)
                return bool(meta) and await self.db.has_omi_zones_for_province(prov_omi)

            if not isinstance(fc, dict):
                logger.warning(
                    "OMI polygons GeoJSON for %s had unexpected root type %s",
                    prov_omi,
                    type(fc).__name__,
                )
                return bool(meta) and await self.db.has_omi_zones_for_province(prov_omi)

            zones = self._extract_zones_from_geojson(fc)
            if not zones:
                logger.warning("OMI polygons GeoJSON for %s contained 0 valid zones", prov_omi)
                return bool(meta) and await self.db.has_omi_zones_for_province(prov_omi)
            await self.db.replace_omi_zones_for_province(prov_omi, semestre, zones)
            return True

    def _extract_zones_from_geojson(
        self,
        fc: dict[str, Any],
        *,
        default_codice_catastale: str | None = None,
        default_comune: str | None = None,
    ) -> list[dict[str, Any]]:
        zones: list[dict[str, Any]] = []
        for feat in fc.get("features") or []:
            if not isinstance(feat, dict):
                continue
            geom = feat.get("geometry")
            props = feat.get("properties") or {}
            if not isinstance(geom, dict) or geom.get("type") not in ("Polygon", "MultiPolygon"):
                continue

            cod_cat = (
                props.get("codice_catastale")
                or props.get("CODCOM")
                or props.get("codcom")
                or props.get("COMUNE_COD")
                or default_codice_catastale
            )
            zona = (
                props.get("zona")
                or props.get("ZONA")
                or props.get("CODZONA")
                or props.get("codzona")
            )
            if not (cod_cat and zona):
                continue
            try:
                min_lat, min_lon, max_lat, max_lon = geojson_bbox(geom)
            except ValueError:
                continue

            zones.append(
                {
                    "codice_catastale": str(cod_cat).strip().upper(),
                    "zona": str(zona).strip().upper(),
                    "comune": props.get("comune") or props.get("COMUNE") or default_comune,
                    "fascia": props.get("fascia") or props.get("FASCIA"),
                    "descrizione": (
                        props.get("descrizione")
                        or props.get("DESCRIZIONE")
                        or props.get("descrizione_zona")
                    ),
                    "link_zona": props.get("link_zona") or props.get("LINKZONA"),
                    "min_lat": min_lat,
                    "max_lat": max_lat,
                    "min_lon": min_lon,
                    "max_lon": max_lon,
                    "geometry_json": geom,
                }
            )
        return zones

    async def _load_milano_ckan_zones(self, semestre: str, *, force: bool = False) -> bool:
        """Fallback: load official Comune di Milano CKAN zone_omi_2025_2.geojson."""
        async with self.db.dataset_lock("omi_zones:MI"):
            ckan_meta = await self.db.get_dataset_meta("omi_zones:F205_ckan")
            if (
                not force
                and ckan_meta
                and _is_meta_fresh(ckan_meta)
                and await self.db.has_omi_zones_for_comune("F205")
            ):
                return True
            try:
                fc = await self.http.get_json(MILANO_CKAN_GEOJSON_URL, allow_text_plain_json=True)
            except RedactedHttpError as exc:
                logger.warning("Comune di Milano CKAN OMI GeoJSON fallback failed: %s", exc)
                return False
            if not isinstance(fc, dict):
                return False
            zones = self._extract_zones_from_geojson(
                fc,
                default_codice_catastale="F205",
                default_comune="MILANO",
            )
            if not zones:
                return False
            await self.db.replace_omi_zones_for_comune(
                "F205",
                "MI",
                semestre,
                zones,
                meta_key="omi_zones:F205_ckan",
            )
            return True

    async def _match_zone_in_db(self, lat: float, lon: float) -> dict[str, Any] | None:
        candidates = await self.db.query_omi_zones_by_bbox(lat, lon)
        for row in candidates:
            try:
                geom = json.loads(row["geometry_json"])
            except ValueError:
                continue
            if point_in_geojson(lat, lon, geom):
                return row
        return None

    async def _resolve_comune_name_for_codcom(
        self,
        codcom: str,
        *,
        comune_name: str | None = None,
        zona: str | None = None,
    ) -> str:
        """Return a clean municipality name for codcom (or '' if unknown; NEVER the Belfiore code)."""
        cod_up = codcom.strip().upper()
        if comune_name:
            cleaned = comune_name.strip()
            if cleaned and cleaned.upper() != cod_up:
                return cleaned
        if zona:
            z_row = await self.db.get_omi_zone(cod_up, zona)
            if z_row and z_row.get("comune"):
                cand = str(z_row["comune"]).strip()
                if cand and cand.upper() != cod_up:
                    return cand
        existing = await self.db.query_omi_quotations(codice_catastale=cod_up)
        for row in existing:
            cand = str(row.get("comune") or "").strip()
            if cand and cand.upper() != cod_up:
                return cand
        return ""

    async def _fetch_ade_geopoi_omi(
        self,
        codcom: str,
        *,
        zona: str | None = None,
        semestre: str | None = None,
        destinazione: str = "Residenziale",
        comune_name: str | None = None,
        max_zones_if_municipality: int = 3,
    ) -> tuple[str, list[dict[str, Any]], list[OmiBand]]:
        """Query live official AdE geopoi_omi endpoints (with required Referer header).

        Returns (resolved_semestre, matched_zone_metas, bands).
        """
        headers = {"Referer": ADE_GEOPOI_REFERER}
        sem = semestre
        if not sem:
            try:
                sems = await self.http.get_json(
                    f"{ADE_GEOPOI_BASE}/zoneomi.php",
                    params={"richiesta": "5"},
                    headers=headers,
                    allow_text_plain_json=True,
                )
                if isinstance(sems, list) and sems and isinstance(sems[0], dict):
                    sem = str(sems[0].get("SEMESTRE") or DEFAULT_SEMESTRE).strip()
            except RedactedHttpError:
                sem = DEFAULT_SEMESTRE
        sem = sem or DEFAULT_SEMESTRE

        try:
            zone_list = await self.http.get_json(
                f"{ADE_GEOPOI_BASE}/zoneomi.php",
                params={"richiesta": "3", "codcom": codcom.upper()},
                headers=headers,
                allow_text_plain_json=True,
            )
        except RedactedHttpError as exc:
            logger.warning("AdE geopoi_omi zoneomi.php failed for %s: %s", codcom, exc)
            return sem, [], []

        if not isinstance(zone_list, list) or not zone_list:
            return sem, [], []

        if zona:
            z_up = zona.strip().upper()
            chosen = [z for z in zone_list if str(z.get("ZONA") or "").strip().upper() == z_up]
        else:
            chosen = zone_list[:max_zones_if_municipality]

        dest_code = _DEST_TO_GEOPOI.get(destinazione.strip().lower(), "R")
        dest_label = _GEOPOI_TO_DEST[dest_code]

        resolved_comune_str = await self._resolve_comune_name_for_codcom(
            codcom,
            comune_name=comune_name,
            zona=zona,
        )

        all_bands: list[OmiBand] = []
        rows_to_cache: list[dict[str, Any]] = []

        for zm in chosen:
            link_zona = str(zm.get("LINK_ZONA") or "").strip()
            z_code = str(zm.get("ZONA") or "").strip().upper()
            fascia = str(zm.get("FASCIA") or "").strip() or None
            dizione = str(zm.get("DIZIONE") or "").strip() or None
            if not (link_zona and z_code):
                continue

            stampa_url = (
                f"{ADE_GEOPOI_BASE}/stampaomi.php?"
                f"{codcom.upper()}/{link_zona}/{sem}/{dest_code}/{z_code}/0/0"
            )
            try:
                html = await self.http.get_text(stampa_url, headers=headers)
            except RedactedHttpError as exc:
                logger.warning("AdE geopoi_omi stampaomi.php failed for %s/%s: %s", codcom, z_code, exc)
                continue

            parsed_bands = parse_stampaomi_html(html, destinazione=dest_label)
            all_bands.extend(parsed_bands)
            prov_guess = link_zona[:2].upper() if len(link_zona) >= 2 and link_zona[:2].isalpha() else "MI"
            for b in parsed_bands:
                rows_to_cache.append(
                    {
                        "semestre": sem,
                        "codice_catastale": codcom.upper(),
                        "codice_istat": None,
                        "comune": resolved_comune_str,
                        "provincia": prov_guess,
                        "zona": z_code,
                        "link_zona": link_zona,
                        "fascia": fascia,
                        "descrizione_zona": dizione,
                        "destinazione": b.destinazione,
                        "tipologia": b.tipologia,
                        "stato_conservativo": b.stato_conservativo,
                        "stato_prevalente": b.stato_prevalente,
                        "compr_min": b.compr_min,
                        "compr_max": b.compr_max,
                        "sup_compr": b.sup_compr,
                        "loc_min": b.loc_min,
                        "loc_max": b.loc_max,
                        "sup_loc": b.sup_loc,
                    }
                )

        if rows_to_cache:
            await self.db.upsert_omi_quotations(rows_to_cache)

        return sem, chosen, all_bands

    async def get_valuation(
        self,
        *,
        lat: float | None = None,
        lon: float | None = None,
        comune: str | None = None,
        codice_catastale: str | None = None,
        provincia: str | None = None,
        zona: str | None = None,
        contract_type: ContractType = "sale",
        destinazione: str = "Residenziale",
        tipologia: str | None = None,
        asking_price_eur: float | None = None,
        sqm: float | None = None,
        semestre: str | None = None,
        allow_border_override: bool = False,
    ) -> OmiValuation:
        """Resolve OMI zone & 2026/1 valuation bands by (lat, lon) or (comune/codice_catastale)."""
        if (lat is None) != (lon is None):
            raise ValueError("Provide both lat and lon together, or neither.")
        if asking_price_eur is not None:
            asking_price_eur = validate_positive_float("asking_price_eur", asking_price_eur)
        if sqm is not None:
            sqm = validate_positive_float("sqm", sqm)
        cod_cat = (
            codice_catastale.strip().upper()
            if codice_catastale and codice_catastale.strip()
            else None
        )
        resolved_zona = zona.strip().upper() if zona and zona.strip() else None
        resolved_comune = comune.strip() if comune and comune.strip() else None
        resolved_prov = normalize_province_code(provincia)
        resolved_prov_omi = (
            to_omi_province(resolved_prov)
            if resolved_prov and resolved_prov in LOMBARDIA_PROVINCE_CODES
            else None
        )

        if lat is None and not resolved_comune and not cod_cat:
            raise ValueError("Provide (lat, lon) or comune or codice_catastale for OMI lookup.")
        if contract_type not in ("sale", "rent"):
            raise ValueError(f"Invalid contract_type {contract_type!r}; expected 'sale' or 'rent'")

        degraded: list[str] = []
        attributions: list[str] = [ATTRIBUTIONS["ade_omi"]]

        req_sem = semestre.strip() if semestre and semestre.strip() else None
        active_sem, quot_ok = await self.ensure_quotations_loaded(req_sem)
        if quot_ok:
            attributions.append(ATTRIBUTIONS["omi_portale"])

        matched_zone: dict[str, Any] | None = None
        match_method = "comune_lookup"
        resolved_fascia: str | None = None
        resolved_desc: str | None = None
        resolved_link: str | None = None
        resolved_istat: str | None = None
        bands: list[OmiBand] = []

        if lat is not None and lon is not None:
            lat, lon = validate_lombardia_coords(
                lat, lon, allow_border_override=allow_border_override
            )
            candidates = candidate_omi_provinces(lat, lon)
            loaded_ok: dict[str, bool] = {}
            for cand_prov in candidates:
                loaded_ok[cand_prov] = await self.ensure_province_zones_loaded(
                    cand_prov, active_sem
                )
                matched_zone = await self._match_zone_in_db(lat, lon)
                if matched_zone is not None:
                    break

            if matched_zone is not None:
                mi_meta = await self.db.get_dataset_meta("omi_zones:MI")
                ckan_meta = await self.db.get_dataset_meta("omi_zones:F205_ckan")
                is_ckan_zone = (
                    str(matched_zone.get("codice_catastale") or "").upper() == "F205"
                    and ckan_meta is not None
                    and (mi_meta is None or ckan_meta["updated_at"] >= mi_meta["updated_at"])
                )
                if is_ckan_zone:
                    match_method = "milano_ckan_polygon"
                    degraded.append("omi_milano_ckan_fallback")
                    if ATTRIBUTIONS["milano_ckan"] not in attributions:
                        attributions.append(ATTRIBUTIONS["milano_ckan"])
                else:
                    match_method = "polygon"
                    if ATTRIBUTIONS["omi_portale"] not in attributions:
                        attributions.append(ATTRIBUTIONS["omi_portale"])
            else:
                # Fallback (a): Comune di Milano CKAN GeoJSON only for points inside Milano bbox
                # and ONLY when full-province MI zones are not already freshly loaded.
                mi_min_lat, mi_min_lon, mi_max_lat, mi_max_lon = MILANO_COMUNE_BBOX
                in_milano_bbox = mi_min_lat <= lat <= mi_max_lat and mi_min_lon <= lon <= mi_max_lon
                if (
                    in_milano_bbox
                    and not loaded_ok.get("MI", False)
                    and await self._load_milano_ckan_zones(active_sem)
                ):
                    matched_zone = await self._match_zone_in_db(lat, lon)
                    if matched_zone is not None:
                        match_method = "milano_ckan_polygon"
                        degraded.append("omi_milano_ckan_fallback")
                        if ATTRIBUTIONS["milano_ckan"] not in attributions:
                            attributions.append(ATTRIBUTIONS["milano_ckan"])

            if matched_zone is not None:
                cod_cat = str(matched_zone["codice_catastale"]).upper()
                resolved_zona = str(matched_zone["zona"]).upper()
                resolved_prov_omi = str(matched_zone["prov_omi"]).upper()
                resolved_comune = matched_zone.get("comune") or resolved_comune
                resolved_fascia = matched_zone.get("fascia")
                resolved_desc = matched_zone.get("descrizione")
                resolved_link = matched_zone.get("link_zona")

                q_rows = await self.db.query_omi_quotations(
                    codice_catastale=cod_cat,
                    zona=resolved_zona,
                    semestre=active_sem,
                )
                if not q_rows and req_sem is None:
                    q_rows = await self.db.query_omi_quotations(
                        codice_catastale=cod_cat,
                        zona=resolved_zona,
                    )
                sem_pick, q_rows = _filter_latest_semestre(q_rows)
                needs_geopoi = not q_rows or (
                    not quot_ok
                    and bool(destinazione and destinazione.strip())
                    and not _has_requested_destinazione(q_rows, destinazione)
                )
                if not needs_geopoi:
                    first = q_rows[0]
                    active_sem = sem_pick or str(first["semestre"])
                    (
                        resolved_comune,
                        resolved_prov,
                        resolved_prov_omi,
                        resolved_istat,
                        resolved_fascia,
                        resolved_desc,
                        resolved_link,
                    ) = _hydrate_omi_metadata_from_row(
                        first,
                        comune=resolved_comune,
                        provincia=resolved_prov,
                        prov_omi=resolved_prov_omi,
                        codice_istat=resolved_istat,
                        fascia=resolved_fascia,
                        descrizione=resolved_desc,
                        link_zona=resolved_link,
                        include_zone_fields=True,
                        update_prov_omi=False,
                    )
                    bands = [_row_to_band(r) for r in q_rows]
                else:
                    # Polygon matched, but quotations mirror failed (or requested destinazione absent)
                    live_sem, chosen_z, live_bands = await self._fetch_ade_geopoi_omi(
                        cod_cat,
                        zona=resolved_zona,
                        semestre=req_sem,
                        destinazione=destinazione,
                        comune_name=resolved_comune,
                    )
                    if live_bands:
                        active_sem = live_sem
                        bands = live_bands
                        if q_rows:
                            (
                                resolved_comune,
                                resolved_prov,
                                resolved_prov_omi,
                                resolved_istat,
                                resolved_fascia,
                                resolved_desc,
                                resolved_link,
                            ) = _hydrate_omi_metadata_from_row(
                                q_rows[0],
                                comune=resolved_comune,
                                provincia=resolved_prov,
                                prov_omi=resolved_prov_omi,
                                codice_istat=resolved_istat,
                                fascia=resolved_fascia,
                                descrizione=resolved_desc,
                                link_zona=resolved_link,
                                include_zone_fields=False,
                                update_prov_omi=False,
                            )
                        if chosen_z:
                            resolved_fascia = chosen_z[0].get("FASCIA") or resolved_fascia
                            resolved_desc = chosen_z[0].get("DIZIONE") or resolved_desc
                            resolved_link = chosen_z[0].get("LINK_ZONA") or resolved_link
                    elif q_rows:
                        first = q_rows[0]
                        active_sem = sem_pick or str(first["semestre"])
                        (
                            resolved_comune,
                            resolved_prov,
                            resolved_prov_omi,
                            resolved_istat,
                            resolved_fascia,
                            resolved_desc,
                            resolved_link,
                        ) = _hydrate_omi_metadata_from_row(
                            first,
                            comune=resolved_comune,
                            provincia=resolved_prov,
                            prov_omi=resolved_prov_omi,
                            codice_istat=resolved_istat,
                            fascia=resolved_fascia,
                            descrizione=resolved_desc,
                            link_zona=resolved_link,
                            include_zone_fields=True,
                            update_prov_omi=False,
                        )
                        bands = [_row_to_band(r) for r in q_rows]
                    else:
                        active_sem = live_sem
                        bands = live_bands
                        if chosen_z:
                            resolved_fascia = chosen_z[0].get("FASCIA") or resolved_fascia
                            resolved_desc = chosen_z[0].get("DIZIONE") or resolved_desc
                            resolved_link = chosen_z[0].get("LINK_ZONA") or resolved_link
            else:
                # Fallback (b): Polygon lookup failed -> resolve codcom via DB or sibling catasto.py
                degraded.append("omi_point_in_polygon_unavailable")
                match_method = "geopoi_municipality_fallback"
                if not cod_cat and resolved_comune:
                    q_by_name = await self.db.query_omi_quotations(comune=resolved_comune)
                    if q_by_name:
                        cod_cat = str(q_by_name[0]["codice_catastale"]).upper()
                if not cod_cat:
                    cod_cat = await self.catasto.lookup_zoning_codcom(
                        lat,
                        lon,
                        allow_border_override=allow_border_override,
                    )
                    if ATTRIBUTIONS["ade_catasto"] not in attributions:
                        attributions.append(ATTRIBUTIONS["ade_catasto"])

                if cod_cat:
                    # Check local DB quotations for cod_cat BEFORE calling live AdE geopoi_omi
                    local_rows = await self.db.query_omi_quotations(
                        codice_catastale=cod_cat,
                        zona=resolved_zona,
                        semestre=active_sem if (quot_ok or req_sem is not None) else None,
                    )
                    if not local_rows and req_sem is None:
                        local_rows = await self.db.query_omi_quotations(
                            codice_catastale=cod_cat,
                            zona=resolved_zona,
                        )
                    sem_pick, local_rows = _filter_latest_semestre(local_rows)
                    needs_geopoi = not local_rows or (
                        not quot_ok
                        and bool(destinazione and destinazione.strip())
                        and not _has_requested_destinazione(local_rows, destinazione)
                    )
                    if not needs_geopoi:
                        first = local_rows[0]
                        active_sem = sem_pick or str(first["semestre"])
                        (
                            resolved_comune,
                            resolved_prov,
                            resolved_prov_omi,
                            resolved_istat,
                            resolved_fascia,
                            resolved_desc,
                            resolved_link,
                        ) = _hydrate_omi_metadata_from_row(
                            first,
                            comune=resolved_comune,
                            provincia=resolved_prov,
                            prov_omi=resolved_prov_omi,
                            codice_istat=resolved_istat,
                            fascia=resolved_fascia,
                            descrizione=resolved_desc,
                            link_zona=resolved_link,
                        )
                        bands = [_row_to_band(r) for r in local_rows]
                        match_method = "local_municipality_fallback"
                    else:
                        live_sem, chosen_z, live_bands = await self._fetch_ade_geopoi_omi(
                            cod_cat,
                            zona=resolved_zona,
                            semestre=req_sem,
                            destinazione=destinazione,
                            comune_name=resolved_comune,
                        )
                        if live_bands:
                            active_sem = live_sem
                            bands = live_bands
                            if local_rows:
                                (
                                    resolved_comune,
                                    resolved_prov,
                                    resolved_prov_omi,
                                    resolved_istat,
                                    resolved_fascia,
                                    resolved_desc,
                                    resolved_link,
                                ) = _hydrate_omi_metadata_from_row(
                                    local_rows[0],
                                    comune=resolved_comune,
                                    provincia=resolved_prov,
                                    prov_omi=resolved_prov_omi,
                                    codice_istat=resolved_istat,
                                    fascia=resolved_fascia,
                                    descrizione=resolved_desc,
                                    link_zona=resolved_link,
                                )
                            if len(chosen_z) == 1:
                                resolved_zona = str(chosen_z[0].get("ZONA") or "").upper() or None
                                resolved_fascia = chosen_z[0].get("FASCIA")
                                resolved_desc = chosen_z[0].get("DIZIONE")
                                resolved_link = chosen_z[0].get("LINK_ZONA")
                        elif local_rows:
                            first = local_rows[0]
                            active_sem = sem_pick or str(first["semestre"])
                            (
                                resolved_comune,
                                resolved_prov,
                                resolved_prov_omi,
                                resolved_istat,
                                resolved_fascia,
                                resolved_desc,
                                resolved_link,
                            ) = _hydrate_omi_metadata_from_row(
                                first,
                                comune=resolved_comune,
                                provincia=resolved_prov,
                                prov_omi=resolved_prov_omi,
                                codice_istat=resolved_istat,
                                fascia=resolved_fascia,
                                descrizione=resolved_desc,
                                link_zona=resolved_link,
                            )
                            bands = [_row_to_band(r) for r in local_rows]
                            match_method = "local_municipality_fallback"
                        else:
                            active_sem = live_sem
        else:
            # Non-coordinate lookup by comune / codice_catastale (+ optional zona)
            q_rows = await self.db.query_omi_quotations(
                codice_catastale=cod_cat,
                comune=None if cod_cat else resolved_comune,
                zona=resolved_zona,
                semestre=active_sem if (quot_ok or req_sem is not None) else None,
            )
            sem_pick, q_rows = _filter_latest_semestre(q_rows)
            needs_geopoi = not q_rows or (
                not quot_ok
                and bool(destinazione and destinazione.strip())
                and not _has_requested_destinazione(q_rows, destinazione)
            )
            effective_cod_cat = cod_cat or (
                str(q_rows[0]["codice_catastale"]).upper() if q_rows else None
            )
            if not effective_cod_cat and resolved_comune:
                q_by_name = await self.db.query_omi_quotations(comune=resolved_comune)
                if q_by_name:
                    matched_row = next(
                        (
                            r
                            for r in q_by_name
                            if resolved_prov
                            and str(r.get("provincia") or "").strip().upper() == resolved_prov
                        ),
                        q_by_name[0],
                    )
                    effective_cod_cat = str(matched_row["codice_catastale"]).upper()
            if needs_geopoi and effective_cod_cat:
                cod_cat = effective_cod_cat
                live_sem, chosen_z, live_bands = await self._fetch_ade_geopoi_omi(
                    cod_cat,
                    zona=resolved_zona,
                    semestre=req_sem,
                    destinazione=destinazione,
                    comune_name=resolved_comune,
                )
                if live_bands:
                    active_sem = live_sem
                    match_method = "geopoi_live"
                    bands = live_bands
                    if q_rows:
                        (
                            resolved_comune,
                            resolved_prov,
                            resolved_prov_omi,
                            resolved_istat,
                            resolved_fascia,
                            resolved_desc,
                            resolved_link,
                        ) = _hydrate_omi_metadata_from_row(
                            q_rows[0],
                            comune=resolved_comune,
                            provincia=resolved_prov,
                            prov_omi=resolved_prov_omi,
                            codice_istat=resolved_istat,
                            fascia=resolved_fascia,
                            descrizione=resolved_desc,
                            link_zona=resolved_link,
                        )
                    if chosen_z and len(chosen_z) == 1:
                        resolved_zona = str(chosen_z[0].get("ZONA") or "").upper() or resolved_zona
                        resolved_fascia = chosen_z[0].get("FASCIA")
                        resolved_desc = chosen_z[0].get("DIZIONE")
                        resolved_link = chosen_z[0].get("LINK_ZONA")
                elif q_rows:
                    first = q_rows[0]
                    active_sem = sem_pick or str(first["semestre"])
                    cod_cat = str(first["codice_catastale"]).upper()
                    (
                        resolved_comune,
                        resolved_prov,
                        resolved_prov_omi,
                        resolved_istat,
                        resolved_fascia,
                        resolved_desc,
                        resolved_link,
                    ) = _hydrate_omi_metadata_from_row(
                        first,
                        comune=resolved_comune,
                        provincia=resolved_prov,
                        prov_omi=resolved_prov_omi,
                        codice_istat=resolved_istat,
                        fascia=resolved_fascia,
                        descrizione=resolved_desc,
                        link_zona=resolved_link,
                        include_zone_fields=bool(resolved_zona),
                    )
                    bands = [_row_to_band(r) for r in q_rows]
                else:
                    active_sem = live_sem
                    match_method = "geopoi_live"
                    bands = live_bands
                    if chosen_z and len(chosen_z) == 1:
                        resolved_zona = str(chosen_z[0].get("ZONA") or "").upper() or resolved_zona
                        resolved_fascia = chosen_z[0].get("FASCIA")
                        resolved_desc = chosen_z[0].get("DIZIONE")
                        resolved_link = chosen_z[0].get("LINK_ZONA")
            elif q_rows:
                first = q_rows[0]
                active_sem = sem_pick or str(first["semestre"])
                cod_cat = str(first["codice_catastale"]).upper()
                (
                    resolved_comune,
                    resolved_prov,
                    resolved_prov_omi,
                    resolved_istat,
                    resolved_fascia,
                    resolved_desc,
                    resolved_link,
                ) = _hydrate_omi_metadata_from_row(
                    first,
                    comune=resolved_comune,
                    provincia=resolved_prov,
                    prov_omi=resolved_prov_omi,
                    codice_istat=resolved_istat,
                    fascia=resolved_fascia,
                    descrizione=resolved_desc,
                    link_zona=resolved_link,
                    include_zone_fields=bool(resolved_zona),
                )
                bands = [_row_to_band(r) for r in q_rows]

        if not quot_ok and not bands and "omi_quotations_unavailable" not in degraded:
            degraded.append("omi_quotations_unavailable")

        asking_per_sqm, omi_mid, ratio, verdict = _compute_fairness(
            bands,
            asking_price_eur=asking_price_eur,
            sqm=sqm,
            contract_type=contract_type,
            destinazione=destinazione,
            tipologia=tipologia,
        )

        return OmiValuation(
            semestre=active_sem,
            contract_type=contract_type,
            codice_catastale=cod_cat,
            codice_istat=resolved_istat,
            comune=resolved_comune,
            provincia=resolved_prov,
            prov_omi=resolved_prov_omi,
            zona=resolved_zona,
            fascia=resolved_fascia,
            descrizione_zona=resolved_desc,
            link_zona=resolved_link,
            match_method=match_method,
            bands=bands,
            asking_price_eur=asking_price_eur,
            sqm=sqm,
            asking_price_per_sqm=asking_per_sqm,
            omi_mid_eur_sqm=omi_mid,
            fair_price_ratio=ratio,
            fairness_verdict=verdict,
            degraded_features=degraded,
            attributions=attributions,
        )

    async def sync_all_lombardia_omi(self, *, force: bool = False) -> dict[str, Any]:
        """Preload Lombardia OMI quotations and all 11 provincial WGS84 polygon files."""
        semestre, quot_ok = await self.ensure_quotations_loaded(force=force)
        synced: list[str] = []
        failed: list[str] = []
        for prov in OMI_PROVINCE_CODES:
            ok = await self.ensure_province_zones_loaded(prov, semestre, force=force)
            if ok:
                synced.append(prov)
            else:
                failed.append(prov)
        stats = await self.db.get_db_stats()
        return {
            "semestre": semestre,
            "quotations_loaded": quot_ok,
            "quotations_count": stats["tables"]["omi_quotations"],
            "provinces_synced": synced,
            "provinces_failed": failed,
            "zones_count": stats["tables"]["omi_zones"],
        }
