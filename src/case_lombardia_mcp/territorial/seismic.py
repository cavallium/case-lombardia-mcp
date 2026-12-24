"""Seismic hazard service: bundled DPC May 2025 seed + RL peric_sismica/identify + attestato."""

from __future__ import annotations

import asyncio
import csv
import gzip
import importlib.resources
import io
import logging
import math
import re
from functools import lru_cache
from typing import Any

from case_lombardia_mcp.db import Database
from case_lombardia_mcp.geo_math import validate_lombardia_coords
from case_lombardia_mcp.http_client import HttpClient, RedactedHttpError
from case_lombardia_mcp.lombardia import (
    ATTRIBUTIONS,
    LOMBARDIA_PROVINCE_CODES,
    normalize_province_code,
)
from case_lombardia_mcp.models import SeismicHazard
from case_lombardia_mcp.shared_utils import (
    clean_arcgis_value,
    normalize_istat_code,
    pick_arcgis_attr,
    strip_accents,
)

logger = logging.getLogger(__name__)

DPC_SITE_BASE = "https://rischi.protezionecivile.gov.it"
DPC_PAGE_DATA_URL = (
    f"{DPC_SITE_BASE}/page-data/it/sismico/attivita/classificazione-sismica/page-data.json"
)
DPC_CSV_FALLBACK_URL = (
    f"{DPC_SITE_BASE}/static/4717c6a369cdc298b69730c9d740e39a/"
    "classificazione-sismica-aggiornata-maggio-2025.csv"
)
RL_SOCRATA_SEISMIC_URL = "https://www.dati.lombardia.it/resource/c4xr-erjg.json"
RL_PERIC_SISMICA_IDENTIFY_URL = (
    "https://www.cartografia.servizirl.it/arcgis2/rest/services/"
    "protciv/peric_sismica/MapServer/identify"
)
RL_ATTESTATO_IDENTIFY_URL = (
    "https://www.cartografia.servizirl.it/arcgis2/rest/services/"
    "protciv/attestato_territorio_master/MapServer/identify"
)

BUNDLED_SOURCE_VERSION = "dpc-2025-05+rl-c4xr-erjg"
SEISMIC_POINT_CACHE_TTL_S = 30 * 86400

SEISMIC_ZONA_DESCRIPTIONS: dict[str, str] = {
    "1": "Zona 1 – Sismicità alta (ag > 0.25g)",
    "2": "Zona 2 – Sismicità medio-alta (0.15g < ag <= 0.25g)",
    "3": "Zona 3 – Sismicità bassa (0.05g < ag <= 0.15g)",
    "4": "Zona 4 – Sismicità molto bassa (ag <= 0.05g)",
}

_DPC_CSV_PATH_RE = re.compile(r"/static/[a-f0-9]+/classificazione-sismica[^\"'\s]+\.csv", re.I)
_SEISMIC_ZONE_RE = re.compile(r"^(?:zona\s*)?([1-4])(?:\.0+)?$", re.IGNORECASE)


def _normalize_seismic_zone(raw: Any) -> str | None:
    """Normalize RL/DPC seismic zone labels (e.g., 'Zona 3', 3.0, '3') to canonical '1'..'4'."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, float):
        if not math.isfinite(raw) or not raw.is_integer():
            return None
        s = str(int(raw))
    else:
        s = str(raw).strip()
    m = _SEISMIC_ZONE_RE.match(s)
    return m.group(1) if m else None


def normalize_comune_name(name: str) -> str:
    """Normalize an Italian municipality name (strip accents, apostrophes, punctuation)."""
    no_accents = strip_accents(name.strip().lower())
    cleaned = re.sub(r"[^a-z0-9]+", " ", no_accents)
    return " ".join(cleaned.split())


def zona_from_ag(ag: float) -> str:
    """Derive indicative OPCM 3519 seismic zone from MPS04 PGA ag (in units of g)."""
    if ag > 0.25:
        return "1"
    if ag > 0.15:
        return "2"
    if ag > 0.05:
        return "3"
    return "4"


def _parse_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    s = str(raw).strip().replace(",", ".")
    if not s or s.lower() in ("nodata", "null", "none", "nan"):
        return None
    try:
        val = float(s)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


@lru_cache(maxsize=1)
def load_bundled_dpc_rows() -> tuple[dict[str, Any], ...]:
    """Load all 1,502 Lombardia comuni from the bundled compressed DPC May 2025 seed."""
    resource = importlib.resources.files("case_lombardia_mcp.data").joinpath(
        "dpc_seismic_lombardia_2025.csv.gz"
    )
    raw_bytes = resource.read_bytes()
    csv_text = gzip.decompress(raw_bytes).decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(csv_text))
    rows: list[dict[str, Any]] = []
    for row in reader:
        cod_istat = normalize_istat_code(row.get("cod_istat"))
        comune = str(row.get("comune") or "").strip()
        provincia = str(row.get("provincia") or "").strip().upper()
        zona = _normalize_seismic_zone(row.get("zona_sismica"))
        if not (cod_istat and comune and provincia and zona):
            continue
        rows.append(
            {
                "cod_istat": cod_istat,
                "comune": comune,
                "provincia": provincia,
                "zona_sismica": zona,
                "ag_max": _parse_float(row.get("ag_max")),
                "source_version": str(row.get("source_version") or BUNDLED_SOURCE_VERSION).strip(),
            }
        )
    return tuple(rows)


def _match_bundled_comune(comune: str, provincia: str | None = None) -> dict[str, Any] | None:
    """Resolve normalized or pre-merger municipality names against the 1,502-row index."""
    target = normalize_comune_name(comune)
    if not target:
        return None
    prov_up = normalize_province_code(provincia)
    rows = load_bundled_dpc_rows()

    def _matches_prov(r: dict[str, Any]) -> bool:
        return not prov_up or r["provincia"] == prov_up

    # Pass 1: exact normalized match
    for r in rows:
        if _matches_prov(r) and normalize_comune_name(r["comune"]) == target:
            return r

    # Pass 2: pre-merger whole-token containment (e.g., "Vermezzo" -> "Vermezzo con Zelo");
    # ambiguous names (len(candidates) > 1) return None rather than guessing the shortest string.
    target_tokens = set(target.split())
    candidates: list[dict[str, Any]] = []
    for r in rows:
        if not _matches_prov(r):
            continue
        norm_r = normalize_comune_name(r["comune"])
        if target_tokens and target_tokens.issubset(set(norm_r.split())):
            candidates.append(r)
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        return None

    # Pass 3: relax province filter for exact normalized match (handles MB/MI legacy mismatches)
    if prov_up:
        for r in rows:
            if normalize_comune_name(r["comune"]) == target:
                return r
    return None


class SeismicService:
    """DPC May 2025 + RL Socrata + RL peric_sismica/identify seismic hazard service."""

    def __init__(self, http: HttpClient, db: Database) -> None:
        self.http = http
        self.db = db

    async def ensure_seeded(self) -> int:
        """Lazily seed seismic_comuni from bundled DPC May 2025 CSV (zero network, single-flight)."""
        async with self.db.dataset_lock("seismic_comuni"):
            existing = await self.db.count_seismic_comuni()
            if existing >= 1500:
                return existing
            rows = load_bundled_dpc_rows()
            return await self.db.replace_seismic_comuni(
                rows,
                source_version=BUNDLED_SOURCE_VERSION,
            )

    async def refresh_from_live(self) -> dict[str, Any]:
        """Best-effort live refresh from DPC CSV + RL Socrata c4xr-erjg; preserves seed on failure."""
        await self.ensure_seeded()
        async with self.db.dataset_lock("seismic_comuni"):
            csv_url = DPC_CSV_FALLBACK_URL
            try:
                page_text = await self.http.get_text(DPC_PAGE_DATA_URL)
                m = _DPC_CSV_PATH_RE.search(page_text)
                if m:
                    csv_url = f"{DPC_SITE_BASE}{m.group(0)}"
            except RedactedHttpError:
                pass

            try:
                dpc_csv = await self.http.get_text(csv_url)
            except RedactedHttpError as exc:
                logger.warning("Live DPC seismic CSV fetch failed: %s", exc)
                return {"refreshed": False, "reason": "dpc_csv_unavailable"}

            rl_ag_map: dict[str, float] = {}
            try:
                socrata_rows = await self.http.get_json(
                    RL_SOCRATA_SEISMIC_URL,
                    params={"$limit": "2000"},
                    allow_text_plain_json=True,
                )
                if isinstance(socrata_rows, list):
                    for sr in socrata_rows:
                        if not isinstance(sr, dict):
                            continue
                        istat6 = normalize_istat_code(sr.get("istat"))
                        ag_val = _parse_float(sr.get("agmax"))
                        if istat6 and ag_val is not None and 0.0 <= ag_val <= 2.0:
                            rl_ag_map[istat6] = ag_val
            except RedactedHttpError as exc:
                logger.warning("RL Socrata c4xr-erjg fetch failed (continuing with DPC only): %s", exc)

            # Fallback ag_max from bundled seed if Socrata was unreachable
            if not rl_ag_map:
                for br in load_bundled_dpc_rows():
                    if br["ag_max"] is not None:
                        rl_ag_map[br["cod_istat"]] = br["ag_max"]

            first_line = dpc_csv.splitlines()[0] if dpc_csv else ""
            delimiter = ";" if first_line.count(";") >= first_line.count(",") else ","
            reader = csv.DictReader(io.StringIO(dpc_csv.lstrip("\ufeff")), delimiter=delimiter)

            parsed: list[dict[str, Any]] = []
            for row in reader:
                prov = (row.get("SIGLA_PROV") or row.get("provincia") or "").strip().upper()
                if prov not in LOMBARDIA_PROVINCE_CODES:
                    continue
                cod_istat = normalize_istat_code(
                    row.get("COD_ISTAT_COMUNE") or row.get("cod_istat")
                )
                comune = str(row.get("COMUNE") or row.get("comune") or "").strip()
                zona = _normalize_seismic_zone(row.get("ZONA_SISMICA") or row.get("zona_sismica"))
                if not (cod_istat and comune and zona):
                    continue
                parsed.append(
                    {
                        "cod_istat": cod_istat,
                        "comune": comune,
                        "provincia": prov,
                        "zona_sismica": zona,
                        "ag_max": rl_ag_map.get(cod_istat),
                        "source_version": "dpc-live+rl-c4xr-erjg",
                    }
                )

            if len(parsed) < 1400:
                return {
                    "refreshed": False,
                    "reason": f"unexpected_lombardia_row_count:{len(parsed)}",
                }

            count = await self.db.replace_seismic_comuni(
                parsed,
                source_version="dpc-live+rl-c4xr-erjg",
            )
            return {"refreshed": True, "count": count, "source_version": "dpc-live+rl-c4xr-erjg"}

    async def _fetch_point_seismic(self, lat: float, lon: float) -> dict[str, Any]:
        """Query RL peric_sismica/identify (Raster!) and attestato_territorio_master/64,65."""
        cache_key = f"v1:seismic_pt:{lat:.4f},{lon:.4f}"
        cached = await self.db.get_cache(cache_key)
        if isinstance(cached, dict):
            return cached

        extent = f"{lon - 0.01:.6f},{lat - 0.01:.6f},{lon + 0.01:.6f},{lat + 0.01:.6f}"
        pga_params = {
            "geometry": f"{lon:.6f},{lat:.6f}",
            "geometryType": "esriGeometryPoint",
            "sr": "4326",
            "layers": "all",
            "tolerance": "1",
            "mapExtent": extent,
            "imageDisplay": "400,400,96",
            "returnGeometry": "false",
            "f": "json",
        }
        att_params = {
            "geometry": f"{lon:.6f},{lat:.6f}",
            "geometryType": "esriGeometryPoint",
            "sr": "4326",
            "layers": "all:64,65",
            "tolerance": "2",
            "mapExtent": extent,
            "imageDisplay": "400,400,96",
            "returnGeometry": "false",
            "f": "json",
        }

        pga_res, att_res = await asyncio.gather(
            self.http.get_json(
                RL_PERIC_SISMICA_IDENTIFY_URL,
                params=pga_params,
                allow_text_plain_json=True,
            ),
            self.http.get_json(
                RL_ATTESTATO_IDENTIFY_URL,
                params=att_params,
                allow_text_plain_json=True,
            ),
            return_exceptions=True,
        )
        for res in (pga_res, att_res):
            if isinstance(res, BaseException) and not isinstance(res, Exception):
                raise res

        out: dict[str, Any] = {
            "ag_point": None,
            "zona_sism": None,
            "comune": None,
            "cod_istat": None,
            "local_amplification": [],
            "degraded": [],
        }

        if isinstance(pga_res, dict) and not pga_res.get("error"):
            pga_results = pga_res.get("results")
            if isinstance(pga_results, list):
                for item in pga_results:
                    if not isinstance(item, dict):
                        continue
                    attrs = item.get("attributes")
                    if not isinstance(attrs, dict):
                        continue
                    for key in (
                        "Classify.Pixel Value",
                        "Stretch.Pixel Value",
                        "Pixel Value",
                        "VALUE",
                        "AG",
                    ):
                        val = _parse_float(attrs.get(key))
                        if val is not None and math.isfinite(val) and 0.0 <= val <= 2.0:
                            out["ag_point"] = round(val, 6)
                            break
                    if out["ag_point"] is not None:
                        break
        else:
            out["degraded"].append("rl_peric_sismica_unavailable")

        if isinstance(att_res, dict) and not att_res.get("error"):
            amps: list[str] = []
            att_results = att_res.get("results")
            if isinstance(att_results, list):
                for item in att_results:
                    if not isinstance(item, dict):
                        continue
                    layer_id = item.get("layerId")
                    raw_attrs = item.get("attributes")
                    attrs = raw_attrs if isinstance(raw_attrs, dict) else {}
                    if layer_id == 64:
                        z = pick_arcgis_attr(
                            attrs,
                            "zona sismica",
                            "zona sism",
                            "zona",
                        )
                        norm_z = _normalize_seismic_zone(z) or _normalize_seismic_zone(
                            clean_arcgis_value(item.get("value"))
                        )
                        if norm_z:
                            out["zona_sism"] = norm_z
                        c = pick_arcgis_attr(
                            attrs,
                            "comune",
                            "nome com",
                            "nome comune",
                            "den com",
                            "denominazione comune",
                        )
                        if c:
                            out["comune"] = str(c).strip()
                        ist = pick_arcgis_attr(
                            attrs,
                            "cod istat",
                            "codice istat",
                            "pro com",
                            "istat",
                        )
                        norm_ist = normalize_istat_code(ist)
                        if norm_ist:
                            out["cod_istat"] = norm_ist
                    elif layer_id == 65:
                        eff = pick_arcgis_attr(
                            attrs,
                            "effetti scenario",
                            "scenario",
                            "descrizione",
                        )
                        if eff:
                            eff_s = str(eff).strip()
                            if eff_s and eff_s not in amps:
                                amps.append(eff_s)
                        val_code = clean_arcgis_value(item.get("value"))
                        if val_code and val_code not in amps:
                            amps.append(val_code)
            out["local_amplification"] = amps
        else:
            out["degraded"].append("rl_attestato_seismic_unavailable")

        if not out["degraded"]:
            await self.db.set_cache(
                cache_key,
                "rl_seismic",
                "identify_point",
                out,
                ttl_seconds=SEISMIC_POINT_CACHE_TTL_S,
            )
        return out

    async def _lookup_comune_row(
        self,
        *,
        cod_istat: str | None = None,
        comune: str | None = None,
        provincia: str | None = None,
    ) -> tuple[dict[str, Any] | None, bool]:
        """Look up seismic_comuni row, handling legacy 6-digit Subito ISTAT codes cleanly.

        Returns (row, used_legacy_fallback).
        """
        norm_istat = normalize_istat_code(cod_istat)
        if norm_istat:
            row = await self.db.get_seismic_by_istat(norm_istat)
            if row is not None:
                return row, False

        if comune and comune.strip():
            norm_prov = normalize_province_code(provincia)
            row = await self.db.find_seismic_by_comune(comune, provincia=norm_prov)
            if row is not None:
                return row, bool(norm_istat)

            matched = _match_bundled_comune(comune, provincia=norm_prov)
            if matched is not None:
                db_row = await self.db.get_seismic_by_istat(matched["cod_istat"])
                return (db_row or matched), bool(norm_istat)

        return None, False

    async def assess_seismic(
        self,
        *,
        lat: float | None = None,
        lon: float | None = None,
        cod_istat: str | None = None,
        comune: str | None = None,
        provincia: str | None = None,
        allow_border_override: bool = False,
    ) -> SeismicHazard:
        """Assess seismic zone, MPS04 PGA ag (comune & point), and local amplification."""
        if (lat is None) != (lon is None):
            raise ValueError("Provide both lat and lon together, or neither.")
        norm_input_istat = normalize_istat_code(cod_istat)
        clean_comune = comune.strip() if comune and comune.strip() else None
        norm_input_prov = normalize_province_code(provincia)
        if lat is None and not norm_input_istat and not clean_comune:
            raise ValueError("Provide (lat, lon), cod_istat, or comune for seismic assessment.")

        await self.ensure_seeded()

        degraded: list[str] = []
        attributions: list[str] = [
            ATTRIBUTIONS["dpc_seismic"],
            ATTRIBUTIONS["ingv_mps04"],
            ATTRIBUTIONS["rl_opendata"],
        ]

        row, used_legacy = await self._lookup_comune_row(
            cod_istat=norm_input_istat,
            comune=clean_comune,
            provincia=norm_input_prov,
        )
        if used_legacy:
            degraded.append("legacy_istat_resolved_by_name")

        ag_point: float | None = None
        local_amplification: list[str] = []
        rl_zona: str | None = None
        pt: dict[str, Any] | None = None

        if lat is not None and lon is not None:
            lat, lon = validate_lombardia_coords(
                lat, lon, allow_border_override=allow_border_override
            )
            pt = await self._fetch_point_seismic(lat, lon)
            ag_point = pt.get("ag_point")
            local_amplification = list(pt.get("local_amplification") or [])
            rl_zona = _normalize_seismic_zone(pt.get("zona_sism"))
            pt_degraded = list(pt.get("degraded") or [])
            degraded.extend(pt_degraded)
            if (
                not (
                    "rl_peric_sismica_unavailable" in pt_degraded
                    and "rl_attestato_seismic_unavailable" in pt_degraded
                )
                and ATTRIBUTIONS["rl_geoportale"] not in attributions
            ):
                attributions.append(ATTRIBUTIONS["rl_geoportale"])

            # If DPC lookup hadn't matched yet (e.g. coords-only or unmapped legacy ISTAT),
            # try resolving via RL Layer 64 cod_istat or comune name!
            if row is None and (pt.get("cod_istat") or pt.get("comune")):
                row, _ = await self._lookup_comune_row(
                    cod_istat=pt.get("cod_istat"),
                    comune=pt.get("comune"),
                    provincia=norm_input_prov,
                )

        pt_cod_istat = normalize_istat_code(pt.get("cod_istat")) if pt else None
        pt_comune = str(pt.get("comune")).strip() if pt and pt.get("comune") else None

        resolved_cod_istat = row["cod_istat"] if row else (pt_cod_istat or norm_input_istat)
        resolved_comune = row["comune"] if row else (pt_comune or clean_comune)
        resolved_provincia = row["provincia"] if row else norm_input_prov
        resolved_ag_max = row["ag_max"] if row else None

        resolved_zona = _normalize_seismic_zone(row["zona_sismica"] if row else None) or rl_zona
        if not resolved_zona and ag_point is not None:
            resolved_zona = zona_from_ag(ag_point)
            degraded.append("zona_derived_from_point_ag")

        if row is not None:
            source_version = row["source_version"]
        elif rl_zona is not None or pt_cod_istat is not None or pt_comune is not None:
            source_version = "rl-attestato-live"
        else:
            source_version = BUNDLED_SOURCE_VERSION

        zona_desc = SEISMIC_ZONA_DESCRIPTIONS.get(str(resolved_zona)) if resolved_zona else None

        return SeismicHazard(
            lat=lat,
            lon=lon,
            cod_istat=resolved_cod_istat,
            comune=resolved_comune,
            provincia=resolved_provincia,
            zona_sismica=str(resolved_zona) if resolved_zona else None,
            zona_descrizione=zona_desc,
            ag_max_comune=resolved_ag_max,
            ag_point=ag_point,
            local_amplification=local_amplification,
            source_version=source_version,
            degraded_features=degraded,
            attributions=attributions,
        )
