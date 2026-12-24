"""Hydrogeological hazard service: ISPRA IdroGEO v3.3.1 + RL Attestato + ISPRA WMS fallback."""

from __future__ import annotations

import asyncio
import logging
import math
import re
from typing import Any

from case_lombardia_mcp.db import Database
from case_lombardia_mcp.geo_math import validate_lombardia_coords
from case_lombardia_mcp.http_client import HttpClient, RedactedHttpError
from case_lombardia_mcp.lombardia import ATTRIBUTIONS
from case_lombardia_mcp.models import HazardRiskTier, HydroHazard
from case_lombardia_mcp.shared_utils import (
    clean_arcgis_value,
    fold_italian,
    normalize_istat_code,
    pick_arcgis_attr,
)

logger = logging.getLogger(__name__)

IDROGEO_BASE_URL = "https://idrogeo.isprambiente.it/api"
IDROGEO_WMS_URL = "https://idrogeo.isprambiente.it/geoserver/idrogeo/ows"
RL_ATTESTATO_IDENTIFY_URL = (
    "https://www.cartografia.servizirl.it/arcgis2/rest/services/"
    "protciv/attestato_territorio_master/MapServer/identify"
)

# PGRA (4-7), Classe fattibilita geologica (10), IFFI landslides (11-23),
# PAI Art.9 & RME (24-25), Vincolo idrogeologico (29), Paesaggistici (30-36), Valanghe (37-38).
# NOTE: RL PRIM Radon is intentionally NOT queried here (lives in maps/open_meteo.py).
RL_HYDRO_LAYERS = (
    "all:4,5,6,7,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,29,30,31,32,33,34,35,36,37,38"
)

MIN_RADIUS_M = 30
MAX_RADIUS_M = 500
HYDRO_CACHE_TTL_S = 30 * 86400

_POINT_HAZARD_SOURCES: frozenset[str] = frozenset(
    {
        "ispra_idrogeo_point",
        "rl_attestato_territorio",
        "ispra_wms_fallback",
    }
)

_FLOOD_RANK: dict[str, int] = {"P1": 1, "P2": 2, "P3": 3}
_LANDSLIDE_RANK: dict[str, int] = {"AA": 1, "P1": 2, "P2": 3, "P3": 4, "P4": 5}
_ROMAN_TO_RANK: dict[str, int] = {"I": 1, "II": 2, "III": 3, "IV": 4}

_FEASIBILITY_NUMERIC_TRAILING_ZERO_RE = re.compile(r"^([1-4])\.0+$")
_FEASIBILITY_ARABIC_PREFIX_RE = re.compile(
    r"\b(?:classe|cl\.?)\s*([1-4])(?:\.0+)?[°º]?(?:[a-d](?:[_\-.]?\d)?)?(?![a-z0-9])",
    re.IGNORECASE,
)
_FEASIBILITY_ARABIC_LEADING_RE = re.compile(
    r"^\s*([1-4])[°º]?(?:[a-d](?:[_\-.]?\d)?)?(?:\s*[-–—:(,]|$)",
    re.IGNORECASE,
)
_FEASIBILITY_ROMAN_PREFIX_RE = re.compile(
    r"\b(?:classe|cl\.?)\s*(IV|III|II|I)[°º]?(?:[a-d](?:[_\-.]?\d)?)?(?![a-z0-9])",
    re.IGNORECASE,
)
_FEASIBILITY_ROMAN_LEADING_RE = re.compile(
    r"^\s*(IV|III|II|I)[°º]?(?:[a-d](?:[_\-.]?\d)?)?(?:\s*[-–—:(,]|$)",
    re.IGNORECASE,
)

_WMS_LANDSLIDE_KEY_RE = re.compile(
    r"(?:peric|hazard|class|livell|liv_|grado|scenar|pai|fran|sigla)",
    re.IGNORECASE,
)
_WMS_LANDSLIDE_LEVEL_RE = re.compile(r"\b(P[1-4]|AA)\b", re.IGNORECASE)
_WMS_FLOOD_KEY_RE = re.compile(
    r"(?:peric|hazard|class|livell|liv_|grado|scenar|alluvion|idraul|flood|probab|sigla)",
    re.IGNORECASE,
)
_WMS_AVALANCHE_KEY_RE = re.compile(
    r"(?:peric|hazard|class|livell|liv_|grado|scenar|valang|zona|stato|present|attiv|sigla)",
    re.IGNORECASE,
)

_PGRA_FLOOD_ATTR_KEYS: tuple[str, ...] = (
    "scenario di rischio",
    "scenario rischio",
    "codscenar",
    "cod scenar",
    "scenario",
    "pericolosita idraulica",
    "pericolosita",
    "classe di pericolosita",
    "classe pericolosita",
    "classe",
    "livello di pericolosita",
    "livello pericolosita",
    "livello",
    "probabilita",
    "codice scenario",
    "descrizione scenario",
    "descrizione",
)

_WMS_FALSY_VALUES: frozenset[str] = frozenset(
    {
        "",
        "0",
        "0.0",
        "0,0",
        "false",
        "null",
        "none",
        "no",
        "n",
        "assente",
        "nessuna",
        "nessuno",
        "non presente",
        "non classificata",
        "non classificato",
        "non applicabile",
        "n/a",
        "n.d.",
        "nd",
        "-",
        "--",
    }
)
_WMS_ZERO_NUM_RE = re.compile(r"^[+-]?0+(?:[.,]0+)?$")
_WMS_AFFIRMATIVE_VALUES: frozenset[str] = frozenset(
    {
        "1",
        "si",
        "s",
        "yes",
        "y",
        "true",
        "presente",
        "attiva",
        "attivo",
        "pericolo",
    }
)
_WMS_HAZARD_VALUE_RE = re.compile(
    r"\b(?:p[1-4]|aa|h|m|l|elevat[ao]|molto\s+elevat[ao]|alt[ao]|medi[ao]|bass[ao]|scars[ao]|moderat[ao]|alluvion\w*|idraulic\w*|valang\w*|pericol\w*|rischi\w*|zona\s*[a-z0-9]+)\b",
    re.IGNORECASE,
)

_FLOOD_P_TOKEN_RE = re.compile(r"\b(P[1-3])\b", re.IGNORECASE)
_FLOOD_WORD_TOKEN_RE = re.compile(r"\b(elevat[ao]|alt[ao]|medi[ao]|bass[ao]|scars[ao])\b", re.IGNORECASE)
_FLOOD_HML_TOKEN_RE = re.compile(
    r"(?<!\d)(?<!\d\s)(?<!['’])(?<!\.)\b([HML])\b(?!['’])(?!\.)",
    re.IGNORECASE,
)


def _is_wms_falsy(v: Any) -> bool:
    if v is None or v is False:
        return True
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return (not math.isfinite(v)) or v == 0
    if isinstance(v, str):
        s = fold_italian(v)
        if not s or s in _WMS_FALSY_VALUES or _WMS_ZERO_NUM_RE.fullmatch(s):
            return True
    return False


def _is_wms_positive_hazard_value(v: Any) -> bool:
    """Return True iff a non-falsy WMS property value is affirmative, positive numeric, or names a hazard."""
    if _is_wms_falsy(v):
        return False
    if v is True:
        return True
    if isinstance(v, (int, float)):
        return math.isfinite(v) and v > 0
    s = fold_italian(str(v))
    if not s or s in _WMS_FALSY_VALUES or _WMS_ZERO_NUM_RE.fullmatch(s):
        return False
    if s.startswith(("non ", "nessun", "assent", "esclus")):
        return False
    if s in _WMS_AFFIRMATIVE_VALUES:
        return True
    try:
        num = float(s.replace(",", "."))
        return math.isfinite(num) and num > 0
    except ValueError:
        pass
    return bool(_WMS_HAZARD_VALUE_RE.search(s))


def _parse_feasibility_class_rank(raw: Any) -> int:
    """Parse RL geological feasibility class (Arabic 1-4 / subclasses / Roman I-IV) to rank 1..4 (0 if unknown)."""
    if raw is None or isinstance(raw, bool):
        return 0
    if isinstance(raw, float):
        if not math.isfinite(raw) or not raw.is_integer():
            return 0
        text = str(int(raw))
    else:
        text = str(raw).strip()
    if not text:
        return 0
    text = _FEASIBILITY_NUMERIC_TRAILING_ZERO_RE.sub(r"\1", text)

    m = _FEASIBILITY_ARABIC_PREFIX_RE.search(text) or _FEASIBILITY_ARABIC_LEADING_RE.match(text)
    if m:
        return int(m.group(1))

    mr = _FEASIBILITY_ROMAN_PREFIX_RE.search(text) or _FEASIBILITY_ROMAN_LEADING_RE.match(text)
    if mr:
        return _ROMAN_TO_RANK.get(mr.group(1).upper(), 0)

    return 0


def clamp_idrogeo_radius(radius_meter: int) -> int:
    """Strictly clamp IdroGEO radius_meter to [30, 500] (API returns HTTP 400 outside bounds)."""
    return max(MIN_RADIUS_M, min(MAX_RADIUS_M, int(radius_meter)))


def _map_flood_code(raw: Any) -> str | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, float):
        if not math.isfinite(raw) or not raw.is_integer():
            return None
        s = str(int(raw))
    else:
        s = str(raw).strip()
    if not s:
        return None
    su = s.upper()
    mapping = {
        "1": "P1",
        "1.0": "P1",
        "L": "P1",
        "P1": "P1",
        "BASSA": "P1",
        "SCARSA": "P1",
        "2": "P2",
        "2.0": "P2",
        "M": "P2",
        "P2": "P2",
        "MEDIA": "P2",
        "3": "P3",
        "3.0": "P3",
        "H": "P3",
        "P3": "P3",
        "ALTA": "P3",
        "ELEVATA": "P3",
    }
    direct = mapping.get(su)
    if direct:
        return direct

    p_matches = [m.upper() for m in _FLOOD_P_TOKEN_RE.findall(s)]
    if p_matches:
        return max(p_matches, key=lambda x: _FLOOD_RANK[x])

    word_matches: list[str] = []
    for w in _FLOOD_WORD_TOKEN_RE.findall(s):
        wl = w.lower()
        if wl.startswith(("elevat", "alt")):
            word_matches.append("P3")
        elif wl.startswith("medi"):
            word_matches.append("P2")
        elif wl.startswith(("bass", "scars")):
            word_matches.append("P1")
    if word_matches:
        return max(word_matches, key=lambda x: _FLOOD_RANK[x])

    hml_map = {"H": "P3", "M": "P2", "L": "P1"}
    hml_matches = [hml_map[m.upper()] for m in _FLOOD_HML_TOKEN_RE.findall(s)]
    if hml_matches:
        return max(hml_matches, key=lambda x: _FLOOD_RANK[x])

    return None


def _map_landslide_code(raw: Any) -> str | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, float):
        if not math.isfinite(raw) or not raw.is_integer():
            return None
        s = str(int(raw))
    else:
        s = str(raw).strip().upper()
        if re.fullmatch(r"[1-4]\.0+", s):
            s = s.split(".", 1)[0]
    mapping = {
        "AA": "AA",
        "1": "P1",
        "P1": "P1",
        "2": "P2",
        "P2": "P2",
        "3": "P3",
        "P3": "P3",
        "4": "P4",
        "P4": "P4",
    }
    return mapping.get(s)


def _compute_hydro_risk_tier(
    *,
    sources_used: list[str],
    max_flood: str | None,
    max_landslide: str | None,
    iffi_count: int,
    classe_fattibilita: str | None,
    has_avalanche: bool = False,
) -> HazardRiskTier:
    if not any(src in _POINT_HAZARD_SOURCES for src in sources_used):
        return "unknown"
    cf_rank = _parse_feasibility_class_rank(classe_fattibilita)
    if max_landslide == "P4" or max_flood == "P3" or cf_rank >= 4:
        return "very_high"
    if max_landslide == "P3" or max_flood == "P2" or cf_rank == 3 or has_avalanche:
        return "high"
    if (
        max_landslide in ("P2", "P1", "AA")
        or max_flood == "P1"
        or iffi_count > 0
        or cf_rank == 2
    ):
        return "moderate"
    return "low"


class HydroService:
    """Concurrent ISPRA IdroGEO + single-call RL attestato_territorio_master hydro hazard service."""

    def __init__(
        self,
        http: HttpClient,
        db: Database,
        *,
        idrogeo_timeout_s: float | None = None,
    ) -> None:
        self.http = http
        self.settings = http.settings
        self.db = db
        self._idrogeo_timeout_s = idrogeo_timeout_s

    def _effective_idrogeo_timeout(self) -> float:
        if self._idrogeo_timeout_s is not None:
            return float(self._idrogeo_timeout_s)
        return float(self.settings.idrogeo_inner_timeout_s)

    async def _fetch_idrogeo_point(self, lat: float, lon: float, radius: int) -> dict[str, Any]:
        """Fetch ISPRA IdroGEO point check with strict inner timeout."""
        url = f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point"
        params = {
            "center_wkt": f"POINT({lon:.6f} {lat:.6f})",
            "radius_meter": str(radius),
        }
        timeout_s = self._effective_idrogeo_timeout()
        data = await asyncio.wait_for(
            self.http.get_json(url, params=params, timeout=timeout_s),
            timeout=timeout_s,
        )
        if not isinstance(data, dict):
            raise RedactedHttpError("Unexpected IdroGEO point response type", url=url)
        return data

    async def _fetch_idrogeo_comune_stats(
        self,
        cod_com: str,
    ) -> dict[str, Any] | None:
        """Fetch fast (~0.3s) IdroGEO municipality PIR stats."""
        code = normalize_istat_code(cod_com)
        if not code:
            return None
        pir_url = f"{IDROGEO_BASE_URL}/pir/comuni/{code}"
        try:
            pir_res = await self.http.get_json(pir_url, timeout=5.0)
        except RedactedHttpError:
            return None
        return pir_res if isinstance(pir_res, dict) and pir_res else None

    async def _fetch_rl_attestato_hydro(self, lat: float, lon: float) -> list[dict[str, Any]]:
        """Single-call Regione Lombardia attestato_territorio_master/MapServer/identify."""
        params = {
            "geometry": f"{lon:.6f},{lat:.6f}",
            "geometryType": "esriGeometryPoint",
            "sr": "4326",
            "layers": RL_HYDRO_LAYERS,
            "tolerance": "2",
            "mapExtent": f"{lon - 0.01:.6f},{lat - 0.01:.6f},{lon + 0.01:.6f},{lat + 0.01:.6f}",
            "imageDisplay": "400,400,96",
            "returnGeometry": "false",
            "f": "json",
        }
        data = await self.http.get_json(
            RL_ATTESTATO_IDENTIFY_URL,
            params=params,
            allow_text_plain_json=True,
        )
        if not isinstance(data, dict) or data.get("error"):
            err_msg = data.get("error") if isinstance(data, dict) else "invalid response"
            raise RedactedHttpError(
                f"RL attestato_territorio_master identify error: {err_msg}",
                url=RL_ATTESTATO_IDENTIFY_URL,
            )
        results = data.get("results")
        return results if isinstance(results, list) else []

    async def _fetch_ispra_wms_fallback(self, lat: float, lon: float) -> list[dict[str, Any]]:
        """Fallback 0m exact-point ISPRA GeoServer WMS 1.3.0 EPSG:4326 (lat,lon) JSON check."""
        delta = 0.0002
        bbox = f"{lat - delta:.6f},{lon - delta:.6f},{lat + delta:.6f},{lon + delta:.6f}"
        layers = (
            "idrogeo:pericolosita_alluvioni,"
            "idrogeo:pericolosita_frane,"
            "idrogeo:idrogeo_valanghe_pericolosita"
        )
        params = {
            "SERVICE": "WMS",
            "VERSION": "1.3.0",
            "REQUEST": "GetFeatureInfo",
            "LAYERS": layers,
            "QUERY_LAYERS": layers,
            "STYLES": ",,",
            "CRS": "EPSG:4326",
            "BBOX": bbox,
            "WIDTH": "101",
            "HEIGHT": "101",
            "I": "50",
            "J": "50",
            "INFO_FORMAT": "application/json",
            "FEATURE_COUNT": "10",
        }
        data = await self.http.get_json(
            IDROGEO_WMS_URL,
            params=params,
            allow_text_plain_json=True,
        )
        if not isinstance(data, dict):
            raise RedactedHttpError(
                f"ISPRA WMS fallback returned unexpected payload type: {type(data).__name__}",
                url=IDROGEO_WMS_URL,
            )
        if data.get("exceptions"):
            raise RedactedHttpError(
                f"ISPRA WMS fallback returned ServiceException: {data.get('exceptions')}",
                url=IDROGEO_WMS_URL,
            )
        features = data.get("features")
        if not isinstance(features, list):
            raise RedactedHttpError(
                "ISPRA WMS fallback response missing 'features' list",
                url=IDROGEO_WMS_URL,
            )
        return [feat for feat in features if isinstance(feat, dict)]

    async def assess_hydro(
        self,
        lat: float,
        lon: float,
        *,
        radius_meter: int = 50,
        cod_com: str | None = None,
        allow_border_override: bool = False,
    ) -> HydroHazard:
        """Assess flood, landslide, geological feasibility, and constraints for (lat, lon)."""
        lat, lon = validate_lombardia_coords(
            lat, lon, allow_border_override=allow_border_override
        )
        radius = clamp_idrogeo_radius(radius_meter)
        cod_key = normalize_istat_code(cod_com) or ""
        cache_key = f"v1:hydro:{lat:.4f},{lon:.4f}:r{radius}:{cod_key}"

        cached = await self.db.get_cache(cache_key)
        if isinstance(cached, dict):
            return HydroHazard.model_validate(cached)

        idrogeo_res, rl_res = await asyncio.gather(
            self._fetch_idrogeo_point(lat, lon, radius),
            self._fetch_rl_attestato_hydro(lat, lon),
            return_exceptions=True,
        )
        for res in (idrogeo_res, rl_res):
            if isinstance(res, BaseException) and not isinstance(res, Exception):
                raise res

        flood_levels: set[str] = set()
        landslide_levels: set[str] = set()
        iffi_landslides: list[dict[str, Any]] = []
        historical_events_count = 0
        vincoli: list[str] = []
        sources_used: list[str] = []
        degraded: list[str] = []
        attributions: list[str] = []

        comune_name: str | None = None
        resolved_cod_istat: str | None = cod_key or None
        bacino: str | None = None
        classe_fatt: str | None = None
        classe_fatt_rank = 0
        classe_fatt_info: str | None = None
        municipality_stats: dict[str, Any] | None = None
        has_avalanche = False
        idrogeo_timed_out = False

        # Process ISPRA IdroGEO point result
        if isinstance(idrogeo_res, dict):
            sources_used.append("ispra_idrogeo_point")
            if ATTRIBUTIONS["ispra_idrogeo"] not in attributions:
                attributions.append(ATTRIBUTIONS["ispra_idrogeo"])

            norm_cod = normalize_istat_code(idrogeo_res.get("cod_com"))
            if norm_cod:
                resolved_cod_istat = norm_cod
            if idrogeo_res.get("nome_com"):
                comune_name = str(idrogeo_res["nome_com"]).strip()
            if idrogeo_res.get("nome_adbd"):
                bacino = str(idrogeo_res["nome_adbd"]).strip()

            for code in idrogeo_res.get("pericolosita_idraulica") or []:
                mapped = _map_flood_code(code)
                if mapped:
                    flood_levels.add(mapped)

            for code in idrogeo_res.get("pericolosita_frane") or []:
                mapped = _map_landslide_code(code)
                if mapped:
                    landslide_levels.add(mapped)

            for frana in idrogeo_res.get("elenco_frane") or []:
                if isinstance(frana, dict):
                    iffi_landslides.append(frana)

            events = idrogeo_res.get("elenco_eventi") or []
            if isinstance(events, list):
                historical_events_count = len(events)
        elif isinstance(idrogeo_res, (TimeoutError, asyncio.TimeoutError)):
            idrogeo_timed_out = True
            degraded.append("idrogeo_point_timeout")
        else:
            msg = str(idrogeo_res).lower()
            if isinstance(idrogeo_res, RedactedHttpError) and (
                "timeout" in msg or "timed out" in msg
            ):
                idrogeo_timed_out = True
                degraded.append("idrogeo_point_timeout")
            else:
                degraded.append("idrogeo_point_unavailable")

        # Process single-call RL attestato_territorio_master result
        if isinstance(rl_res, list):
            sources_used.append("rl_attestato_territorio")
            if ATTRIBUTIONS["rl_geoportale"] not in attributions:
                attributions.append(ATTRIBUTIONS["rl_geoportale"])

            for item in rl_res:
                if not isinstance(item, dict):
                    continue
                layer_id = item.get("layerId")
                layer_name = str(item.get("layerName") or "").strip()
                attrs = item.get("attributes") or {}

                if layer_id in (4, 5, 6, 7):
                    mapped_pgra: str | None = None
                    for key in _PGRA_FLOOD_ATTR_KEYS:
                        attr_val = pick_arcgis_attr(attrs, key)
                        if attr_val is not None:
                            mapped_pgra = _map_flood_code(attr_val)
                            if mapped_pgra:
                                break
                    if not mapped_pgra:
                        mapped_pgra = _map_flood_code(clean_arcgis_value(item.get("value")))
                    if mapped_pgra:
                        flood_levels.add(mapped_pgra)
                elif layer_id == 10:
                    cf = pick_arcgis_attr(
                        attrs,
                        "classe fattibilita",
                        "classe di fattibilita",
                        "classe fattibilita geologica",
                        "classe",
                    )
                    if cf is None:
                        cf = clean_arcgis_value(item.get("value"))
                    cf_info = pick_arcgis_attr(
                        attrs,
                        "info classe di fattibilita",
                        "info classe fattibilita",
                        "info classe fattib",
                        "descrizione",
                    )
                    if cf:
                        cf_str = str(cf).strip()
                        cf_rank = _parse_feasibility_class_rank(cf_str)
                        if classe_fatt is None or cf_rank > classe_fatt_rank:
                            classe_fatt = cf_str
                            classe_fatt_rank = cf_rank
                            classe_fatt_info = str(cf_info).strip() if cf_info else None
                        elif cf_rank == classe_fatt_rank and not classe_fatt_info and cf_info:
                            classe_fatt_info = str(cf_info).strip()
                    elif cf_info and not classe_fatt_info:
                        classe_fatt_info = str(cf_info).strip()
                elif isinstance(layer_id, int) and 11 <= layer_id <= 23:
                    id_frana = pick_arcgis_attr(
                        attrs,
                        "id frana",
                        "cod frana",
                        "codice frana",
                        "codice",
                    ) or clean_arcgis_value(item.get("value"))
                    tipo_mov = pick_arcgis_attr(
                        attrs,
                        "tipo mov",
                        "tipo movimento",
                        "tipo di movimento",
                        "tipologia movimento",
                        "movimento",
                        "tipologia",
                    )
                    entry = {
                        "source": "rl_iffi",
                        "layer_id": layer_id,
                        "layer_name": layer_name,
                        "id_frana": id_frana,
                        "tipo_movimento": tipo_mov,
                    }
                    iffi_landslides.append(entry)
                elif layer_id == 24:
                    landslide_levels.add("P3")
                    label = "Dissesti PAI - Articolo 9"
                    if label not in vincoli:
                        vincoli.append(label)
                elif layer_id == 25:
                    landslide_levels.add("P4")
                    label = "PAI Aree a Rischio Molto Elevato"
                    if label not in vincoli:
                        vincoli.append(label)
                elif layer_id == 29:
                    label = "Vincolo idrogeologico"
                    if label not in vincoli:
                        vincoli.append(label)
                elif isinstance(layer_id, int) and 30 <= layer_id <= 36:
                    label = layer_name or "Vincolo paesaggistico"
                    if label not in vincoli:
                        vincoli.append(label)
                elif layer_id in (37, 38):
                    has_avalanche = True
                    label = "Pericolo valanghe"
                    if label not in vincoli:
                        vincoli.append(label)
        else:
            # RL attestato failed -> trigger conditional ISPRA GeoServer WMS fallback ONLY here!
            degraded.append("rl_attestato_unavailable")
            try:
                wms_features = await self._fetch_ispra_wms_fallback(lat, lon)
                sources_used.append("ispra_wms_fallback")
                if ATTRIBUTIONS["ispra_idrogeo"] not in attributions:
                    attributions.append(ATTRIBUTIONS["ispra_idrogeo"])

                for feat in wms_features:
                    props = feat.get("properties")
                    if not isinstance(props, dict):
                        continue
                    feat_id = str(feat.get("id") or "").lower()
                    for k, v in props.items():
                        if _is_wms_falsy(v):
                            continue
                        kl = str(k).lower()
                        vl = str(v).lower()
                        if "scenariop3" in kl or ("idraulica" in vl and "p3" in vl):
                            if _is_wms_positive_hazard_value(v):
                                flood_levels.add("P3")
                        elif "scenariop2" in kl or ("idraulica" in vl and "p2" in vl):
                            if _is_wms_positive_hazard_value(v):
                                flood_levels.add("P2")
                        elif "scenariop1" in kl or ("idraulica" in vl and "p1" in vl):
                            if _is_wms_positive_hazard_value(v):
                                flood_levels.add("P1")
                        elif ("frane" in feat_id or "frana" in kl) and _WMS_LANDSLIDE_KEY_RE.search(kl):
                            matched_ls = False
                            for match in _WMS_LANDSLIDE_LEVEL_RE.finditer(str(v)):
                                landslide_levels.add(match.group(1).upper())
                                matched_ls = True
                            if not matched_ls:
                                mapped_ls = _map_landslide_code(v)
                                if mapped_ls:
                                    landslide_levels.add(mapped_ls)
                        elif (
                            ("valang" in feat_id and _WMS_AVALANCHE_KEY_RE.search(kl))
                            or "valang" in kl
                        ):
                            if _is_wms_positive_hazard_value(v):
                                has_avalanche = True
                                if "Pericolo valanghe" not in vincoli:
                                    vincoli.append("Pericolo valanghe")
                        elif (
                            ("alluvion" in feat_id and _WMS_FLOOD_KEY_RE.search(kl))
                            or "alluvion" in kl
                            or "idraul" in kl
                            or (
                                "scenar" in kl
                                and "frane" not in feat_id
                                and "valang" not in feat_id
                            )
                        ):
                            mapped = _map_flood_code(v)
                            if mapped:
                                flood_levels.add(mapped)
            except RedactedHttpError as exc:
                logger.warning("ISPRA GeoServer WMS fallback failed: %s", exc)
                degraded.append("ispra_wms_fallback_unavailable")

        # Enrich with municipality-level PIR stats when cod_com is known
        if resolved_cod_istat:
            pir_com = await self._fetch_idrogeo_comune_stats(resolved_cod_istat)
            if pir_com:
                municipality_stats = pir_com
                sources_used.append("ispra_idrogeo_comune")
                if ATTRIBUTIONS["ispra_idrogeo"] not in attributions:
                    attributions.append(ATTRIBUTIONS["ispra_idrogeo"])
                if not comune_name:
                    c_name = pir_com.get("comune") or pir_com.get("nome_com")
                    if c_name:
                        comune_name = str(c_name).strip()

        sorted_floods = sorted(flood_levels, key=lambda x: _FLOOD_RANK.get(x, 0))
        sorted_landslides = sorted(landslide_levels, key=lambda x: _LANDSLIDE_RANK.get(x, 0))
        max_flood = sorted_floods[-1] if sorted_floods else None
        max_landslide = sorted_landslides[-1] if sorted_landslides else None

        risk_tier = _compute_hydro_risk_tier(
            sources_used=sources_used,
            max_flood=max_flood,
            max_landslide=max_landslide,
            iffi_count=len(iffi_landslides),
            classe_fattibilita=classe_fatt,
            has_avalanche=has_avalanche,
        )

        hazard = HydroHazard(
            lat=lat,
            lon=lon,
            radius_meter=radius,
            comune=comune_name,
            cod_istat=resolved_cod_istat,
            bacino=bacino,
            flood_hazard_levels=sorted_floods,
            max_flood_level=max_flood,
            landslide_hazard_levels=sorted_landslides,
            max_landslide_level=max_landslide,
            iffi_landslides_count=len(iffi_landslides),
            iffi_landslides=iffi_landslides,
            historical_events_count=historical_events_count,
            classe_fattibilita_geologica=classe_fatt,
            classe_fattibilita_info=classe_fatt_info,
            vincoli=vincoli,
            municipality_stats=municipality_stats,
            risk_tier=risk_tier,
            sources_used=sources_used,
            degraded_features=degraded,
            attributions=attributions,
        )

        # Cache only when at least one point-level source succeeded and no transient outage/timeout occurred
        has_point_source = any(src in _POINT_HAZARD_SOURCES for src in sources_used)
        has_transient_outage = any(
            flag.endswith(("_unavailable", "_timeout")) for flag in degraded
        )
        if has_point_source and not idrogeo_timed_out and not has_transient_outage:
            await self.db.set_cache(
                cache_key,
                "hydro",
                "assess_hydro",
                hazard.model_dump(),
                ttl_seconds=HYDRO_CACHE_TTL_S,
            )

        return hazard
