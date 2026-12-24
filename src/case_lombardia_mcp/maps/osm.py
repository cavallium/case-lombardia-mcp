"""OpenStreetMap geospatial client: Nominatim, Overpass 4-mirror failover, airports, Valhalla/FOSSGIS OSRM."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Mapping, Sequence
from typing import Any, cast

from case_lombardia_mcp.config import (
    EXCLUDED_TPL_MCP,
    LOMBARDIA_NOMINATIM_VIEWBOX,
)
from case_lombardia_mcp.geo_math import (
    haversine_m,
    initial_bearing_deg,
    point_in_ring,
    point_to_polyline_distance_m,
    validate_lombardia_coords,
)
from case_lombardia_mcp.http_client import HttpClient, RedactedHttpError, make_cache_key
from case_lombardia_mcp.lombardia import ATTRIBUTIONS, LOMBARDIA_AIRPORTS, resolve_province
from case_lombardia_mcp.models import (
    CommuteLeg,
    CommuteMatrixResult,
    CommuteMode,
    CoordPrecision,
    GeoPoint,
    NeighborhoodAudit,
)

logger = logging.getLogger(__name__)

NOMINATIM_BASE_URL = "https://nominatim.openstreetmap.org"
VALHALLA_BASE_URL = "https://valhalla1.openstreetmap.de"
FOSSGIS_OSRM_BASE_URL = "https://routing.openstreetmap.de"

OVERPASS_MIRRORS: tuple[str, ...] = (
    "https://overpass-api.de/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)

NOMINATIM_CACHE_TTL_S = 90 * 86_400  # 90 days
OVERPASS_CACHE_TTL_S = 30 * 86_400  # 30 days
ROUTING_CACHE_TTL_S = 24 * 3_600  # 24 hours
# Max 3-decimal grid-snap diagonal offset at 45.5°N is ~68m; pad Overpass bbox by 75m.
OVERPASS_GRID_SNAP_PAD_M = 75


def _is_cacheable_nominatim(data: Any) -> bool:
    return isinstance(data, list) or (isinstance(data, dict) and "error" not in data)

_ALLOWED_COMMUTE_MODES: frozenset[str] = frozenset({"drive", "bike", "walk"})
_TRANSIT_ALIASES: frozenset[str] = frozenset(
    {
        "transit",
        "public_transit",
        "public_transport",
        "tpl",
        "train",
        "bus",
        "metro",
        "subway",
        "tram",
        "rail",
    }
)

_VALHALLA_COSTING: dict[CommuteMode, str] = {
    "drive": "auto",
    "walk": "pedestrian",
    "bike": "bicycle",
}

_FOSSGIS_OSRM_PROFILES: dict[CommuteMode, tuple[str, str]] = {
    "drive": ("routed-car", "driving"),
    "walk": ("routed-foot", "foot"),
    "bike": ("routed-bike", "bike"),
}

_AMENITY_CATEGORIES: tuple[str, ...] = (
    "supermarket_grocery",
    "pharmacy_clinic",
    "park_green",
    "school",
    "ev_charging",
    "cycleway",
)

_NUISANCE_CATEGORIES: tuple[str, ...] = (
    "motorway_trunk",
    "primary_road",
    "heavy_rail",
    "tram",
    "nightclub",
    "bar_pub",
    "industrial_landfill",
    "power_infra",
)


def validate_commute_mode(mode: str) -> CommuteMode:
    """Validate commute mode strictly to drive/bike/walk; reject transit pointing to tpl-lombardia-mcp."""
    if not isinstance(mode, str) or not mode.strip():
        raise ValueError(
            f"Invalid commute mode {mode!r}. Allowed modes: 'drive', 'bike', 'walk'. "
            f"(For Lombardia public transit / TPL use {EXCLUDED_TPL_MCP}.)"
        )
    normalized = mode.strip().lower()
    if normalized in _ALLOWED_COMMUTE_MODES:
        return cast(CommuteMode, normalized)
    if normalized in _TRANSIT_ALIASES:
        raise ValueError(
            f"Commute mode {mode!r} is not supported: public transit / TPL / ATM / Trenord routing "
            f"is strictly out of scope for case-lombardia-mcp. Use {EXCLUDED_TPL_MCP} instead."
        )
    raise ValueError(
        f"Unsupported commute mode {mode!r}. Allowed modes: 'drive', 'bike', 'walk'. "
        f"(For Lombardia public transit / TPL use {EXCLUDED_TPL_MCP}.)"
    )


def parse_nominatim_address(address: Mapping[str, Any]) -> dict[str, str | None]:
    """Parse Nominatim address dict with the verified Milan/Rodano precedence fix.

    Precedence:
      - comune: city > town > village > hamlet > municipality
      - quartiere: quarter > neighbourhood > suburb
    """
    comune = (
        address.get("city")
        or address.get("town")
        or address.get("village")
        or address.get("hamlet")
        or address.get("municipality")
    )
    quartiere = address.get("quarter") or address.get("neighbourhood") or address.get("suburb")
    street = (
        address.get("road")
        or address.get("pedestrian")
        or address.get("footway")
        or address.get("square")
    )
    house_number = address.get("house_number")
    postcode = address.get("postcode")

    provincia: str | None = None
    iso_lvl6 = address.get("ISO3166-2-lvl6")
    if isinstance(iso_lvl6, str) and "-" in iso_lvl6:
        candidate = iso_lvl6.split("-", 1)[1].strip().upper()
        prov_info = resolve_province(candidate)
        if prov_info is not None:
            provincia = prov_info.sigla
    if provincia is None:
        for key in ("county", "province", "state_district"):
            val = address.get(key)
            if isinstance(val, str) and val.strip():
                prov_info = resolve_province(val)
                if prov_info is not None:
                    provincia = prov_info.sigla
                    break

    return {
        "comune": str(comune) if comune else None,
        "quartiere": str(quartiere) if quartiere else None,
        "provincia": provincia,
        "street": str(street) if street else None,
        "house_number": str(house_number) if house_number else None,
        "postcode": str(postcode) if postcode else None,
    }


def _nominatim_precision(item: Mapping[str, Any], parsed: Mapping[str, str | None]) -> CoordPrecision:
    addresstype = str(item.get("addresstype") or "").lower()
    if parsed.get("house_number") or addresstype in {"building", "house"}:
        return "exact"
    if parsed.get("street") or addresstype in {"road", "residential", "pedestrian"}:
        return "approximate"
    return "centroid"


def _angular_diff_deg(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def evaluate_airport_exposure(lat: float, lon: float) -> list[dict[str, Any]]:
    """Evaluate static Lombardia 5-airport noise-corridor exposure in <0.1ms (zero network)."""
    exposures: list[dict[str, Any]] = []
    for airport in LOMBARDIA_AIRPORTS:
        dist_km = haversine_m(airport.lat, airport.lon, lat, lon) / 1000.0
        bearing = initial_bearing_deg(airport.lat, airport.lon, lat, lon)
        min_angle = min(_angular_diff_deg(bearing, h) for h in airport.runway_headings_deg)
        aligned = min_angle <= 20.0

        tier: str | None = None
        if dist_km <= airport.high_noise_radius_km:
            tier = "high"
        elif dist_km <= airport.moderate_noise_radius_km or (
            aligned and dist_km <= airport.moderate_noise_radius_km * 1.25
        ):
            tier = "moderate"

        if tier is not None:
            exposures.append(
                {
                    "airport_code": airport.code,
                    "icao": airport.icao,
                    "airport_name": airport.name,
                    "distance_km": round(dist_km, 2),
                    "bearing_deg": round(bearing, 1),
                    "runway_alignment_deg": round(min_angle, 1),
                    "aligned_with_runway": aligned,
                    "exposure_tier": tier,
                    "notes": airport.notes,
                }
            )

    exposures.sort(key=lambda item: float(item["distance_km"]))
    return exposures


def compute_quietness_score(
    nearest_nuisances_m: Mapping[str, float],
    bars_pubs_within_150m: int,
    airport_exposure: Sequence[Mapping[str, Any]],
) -> tuple[float, list[dict[str, Any]]]:
    """Compute deterministic 0-100 Quietness Score from road, rail, nightlife, industrial, power, and airport noise penalties."""
    score = 100.0
    penalties: list[dict[str, Any]] = []

    def _penalize(factor: str, points: float, detail: str) -> None:
        nonlocal score
        score -= points
        penalties.append({"factor": factor, "penalty": points, "detail": detail})

    motorway = nearest_nuisances_m.get("motorway_trunk")
    if motorway is not None:
        if motorway < 100.0:
            _penalize("motorway_trunk", 35.0, f"Motorway/trunk road at {motorway:.0f}m (<100m)")
        elif motorway < 250.0:
            _penalize("motorway_trunk", 20.0, f"Motorway/trunk road at {motorway:.0f}m (100-250m)")
        elif motorway <= 500.0:
            _penalize("motorway_trunk", 8.0, f"Motorway/trunk road at {motorway:.0f}m (250-500m)")

    primary = nearest_nuisances_m.get("primary_road")
    if primary is not None:
        if primary < 50.0:
            _penalize("primary_road", 15.0, f"Primary arterial road at {primary:.0f}m (<50m)")
        elif primary <= 120.0:
            _penalize("primary_road", 6.0, f"Primary arterial road at {primary:.0f}m (50-120m)")

    rail = nearest_nuisances_m.get("heavy_rail")
    if rail is not None:
        if rail < 80.0:
            _penalize("heavy_rail", 30.0, f"Heavy/light rail track at {rail:.0f}m (<80m)")
        elif rail < 200.0:
            _penalize("heavy_rail", 15.0, f"Heavy/light rail track at {rail:.0f}m (80-200m)")
        elif rail <= 350.0:
            _penalize("heavy_rail", 5.0, f"Heavy/light rail track at {rail:.0f}m (200-350m)")

    tram = nearest_nuisances_m.get("tram")
    if tram is not None and tram < 40.0:
        _penalize("tram", 12.0, f"Surface tram track at {tram:.0f}m (<40m)")

    nightclub = nearest_nuisances_m.get("nightclub")
    if nightclub is not None and nightclub < 150.0:
        _penalize("nightclub", 25.0, f"Nightclub at {nightclub:.0f}m (<150m)")

    if bars_pubs_within_150m >= 5:
        _penalize("nightlife_density", 20.0, f"{bars_pubs_within_150m} bars/pubs within 150m (>=5)")
    elif bars_pubs_within_150m >= 3:
        _penalize("nightlife_density", 10.0, f"{bars_pubs_within_150m} bars/pubs within 150m (3-4)")

    industrial = nearest_nuisances_m.get("industrial_landfill")
    if industrial is not None:
        if industrial < 200.0:
            _penalize(
                "industrial_landfill",
                25.0,
                f"Industrial/railway/landfill/quarry landuse at {industrial:.0f}m (<200m)",
            )
        elif industrial <= 500.0:
            _penalize(
                "industrial_landfill",
                12.0,
                f"Industrial/railway/landfill/quarry landuse at {industrial:.0f}m (200-500m)",
            )

    power = nearest_nuisances_m.get("power_infra")
    if power is not None and power < 100.0:
        _penalize("power_infra", 15.0, f"High-voltage power line/substation at {power:.0f}m (<100m)")

    tiers = {str(a.get("exposure_tier", "")).lower() for a in airport_exposure}
    if "high" in tiers:
        closest = next(a for a in airport_exposure if str(a.get("exposure_tier", "")).lower() == "high")
        _penalize(
            "airport_corridor",
            30.0,
            f"High aviation noise corridor: {closest.get('airport_code')} ({closest.get('distance_km')} km)",
        )
    elif "moderate" in tiers:
        closest = next(
            a for a in airport_exposure if str(a.get("exposure_tier", "")).lower() == "moderate"
        )
        _penalize(
            "airport_corridor",
            12.0,
            f"Moderate aviation noise corridor: {closest.get('airport_code')} ({closest.get('distance_km')} km)",
        )

    return round(max(0.0, min(100.0, score)), 1), penalties


def compute_walkability_score(
    amenity_counts: Mapping[str, int],
    nearest_amenities_m: Mapping[str, float],
) -> float:
    """Compute deterministic 0-100 Walkability Score from nearby amenity counts and distances with per-category caps.

    Category caps sum to 100:
      - supermarket_grocery: 25
      - pharmacy_clinic:     15
      - park_green:          25
      - school:              10
      - ev_charging:         10
      - cycleway:            15
    """
    total = 0.0

    def _score_cat(
        key: str,
        cap: float,
        near_thresh: float,
        mid_thresh: float | None,
        near_base: float,
        mid_base: float,
        far_base: float,
        per_item: float,
        count_cap: float,
    ) -> float:
        count = int(amenity_counts.get(key, 0) or 0)
        if count <= 0:
            return 0.0
        dist = nearest_amenities_m.get(key)
        if dist is not None and dist <= near_thresh:
            base = near_base
        elif dist is not None and mid_thresh is not None and dist <= mid_thresh:
            base = mid_base
        else:
            base = far_base
        return min(cap, base + min(count_cap, count * per_item))

    total += _score_cat("supermarket_grocery", 25.0, 250.0, 500.0, 15.0, 11.0, 7.0, 2.5, 10.0)
    total += _score_cat("pharmacy_clinic", 15.0, 300.0, 550.0, 10.0, 7.0, 4.0, 2.0, 5.0)
    total += _score_cat("park_green", 25.0, 250.0, 500.0, 15.0, 10.0, 6.0, 2.5, 10.0)
    total += _score_cat("school", 10.0, 400.0, None, 6.0, 6.0, 3.0, 2.0, 4.0)
    total += _score_cat("ev_charging", 10.0, 400.0, None, 6.0, 6.0, 3.0, 2.0, 4.0)
    total += _score_cat("cycleway", 15.0, 300.0, 550.0, 9.0, 6.0, 3.0, 2.0, 6.0)

    return round(max(0.0, min(100.0, total)), 1)


def build_overpass_query(lat: float, lon: float, radius_m: int, timeout_s: int = 14) -> str:
    """Build the live-verified [bbox:s,w,n,e] Overpass QL query for amenities + nuisances."""
    dlat = radius_m / 111_320.0
    dlon = radius_m / (111_320.0 * max(0.2, math.cos(math.radians(lat))))
    south = lat - dlat
    west = lon - dlon
    north = lat + dlat
    east = lon + dlon
    t = max(3, min(15, int(timeout_s)))
    return (
        f"[out:json][timeout:{t}][bbox:{south:.6f},{west:.6f},{north:.6f},{east:.6f}];\n"
        "(\n"
        '  node["shop"~"^(supermarket|convenience|bakery|greengrocer)$"];\n'
        '  node["amenity"~"^(pharmacy|school|kindergarten|hospital|clinic|doctors|charging_station)$"];\n'
        '  node["amenity"~"^(bar|pub|nightclub|biergarten)$"];\n'
        '  node["power"="substation"];\n'
        ");\n"
        "out tags center;\n"
        "(\n"
        '  way["shop"="supermarket"];\n'
        '  way["amenity"~"^(school|hospital)$"];\n'
        '  way["leisure"~"^(park|garden|playground)$"];\n'
        '  relation["leisure"~"^(park|garden)$"];\n'
        '  way["highway"="cycleway"];\n'
        '  way["highway"~"^(motorway|motorway_link|trunk|trunk_link|primary)$"];\n'
        '  way["railway"~"^(rail|light_rail|tram)$"];\n'
        '  way["landuse"~"^(industrial|railway|landfill|quarry)$"];\n'
        '  relation["landuse"~"^(industrial|railway|landfill|quarry)$"];\n'
        '  way["power"="line"];\n'
        '  way["power"="substation"];\n'
        ");\n"
        "out tags geom;"
    )


def _has_overpass_error_remark(payload: Mapping[str, Any]) -> str | None:
    """Return stripped Overpass remark string when present (Overpass runtime error/timeout)."""
    remark = payload.get("remark")
    if isinstance(remark, str):
        cleaned = remark.strip()
        return cleaned if cleaned else None
    if remark:
        return str(remark)
    return None


def _is_area_element(tags: Mapping[str, Any] | None) -> bool:
    """Return True only when OSM tags represent an area/polygon, never linear roads/rails/lines."""
    if not isinstance(tags, Mapping):
        return False
    highway = str(tags.get("highway") or "").strip().lower()
    railway = str(tags.get("railway") or "").strip().lower()
    power = str(tags.get("power") or "").strip().lower()
    if highway or railway or power == "line":
        return False
    area_tag = str(tags.get("area") or "").strip().lower()
    if area_tag == "no":
        return False
    return bool(
        tags.get("landuse")
        or tags.get("leisure")
        or tags.get("shop")
        or tags.get("amenity")
        or power == "substation"
        or area_tag == "yes"
    )


def _parse_geom_vertex(pt: Any) -> tuple[float, float] | None:
    if pt is None:
        return None
    try:
        if isinstance(pt, Mapping):
            lat_v = float(pt["lat"])
            lon_v = float(pt["lon"])
        elif isinstance(pt, Sequence) and not isinstance(pt, (str, bytes)) and len(pt) >= 2:
            lat_v = float(pt[0])
            lon_v = float(pt[1])
        else:
            return None
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    if not (math.isfinite(lat_v) and math.isfinite(lon_v)):
        return None
    return lat_v, lon_v


def _extract_geom_segments(
    geom: Sequence[Any],
) -> tuple[list[list[tuple[float, float]]], bool]:
    """Split Overpass geometry into contiguous valid vertex runs, tracking dropped/None vertices."""
    segments: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    had_invalid = False
    for pt in geom:
        parsed = _parse_geom_vertex(pt)
        if parsed is None:
            had_invalid = True
            if current:
                segments.append(current)
                current = []
        else:
            current.append(parsed)
    if current:
        segments.append(current)
    return segments, had_invalid


def _split_closed_subloops(
    chain: list[tuple[float, float]],
    closed: list[list[tuple[float, float]]],
) -> list[tuple[float, float]]:
    """Split off closed sub-loops (len >= 4) formed by a repeated vertex, returning the remainder."""
    while True:
        seen: dict[tuple[float, float], int] = {}
        split_at: tuple[int, int] | None = None
        for idx, pt in enumerate(chain):
            prev = seen.get(pt)
            if prev is not None and idx - prev >= 3:
                split_at = (prev, idx)
                break
            seen[pt] = idx
        if split_at is None:
            return chain
        start, end = split_at
        closed.append(chain[start : end + 1])
        chain = chain[:start] + chain[end:]


def _collect_closed_rings(
    intact_ways: Sequence[list[tuple[float, float]]],
) -> list[list[tuple[float, float]]]:
    """Collect already-closed rings and stitch open ways into closed multipolygon rings."""
    closed: list[list[tuple[float, float]]] = []
    open_ways: list[list[tuple[float, float]]] = []
    for way in intact_ways:
        if len(way) >= 4 and way[0] == way[-1]:
            closed.append(way)
        elif len(way) >= 2:
            open_ways.append(list(way))

    while open_ways:
        chain = _split_closed_subloops(open_ways.pop(0), closed)
        progressed = True
        while progressed and len(chain) >= 2 and chain[0] != chain[-1]:
            progressed = False
            endpoints = {chain[0], chain[-1]}
            chosen_idx: int | None = None
            # Prefer candidates that directly close the current ring before extending.
            for idx, cand in enumerate(open_ways):
                if {cand[0], cand[-1]} == endpoints and len(chain) + len(cand) - 1 >= 4:
                    chosen_idx = idx
                    break
            if chosen_idx is None:
                for idx, cand in enumerate(open_ways):
                    if cand[0] in endpoints or cand[-1] in endpoints:
                        chosen_idx = idx
                        break
            if chosen_idx is None:
                break

            cand = open_ways.pop(chosen_idx)
            if cand[0] == chain[-1]:
                chain.extend(cand[1:])
            elif cand[-1] == chain[-1]:
                chain.extend(reversed(cand[:-1]))
            elif cand[-1] == chain[0]:
                chain = cand[:-1] + chain
            elif cand[0] == chain[0]:
                chain = list(reversed(cand[1:])) + chain
            chain = _split_closed_subloops(chain, closed)
            progressed = True

        if len(chain) >= 4 and chain[0] == chain[-1]:
            closed.append(chain)

    return closed


def _extract_element_coords(element: Mapping[str, Any]) -> tuple[float, float] | None:
    if "lat" in element and "lon" in element:
        try:
            return float(element["lat"]), float(element["lon"])
        except (TypeError, ValueError):
            return None
    center = element.get("center")
    if isinstance(center, Mapping) and "lat" in center and "lon" in center:
        try:
            return float(center["lat"]), float(center["lon"])
        except (TypeError, ValueError):
            return None
    return None


def _element_distance_m(lat: float, lon: float, element: Mapping[str, Any]) -> float | None:
    """Compute shortest distance from (lat, lon) to an Overpass node/way/relation using geometry."""
    raw_tags = element.get("tags")
    is_area = _is_area_element(raw_tags if isinstance(raw_tags, Mapping) else None)

    geom = element.get("geometry")
    if isinstance(geom, Sequence) and not isinstance(geom, (str, bytes)) and geom:
        segments, had_invalid = _extract_geom_segments(geom)
        if segments:
            if is_area and not had_invalid and len(segments) == 1:
                pts = segments[0]
                if len(pts) >= 4 and pts[0] == pts[-1]:
                    ring = [(p_lon, p_lat) for p_lat, p_lon in pts]
                    if point_in_ring(lat, lon, ring):
                        return 0.0
            return min(point_to_polyline_distance_m(lat, lon, seg) for seg in segments)

    members = element.get("members")
    if isinstance(members, Sequence) and not isinstance(members, (str, bytes)) and members:
        outer_segments: list[list[tuple[float, float]]] = []
        outer_intact: list[list[tuple[float, float]]] = []
        inner_segments: list[list[tuple[float, float]]] = []
        inner_intact: list[list[tuple[float, float]]] = []

        for member in members:
            if not isinstance(member, Mapping):
                continue
            m_geom = member.get("geometry")
            if not isinstance(m_geom, Sequence) or isinstance(m_geom, (str, bytes)) or not m_geom:
                continue
            role = str(member.get("role") or "").strip().lower()
            if role not in {"", "outer", "inner"}:
                continue
            segments, had_invalid = _extract_geom_segments(m_geom)
            if not segments:
                continue
            if role == "inner":
                inner_segments.extend(segments)
                if not had_invalid and len(segments) == 1:
                    inner_intact.append(segments[0])
            else:
                outer_segments.extend(segments)
                if not had_invalid and len(segments) == 1:
                    outer_intact.append(segments[0])

        if outer_segments or inner_segments:
            inner_hits = 0
            if is_area:
                outer_rings = _collect_closed_rings(outer_intact)
                inner_rings = _collect_closed_rings(inner_intact)
                outer_hits = sum(
                    point_in_ring(lat, lon, [(p_lon, p_lat) for p_lat, p_lon in ring])
                    for ring in outer_rings
                )
                inner_hits = sum(
                    point_in_ring(lat, lon, [(p_lon, p_lat) for p_lat, p_lon in ring])
                    for ring in inner_rings
                )
                if outer_hits > inner_hits:
                    return 0.0
            candidate_segments = (
                [*outer_segments, *inner_segments]
                if inner_hits > 0 and inner_segments
                else outer_segments
            )
            if candidate_segments:
                return min(
                    point_to_polyline_distance_m(lat, lon, seg) for seg in candidate_segments
                )

    coords = _extract_element_coords(element)
    if coords is None:
        return None
    return haversine_m(lat, lon, coords[0], coords[1])


def _classify_overpass_elements(
    lat: float,
    lon: float,
    elements: Sequence[Mapping[str, Any]],
    *,
    radius_m: float | None = None,
) -> tuple[dict[str, int], dict[str, float], dict[str, int], dict[str, float], int]:
    amenity_counts: dict[str, int] = dict.fromkeys(_AMENITY_CATEGORIES, 0)
    nearest_amenities: dict[str, float] = {}
    nuisance_counts: dict[str, int] = dict.fromkeys(_NUISANCE_CATEGORIES, 0)
    nearest_nuisances: dict[str, float] = {}
    bars_pubs_within_150m = 0

    def _record(counts: dict[str, int], nearest: dict[str, float], key: str, dist: float) -> None:
        counts[key] = counts.get(key, 0) + 1
        prev = nearest.get(key)
        if prev is None or dist < prev:
            nearest[key] = round(dist, 1)

    for el in elements:
        tags = el.get("tags")
        if not isinstance(tags, Mapping):
            continue
        dist = _element_distance_m(lat, lon, el)
        if dist is None:
            continue
        if radius_m is not None and dist > radius_m:
            continue

        shop = str(tags.get("shop") or "").lower()
        amenity = str(tags.get("amenity") or "").lower()
        leisure = str(tags.get("leisure") or "").lower()
        highway = str(tags.get("highway") or "").lower()
        railway = str(tags.get("railway") or "").lower()
        landuse = str(tags.get("landuse") or "").lower()
        power = str(tags.get("power") or "").lower()

        # Positive livability amenities
        if shop in {"supermarket", "convenience", "bakery", "greengrocer"}:
            _record(amenity_counts, nearest_amenities, "supermarket_grocery", dist)
        if amenity in {"pharmacy", "hospital", "clinic", "doctors"}:
            _record(amenity_counts, nearest_amenities, "pharmacy_clinic", dist)
        if leisure in {"park", "garden", "playground"}:
            _record(amenity_counts, nearest_amenities, "park_green", dist)
        if amenity in {"school", "kindergarten"}:
            _record(amenity_counts, nearest_amenities, "school", dist)
        if amenity == "charging_station":
            _record(amenity_counts, nearest_amenities, "ev_charging", dist)
        if highway == "cycleway":
            _record(amenity_counts, nearest_amenities, "cycleway", dist)

        # Noise / pollution / nuisance factors (livability only, never transit routing)
        if highway in {"motorway", "motorway_link", "trunk", "trunk_link"}:
            _record(nuisance_counts, nearest_nuisances, "motorway_trunk", dist)
        elif highway == "primary":
            _record(nuisance_counts, nearest_nuisances, "primary_road", dist)
        if railway in {"rail", "light_rail"}:
            _record(nuisance_counts, nearest_nuisances, "heavy_rail", dist)
        elif railway == "tram":
            _record(nuisance_counts, nearest_nuisances, "tram", dist)
        if amenity == "nightclub":
            _record(nuisance_counts, nearest_nuisances, "nightclub", dist)
        elif amenity in {"bar", "pub", "biergarten"}:
            _record(nuisance_counts, nearest_nuisances, "bar_pub", dist)
            if dist <= 150.0:
                bars_pubs_within_150m += 1
        if landuse in {"industrial", "railway", "landfill", "quarry"}:
            _record(nuisance_counts, nearest_nuisances, "industrial_landfill", dist)
        if power in {"line", "substation"}:
            _record(nuisance_counts, nearest_nuisances, "power_infra", dist)

    return (
        amenity_counts,
        nearest_amenities,
        nuisance_counts,
        nearest_nuisances,
        bars_pubs_within_150m,
    )


class OsmClient:
    """Zero-key OpenStreetMap client: Nominatim, Overpass 4-mirror failover, Valhalla & FOSSGIS OSRM."""

    def __init__(
        self,
        http_client: HttpClient,
        *,
        overpass_total_budget_s: float | None = None,
    ) -> None:
        self.http = http_client
        self.settings = http_client.settings
        self.overpass_total_budget_s = (
            float(overpass_total_budget_s)
            if overpass_total_budget_s is not None
            else float(self.settings.overpass_total_budget_s)
        )

    # ------------------------------------------------------------------
    # Nominatim Geocoding & Reverse Geocoding
    # ------------------------------------------------------------------

    async def geocode(
        self,
        query: str,
        *,
        structured: Mapping[str, str] | None = None,
        limit: int = 3,
        allow_border_override: bool = False,
    ) -> list[GeoPoint]:
        """Forward geocode an address within Lombardia using Nominatim (90d SQLite cache)."""
        params: dict[str, str] = {
            "format": "jsonv2",
            "addressdetails": "1",
            "extratags": "1",
            "namedetails": "1",
            "countrycodes": "it",
            "viewbox": LOMBARDIA_NOMINATIM_VIEWBOX,
            "bounded": "1",
            "limit": str(max(1, min(10, int(limit)))),
        }
        if structured:
            added = 0
            for key in ("street", "city", "county", "state", "country", "postalcode"):
                val = structured.get(key)
                if isinstance(val, str) and val.strip():
                    params[key] = val.strip()
                    added += 1
            if added == 0:
                raise ValueError(
                    "Structured geocode parameters produced zero recognized Nominatim fields "
                    "(expected non-empty street, city, county, state, country, or postalcode)"
                )
        else:
            q = query.strip()
            if not q:
                raise ValueError("Geocode query must not be empty")
            params["q"] = q

        raw = await self.http.get_json(
            f"{NOMINATIM_BASE_URL}/search",
            params=params,
            headers={"Accept-Language": "it"},
            cache_provider="nominatim",
            cache_operation="geocode",
            cache_ttl_seconds=NOMINATIM_CACHE_TTL_S,
            cache_validator=_is_cacheable_nominatim,
        )
        if not isinstance(raw, list):
            return []

        points: list[GeoPoint] = []
        for item in raw:
            if not isinstance(item, Mapping):
                continue
            try:
                lat = float(item["lat"])
                lon = float(item["lon"])
                lat, lon = validate_lombardia_coords(
                    lat, lon, allow_border_override=allow_border_override
                )
            except (KeyError, TypeError, ValueError):
                continue
            addr = item.get("address")
            parsed = parse_nominatim_address(addr if isinstance(addr, Mapping) else {})
            points.append(
                GeoPoint(
                    lat=lat,
                    lon=lon,
                    formatted_address=str(item.get("display_name") or "") or None,
                    street=parsed["street"],
                    house_number=parsed["house_number"],
                    quartiere=parsed["quartiere"],
                    comune=parsed["comune"],
                    provincia=parsed["provincia"],
                    postcode=parsed["postcode"],
                    precision=_nominatim_precision(item, parsed),
                    place_id=str(item["place_id"]) if item.get("place_id") is not None else None,
                    provider="nominatim",
                    attributions=[ATTRIBUTIONS["osm"]],
                )
            )
        return points

    async def reverse_geocode(
        self,
        lat: float,
        lon: float,
        *,
        zoom: int = 18,
        allow_border_override: bool = False,
    ) -> GeoPoint:
        """Reverse geocode (lat, lon) in Lombardia using Nominatim (90d SQLite cache)."""
        lat, lon = validate_lombardia_coords(lat, lon, allow_border_override=allow_border_override)
        params = {
            "lat": f"{lat:.6f}",
            "lon": f"{lon:.6f}",
            "format": "jsonv2",
            "addressdetails": "1",
            "zoom": str(zoom),
        }
        raw = await self.http.get_json(
            f"{NOMINATIM_BASE_URL}/reverse",
            params=params,
            headers={"Accept-Language": "it"},
            cache_provider="nominatim",
            cache_operation="reverse",
            cache_ttl_seconds=NOMINATIM_CACHE_TTL_S,
            cache_validator=_is_cacheable_nominatim,
        )
        if not isinstance(raw, Mapping) or "error" in raw:
            return GeoPoint(
                lat=lat,
                lon=lon,
                precision="approximate",
                provider="nominatim",
                degraded_features=["nominatim_no_result"],
                attributions=[ATTRIBUTIONS["osm"]],
            )

        addr = raw.get("address")
        parsed = parse_nominatim_address(addr if isinstance(addr, Mapping) else {})
        return GeoPoint(
            lat=lat,
            lon=lon,
            formatted_address=str(raw.get("display_name") or "") or None,
            street=parsed["street"],
            house_number=parsed["house_number"],
            quartiere=parsed["quartiere"],
            comune=parsed["comune"],
            provincia=parsed["provincia"],
            postcode=parsed["postcode"],
            precision=_nominatim_precision(raw, parsed),
            place_id=str(raw["place_id"]) if raw.get("place_id") is not None else None,
            provider="nominatim",
            attributions=[ATTRIBUTIONS["osm"]],
        )

    # ------------------------------------------------------------------
    # Overpass API Neighborhood Audit (4-mirror failover + 14s budget)
    # ------------------------------------------------------------------

    async def _fetch_overpass_elements(
        self,
        lat: float,
        lon: float,
        radius_m: int,
    ) -> tuple[list[dict[str, Any]] | None, list[str]]:
        """Query Overpass mirrors with 3-decimal grid cache and strict total wall-clock budget."""
        grid_lat = round(lat, 3)
        grid_lon = round(lon, 3)
        cache_key = make_cache_key(
            "overpass",
            "neighborhood_audit",
            "overpass://grid",
            params={"lat": f"{grid_lat:.3f}", "lon": f"{grid_lon:.3f}", "radius_m": radius_m},
        )
        if self.http.db is not None:
            cached = await self.http.db.get_cache(cache_key)
            if isinstance(cached, dict) and isinstance(cached.get("elements"), list):
                return cached["elements"], []

        budget_s = max(0.2, self.overpass_total_budget_s)
        deadline = time.monotonic() + budget_s
        degraded: list[str] = []
        budget_exhausted = False

        for idx, mirror in enumerate(OVERPASS_MIRRORS):
            remaining = deadline - time.monotonic()
            if remaining <= 0.05:
                budget_exhausted = True
                break
            per_attempt_cap = min(remaining, remaining / (len(OVERPASS_MIRRORS) - idx))
            attempt_timeout = min(remaining, max(0.05, per_attempt_cap))
            query = build_overpass_query(
                grid_lat,
                grid_lon,
                radius_m + OVERPASS_GRID_SNAP_PAD_M,
                timeout_s=int(max(5, min(15, math.ceil(attempt_timeout) + 2))),
            )
            try:
                payload = await asyncio.wait_for(
                    self.http.post_json(
                        mirror,
                        data={"data": query},
                        timeout=attempt_timeout,
                        allow_text_plain_json=True,
                    ),
                    timeout=attempt_timeout,
                )
            except (TimeoutError, RedactedHttpError):
                continue

            if isinstance(payload, Mapping):
                remark = _has_overpass_error_remark(payload)
                if remark is not None:
                    logger.warning(
                        "Overpass mirror %s returned remark (skipping & failing over): %s",
                        mirror,
                        remark,
                    )
                    continue
                if isinstance(payload.get("elements"), list):
                    elements = [el for el in payload["elements"] if isinstance(el, dict)]
                    if self.http.db is not None:
                        await self.http.db.set_cache(
                            cache_key,
                            "overpass",
                            "neighborhood_audit",
                            {"elements": elements, "mirror": mirror},
                            ttl_seconds=OVERPASS_CACHE_TTL_S,
                        )
                    return elements, []

        degraded.append("overpass_all_mirrors_failed")
        if budget_exhausted or (deadline - time.monotonic()) <= 0.05:
            degraded.append("overpass_budget_exhausted")
        degraded.extend(["amenities_unavailable", "street_nuisances_unavailable"])
        return None, degraded

    async def neighborhood_audit(
        self,
        lat: float,
        lon: float,
        *,
        radius_m: int = 700,
        allow_border_override: bool = False,
    ) -> NeighborhoodAudit:
        """Audit neighborhood amenities, nuisances, and static 5-airport corridors."""
        lat, lon = validate_lombardia_coords(lat, lon, allow_border_override=allow_border_override)
        radius = max(150, min(1500, int(radius_m)))
        airport_exposure = evaluate_airport_exposure(lat, lon)

        elements, degraded = await self._fetch_overpass_elements(lat, lon, radius)
        if elements is None:
            quietness, penalties = compute_quietness_score({}, 0, airport_exposure)
            return NeighborhoodAudit(
                lat=lat,
                lon=lon,
                radius_m=radius,
                provider="overpass_degraded",
                quietness_score=quietness,
                walkability_score=0.0,
                amenity_counts=dict.fromkeys(_AMENITY_CATEGORIES, 0),
                nearest_amenities_m={},
                nuisance_counts=dict.fromkeys(_NUISANCE_CATEGORIES, 0),
                nearest_nuisances_m={},
                quietness_penalties=penalties,
                airport_exposure=airport_exposure,
                degraded_features=degraded,
                attributions=[],
            )

        (
            amenity_counts,
            nearest_amenities,
            nuisance_counts,
            nearest_nuisances,
            bars_150m,
        ) = _classify_overpass_elements(lat, lon, elements, radius_m=radius)
        quietness, penalties = compute_quietness_score(
            nearest_nuisances, bars_150m, airport_exposure
        )
        walkability = compute_walkability_score(amenity_counts, nearest_amenities)

        return NeighborhoodAudit(
            lat=lat,
            lon=lon,
            radius_m=radius,
            provider="overpass",
            quietness_score=quietness,
            walkability_score=walkability,
            amenity_counts=amenity_counts,
            nearest_amenities_m=nearest_amenities,
            nuisance_counts=nuisance_counts,
            nearest_nuisances_m=nearest_nuisances,
            quietness_penalties=penalties,
            airport_exposure=airport_exposure,
            degraded_features=[],
            attributions=[ATTRIBUTIONS["osm"]],
        )

    # ------------------------------------------------------------------
    # Routing: Valhalla FOSSGIS primary -> FOSSGIS OSRM fallback
    # ------------------------------------------------------------------

    async def route_single(
        self,
        origin_lat: float,
        origin_lon: float,
        dest_lat: float,
        dest_lon: float,
        *,
        dest_name: str = "Destination",
        mode: str = "drive",
        allow_border_override: bool = False,
    ) -> CommuteLeg:
        """Compute single origin->destination route via Valhalla /route (drive/bike/walk ONLY)."""
        valid_mode = validate_commute_mode(mode)
        o_lat, o_lon = validate_lombardia_coords(
            origin_lat, origin_lon, allow_border_override=allow_border_override
        )
        d_lat, d_lon = validate_lombardia_coords(
            dest_lat, dest_lon, allow_border_override=allow_border_override
        )
        costing = _VALHALLA_COSTING[valid_mode]
        body = {
            "locations": [
                {"lat": round(o_lat, 6), "lon": round(o_lon, 6)},
                {"lat": round(d_lat, 6), "lon": round(d_lon, 6)},
            ],
            "costing": costing,
            "units": "kilometers",
        }
        try:
            data = await self.http.post_json(
                f"{VALHALLA_BASE_URL}/route",
                json_body=body,
                cache_provider="valhalla",
                cache_operation=f"route_{valid_mode}",
                cache_ttl_seconds=ROUTING_CACHE_TTL_S,
                cache_validator=lambda d: (
                    isinstance(d, dict)
                    and isinstance(d.get("trip"), dict)
                    and isinstance(d["trip"].get("summary"), dict)
                ),
            )
            if not isinstance(data, Mapping):
                raise ValueError("Unexpected non-object Valhalla route response")
            summary = data["trip"]["summary"]
            dist_m = round(float(summary["length"]) * 1000.0, 1)
            dur_s = round(float(summary["time"]), 1)
            return CommuteLeg(
                destination_name=dest_name,
                destination_lat=d_lat,
                destination_lon=d_lon,
                mode=valid_mode,
                distance_m=dist_m,
                duration_s=dur_s,
                duration_min=round(dur_s / 60.0, 2),
                provider="valhalla",
                status="ok",
            )
        except (RedactedHttpError, KeyError, TypeError, ValueError):
            matrix = await self._fossgis_osrm_matrix(
                o_lat,
                o_lon,
                [{"name": dest_name, "lat": d_lat, "lon": d_lon}],
                valid_mode,
            )
            return matrix.legs[0]

    async def commute_matrix(
        self,
        origin_lat: float,
        origin_lon: float,
        destinations: Sequence[Mapping[str, Any]],
        *,
        mode: str = "drive",
        allow_border_override: bool = False,
    ) -> CommuteMatrixResult:
        """Compute multi-POI commute matrix (drive/bike/walk ONLY): Valhalla -> FOSSGIS OSRM."""
        valid_mode = validate_commute_mode(mode)
        o_lat, o_lon = validate_lombardia_coords(
            origin_lat, origin_lon, allow_border_override=allow_border_override
        )
        validated_dests: list[dict[str, Any]] = []
        for idx, dest in enumerate(destinations):
            d_lat, d_lon = validate_lombardia_coords(
                float(dest["lat"]),
                float(dest["lon"]),
                allow_border_override=allow_border_override,
            )
            validated_dests.append(
                {
                    "name": str(dest.get("name") or f"Destination {idx + 1}"),
                    "lat": d_lat,
                    "lon": d_lon,
                }
            )

        if not validated_dests:
            return CommuteMatrixResult(
                origin_lat=o_lat,
                origin_lon=o_lon,
                mode=valid_mode,
                provider="valhalla",
                legs=[],
                attributions=[ATTRIBUTIONS["osm"]],
            )

        try:
            return await self._valhalla_matrix(o_lat, o_lon, validated_dests, valid_mode)
        except (RedactedHttpError, KeyError, TypeError, ValueError):
            fallback = await self._fossgis_osrm_matrix(o_lat, o_lon, validated_dests, valid_mode)
            fallback.degraded_features.append("valhalla_fallback_to_fossgis_osrm")
            return fallback

    async def _valhalla_matrix(
        self,
        origin_lat: float,
        origin_lon: float,
        destinations: Sequence[Mapping[str, Any]],
        mode: CommuteMode,
    ) -> CommuteMatrixResult:
        body = {
            "sources": [{"lat": round(origin_lat, 6), "lon": round(origin_lon, 6)}],
            "targets": [
                {"lat": round(float(d["lat"]), 6), "lon": round(float(d["lon"]), 6)}
                for d in destinations
            ],
            "costing": _VALHALLA_COSTING[mode],
            "units": "kilometers",
        }
        data = await self.http.post_json(
            f"{VALHALLA_BASE_URL}/sources_to_targets",
            json_body=body,
            cache_provider="valhalla",
            cache_operation=f"matrix_{mode}",
            cache_ttl_seconds=ROUTING_CACHE_TTL_S,
            cache_validator=lambda d: (
                isinstance(d, dict)
                and isinstance(d.get("sources_to_targets"), list)
                and len(d["sources_to_targets"]) > 0
                and isinstance(d["sources_to_targets"][0], list)
            ),
        )
        if not isinstance(data, Mapping):
            raise ValueError("Unexpected non-object Valhalla sources_to_targets response")
        rows = data.get("sources_to_targets")
        if not isinstance(rows, list) or not rows or not isinstance(rows[0], list):
            raise ValueError("Unexpected Valhalla sources_to_targets response")

        row0 = rows[0]
        legs: list[CommuteLeg] = []
        for idx, dest in enumerate(destinations):
            cell = row0[idx] if idx < len(row0) and isinstance(row0[idx], Mapping) else {}
            raw_dist_km = cell.get("distance")
            raw_time_s = cell.get("time")
            if raw_dist_km is None or raw_time_s is None:
                legs.append(
                    CommuteLeg(
                        destination_name=str(dest["name"]),
                        destination_lat=float(dest["lat"]),
                        destination_lon=float(dest["lon"]),
                        mode=mode,
                        provider="valhalla",
                        status="unreachable",
                        error="No route found by Valhalla",
                    )
                )
            else:
                dur_s = round(float(raw_time_s), 1)
                legs.append(
                    CommuteLeg(
                        destination_name=str(dest["name"]),
                        destination_lat=float(dest["lat"]),
                        destination_lon=float(dest["lon"]),
                        mode=mode,
                        distance_m=round(float(raw_dist_km) * 1000.0, 1),
                        duration_s=dur_s,
                        duration_min=round(dur_s / 60.0, 2),
                        provider="valhalla",
                        status="ok",
                    )
                )

        return CommuteMatrixResult(
            origin_lat=origin_lat,
            origin_lon=origin_lon,
            mode=mode,
            provider="valhalla",
            legs=legs,
            attributions=[ATTRIBUTIONS["osm"]],
        )

    async def _fossgis_osrm_matrix(
        self,
        origin_lat: float,
        origin_lon: float,
        destinations: Sequence[Mapping[str, Any]],
        mode: CommuteMode,
    ) -> CommuteMatrixResult:
        service, profile = _FOSSGIS_OSRM_PROFILES[mode]
        coords = [f"{origin_lon:.6f},{origin_lat:.6f}"] + [
            f"{float(d['lon']):.6f},{float(d['lat']):.6f}" for d in destinations
        ]
        dest_indices = ";".join(str(i) for i in range(1, len(destinations) + 1))
        url = f"{FOSSGIS_OSRM_BASE_URL}/{service}/table/v1/{profile}/{';'.join(coords)}"
        data = await self.http.get_json(
            url,
            params={
                "sources": "0",
                "destinations": dest_indices,
                "annotations": "duration,distance",
            },
            cache_provider="fossgis_osrm",
            cache_operation=f"matrix_{mode}",
            cache_ttl_seconds=ROUTING_CACHE_TTL_S,
            cache_validator=lambda d: (
                isinstance(d, dict)
                and d.get("code") == "Ok"
                and isinstance(d.get("durations"), list)
                and bool(d["durations"])
                and isinstance(d["durations"][0], list)
                and isinstance(d.get("distances"), list)
                and bool(d["distances"])
                and isinstance(d["distances"][0], list)
            ),
        )
        if not isinstance(data, Mapping) or data.get("code") != "Ok":
            raise ValueError(f"FOSSGIS OSRM table error: {data.get('code') if isinstance(data, Mapping) else 'invalid'}")

        raw_durations = data.get("durations")
        raw_distances = data.get("distances")
        durations_row = (
            raw_durations[0]
            if isinstance(raw_durations, list)
            and raw_durations
            and isinstance(raw_durations[0], list)
            else []
        )
        distances_row = (
            raw_distances[0]
            if isinstance(raw_distances, list)
            and raw_distances
            and isinstance(raw_distances[0], list)
            else []
        )
        legs: list[CommuteLeg] = []
        for idx, dest in enumerate(destinations):
            dur = durations_row[idx] if idx < len(durations_row) else None
            dist = distances_row[idx] if idx < len(distances_row) else None
            if dur is None or dist is None:
                legs.append(
                    CommuteLeg(
                        destination_name=str(dest["name"]),
                        destination_lat=float(dest["lat"]),
                        destination_lon=float(dest["lon"]),
                        mode=mode,
                        provider="fossgis_osrm",
                        status="unreachable",
                        error="No route found by FOSSGIS OSRM",
                    )
                )
            else:
                dur_s = round(float(dur), 1)
                legs.append(
                    CommuteLeg(
                        destination_name=str(dest["name"]),
                        destination_lat=float(dest["lat"]),
                        destination_lon=float(dest["lon"]),
                        mode=mode,
                        distance_m=round(float(dist), 1),
                        duration_s=dur_s,
                        duration_min=round(dur_s / 60.0, 2),
                        provider="fossgis_osrm",
                        status="ok",
                    )
                )

        return CommuteMatrixResult(
            origin_lat=origin_lat,
            origin_lon=origin_lon,
            mode=mode,
            provider="fossgis_osrm",
            legs=legs,
            attributions=[ATTRIBUTIONS["osm"]],
        )
