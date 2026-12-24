"""Unified MapsService facade with automatic Google Maps -> OSM / Open-Meteo fallback."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any

from case_lombardia_mcp.config import EXCLUDED_FTTH_MCP, EXCLUDED_TPL_MCP, Settings
from case_lombardia_mcp.geo_math import haversine_m, validate_lombardia_coords
from case_lombardia_mcp.http_client import HttpClient, RedactedHttpError
from case_lombardia_mcp.lombardia import ATTRIBUTIONS
from case_lombardia_mcp.maps.google_maps import (
    GoogleMapsClient,
    GoogleMapsUnavailableError,
    street_view_deep_link,
)
from case_lombardia_mcp.maps.open_meteo import PO_VALLEY_INVERSION_CAVEAT, OpenMeteoClient
from case_lombardia_mcp.maps.osm import (
    OsmClient,
    compute_walkability_score,
    validate_commute_mode,
)
from case_lombardia_mcp.models import (
    CommuteMatrixResult,
    EnvironmentCheck,
    GeoPoint,
    NeighborhoodAudit,
)
from case_lombardia_mcp.shared_utils import dedupe_preserve

_GOOGLE_PLACE_TYPE_MAP: dict[str, str] = {
    "supermarket": "supermarket_grocery",
    "grocery_store": "supermarket_grocery",
    "bakery": "supermarket_grocery",
    "food_store": "supermarket_grocery",
    "pharmacy": "pharmacy_clinic",
    "drugstore": "pharmacy_clinic",
    "hospital": "pharmacy_clinic",
    "doctor": "pharmacy_clinic",
    "medical_clinic": "pharmacy_clinic",
    "park": "park_green",
    "playground": "park_green",
    "garden": "park_green",
    "school": "school",
    "preschool": "school",
    "primary_school": "school",
    "secondary_school": "school",
    "electric_vehicle_charging_station": "ev_charging",
}


_MAX_RATED_PLACES = 20


def _extract_place_name(place: Mapping[str, Any]) -> str | None:
    display_name = place.get("displayName")
    if isinstance(display_name, Mapping):
        text = str(display_name.get("text") or "").strip()
        return text or None
    if isinstance(display_name, str):
        text = display_name.strip()
        return text or None
    return None


def _classify_google_places(
    lat: float,
    lon: float,
    places: Sequence[Mapping[str, Any]],
    *,
    include_ratings: bool = False,
) -> tuple[dict[str, int], dict[str, float], list[dict[str, Any]]]:
    counts: dict[str, int] = {}
    nearest: dict[str, float] = {}
    rated_places: list[dict[str, Any]] = []
    for place in places:
        if str(place.get("businessStatus") or "").upper() == "CLOSED_PERMANENTLY":
            continue
        loc = place.get("location")
        if not isinstance(loc, Mapping) or "latitude" not in loc or "longitude" not in loc:
            continue
        try:
            dist = haversine_m(lat, lon, float(loc["latitude"]), float(loc["longitude"]))
        except (TypeError, ValueError):
            continue
        raw_types: list[str] = []
        primary = place.get("primaryType")
        if isinstance(primary, str):
            raw_types.append(primary)
        for t in place.get("types") or []:
            if isinstance(t, str):
                raw_types.append(t)

        matched_cats: set[str] = set()
        for t in raw_types:
            cat = _GOOGLE_PLACE_TYPE_MAP.get(t)
            if cat:
                matched_cats.add(cat)
        for cat in matched_cats:
            counts[cat] = counts.get(cat, 0) + 1
            prev = nearest.get(cat)
            if prev is None or dist < prev:
                nearest[cat] = round(dist, 1)

        if include_ratings and place.get("rating") is not None:
            try:
                rating_val = round(float(place["rating"]), 2)
            except (TypeError, ValueError):
                rating_val = None
            if rating_val is not None:
                raw_cnt = place.get("userRatingCount")
                try:
                    rating_cnt = int(raw_cnt) if raw_cnt is not None else None
                except (TypeError, ValueError):
                    rating_cnt = None
                rated_places.append(
                    {
                        "name": _extract_place_name(place),
                        "primary_type": primary if isinstance(primary, str) else None,
                        "rating": rating_val,
                        "user_rating_count": rating_cnt,
                        "distance_m": round(dist, 1),
                    }
                )

    rated_places.sort(key=lambda item: float(item["distance_m"]))
    return counts, nearest, rated_places[:_MAX_RATED_PLACES]


class MapsService:
    """Unified geospatial facade: Google Maps when configured, automatic OSM/Open-Meteo fallback."""

    def __init__(
        self,
        http_client: HttpClient,
        *,
        settings: Settings | None = None,
        overpass_total_budget_s: float | None = None,
    ) -> None:
        self.http = http_client
        self.settings = settings or http_client.settings
        self.osm = OsmClient(http_client, overpass_total_budget_s=overpass_total_budget_s)
        self.open_meteo = OpenMeteoClient(http_client)
        self.google = GoogleMapsClient(http_client, settings=self.settings)

    # ------------------------------------------------------------------
    # Geocoding & Reverse Geocoding
    # ------------------------------------------------------------------

    async def geocode(
        self,
        query: str,
        *,
        structured: Mapping[str, str] | None = None,
        limit: int = 3,
        allow_border_override: bool = False,
    ) -> list[GeoPoint]:
        """Forward geocode in Lombardia (Google Geocoding -> Nominatim fallback)."""
        fallback_reason: str | None = None
        if self.google.is_configured and not structured:
            try:
                return await self.google.geocode(
                    query,
                    limit=limit,
                    allow_border_override=allow_border_override,
                )
            except GoogleMapsUnavailableError as exc:
                fallback_reason = f"google_geocode_fallback:{exc.reason}"

        points = await self.osm.geocode(
            query,
            structured=structured,
            limit=limit,
            allow_border_override=allow_border_override,
        )
        if fallback_reason:
            for pt in points:
                pt.degraded_features = dedupe_preserve([*pt.degraded_features, fallback_reason])
        return points

    async def reverse_geocode(
        self,
        lat: float,
        lon: float,
        *,
        allow_border_override: bool = False,
    ) -> GeoPoint:
        """Reverse geocode (lat, lon) in Lombardia (Google Geocoding -> Nominatim fallback)."""
        lat, lon = validate_lombardia_coords(lat, lon, allow_border_override=allow_border_override)
        fallback_reason: str | None = None
        if self.google.is_configured:
            try:
                return await self.google.reverse_geocode(
                    lat, lon, allow_border_override=allow_border_override
                )
            except GoogleMapsUnavailableError as exc:
                fallback_reason = f"google_reverse_geocode_fallback:{exc.reason}"

        pt = await self.osm.reverse_geocode(lat, lon, allow_border_override=allow_border_override)
        if fallback_reason:
            pt.degraded_features = dedupe_preserve([*pt.degraded_features, fallback_reason])
        return pt

    # ------------------------------------------------------------------
    # Neighborhood Amenities, Noise/Nuisances & Airport Corridors
    # ------------------------------------------------------------------

    async def neighborhood_audit(
        self,
        lat: float,
        lon: float,
        *,
        radius_m: int = 700,
        include_ratings: bool = False,
        allow_border_override: bool = False,
    ) -> NeighborhoodAudit:
        """Audit amenities, street/rail/industrial nuisances, and static 5-airport corridors."""
        lat, lon = validate_lombardia_coords(lat, lon, allow_border_override=allow_border_override)
        radius = max(150, min(1500, int(radius_m)))

        if not self.google.is_configured:
            return await self.osm.neighborhood_audit(
                lat,
                lon,
                radius_m=radius,
                allow_border_override=allow_border_override,
            )

        overpass_task = self.osm.neighborhood_audit(
            lat,
            lon,
            radius_m=radius,
            allow_border_override=allow_border_override,
        )
        google_task = self.google.places_nearby(
            lat,
            lon,
            radius_m=radius,
            include_ratings=include_ratings,
            allow_border_override=allow_border_override,
        )
        audit, google_res = await asyncio.gather(
            overpass_task, google_task, return_exceptions=True
        )
        for res in (audit, google_res):
            if isinstance(res, BaseException) and not isinstance(res, Exception):
                raise res
        if isinstance(audit, BaseException):
            raise audit

        if isinstance(google_res, GoogleMapsUnavailableError):
            audit.degraded_features = dedupe_preserve(
                [*audit.degraded_features, f"google_places_fallback:{google_res.reason}"]
            )
            return audit
        if isinstance(google_res, Exception):
            audit.degraded_features = dedupe_preserve(
                [*audit.degraded_features, "google_places_fallback:error"]
            )
            return audit

        g_counts, g_nearest, rated_places = _classify_google_places(
            lat, lon, google_res, include_ratings=include_ratings
        )
        merged_counts = dict(audit.amenity_counts)
        merged_nearest = dict(audit.nearest_amenities_m)
        for cat, cnt in g_counts.items():
            merged_counts[cat] = max(merged_counts.get(cat, 0), cnt)
        for cat, dist in g_nearest.items():
            prev = merged_nearest.get(cat)
            merged_nearest[cat] = dist if prev is None else min(prev, dist)

        audit.amenity_counts = merged_counts
        audit.nearest_amenities_m = merged_nearest
        audit.walkability_score = compute_walkability_score(merged_counts, merged_nearest)
        if include_ratings:
            audit.rated_places = rated_places
        if audit.provider == "overpass":
            audit.provider = "google_maps+overpass"
            audit.attributions = dedupe_preserve([*audit.attributions, ATTRIBUTIONS["google_maps"]])
        else:
            audit.provider = "google_maps+static_airports"
            audit.degraded_features = [
                f for f in audit.degraded_features if f != "amenities_unavailable"
            ]
            audit.attributions = dedupe_preserve(
                [
                    *[a for a in audit.attributions if a != ATTRIBUTIONS["osm"]],
                    ATTRIBUTIONS["google_maps"],
                ]
            )
        return audit

    # ------------------------------------------------------------------
    # Commute Matrix (drive / bike / walk ONLY — zero transit!)
    # ------------------------------------------------------------------

    async def commute_matrix(
        self,
        origin_lat: float,
        origin_lon: float,
        destinations: Sequence[Mapping[str, Any]],
        *,
        mode: str = "drive",
        departure_time: str | None = None,
        allow_border_override: bool = False,
    ) -> CommuteMatrixResult:
        """Compute multi-POI commute times for drive/bike/walk ONLY (rejects transit)."""
        valid_mode = validate_commute_mode(mode)
        origin_lat, origin_lon = validate_lombardia_coords(
            origin_lat, origin_lon, allow_border_override=allow_border_override
        )
        for dest in destinations:
            validate_lombardia_coords(
                float(dest["lat"]),
                float(dest["lon"]),
                allow_border_override=allow_border_override,
            )

        fallback_reason: str | None = None
        if self.google.is_configured:
            try:
                return await self.google.commute_matrix(
                    origin_lat,
                    origin_lon,
                    destinations,
                    mode=valid_mode,
                    departure_time=departure_time,
                    allow_border_override=allow_border_override,
                )
            except GoogleMapsUnavailableError as exc:
                fallback_reason = f"google_routes_fallback:{exc.reason}"

        result = await self.osm.commute_matrix(
            origin_lat,
            origin_lon,
            destinations,
            mode=valid_mode,
            allow_border_override=allow_border_override,
        )
        if fallback_reason:
            result.degraded_features = dedupe_preserve([fallback_reason, *result.degraded_features])
        return result

    # ------------------------------------------------------------------
    # Environment Check (AQI, Solar, Elevation, Street View, RL Radon)
    # ------------------------------------------------------------------

    async def _resolve_air_quality(
        self,
        lat: float,
        lon: float,
        *,
        allow_border_override: bool,
    ) -> tuple[dict[str, Any] | None, str, list[str], list[str]]:
        degraded: list[str] = []
        if self.google.is_configured:
            try:
                data = await self.google.get_air_quality(
                    lat, lon, allow_border_override=allow_border_override
                )
                return data, "google_maps", degraded, [ATTRIBUTIONS["google_maps"]]
            except GoogleMapsUnavailableError as exc:
                degraded.append(f"google_air_quality_fallback:{exc.reason}")

        try:
            data = await self.open_meteo.get_air_quality(
                lat, lon, allow_border_override=allow_border_override
            )
            return data, "open_meteo", degraded, [ATTRIBUTIONS["open_meteo"]]
        except (RedactedHttpError, ValueError, TimeoutError):
            degraded.append("open_meteo_air_quality_unavailable")
            return None, "unavailable", degraded, []

    async def _resolve_solar(
        self,
        lat: float,
        lon: float,
        *,
        allow_border_override: bool,
    ) -> tuple[dict[str, Any] | None, str, list[str], list[str]]:
        degraded: list[str] = []
        if self.google.is_configured:
            try:
                data = await self.google.get_solar(
                    lat, lon, allow_border_override=allow_border_override
                )
                return data, "google_maps", degraded, [ATTRIBUTIONS["google_maps"]]
            except GoogleMapsUnavailableError as exc:
                degraded.append(f"google_solar_fallback:{exc.reason}")

        try:
            data = await self.open_meteo.get_solar(
                lat, lon, allow_border_override=allow_border_override
            )
            return data, "open_meteo", degraded, [ATTRIBUTIONS["open_meteo"]]
        except (RedactedHttpError, ValueError, TimeoutError):
            degraded.append("open_meteo_solar_unavailable")
            return None, "unavailable", degraded, []

    async def _resolve_elevation(
        self,
        lat: float,
        lon: float,
        *,
        allow_border_override: bool,
    ) -> tuple[float | None, str, list[str], list[str]]:
        degraded: list[str] = []
        if self.google.is_configured:
            try:
                elev = await self.google.get_elevation(
                    lat, lon, allow_border_override=allow_border_override
                )
                return elev, "google_maps", degraded, [ATTRIBUTIONS["google_maps"]]
            except GoogleMapsUnavailableError as exc:
                degraded.append(f"google_elevation_fallback:{exc.reason}")

        try:
            elev = await self.open_meteo.get_elevation(
                lat, lon, allow_border_override=allow_border_override
            )
            return elev, "open_meteo", degraded, [ATTRIBUTIONS["open_meteo"]]
        except (RedactedHttpError, ValueError, TimeoutError):
            degraded.append("open_meteo_elevation_unavailable")
            return None, "unavailable", degraded, []

    async def _resolve_street_view(
        self,
        lat: float,
        lon: float,
        *,
        allow_border_override: bool,
    ) -> tuple[dict[str, Any], str, list[str], list[str]]:
        degraded: list[str] = []
        if self.google.is_configured:
            try:
                sv = await self.google.get_street_view_metadata(
                    lat, lon, allow_border_override=allow_border_override
                )
                return sv, "google_maps", degraded, [ATTRIBUTIONS["google_maps"]]
            except GoogleMapsUnavailableError as exc:
                degraded.append(f"google_street_view_fallback:{exc.reason}")

        return (
            {
                "provider": "deep_link_only",
                "available": None,
                "pano_id": None,
                "date": None,
                "street_view_url": street_view_deep_link(lat, lon),
            },
            "deep_link_only",
            degraded,
            [],
        )

    async def _resolve_radon(
        self,
        lat: float,
        lon: float,
        *,
        include_radon: bool,
        allow_border_override: bool,
    ) -> tuple[dict[str, Any] | None, str, list[str], list[str]]:
        if not include_radon:
            return None, "skipped", [], []
        radon = await self.open_meteo.get_radon(
            lat, lon, allow_border_override=allow_border_override
        )
        if radon is None:
            return None, "unavailable", ["rl_prim_radon_unavailable"], []
        return radon, "rl_prim", [], [ATTRIBUTIONS["rl_geoportale"]]

    async def environment_check(
        self,
        lat: float,
        lon: float,
        *,
        include_radon: bool = True,
        allow_border_override: bool = False,
    ) -> EnvironmentCheck:
        """Run concurrent AQI, Solar, Elevation, Street View, and optional RL PRIM Radon checks."""
        lat, lon = validate_lombardia_coords(lat, lon, allow_border_override=allow_border_override)
        aq_res, solar_res, elev_res, sv_res, radon_res = await asyncio.gather(
            self._resolve_air_quality(lat, lon, allow_border_override=allow_border_override),
            self._resolve_solar(lat, lon, allow_border_override=allow_border_override),
            self._resolve_elevation(lat, lon, allow_border_override=allow_border_override),
            self._resolve_street_view(lat, lon, allow_border_override=allow_border_override),
            self._resolve_radon(
                lat,
                lon,
                include_radon=include_radon,
                allow_border_override=allow_border_override,
            ),
        )

        air_quality, aq_prov, aq_deg, aq_attr = aq_res
        solar, solar_prov, solar_deg, solar_attr = solar_res
        elevation_m, elev_prov, elev_deg, elev_attr = elev_res
        street_view, sv_prov, sv_deg, sv_attr = sv_res
        radon, radon_prov, radon_deg, radon_attr = radon_res

        degraded = dedupe_preserve([*aq_deg, *solar_deg, *elev_deg, *sv_deg, *radon_deg])
        attributions = dedupe_preserve([*aq_attr, *solar_attr, *elev_attr, *sv_attr, *radon_attr])

        return EnvironmentCheck(
            lat=lat,
            lon=lon,
            provider_summary={
                "air_quality": aq_prov,
                "solar": solar_prov,
                "elevation": elev_prov,
                "street_view": sv_prov,
                "radon": radon_prov,
            },
            air_quality=air_quality,
            po_valley_caveat=PO_VALLEY_INVERSION_CAVEAT,
            solar=solar,
            elevation_m=elevation_m,
            street_view=street_view,
            radon=radon,
            degraded_features=degraded,
            attributions=attributions,
        )

    # ------------------------------------------------------------------
    # Provider Status (Safe, Non-Secret)
    # ------------------------------------------------------------------

    def provider_status(self) -> dict[str, Any]:
        """Return safe non-secret summary of active map providers and scope boundaries."""
        g_on = self.google.is_configured
        return {
            "google_maps_enabled": g_on,
            "providers": {
                "geocoding": "google_maps->nominatim" if g_on else "nominatim",
                "neighborhood_audit": "google_maps+overpass" if g_on else "overpass",
                "commute_matrix": (
                    "google_maps->valhalla->fossgis_osrm" if g_on else "valhalla->fossgis_osrm"
                ),
                "air_quality": "google_maps->open_meteo" if g_on else "open_meteo",
                "solar": "google_maps->open_meteo" if g_on else "open_meteo",
                "elevation": "google_maps->open_meteo" if g_on else "open_meteo",
                "street_view": "google_maps" if g_on else "deep_link_only",
                "radon": "rl_prim",
            },
            "supported_commute_modes": ["drive", "bike", "walk"],
            "excluded_capabilities": {
                "transit": EXCLUDED_TPL_MCP,
                "ftth": EXCLUDED_FTTH_MCP,
            },
        }
