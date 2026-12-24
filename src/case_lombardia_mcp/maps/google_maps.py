"""Optional Google Maps Platform REST client (activated ONLY when GOOGLE_MAPS_API_KEY is set)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from case_lombardia_mcp.config import Settings
from case_lombardia_mcp.geo_math import validate_lombardia_coords
from case_lombardia_mcp.http_client import HttpClient, RedactedHttpError, redact_secrets
from case_lombardia_mcp.lombardia import ATTRIBUTIONS, resolve_province
from case_lombardia_mcp.maps.open_meteo import PO_VALLEY_INVERSION_CAVEAT
from case_lombardia_mcp.maps.osm import validate_commute_mode
from case_lombardia_mcp.models import (
    CommuteLeg,
    CommuteMatrixResult,
    CommuteMode,
    CoordPrecision,
    GeoPoint,
)

GOOGLE_GEOCODE_URL = "https://maps.googleapis.com/maps/api/geocode/json"
GOOGLE_PLACES_NEARBY_URL = "https://places.googleapis.com/v1/places:searchNearby"
GOOGLE_ROUTE_MATRIX_URL = "https://routes.googleapis.com/distanceMatrix/v2:computeRouteMatrix"
GOOGLE_AIR_QUALITY_URL = "https://airquality.googleapis.com/v1/currentConditions:lookup"
GOOGLE_SOLAR_URL = "https://solar.googleapis.com/v1/buildingInsights:findClosest"
GOOGLE_ELEVATION_URL = "https://maps.googleapis.com/maps/api/elevation/json"
GOOGLE_STREETVIEW_META_URL = "https://maps.googleapis.com/maps/api/streetview/metadata"

# Mandatory NO-SPACE X-Goog-FieldMask constants
PLACES_NEARBY_FIELD_MASK = (
    "places.id,places.displayName,places.formattedAddress,places.location,"
    "places.types,places.primaryType,places.businessStatus"
)
PLACES_NEARBY_RATINGS_FIELD_MASK = (
    f"{PLACES_NEARBY_FIELD_MASK},places.rating,places.userRatingCount"
)
ROUTE_MATRIX_FIELD_MASK = (
    "originIndex,destinationIndex,status,condition,distanceMeters,duration,staticDuration"
)

_GOOGLE_TRAVEL_MODES: dict[CommuteMode, str] = {
    "drive": "DRIVE",
    "walk": "WALK",
    "bike": "BICYCLE",
}

_GOOGLE_NEARBY_TYPES: tuple[str, ...] = (
    "supermarket",
    "grocery_store",
    "bakery",
    "pharmacy",
    "hospital",
    "doctor",
    "park",
    "playground",
    "school",
    "preschool",
    "electric_vehicle_charging_station",
)

_LEGACY_FAIL_STATUSES: frozenset[str] = frozenset(
    {"REQUEST_DENIED", "OVER_QUERY_LIMIT", "OVER_DAILY_LIMIT", "UNKNOWN_ERROR"}
)

_GEOCODE_CACHE_TTL_S = 90 * 86_400
_PLACES_CACHE_TTL_S = 14 * 86_400
_ROUTES_CACHE_TTL_S = 3_600
_AQ_CACHE_TTL_S = 3_600
_SOLAR_CACHE_TTL_S = 90 * 86_400
_ELEVATION_CACHE_TTL_S = 90 * 86_400
_STREETVIEW_CACHE_TTL_S = 30 * 86_400


class GoogleMapsUnavailableError(RuntimeError):
    """Raised when Google Maps is unconfigured, denied, rate-limited, or unreachable."""

    def __init__(
        self,
        message: str,
        *,
        reason: str,
        status_code: int | None = None,
        google_status: str | None = None,
        extra_secrets: Sequence[str] = (),
    ) -> None:
        self.reason = reason
        self.status_code = status_code
        self.google_status = google_status
        safe_msg = redact_secrets(message, extra_secrets=extra_secrets)
        super().__init__(safe_msg)


def _assert_no_spaces_field_mask(field_mask: str) -> str:
    if not field_mask or any(ch.isspace() for ch in field_mask):
        raise ValueError(f"X-Goog-FieldMask must be non-empty and contain NO spaces: {field_mask!r}")
    return field_mask


def street_view_deep_link(lat: float, lon: float, pano_id: str | None = None) -> str:
    """Return a clickable Google Maps Street View URL."""
    if pano_id:
        return f"https://www.google.com/maps/@?api=1&map_action=pano&pano={pano_id}"
    return f"https://www.google.com/maps/@?api=1&map_action=pano&viewpoint={lat:.6f},{lon:.6f}"


def _parse_proto_duration_s(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    text = str(raw).strip()
    if text.endswith("s"):
        text = text[:-1]
    try:
        return float(text)
    except ValueError:
        return None


def _parse_google_geocode_result(
    item: Mapping[str, Any],
    *,
    allow_border_override: bool,
) -> GeoPoint | None:
    geom = item.get("geometry")
    if not isinstance(geom, Mapping):
        return None
    loc = geom.get("location")
    if not isinstance(loc, Mapping) or "lat" not in loc or "lng" not in loc:
        return None
    try:
        lat, lon = validate_lombardia_coords(
            float(loc["lat"]),
            float(loc["lng"]),
            allow_border_override=allow_border_override,
        )
    except (TypeError, ValueError):
        return None

    street: str | None = None
    house_number: str | None = None
    quartiere: str | None = None
    comune: str | None = None
    provincia: str | None = None
    postcode: str | None = None

    for comp in item.get("address_components") or []:
        if not isinstance(comp, Mapping):
            continue
        types = set(comp.get("types") or [])
        long_name = comp.get("long_name")
        short_name = comp.get("short_name")
        if "route" in types and long_name:
            street = str(long_name)
        elif "street_number" in types and long_name:
            house_number = str(long_name)
        elif ("neighborhood" in types or "sublocality" in types) and long_name and not quartiere:
            quartiere = str(long_name)
        elif "locality" in types and long_name:
            comune = str(long_name)
        elif "administrative_area_level_3" in types and long_name and not comune:
            comune = str(long_name)
        elif "administrative_area_level_2" in types:
            candidate = str(short_name or long_name or "")
            prov_info = resolve_province(candidate)
            if prov_info is not None:
                provincia = prov_info.sigla
        elif "postal_code" in types and long_name:
            postcode = str(long_name)

    loc_type = str(geom.get("location_type") or "").upper()
    precision: CoordPrecision
    if loc_type == "ROOFTOP":
        precision = "exact"
    elif loc_type in {"RANGE_INTERPOLATED", "GEOMETRIC_CENTER"}:
        precision = "approximate"
    else:
        precision = "centroid"

    return GeoPoint(
        lat=lat,
        lon=lon,
        formatted_address=str(item.get("formatted_address") or "") or None,
        street=street,
        house_number=house_number,
        quartiere=quartiere,
        comune=comune,
        provincia=provincia,
        postcode=postcode,
        precision=precision,
        place_id=str(item.get("place_id") or "") or None,
        provider="google_maps",
        attributions=[ATTRIBUTIONS["google_maps"]],
    )


class GoogleMapsClient:
    """Optional Google Maps Platform REST client using X-Goog-Api-Key headers for v1/v2 APIs."""

    def __init__(
        self,
        http_client: HttpClient,
        *,
        settings: Settings | None = None,
    ) -> None:
        self.http = http_client
        self.settings = settings or http_client.settings

    @property
    def is_configured(self) -> bool:
        return bool(self.settings.google_maps_api_key)

    def _require_api_key(self) -> str:
        key = self.settings.google_maps_api_key
        if not key:
            raise GoogleMapsUnavailableError(
                "GOOGLE_MAPS_API_KEY is not configured",
                reason="missing_api_key",
            )
        return key

    def _handle_http_error(self, exc: RedactedHttpError, op: str) -> GoogleMapsUnavailableError:
        code = exc.status_code
        if code == 403:
            reason = "http_403"
        elif code == 429:
            reason = "http_429"
        elif code is None:
            reason = "timeout_or_network"
        else:
            reason = f"http_{code}"
        return GoogleMapsUnavailableError(
            f"Google Maps {op} failed ({reason}): {exc.message}",
            reason=reason,
            status_code=code,
            extra_secrets=self.settings.secret_values(),
        )

    def _check_legacy_status(self, data: Any, op: str) -> Mapping[str, Any]:
        if not isinstance(data, Mapping):
            raise GoogleMapsUnavailableError(
                f"Invalid JSON payload from Google Maps {op}",
                reason="invalid_response",
                extra_secrets=self.settings.secret_values(),
            )
        status = str(data.get("status") or "").upper()
        if status in _LEGACY_FAIL_STATUSES:
            err_msg = str(data.get("error_message") or status)
            raise GoogleMapsUnavailableError(
                f"Google Maps {op} returned {status}: {err_msg}",
                reason=status.lower(),
                google_status=status,
                extra_secrets=self.settings.secret_values(),
            )
        return data

    # ------------------------------------------------------------------
    # Geocoding & Reverse Geocoding (Legacy ?key=, redacted by HttpClient)
    # ------------------------------------------------------------------

    async def geocode(
        self,
        query: str,
        *,
        limit: int = 3,
        allow_border_override: bool = False,
    ) -> list[GeoPoint]:
        key = self._require_api_key()
        q = query.strip()
        if not q:
            raise ValueError("Geocode query must not be empty")
        try:
            raw = await self.http.get_json(
                GOOGLE_GEOCODE_URL,
                params={
                    "address": q,
                    "region": "it",
                    "language": "it",
                    "components": "country:IT",
                    "key": key,
                },
                cache_provider="google_maps",
                cache_operation="geocode",
                cache_ttl_seconds=_GEOCODE_CACHE_TTL_S,
            )
        except RedactedHttpError as exc:
            raise self._handle_http_error(exc, "geocode") from None

        data = self._check_legacy_status(raw, "geocode")
        status = str(data.get("status") or "").upper()
        if status == "ZERO_RESULTS":
            return []
        if status != "OK":
            raise GoogleMapsUnavailableError(
                f"Google Maps geocode unexpected status: {status}",
                reason=status.lower() or "unexpected_status",
                google_status=status,
                extra_secrets=self.settings.secret_values(),
            )

        points: list[GeoPoint] = []
        for item in (data.get("results") or [])[: max(1, int(limit))]:
            if isinstance(item, Mapping):
                pt = _parse_google_geocode_result(
                    item, allow_border_override=allow_border_override
                )
                if pt is not None:
                    points.append(pt)
        return points

    async def reverse_geocode(
        self,
        lat: float,
        lon: float,
        *,
        allow_border_override: bool = False,
    ) -> GeoPoint:
        key = self._require_api_key()
        lat, lon = validate_lombardia_coords(lat, lon, allow_border_override=allow_border_override)
        try:
            raw = await self.http.get_json(
                GOOGLE_GEOCODE_URL,
                params={
                    "latlng": f"{lat:.6f},{lon:.6f}",
                    "language": "it",
                    "key": key,
                },
                cache_provider="google_maps",
                cache_operation="reverse_geocode",
                cache_ttl_seconds=_GEOCODE_CACHE_TTL_S,
            )
        except RedactedHttpError as exc:
            raise self._handle_http_error(exc, "reverse_geocode") from None

        data = self._check_legacy_status(raw, "reverse_geocode")
        results = data.get("results")
        if str(data.get("status") or "").upper() == "ZERO_RESULTS" or not results:
            return GeoPoint(
                lat=lat,
                lon=lon,
                precision="approximate",
                provider="google_maps",
                degraded_features=["google_reverse_no_result"],
                attributions=[ATTRIBUTIONS["google_maps"]],
            )
        first = results[0] if isinstance(results[0], Mapping) else {}
        pt = _parse_google_geocode_result(first, allow_border_override=allow_border_override)
        if pt is None:
            raise GoogleMapsUnavailableError(
                "Google reverse geocode returned unparseable geometry",
                reason="invalid_response",
            )
        pt.lat = lat
        pt.lon = lon
        return pt

    # ------------------------------------------------------------------
    # Places Nearby (New v1 — X-Goog-Api-Key + NO-SPACE X-Goog-FieldMask)
    # ------------------------------------------------------------------

    async def places_nearby(
        self,
        lat: float,
        lon: float,
        *,
        radius_m: int = 700,
        include_ratings: bool = False,
        max_results: int = 20,
        allow_border_override: bool = False,
    ) -> list[dict[str, Any]]:
        key = self._require_api_key()
        lat, lon = validate_lombardia_coords(lat, lon, allow_border_override=allow_border_override)
        field_mask = _assert_no_spaces_field_mask(
            PLACES_NEARBY_RATINGS_FIELD_MASK if include_ratings else PLACES_NEARBY_FIELD_MASK
        )
        body = {
            "includedTypes": list(_GOOGLE_NEARBY_TYPES),
            "maxResultCount": max(1, min(20, int(max_results))),
            "rankPreference": "DISTANCE",
            "languageCode": "it",
            "locationRestriction": {
                "circle": {
                    "center": {"latitude": round(lat, 6), "longitude": round(lon, 6)},
                    "radius": float(max(100, min(1500, int(radius_m)))),
                }
            },
        }
        try:
            data = await self.http.post_json(
                GOOGLE_PLACES_NEARBY_URL,
                headers={
                    "X-Goog-Api-Key": key,
                    "X-Goog-FieldMask": field_mask,
                },
                json_body=body,
                cache_provider="google_maps",
                cache_operation="places_nearby_ratings" if include_ratings else "places_nearby",
                cache_ttl_seconds=_PLACES_CACHE_TTL_S,
            )
        except RedactedHttpError as exc:
            raise self._handle_http_error(exc, "places_nearby") from None

        if not isinstance(data, Mapping):
            raise GoogleMapsUnavailableError(
                "Invalid Google Places Nearby response",
                reason="invalid_response",
            )
        places = data.get("places") or []
        return [dict(p) for p in places if isinstance(p, Mapping)]

    # ------------------------------------------------------------------
    # Routes Matrix v2 (DRIVE / WALK / BICYCLE ONLY; TRAFFIC_AWARE DRIVE-only!)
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
        # Enforce scope exclusion & coordinate validation BEFORE API key check so callers
        # always get crisp validation errors for transit / swapped coords.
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

        key = self._require_api_key()
        if not validated_dests:
            return CommuteMatrixResult(
                origin_lat=o_lat,
                origin_lon=o_lon,
                mode=valid_mode,
                departure_time=departure_time if valid_mode == "drive" else None,
                provider="google_maps",
                legs=[],
                attributions=[ATTRIBUTIONS["google_maps"]],
            )

        travel_mode = _GOOGLE_TRAVEL_MODES[valid_mode]
        body: dict[str, Any] = {
            "origins": [
                {
                    "waypoint": {
                        "location": {
                            "latLng": {
                                "latitude": round(o_lat, 6),
                                "longitude": round(o_lon, 6),
                            }
                        }
                    }
                }
            ],
            "destinations": [
                {
                    "waypoint": {
                        "location": {
                            "latLng": {
                                "latitude": round(float(d["lat"]), 6),
                                "longitude": round(float(d["lon"]), 6),
                            }
                        }
                    }
                }
                for d in validated_dests
            ],
            "travelMode": travel_mode,
            "languageCode": "it",
            "units": "METRIC",
        }
        # CRITICAL GUARD: NEVER send routingPreference ("TRAFFIC_AWARE") or departureTime when mode != DRIVE!
        if travel_mode == "DRIVE":
            body["routingPreference"] = "TRAFFIC_AWARE"
            if departure_time:
                body["departureTime"] = departure_time

        field_mask = _assert_no_spaces_field_mask(ROUTE_MATRIX_FIELD_MASK)
        try:
            raw = await self.http.post_json(
                GOOGLE_ROUTE_MATRIX_URL,
                headers={
                    "X-Goog-Api-Key": key,
                    "X-Goog-FieldMask": field_mask,
                },
                json_body=body,
                cache_provider="google_maps",
                cache_operation=f"route_matrix_{valid_mode}",
                cache_ttl_seconds=_ROUTES_CACHE_TTL_S,
            )
        except RedactedHttpError as exc:
            raise self._handle_http_error(exc, "route_matrix") from None

        if not isinstance(raw, list):
            raise GoogleMapsUnavailableError(
                "Unexpected Google Routes Matrix response (expected JSON list)",
                reason="invalid_response",
            )

        by_dest_idx: dict[int, Mapping[str, Any]] = {}
        for item in raw:
            if isinstance(item, Mapping) and item.get("destinationIndex") is not None:
                by_dest_idx[int(item["destinationIndex"])] = item

        legs: list[CommuteLeg] = []
        for idx, dest in enumerate(validated_dests):
            cell = by_dest_idx.get(idx)
            if not cell or str(cell.get("condition") or "").upper() not in {"", "ROUTE_EXISTS"}:
                legs.append(
                    CommuteLeg(
                        destination_name=str(dest["name"]),
                        destination_lat=float(dest["lat"]),
                        destination_lon=float(dest["lon"]),
                        mode=valid_mode,
                        provider="google_maps",
                        status="unreachable",
                        error=str(cell.get("condition") if cell else "missing_matrix_element"),
                    )
                )
                continue

            dur_s = _parse_proto_duration_s(cell.get("duration"))
            static_s = _parse_proto_duration_s(cell.get("staticDuration"))
            dist_m = (
                round(float(cell["distanceMeters"]), 1)
                if cell.get("distanceMeters") is not None
                else None
            )
            delay_min = (
                round((dur_s - static_s) / 60.0, 2)
                if dur_s is not None and static_s is not None
                else None
            )
            legs.append(
                CommuteLeg(
                    destination_name=str(dest["name"]),
                    destination_lat=float(dest["lat"]),
                    destination_lon=float(dest["lon"]),
                    mode=valid_mode,
                    distance_m=dist_m,
                    duration_s=round(dur_s, 1) if dur_s is not None else None,
                    duration_min=round(dur_s / 60.0, 2) if dur_s is not None else None,
                    static_duration_s=round(static_s, 1) if static_s is not None else None,
                    traffic_delay_min=delay_min,
                    provider="google_maps",
                    status="ok" if dur_s is not None else "unreachable",
                )
            )

        return CommuteMatrixResult(
            origin_lat=o_lat,
            origin_lon=o_lon,
            mode=valid_mode,
            departure_time=departure_time if travel_mode == "DRIVE" else None,
            provider="google_maps",
            legs=legs,
            attributions=[ATTRIBUTIONS["google_maps"]],
        )

    # ------------------------------------------------------------------
    # Air Quality v1 (X-Goog-Api-Key header)
    # ------------------------------------------------------------------

    async def get_air_quality(
        self,
        lat: float,
        lon: float,
        *,
        allow_border_override: bool = False,
    ) -> dict[str, Any]:
        key = self._require_api_key()
        lat, lon = validate_lombardia_coords(lat, lon, allow_border_override=allow_border_override)
        body = {
            "location": {"latitude": round(lat, 6), "longitude": round(lon, 6)},
            "extraComputations": [
                "LOCAL_AQI",
                "HEALTH_RECOMMENDATIONS",
                "POLLUTANT_CONCENTRATION",
            ],
            "universalAqi": True,
            "languageCode": "it",
        }
        try:
            data = await self.http.post_json(
                GOOGLE_AIR_QUALITY_URL,
                headers={"X-Goog-Api-Key": key},
                json_body=body,
                cache_provider="google_maps",
                cache_operation="air_quality",
                cache_ttl_seconds=_AQ_CACHE_TTL_S,
            )
        except RedactedHttpError as exc:
            raise self._handle_http_error(exc, "air_quality") from None

        if not isinstance(data, Mapping):
            raise GoogleMapsUnavailableError(
                "Invalid Google Air Quality response",
                reason="invalid_response",
            )

        pollutants: dict[str, Any] = {}
        for p in data.get("pollutants") or []:
            if isinstance(p, Mapping) and p.get("code"):
                conc = p.get("concentration") if isinstance(p.get("concentration"), Mapping) else {}
                pollutants[str(p["code"])] = {
                    "value": conc.get("value"),
                    "units": conc.get("units"),
                }

        return {
            "provider": "google_maps",
            "date_time": data.get("dateTime"),
            "region_code": data.get("regionCode"),
            "indexes": list(data.get("indexes") or []),
            "pollutants": pollutants,
            "health_recommendations": data.get("healthRecommendations") or {},
            "po_valley_caveat": PO_VALLEY_INVERSION_CAVEAT,
        }

    # ------------------------------------------------------------------
    # Solar Building Insights v1 (X-Goog-Api-Key header, requiredQuality=MEDIUM)
    # ------------------------------------------------------------------

    async def get_solar(
        self,
        lat: float,
        lon: float,
        *,
        required_quality: str = "MEDIUM",
        allow_border_override: bool = False,
    ) -> dict[str, Any]:
        key = self._require_api_key()
        lat, lon = validate_lombardia_coords(lat, lon, allow_border_override=allow_border_override)
        try:
            data = await self.http.get_json(
                GOOGLE_SOLAR_URL,
                params={
                    "location.latitude": f"{lat:.6f}",
                    "location.longitude": f"{lon:.6f}",
                    "requiredQuality": required_quality,
                },
                headers={"X-Goog-Api-Key": key},
                cache_provider="google_maps",
                cache_operation="solar",
                cache_ttl_seconds=_SOLAR_CACHE_TTL_S,
            )
        except RedactedHttpError as exc:
            raise self._handle_http_error(exc, "solar") from None

        if not isinstance(data, Mapping):
            raise GoogleMapsUnavailableError(
                "Invalid Google Solar response",
                reason="invalid_response",
            )
        pot = data.get("solarPotential") if isinstance(data.get("solarPotential"), Mapping) else {}
        whole_roof = (
            pot.get("wholeRoofStats") if isinstance(pot.get("wholeRoofStats"), Mapping) else {}
        )
        return {
            "provider": "google_maps",
            "imagery_date": data.get("imageryDate"),
            "imagery_quality": data.get("imageryQuality"),
            "max_sunshine_hours_per_year": pot.get("maxSunshineHoursPerYear"),
            "max_array_panels_count": pot.get("maxArrayPanelsCount"),
            "whole_roof_area_m2": whole_roof.get("areaMeters2"),
            "roof_segments_count": len(pot.get("roofSegmentStats") or []),
        }

    # ------------------------------------------------------------------
    # Elevation (Legacy ?key=, redacted by HttpClient)
    # ------------------------------------------------------------------

    async def get_elevation(
        self,
        lat: float,
        lon: float,
        *,
        allow_border_override: bool = False,
    ) -> float:
        key = self._require_api_key()
        lat, lon = validate_lombardia_coords(lat, lon, allow_border_override=allow_border_override)
        try:
            raw = await self.http.get_json(
                GOOGLE_ELEVATION_URL,
                params={"locations": f"{lat:.6f},{lon:.6f}", "key": key},
                cache_provider="google_maps",
                cache_operation="elevation",
                cache_ttl_seconds=_ELEVATION_CACHE_TTL_S,
            )
        except RedactedHttpError as exc:
            raise self._handle_http_error(exc, "elevation") from None

        data = self._check_legacy_status(raw, "elevation")
        results = data.get("results")
        if str(data.get("status") or "").upper() != "OK" or not results:
            raise GoogleMapsUnavailableError(
                f"Google Elevation returned no results (status={data.get('status')})",
                reason="no_results",
                google_status=str(data.get("status") or ""),
            )
        return round(float(results[0]["elevation"]), 1)

    # ------------------------------------------------------------------
    # Street View Metadata (Free, returns pano_id, date, clickable URL)
    # ------------------------------------------------------------------

    async def get_street_view_metadata(
        self,
        lat: float,
        lon: float,
        *,
        radius_m: int = 50,
        allow_border_override: bool = False,
    ) -> dict[str, Any]:
        key = self._require_api_key()
        lat, lon = validate_lombardia_coords(lat, lon, allow_border_override=allow_border_override)
        try:
            raw = await self.http.get_json(
                GOOGLE_STREETVIEW_META_URL,
                params={
                    "location": f"{lat:.6f},{lon:.6f}",
                    "radius": str(max(10, min(500, int(radius_m)))),
                    "source": "outdoor",
                    "key": key,
                },
                cache_provider="google_maps",
                cache_operation="streetview_metadata",
                cache_ttl_seconds=_STREETVIEW_CACHE_TTL_S,
            )
        except RedactedHttpError as exc:
            raise self._handle_http_error(exc, "street_view_metadata") from None

        data = self._check_legacy_status(raw, "street_view_metadata")
        status = str(data.get("status") or "").upper()
        if status == "ZERO_RESULTS":
            return {
                "provider": "google_maps",
                "available": False,
                "pano_id": None,
                "date": None,
                "location": None,
                "copyright": None,
                "street_view_url": street_view_deep_link(lat, lon),
            }
        if status != "OK":
            raise GoogleMapsUnavailableError(
                f"Google Street View Metadata returned status={status}",
                reason=status.lower() or "unexpected_status",
                google_status=status,
            )

        pano_id = str(data.get("pano_id") or "") or None
        return {
            "provider": "google_maps",
            "available": True,
            "pano_id": pano_id,
            "date": data.get("date"),
            "location": data.get("location"),
            "copyright": data.get("copyright"),
            "street_view_url": street_view_deep_link(lat, lon, pano_id=pano_id),
        }
