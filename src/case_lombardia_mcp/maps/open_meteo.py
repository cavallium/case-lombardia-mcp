"""Zero-key Open-Meteo (Air Quality CAMS, Solar, Elevation DEM) + optional RL PRIM Radon client."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from case_lombardia_mcp.geo_math import validate_lombardia_coords
from case_lombardia_mcp.http_client import HttpClient, RedactedHttpError
from case_lombardia_mcp.shared_utils import parse_finite_float

logger = logging.getLogger(__name__)

OPEN_METEO_AQI_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"
RL_PRIM_RADON_IDENTIFY_URL = (
    "https://www.cartografia.servizirl.it/arcgis/rest/services/PRIM/Prim_wk/MapServer/identify"
)

AQI_CACHE_TTL_S = 3_600  # 1 hour
SOLAR_CACHE_TTL_S = 6 * 3_600  # 6 hours
ELEVATION_CACHE_TTL_S = 90 * 86_400  # 90 days
RADON_CACHE_TTL_S = 90 * 86_400  # 90 days

PO_VALLEY_INVERSION_CAVEAT = (
    "Po Valley (Pianura Padana) experiences severe winter PM2.5/PM10 thermal inversions "
    "(Nov–Feb); a single point-in-time AQI snapshot does not reflect seasonal winter peaks."
)


def _eaqi_category(eaqi: Any) -> str | None:
    val = parse_finite_float(eaqi)
    if val is None:
        return None
    if val <= 20:
        return "Good"
    if val <= 40:
        return "Fair"
    if val <= 60:
        return "Moderate"
    if val <= 80:
        return "Poor"
    if val <= 100:
        return "Very Poor"
    return "Extremely Poor"


class OpenMeteoClient:
    """Zero-key environmental data client: Open-Meteo (AQI/Solar/Elevation) + RL PRIM Radon."""

    def __init__(self, http_client: HttpClient) -> None:
        self.http = http_client

    async def get_air_quality(
        self,
        lat: float,
        lon: float,
        *,
        allow_border_override: bool = False,
    ) -> dict[str, Any]:
        """Fetch zero-key CAMS Europe air quality snapshot from Open-Meteo."""
        lat, lon = validate_lombardia_coords(lat, lon, allow_border_override=allow_border_override)
        data = await self.http.get_json(
            OPEN_METEO_AQI_URL,
            params={
                "latitude": f"{lat:.5f}",
                "longitude": f"{lon:.5f}",
                "current": "european_aqi,pm10,pm2_5,nitrogen_dioxide,ozone",
                "timezone": "Europe/Rome",
            },
            cache_provider="open_meteo",
            cache_operation="air_quality",
            cache_ttl_seconds=AQI_CACHE_TTL_S,
            cache_validator=lambda d: (
                isinstance(d, dict) and isinstance(d.get("current"), dict) and not d.get("error")
            ),
        )
        current = data.get("current") if isinstance(data, Mapping) else None
        if not isinstance(current, Mapping):
            raise ValueError("Missing 'current' block in Open-Meteo air quality response")

        eaqi = current.get("european_aqi")
        return {
            "provider": "open_meteo",
            "time": current.get("time"),
            "european_aqi": eaqi,
            "eaqi_category": _eaqi_category(eaqi),
            "pm10": current.get("pm10"),
            "pm2_5": current.get("pm2_5"),
            "nitrogen_dioxide": current.get("nitrogen_dioxide"),
            "ozone": current.get("ozone"),
            "units": {
                "pm10": "µg/m³",
                "pm2_5": "µg/m³",
                "nitrogen_dioxide": "µg/m³",
                "ozone": "µg/m³",
            },
            "po_valley_caveat": PO_VALLEY_INVERSION_CAVEAT,
        }

    async def get_solar(
        self,
        lat: float,
        lon: float,
        *,
        forecast_days: int = 7,
        allow_border_override: bool = False,
    ) -> dict[str, Any]:
        """Fetch zero-key daily sunshine duration & shortwave solar radiation from Open-Meteo."""
        lat, lon = validate_lombardia_coords(lat, lon, allow_border_override=allow_border_override)
        days = max(1, min(16, int(forecast_days)))
        data = await self.http.get_json(
            OPEN_METEO_FORECAST_URL,
            params={
                "latitude": f"{lat:.5f}",
                "longitude": f"{lon:.5f}",
                "daily": "sunshine_duration,shortwave_radiation_sum",
                "forecast_days": str(days),
                "timezone": "Europe/Rome",
            },
            cache_provider="open_meteo",
            cache_operation="solar",
            cache_ttl_seconds=SOLAR_CACHE_TTL_S,
            cache_validator=lambda d: (
                isinstance(d, dict) and isinstance(d.get("daily"), dict) and not d.get("error")
            ),
        )
        daily = data.get("daily") if isinstance(data, Mapping) else None
        if not isinstance(daily, Mapping):
            raise ValueError("Missing 'daily' block in Open-Meteo solar response")

        raw_sunshine = daily.get("sunshine_duration")
        sunshine_entries = raw_sunshine if isinstance(raw_sunshine, list) else []
        sunshine_h: list[float | None] = []
        valid_sunshine_h: list[float] = []
        for raw_v in sunshine_entries:
            val = parse_finite_float(raw_v)
            if val is None:
                sunshine_h.append(None)
            else:
                hours = round(val / 3600.0, 2)
                sunshine_h.append(hours)
                valid_sunshine_h.append(hours)

        raw_radiation = daily.get("shortwave_radiation_sum")
        radiation_entries = raw_radiation if isinstance(raw_radiation, list) else []
        radiation: list[float | None] = []
        valid_radiation: list[float] = []
        for raw_v in radiation_entries:
            val = parse_finite_float(raw_v)
            if val is None:
                radiation.append(None)
            else:
                rad = round(val, 2)
                radiation.append(rad)
                valid_radiation.append(rad)

        avg_sunshine_h = (
            round(sum(valid_sunshine_h) / len(valid_sunshine_h), 2)
            if valid_sunshine_h
            else None
        )
        avg_rad = (
            round(sum(valid_radiation) / len(valid_radiation), 2)
            if valid_radiation
            else None
        )

        raw_dates = daily.get("time")
        dates = list(raw_dates) if isinstance(raw_dates, list) else []

        return {
            "provider": "open_meteo",
            "dates": dates,
            "daily_sunshine_hours": sunshine_h,
            "daily_shortwave_radiation_mj_m2": radiation,
            "avg_sunshine_hours_day": avg_sunshine_h,
            "avg_shortwave_radiation_mj_m2_day": avg_rad,
        }

    async def get_elevation(
        self,
        lat: float,
        lon: float,
        *,
        allow_border_override: bool = False,
    ) -> float:
        """Fetch terrain elevation in meters from Open-Meteo DEM (sole zero-key elevation fallback)."""
        lat, lon = validate_lombardia_coords(lat, lon, allow_border_override=allow_border_override)
        data = await self.http.get_json(
            OPEN_METEO_ELEVATION_URL,
            params={
                "latitude": f"{lat:.5f}",
                "longitude": f"{lon:.5f}",
            },
            cache_provider="open_meteo",
            cache_operation="elevation",
            cache_ttl_seconds=ELEVATION_CACHE_TTL_S,
            cache_validator=lambda d: (
                isinstance(d, dict)
                and isinstance(d.get("elevation"), list)
                and len(d["elevation"]) > 0
                and parse_finite_float(d["elevation"][0]) is not None
                and not d.get("error")
            ),
        )
        elevations = data.get("elevation") if isinstance(data, Mapping) else None
        raw_elev = elevations[0] if isinstance(elevations, list) and elevations else None
        elev = parse_finite_float(raw_elev)
        if elev is None:
            raise ValueError("Missing or invalid elevation value in Open-Meteo elevation response")
        return round(elev, 1)

    async def get_radon(
        self,
        lat: float,
        lon: float,
        *,
        timeout_s: float = 8.0,
        allow_border_override: bool = False,
    ) -> dict[str, Any] | None:
        """Query optional Regione Lombardia PRIM Radon (layer 12, sr=4326); gracefully return None on error."""
        lat, lon = validate_lombardia_coords(lat, lon, allow_border_override=allow_border_override)
        delta = 0.01
        params = {
            "geometry": f"{lon:.6f},{lat:.6f}",
            "geometryType": "esriGeometryPoint",
            "sr": "4326",
            "layers": "all:12",
            "tolerance": "3",
            "mapExtent": f"{lon - delta:.6f},{lat - delta:.6f},{lon + delta:.6f},{lat + delta:.6f}",
            "imageDisplay": "400,400,96",
            "returnGeometry": "false",
            "f": "json",
        }
        try:
            data = await self.http.get_json(
                RL_PRIM_RADON_IDENTIFY_URL,
                params=params,
                timeout=timeout_s,
                cache_provider="rl_prim",
                cache_operation="radon_l12",
                cache_ttl_seconds=RADON_CACHE_TTL_S,
                cache_validator=lambda d: (
                    isinstance(d, dict) and "error" not in d and isinstance(d.get("results"), list)
                ),
                allow_text_plain_json=True,
            )
        except (RedactedHttpError, TimeoutError, ValueError) as exc:
            logger.debug("RL PRIM radon identify failed at (%.5f, %.5f): %s", lat, lon, exc)
            return None

        if not isinstance(data, Mapping) or "error" in data:
            logger.debug(
                "RL PRIM radon identify returned error payload at (%.5f, %.5f): %s",
                lat,
                lon,
                data.get("error") if isinstance(data, Mapping) else type(data).__name__,
            )
            return None
        results = data.get("results")
        if not isinstance(results, list):
            logger.debug(
                "RL PRIM radon identify returned non-list results at (%.5f, %.5f): %s",
                lat,
                lon,
                type(results).__name__,
            )
            return None
        if not results:
            return {
                "provider": "rl_prim",
                "layer_id": 12,
                "in_priority_area": False,
                "attributes": {},
            }

        first: Mapping[str, Any] = results[0] if isinstance(results[0], Mapping) else {}
        raw_attrs = first.get("attributes")
        attrs: Mapping[str, Any] = raw_attrs if isinstance(raw_attrs, Mapping) else {}
        return {
            "provider": "rl_prim",
            "layer_id": first.get("layerId", 12),
            "layer_name": first.get("layerName"),
            "in_priority_area": True,
            "attributes": dict(attrs),
        }
