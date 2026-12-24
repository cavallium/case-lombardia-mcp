"""Comprehensive offline unit and respx-mocked tests for the maps geospatial slice."""

from __future__ import annotations

import asyncio
import json
import logging
import time

import httpx
import pytest
import respx

from case_lombardia_mcp.config import (
    EXCLUDED_TPL_MCP,
    LOMBARDIA_BORDER_BOUNDS,
    LOMBARDIA_BOUNDS,
    Settings,
)
from case_lombardia_mcp.db import Database
from case_lombardia_mcp.geo_math import CoordinateValidationError
from case_lombardia_mcp.http_client import HttpClient
from case_lombardia_mcp.lombardia import ATTRIBUTIONS
from case_lombardia_mcp.maps import (
    OVERPASS_MIRRORS,
    PLACES_NEARBY_FIELD_MASK,
    PLACES_NEARBY_RATINGS_FIELD_MASK,
    PO_VALLEY_INVERSION_CAVEAT,
    ROUTE_MATRIX_FIELD_MASK,
    GoogleMapsClient,
    GoogleMapsUnavailableError,
    MapsService,
    OpenMeteoClient,
    OsmClient,
    build_overpass_query,
    compute_quietness_score,
    compute_walkability_score,
    evaluate_airport_exposure,
    parse_nominatim_address,
    validate_commute_mode,
)

# Reference Lombardia coordinates
MILANO_VIA_TORINO = (45.4626440, 9.1871077)
MILANO_GAE_AULENTI = (45.4835, 9.1900)
MILANO_LAMBRATE = (45.4840, 9.2370)
LINATE_NEARBY = (45.4620, 9.2750)  # ~1.9 km north of Linate runway 18/36
COMO_CENTER = (45.8081, 9.0852)


def _google_settings(base_settings: Settings, key: str = "AIza-TEST-SECRET-KEY-999") -> Settings:
    return base_settings.model_copy(update={"google_maps_api_key": key})


# ---------------------------------------------------------------------------
# 1. Strict Scope Exclusions & Coordinate Validation
# ---------------------------------------------------------------------------


class TestValidationAndScope:
    @pytest.mark.parametrize("mode", ["drive", "bike", "walk", "DRIVE", " Walk "])
    def test_valid_commute_modes(self, mode: str) -> None:
        assert validate_commute_mode(mode) in {"drive", "bike", "walk"}

    @pytest.mark.parametrize("bad_mode", ["transit", "TRANSIT", "public_transport", "tpl", "train"])
    def test_transit_mode_rejected_with_tpl_reference(self, bad_mode: str) -> None:
        with pytest.raises(ValueError, match=EXCLUDED_TPL_MCP):
            validate_commute_mode(bad_mode)

    def test_unknown_mode_rejected(self) -> None:
        with pytest.raises(ValueError, match=f"drive.*{EXCLUDED_TPL_MCP}"):
            validate_commute_mode("helicopter")

    async def test_swapped_lon_lat_rejected_across_service(self, http_client: HttpClient) -> None:
        service = MapsService(http_client)
        swapped_lat, swapped_lon = 9.1871, 45.4626

        with pytest.raises(CoordinateValidationError, match="swapped"):
            await service.reverse_geocode(swapped_lat, swapped_lon)

        with pytest.raises(CoordinateValidationError, match="swapped"):
            await service.neighborhood_audit(swapped_lat, swapped_lon)

        with pytest.raises(CoordinateValidationError, match="swapped"):
            await service.environment_check(swapped_lat, swapped_lon)

        with pytest.raises(CoordinateValidationError, match="swapped"):
            await service.commute_matrix(
                swapped_lat,
                swapped_lon,
                [{"name": "Gae Aulenti", "lat": MILANO_GAE_AULENTI[0], "lon": MILANO_GAE_AULENTI[1]}],
                mode="drive",
            )

        with pytest.raises(CoordinateValidationError, match="swapped"):
            await service.commute_matrix(
                MILANO_VIA_TORINO[0],
                MILANO_VIA_TORINO[1],
                [{"name": "Swapped Dest", "lat": swapped_lat, "lon": swapped_lon}],
                mode="walk",
            )

    async def test_commute_matrix_service_rejects_transit(self, http_client: HttpClient) -> None:
        service = MapsService(http_client)
        with pytest.raises(ValueError, match=EXCLUDED_TPL_MCP):
            await service.commute_matrix(
                MILANO_VIA_TORINO[0],
                MILANO_VIA_TORINO[1],
                [{"name": "Duomo", "lat": 45.4642, "lon": 9.1900}],
                mode="transit",
            )


# ---------------------------------------------------------------------------
# 2. Nominatim Geocoding & Milan/Rodano Fix + 90d Cache
# ---------------------------------------------------------------------------


class TestNominatim:
    def test_milan_rodano_precedence_fix(self) -> None:
        # Exact live-observed Nominatim quirk: municipality="Rodano" alongside city="Milano"
        raw_address = {
            "road": "Via Torino",
            "house_number": "21",
            "neighbourhood": "Cinque Vie",
            "suburb": "Municipio 1",
            "city": "Milano",
            "municipality": "Rodano",
            "ISO3166-2-lvl6": "IT-MI",
            "postcode": "20123",
            "country": "Italia",
        }
        parsed = parse_nominatim_address(raw_address)
        assert parsed["comune"] == "Milano"
        assert parsed["quartiere"] == "Cinque Vie"
        assert parsed["provincia"] == "MI"
        assert parsed["street"] == "Via Torino"
        assert parsed["house_number"] == "21"
        assert parsed["postcode"] == "20123"

    def test_quartiere_precedence_quarter_over_neighbourhood_over_suburb(self) -> None:
        raw_address = {
            "road": "Via Pietro Borsieri",
            "quarter": "Isola",
            "neighbourhood": "Zona 9",
            "suburb": "Municipio 9",
            "city": "Milano",
            "municipality": "Rodano",
        }
        parsed = parse_nominatim_address(raw_address)
        assert parsed["comune"] == "Milano"
        assert parsed["quartiere"] == "Isola"

    def test_comune_precedence_fallback_chain(self) -> None:
        assert parse_nominatim_address({"town": "Segrate", "municipality": "Other"})["comune"] == "Segrate"
        assert parse_nominatim_address({"village": "Blevio", "municipality": "Other"})["comune"] == "Blevio"
        assert parse_nominatim_address({"hamlet": "San Giovanni", "municipality": "Other"})["comune"] == "San Giovanni"
        assert parse_nominatim_address({"municipality": "Rodano"})["comune"] == "Rodano"

    @respx.mock
    async def test_nominatim_forward_geocode_params_and_cache(
        self,
        http_client: HttpClient,
        db: Database,
    ) -> None:
        payload = [
            {
                "place_id": 123456,
                "lat": "45.4626440",
                "lon": "9.1871077",
                "display_name": "21, Via Torino, Cinque Vie, Milano, Lombardia, 20123, Italia",
                "addresstype": "building",
                "address": {
                    "road": "Via Torino",
                    "house_number": "21",
                    "neighbourhood": "Cinque Vie",
                    "suburb": "Municipio 1",
                    "city": "Milano",
                    "municipality": "Rodano",
                    "ISO3166-2-lvl6": "IT-MI",
                    "postcode": "20123",
                },
            }
        ]
        route = respx.get("https://nominatim.openstreetmap.org/search").mock(
            return_value=httpx.Response(200, json=payload)
        )

        client = OsmClient(http_client)
        pts1 = await client.geocode("Via Torino 21, Milano")
        pts2 = await client.geocode("Via Torino 21, Milano")  # SQLite cache hit!

        assert route.call_count == 1
        req = route.calls[0].request
        min_lat, min_lon, max_lat, max_lon = LOMBARDIA_BOUNDS
        assert req.url.params["viewbox"] == f"{min_lon},{max_lat},{max_lon},{min_lat}"
        assert req.url.params["bounded"] == "1"
        assert req.url.params["countrycodes"] == "it"
        assert req.url.params["format"] == "jsonv2"
        assert "case-lombardia-mcp" in req.headers["user-agent"]

        assert len(pts1) == 1
        assert pts1[0].comune == "Milano"
        assert pts1[0].quartiere == "Cinque Vie"
        assert pts1[0].provincia == "MI"
        assert pts1[0].precision == "exact"
        assert ATTRIBUTIONS["osm"] in pts1[0].attributions
        assert pts2[0].lat == pts1[0].lat

    @respx.mock
    async def test_nominatim_reverse_geocode(self, http_client: HttpClient) -> None:
        payload = {
            "place_id": 789,
            "lat": "45.4626440",
            "lon": "9.1871077",
            "display_name": "21, Via Torino, Milano",
            "address": {
                "road": "Via Torino",
                "house_number": "21",
                "quarter": "Centro Storico",
                "city": "Milano",
                "municipality": "Rodano",
                "ISO3166-2-lvl6": "IT-MI",
                "postcode": "20123",
            },
        }
        respx.get("https://nominatim.openstreetmap.org/reverse").mock(
            return_value=httpx.Response(200, json=payload)
        )
        client = OsmClient(http_client)
        pt = await client.reverse_geocode(*MILANO_VIA_TORINO)
        assert pt.comune == "Milano"
        assert pt.quartiere == "Centro Storico"
        assert pt.provincia == "MI"
        assert pt.provider == "nominatim"


# ---------------------------------------------------------------------------
# 3. Overpass 4-Mirror Failover, 14s Budget, Airport Corridors & Scoring Math
# ---------------------------------------------------------------------------


class TestOverpassAndScoring:
    def test_static_airport_corridor_detection(self) -> None:
        # ~1.9 km north of Linate runway 18/36 -> high exposure & aligned with runway
        exposures = evaluate_airport_exposure(*LINATE_NEARBY)
        assert len(exposures) >= 1
        lin = next(e for e in exposures if e["airport_code"] == "LIN")
        assert lin["exposure_tier"] == "high"
        assert lin["aligned_with_runway"] is True
        assert lin["distance_km"] < 3.0

        # Como center is far from all 5 Lombardia airports
        como_exposures = evaluate_airport_exposure(*COMO_CENTER)
        assert como_exposures == []

    def test_quietness_score_deterministic_penalties(self) -> None:
        # Quiet residential point: no nuisances, no airport -> 100
        score, penalties = compute_quietness_score(
            nearest_nuisances_m={},
            bars_pubs_within_150m=0,
            airport_exposure=[],
        )
        assert score == 100.0
        assert penalties == []

        # Noisy point: motorway <100m (-35), heavy rail 120m (-15), tram 30m (-12), 5 bars (-20) -> 18
        score2, penalties2 = compute_quietness_score(
            nearest_nuisances_m={
                "motorway_trunk": 80.0,
                "heavy_rail": 120.0,
                "tram": 30.0,
            },
            bars_pubs_within_150m=5,
            airport_exposure=[],
        )
        assert score2 == pytest.approx(18.0)
        assert len(penalties2) == 4

        # High airport corridor adds -30 and clamps floor at 0.0
        score3, _ = compute_quietness_score(
            nearest_nuisances_m={
                "motorway_trunk": 50.0,
                "heavy_rail": 60.0,
                "nightclub": 90.0,
                "industrial_landfill": 150.0,
            },
            bars_pubs_within_150m=6,
            airport_exposure=[{"airport_code": "LIN", "exposure_tier": "high", "distance_km": 1.8}],
        )
        assert score3 == 0.0

    def test_walkability_score_category_caps(self) -> None:
        # Zero amenities -> 0
        assert compute_walkability_score({}, {}) == 0.0

        # Only supermarkets (even 50 of them!) cannot exceed 25 pts
        only_supermarkets = compute_walkability_score(
            {"supermarket_grocery": 50},
            {"supermarket_grocery": 40.0},
        )
        assert only_supermarkets == pytest.approx(25.0)

        # Full rich neighborhood across all 6 categories caps at 100
        full_score = compute_walkability_score(
            {
                "supermarket_grocery": 6,
                "pharmacy_clinic": 4,
                "park_green": 5,
                "school": 3,
                "ev_charging": 3,
                "cycleway": 4,
            },
            {
                "supermarket_grocery": 120.0,
                "pharmacy_clinic": 150.0,
                "park_green": 100.0,
                "school": 250.0,
                "ev_charging": 200.0,
                "cycleway": 150.0,
            },
        )
        assert full_score == pytest.approx(100.0)

    @respx.mock
    async def test_overpass_4_mirror_failover_and_grid_cache(self, http_client: HttpClient) -> None:
        # Mirror 1 -> 502, Mirror 2 -> 504, Mirror 3 -> 200 OK
        r1 = respx.post(OVERPASS_MIRRORS[0]).mock(return_value=httpx.Response(502, text="Bad Gateway"))
        r2 = respx.post(OVERPASS_MIRRORS[1]).mock(return_value=httpx.Response(504, text="Timeout"))
        sample_elements = {
            "elements": [
                {
                    "type": "node",
                    "id": 1,
                    "lat": MILANO_LAMBRATE[0] + 0.0005,
                    "lon": MILANO_LAMBRATE[1],
                    "tags": {"shop": "supermarket", "name": "Esselunga"},
                },
                {
                    "type": "node",
                    "id": 2,
                    "lat": MILANO_LAMBRATE[0],
                    "lon": MILANO_LAMBRATE[1] + 0.0008,
                    "tags": {"amenity": "pharmacy"},
                },
                {
                    "type": "way",
                    "id": 3,
                    "center": {"lat": MILANO_LAMBRATE[0] + 0.0004, "lon": MILANO_LAMBRATE[1]},
                    "tags": {"highway": "motorway"},
                },
                {
                    "type": "way",
                    "id": 4,
                    "center": {"lat": MILANO_LAMBRATE[0] + 0.0010, "lon": MILANO_LAMBRATE[1]},
                    "tags": {"leisure": "park"},
                },
            ]
        }
        r3 = respx.post(OVERPASS_MIRRORS[2]).mock(return_value=httpx.Response(200, json=sample_elements))
        r4 = respx.post(OVERPASS_MIRRORS[3]).mock(return_value=httpx.Response(504, text="Timeout"))

        client = OsmClient(http_client)
        audit = await client.neighborhood_audit(*MILANO_LAMBRATE, radius_m=700)

        assert r1.call_count == 1
        assert r2.call_count == 1
        assert r3.call_count == 1
        assert r4.call_count == 0
        assert audit.provider == "overpass"
        assert audit.amenity_counts["supermarket_grocery"] == 1
        assert audit.amenity_counts["pharmacy_clinic"] == 1
        assert audit.amenity_counts["park_green"] == 1
        assert audit.nuisance_counts["motorway_trunk"] == 1
        assert audit.quietness_score < 100.0
        assert audit.walkability_score > 0.0
        assert ATTRIBUTIONS["osm"] in audit.attributions

        # Nearby point within same 3-decimal grid cell (~111m) hits SQLite cache with zero HTTP calls!
        audit_cached = await client.neighborhood_audit(
            MILANO_LAMBRATE[0] + 0.0001,
            MILANO_LAMBRATE[1] + 0.0001,
            radius_m=700,
        )
        assert r1.call_count == 1
        assert r3.call_count == 1
        assert audit_cached.amenity_counts["supermarket_grocery"] == 1

    @respx.mock
    async def test_overpass_all_mirrors_fail_returns_airport_only_degraded(
        self,
        http_client: HttpClient,
    ) -> None:
        for mirror in OVERPASS_MIRRORS:
            respx.post(mirror).mock(return_value=httpx.Response(504, text="Gateway Timeout"))

        client = OsmClient(http_client)
        audit = await client.neighborhood_audit(*LINATE_NEARBY, radius_m=700)

        assert audit.provider == "overpass_degraded"
        assert "overpass_all_mirrors_failed" in audit.degraded_features
        assert audit.walkability_score == 0.0
        # Static Linate corridor still works and deducts -30 from quietness!
        assert any(a["airport_code"] == "LIN" for a in audit.airport_exposure)
        assert audit.quietness_score == pytest.approx(70.0)

    @respx.mock
    async def test_overpass_strict_wall_clock_budget_enforced(self, http_client: HttpClient) -> None:
        async def slow_handler(request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(2.0)
            return httpx.Response(200, json={"elements": []})

        for mirror in OVERPASS_MIRRORS:
            respx.post(mirror).mock(side_effect=slow_handler)

        client = OsmClient(http_client, overpass_total_budget_s=0.35)
        t0 = time.monotonic()
        audit = await client.neighborhood_audit(*LINATE_NEARBY, radius_m=700)
        elapsed = time.monotonic() - t0

        assert elapsed < 1.2
        assert audit.provider == "overpass_degraded"
        assert "overpass_all_mirrors_failed" in audit.degraded_features
        assert any(a["airport_code"] == "LIN" for a in audit.airport_exposure)


# ---------------------------------------------------------------------------
# 4. Routing: Valhalla FOSSGIS -> FOSSGIS OSRM Fallback
# ---------------------------------------------------------------------------


class TestOsmRouting:
    @respx.mock
    async def test_valhalla_primary_matrix(self, http_client: HttpClient) -> None:
        valhalla_resp = {
            "sources_to_targets": [
                [
                    {"distance": 5.33, "time": 1153, "from_index": 0, "to_index": 0},
                    {"distance": 2.76, "time": 620, "from_index": 0, "to_index": 1},
                ]
            ]
        }
        route = respx.post("https://valhalla1.openstreetmap.de/sources_to_targets").mock(
            return_value=httpx.Response(200, json=valhalla_resp)
        )

        client = OsmClient(http_client)
        res = await client.commute_matrix(
            MILANO_VIA_TORINO[0],
            MILANO_VIA_TORINO[1],
            [
                {"name": "Gae Aulenti", "lat": MILANO_GAE_AULENTI[0], "lon": MILANO_GAE_AULENTI[1]},
                {"name": "Lambrate", "lat": MILANO_LAMBRATE[0], "lon": MILANO_LAMBRATE[1]},
            ],
            mode="bike",
        )
        assert route.call_count == 1
        sent_body = json.loads(route.calls[0].request.content)
        assert sent_body["costing"] == "bicycle"
        assert res.provider == "valhalla"
        assert len(res.legs) == 2
        assert res.legs[0].distance_m == pytest.approx(5330.0)
        assert res.legs[0].duration_s == pytest.approx(1153.0)
        assert res.legs[0].duration_min == pytest.approx(19.22, abs=0.02)
        assert res.degraded_features == []

    @respx.mock
    async def test_valhalla_failure_falls_back_to_fossgis_osrm(self, http_client: HttpClient) -> None:
        respx.post("https://valhalla1.openstreetmap.de/sources_to_targets").mock(
            return_value=httpx.Response(503, text="Service Unavailable")
        )
        osrm_route = respx.get(
            "https://routing.openstreetmap.de/routed-foot/table/v1/foot/"
            f"{MILANO_VIA_TORINO[1]:.6f},{MILANO_VIA_TORINO[0]:.6f};"
            f"{MILANO_GAE_AULENTI[1]:.6f},{MILANO_GAE_AULENTI[0]:.6f}"
        ).mock(
            return_value=httpx.Response(
                200,
                json={
                    "code": "Ok",
                    "durations": [[2188.0]],
                    "distances": [[2735.0]],
                },
            )
        )

        client = OsmClient(http_client)
        res = await client.commute_matrix(
            MILANO_VIA_TORINO[0],
            MILANO_VIA_TORINO[1],
            [{"name": "Gae Aulenti", "lat": MILANO_GAE_AULENTI[0], "lon": MILANO_GAE_AULENTI[1]}],
            mode="walk",
        )

        assert osrm_route.call_count == 1
        assert "router.project-osrm.org" not in str(osrm_route.calls[0].request.url)
        assert res.provider == "fossgis_osrm"
        assert "valhalla_fallback_to_fossgis_osrm" in res.degraded_features
        assert res.legs[0].distance_m == pytest.approx(2735.0)
        assert res.legs[0].duration_s == pytest.approx(2188.0)


# ---------------------------------------------------------------------------
# 5. Open-Meteo (AQI, Solar, Elevation) + RL PRIM Radon
# ---------------------------------------------------------------------------


class TestOpenMeteoAndRadon:
    @respx.mock
    async def test_open_meteo_aqi_solar_elevation_and_rl_radon(self, http_client: HttpClient) -> None:
        respx.get("https://air-quality-api.open-meteo.com/v1/air-quality").mock(
            return_value=httpx.Response(
                200,
                json={
                    "current": {
                        "time": "2026-12-24T12:00",
                        "european_aqi": 51,
                        "pm10": 40.1,
                        "pm2_5": 33.4,
                        "nitrogen_dioxide": 27.1,
                        "ozone": 27.0,
                    }
                },
            )
        )
        respx.get("https://api.open-meteo.com/v1/forecast").mock(
            return_value=httpx.Response(
                200,
                json={
                    "daily": {
                        "time": ["2026-12-24", "2026-12-25"],
                        "sunshine_duration": [21600.0, 25200.0],
                        "shortwave_radiation_sum": [6.5, 7.5],
                    }
                },
            )
        )
        respx.get("https://api.open-meteo.com/v1/elevation").mock(
            return_value=httpx.Response(200, json={"elevation": [139.0]})
        )
        radon_route = respx.get(
            "https://www.cartografia.servizirl.it/arcgis/rest/services/PRIM/Prim_wk/MapServer/identify"
        ).mock(
            return_value=httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "layerId": 12,
                            "layerName": "Aree prioritarie radon",
                            "attributes": {"COMUNE": "MILANO", "PRIORITA": "Bassa"},
                        }
                    ]
                },
            )
        )

        client = OpenMeteoClient(http_client)
        aq = await client.get_air_quality(*MILANO_VIA_TORINO)
        solar = await client.get_solar(*MILANO_VIA_TORINO)
        elev = await client.get_elevation(*MILANO_VIA_TORINO)
        radon = await client.get_radon(*MILANO_VIA_TORINO)

        assert aq["european_aqi"] == 51
        assert aq["pm2_5"] == pytest.approx(33.4)
        assert aq["eaqi_category"] == "Moderate"
        assert solar["avg_sunshine_hours_day"] == pytest.approx(6.5)
        assert solar["avg_shortwave_radiation_mj_m2_day"] == pytest.approx(7.0)
        assert elev == pytest.approx(139.0)
        assert radon is not None
        assert radon["attributes"]["COMUNE"] == "MILANO"
        assert radon_route.calls[0].request.url.params["layers"] == "all:12"
        assert radon_route.calls[0].request.url.params["sr"] == "4326"

    @respx.mock
    async def test_rl_prim_radon_graceful_skip_on_error(self, http_client: HttpClient) -> None:
        respx.get(
            "https://www.cartografia.servizirl.it/arcgis/rest/services/PRIM/Prim_wk/MapServer/identify"
        ).mock(side_effect=httpx.ReadTimeout("timeout"))

        client = OpenMeteoClient(http_client)
        assert await client.get_radon(*MILANO_VIA_TORINO) is None


# ---------------------------------------------------------------------------
# 6. Google Maps Platform (No-Space FieldMask, DRIVE-only TRAFFIC_AWARE, Fallback)
# ---------------------------------------------------------------------------


class TestGoogleMapsClient:
    def test_field_masks_have_zero_spaces(self) -> None:
        for mask in (
            PLACES_NEARBY_FIELD_MASK,
            PLACES_NEARBY_RATINGS_FIELD_MASK,
            ROUTE_MATRIX_FIELD_MASK,
        ):
            assert " " not in mask
            assert "\t" not in mask
            assert "\n" not in mask

    @respx.mock
    async def test_google_places_nearby_headers_and_payload(
        self,
        test_settings: Settings,
        db: Database,
    ) -> None:
        settings = _google_settings(test_settings)
        async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
            route = respx.post("https://places.googleapis.com/v1/places:searchNearby").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "places": [
                            {
                                "id": "place_1",
                                "displayName": {"text": "Esselunga Via Torino"},
                                "location": {
                                    "latitude": MILANO_VIA_TORINO[0] + 0.0005,
                                    "longitude": MILANO_VIA_TORINO[1],
                                },
                                "types": ["supermarket", "grocery_store"],
                                "primaryType": "supermarket",
                            }
                        ]
                    },
                )
            )
            gclient = GoogleMapsClient(hc, settings=settings)
            places = await gclient.places_nearby(*MILANO_VIA_TORINO, radius_m=600)

            assert len(places) == 1
            req = route.calls[0].request
            assert req.headers["x-goog-api-key"] == settings.google_maps_api_key
            assert " " not in req.headers["x-goog-fieldmask"]
            assert req.headers["x-goog-fieldmask"] == PLACES_NEARBY_FIELD_MASK
            assert "key=" not in str(req.url)

    @respx.mock
    async def test_google_places_nearby_cache_operation_differentiates_ratings(
        self,
        test_settings: Settings,
        db: Database,
    ) -> None:
        """CR-10: places_nearby(include_ratings=True) must not collide with cached include_ratings=False."""
        settings = _google_settings(test_settings)
        async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
            def _handler(request: httpx.Request) -> httpx.Response:
                mask = request.headers["x-goog-fieldmask"]
                place: dict[str, object] = {
                    "id": "place_1",
                    "displayName": {"text": "Esselunga Via Torino"},
                }
                if "places.rating" in mask:
                    place["rating"] = 4.6
                    place["userRatingCount"] = 512
                return httpx.Response(200, json={"places": [place]})

            route = respx.post("https://places.googleapis.com/v1/places:searchNearby").mock(
                side_effect=_handler
            )
            gclient = GoogleMapsClient(hc, settings=settings)

            plain = await gclient.places_nearby(*MILANO_VIA_TORINO, radius_m=600, include_ratings=False)
            with_ratings = await gclient.places_nearby(*MILANO_VIA_TORINO, radius_m=600, include_ratings=True)

            assert route.call_count == 2
            assert "rating" not in plain[0]
            assert with_ratings[0]["rating"] == pytest.approx(4.6)
            assert route.calls[0].request.headers["x-goog-fieldmask"] == PLACES_NEARBY_FIELD_MASK
            assert route.calls[1].request.headers["x-goog-fieldmask"] == PLACES_NEARBY_RATINGS_FIELD_MASK

    @respx.mock
    async def test_google_routes_traffic_aware_drive_only_guard(
        self,
        test_settings: Settings,
        db: Database,
    ) -> None:
        settings = _google_settings(test_settings)
        async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
            matrix_resp = [
                {
                    "originIndex": 0,
                    "destinationIndex": 0,
                    "status": {},
                    "condition": "ROUTE_EXISTS",
                    "distanceMeters": 2760,
                    "duration": "1200s",
                    "staticDuration": "1020s",
                }
            ]
            route = respx.post(
                "https://routes.googleapis.com/distanceMatrix/v2:computeRouteMatrix"
            ).mock(return_value=httpx.Response(200, json=matrix_resp))

            gclient = GoogleMapsClient(hc, settings=settings)
            dests = [{"name": "Gae Aulenti", "lat": MILANO_GAE_AULENTI[0], "lon": MILANO_GAE_AULENTI[1]}]

            # DRIVE -> MUST include routingPreference="TRAFFIC_AWARE"
            drive_res = await gclient.commute_matrix(
                *MILANO_VIA_TORINO,
                dests,
                mode="drive",
                departure_time="2026-12-29T07:15:00Z",
            )
            drive_body = json.loads(route.calls[0].request.content)
            assert drive_body["travelMode"] == "DRIVE"
            assert drive_body["routingPreference"] == "TRAFFIC_AWARE"
            assert drive_body["departureTime"] == "2026-12-29T07:15:00Z"
            assert " " not in route.calls[0].request.headers["x-goog-fieldmask"]
            assert route.calls[0].request.headers["x-goog-api-key"] == settings.google_maps_api_key
            assert drive_res.legs[0].traffic_delay_min == pytest.approx(3.0)

            # WALK -> MUST NEVER include routingPreference or departureTime
            await gclient.commute_matrix(
                *MILANO_VIA_TORINO,
                dests,
                mode="walk",
                departure_time="2026-12-29T07:15:00Z",
            )
            walk_body = json.loads(route.calls[1].request.content)
            assert walk_body["travelMode"] == "WALK"
            assert "routingPreference" not in walk_body
            assert "departureTime" not in walk_body

            # BICYCLE -> MUST NEVER include routingPreference or departureTime
            await gclient.commute_matrix(
                *MILANO_VIA_TORINO,
                dests,
                mode="bike",
                departure_time="2026-12-29T07:15:00Z",
            )
            bike_body = json.loads(route.calls[2].request.content)
            assert bike_body["travelMode"] == "BICYCLE"
            assert "routingPreference" not in bike_body
            assert "departureTime" not in bike_body

            # TRANSIT -> MUST raise ValueError pointing to tpl-lombardia-mcp
            with pytest.raises(ValueError, match=EXCLUDED_TPL_MCP):
                await gclient.commute_matrix(*MILANO_VIA_TORINO, dests, mode="transit")

    @respx.mock
    async def test_google_solar_medium_and_street_view_metadata(
        self,
        test_settings: Settings,
        db: Database,
    ) -> None:
        settings = _google_settings(test_settings)
        async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
            solar_route = respx.get("https://solar.googleapis.com/v1/buildingInsights:findClosest").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "imageryDate": {"year": 2025, "month": 6, "day": 15},
                        "imageryQuality": "MEDIUM",
                        "solarPotential": {
                            "maxSunshineHoursPerYear": 1480.5,
                            "maxArrayPanelsCount": 24,
                            "wholeRoofStats": {"areaMeters2": 185.0},
                        },
                    },
                )
            )
            sv_route = respx.get("https://maps.googleapis.com/maps/api/streetview/metadata").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "status": "OK",
                        "pano_id": "PANO_XYZ_123",
                        "date": "2024-06",
                        "location": {"lat": 45.4626, "lng": 9.1871},
                        "copyright": "© Google",
                    },
                )
            )

            gclient = GoogleMapsClient(hc, settings=settings)
            solar = await gclient.get_solar(*MILANO_VIA_TORINO)
            sv = await gclient.get_street_view_metadata(*MILANO_VIA_TORINO)

            assert solar_route.calls[0].request.url.params["requiredQuality"] == "MEDIUM"
            assert solar_route.calls[0].request.headers["x-goog-api-key"] == settings.google_maps_api_key
            assert solar["max_sunshine_hours_per_year"] == pytest.approx(1480.5)
            assert sv_route.call_count == 1
            assert sv["available"] is True
            assert sv["pano_id"] == "PANO_XYZ_123"
            assert sv["date"] == "2024-06"
            assert "pano=PANO_XYZ_123" in sv["street_view_url"]

    @respx.mock
    async def test_google_request_denied_raises_unavailable_without_leaking_key(
        self,
        test_settings: Settings,
        db: Database,
    ) -> None:
        secret = "SUPER-SECRET-GMAPS-KEY-9876"
        settings = _google_settings(test_settings, key=secret)
        async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
            respx.get("https://maps.googleapis.com/maps/api/geocode/json").mock(
                return_value=httpx.Response(
                    200,
                    json={"status": "REQUEST_DENIED", "error_message": "API key invalid"},
                )
            )
            gclient = GoogleMapsClient(hc, settings=settings)
            with pytest.raises(GoogleMapsUnavailableError) as exc_info:
                await gclient.geocode("Via Torino 21, Milano")
            assert secret not in str(exc_info.value)


# ---------------------------------------------------------------------------
# 7. Unified MapsService Fallback & Provider Status
# ---------------------------------------------------------------------------


class TestMapsServiceFallback:
    @respx.mock
    async def test_google_403_429_graceful_fallback_to_osm_and_open_meteo(
        self,
        test_settings: Settings,
        db: Database,
    ) -> None:
        settings = _google_settings(test_settings)
        async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
            # All Google endpoints fail with 403 / 429 / OVER_QUERY_LIMIT
            respx.get("https://maps.googleapis.com/maps/api/geocode/json").mock(
                return_value=httpx.Response(403, json={"error": {"message": "Forbidden"}})
            )
            respx.post("https://routes.googleapis.com/distanceMatrix/v2:computeRouteMatrix").mock(
                return_value=httpx.Response(429, json={"error": {"message": "Quota exceeded"}})
            )
            respx.post("https://places.googleapis.com/v1/places:searchNearby").mock(
                return_value=httpx.Response(429, json={"error": {"message": "Rate limited"}})
            )
            respx.post("https://airquality.googleapis.com/v1/currentConditions:lookup").mock(
                return_value=httpx.Response(403, json={"error": {"message": "Not enabled"}})
            )
            respx.get("https://solar.googleapis.com/v1/buildingInsights:findClosest").mock(
                return_value=httpx.Response(403, json={"error": {"message": "Not enabled"}})
            )
            respx.get("https://maps.googleapis.com/maps/api/elevation/json").mock(
                return_value=httpx.Response(
                    200, json={"status": "OVER_QUERY_LIMIT", "results": []}
                )
            )
            respx.get("https://maps.googleapis.com/maps/api/streetview/metadata").mock(
                return_value=httpx.Response(200, json={"status": "REQUEST_DENIED"})
            )

            # OSM + Open-Meteo fallbacks succeed
            respx.get("https://nominatim.openstreetmap.org/search").mock(
                return_value=httpx.Response(
                    200,
                    json=[
                        {
                            "place_id": 10,
                            "lat": "45.462644",
                            "lon": "9.187108",
                            "display_name": "Via Torino 21, Milano",
                            "address": {
                                "road": "Via Torino",
                                "house_number": "21",
                                "city": "Milano",
                                "municipality": "Rodano",
                                "ISO3166-2-lvl6": "IT-MI",
                            },
                        }
                    ],
                )
            )
            respx.post("https://valhalla1.openstreetmap.de/sources_to_targets").mock(
                return_value=httpx.Response(
                    200,
                    json={"sources_to_targets": [[{"distance": 3.1, "time": 700}]]},
                )
            )
            respx.post(OVERPASS_MIRRORS[0]).mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "elements": [
                            {
                                "type": "node",
                                "id": 1,
                                "lat": MILANO_VIA_TORINO[0] + 0.0003,
                                "lon": MILANO_VIA_TORINO[1],
                                "tags": {"shop": "supermarket"},
                            }
                        ]
                    },
                )
            )
            respx.get("https://air-quality-api.open-meteo.com/v1/air-quality").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "current": {
                            "time": "2026-12-24T12:00",
                            "european_aqi": 45,
                            "pm10": 35.0,
                            "pm2_5": 28.0,
                            "nitrogen_dioxide": 20.0,
                            "ozone": 30.0,
                        }
                    },
                )
            )
            respx.get("https://api.open-meteo.com/v1/forecast").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "daily": {
                            "time": ["2026-12-24"],
                            "sunshine_duration": [18000.0],
                            "shortwave_radiation_sum": [5.5],
                        }
                    },
                )
            )
            respx.get("https://api.open-meteo.com/v1/elevation").mock(
                return_value=httpx.Response(200, json={"elevation": [122.0]})
            )
            respx.get(
                "https://www.cartografia.servizirl.it/arcgis/rest/services/PRIM/Prim_wk/MapServer/identify"
            ).mock(return_value=httpx.Response(200, json={"results": []}))

            service = MapsService(hc, settings=settings)

            # 1. Geocode falls back to Nominatim
            geo = await service.geocode("Via Torino 21, Milano")
            assert len(geo) == 1
            assert geo[0].provider == "nominatim"
            assert geo[0].comune == "Milano"
            assert any("google_geocode_fallback" in f for f in geo[0].degraded_features)

            # 2. Commute matrix falls back to Valhalla
            commute = await service.commute_matrix(
                *MILANO_VIA_TORINO,
                [{"name": "Gae Aulenti", "lat": MILANO_GAE_AULENTI[0], "lon": MILANO_GAE_AULENTI[1]}],
                mode="drive",
            )
            assert commute.provider == "valhalla"
            assert any("google_routes_fallback" in f for f in commute.degraded_features)
            assert ATTRIBUTIONS["osm"] in commute.attributions

            # 3. Neighborhood audit falls back to Overpass-only
            audit = await service.neighborhood_audit(*MILANO_VIA_TORINO, radius_m=500)
            assert audit.provider == "overpass"
            assert any("google_places_fallback" in f for f in audit.degraded_features)
            assert audit.amenity_counts["supermarket_grocery"] == 1

            # 4. Environment check falls back cleanly to Open-Meteo + Street View deep-link
            env = await service.environment_check(*MILANO_VIA_TORINO)
            assert env.provider_summary["air_quality"] == "open_meteo"
            assert env.provider_summary["solar"] == "open_meteo"
            assert env.provider_summary["elevation"] == "open_meteo"
            assert env.provider_summary["street_view"] == "deep_link_only"
            assert env.elevation_m == pytest.approx(122.0)
            assert env.po_valley_caveat == PO_VALLEY_INVERSION_CAVEAT
            assert env.street_view is not None
            assert "google.com/maps" in env.street_view["street_view_url"]
            assert ATTRIBUTIONS["open_meteo"] in env.attributions
            assert any("google_air_quality_fallback" in f for f in env.degraded_features)
            assert any("google_solar_fallback" in f for f in env.degraded_features)
            assert any("google_elevation_fallback" in f for f in env.degraded_features)

    def test_provider_status_reports_zero_key_and_exclusions(
        self,
        http_client: HttpClient,
        test_settings: Settings,
    ) -> None:
        service = MapsService(http_client, settings=test_settings)
        status = service.provider_status()
        assert status["google_maps_enabled"] is False
        assert status["providers"]["geocoding"] == "nominatim"
        assert status["providers"]["commute_matrix"] == "valhalla->fossgis_osrm"
        assert status["providers"]["elevation"] == "open_meteo"
        assert status["supported_commute_modes"] == ["drive", "bike", "walk"]
        assert status["excluded_capabilities"]["transit"] == EXCLUDED_TPL_MCP

    @respx.mock
    async def test_google_happy_path_enrichment_and_overpass_merge(
        self,
        test_settings: Settings,
        db: Database,
    ) -> None:
        settings = _google_settings(test_settings)
        async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
            respx.get("https://maps.googleapis.com/maps/api/geocode/json").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "status": "OK",
                        "results": [
                            {
                                "place_id": "ChIJ_test",
                                "formatted_address": "Via Torino 21, 20123 Milano MI, Italia",
                                "geometry": {
                                    "location": {
                                        "lat": MILANO_VIA_TORINO[0],
                                        "lng": MILANO_VIA_TORINO[1],
                                    },
                                    "location_type": "ROOFTOP",
                                },
                                "address_components": [
                                    {"long_name": "Via Torino", "short_name": "Via Torino", "types": ["route"]},
                                    {"long_name": "21", "short_name": "21", "types": ["street_number"]},
                                    {"long_name": "Milano", "short_name": "Milano", "types": ["locality"]},
                                    {"long_name": "Milano", "short_name": "MI", "types": ["administrative_area_level_2"]},
                                    {"long_name": "20123", "short_name": "20123", "types": ["postal_code"]},
                                ],
                            }
                        ],
                    },
                )
            )
            respx.post(OVERPASS_MIRRORS[0]).mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "elements": [
                            {
                                "type": "way",
                                "id": 10,
                                "center": {"lat": MILANO_VIA_TORINO[0] + 0.0002, "lon": MILANO_VIA_TORINO[1]},
                                "tags": {"railway": "tram"},
                            }
                        ]
                    },
                )
            )
            respx.post("https://places.googleapis.com/v1/places:searchNearby").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "places": [
                            {
                                "id": "p1",
                                "location": {
                                    "latitude": MILANO_VIA_TORINO[0] + 0.0004,
                                    "longitude": MILANO_VIA_TORINO[1],
                                },
                                "primaryType": "supermarket",
                                "types": ["supermarket"],
                            },
                            {
                                "id": "p2",
                                "location": {
                                    "latitude": MILANO_VIA_TORINO[0] + 0.0005,
                                    "longitude": MILANO_VIA_TORINO[1],
                                },
                                "primaryType": "pharmacy",
                                "types": ["pharmacy"],
                            },
                        ]
                    },
                )
            )
            respx.post("https://airquality.googleapis.com/v1/currentConditions:lookup").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "dateTime": "2026-12-24T12:00:00Z",
                        "regionCode": "it",
                        "indexes": [{"code": "uaqi", "aqi": 68, "category": "Good"}],
                        "pollutants": [
                            {"code": "pm25", "concentration": {"value": 18.2, "units": "MICROGRAMS_PER_CUBIC_METER"}}
                        ],
                        "healthRecommendations": {"generalPopulation": "Buona qualità dell'aria."},
                    },
                )
            )
            respx.get("https://solar.googleapis.com/v1/buildingInsights:findClosest").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "imageryDate": {"year": 2025, "month": 5, "day": 1},
                        "imageryQuality": "MEDIUM",
                        "solarPotential": {"maxSunshineHoursPerYear": 1520.0, "maxArrayPanelsCount": 18},
                    },
                )
            )
            respx.get("https://maps.googleapis.com/maps/api/elevation/json").mock(
                return_value=httpx.Response(200, json={"status": "OK", "results": [{"elevation": 124.3}]})
            )
            respx.get("https://maps.googleapis.com/maps/api/streetview/metadata").mock(
                return_value=httpx.Response(
                    200,
                    json={"status": "OK", "pano_id": "PANO_OK", "date": "2025-04"},
                )
            )
            respx.get(
                "https://www.cartografia.servizirl.it/arcgis/rest/services/PRIM/Prim_wk/MapServer/identify"
            ).mock(return_value=httpx.Response(200, json={"results": []}))

            service = MapsService(hc, settings=settings)
            assert service.provider_status()["google_maps_enabled"] is True

            pts = await service.geocode("Via Torino 21, Milano")
            assert len(pts) == 1
            assert pts[0].provider == "google_maps"
            assert pts[0].precision == "exact"
            assert pts[0].provincia == "MI"
            assert pts[0].degraded_features == []

            audit = await service.neighborhood_audit(*MILANO_VIA_TORINO, radius_m=500)
            assert audit.provider == "google_maps+overpass"
            assert audit.amenity_counts["supermarket_grocery"] == 1
            assert audit.amenity_counts["pharmacy_clinic"] == 1
            assert audit.nuisance_counts["tram"] == 1
            assert audit.walkability_score > 0.0
            assert ATTRIBUTIONS["google_maps"] in audit.attributions
            assert ATTRIBUTIONS["osm"] in audit.attributions

            env = await service.environment_check(*MILANO_VIA_TORINO)
            assert env.provider_summary["air_quality"] == "google_maps"
            assert env.provider_summary["solar"] == "google_maps"
            assert env.provider_summary["elevation"] == "google_maps"
            assert env.provider_summary["street_view"] == "google_maps"
            assert env.provider_summary["radon"] == "rl_prim"
            assert env.elevation_m == pytest.approx(124.3)
            assert env.street_view is not None
            assert env.street_view["pano_id"] == "PANO_OK"
            assert env.degraded_features == []
            assert ATTRIBUTIONS["google_maps"] in env.attributions
            assert ATTRIBUTIONS["rl_geoportale"] in env.attributions

    def test_maps_package_strict_boundary_no_banned_endpoints_or_cross_imports(self) -> None:
        from pathlib import Path

        maps_dir = Path(__file__).resolve().parents[1] / "src" / "case_lombardia_mcp" / "maps"
        for py_file in maps_dir.glob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            assert "router.project-osrm.org" not in content
            assert "valhalla1.openstreetmap.de/height" not in content
            assert "case_lombardia_mcp.portals" not in content
            assert "case_lombardia_mcp.territorial" not in content
            assert "case_lombardia_mcp.intelligence" not in content


# ---------------------------------------------------------------------------
# 8. Wave 2 Audit Regressions (TM-1, TM-2, TM-10, TM-11, TM-15, TM-16, TM-18,
#    TM-20, TM-21, DRIFT-1, DRIFT-14)
# ---------------------------------------------------------------------------


class TestMapsWave2Regressions:
    # --- TM-1: Google Routes v2 proto3 omitted 0-indices + cell.status ---

    @respx.mock
    async def test_google_routes_proto3_omitted_zero_indices_and_rpc_status_error(
        self,
        test_settings: Settings,
        db: Database,
    ) -> None:
        settings = _google_settings(test_settings)
        async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
            matrix_resp = [
                # Destination 0: proto3 JSON omits default originIndex=0 & destinationIndex=0
                {
                    "status": {},
                    "condition": "ROUTE_EXISTS",
                    "distanceMeters": 1500,
                    "duration": "300s",
                    "staticDuration": "240s",
                },
                # Non-zero originIndex (should be ignored, must NOT overwrite dest 0)
                {
                    "originIndex": 1,
                    "destinationIndex": 0,
                    "status": {},
                    "condition": "ROUTE_EXISTS",
                    "distanceMeters": 99999,
                    "duration": "9999s",
                },
                # Destination 1: RPC status error with code=3 (INVALID_ARGUMENT)
                {
                    "destinationIndex": 1,
                    "status": {"code": 3, "message": "INVALID_ARGUMENT"},
                },
                # Destination 2: explicit indices, OK
                {
                    "originIndex": 0,
                    "destinationIndex": 2,
                    "status": {},
                    "condition": "ROUTE_EXISTS",
                    "distanceMeters": 4200,
                    "duration": "600s",
                    "staticDuration": "540s",
                },
            ]
            respx.post(
                "https://routes.googleapis.com/distanceMatrix/v2:computeRouteMatrix"
            ).mock(return_value=httpx.Response(200, json=matrix_resp))

            gclient = GoogleMapsClient(hc, settings=settings)
            dests = [
                {"name": "Dest 0", "lat": MILANO_GAE_AULENTI[0], "lon": MILANO_GAE_AULENTI[1]},
                {"name": "Dest 1", "lat": MILANO_LAMBRATE[0], "lon": MILANO_LAMBRATE[1]},
                {"name": "Dest 2", "lat": COMO_CENTER[0], "lon": COMO_CENTER[1]},
            ]
            res = await gclient.commute_matrix(*MILANO_VIA_TORINO, dests, mode="drive")

            assert len(res.legs) == 3
            assert res.legs[0].status == "ok"
            assert res.legs[0].distance_m == pytest.approx(1500.0)
            assert res.legs[0].duration_s == pytest.approx(300.0)
            assert res.legs[0].traffic_delay_min == pytest.approx(1.0)

            assert res.legs[1].status == "error"
            assert res.legs[1].error == "INVALID_ARGUMENT"

            assert res.legs[2].status == "ok"
            assert res.legs[2].distance_m == pytest.approx(4200.0)

    # --- TM-11: Google Routes v2 batch chunking (100 for drive, 625 for walk/bike) ---

    @respx.mock
    async def test_google_routes_chunks_105_destinations_into_two_batches(
        self,
        test_settings: Settings,
        db: Database,
    ) -> None:
        settings = _google_settings(test_settings)
        async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
            batch_sizes: list[int] = []

            def _handler(request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content)
                dests = body["destinations"]
                batch_sizes.append(len(dests))
                items: list[dict[str, object]] = []
                for idx, d in enumerate(dests):
                    lat = d["waypoint"]["location"]["latLng"]["latitude"]
                    # Encode dest index uniquely from lat offset
                    dist_m = round((lat - 45.40) * 1_000_000)
                    elem: dict[str, object] = {
                        "status": {},
                        "condition": "ROUTE_EXISTS",
                        "distanceMeters": dist_m,
                        "duration": f"{(idx + 1) * 10}s",
                        "staticDuration": f"{(idx + 1) * 10}s",
                    }
                    if idx > 0:
                        elem["destinationIndex"] = idx
                    items.append(elem)
                return httpx.Response(200, json=items)

            route = respx.post(
                "https://routes.googleapis.com/distanceMatrix/v2:computeRouteMatrix"
            ).mock(side_effect=_handler)

            gclient = GoogleMapsClient(hc, settings=settings)
            destinations = [
                {
                    "name": f"POI {i}",
                    "lat": round(45.40 + (i + 1) * 0.0001, 6),
                    "lon": 9.19,
                }
                for i in range(105)
            ]
            res = await gclient.commute_matrix(*MILANO_VIA_TORINO, destinations, mode="drive")

            assert route.call_count == 2
            assert batch_sizes == [100, 5]
            assert len(res.legs) == 105
            assert [leg.destination_name for leg in res.legs] == [f"POI {i}" for i in range(105)]
            assert res.legs[0].status == "ok"
            assert res.legs[0].distance_m == pytest.approx(100.0)
            assert res.legs[99].distance_m == pytest.approx(10_000.0)
            assert res.legs[100].status == "ok"
            assert res.legs[100].distance_m == pytest.approx(10_100.0)
            assert res.legs[104].distance_m == pytest.approx(10_500.0)

    # --- TM-2: HTTP 200 error bodies NEVER poison api_cache ---

    @respx.mock
    async def test_http_200_error_bodies_never_poison_api_cache(
        self,
        test_settings: Settings,
        db: Database,
    ) -> None:
        settings = _google_settings(test_settings)
        async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
            gclient = GoogleMapsClient(hc, settings=settings)
            om_client = OpenMeteoClient(hc)
            osm_client = OsmClient(hc)

            # 1. Google Geocode HTTP 200 REQUEST_DENIED -> NOT cached
            geocode_route = respx.get("https://maps.googleapis.com/maps/api/geocode/json").mock(
                side_effect=[
                    httpx.Response(200, json={"status": "REQUEST_DENIED", "error_message": "bad"}),
                    httpx.Response(
                        200,
                        json={
                            "status": "OK",
                            "results": [
                                {
                                    "formatted_address": "Via Torino 21, Milano",
                                    "geometry": {
                                        "location": {
                                            "lat": MILANO_VIA_TORINO[0],
                                            "lng": MILANO_VIA_TORINO[1],
                                        },
                                        "location_type": "ROOFTOP",
                                    },
                                    "address_components": [
                                        {"long_name": "Milano", "short_name": "Milano", "types": ["locality"]},
                                    ],
                                }
                            ],
                        },
                    ),
                ]
            )
            with pytest.raises(GoogleMapsUnavailableError):
                await gclient.geocode("Via Torino 21, Milano")
            pts = await gclient.geocode("Via Torino 21, Milano")
            assert geocode_route.call_count == 2
            assert len(pts) == 1
            assert pts[0].comune == "Milano"

            # 2. Google Elevation HTTP 200 OVER_QUERY_LIMIT -> NOT cached
            elev_route = respx.get("https://maps.googleapis.com/maps/api/elevation/json").mock(
                side_effect=[
                    httpx.Response(200, json={"status": "OVER_QUERY_LIMIT", "results": []}),
                    httpx.Response(200, json={"status": "OK", "results": [{"elevation": 122.4}]}),
                ]
            )
            with pytest.raises(GoogleMapsUnavailableError):
                await gclient.get_elevation(*MILANO_VIA_TORINO)
            elev = await gclient.get_elevation(*MILANO_VIA_TORINO)
            assert elev_route.call_count == 2
            assert elev == pytest.approx(122.4)

            # 3. Google Street View Metadata HTTP 200 UNKNOWN_ERROR -> NOT cached
            sv_route = respx.get("https://maps.googleapis.com/maps/api/streetview/metadata").mock(
                side_effect=[
                    httpx.Response(200, json={"status": "UNKNOWN_ERROR"}),
                    httpx.Response(200, json={"status": "OK", "pano_id": "PANO_RETRY"}),
                ]
            )
            with pytest.raises(GoogleMapsUnavailableError):
                await gclient.get_street_view_metadata(*MILANO_VIA_TORINO)
            sv = await gclient.get_street_view_metadata(*MILANO_VIA_TORINO)
            assert sv_route.call_count == 2
            assert sv["pano_id"] == "PANO_RETRY"

            # 4. RL PRIM Radon HTTP 200 {"error": ...} -> NOT cached
            radon_route = respx.get(
                "https://www.cartografia.servizirl.it/arcgis/rest/services/PRIM/Prim_wk/MapServer/identify"
            ).mock(
                side_effect=[
                    httpx.Response(200, json={"error": {"code": 500, "message": "Service error"}}),
                    httpx.Response(200, json={"results": []}),
                ]
            )
            assert await om_client.get_radon(*MILANO_VIA_TORINO) is None
            radon_ok = await om_client.get_radon(*MILANO_VIA_TORINO)
            assert radon_route.call_count == 2
            assert radon_ok is not None
            assert radon_ok["in_priority_area"] is False

            # 5. Nominatim reverse HTTP 200 {"error": ...} -> NOT cached
            nom_route = respx.get("https://nominatim.openstreetmap.org/reverse").mock(
                side_effect=[
                    httpx.Response(200, json={"error": "Unable to geocode"}),
                    httpx.Response(
                        200,
                        json={
                            "place_id": 42,
                            "lat": str(MILANO_VIA_TORINO[0]),
                            "lon": str(MILANO_VIA_TORINO[1]),
                            "display_name": "Milano",
                            "address": {"city": "Milano", "ISO3166-2-lvl6": "IT-MI"},
                        },
                    ),
                ]
            )
            pt_err = await osm_client.reverse_geocode(*MILANO_VIA_TORINO)
            assert "nominatim_no_result" in pt_err.degraded_features
            pt_ok = await osm_client.reverse_geocode(*MILANO_VIA_TORINO)
            assert nom_route.call_count == 2
            assert pt_ok.comune == "Milano"

            # 6. FOSSGIS OSRM HTTP 200 {"code": "NoSegment"} -> NOT cached
            osrm_url = (
                "https://routing.openstreetmap.de/routed-car/table/v1/driving/"
                f"{MILANO_VIA_TORINO[1]:.6f},{MILANO_VIA_TORINO[0]:.6f};"
                f"{MILANO_GAE_AULENTI[1]:.6f},{MILANO_GAE_AULENTI[0]:.6f}"
            )
            osrm_route = respx.get(osrm_url).mock(
                side_effect=[
                    httpx.Response(200, json={"code": "NoSegment", "message": "No road"}),
                    httpx.Response(
                        200,
                        json={"code": "Ok", "durations": [[480.0]], "distances": [[3200.0]]},
                    ),
                ]
            )
            dests = [{"name": "Gae", "lat": MILANO_GAE_AULENTI[0], "lon": MILANO_GAE_AULENTI[1]}]
            with pytest.raises(ValueError, match="NoSegment"):
                await osm_client._fossgis_osrm_matrix(*MILANO_VIA_TORINO, dests, "drive")
            osrm_ok = await osm_client._fossgis_osrm_matrix(*MILANO_VIA_TORINO, dests, "drive")
            assert osrm_route.call_count == 2
            assert osrm_ok.legs[0].duration_s == pytest.approx(480.0)

    # --- TM-10: Overpass 4-mirror fair budget allocation ---

    @respx.mock
    async def test_overpass_4_mirror_fair_budget_reaches_fourth_mirror(
        self,
        test_settings: Settings,
        db: Database,
    ) -> None:
        settings = test_settings.model_copy(update={"overpass_total_budget_s": 0.6})
        async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
            attempted: list[str] = []

            async def slow_mirror(request: httpx.Request) -> httpx.Response:
                attempted.append(str(request.url))
                await asyncio.sleep(0.5)
                return httpx.Response(504, text="Gateway Timeout")

            respx.post(OVERPASS_MIRRORS[0]).mock(side_effect=slow_mirror)
            respx.post(OVERPASS_MIRRORS[1]).mock(side_effect=slow_mirror)
            respx.post(OVERPASS_MIRRORS[2]).mock(side_effect=slow_mirror)
            r4 = respx.post(OVERPASS_MIRRORS[3]).mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "elements": [
                            {
                                "type": "node",
                                "id": 101,
                                "lat": MILANO_VIA_TORINO[0] + 0.0002,
                                "lon": MILANO_VIA_TORINO[1],
                                "tags": {"shop": "supermarket"},
                            }
                        ]
                    },
                )
            )

            client = OsmClient(hc)
            assert client.overpass_total_budget_s == pytest.approx(0.6)
            audit = await client.neighborhood_audit(*MILANO_VIA_TORINO, radius_m=500)

            assert attempted == list(OVERPASS_MIRRORS[:3])
            assert r4.call_count == 1
            assert audit.provider == "overpass"
            assert audit.amenity_counts["supermarket_grocery"] == 1

    # --- TM-15: Overpass query coverage, bbox padding, circular clipping, polyline distance ---

    @respx.mock
    async def test_overpass_circular_clipping_polyline_distance_and_park_relation(
        self,
        http_client: HttpClient,
    ) -> None:
        q = build_overpass_query(*MILANO_VIA_TORINO, radius_m=500)
        assert 'way["power"="substation"]' in q
        assert 'relation["leisure"~"^(park|garden)$"]' in q
        assert "geom;" in q

        # Property at MILANO_VIA_TORINO; radius_m=500
        lat0, lon0 = MILANO_VIA_TORINO
        # ~25m north of property (0.000225 deg lat ~ 25m)
        # Motorway runs E-W from 800m west to 800m east, with midpoint shifted ~400m east!
        motorway_lat = lat0 + 0.000225
        elements = {
            "elements": [
                # 1. Node at ~620m (outside 500m radius circle, inside square bbox corner) -> MUST BE CLIPPED!
                {
                    "type": "node",
                    "id": 1,
                    "lat": lat0 + 0.0040,
                    "lon": lon0 + 0.0056,
                    "tags": {"shop": "supermarket"},
                },
                # 2. Long motorway way whose center is ~400m away, but polyline passes ~25m from property!
                {
                    "type": "way",
                    "id": 2,
                    "center": {"lat": motorway_lat, "lon": lon0 + 0.0051},
                    "geometry": [
                        {"lat": motorway_lat, "lon": lon0 - 0.0020},
                        {"lat": motorway_lat, "lon": lon0 + 0.0122},
                    ],
                    "tags": {"highway": "motorway"},
                },
                # 3. Park relation (center at ~150m)
                {
                    "type": "relation",
                    "id": 3,
                    "center": {"lat": lat0 + 0.00135, "lon": lon0},
                    "tags": {"leisure": "park", "name": "Parco Sempione"},
                },
                # 4. Substation way (geometry ~50m away)
                {
                    "type": "way",
                    "id": 4,
                    "geometry": [
                        {"lat": lat0 - 0.00045, "lon": lon0 - 0.0001},
                        {"lat": lat0 - 0.00045, "lon": lon0 + 0.0001},
                    ],
                    "tags": {"power": "substation"},
                },
            ]
        }
        route = respx.post(OVERPASS_MIRRORS[0]).mock(
            return_value=httpx.Response(200, json=elements)
        )

        client = OsmClient(http_client)
        audit = await client.neighborhood_audit(lat0, lon0, radius_m=500)

        # Verify grid-snapped query bbox was padded by 75m (~575m vs 500m)
        sent_query = route.calls[0].request.content.decode("utf-8")
        assert f"{round(lat0, 3) - 575 / 111_320.0:.5f}" in sent_query

        # Corner supermarket (>500m) MUST be filtered out
        assert audit.amenity_counts["supermarket_grocery"] == 0
        # Park relation MUST be counted
        assert audit.amenity_counts["park_green"] == 1
        # Motorway polyline passes ~25m away (not 400m center!), triggering -35 penalty (<100m)
        assert audit.nearest_nuisances_m["motorway_trunk"] < 35.0
        motorway_pen = next(
            p for p in audit.quietness_penalties if p["factor"] == "motorway_trunk"
        )
        assert motorway_pen["penalty"] == pytest.approx(35.0)
        # Substation way MUST be counted as power_infra
        assert audit.nuisance_counts["power_infra"] == 1
        assert audit.nearest_nuisances_m["power_infra"] < 60.0

    # --- DRIFT-1 & TM-16: CLOSED_PERMANENTLY skip, rated_places, drop OSM attribution on fail ---

    @respx.mock
    async def test_google_places_closed_skip_rated_places_and_drop_osm_attr_on_overpass_fail(
        self,
        test_settings: Settings,
        db: Database,
    ) -> None:
        settings = _google_settings(test_settings)
        async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
            for mirror in OVERPASS_MIRRORS:
                respx.post(mirror).mock(return_value=httpx.Response(504, text="Timeout"))

            respx.post("https://places.googleapis.com/v1/places:searchNearby").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "places": [
                            {
                                "id": "closed_1",
                                "displayName": {"text": "Closed Market"},
                                "location": {
                                    "latitude": MILANO_VIA_TORINO[0] + 0.0003,
                                    "longitude": MILANO_VIA_TORINO[1],
                                },
                                "primaryType": "supermarket",
                                "types": ["supermarket"],
                                "businessStatus": "CLOSED_PERMANENTLY",
                                "rating": 4.9,
                                "userRatingCount": 900,
                            },
                            {
                                "id": "open_far",
                                "displayName": {"text": "Farmacia Centrale"},
                                "location": {
                                    "latitude": MILANO_VIA_TORINO[0] + 0.0020,
                                    "longitude": MILANO_VIA_TORINO[1],
                                },
                                "primaryType": "pharmacy",
                                "types": ["pharmacy"],
                                "businessStatus": "OPERATIONAL",
                                "rating": 4.5,
                                "userRatingCount": 120,
                            },
                            {
                                "id": "open_near",
                                "displayName": {"text": "Parco Solari"},
                                "location": {
                                    "latitude": MILANO_VIA_TORINO[0] + 0.0008,
                                    "longitude": MILANO_VIA_TORINO[1],
                                },
                                "primaryType": "park",
                                "types": ["park"],
                                "businessStatus": "OPERATIONAL",
                                "rating": 4.8,
                                "userRatingCount": 850,
                            },
                        ]
                    },
                )
            )

            service = MapsService(hc, settings=settings)
            audit = await service.neighborhood_audit(
                *MILANO_VIA_TORINO,
                radius_m=500,
                include_ratings=True,
            )

            assert audit.provider == "google_maps+static_airports"
            assert audit.amenity_counts.get("supermarket_grocery", 0) == 0
            assert audit.amenity_counts["pharmacy_clinic"] == 1
            assert audit.amenity_counts["park_green"] == 1
            assert ATTRIBUTIONS["osm"] not in audit.attributions
            assert ATTRIBUTIONS["google_maps"] in audit.attributions

            assert len(audit.rated_places) == 2
            assert [p["name"] for p in audit.rated_places] == [
                "Parco Solari",
                "Farmacia Centrale",
            ]
            assert audit.rated_places[0]["primary_type"] == "park"
            assert audit.rated_places[0]["rating"] == pytest.approx(4.8)
            assert audit.rated_places[0]["user_rating_count"] == 850
            assert audit.rated_places[0]["distance_m"] < audit.rated_places[1]["distance_m"]

            # Without include_ratings, rated_places stays empty
            audit_no_ratings = await service.neighborhood_audit(
                *MILANO_VIA_TORINO,
                radius_m=500,
                include_ratings=False,
            )
            assert audit_no_ratings.rated_places == []

    # --- TM-18: Google Geocode bounds bias + limit after Lombardia filter + elevation guard ---

    @respx.mock
    async def test_google_geocode_bounds_bias_and_limit_after_lombardia_filter(
        self,
        test_settings: Settings,
        db: Database,
    ) -> None:
        settings = _google_settings(test_settings)
        async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
            route = respx.get("https://maps.googleapis.com/maps/api/geocode/json").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "status": "OK",
                        "results": [
                            # Result 0: Rome (outside Lombardia)
                            {
                                "place_id": "rome_1",
                                "formatted_address": "Via Roma 1, Roma",
                                "geometry": {
                                    "location": {"lat": 41.9028, "lng": 12.4964},
                                    "location_type": "ROOFTOP",
                                },
                                "address_components": [
                                    {"long_name": "Roma", "short_name": "Roma", "types": ["locality"]},
                                ],
                            },
                            # Result 1: Milano (inside Lombardia)
                            {
                                "place_id": "milano_1",
                                "formatted_address": "Via Roma 1, Milano",
                                "geometry": {
                                    "location": {
                                        "lat": MILANO_VIA_TORINO[0],
                                        "lng": MILANO_VIA_TORINO[1],
                                    },
                                    "location_type": "ROOFTOP",
                                },
                                "address_components": [
                                    {"long_name": "Milano", "short_name": "Milano", "types": ["locality"]},
                                    {"long_name": "Milano", "short_name": "MI", "types": ["administrative_area_level_2"]},
                                ],
                            },
                        ],
                    },
                )
            )
            gclient = GoogleMapsClient(hc, settings=settings)
            pts = await gclient.geocode("Via Roma 1", limit=1)

            min_lat, min_lon, max_lat, max_lon = LOMBARDIA_BOUNDS
            expected_bounds = f"{min_lat},{min_lon}|{max_lat},{max_lon}"
            assert route.calls[0].request.url.params["bounds"] == expected_bounds
            assert len(pts) == 1
            assert pts[0].comune == "Milano"
            assert pts[0].provincia == "MI"

    @respx.mock
    async def test_google_elevation_malformed_payload_falls_back_to_open_meteo(
        self,
        test_settings: Settings,
        db: Database,
    ) -> None:
        settings = _google_settings(test_settings)
        async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
            respx.post("https://airquality.googleapis.com/v1/currentConditions:lookup").mock(
                return_value=httpx.Response(200, json={"indexes": [], "pollutants": []})
            )
            respx.get("https://solar.googleapis.com/v1/buildingInsights:findClosest").mock(
                return_value=httpx.Response(200, json={"solarPotential": {}})
            )
            respx.get("https://maps.googleapis.com/maps/api/streetview/metadata").mock(
                return_value=httpx.Response(200, json={"status": "ZERO_RESULTS"})
            )
            # Malformed Google Elevation response: OK status but missing 'elevation' key!
            respx.get("https://maps.googleapis.com/maps/api/elevation/json").mock(
                return_value=httpx.Response(200, json={"status": "OK", "results": [{}]})
            )
            respx.get("https://api.open-meteo.com/v1/elevation").mock(
                return_value=httpx.Response(200, json={"elevation": [125.5]})
            )

            service = MapsService(hc, settings=settings)
            env = await service.environment_check(*MILANO_VIA_TORINO, include_radon=False)

            assert env.provider_summary["elevation"] == "open_meteo"
            assert env.elevation_m == pytest.approx(125.5)
            assert any("google_elevation_fallback" in f for f in env.degraded_features)

    # --- TM-20 & TM-21 & DRIFT-14 ---

    def test_parse_nominatim_address_provincia_di_without_iso_code(self) -> None:
        parsed_bg = parse_nominatim_address(
            {"city": "Bergamo", "county": "Provincia di Bergamo"}
        )
        assert parsed_bg["provincia"] == "BG"

        parsed_mi = parse_nominatim_address(
            {"city": "Milano", "county": "Città metropolitana di Milano"}
        )
        assert parsed_mi["provincia"] == "MI"

    async def test_nominatim_geocode_rejects_empty_effective_structured_params(
        self,
        http_client: HttpClient,
    ) -> None:
        client = OsmClient(http_client)
        with pytest.raises(ValueError, match=r"structured|recognized|Nominatim"):
            await client.geocode("", structured={"unknown_field": "Bergamo"})
        with pytest.raises(ValueError, match=r"structured|recognized|Nominatim"):
            await client.geocode("", structured={"city": "   "})

    @respx.mock
    async def test_valhalla_non_mapping_falls_back_to_osrm_and_osrm_guards_null_rows(
        self,
        http_client: HttpClient,
    ) -> None:
        # Valhalla returns non-mapping JSON list -> cleanly falls back to OSRM
        respx.post("https://valhalla1.openstreetmap.de/sources_to_targets").mock(
            return_value=httpx.Response(200, json=["unexpected", "list"])
        )
        osrm_url = (
            "https://routing.openstreetmap.de/routed-car/table/v1/driving/"
            f"{MILANO_VIA_TORINO[1]:.6f},{MILANO_VIA_TORINO[0]:.6f};"
            f"{MILANO_GAE_AULENTI[1]:.6f},{MILANO_GAE_AULENTI[0]:.6f}"
        )
        # OSRM returns null rows inside durations/distances -> no TypeError, leg unreachable
        respx.get(osrm_url).mock(
            return_value=httpx.Response(
                200,
                json={"code": "Ok", "durations": [None], "distances": [None]},
            )
        )

        client = OsmClient(http_client)
        res = await client.commute_matrix(
            *MILANO_VIA_TORINO,
            [{"name": "Gae", "lat": MILANO_GAE_AULENTI[0], "lon": MILANO_GAE_AULENTI[1]}],
            mode="drive",
        )
        assert res.provider == "fossgis_osrm"
        assert "valhalla_fallback_to_fossgis_osrm" in res.degraded_features
        assert len(res.legs) == 1
        assert res.legs[0].status == "unreachable"

    def test_provider_status_labels_aligned_with_environment_check(
        self,
        http_client: HttpClient,
        test_settings: Settings,
    ) -> None:
        zero_key_status = MapsService(http_client, settings=test_settings).provider_status()
        assert zero_key_status["providers"]["street_view"] == "deep_link_only"
        assert zero_key_status["providers"]["radon"] == "rl_prim"

        google_status = MapsService(
            http_client, settings=_google_settings(test_settings)
        ).provider_status()
        assert google_status["providers"]["street_view"] == "google_maps"
        assert google_status["providers"]["radon"] == "rl_prim"

    @respx.mock
    async def test_rl_prim_radon_logs_failure_at_debug(
        self,
        http_client: HttpClient,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        respx.get(
            "https://www.cartografia.servizirl.it/arcgis/rest/services/PRIM/Prim_wk/MapServer/identify"
        ).mock(side_effect=httpx.ReadTimeout("radon timeout"))

        client = OpenMeteoClient(http_client)
        with caplog.at_level(logging.DEBUG, logger="case_lombardia_mcp.maps.open_meteo"):
            result = await client.get_radon(*MILANO_VIA_TORINO)
        assert result is None
        assert any("radon" in rec.getMessage().lower() for rec in caplog.records)


class TestMapsCancellationPropagation:
    async def test_neighborhood_audit_propagates_cancelled_error(
        self,
        http_client: HttpClient,
        test_settings: Settings,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        service = MapsService(http_client, settings=_google_settings(test_settings))

        async def _ok_overpass(*args: object, **kwargs: object) -> object:
            from case_lombardia_mcp.models import NeighborhoodAudit

            return NeighborhoodAudit(
                lat=MILANO_VIA_TORINO[0],
                lon=MILANO_VIA_TORINO[1],
                radius_m=700,
                provider="overpass",
            )

        async def _cancel(*args: object, **kwargs: object) -> object:
            raise asyncio.CancelledError

        monkeypatch.setattr(service.osm, "neighborhood_audit", _ok_overpass)
        monkeypatch.setattr(service.google, "places_nearby", _cancel)

        with pytest.raises(asyncio.CancelledError):
            await service.neighborhood_audit(*MILANO_VIA_TORINO)

        # Also verify cancellation from the Overpass branch propagates
        async def _ok_google(*args: object, **kwargs: object) -> list[dict[str, object]]:
            return []

        monkeypatch.setattr(service.osm, "neighborhood_audit", _cancel)
        monkeypatch.setattr(service.google, "places_nearby", _ok_google)

        with pytest.raises(asyncio.CancelledError):
            await service.neighborhood_audit(*MILANO_VIA_TORINO)

    async def test_environment_check_propagates_cancelled_error(
        self,
        http_client: HttpClient,
        test_settings: Settings,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        service = MapsService(http_client, settings=test_settings)

        async def _cancel(*args: object, **kwargs: object) -> object:
            raise asyncio.CancelledError

        monkeypatch.setattr(service, "_resolve_air_quality", _cancel)

        with pytest.raises(asyncio.CancelledError):
            await service.environment_check(*MILANO_VIA_TORINO, include_radon=False)


# ---------------------------------------------------------------------------
# 9. Round 3 Audit Regressions (R3T-1, R3T-2, R3T-3, R3T-14, R3T-15)
# ---------------------------------------------------------------------------


class TestMapsRound3Regressions:
    # --- R3T-1: Overpass HTTP 200 remark error/timeout failover + no cache poison ---

    @respx.mock
    async def test_overpass_remark_timeout_not_cached_and_fails_over_to_mirror_1(
        self,
        http_client: HttpClient,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        r0 = respx.post(OVERPASS_MIRRORS[0]).mock(
            return_value=httpx.Response(
                200,
                json={
                    "elements": [],
                    "remark": 'runtime error: Query timed out in "recurse" at line 1 after 3 seconds.',
                },
            )
        )
        r1 = respx.post(OVERPASS_MIRRORS[1]).mock(
            return_value=httpx.Response(
                200,
                json={
                    "elements": [
                        {
                            "type": "node",
                            "id": 901,
                            "lat": MILANO_VIA_TORINO[0] + 0.0004,
                            "lon": MILANO_VIA_TORINO[1],
                            "tags": {"shop": "supermarket", "name": "Carrefour Express"},
                        }
                    ]
                },
            )
        )
        r2 = respx.post(OVERPASS_MIRRORS[2]).mock(return_value=httpx.Response(504, text="Timeout"))

        client = OsmClient(http_client)
        with caplog.at_level(logging.WARNING, logger="case_lombardia_mcp.maps.osm"):
            audit = await client.neighborhood_audit(*MILANO_VIA_TORINO, radius_m=500)

        assert r0.call_count == 1
        assert r1.call_count == 1
        assert r2.call_count == 0
        assert audit.provider == "overpass"
        assert audit.amenity_counts["supermarket_grocery"] == 1
        assert audit.walkability_score > 0.0
        assert any("remark" in rec.getMessage().lower() for rec in caplog.records)

        # Overpass QL [timeout:...] must exceed attempt_timeout (at least 5s)
        from urllib.parse import unquote_plus

        sent_query = unquote_plus(r0.calls[0].request.content.decode("utf-8"))
        assert "[timeout:3]" not in sent_query
        assert "[timeout:4]" not in sent_query
        assert "[timeout:6]" in sent_query or "[timeout:5]" in sent_query

        # Subsequent call hits valid cached result from mirror 1 (zero new HTTP calls)
        audit_cached = await client.neighborhood_audit(*MILANO_VIA_TORINO, radius_m=500)
        assert r0.call_count == 1
        assert r1.call_count == 1
        assert audit_cached.amenity_counts["supermarket_grocery"] == 1

    @respx.mock
    async def test_overpass_all_mirrors_remark_degrades_without_caching(
        self,
        http_client: HttpClient,
    ) -> None:
        routes = [
            respx.post(mirror).mock(
                return_value=httpx.Response(
                    200,
                    json={"elements": [], "remark": f"runtime error: server too busy ({idx})"},
                )
            )
            for idx, mirror in enumerate(OVERPASS_MIRRORS)
        ]

        client = OsmClient(http_client)
        audit1 = await client.neighborhood_audit(*COMO_CENTER, radius_m=500)
        assert audit1.provider == "overpass_degraded"
        assert "overpass_all_mirrors_failed" in audit1.degraded_features
        assert all(r.call_count == 1 for r in routes)

        # Must NOT have cached the remark payload -> second call retries mirrors
        audit2 = await client.neighborhood_audit(*COMO_CENTER, radius_m=500)
        assert audit2.provider == "overpass_degraded"
        assert all(r.call_count == 2 for r in routes)

    # --- R3T-2: Closed linear ways never yield 0.0m; None vertices never crash ---

    @respx.mock
    async def test_overpass_closed_linear_loops_do_not_yield_zero_distance(
        self,
        http_client: HttpClient,
    ) -> None:
        lat0, lon0 = MILANO_VIA_TORINO
        # Closed square ~100m around property:
        # 0.00090 deg lat ~ 100m; 0.00128 deg lon at 45.46N ~ 100m
        dlat = 0.00090
        dlon = 0.00128
        square_geom = [
            {"lat": lat0 - dlat, "lon": lon0 - dlon},
            {"lat": lat0 - dlat, "lon": lon0 + dlon},
            {"lat": lat0 + dlat, "lon": lon0 + dlon},
            {"lat": lat0 + dlat, "lon": lon0 - dlon},
            {"lat": lat0 - dlat, "lon": lon0 - dlon},
        ]
        # Slightly larger square (~110m) for power=line so it is >= 100m (no penalty)
        dlat_p = 0.00100
        dlon_p = 0.00142
        power_loop = [
            {"lat": lat0 - dlat_p, "lon": lon0 - dlon_p},
            {"lat": lat0 - dlat_p, "lon": lon0 + dlon_p},
            {"lat": lat0 + dlat_p, "lon": lon0 + dlon_p},
            {"lat": lat0 + dlat_p, "lon": lon0 - dlon_p},
            {"lat": lat0 - dlat_p, "lon": lon0 - dlon_p},
        ]
        respx.post(OVERPASS_MIRRORS[0]).mock(
            return_value=httpx.Response(
                200,
                json={
                    "elements": [
                        {"type": "way", "id": 10, "geometry": square_geom, "tags": {"highway": "primary"}},
                        {"type": "way", "id": 11, "geometry": square_geom, "tags": {"railway": "tram"}},
                        {"type": "way", "id": 12, "geometry": square_geom, "tags": {"highway": "cycleway"}},
                        {"type": "way", "id": 13, "geometry": power_loop, "tags": {"power": "line"}},
                    ]
                },
            )
        )

        client = OsmClient(http_client)
        audit = await client.neighborhood_audit(lat0, lon0, radius_m=500)

        # None of the closed linear loops may report 0.0m!
        assert audit.nearest_nuisances_m["primary_road"] == pytest.approx(100.0, abs=5.0)
        assert audit.nearest_nuisances_m["tram"] == pytest.approx(100.0, abs=5.0)
        assert audit.nearest_amenities_m["cycleway"] == pytest.approx(100.0, abs=5.0)
        assert audit.nearest_nuisances_m["power_infra"] == pytest.approx(111.0, abs=5.0)

        # Primary road at ~100m incurs only -6.0 (50-120m), NOT -15.0 (<50m);
        # tram at ~100m (>=40m) and power line at ~111m (>=100m) incur ZERO penalty!
        factors = {p["factor"]: p["penalty"] for p in audit.quietness_penalties}
        assert factors == {"primary_road": 6.0}

    @respx.mock
    async def test_overpass_none_and_malformed_vertices_in_geom_handled_cleanly(
        self,
        http_client: HttpClient,
    ) -> None:
        lat0, lon0 = MILANO_LAMBRATE
        # ~30m north of property (0.00027 deg lat ~ 30m)
        mw_lat = lat0 + 0.00027
        respx.post(OVERPASS_MIRRORS[0]).mock(
            return_value=httpx.Response(
                200,
                json={
                    "elements": [
                        {
                            "type": "way",
                            "id": 21,
                            "geometry": [
                                None,
                                {"lat": mw_lat, "lon": lon0 - 0.0005},
                                {"lat": mw_lat, "lon": lon0 + 0.0005},
                                None,
                                {"bad": "vertex"},
                            ],
                            "tags": {"highway": "motorway"},
                        },
                        {
                            "type": "way",
                            "id": 22,
                            "geometry": [None, None],
                            "center": {"lat": lat0 + 0.0009, "lon": lon0},
                            "tags": {"leisure": "park"},
                        },
                    ]
                },
            )
        )

        client = OsmClient(http_client)
        audit = await client.neighborhood_audit(lat0, lon0, radius_m=500)

        assert audit.nuisance_counts["motorway_trunk"] == 1
        assert audit.nearest_nuisances_m["motorway_trunk"] == pytest.approx(30.0, abs=3.0)
        assert audit.amenity_counts["park_green"] == 1
        assert audit.nearest_amenities_m["park_green"] == pytest.approx(100.0, abs=5.0)

    # --- R3T-3: Multipolygon park & industrial relations in out tags geom; ---

    @respx.mock
    async def test_overpass_multipolygon_park_relation_uses_members_geometry_and_inner_holes(
        self,
        http_client: HttpClient,
    ) -> None:
        q = build_overpass_query(*MILANO_VIA_TORINO, radius_m=500)
        center_idx = q.index("out tags center;")
        geom_idx = q.index("out tags geom;")
        park_rel = 'relation["leisure"~"^(park|garden)$"];'
        ind_rel = 'relation["landuse"~"^(industrial|railway|landfill|quarry)$"];'
        assert park_rel in q
        assert ind_rel in q
        assert center_idx < q.index(park_rel) < geom_idx
        assert center_idx < q.index(ind_rel) < geom_idx

        # Parco Sempione / Parco Nord multipolygon:
        # Centroid is >1.2 km north, but south outer edge is ~25m north of property!
        lat0, lon0 = MILANO_VIA_TORINO
        south_edge = lat0 + 0.000225  # ~25m north
        north_edge = lat0 + 0.0220
        respx.post(OVERPASS_MIRRORS[0]).mock(
            return_value=httpx.Response(
                200,
                json={
                    "elements": [
                        {
                            "type": "relation",
                            "id": 3001,
                            "center": {"lat": lat0 + 0.011, "lon": lon0},
                            "members": [
                                {
                                    "type": "way",
                                    "ref": 1,
                                    "role": "outer",
                                    "geometry": [
                                        {"lat": south_edge, "lon": lon0 - 0.005},
                                        {"lat": south_edge, "lon": lon0 + 0.005},
                                        {"lat": north_edge, "lon": lon0 + 0.005},
                                        {"lat": north_edge, "lon": lon0 - 0.005},
                                        {"lat": south_edge, "lon": lon0 - 0.005},
                                    ],
                                }
                            ],
                            "tags": {"type": "multipolygon", "leisure": "park", "name": "Parco Sempione"},
                        }
                    ]
                },
            )
        )

        client = OsmClient(http_client)
        audit = await client.neighborhood_audit(lat0, lon0, radius_m=500)
        assert audit.amenity_counts["park_green"] == 1
        assert audit.nearest_amenities_m["park_green"] == pytest.approx(25.0, abs=3.0)
        # Near park (<250m) gets full 15.0 base + 2.5 count = 17.5 pts
        assert audit.walkability_score == pytest.approx(17.5)

        # Also verify inner hole exclusion: point inside outer ring AND inside inner hole must NOT be 0.0m!
        from case_lombardia_mcp.maps.osm import _element_distance_m

        hole_park = {
            "type": "relation",
            "id": 3002,
            "members": [
                # Outer ring stitched from 2 ways enclosing (lat0, lon0) at ~300m
                {
                    "type": "way",
                    "ref": 10,
                    "role": "outer",
                    "geometry": [
                        {"lat": lat0 - 0.003, "lon": lon0 - 0.004},
                        {"lat": lat0 - 0.003, "lon": lon0 + 0.004},
                        {"lat": lat0 + 0.003, "lon": lon0 + 0.004},
                    ],
                },
                {
                    "type": "way",
                    "ref": 11,
                    "role": "outer",
                    "geometry": [
                        {"lat": lat0 + 0.003, "lon": lon0 + 0.004},
                        {"lat": lat0 + 0.003, "lon": lon0 - 0.004},
                        {"lat": lat0 - 0.003, "lon": lon0 - 0.004},
                    ],
                },
                # Inner hole (~25m around lat0, lon0)
                {
                    "type": "way",
                    "ref": 12,
                    "role": "inner",
                    "geometry": [
                        {"lat": lat0 - 0.000225, "lon": lon0 - 0.00032},
                        {"lat": lat0 - 0.000225, "lon": lon0 + 0.00032},
                        {"lat": lat0 + 0.000225, "lon": lon0 + 0.00032},
                        {"lat": lat0 + 0.000225, "lon": lon0 - 0.00032},
                        {"lat": lat0 - 0.000225, "lon": lon0 - 0.00032},
                    ],
                },
            ],
            "tags": {"type": "multipolygon", "leisure": "park"},
        }
        # Point inside hole -> NOT 0.0m (distance to hole boundary ~25m)
        dist_in_hole = _element_distance_m(lat0, lon0, hole_park)
        assert dist_in_hole is not None
        assert dist_in_hole == pytest.approx(25.0, abs=3.0)

        # Point inside outer ring and outside inner hole -> 0.0m
        dist_in_park = _element_distance_m(lat0 + 0.001, lon0, hole_park)
        assert dist_in_park == pytest.approx(0.0)

    # --- R3T-14: Google Maps reverse_geocode, commute_matrix, and v1 error envelopes ---

    @respx.mock
    async def test_google_reverse_geocode_invalid_request_and_non_list_fallback_to_nominatim(
        self,
        test_settings: Settings,
        db: Database,
    ) -> None:
        settings = _google_settings(test_settings)
        async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
            g_route = respx.get("https://maps.googleapis.com/maps/api/geocode/json").mock(
                side_effect=[
                    httpx.Response(200, json={"status": "INVALID_REQUEST", "results": []}),
                    httpx.Response(200, json={"status": "OK", "results": "not-a-list"}),
                ]
            )
            respx.get("https://nominatim.openstreetmap.org/reverse").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "place_id": 55,
                        "lat": str(MILANO_VIA_TORINO[0]),
                        "lon": str(MILANO_VIA_TORINO[1]),
                        "display_name": "Via Torino, Milano",
                        "address": {"road": "Via Torino", "city": "Milano", "ISO3166-2-lvl6": "IT-MI"},
                    },
                )
            )
            service = MapsService(hc, settings=settings)

            # 1. INVALID_REQUEST -> triggers Nominatim fallback (and NOT cached!)
            pt1 = await service.reverse_geocode(*MILANO_VIA_TORINO)
            assert pt1.provider == "nominatim"
            assert pt1.comune == "Milano"
            assert any("google_reverse_geocode_fallback" in f for f in pt1.degraded_features)

            # 2. Non-list results -> raises GoogleMapsUnavailableError
            with pytest.raises(GoogleMapsUnavailableError):
                await service.google.reverse_geocode(*MILANO_VIA_TORINO)
            assert g_route.call_count == 2

    @respx.mock
    async def test_google_commute_matrix_empty_fatal_grpc_and_bad_distance(
        self,
        test_settings: Settings,
        db: Database,
    ) -> None:
        settings = _google_settings(test_settings)
        dests = [{"name": "Gae Aulenti", "lat": MILANO_GAE_AULENTI[0], "lon": MILANO_GAE_AULENTI[1]}]
        async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
            g_route = respx.post(
                "https://routes.googleapis.com/distanceMatrix/v2:computeRouteMatrix"
            ).mock(
                side_effect=[
                    # Call 1: empty [] -> must NOT be cached!
                    httpx.Response(200, json=[]),
                    # Call 2: all-error fatal gRPC code=8 (RESOURCE_EXHAUSTED) -> NOT cached + fallback to Valhalla!
                    httpx.Response(
                        200,
                        json=[{"status": {"code": 8, "message": "Quota exceeded"}}],
                    ),
                    # Call 3: malformed distanceMeters -> guarded without ValueError crash
                    httpx.Response(
                        200,
                        json=[
                            {
                                "status": {},
                                "condition": "ROUTE_EXISTS",
                                "distanceMeters": "bad_value",
                                "duration": "420s",
                                "staticDuration": "360s",
                            }
                        ],
                    ),
                ]
            )
            valhalla_route = respx.post(
                "https://valhalla1.openstreetmap.de/sources_to_targets"
            ).mock(
                return_value=httpx.Response(
                    200,
                    json={"sources_to_targets": [[{"distance": 2.9, "time": 610}]]},
                )
            )
            service = MapsService(hc, settings=settings)

            # Call 1: empty [] returns unreachable leg, NOT cached
            res1 = await service.google.commute_matrix(*MILANO_VIA_TORINO, dests, mode="drive")
            assert res1.legs[0].status == "unreachable"
            assert g_route.call_count == 1

            # Call 2: fatal gRPC code=8 raises GoogleMapsUnavailableError -> MapsService falls back to Valhalla!
            res2 = await service.commute_matrix(*MILANO_VIA_TORINO, dests, mode="drive")
            assert g_route.call_count == 2
            assert valhalla_route.call_count == 1
            assert res2.provider == "valhalla"
            assert any("google_routes_fallback" in f for f in res2.degraded_features)

            # Call 3: malformed distanceMeters does not crash -> distance_m is None, duration works
            res3 = await service.google.commute_matrix(*MILANO_VIA_TORINO, dests, mode="drive")
            assert g_route.call_count == 3
            assert res3.legs[0].status == "ok"
            assert res3.legs[0].distance_m is None
            assert res3.legs[0].duration_s == pytest.approx(420.0)

    @respx.mock
    async def test_google_commute_matrix_all_error_nonfatal_not_cached_and_all_fatal_codes_raise(
        self,
        test_settings: Settings,
        db: Database,
    ) -> None:
        settings = _google_settings(test_settings)
        dests = [{"name": "Gae Aulenti", "lat": MILANO_GAE_AULENTI[0], "lon": MILANO_GAE_AULENTI[1]}]
        async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
            g_route = respx.post(
                "https://routes.googleapis.com/distanceMatrix/v2:computeRouteMatrix"
            ).mock(
                side_effect=[
                    # Non-fatal all-error gRPC code=3 -> NOT cached
                    httpx.Response(200, json=[{"status": {"code": 3, "message": "INVALID_ARGUMENT"}}]),
                    # Every fatal gRPC code in {7, 8, 13, 14, 16} raises GoogleMapsUnavailableError & NOT cached
                    httpx.Response(200, json=[{"status": {"code": 7, "message": "PERMISSION_DENIED"}}]),
                    httpx.Response(200, json=[{"status": {"code": 13, "message": "INTERNAL"}}]),
                    httpx.Response(200, json=[{"status": {"code": 14, "message": "UNAVAILABLE"}}]),
                    httpx.Response(200, json=[{"status": {"code": 16, "message": "UNAUTHENTICATED"}}]),
                ]
            )
            gclient = GoogleMapsClient(hc, settings=settings)

            nonfatal = await gclient.commute_matrix(*MILANO_VIA_TORINO, dests, mode="walk")
            assert nonfatal.legs[0].status == "error"
            assert nonfatal.legs[0].error == "INVALID_ARGUMENT"

            for _ in (7, 13, 14, 16):
                with pytest.raises(GoogleMapsUnavailableError):
                    await gclient.commute_matrix(*MILANO_VIA_TORINO, dests, mode="walk")
            assert g_route.call_count == 5

    @respx.mock
    async def test_google_v1_http_200_error_envelopes_raise_unavailable_and_not_cached(
        self,
        test_settings: Settings,
        db: Database,
    ) -> None:
        settings = _google_settings(test_settings)
        err_envelope = {
            "error": {"code": 403, "message": "API not enabled", "status": "PERMISSION_DENIED"}
        }
        async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
            places_route = respx.post("https://places.googleapis.com/v1/places:searchNearby").mock(
                side_effect=[
                    httpx.Response(200, json=err_envelope),
                    httpx.Response(200, json={"places": [{"id": "p_ok", "types": ["park"]}]}),
                ]
            )
            aq_route = respx.post(
                "https://airquality.googleapis.com/v1/currentConditions:lookup"
            ).mock(
                side_effect=[
                    httpx.Response(200, json=err_envelope),
                    httpx.Response(200, json={"indexes": [{"code": "uaqi", "aqi": 72}]}),
                ]
            )
            solar_route = respx.get(
                "https://solar.googleapis.com/v1/buildingInsights:findClosest"
            ).mock(
                side_effect=[
                    httpx.Response(200, json=err_envelope),
                    httpx.Response(
                        200,
                        json={"solarPotential": {"maxSunshineHoursPerYear": 1410.0}},
                    ),
                ]
            )

            gclient = GoogleMapsClient(hc, settings=settings)

            with pytest.raises(GoogleMapsUnavailableError):
                await gclient.places_nearby(*MILANO_VIA_TORINO, radius_m=500)
            places = await gclient.places_nearby(*MILANO_VIA_TORINO, radius_m=500)
            assert places_route.call_count == 2
            assert len(places) == 1

            with pytest.raises(GoogleMapsUnavailableError):
                await gclient.get_air_quality(*MILANO_VIA_TORINO)
            aq = await gclient.get_air_quality(*MILANO_VIA_TORINO)
            assert aq_route.call_count == 2
            assert aq["indexes"][0]["aqi"] == 72

            with pytest.raises(GoogleMapsUnavailableError):
                await gclient.get_solar(*MILANO_VIA_TORINO)
            solar = await gclient.get_solar(*MILANO_VIA_TORINO)
            assert solar_route.call_count == 2
            assert solar["max_sunshine_hours_per_year"] == pytest.approx(1410.0)

    # --- R3T-15: Open-Meteo & Valhalla cache_validator tightening ---

    @respx.mock
    async def test_open_meteo_and_valhalla_cache_validators_reject_empty_and_null_payloads(
        self,
        http_client: HttpClient,
    ) -> None:
        om_client = OpenMeteoClient(http_client)
        osm_client = OsmClient(http_client)

        # 1. Open-Meteo AQ {"current": None} -> NOT cached
        aq_route = respx.get("https://air-quality-api.open-meteo.com/v1/air-quality").mock(
            side_effect=[
                httpx.Response(200, json={"current": None}),
                httpx.Response(200, json={"current": {"european_aqi": 35, "pm2_5": 15.0}}),
            ]
        )
        with pytest.raises(ValueError, match="current"):
            await om_client.get_air_quality(*MILANO_VIA_TORINO)
        aq = await om_client.get_air_quality(*MILANO_VIA_TORINO)
        assert aq_route.call_count == 2
        assert aq["european_aqi"] == 35

        # 2. Open-Meteo Solar {"daily": None} -> NOT cached
        solar_route = respx.get("https://api.open-meteo.com/v1/forecast").mock(
            side_effect=[
                httpx.Response(200, json={"daily": None}),
                httpx.Response(
                    200,
                    json={
                        "daily": {
                            "time": ["2026-12-24"],
                            "sunshine_duration": [14400.0],
                            "shortwave_radiation_sum": [5.0],
                        }
                    },
                ),
            ]
        )
        with pytest.raises(ValueError, match="daily"):
            await om_client.get_solar(*MILANO_VIA_TORINO)
        solar = await om_client.get_solar(*MILANO_VIA_TORINO)
        assert solar_route.call_count == 2
        assert solar["avg_sunshine_hours_day"] == pytest.approx(4.0)

        # 3. Open-Meteo Elevation {"elevation": []} and {"elevation": [None]} -> NOT cached
        elev_route = respx.get("https://api.open-meteo.com/v1/elevation").mock(
            side_effect=[
                httpx.Response(200, json={"elevation": []}),
                httpx.Response(200, json={"elevation": [None]}),
                httpx.Response(200, json={"elevation": [121.5]}),
            ]
        )
        with pytest.raises(ValueError, match="elevation"):
            await om_client.get_elevation(*MILANO_VIA_TORINO)
        with pytest.raises(ValueError, match="elevation"):
            await om_client.get_elevation(*MILANO_VIA_TORINO)
        elev = await om_client.get_elevation(*MILANO_VIA_TORINO)
        assert elev_route.call_count == 3
        assert elev == pytest.approx(121.5)

        # 4. Valhalla /sources_to_targets {"sources_to_targets": [[]]} -> NOT cached
        valhalla_route = respx.post("https://valhalla1.openstreetmap.de/sources_to_targets").mock(
            side_effect=[
                httpx.Response(200, json={"sources_to_targets": [[]]}),
                httpx.Response(
                    200,
                    json={"sources_to_targets": [[{"distance": 4.2, "time": 600.0}]]},
                ),
            ]
        )
        osrm_url = (
            "https://routing.openstreetmap.de/routed-car/table/v1/driving/"
            f"{MILANO_VIA_TORINO[1]:.6f},{MILANO_VIA_TORINO[0]:.6f};"
            f"{MILANO_GAE_AULENTI[1]:.6f},{MILANO_GAE_AULENTI[0]:.6f}"
        )
        respx.get(osrm_url).mock(
            return_value=httpx.Response(
                200,
                json={"code": "Ok", "durations": [[650.0]], "distances": [[4300.0]]},
            )
        )
        dests = [
            {"name": "Gae Aulenti", "lat": MILANO_GAE_AULENTI[0], "lon": MILANO_GAE_AULENTI[1]}
        ]
        m1 = await osm_client.commute_matrix(*MILANO_VIA_TORINO, dests, mode="drive")
        assert m1.provider == "fossgis_osrm"
        m2 = await osm_client.commute_matrix(*MILANO_VIA_TORINO, dests, mode="drive")
        assert valhalla_route.call_count == 2
        assert m2.provider == "valhalla"
        assert m2.legs[0].distance_m == pytest.approx(4200.0)


# ---------------------------------------------------------------------------
# 10. Round 4 Hardening Regressions (R4T-1, R4T-2, R4T-6, R4T-7, R4D-9,
#     R4T-10, R4T-11, R4T-12, R4T-13, R4T-14)
# ---------------------------------------------------------------------------


class TestMapsRound4Regressions:
    # --- R4T-1: _collect_closed_rings touching rings & clipped ways ---

    def test_collect_closed_rings_prefers_closing_and_splits_subloops_on_shared_vertex(
        self,
    ) -> None:
        from case_lombardia_mcp.maps.osm import _collect_closed_rings, _element_distance_m

        # Shared degree>=3 vertex P = (45.46, 9.18)
        p = (45.4600, 9.1800)
        a = (45.4600, 9.1840)
        b = (45.4640, 9.1840)
        c = (45.4640, 9.1800)
        # Clipped tail from a second ring touching at P
        d = (45.4580, 9.1780)
        e = (45.4560, 9.1760)
        # Second intact ring touching at P
        f = (45.4600, 9.1760)
        g = (45.4640, 9.1760)
        h = (45.4640, 9.1790)

        w1 = [p, a, b]
        w2 = [b, c, p]
        w_clipped = [p, d, e]

        # Order A: clipped way popped first, extends into w1 then w2 -> repeated P splits sub-loop
        rings_a = _collect_closed_rings([w_clipped, w1, w2])
        assert len(rings_a) == 1
        assert rings_a[0][0] == rings_a[0][-1]
        assert set(rings_a[0]) == {p, a, b, c}

        # Order B: w1 popped first, must prefer closing w2 over extending into w_clipped
        rings_b = _collect_closed_rings([w1, w_clipped, w2])
        assert len(rings_b) == 1
        assert rings_b[0][0] == rings_b[0][-1]
        assert set(rings_b[0]) == {p, a, b, c}

        # Order C: two full rings touching at P plus a clipped tail -> both rings recovered
        rings_c = _collect_closed_rings([w_clipped, w1, w2, [p, f, g], [g, h, p]])
        assert len(rings_c) == 2
        ring_vertex_sets = [set(r) for r in rings_c]
        assert {p, a, b, c} in ring_vertex_sets
        assert {p, f, g, h} in ring_vertex_sets

        # End-to-end _element_distance_m: point inside Ring 1 must return 0.0 despite clipped way
        def _to_geom(pts: list[tuple[float, float]]) -> list[dict[str, float]]:
            return [{"lat": lat, "lon": lon} for lat, lon in pts]

        mp_elem = {
            "type": "relation",
            "id": 9001,
            "tags": {"type": "multipolygon", "leisure": "park"},
            "members": [
                {"type": "way", "role": "outer", "geometry": _to_geom(w_clipped)},
                {"type": "way", "role": "outer", "geometry": _to_geom(w1)},
                {"type": "way", "role": "outer", "geometry": _to_geom(w2)},
            ],
        }
        assert _element_distance_m(45.4620, 9.1820, mp_elem) == 0.0

    # --- R4T-2: _element_distance_m island-in-hole & clipped outer + intact inner ---

    def test_element_distance_island_in_hole_and_clipped_outer_intact_inner(self) -> None:
        from case_lombardia_mcp.maps.osm import _element_distance_m

        def _rect(
            lat0: float, lon0: float, lat1: float, lon1: float
        ) -> list[dict[str, float]]:
            return [
                {"lat": lat0, "lon": lon0},
                {"lat": lat0, "lon": lon1},
                {"lat": lat1, "lon": lon1},
                {"lat": lat1, "lon": lon0},
                {"lat": lat0, "lon": lon0},
            ]

        # 1. Island-in-hole multipolygon: outer -> inner hole -> inner island (outer)
        outer_big = _rect(45.450, 9.170, 45.480, 9.210)
        inner_hole = _rect(45.455, 9.175, 45.475, 9.205)
        outer_island = _rect(45.460, 9.180, 45.470, 9.200)
        island_elem = {
            "type": "relation",
            "id": 9002,
            "tags": {"type": "multipolygon", "leisure": "park"},
            "members": [
                {"type": "way", "role": "outer", "geometry": outer_big},
                {"type": "way", "role": "inner", "geometry": inner_hole},
                {"type": "way", "role": "outer", "geometry": outer_island},
            ],
        }
        # Point inside the island: outer_hits=2, inner_hits=1 -> 0.0m!
        assert _element_distance_m(45.465, 9.190, island_elem) == 0.0
        # Point inside hole but outside island: outer_hits=1, inner_hits=1 -> positive distance
        hole_dist = _element_distance_m(45.457, 9.190, island_elem)
        assert hole_dist is not None
        assert hole_dist > 100.0

        # 2. Clipped outer (contains None vertex) + intact inner hole containing query point
        clipped_outer: list[dict[str, float] | None] = [
            {"lat": 45.440, "lon": 9.160},
            {"lat": 45.440, "lon": 9.220},
            None,
            {"lat": 45.490, "lon": 9.220},
            {"lat": 45.490, "lon": 9.160},
        ]
        small_inner = _rect(45.4620, 9.1860, 45.4630, 9.1880)
        clipped_elem = {
            "type": "relation",
            "id": 9003,
            "tags": {"type": "multipolygon", "landuse": "industrial"},
            "members": [
                {"type": "way", "role": "outer", "geometry": clipped_outer},
                {"type": "way", "role": "inner", "geometry": small_inner},
            ],
        }
        # Query point inside intact inner hole: distance to inner edge is ~55m,
        # whereas clipped outer edges are >2000m away!
        dist = _element_distance_m(45.4625, 9.1870, clipped_elem)
        assert dist is not None
        assert dist < 100.0

    # --- R4T-6: get_radon rejects malformed/missing/null results cleanly ---

    @respx.mock
    async def test_get_radon_non_list_results_degrades_to_none_not_false_negative(
        self,
        http_client: HttpClient,
    ) -> None:
        om_client = OpenMeteoClient(http_client)
        radon_url = (
            "https://www.cartografia.servizirl.it/arcgis/rest/services/PRIM/Prim_wk/MapServer/identify"
        )
        route = respx.get(radon_url).mock(
            side_effect=[
                httpx.Response(200, json={}),
                httpx.Response(200, json={"results": None}),
                httpx.Response(200, json={"results": "malformed"}),
                httpx.Response(200, json={"results": []}),
            ]
        )

        assert await om_client.get_radon(*MILANO_VIA_TORINO) is None
        assert await om_client.get_radon(*MILANO_VIA_TORINO) is None
        assert await om_client.get_radon(*MILANO_VIA_TORINO) is None
        valid_empty = await om_client.get_radon(*MILANO_VIA_TORINO)
        assert route.call_count == 4
        assert valid_empty is not None
        assert valid_empty["in_priority_area"] is False

    # --- R4T-7 & R4D-9: Google Route Matrix error handling & cache poisoning ---

    @respx.mock
    async def test_google_route_matrix_r4t7_r4d9_hardening(
        self,
        test_settings: Settings,
        db: Database,
    ) -> None:
        from case_lombardia_mcp.maps.google_maps import (
            _cell_grpc_error_code,
            _is_cacheable_route_matrix,
            _is_cell_grpc_error,
        )

        # 1. _is_cell_grpc_error is consistent with _cell_grpc_error_code on "0"
        assert _cell_grpc_error_code({"status": {"code": "0"}}) is None
        assert _is_cell_grpc_error({"status": {"code": "0"}}) is False
        assert _is_cell_grpc_error({"status": {"code": 0}}) is False
        assert _is_cell_grpc_error({"status": {"code": "14"}}) is True

        # 2. _is_cacheable_route_matrix rejects ANY error envelope or fatal gRPC cell
        assert (
            _is_cacheable_route_matrix(
                [
                    {"destinationIndex": 0, "status": {}, "condition": "ROUTE_EXISTS", "duration": "100s"},
                    {"error": {"code": 503, "status": "UNAVAILABLE", "message": "Stream aborted"}},
                ]
            )
            is False
        )
        assert (
            _is_cacheable_route_matrix(
                [
                    {"destinationIndex": 0, "status": {}, "condition": "ROUTE_EXISTS", "duration": "100s"},
                    {"destinationIndex": 1, "status": {"code": 14, "message": "UNAVAILABLE"}},
                ]
            )
            is False
        )
        # Non-fatal gRPC error on one cell alongside an OK cell IS cacheable
        assert (
            _is_cacheable_route_matrix(
                [
                    {"destinationIndex": 0, "status": {"code": "0"}, "condition": "ROUTE_EXISTS", "duration": "100s"},
                    {"destinationIndex": 1, "status": {"code": 3, "message": "INVALID_ARGUMENT"}},
                ]
            )
            is True
        )

        settings = _google_settings(test_settings)
        dests = [
            {"name": "Dest 0", "lat": MILANO_GAE_AULENTI[0], "lon": MILANO_GAE_AULENTI[1]},
            {"name": "Dest 1", "lat": MILANO_LAMBRATE[0], "lon": MILANO_LAMBRATE[1]},
        ]
        async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
            gclient = GoogleMapsClient(hc, settings=settings)
            route = respx.post(
                "https://routes.googleapis.com/distanceMatrix/v2:computeRouteMatrix"
            ).mock(
                side_effect=[
                    # Call 1: streamed error envelope after valid dest 0 -> MUST raise immediately & NOT cache
                    httpx.Response(
                        200,
                        json=[
                            {
                                "destinationIndex": 0,
                                "status": {},
                                "condition": "ROUTE_EXISTS",
                                "distanceMeters": 1000,
                                "duration": "120s",
                            },
                            {
                                "error": {
                                    "code": 503,
                                    "status": "UNAVAILABLE",
                                    "message": "Mid-stream abort",
                                }
                            },
                        ],
                    ),
                    # Call 2: partial transient fatal gRPC (dest 0 ok, dest 1 code=14) -> returns legs, MUST NOT cache
                    httpx.Response(
                        200,
                        json=[
                            {
                                "destinationIndex": 0,
                                "status": {"code": "0"},
                                "condition": "ROUTE_EXISTS",
                                "distanceMeters": 1000,
                                "duration": "120s",
                            },
                            {
                                "destinationIndex": 1,
                                "status": {"code": 14, "message": "UNAVAILABLE"},
                            },
                        ],
                    ),
                    # Call 3: both destinations recover cleanly (proves Call 2 was not cached)
                    httpx.Response(
                        200,
                        json=[
                            {
                                "destinationIndex": 0,
                                "status": {"code": "0"},
                                "condition": "ROUTE_EXISTS",
                                "distanceMeters": 1000,
                                "duration": "120s",
                            },
                            {
                                "destinationIndex": 1,
                                "status": {},
                                "condition": "ROUTE_EXISTS",
                                "distanceMeters": 2500,
                                "duration": "300s",
                            },
                        ],
                    ),
                ]
            )

            with pytest.raises(GoogleMapsUnavailableError, match="Mid-stream abort"):
                await gclient.commute_matrix(*MILANO_VIA_TORINO, dests, mode="drive")

            partial = await gclient.commute_matrix(*MILANO_VIA_TORINO, dests, mode="drive")
            assert partial.legs[0].status == "ok"
            assert partial.legs[1].status == "error"

            recovered = await gclient.commute_matrix(*MILANO_VIA_TORINO, dests, mode="drive")
            assert route.call_count == 3
            assert recovered.legs[0].status == "ok"
            assert recovered.legs[1].status == "ok"
            assert recovered.legs[1].distance_m == pytest.approx(2500.0)

    # --- R4T-10: FOSSGIS OSRM cache_validator requires non-empty nested lists ---

    @respx.mock
    async def test_fossgis_osrm_cache_validator_rejects_empty_or_malformed_matrices(
        self,
        http_client: HttpClient,
    ) -> None:
        osm_client = OsmClient(http_client)
        # Force Valhalla failure so commute_matrix falls back to FOSSGIS OSRM
        respx.post("https://valhalla1.openstreetmap.de/sources_to_targets").mock(
            return_value=httpx.Response(503, text="Service Unavailable")
        )
        osrm_url = (
            "https://routing.openstreetmap.de/routed-car/table/v1/driving/"
            f"{MILANO_VIA_TORINO[1]:.6f},{MILANO_VIA_TORINO[0]:.6f};"
            f"{MILANO_GAE_AULENTI[1]:.6f},{MILANO_GAE_AULENTI[0]:.6f}"
        )
        osrm_route = respx.get(osrm_url).mock(
            side_effect=[
                httpx.Response(200, json={"code": "Ok", "durations": [], "distances": []}),
                httpx.Response(200, json={"code": "Ok", "durations": [None], "distances": [[3000.0]]}),
                httpx.Response(200, json={"code": "Ok", "durations": [[420.0]]}),
                httpx.Response(200, json={"code": "Ok", "durations": [[420.0]], "distances": [[3000.0]]}),
            ]
        )
        dests = [{"name": "Gae Aulenti", "lat": MILANO_GAE_AULENTI[0], "lon": MILANO_GAE_AULENTI[1]}]

        r1 = await osm_client.commute_matrix(*MILANO_VIA_TORINO, dests, mode="drive")
        assert r1.legs[0].status == "unreachable"
        r2 = await osm_client.commute_matrix(*MILANO_VIA_TORINO, dests, mode="drive")
        assert r2.legs[0].status == "unreachable"
        r3 = await osm_client.commute_matrix(*MILANO_VIA_TORINO, dests, mode="drive")
        assert r3.legs[0].status == "unreachable"
        r4 = await osm_client.commute_matrix(*MILANO_VIA_TORINO, dests, mode="drive")
        assert osrm_route.call_count == 4
        assert r4.legs[0].status == "ok"
        assert r4.legs[0].distance_m == pytest.approx(3000.0)

    # --- R4T-11: overpass_degraded emits attributions=[] ---

    @respx.mock
    async def test_overpass_degraded_emits_empty_attributions(
        self,
        http_client: HttpClient,
    ) -> None:
        for mirror in OVERPASS_MIRRORS:
            respx.post(mirror).mock(return_value=httpx.Response(503, text="Unavailable"))

        client = OsmClient(http_client)
        audit = await client.neighborhood_audit(*MILANO_VIA_TORINO, radius_m=500)
        assert audit.provider == "overpass_degraded"
        assert audit.attributions == []

    # --- R4T-12: Google reverse_geocode accepts cross-border snapped geometry ---

    @respx.mock
    async def test_google_reverse_geocode_accepts_border_snapped_result(
        self,
        test_settings: Settings,
        db: Database,
    ) -> None:
        settings = _google_settings(test_settings)
        # Valid Lombardia coordinate right on northern border (allow_border_override=False)
        border_lat, border_lon = 46.7990, 9.9000
        # Google snaps to an address slightly north of LOMBARDIA_BOUNDS max_lat=46.8
        snapped_lat, snapped_lon = 46.8500, 9.9000
        async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
            respx.get("https://maps.googleapis.com/maps/api/geocode/json").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "status": "OK",
                        "results": [
                            {
                                "formatted_address": "Via Confine 1, Como",
                                "geometry": {
                                    "location": {"lat": snapped_lat, "lng": snapped_lon},
                                    "location_type": "ROOFTOP",
                                },
                                "address_components": [
                                    {"long_name": "Como", "short_name": "Como", "types": ["locality"]},
                                    {"long_name": "Como", "short_name": "CO", "types": ["administrative_area_level_2"]},
                                ],
                            }
                        ],
                    },
                )
            )
            gclient = GoogleMapsClient(hc, settings=settings)
            pt = await gclient.reverse_geocode(border_lat, border_lon, allow_border_override=False)
            assert pt.lat == pytest.approx(border_lat)
            assert pt.lon == pytest.approx(border_lon)
            assert pt.comune == "Como"
            assert pt.provincia == "CO"

    # --- R4T-13: Open-Meteo rejects bool, NaN, inf, non-numeric in _eaqi_category & get_elevation ---

    @respx.mock
    async def test_open_meteo_rejects_bool_and_non_finite_values(
        self,
        http_client: HttpClient,
    ) -> None:
        from case_lombardia_mcp.maps.open_meteo import _eaqi_category

        for bad in (True, False, float("nan"), float("inf"), float("-inf"), "bad", object()):
            assert _eaqi_category(bad) is None
        assert _eaqi_category(18) == "Good"
        assert _eaqi_category("55.0") == "Moderate"

        om_client = OpenMeteoClient(http_client)
        elev_route = respx.get("https://api.open-meteo.com/v1/elevation").mock(
            side_effect=[
                httpx.Response(200, json={"elevation": [True]}),
                httpx.Response(200, json={"elevation": [False]}),
                httpx.Response(200, json={"elevation": ["NaN"]}),
                httpx.Response(200, json={"elevation": ["inf"]}),
                httpx.Response(200, json={"elevation": ["not-a-float"]}),
                httpx.Response(200, json={"elevation": [123.4]}),
            ]
        )
        for _ in range(5):
            with pytest.raises(ValueError, match="elevation"):
                await om_client.get_elevation(*MILANO_VIA_TORINO)
        elev = await om_client.get_elevation(*MILANO_VIA_TORINO)
        assert elev_route.call_count == 6
        assert elev == pytest.approx(123.4)

    # --- R4T-14: MapsService.neighborhood_audit clamps radius once for both providers ---

    @respx.mock
    async def test_maps_service_neighborhood_audit_clamps_radius_consistently(
        self,
        test_settings: Settings,
        db: Database,
    ) -> None:
        settings = _google_settings(test_settings)
        seen_overpass_queries: list[str] = []
        seen_google_radii: list[float] = []

        def _overpass_handler(request: httpx.Request) -> httpx.Response:
            seen_overpass_queries.append(request.content.decode("utf-8"))
            return httpx.Response(200, json={"elements": []})

        def _google_handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content)
            seen_google_radii.append(payload["locationRestriction"]["circle"]["radius"])
            return httpx.Response(200, json={"places": []})

        respx.post(OVERPASS_MIRRORS[0]).mock(side_effect=_overpass_handler)
        respx.post("https://places.googleapis.com/v1/places:searchNearby").mock(
            side_effect=_google_handler
        )

        async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
            svc = MapsService(hc, settings=settings)
            audit_low = await svc.neighborhood_audit(*MILANO_VIA_TORINO, radius_m=50)
            audit_high = await svc.neighborhood_audit(*MILANO_VIA_TORINO, radius_m=5000)

        from urllib.parse import parse_qs

        assert audit_low.radius_m == 150
        assert audit_high.radius_m == 1500
        assert seen_google_radii == [150.0, 1500.0]
        assert len(seen_overpass_queries) == 2
        q_low = parse_qs(seen_overpass_queries[0])["data"][0]
        q_high = parse_qs(seen_overpass_queries[1])["data"][0]
        assert q_low != q_high
        assert "[bbox:" in q_low
        assert "[bbox:" in q_high


# ---------------------------------------------------------------------------
# 11. Round 5 Hardening Regressions (R5T-6, R5T-7, R5T-8, R5D-7, R5T-10)
# ---------------------------------------------------------------------------


class TestMapsRound5Regressions:
    # --- R5T-6: Operation-specific Google legacy cache validators + get_elevation finiteness ---

    @respx.mock
    async def test_google_legacy_validators_prevent_malformed_caching_and_elevation_rejects_bool_nonfinite(
        self,
        test_settings: Settings,
        db: Database,
    ) -> None:
        settings = _google_settings(test_settings)
        async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
            gclient = GoogleMapsClient(hc, settings=settings)

            # 1. Google Geocode: non-list results, empty OK results, missing geometry.location,
            #    bool lat, ZERO_RESULTS with non-list results -> NONE cached
            valid_geocode_payload = {
                "status": "OK",
                "results": [
                    {
                        "formatted_address": "Via Torino 21, Milano",
                        "geometry": {
                            "location": {
                                "lat": MILANO_VIA_TORINO[0],
                                "lng": MILANO_VIA_TORINO[1],
                            },
                            "location_type": "ROOFTOP",
                        },
                        "address_components": [
                            {"long_name": "Milano", "short_name": "Milano", "types": ["locality"]},
                        ],
                    }
                ],
            }
            geocode_route = respx.get("https://maps.googleapis.com/maps/api/geocode/json").mock(
                side_effect=[
                    httpx.Response(200, json={"status": "OK", "results": "not-a-list"}),
                    httpx.Response(200, json={"status": "OK", "results": []}),
                    httpx.Response(200, json={"status": "OK", "results": [{}]}),
                    httpx.Response(
                        200,
                        json={
                            "status": "OK",
                            "results": [{"geometry": {"location": {"lat": True, "lng": 9.18}}}],
                        },
                    ),
                    httpx.Response(200, json={"status": "ZERO_RESULTS", "results": "bad"}),
                    httpx.Response(200, json=valid_geocode_payload),
                ]
            )
            with pytest.raises(GoogleMapsUnavailableError):
                await gclient.geocode("Via Torino 21, Milano")
            assert await gclient.geocode("Via Torino 21, Milano") == []
            assert await gclient.geocode("Via Torino 21, Milano") == []
            assert await gclient.geocode("Via Torino 21, Milano") == []
            assert await gclient.geocode("Via Torino 21, Milano") == []
            pts = await gclient.geocode("Via Torino 21, Milano")
            pts_cached = await gclient.geocode("Via Torino 21, Milano")
            assert geocode_route.call_count == 6
            assert len(pts) == 1
            assert pts_cached[0].comune == "Milano"

            # 2. Google Reverse Geocode: non-list results & unparseable geometry -> NOT cached
            #    (same geocode/json endpoint, so call_count accumulates 6 + 3 = 9)
            reverse_route = respx.get("https://maps.googleapis.com/maps/api/geocode/json").mock(
                side_effect=[
                    httpx.Response(200, json={"status": "OK", "results": "bad"}),
                    httpx.Response(200, json={"status": "OK", "results": [{}]}),
                    httpx.Response(200, json=valid_geocode_payload),
                ]
            )
            with pytest.raises(GoogleMapsUnavailableError):
                await gclient.reverse_geocode(*MILANO_VIA_TORINO)
            with pytest.raises(GoogleMapsUnavailableError):
                await gclient.reverse_geocode(*MILANO_VIA_TORINO)
            rev = await gclient.reverse_geocode(*MILANO_VIA_TORINO)
            rev_cached = await gclient.reverse_geocode(*MILANO_VIA_TORINO)
            assert reverse_route.call_count == 9
            assert rev.comune == "Milano"
            assert rev_cached.comune == "Milano"

            # 2b. Google Geocode valid ZERO_RESULTS with list results IS cached
            respx.get("https://maps.googleapis.com/maps/api/geocode/json").mock(
                return_value=httpx.Response(200, json={"status": "ZERO_RESULTS", "results": []})
            )
            assert await gclient.geocode("Via Inesistente 99999, Milano") == []
            assert await gclient.geocode("Via Inesistente 99999, Milano") == []
            assert reverse_route.call_count == 10

            # 3. Google Elevation: empty results, missing elevation, bool, NaN, Inf, ZERO_RESULTS
            #    -> ALL rejected as GoogleMapsUnavailableError and NONE cached
            elev_route = respx.get("https://maps.googleapis.com/maps/api/elevation/json").mock(
                side_effect=[
                    httpx.Response(200, json={"status": "OK", "results": []}),
                    httpx.Response(200, json={"status": "OK", "results": [{}]}),
                    httpx.Response(200, json={"status": "OK", "results": [{"elevation": True}]}),
                    httpx.Response(200, json={"status": "OK", "results": [{"elevation": False}]}),
                    httpx.Response(200, json={"status": "OK", "results": [{"elevation": "NaN"}]}),
                    httpx.Response(200, json={"status": "OK", "results": [{"elevation": "inf"}]}),
                    httpx.Response(200, json={"status": "OK", "results": [{"elevation": "-inf"}]}),
                    httpx.Response(200, json={"status": "ZERO_RESULTS", "results": []}),
                    httpx.Response(200, json={"status": "OK", "results": [{"elevation": 122.4}]}),
                ]
            )
            for _ in range(8):
                with pytest.raises(GoogleMapsUnavailableError):
                    await gclient.get_elevation(*MILANO_VIA_TORINO)
            elev = await gclient.get_elevation(*MILANO_VIA_TORINO)
            elev_cached = await gclient.get_elevation(*MILANO_VIA_TORINO)
            assert elev_route.call_count == 9
            assert elev == pytest.approx(122.4)
            assert elev_cached == pytest.approx(122.4)

            # 4. Google Street View Metadata: OK without pano_id is NOT cached; valid OK IS cached
            sv_route = respx.get("https://maps.googleapis.com/maps/api/streetview/metadata").mock(
                side_effect=[
                    httpx.Response(200, json={"status": "OK"}),
                    httpx.Response(200, json={"status": "OK", "pano_id": "PANO_VALID"}),
                ]
            )
            sv1 = await gclient.get_street_view_metadata(*MILANO_VIA_TORINO)
            sv2 = await gclient.get_street_view_metadata(*MILANO_VIA_TORINO)
            sv3 = await gclient.get_street_view_metadata(*MILANO_VIA_TORINO)
            assert sv_route.call_count == 2
            assert sv1["pano_id"] is None
            assert sv2["pano_id"] == "PANO_VALID"
            assert sv3["pano_id"] == "PANO_VALID"

    # --- R5T-7: Nominatim viewbox matches LOMBARDIA_BOUNDS / LOMBARDIA_BORDER_BOUNDS ---

    @respx.mock
    async def test_nominatim_geocode_viewbox_covers_full_lombardia_and_border_bounds(
        self,
        http_client: HttpClient,
    ) -> None:
        captured_viewboxes: list[str] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            captured_viewboxes.append(request.url.params["viewbox"])
            if request.url.params["q"] == "Verona, Italia":
                return httpx.Response(
                    200,
                    json=[
                        {
                            "place_id": 5001,
                            "lat": "45.4384",
                            "lon": "10.9916",
                            "display_name": "Verona, Veneto, Italia",
                            "address": {"city": "Verona", "state": "Veneto"},
                        }
                    ],
                )
            return httpx.Response(
                200,
                json=[
                    {
                        "place_id": 5002,
                        "lat": "44.5500",
                        "lon": "9.2000",
                        "display_name": "Santa Margherita di Staffora, PV, Lombardia",
                        "address": {"municipality": "Santa Margherita di Staffora", "ISO3166-2-lvl6": "IT-PV"},
                    }
                ],
            )

        respx.get("https://nominatim.openstreetmap.org/search").mock(side_effect=_handler)
        client = OsmClient(http_client)

        pts_default = await client.geocode("Santa Margherita di Staffora")
        pts_border = await client.geocode("Verona, Italia", allow_border_override=True)

        min_lat, min_lon, max_lat, max_lon = LOMBARDIA_BOUNDS
        b_min_lat, b_min_lon, b_max_lat, b_max_lon = LOMBARDIA_BORDER_BOUNDS
        assert captured_viewboxes == [
            f"{min_lon},{max_lat},{max_lon},{min_lat}",
            f"{b_min_lon},{b_max_lat},{b_max_lon},{b_min_lat}",
        ]
        assert captured_viewboxes[0] == "8.3,46.8,11.6,44.5"
        assert captured_viewboxes[1] == "7.0,47.5,13.0,43.5"
        assert len(pts_default) == 1
        assert pts_default[0].provincia == "PV"
        assert len(pts_border) == 1
        assert pts_border[0].comune == "Verona"

    # --- R5T-8 & R5D-7: route_single pruned, matrix cache validators & finite non-bool floats ---

    @respx.mock
    async def test_osm_route_single_pruned_and_matrix_validators_reject_truncated_bool_nonfinite(
        self,
        http_client: HttpClient,
    ) -> None:
        assert not hasattr(OsmClient, "route_single")

        client = OsmClient(http_client)
        two_dests = [
            {"name": "Gae Aulenti", "lat": MILANO_GAE_AULENTI[0], "lon": MILANO_GAE_AULENTI[1]},
            {"name": "Centrale", "lat": 45.4859, "lon": 9.2040},
        ]
        osrm_url = (
            "https://routing.openstreetmap.de/routed-car/table/v1/driving/"
            f"{MILANO_VIA_TORINO[1]:.6f},{MILANO_VIA_TORINO[0]:.6f};"
            f"{MILANO_GAE_AULENTI[1]:.6f},{MILANO_GAE_AULENTI[0]:.6f};"
            f"{9.2040:.6f},{45.4859:.6f}"
        )

        # 1. Valhalla returns [[]] and truncated 1-item row for 2 destinations -> NOT cached,
        #    falls back to OSRM; OSRM also rejects [[]] & truncated row from cache!
        valhalla_route = respx.post("https://valhalla1.openstreetmap.de/sources_to_targets").mock(
            side_effect=[
                httpx.Response(200, json={"sources_to_targets": [[]]}),
                httpx.Response(
                    200,
                    json={"sources_to_targets": [[{"distance": 3.0, "time": 400.0}]]},
                ),
                httpx.Response(
                    200,
                    json={
                        "sources_to_targets": [
                            [
                                {"distance": True, "time": 400.0},
                                {"distance": "NaN", "time": "inf"},
                            ]
                        ]
                    },
                ),
            ]
        )
        osrm_route = respx.get(osrm_url).mock(
            side_effect=[
                httpx.Response(200, json={"code": "Ok", "durations": [[]], "distances": [[]]}),
                httpx.Response(
                    200,
                    json={"code": "Ok", "durations": [[400.0]], "distances": [[3000.0]]},
                ),
            ]
        )

        r1 = await client.commute_matrix(*MILANO_VIA_TORINO, two_dests, mode="drive")
        assert r1.provider == "fossgis_osrm"
        assert all(leg.status == "unreachable" for leg in r1.legs)

        r2 = await client.commute_matrix(*MILANO_VIA_TORINO, two_dests, mode="drive")
        assert r2.provider == "fossgis_osrm"
        assert r2.legs[0].status == "ok"
        assert r2.legs[1].status == "unreachable"
        assert osrm_route.call_count == 2  # Neither [[]] nor truncated row was cached!

        # 3rd call hits Valhalla (truncated responses were NOT cached) and gets bool/NaN/Inf -> unreachable
        r3 = await client.commute_matrix(*MILANO_VIA_TORINO, two_dests, mode="drive")
        assert valhalla_route.call_count == 3
        assert r3.provider == "valhalla"
        assert [leg.status for leg in r3.legs] == ["unreachable", "unreachable"]
        assert all(leg.distance_m is None and leg.duration_s is None for leg in r3.legs)

        # 2. FOSSGIS OSRM also rejects bool/NaN/Inf as unreachable (walk mode -> fresh cache key)
        osrm_walk_url = (
            "https://routing.openstreetmap.de/routed-foot/table/v1/foot/"
            f"{MILANO_VIA_TORINO[1]:.6f},{MILANO_VIA_TORINO[0]:.6f};"
            f"{MILANO_GAE_AULENTI[1]:.6f},{MILANO_GAE_AULENTI[0]:.6f};"
            f"{9.2040:.6f},{45.4859:.6f}"
        )
        respx.post("https://valhalla1.openstreetmap.de/sources_to_targets").mock(
            return_value=httpx.Response(503, json={"error": "down"})
        )
        respx.get(osrm_walk_url).mock(
            return_value=httpx.Response(
                200,
                json={
                    "code": "Ok",
                    "durations": [[True, "inf"]],
                    "distances": [[100.0, "NaN"]],
                },
            )
        )
        r_walk = await client.commute_matrix(*MILANO_VIA_TORINO, two_dests, mode="walk")
        assert r_walk.provider == "fossgis_osrm"
        assert [leg.status for leg in r_walk.legs] == ["unreachable", "unreachable"]
        assert all(leg.distance_m is None and leg.duration_s is None for leg in r_walk.legs)

    # --- R5T-10: Google proto3 zero-distance omission & Open-Meteo solar alignment/finiteness ---

    @respx.mock
    async def test_google_commute_matrix_zero_distance_omission_and_open_meteo_solar_alignment(
        self,
        test_settings: Settings,
        db: Database,
    ) -> None:
        settings = _google_settings(test_settings)
        async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
            gclient = GoogleMapsClient(hc, settings=settings)
            respx.post("https://routes.googleapis.com/distanceMatrix/v2:computeRouteMatrix").mock(
                return_value=httpx.Response(
                    200,
                    json=[
                        # Dest 0: identical origin==dest; proto3 omits distanceMeters=0
                        {
                            "status": {},
                            "condition": "ROUTE_EXISTS",
                            "duration": "0s",
                            "staticDuration": "0s",
                        },
                        # Dest 1: non-zero duration with missing distanceMeters -> stays None
                        {
                            "destinationIndex": 1,
                            "status": {},
                            "condition": "ROUTE_EXISTS",
                            "duration": "120s",
                        },
                        # Dest 2: duration=0s but bogus bool distanceMeters -> stays None
                        {
                            "destinationIndex": 2,
                            "status": {},
                            "condition": "ROUTE_EXISTS",
                            "distanceMeters": True,
                            "duration": "0s",
                        },
                    ],
                )
            )
            dests = [
                {"name": "SamePoint", "lat": MILANO_VIA_TORINO[0], "lon": MILANO_VIA_TORINO[1]},
                {"name": "Gae", "lat": MILANO_GAE_AULENTI[0], "lon": MILANO_GAE_AULENTI[1]},
                {"name": "BogusDist", "lat": 45.4859, "lon": 9.2040},
            ]
            matrix = await gclient.commute_matrix(*MILANO_VIA_TORINO, dests, mode="drive")
            assert len(matrix.legs) == 3
            assert matrix.legs[0].status == "ok"
            assert matrix.legs[0].duration_s == pytest.approx(0.0)
            assert matrix.legs[0].distance_m == pytest.approx(0.0)
            assert matrix.legs[1].status == "ok"
            assert matrix.legs[1].distance_m is None
            assert matrix.legs[2].status == "ok"
            assert matrix.legs[2].distance_m is None

            # Open-Meteo get_solar: rejects bool/NaN/Inf and preserves None placeholders aligned with dates
            om_client = OpenMeteoClient(hc)
            respx.get("https://api.open-meteo.com/v1/forecast").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "daily": {
                            "time": ["2026-12-24", "2026-12-25", "2026-12-26", "2026-12-27"],
                            "sunshine_duration": [14400.0, None, True, "NaN"],
                            "shortwave_radiation_sum": [10.0, "inf", False, 14.0],
                        }
                    },
                )
            )
            solar = await om_client.get_solar(*MILANO_VIA_TORINO, forecast_days=4)
            assert solar["dates"] == ["2026-12-24", "2026-12-25", "2026-12-26", "2026-12-27"]
            assert solar["daily_sunshine_hours"] == [4.0, None, None, None]
            assert solar["daily_shortwave_radiation_mj_m2"] == [10.0, None, None, 14.0]
            assert len(solar["daily_sunshine_hours"]) == len(solar["dates"])
            assert len(solar["daily_shortwave_radiation_mj_m2"]) == len(solar["dates"])
            assert solar["avg_sunshine_hours_day"] == pytest.approx(4.0)
            assert solar["avg_shortwave_radiation_mj_m2_day"] == pytest.approx(12.0)



