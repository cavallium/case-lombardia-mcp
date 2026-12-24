"""Comprehensive offline unit and respx-mocked tests for the maps geospatial slice."""

from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest
import respx

from case_lombardia_mcp.config import EXCLUDED_TPL_MCP, LOMBARDIA_NOMINATIM_VIEWBOX, Settings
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
        with pytest.raises(ValueError) as exc_info:
            validate_commute_mode(bad_mode)
        assert EXCLUDED_TPL_MCP in str(exc_info.value)

    def test_unknown_mode_rejected(self) -> None:
        with pytest.raises(ValueError) as exc_info:
            validate_commute_mode("helicopter")
        assert "drive" in str(exc_info.value)
        assert EXCLUDED_TPL_MCP in str(exc_info.value)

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
        assert req.url.params["viewbox"] == LOMBARDIA_NOMINATIM_VIEWBOX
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
            assert env.street_view is not None and env.street_view["pano_id"] == "PANO_OK"
            assert env.degraded_features == []
            assert ATTRIBUTIONS["google_maps"] in env.attributions
            assert ATTRIBUTIONS["rl_geoportale"] in env.attributions

    @respx.mock
    async def test_valhalla_single_route(self, http_client: HttpClient) -> None:
        respx.post("https://valhalla1.openstreetmap.de/route").mock(
            return_value=httpx.Response(
                200,
                json={"trip": {"summary": {"length": 5.33, "time": 1153.0}}},
            )
        )
        client = OsmClient(http_client)
        leg = await client.route_single(
            *MILANO_VIA_TORINO,
            *MILANO_GAE_AULENTI,
            dest_name="Gae Aulenti",
            mode="drive",
        )
        assert leg.provider == "valhalla"
        assert leg.distance_m == pytest.approx(5330.0)
        assert leg.duration_s == pytest.approx(1153.0)
        assert leg.status == "ok"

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
