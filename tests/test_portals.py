"""Comprehensive offline & respx-mocked unit and security tests for portals/."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from case_lombardia_mcp.config import MAX_IMPORT_BYTES, USER_AGENT, Settings
from case_lombardia_mcp.db import Database
from case_lombardia_mcp.http_client import HttpClient
from case_lombardia_mcp.models import SearchQuery
from case_lombardia_mcp.portals import (
    ApifyActorClient,
    CasaAdapter,
    IdealistaAdapter,
    ImmobiliareAdapter,
    ImportParseError,
    ImportSecurityError,
    PortalRegistry,
    SubitoAdapter,
    build_casa_search_url,
    build_idealista_search_url,
    build_immobiliare_search_url,
    build_subito_search_url,
    fetch_allowlisted_subito_urn,
    import_from_file,
    import_from_html,
    import_from_json,
    import_manual_listing,
    parse_casa_html,
    parse_idealista_html,
    parse_immobiliare_html,
    parse_portal_url,
    parse_subito_ad,
)


def _make_subito_ad(
    ad_id: str = "673002245",
    *,
    subject: str = "Trilocale luminoso zona Isola",
    price: str = "345000",
    size: str = "92",
    rooms: str = "3",
    bathrooms: str = "2",
    floor: str = "4",
    energy_class: str = "B",
    furnished: str = "1",
    last_floor: str = "1",
    company: bool = True,
    address: str | None = None,
) -> dict[str, Any]:
    geo_map: dict[str, Any] = {
        "latitude": "45.4875",
        "longitude": "9.1892",
        "zoom": "15",
    }
    if address is not None:
        geo_map["address"] = address
    return {
        "urn": f"id:ad:613506508:list:{ad_id}",
        "type": {"key": "s", "value": "In vendita"},
        "category": {"key": "7", "value": "Appartamenti"},
        "subject": subject,
        "body": "Splendido trilocale ristrutturato con terrazzo e box auto.",
        "dates": {
            "display_iso8601": "2026-12-20T10:00:00+01:00",
            "expiration_iso8601": "2027-02-20T10:00:00+01:00",
        },
        "urls": {
            "default": f"https://www.subito.it/appartamenti/trilocale-isola-milano-{ad_id}.htm"
        },
        "geo": {
            "region": {"key": "4", "value": "Lombardia"},
            "city": {"key": "8", "value": "Milano", "short_name": "MI"},
            "town": {"key": "015146", "value": "Milano", "istat": "015146"},
            "zone": {"key": "015146-2", "value": "Garibaldi/Isola/Centrale"},
            "map": geo_map,
        },
        "advertiser": {
            "user_id": "999",
            "name": "Agenzia Isola Srl" if company else "Mario Rossi",
            "company": company,
            "shop_id": "1234" if company else None,
            "shop_name": "Casa Isola Immobiliare" if company else None,
        },
        "images": [
            {"cdn_base_url": "https://images.sbito.it/api/v1/sbt-ads-images-pro/images/aa/aa123"}
        ],
        "features": [
            {"uri": "/price", "values": [{"key": price, "value": f"{price} €"}]},
            {"uri": "/size", "values": [{"key": size, "value": f"{size} mq"}]},
            {"uri": "/room", "values": [{"key": rooms, "value": rooms}]},
            {"uri": "/bathrooms", "values": [{"key": bathrooms, "value": bathrooms}]},
            {"uri": "/floor", "values": [{"key": floor, "value": f"{floor}° piano"}]},
            {"uri": "/energy_class", "values": [{"key": energy_class, "value": energy_class}]},
            {
                "uri": "/building_condition",
                "values": [{"key": "2", "value": "Ottimo - Ristrutturato"}],
            },
            {"uri": "/heating", "values": [{"key": "1", "value": "Autonomo"}]},
            {"uri": "/elevator", "values": [{"key": "1", "value": "Sì"}]},
            {"uri": "/balcony", "values": [{"key": "1", "value": "Sì"}]},
            {"uri": "/garden", "values": [{"key": "0", "value": "No"}]},
            {"uri": "/parking", "values": [{"key": "1", "value": "Box privato"}]},
            {"uri": "/air_conditioning", "values": [{"key": "1", "value": "Sì"}]},
            {"uri": "/furnished", "values": [{"key": furnished, "value": "Sì" if furnished == "1" else "No"}]},
            {"uri": "/last_floor", "values": [{"key": last_floor, "value": "Sì" if last_floor == "1" else "No"}]},
            {"uri": "/multi_level", "values": [{"key": "0", "value": "No"}]},
            {"uri": "/reception", "values": [{"key": "1", "value": "Sì"}]},
            {"uri": "/is_rental", "values": [{"key": "0", "value": "No"}]},
            {"uri": "/nosalesman", "values": [{"key": "1", "value": "Sì"}]},
        ],
    }


# ---------------------------------------------------------------------------
# Subito tests
# ---------------------------------------------------------------------------


def test_parse_subito_ad_all_19_features_and_precision() -> None:
    ad = _make_subito_ad()
    listing = parse_subito_ad(ad)
    assert listing.portal == "subito"
    assert listing.portal_listing_id == "id:ad:613506508:list:673002245"
    assert listing.contract_type == "sale"
    assert listing.property_type == "apartment"
    assert listing.price_eur == 345000.0
    assert listing.sqm == 92.0
    assert listing.rooms == 3
    assert listing.bathrooms == 2
    assert listing.floor_num == 4.0
    assert listing.is_top_floor is True
    assert listing.ape_class == "B"
    assert listing.condition == "Ottimo - Ristrutturato"
    assert listing.heating_type == "Autonomo"
    assert listing.has_elevator is True
    assert listing.has_balcony is True
    assert listing.has_garden is False
    assert listing.has_parking is True
    assert listing.has_ac is True
    assert listing.is_furnished is True
    assert listing.provincia == "MI"
    assert listing.comune == "Milano"
    assert listing.istat_code == "015146"
    assert listing.quartiere == "Garibaldi/Isola/Centrale"
    assert listing.lat == pytest.approx(45.4875)
    assert listing.lon == pytest.approx(9.1892)
    assert listing.coord_precision == "approximate"
    assert listing.is_private_seller is False
    assert listing.agency_name == "Casa Isola Immobiliare"
    assert listing.photos == [
        "https://images.sbito.it/api/v1/sbt-ads-images-pro/images/aa/aa123?rule=gallery-desktop-2x-auto"
    ]
    parsed_extra = listing.raw_payload["parsed_features"]
    assert parsed_extra["multi_level"] is False
    assert parsed_extra["reception"] is True
    assert parsed_extra["is_rental"] is False
    assert parsed_extra["nosalesman"] is True

    # Exact civic address upgrades coord_precision to "exact"
    exact_ad = _make_subito_ad(address="Via Pola 15")
    exact_listing = parse_subito_ad(exact_ad)
    assert exact_listing.coord_precision == "exact"
    assert exact_listing.address_raw == "Via Pola 15"


@respx.mock
async def test_subito_search_honest_ua_and_params(
    test_settings: Settings, db: Database
) -> None:
    captured_headers: dict[str, str] = {}
    captured_params: dict[str, str] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        captured_params.update(dict(request.url.params))
        return httpx.Response(
            200,
            json={"count_all": 1, "ads": [_make_subito_ad()]},
        )

    respx.get("https://hades.subito.it/v1/search/items").mock(side_effect=_handler)

    async with HttpClient(settings=test_settings, db=db, host_rate_limits={}) as hc:
        adapter = SubitoAdapter(hc)
        query = SearchQuery(
            contract_type="sale",
            property_type="apartment",
            provincia="MI",
            istat_code="015146",
            zone="015146-2",
            min_price=200000,
            max_price=400000,
            min_sqm=70,
            max_sqm=120,
            min_rooms=3,
            max_rooms=4,
            keywords="terrazzo",
            seller_type="agency",
            limit=20,
        )
        out = await adapter.search(query)

    assert out.status.status == "live"
    assert out.fetched_count == 1
    assert out.matched_count == 1
    assert len(out.listings) == 1
    assert captured_headers["user-agent"] == USER_AGENT
    assert "Chrome" not in captured_headers["user-agent"]
    assert captured_params["r"] == "4"
    assert captured_params["ci"] == "8"
    assert captured_params["to"] == "015146"
    assert captured_params["z"] == "015146-2"
    assert captured_params["c"] == "7"
    assert captured_params["t"] == "s"
    assert captured_params["ps"] == "200000"
    assert captured_params["pe"] == "400000"
    assert captured_params["szs"] == "70"
    assert captured_params["sze"] == "120"
    assert captured_params["rs"] == "3"
    assert captured_params["re"] == "4"
    assert captured_params["advt"] == "1"
    assert captured_params["q"] == "terrazzo"


@respx.mock
async def test_subito_bounded_overfetch_max_3_pages(
    test_settings: Settings, db: Database
) -> None:
    calls: list[dict[str, str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        calls.append(params)
        page_idx = len(calls) - 1
        ads = [
            _make_subito_ad(
                ad_id=f"{page_idx}{i:03d}",
                energy_class="A2" if i == 0 else "G",
                bathrooms="2" if i == 0 else "1",
                furnished="1" if i == 0 else "0",
            )
            for i in range(100)
        ]
        return httpx.Response(200, json={"count_all": 1000, "ads": ads})

    respx.get("https://hades.subito.it/v1/search/items").mock(side_effect=_handler)

    async with HttpClient(settings=test_settings, db=db, host_rate_limits={}) as hc:
        adapter = SubitoAdapter(hc)
        query = SearchQuery(
            provincia="MI",
            energy_class="B",
            min_bathrooms=2,
            is_furnished=True,
            limit=10,
        )
        out = await adapter.search(query)

    # Strictly bounded to max 3 pages of lim=100
    assert len(calls) == 3
    assert [c["lim"] for c in calls] == ["100", "100", "100"]
    assert [c["start"] for c in calls] == ["0", "100", "200"]
    assert out.status.status == "live"
    assert out.fetched_count == 300
    assert out.matched_count == 3
    assert len(out.listings) == 3
    assert all(
        item.ape_class == "A2" and item.bathrooms == 2 and item.is_furnished is True
        for item in out.listings
    )


@respx.mock
@pytest.mark.parametrize("status_code", [403, 503])
async def test_subito_degrades_to_deep_link_on_403_or_5xx(
    status_code: int, test_settings: Settings, db: Database
) -> None:
    respx.get("https://hades.subito.it/v1/search/items").mock(
        return_value=httpx.Response(status_code, text="Access Denied")
    )

    async with HttpClient(settings=test_settings, db=db, host_rate_limits={}) as hc:
        adapter = SubitoAdapter(hc)
        out = await adapter.search(SearchQuery(provincia="MI", comune="Milano", max_price=400000))

    assert out.listings == []
    assert out.status.status == "deep_link_only"
    assert out.status.search_url is not None
    assert "subito.it" in out.status.search_url
    assert str(status_code) in (out.status.reason or "")


@respx.mock
async def test_subito_urn_lookup_and_towns_endpoint(
    test_settings: Settings, db: Database
) -> None:
    urn = "id:ad:613506508:list:673002245"
    respx.get("https://hades.subito.it/v1/search/items").mock(
        return_value=httpx.Response(200, json={"count_all": 1, "ads": [_make_subito_ad()]})
    )
    respx.get("https://hades.subito.it/v1/geo/regions/4/cities/8/towns").mock(
        return_value=httpx.Response(
            200,
            json={
                "towns": [
                    {
                        "key": "015146",
                        "value": "Milano",
                        "istat": "015146",
                        "has_zone": True,
                        "lat": 45.4642,
                        "lon": 9.19,
                    }
                ]
            },
        )
    )

    async with HttpClient(settings=test_settings, db=db, host_rate_limits={}) as hc:
        adapter = SubitoAdapter(hc)
        # R5D-7: unwired dead methods removed from SubitoAdapter
        assert not hasattr(adapter, "list_provinces")
        assert not hasattr(adapter, "list_zones")
        assert not hasattr(adapter, "check_new_listings")
        single = await adapter.get_listing_by_urn(urn)
        towns = await adapter.list_towns(8)

    assert single is not None
    assert single.portal_listing_id == urn
    assert len(towns) == 1
    assert towns[0]["istat"] == "015146"


# ---------------------------------------------------------------------------
# Immobiliare tests
# ---------------------------------------------------------------------------


@respx.mock
async def test_immobiliare_geo_autocomplete_and_deep_link_only(
    test_settings: Settings, db: Database
) -> None:
    respx.get("https://www.immobiliare.it/api-next/geography/autocomplete/").mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "id": "8042",
                    "label": "Milano",
                    "type": 2,
                    "fkRegione": "lom",
                    "idProvincia": "MI",
                    "idComune": "8042",
                    "keyurl": "Milano",
                    "center": {"lat": 45.4637, "lng": 9.18813},
                }
            ],
        )
    )

    async with HttpClient(settings=test_settings, db=db, host_rate_limits={}) as hc:
        adapter = ImmobiliareAdapter(hc)
        matches = await adapter.resolve_location("Milano")
        out = await adapter.search(
            SearchQuery(
                contract_type="sale",
                comune="Milano",
                min_price=200000,
                max_price=400000,
                min_sqm=70,
                min_rooms=3,
            )
        )

    assert len(matches) == 1
    assert matches[0]["idComune"] == "8042"
    assert out.status.status == "deep_link_only"
    assert "DataDome" in (out.status.reason or "")
    assert out.status.search_url is not None
    assert "https://www.immobiliare.it/vendita-case/milano/" in out.status.search_url
    assert "prezzoMinimo=200000" in out.status.search_url
    assert "prezzoMassimo=400000" in out.status.search_url
    assert "superficieMinima=70" in out.status.search_url
    assert "localiMinimo=3" in out.status.search_url


def test_parse_immobiliare_html_next_data_detail_and_list() -> None:
    detail_next = {
        "props": {
            "pageProps": {
                "detailData": {
                    "realEstate": {
                        "id": 115987654,
                        "title": "Bilocale ristrutturato Navigli",
                        "contract": "sale",
                        "typology": {"name": "Appartamento"},
                        "price": {"value": 310000},
                        "properties": [
                            {
                                "surface": "68 m²",
                                "rooms": "2",
                                "bathrooms": "1",
                                "floor": {"value": "3° piano", "abbreviation": "3"},
                                "elevator": True,
                                "ga4Condition": "Ottimo / Ristrutturato",
                                "ga4Heating": "Autonomo",
                                "energy": {"class": {"name": "C"}},
                                "costs": {"condominiumExpenses": "€ 150/mese"},
                                "description": "Luminoso bilocale sui Navigli con balcone.",
                                "location": {
                                    "latitude": 45.4512,
                                    "longitude": 9.1765,
                                    "address": "Via Vigevano 18",
                                    "macrozone": "Navigli",
                                    "city": "Milano",
                                    "province": "Milano",
                                },
                                "multimedia": {
                                    "photos": [{"urls": {"large": "https://pwm.im-cdn.it/p1.jpg"}}]
                                },
                            }
                        ],
                        "advertiser": {"agency": {"displayName": "Navigli Case"}},
                    }
                }
            }
        }
    }
    html = (
        '<html><head><script id="__NEXT_DATA__" type="application/json">'
        + json.dumps(detail_next)
        + "</script></head><body></body></html>"
    )
    listings = parse_immobiliare_html(
        html, default_url="https://www.immobiliare.it/annunci/115987654/"
    )
    assert len(listings) == 1
    item = listings[0]
    assert item.portal == "immobiliare"
    assert item.portal_listing_id == "115987654"
    assert item.price_eur == 310000.0
    assert item.sqm == 68.0
    assert item.rooms == 2
    assert item.bathrooms == 1
    assert item.floor_num == 3.0
    assert item.has_elevator is True
    assert item.ape_class == "C"
    assert item.condo_fees_monthly == 150.0
    assert item.provincia == "MI"
    assert item.comune == "Milano"
    assert item.quartiere == "Navigli"
    assert item.agency_name == "Navigli Case"


# ---------------------------------------------------------------------------
# Idealista OAuth2 + 401 refresh retry + HTML/JSON-LD tests
# ---------------------------------------------------------------------------


@respx.mock
async def test_idealista_oauth2_token_cache_and_401_refresh_retry(
    tmp_db_path: Path, db: Database
) -> None:
    settings = Settings(
        db_path=tmp_db_path,
        idealista_api_key="my_id_key",
        idealista_api_secret="my_id_secret",
    )
    token_calls = 0
    search_calls = 0

    def _token_handler(request: httpx.Request) -> httpx.Response:
        nonlocal token_calls
        token_calls += 1
        assert request.headers["authorization"].startswith("Basic ")
        return httpx.Response(
            200,
            json={
                "access_token": f"tok_{token_calls}",
                "token_type": "bearer",
                "expires_in": 43199,
            },
        )

    def _search_handler(request: httpx.Request) -> httpx.Response:
        nonlocal search_calls
        search_calls += 1
        auth = request.headers["authorization"]
        # First search call simulates expired token -> 401 -> single refresh retry!
        if search_calls == 1:
            assert auth == "Bearer tok_1"
            return httpx.Response(401, json={"error": "invalid_token"})
        assert auth == "Bearer tok_2"
        return httpx.Response(
            200,
            json={
                "total": 1,
                "elementList": [
                    {
                        "propertyCode": "29104567",
                        "url": "https://www.idealista.it/immobile/29104567/",
                        "operation": "sale",
                        "propertyType": "flat",
                        "price": 380000,
                        "size": 95,
                        "rooms": 3,
                        "bathrooms": 2,
                        "floor": "5",
                        "hasLift": True,
                        "latitude": 45.4721,
                        "longitude": 9.1885,
                        "showAddress": True,
                        "address": "Via Solferino 20",
                        "district": "Brera",
                        "municipality": "Milano",
                        "province": "Milano",
                        "description": "Ampio trilocale piano alto in Brera.",
                        "thumbnail": "https://img4.idealista.it/a.jpg",
                        "topNewDevelopment": False,
                    }
                ],
            },
        )

    respx.post("https://api.idealista.com/oauth/token").mock(side_effect=_token_handler)
    respx.post("https://api.idealista.com/3.5/it/search").mock(side_effect=_search_handler)

    async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
        adapter = IdealistaAdapter(hc)
        q1 = SearchQuery(provincia="MI", comune="Milano", max_price=450000)
        out1 = await adapter.search(q1)
        # Second identical query hits SQLite api_cache (no extra OAuth or search HTTP calls)
        out2 = await adapter.search(q1)
        # Third distinct query reuses in-memory cached tok_2 (no 3rd OAuth call!)
        q3 = SearchQuery(provincia="BG", comune="Bergamo", max_price=300000)
        out3 = await adapter.search(q3)

    assert token_calls == 2
    assert search_calls == 3  # 1 (401) + 1 (retry ok) + 1 (q3); q2 was SQLite cache hit!
    assert out1.status.status == "live"
    assert out1.status.backend == "idealista_official_v35"
    assert len(out1.listings) == 1
    assert out1.listings[0].portal_listing_id == "29104567"
    assert out1.listings[0].coord_precision == "exact"
    assert out1.listings[0].provincia == "MI"
    assert len(out2.listings) == 1
    assert out3.status.status == "live"


async def test_idealista_deep_link_only_when_unconfigured(
    test_settings: Settings, db: Database
) -> None:
    async with HttpClient(settings=test_settings, db=db, host_rate_limits={}) as hc:
        adapter = IdealistaAdapter(hc)
        out = await adapter.search(
            SearchQuery(provincia="MI", comune="Milano", max_price=400000, min_sqm=70)
        )
    assert out.status.status == "deep_link_only"
    assert "Cloudflare" in (out.status.reason or "")
    assert out.status.search_url is not None
    assert "idealista.it/vendita-case/milano-milano/" in out.status.search_url


def test_parse_idealista_html_json_ld() -> None:
    ld = {
        "@context": "https://schema.org",
        "@type": "Apartment",
        "name": "Quadrilocale con terrazzo Monza Centro",
        "description": "Luminoso quadrilocale vicino al Parco di Monza.",
        "url": "https://www.idealista.it/immobile/31002233/",
        "numberOfRooms": 4,
        "numberOfBathroomsTotal": 2,
        "floorSize": {"@type": "QuantitativeValue", "value": 125, "unitCode": "MTK"},
        "address": {
            "@type": "PostalAddress",
            "streetAddress": "Via Italia 10",
            "addressLocality": "Monza",
            "addressRegion": "Monza e della Brianza",
        },
        "geo": {"@type": "GeoCoordinates", "latitude": 45.5845, "longitude": 9.2744},
        "offers": {"@type": "Offer", "price": 420000, "priceCurrency": "EUR"},
        "image": ["https://img4.idealista.it/monza1.jpg"],
    }
    html = (
        '<html><head><script type="application/ld+json">'
        + json.dumps(ld)
        + "</script></head><body></body></html>"
    )
    listings = parse_idealista_html(html)
    assert len(listings) == 1
    item = listings[0]
    assert item.portal == "idealista"
    assert item.portal_listing_id == "31002233"
    assert item.price_eur == 420000.0
    assert item.sqm == 125.0
    assert item.rooms == 4
    assert item.bathrooms == 2
    assert item.comune == "Monza"
    assert item.provincia == "MB"


# ---------------------------------------------------------------------------
# Casa.it + Apify Bearer auth & charge cap tests
# ---------------------------------------------------------------------------


@respx.mock
async def test_apify_bearer_auth_never_query_token_and_charge_cap(
    tmp_db_path: Path, db: Database
) -> None:
    settings = Settings(
        db_path=tmp_db_path,
        apify_token="apify_secret_tok_98765",
        apify_max_charge_usd=0.35,
    )
    captured_req: dict[str, Any] = {}

    def _apify_handler(request: httpx.Request) -> httpx.Response:
        captured_req["url"] = str(request.url)
        captured_req["params"] = dict(request.url.params)
        captured_req["headers"] = dict(request.headers)
        return httpx.Response(
            200,
            json=[
                {
                    "id": "52001122",
                    "url": "https://www.casa.it/immobili/52001122/",
                    "title": "Trilocale Bergamo Alta",
                    "price": 295000,
                    "sqm": 88,
                    "rooms": 3,
                    "bathrooms": 1,
                    "city": "Bergamo",
                    "province": "BG",
                    "lat": 45.7039,
                    "lon": 9.6626,
                }
            ],
        )

    respx.post(
        f"https://api.apify.com/v2/actors/{settings.casa_apify_actor}/run-sync-get-dataset-items"
    ).mock(side_effect=_apify_handler)

    async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
        adapter = CasaAdapter(hc)
        out = await adapter.search(SearchQuery(provincia="BG", max_price=350000))

    assert "token" not in captured_req["params"]
    assert "apify_secret_tok_98765" not in captured_req["url"]
    assert captured_req["headers"]["authorization"] == "Bearer apify_secret_tok_98765"
    assert float(captured_req["params"]["maxTotalChargeUsd"]) == pytest.approx(0.35)
    assert out.status.status == "live"
    assert out.status.backend == "apify"
    assert len(out.listings) == 1
    assert out.listings[0].portal == "casa"
    assert out.listings[0].portal_listing_id == "52001122"
    assert out.listings[0].provincia == "BG"


async def test_casa_deep_link_only_and_sitemap_pattern(
    test_settings: Settings, db: Database
) -> None:
    async with HttpClient(settings=test_settings, db=db, host_rate_limits={}) as hc:
        adapter = CasaAdapter(hc)
        out = await adapter.search(SearchQuery(provincia="BG", min_price=150000, max_price=300000))
    assert out.status.status == "deep_link_only"
    assert "DataDome" in (out.status.reason or "")
    assert out.status.search_url is not None
    assert "https://www.casa.it/vendita/appartamenti/bergamo-provincia/" in out.status.search_url
    assert "prezzoMin=150000" in out.status.search_url
    assert "prezzoMax=300000" in out.status.search_url


def test_parse_casa_html_initial_state() -> None:
    state = {
        "pdp": {
            "listing": {
                "id": "49887766",
                "title": "Attico panoramico Brescia",
                "contract": "vendita",
                "propertyType": "appartamento",
                "price": 410000,
                "mq": 115,
                "rooms": 4,
                "bathrooms": 2,
                "floor": "Ultimo piano",
                "elevator": True,
                "energyClass": "A1",
                "description": "Attico con ampio terrazzo vista castello.",
                "geo": {
                    "lat": 45.5416,
                    "lng": 10.2118,
                    "town": "Brescia",
                    "province": "BS",
                    "zone": "Centro Storico",
                    "address": "Corso Zanardelli 5",
                },
                "agency": {"name": "Brescia Immobili"},
            }
        }
    }
    html = (
        "<html><body><script>window.__INITIAL_STATE__ = "
        + json.dumps(state)
        + ";</script></body></html>"
    )
    listings = parse_casa_html(html, default_url="https://www.casa.it/immobili/49887766/")
    assert len(listings) == 1
    item = listings[0]
    assert item.portal == "casa"
    assert item.portal_listing_id == "49887766"
    assert item.price_eur == 410000.0
    assert item.sqm == 115.0
    assert item.is_top_floor is True
    assert item.ape_class == "A1"
    assert item.provincia == "BS"
    assert item.comune == "Brescia"


# ---------------------------------------------------------------------------
# Deep-link builders + PortalRegistry fan-out tests
# ---------------------------------------------------------------------------


def test_all_deep_link_builders() -> None:
    q = SearchQuery(
        contract_type="rent",
        property_type="apartment",
        provincia="MB",
        comune="Monza",
        min_price=800,
        max_price=1400,
        min_sqm=60,
        min_rooms=2,
    )
    assert "subito.it" in build_subito_search_url(q)
    assert "immobiliare.it/affitto-case/monza/" in build_immobiliare_search_url(q)
    assert "idealista.it/affitto-case/monza-monza-e-della-brianza/" in build_idealista_search_url(q)
    assert "casa.it/affitto/appartamenti/monza/" in build_casa_search_url(q)


@respx.mock
async def test_portal_registry_fanout_and_location_resolver(
    test_settings: Settings, db: Database
) -> None:
    respx.get("https://hades.subito.it/v1/search/items").mock(
        return_value=httpx.Response(200, json={"count_all": 1, "ads": [_make_subito_ad()]})
    )
    respx.get("https://hades.subito.it/v1/geo/regions/4/cities/8/towns").mock(
        return_value=httpx.Response(
            200,
            json={"towns": [{"key": "015146", "value": "Milano", "istat": "015146", "has_zone": True}]},
        )
    )
    respx.get("https://www.immobiliare.it/api-next/geography/autocomplete/").mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "id": "8042",
                    "label": "Milano",
                    "type": 2,
                    "fkRegione": "lom",
                    "idProvincia": "MI",
                    "idComune": "8042",
                    "keyurl": "Milano",
                }
            ],
        )
    )

    async with HttpClient(settings=test_settings, db=db, host_rate_limits={}) as hc:
        registry = PortalRegistry(hc)
        res = await registry.search(SearchQuery(provincia="MI", comune="Milano"))
        loc = await registry.resolve_location(provincia="MI", comune="Milano", zone="Isola")

    assert len(res.listings) == 1
    assert res.portal_status["subito"].status == "live"
    assert res.portal_status["immobiliare"].status == "deep_link_only"
    assert res.portal_status["idealista"].status == "deep_link_only"
    assert res.portal_status["casa"].status == "deep_link_only"
    assert loc["provincia"]["sigla"] == "MI"
    assert loc["subito"]["istat_code"] == "015146"
    assert loc["subito"]["zone_key"] == "015146-2"
    assert set(loc["search_urls"].keys()) == {"subito", "immobiliare", "idealista", "casa"}


# ---------------------------------------------------------------------------
# Hardened Importer & Security Tests (AC-9)
# ---------------------------------------------------------------------------


def test_parse_portal_url_offline_and_rejects_arbitrary_urls() -> None:
    s = parse_portal_url("https://www.subito.it/appartamenti/trilocale-milano-673002245.htm")
    assert s.portal == "subito"
    assert s.portal_listing_id == "673002245"

    im = parse_portal_url("https://www.immobiliare.it/annunci/115987654/")
    assert im.portal == "immobiliare"
    assert im.portal_listing_id == "115987654"

    id_ = parse_portal_url("https://www.idealista.it/immobile/29104567/")
    assert id_.portal == "idealista"
    assert id_.portal_listing_id == "29104567"

    ca = parse_portal_url("https://www.casa.it/immobili/49887766/")
    assert ca.portal == "casa"
    assert ca.portal_listing_id == "49887766"

    for bad in [
        "http://169.254.169.254/latest/meta-data/",
        "http://localhost:8080/admin",
        "file:///etc/passwd",
        "https://evil.example.com/annunci/123/",
        "https://subito.it.evil.com/appartamenti/x-123.htm",
    ]:
        with pytest.raises(ImportSecurityError):
            parse_portal_url(bad)


async def test_fetch_allowlisted_subito_urn_blocks_arbitrary_urls(
    test_settings: Settings, db: Database
) -> None:
    async with HttpClient(settings=test_settings, db=db, host_rate_limits={}) as hc:
        subito = SubitoAdapter(hc)
        for bad_target in [
            "http://169.254.169.254/latest/meta-data/",
            "https://www.immobiliare.it/annunci/115987654/",
            "https://www.idealista.it/immobile/29104567/",
            "https://evil.example.com/foo",
        ]:
            with pytest.raises(ImportSecurityError):
                await fetch_allowlisted_subito_urn(bad_target, subito)


def test_import_from_file_requires_configured_import_dir(tmp_path: Path) -> None:
    f = tmp_path / "sample.json"
    f.write_text('{"ads": []}', encoding="utf-8")
    settings = Settings(db_path=tmp_path / "db.sqlite", import_dir=None)
    with pytest.raises(ImportSecurityError, match="CASE_LOMBARDIA_IMPORT_DIR"):
        import_from_file(f, settings=settings)


def test_import_from_file_rejects_path_traversal(test_settings: Settings, tmp_path: Path) -> None:
    secret_file = tmp_path / "secret.json"
    secret_file.write_text('{"secret_token": "DO_NOT_LEAK_123"}', encoding="utf-8")

    with pytest.raises(ImportSecurityError) as exc_info:
        import_from_file("../secret.json", settings=test_settings)
    assert "DO_NOT_LEAK_123" not in str(exc_info.value)

    with pytest.raises(ImportSecurityError):
        import_from_file(secret_file, settings=test_settings)


def test_import_from_file_rejects_symlink_escape(test_settings: Settings, tmp_path: Path) -> None:
    assert test_settings.import_dir is not None
    outside = tmp_path / "outside_secret.json"
    outside.write_text('{"secret": "OUTSIDE_LEAK_999"}', encoding="utf-8")
    symlink_path = test_settings.import_dir / "escape.json"
    symlink_path.symlink_to(outside)

    with pytest.raises(ImportSecurityError) as exc_info:
        import_from_file("escape.json", settings=test_settings)
    assert "OUTSIDE_LEAK_999" not in str(exc_info.value)


def test_import_from_file_rejects_non_regular_files(test_settings: Settings) -> None:
    assert test_settings.import_dir is not None
    # Directory named with .json extension
    dir_as_json = test_settings.import_dir / "subdir.json"
    dir_as_json.mkdir()
    with pytest.raises(ImportSecurityError):
        import_from_file("subdir.json", settings=test_settings)

    # Named pipe (FIFO) with .json extension — must be rejected without hanging!
    fifo_path = test_settings.import_dir / "pipe.json"
    os.mkfifo(fifo_path)
    with pytest.raises(ImportSecurityError):
        import_from_file("pipe.json", settings=test_settings)


def test_import_from_file_rejects_disallowed_extensions(test_settings: Settings) -> None:
    assert test_settings.import_dir is not None
    for name in ("notes.txt", "script.py", "archive.zip", "dump.csv"):
        p = test_settings.import_dir / name
        p.write_text("SECRET_SHOULD_NOT_ECHO", encoding="utf-8")
        with pytest.raises(ImportSecurityError) as exc_info:
            import_from_file(name, settings=test_settings)
        assert "SECRET_SHOULD_NOT_ECHO" not in str(exc_info.value)


def test_import_from_file_rejects_oversized_payload_before_read(test_settings: Settings) -> None:
    assert test_settings.import_dir is not None
    huge = test_settings.import_dir / "huge.json"
    # Create sparse file > 15 MiB so test is instantaneous and proves pre-read stat size check
    with huge.open("wb") as fh:
        fh.seek(MAX_IMPORT_BYTES + 1024)
        fh.write(b"\0")

    with pytest.raises(ImportSecurityError, match="15"):
        import_from_file("huge.json", settings=test_settings)


def test_import_never_echoes_raw_file_content_on_parse_error(test_settings: Settings) -> None:
    assert test_settings.import_dir is not None
    bad_json = test_settings.import_dir / "corrupt.json"
    sentinel = "SUPER_PRIVATE_API_CREDENTIAL_XYZ789"
    bad_json.write_text(f"{{not valid json: {sentinel}", encoding="utf-8")

    with pytest.raises(ImportParseError) as exc_info:
        import_from_file("corrupt.json", settings=test_settings)
    assert sentinel not in str(exc_info.value)


def test_import_valid_json_html_and_manual_listing(test_settings: Settings) -> None:
    assert test_settings.import_dir is not None
    subito_file = test_settings.import_dir / "subito_export.json"
    subito_file.write_text(json.dumps({"ads": [_make_subito_ad()]}), encoding="utf-8")

    imported = import_from_file("subito_export.json", settings=test_settings)
    assert len(imported) == 1
    assert imported[0].portal == "subito"

    manual = import_manual_listing(
        {
            "title": "Trilocale Via Torino",
            "price_eur": 350000,
            "sqm": 85,
            "rooms": 3,
            "floor_raw": "Ultimo piano",
            "ape_class": "b",
            "provincia": "Milano",
            "comune": "Milano",
        }
    )
    assert manual.portal == "manual"
    assert manual.provincia == "MI"
    assert manual.is_top_floor is True
    assert manual.ape_class == "B"
    assert manual.portal_listing_id.startswith("manual-")


def test_apify_client_requires_token(test_settings: Settings, db: Database) -> None:
    import asyncio

    hc = HttpClient(settings=test_settings, db=db, host_rate_limits={})
    client = ApifyActorClient(hc)
    with pytest.raises(ValueError, match="APIFY_TOKEN"):
        asyncio.run(client.run_actor("some~actor", {"maxItems": 5}))


def test_import_from_html_and_json_autodetect_all_4_portals() -> None:
    # 1. Subito JSON auto-detect
    subito_listings = import_from_json(json.dumps({"ads": [_make_subito_ad()]}))
    assert len(subito_listings) == 1
    assert subito_listings[0].portal == "subito"

    # 2. Idealista v3.5 JSON auto-detect
    idealista_listings = import_from_json(
        {
            "elementList": [
                {
                    "propertyCode": "88112233",
                    "url": "https://www.idealista.it/immobile/88112233/",
                    "price": 270000,
                    "size": 75,
                    "rooms": 3,
                    "municipality": "Como",
                    "province": "CO",
                }
            ]
        }
    )
    assert len(idealista_listings) == 1
    assert idealista_listings[0].portal == "idealista"
    assert idealista_listings[0].provincia == "CO"

    # 3. Immobiliare HTML auto-detect (__NEXT_DATA__ search list)
    imm_html = (
        '<html><script id="__NEXT_DATA__" type="application/json">'
        + json.dumps(
            {
                "props": {
                    "pageProps": {
                        "searchList": {
                            "results": [
                                {
                                    "realEstate": {
                                        "id": 99001122,
                                        "title": "Trilocale Pavia Centro",
                                        "price": {"value": 195000},
                                        "properties": [
                                            {
                                                "surface": "82 m²",
                                                "rooms": "3",
                                                "location": {"city": "Pavia", "province": "PV"},
                                            }
                                        ],
                                    }
                                }
                            ]
                        }
                    }
                }
            }
        )
        + "</script></html>"
    )
    imm_listings = import_from_html(imm_html)
    assert len(imm_listings) == 1
    assert imm_listings[0].portal == "immobiliare"
    assert imm_listings[0].provincia == "PV"

    # 4. Casa HTML auto-detect (window.__INITIAL_STATE__ SRP list)
    casa_html = (
        "<html><script>window.__INITIAL_STATE__ = "
        + json.dumps(
            {
                "srp": {
                    "list": [
                        {
                            "id": "77005544",
                            "title": "Bilocale Lecco Lago",
                            "price": 215000,
                            "mq": 64,
                            "rooms": 2,
                            "geo": {"town": "Lecco", "province": "LC"},
                        }
                    ]
                }
            }
        )
        + ";</script></html>"
    )
    casa_listings = import_from_html(casa_html)
    assert len(casa_listings) == 1
    assert casa_listings[0].portal == "casa"
    assert casa_listings[0].provincia == "LC"

    # Oversized raw HTML / JSON string rejected
    with pytest.raises(ImportSecurityError):
        import_from_html("x" * (MAX_IMPORT_BYTES + 10))
    with pytest.raises(ImportSecurityError):
        import_from_json("{" + (" " * MAX_IMPORT_BYTES) + "}")


@respx.mock
async def test_fetch_allowlisted_subito_urn_succeeds(
    test_settings: Settings, db: Database
) -> None:
    urn = "id:ad:613506508:list:673002245"
    respx.get("https://hades.subito.it/v1/search/items").mock(
        return_value=httpx.Response(200, json={"count_all": 1, "ads": [_make_subito_ad()]})
    )
    async with HttpClient(settings=test_settings, db=db, host_rate_limits={}) as hc:
        subito = SubitoAdapter(hc)
        listing = await fetch_allowlisted_subito_urn(urn, subito)
    assert listing is not None
    assert listing.portal_listing_id == urn


@respx.mock
async def test_immobiliare_and_idealista_apify_paths(tmp_db_path: Path, db: Database) -> None:
    settings = Settings(
        db_path=tmp_db_path,
        apify_token="apify_tok_xyz",
        apify_max_charge_usd=0.40,
    )
    respx.post(
        f"https://api.apify.com/v2/actors/{settings.immobiliare_apify_actor}/run-sync-get-dataset-items"
    ).mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "id": "12345678",
                    "url": "https://www.immobiliare.it/annunci/12345678/",
                    "title": "Bilocale Varese",
                    "price": 165000,
                    "sqm": 62,
                    "city": "Varese",
                    "province": "VA",
                }
            ],
        )
    )
    respx.post(
        f"https://api.apify.com/v2/actors/{settings.idealista_apify_actor}/run-sync-get-dataset-items"
    ).mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "propertyCode": "87654321",
                    "url": "https://www.idealista.it/immobile/87654321/",
                    "price": 230000,
                    "size": 78,
                    "municipality": "Mantova",
                    "province": "MN",
                }
            ],
        )
    )
    async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
        imm_out = await ImmobiliareAdapter(hc).search(SearchQuery(provincia="VA"))
        id_out = await IdealistaAdapter(hc).search(SearchQuery(provincia="MN"))

    assert imm_out.status.status == "live"
    assert imm_out.status.backend == "apify"
    assert len(imm_out.listings) == 1
    assert imm_out.listings[0].provincia == "VA"
    assert id_out.status.status == "live"
    assert id_out.status.backend == "apify"
    assert len(id_out.listings) == 1
    assert id_out.listings[0].provincia == "MN"


# ---------------------------------------------------------------------------
# Phase 5 CR-1 & CR-8 regression tests
# ---------------------------------------------------------------------------


def test_parse_coord_3_decimal_strings_across_all_portals() -> None:
    """CR-1: 3-decimal coordinate strings ('45.464', '9.190') must NOT be mangled as thousands."""
    from case_lombardia_mcp.portals.base import parse_coord
    from case_lombardia_mcp.portals.casa import parse_casa_json
    from case_lombardia_mcp.portals.idealista import parse_idealista_element, parse_idealista_json
    from case_lombardia_mcp.portals.immobiliare import parse_immobiliare_json

    assert parse_coord("45.464", is_lat=True) == pytest.approx(45.464)
    assert parse_coord("9.190", is_lat=False) == pytest.approx(9.19)
    assert parse_coord("45,464", is_lat=True) == pytest.approx(45.464)
    assert parse_coord("9,190", is_lat=False) == pytest.approx(9.19)
    assert parse_coord("95.0", is_lat=True) is None
    assert parse_coord("-185.0", is_lat=False) is None
    assert parse_coord(True, is_lat=True) is None

    # Subito
    ad = _make_subito_ad()
    ad["geo"]["map"]["latitude"] = "45.464"
    ad["geo"]["map"]["longitude"] = "9.190"
    sub_l = parse_subito_ad(ad)
    assert sub_l.lat == pytest.approx(45.464)
    assert sub_l.lon == pytest.approx(9.19)

    # Immobiliare
    imm_l = parse_immobiliare_json(
        {
            "id": 7001,
            "title": "Test",
            "properties": [{"location": {"latitude": "45.464", "longitude": "9.190"}}],
        }
    )[0]
    assert imm_l.lat == pytest.approx(45.464)
    assert imm_l.lon == pytest.approx(9.19)

    # Idealista element & JSON-LD
    id_el = parse_idealista_element(
        {"propertyCode": "7002", "latitude": "45.464", "longitude": "9.190"}
    )
    assert id_el is not None
    assert id_el.lat == pytest.approx(45.464)
    assert id_el.lon == pytest.approx(9.19)

    id_ld = parse_idealista_json(
        {
            "@type": "Apartment",
            "url": "https://www.idealista.it/immobile/7003/",
            "geo": {"latitude": "45.464", "longitude": "9.190"},
        }
    )[0]
    assert id_ld.lat == pytest.approx(45.464)
    assert id_ld.lon == pytest.approx(9.19)

    # Casa
    casa_l = parse_casa_json({"id": "7004", "lat": "45.464", "lon": "9.190"})[0]
    assert casa_l.lat == pytest.approx(45.464)
    assert casa_l.lon == pytest.approx(9.19)

    # Apify base normalizer
    apify_l = ApifyActorClient.normalize_item(
        {"id": "7005", "latitude": "45.464", "longitude": "9.190"}, "immobiliare"
    )
    assert apify_l is not None
    assert apify_l.lat == pytest.approx(45.464)
    assert apify_l.lon == pytest.approx(9.19)

    # Manual importer
    man_l = import_manual_listing({"title": "Manual", "lat": "45.464", "lon": "9.190"})
    assert man_l.lat == pytest.approx(45.464)
    assert man_l.lon == pytest.approx(9.19)


@respx.mock
async def test_subito_comune_without_provincia_resolves_geo(
    test_settings: Settings, db: Database
) -> None:
    """CR-8: Subito search with comune='Monza' (or non-capoluogo) without provincia narrows geo properly."""
    captured_params: list[dict[str, str]] = []

    respx.get("https://hades.subito.it/v1/geo/regions/4/cities/9/towns").mock(
        return_value=httpx.Response(
            200,
            json={"towns": [{"key": "108033", "value": "Monza", "istat": "108033"}]},
        )
    )
    respx.get("https://hades.subito.it/v1/geo/regions/4/cities/8/towns").mock(
        return_value=httpx.Response(
            200,
            json={
                "towns": [
                    {"key": "015209", "value": "Sesto San Giovanni", "istat": "015209"},
                ]
            },
        )
    )

    def _search_handler(request: httpx.Request) -> httpx.Response:
        captured_params.append(dict(request.url.params))
        return httpx.Response(200, json={"count_all": 0, "ads": []})

    respx.get("https://hades.subito.it/v1/search/items").mock(side_effect=_search_handler)

    async with HttpClient(settings=test_settings, db=db, host_rate_limits={}) as hc:
        adapter = SubitoAdapter(hc)
        await adapter.search(SearchQuery(comune="Monza"))
        await adapter.search(SearchQuery(comune="Sesto San Giovanni"))

    assert captured_params[0]["ci"] == "9"
    assert captured_params[0]["to"] == "108033"
    assert captured_params[1]["ci"] == "8"
    assert captured_params[1]["to"] == "015209"


@respx.mock
async def test_fetch_allowlisted_subito_urn_rejects_web_urls_accepts_full_urn(
    test_settings: Settings, db: Database
) -> None:
    """CR-8: fetch_allowlisted_subito_urn rejects web URLs with ImportParseError and accepts full URNs."""
    full_urn = "id:ad:613506508:list:673002245"
    respx.get("https://hades.subito.it/v1/search/items").mock(
        return_value=httpx.Response(200, json={"count_all": 1, "ads": [_make_subito_ad()]})
    )
    async with HttpClient(settings=test_settings, db=db, host_rate_limits={}) as hc:
        subito = SubitoAdapter(hc)
        # Web URL only contains list_id -> must raise clear ImportParseError without hitting Hades
        with pytest.raises(ImportParseError, match="list_id"):
            await fetch_allowlisted_subito_urn(
                "https://www.subito.it/appartamenti/trilocale-milano-673002245.htm",
                subito,
            )
        # Partial URN missing :list:<list_id> -> must also raise ImportParseError
        with pytest.raises(ImportParseError, match="id:ad:"):
            await fetch_allowlisted_subito_urn("id:ad:673002245", subito)
        # Full URN succeeds
        listing = await fetch_allowlisted_subito_urn(full_urn, subito)
        assert listing is not None
        assert listing.portal_listing_id == full_urn


@respx.mock
async def test_crr2_comune_lookup_beats_province_substring_and_backfills_registry(
    test_settings: Settings, db: Database
) -> None:
    """CR-R2: exact municipality lookup runs before resolve_province, and PortalRegistry backfills provincia."""
    captured_params: list[dict[str, str]] = []

    respx.get("https://hades.subito.it/v1/geo/regions/4/cities/3/towns").mock(
        return_value=httpx.Response(
            200,
            json={"towns": [{"key": "013007", "value": "Alzate Brianza", "istat": "013007"}]},
        )
    )
    respx.get("https://hades.subito.it/v1/geo/regions/4/cities/7/towns").mock(
        return_value=httpx.Response(
            200,
            json={"towns": [{"key": "020036", "value": "Monzambano", "istat": "020036"}]},
        )
    )
    # Simulate Hades towns outage for MB (ci=9) to verify Monza still gets fallback ISTAT 108033
    respx.get("https://hades.subito.it/v1/geo/regions/4/cities/9/towns").mock(
        return_value=httpx.Response(503, text="Service Unavailable")
    )
    respx.get("https://hades.subito.it/v1/geo/regions/4/cities/8/towns").mock(
        return_value=httpx.Response(
            200,
            json={
                "towns": [
                    {"key": "015209", "value": "Sesto San Giovanni", "istat": "015209"},
                ]
            },
        )
    )
    respx.get("https://www.immobiliare.it/api-next/geography/autocomplete/").mock(
        return_value=httpx.Response(200, json=[])
    )

    def _search_handler(request: httpx.Request) -> httpx.Response:
        captured_params.append(dict(request.url.params))
        return httpx.Response(200, json={"count_all": 0, "ads": []})

    respx.get("https://hades.subito.it/v1/search/items").mock(side_effect=_search_handler)

    async with HttpClient(settings=test_settings, db=db, host_rate_limits={}) as hc:
        adapter = SubitoAdapter(hc)
        registry = PortalRegistry(hc)

        # Alzate Brianza -> CO (ci=3), NOT MB!
        alzate = await adapter.resolve_location(comune="Alzate Brianza")
        assert alzate["provincia"] == "CO"
        assert alzate["ci"] == 3
        assert alzate["istat_code"] == "013007"

        # Monzambano -> MN (ci=7), NOT MB!
        monzambano = await adapter.resolve_location(comune="Monzambano")
        assert monzambano["provincia"] == "MN"
        assert monzambano["ci"] == 7
        assert monzambano["istat_code"] == "020036"

        # Monza with Hades towns 503 -> still gets MB (ci=9) and fallback ISTAT 108033!
        monza = await adapter.resolve_location(comune="Monza")
        assert monza["provincia"] == "MB"
        assert monza["ci"] == 9
        assert monza["istat_code"] == "108033"

        # _resolve_query_geo via search() also resolves Alzate Brianza (CO) & Monzambano (MN)
        await adapter.search(SearchQuery(comune="Alzate Brianza"))
        await adapter.search(SearchQuery(comune="Monzambano"))
        assert captured_params[0]["ci"] == "3"
        assert captured_params[0]["to"] == "013007"
        assert captured_params[1]["ci"] == "7"
        assert captured_params[1]["to"] == "020036"

        # PortalRegistry.resolve_location(comune="Sesto San Giovanni") backfills provincia="MI"
        sesto = await registry.resolve_location(comune="Sesto San Giovanni")
        assert sesto["provincia"] is not None
        assert sesto["provincia"]["sigla"] == "MI"
        assert sesto["subito"]["istat_code"] == "015209"
        assert "sesto-san-giovanni-milano" in sesto["search_urls"]["idealista"]

        # PortalRegistry.resolve_location(comune="Alzate Brianza") -> CO, NOT MB
        alzate_reg = await registry.resolve_location(comune="Alzate Brianza")
        assert alzate_reg["provincia"] is not None
        assert alzate_reg["provincia"]["sigla"] == "CO"
        assert "alzate-brianza-como" in alzate_reg["search_urls"]["idealista"]


# ---------------------------------------------------------------------------
# Deep Audit Wave 2 regression tests (PI-4..PI-22, DRIFT-13/14)
# ---------------------------------------------------------------------------


def test_pi4_falsy_zero_and_false_preserved_casa_and_immobiliare() -> None:
    from case_lombardia_mcp.portals.casa import parse_casa_json
    from case_lombardia_mcp.portals.immobiliare import parse_immobiliare_json

    casa_items = parse_casa_json(
        {
            "id": "9001",
            "title": "Bilocale piano terra",
            "price": 180000,
            "floor": 0,
            "condoFees": 0,
            "elevator": False,
            "balcony": False,
            "terrace": False,
            "garden": False,
            "parking": False,
            "airConditioning": False,
            "furnished": False,
            "features": {"floor": 3, "elevator": True, "furnished": True, "condoFees": 150},
        }
    )
    assert len(casa_items) == 1
    c = casa_items[0]
    assert c.floor_num == 0.0
    assert c.condo_fees_monthly == 0.0
    assert c.has_elevator is False
    assert c.has_balcony is False
    assert c.has_terrace is False
    assert c.has_garden is False
    assert c.has_parking is False
    assert c.has_ac is False
    assert c.is_furnished is False

    imm_items = parse_immobiliare_json(
        {
            "id": 9002,
            "title": "Trilocale piano terra",
            "price": {"value": None, "formattedValue": "€ 285.000"},
            "properties": [
                {
                    "surface": "80 m²",
                    "floor": {"value": 0, "abbreviation": "T"},
                    "costs": {"condominiumExpenses": 0},
                    "condominiumExpenses": 200,
                    "elevator": False,
                    "balcony": False,
                    "terrace": False,
                    "garden": False,
                    "ga4Garage": False,
                    "garage": True,
                    "airConditioning": False,
                    "furniture": False,
                    "furnished": True,
                }
            ],
        }
    )
    assert len(imm_items) == 1
    im = imm_items[0]
    assert im.price_eur == 285000.0
    assert im.floor_num == 0.0
    assert im.condo_fees_monthly == 0.0
    assert im.has_elevator is False
    assert im.has_balcony is False
    assert im.has_terrace is False
    assert im.has_garden is False
    assert im.has_parking is False
    assert im.has_ac is False
    assert im.is_furnished is False


def test_pi5_pi22_parse_bool_flag_subito_enums_terrace_and_empty_id() -> None:
    from case_lombardia_mcp.portals.base import parse_bool_flag
    from case_lombardia_mcp.portals.subito import parse_subito_json

    for unknown in ({}, [], "Non indicato", "Non specificato", "n/d", "N/A", "-", "nd", "2", "foobar"):
        assert parse_bool_flag(unknown) is None, f"Expected None for {unknown!r}"
    for falsy in ("Non presente", "Assente", "Nessuna", "Nessuno", "Vuoto", "No", "Senza", "0", False):
        assert parse_bool_flag(falsy) is False, f"Expected False for {falsy!r}"
    for truthy in ("1", "Sì", "Si", "True", True, "Box privato"):
        assert parse_bool_flag(truthy) is True, f"Expected True for {truthy!r}"

    ad = _make_subito_ad()
    ad["features"] = [
        {"uri": "/elevator", "values": [{"key": "2", "value": "No"}]},
        {"uri": "/garden", "values": [{"key": "2", "value": "Non indicato"}]},
        {"uri": "/balcony", "values": [{"key": "2", "value": "Senza terrazzo"}]},
        {"uri": "/parking", "values": [{"key": "1", "value": "Box privato"}]},
    ]
    parsed = parse_subito_ad(ad)
    assert parsed is not None
    assert parsed.has_elevator is False
    assert parsed.has_garden is None
    assert parsed.has_balcony is False
    assert parsed.has_terrace is False
    assert parsed.has_parking is True

    # PI-22: reject Subito ad with missing urn and id
    assert parse_subito_ad({"subject": "No ID"}) is None
    assert parse_subito_json({"ads": [{"subject": "No ID"}]}) == []


def test_pi10_explicit_json_null_guards() -> None:
    from case_lombardia_mcp.portals.immobiliare import parse_immobiliare_json

    assert parse_immobiliare_json({"props": None}) == []
    assert parse_immobiliare_json({"props": {"pageProps": None}}) == []
    assert (
        parse_immobiliare_json(
            {"props": {"pageProps": {"dehydratedState": {"queries": [{"state": None}]}}}}
        )
        == []
    )
    items = parse_immobiliare_json(
        {"id": 12345, "title": "Test", "properties": [{"multimedia": {"photos": 42}}]}
    )
    assert len(items) == 1
    assert items[0].photos == []
    assert (
        import_from_html(
            '<html><script id="__NEXT_DATA__">{"props": null}</script></html>',
            portal="subito",
        )
        == []
    )


async def test_pi13_apify_rejects_nan_max_charge_usd(tmp_db_path: Path, db: Database) -> None:
    settings = Settings(db_path=tmp_db_path, apify_token="tok_valid", apify_max_charge_usd=0.5)
    async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
        client = ApifyActorClient(hc)
        with pytest.raises(ValueError, match="finite"):
            await client.run_actor("some~actor", {"maxItems": 1}, max_charge_usd=float("nan"))


def test_pi14_normalize_property_type_and_schema_org() -> None:
    from case_lombardia_mcp.portals.base import normalize_property_type
    from case_lombardia_mcp.portals.idealista import parse_idealista_json

    assert normalize_property_type("Trilocale con box auto") == "apartment"
    assert normalize_property_type("Bilocale con 2 camere in zona Villapizzone") == "apartment"
    assert normalize_property_type("Villa singola con box doppio") == "villa"
    assert normalize_property_type("Box auto singolo") == "garage"
    for generic in ("RealEstateListing", "Product", "Offer", "Place"):
        assert normalize_property_type(generic) == "apartment"

    ld_items = parse_idealista_json(
        {
            "@type": "RealEstateListing",
            "name": "Immobile luminoso a Milano",
            "url": "https://www.idealista.it/immobile/777123/",
            "address": {"addressLocality": "Milano", "addressRegion": "Lombardia"},
        }
    )
    assert len(ld_items) == 1
    assert ld_items[0].property_type == "apartment"
    assert ld_items[0].provincia == "MI"


@respx.mock
async def test_pi15_subito_milano_zone_gating_accents_and_url_builder(
    test_settings: Settings, db: Database
) -> None:
    respx.get("https://hades.subito.it/v1/geo/regions/4/cities/8/towns").mock(
        return_value=httpx.Response(
            200,
            json={
                "towns": [
                    {"key": "015146", "value": "Milano", "istat": "015146"},
                    {"key": "015209", "value": "Sesto San Giovanni", "istat": "015209"},
                ]
            },
        )
    )
    async with HttpClient(settings=test_settings, db=db, host_rate_limits={}) as hc:
        adapter = SubitoAdapter(hc)
        sesto = await adapter.resolve_location(
            provincia="MI", comune="Sesto San Giovanni", zone="Centro"
        )
        assert sesto["istat_code"] == "015209"
        assert sesto["zone_key"] is None

        citta_studi = await adapter.resolve_location(
            provincia="MI", comune="Milano", zone="Citta Studi"
        )
        assert citta_studi["istat_code"] == "015146"
        assert citta_studi["zone_key"] == "015146-5"

    url = build_subito_search_url(SearchQuery(comune="Sesto San Giovanni"))
    assert "/milano/sesto-san-giovanni/" in url


@respx.mock
async def test_pi16_idealista_v35_apify_fallback_filters_center_and_ld(
    tmp_db_path: Path, db: Database
) -> None:
    settings = Settings(
        db_path=tmp_db_path,
        idealista_api_key="k",
        idealista_api_secret="s",
        apify_token="apify_tok_fallback",
    )
    respx.post("https://api.idealista.com/oauth/token").mock(
        return_value=httpx.Response(200, json={"access_token": "tok", "expires_in": 3600})
    )
    respx.post("https://api.idealista.com/3.5/it/search").mock(
        return_value=httpx.Response(429, json={"error": "rate_limit"})
    )
    respx.post(
        f"https://api.apify.com/v2/actors/{settings.idealista_apify_actor}/run-sync-get-dataset-items"
    ).mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "propertyCode": "555111",
                    "url": "https://www.idealista.it/immobile/555111/",
                    "price": 300000,
                    "size": 90,
                    "rooms": 3,
                    "municipality": "Treviglio",
                    "province": "BG",
                },
                {
                    "propertyCode": "555222",
                    "url": "https://www.idealista.it/immobile/555222/",
                    "price": 300000,
                    "size": 90,
                    "rooms": 5,  # Exceeds max_rooms=4 -> filtered out!
                    "municipality": "Treviglio",
                    "province": "BG",
                },
            ],
        )
    )

    async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
        adapter = IdealistaAdapter(hc)
        # _build_v35_form must NOT send exact-match bedrooms for Italian min_rooms
        form = adapter._build_v35_form(SearchQuery(comune="Treviglio", min_rooms=3, max_rooms=4))
        assert "bedrooms" not in form
        # _resolve_center_with_fallback resolves Treviglio -> BG capoluogo, not MI
        lat, lon, center_warn = adapter._resolve_center_with_fallback(
            SearchQuery(comune="Treviglio")
        )
        assert center_warn is not None
        assert lat == pytest.approx(45.6947, abs=0.01)
        assert lon == pytest.approx(9.66871, abs=0.01)
        assert "treviglio-bergamo" in build_idealista_search_url(SearchQuery(comune="Treviglio"))

        # v3.5 429 falls back to Apify with warning and enforces max_rooms=4
        out = await adapter.search(SearchQuery(comune="Treviglio", min_rooms=3, max_rooms=4))

    assert out.status.status == "live"
    assert out.status.backend == "apify"
    assert len(out.listings) == 1
    assert out.listings[0].portal_listing_id == "555111"
    assert any("429" in w or "Official API" in w for w in out.warnings)


@respx.mock
async def test_pi17_registry_human_zone_and_cancelled_error(
    test_settings: Settings, db: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    respx.get("https://hades.subito.it/v1/geo/regions/4/cities/8/towns").mock(
        return_value=httpx.Response(
            200, json={"towns": [{"key": "015146", "value": "Milano", "istat": "015146"}]}
        )
    )
    respx.get("https://www.immobiliare.it/api-next/geography/autocomplete/").mock(
        return_value=httpx.Response(200, json=[])
    )
    async with HttpClient(settings=test_settings, db=db, host_rate_limits={}) as hc:
        registry = PortalRegistry(hc)
        loc = await registry.resolve_location(provincia="MI", comune="Milano", zone="Isola")
        assert "/milano/isola/" in loc["search_urls"]["immobiliare"]

        async def _raise_cancel(_q: SearchQuery) -> Any:
            raise asyncio.CancelledError()

        monkeypatch.setattr(registry.subito, "search", _raise_cancel)
        with pytest.raises(asyncio.CancelledError):
            await registry.search(SearchQuery(portals=["subito"], provincia="MI"))


def test_pi18_importer_bom_full_html_subito_next_and_apify_items(test_settings: Settings) -> None:
    assert test_settings.import_dir is not None
    # UTF-8 BOM file import
    bom_file = test_settings.import_dir / "bom.json"
    bom_file.write_bytes(b"\xef\xbb\xbf" + json.dumps({"ads": [_make_subito_ad()]}).encode("utf-8"))
    bom_res = import_from_file("bom.json", settings=test_settings)
    assert len(bom_res) == 1
    assert bom_res[0].portal == "subito"

    # Subito Next.js page with >100 KiB padding AND "realestate" substring
    padding = "<!-- " + ("x" * 110_000) + " -->"
    subito_next_html = (
        f"<html><head><title>Subito realestate</title>{padding}</head><body>"
        '<a href="https://www.subito.it/appartamenti/foo.htm">subito.it</a>'
        '<script id="__NEXT_DATA__" type="application/json">'
        + json.dumps({"props": {"pageProps": {"ad": _make_subito_ad()}}})
        + "</script></body></html>"
    )
    sub_res = import_from_html(subito_next_html)
    assert len(sub_res) == 1
    assert sub_res[0].portal == "subito"

    # Apify {"items": [...]} envelope
    apify_res = import_from_json(
        {
            "items": [
                {
                    "propertyCode": "66778899",
                    "url": "https://www.idealista.it/immobile/66778899/",
                    "price": 260000,
                    "size": 80,
                    "municipality": "Como",
                    "province": "CO",
                }
            ]
        }
    )
    assert len(apify_res) == 1
    assert apify_res[0].portal == "idealista"


def test_pi19_parse_italian_number_multi_comma_thousands() -> None:
    from case_lombardia_mcp.portals.base import parse_italian_number

    assert parse_italian_number("1,250,000") == 1250000.0
    assert parse_italian_number("1,250,000 €") == 1250000.0
    assert parse_italian_number("92,5 mq") == 92.5


@respx.mock
async def test_pi20_immobiliare_lombardia_filter(test_settings: Settings, db: Database) -> None:
    respx.get("https://www.immobiliare.it/api-next/geography/autocomplete/").mock(
        return_value=httpx.Response(
            200,
            json=[
                {"id": "1", "label": "Roma", "fkRegione": "", "idProvincia": "RM"},
                {"id": "2", "label": "Frosinone", "fkRegione": "laz", "idProvincia": ""},
                {"id": "3", "label": "Milano", "fkRegione": "", "idProvincia": "MI"},
                {"id": "4", "label": "Generico", "fkRegione": "", "idProvincia": ""},
            ],
        )
    )
    async with HttpClient(settings=test_settings, db=db, host_rate_limits={}) as hc:
        matches = await ImmobiliareAdapter(hc).resolve_location("test")
    labels = [m["label"] for m in matches]
    assert "Roma" not in labels
    assert "Frosinone" not in labels
    assert "Milano" in labels
    gen = next(m for m in matches if m["label"] == "Generico")
    assert gen["fkRegione"] is None


def test_pi22_casa_finditer_and_shared_json_ld() -> None:
    state = {
        "pdp": {
            "listing": {
                "id": "5001122",
                "title": "Bilocale Pavia",
                "price": 175000,
                "mq": 60,
                "geo": {"town": "Pavia", "province": "PV"},
            }
        }
    }
    html = (
        "<script>window.__INITIAL_STATE__ = window.__INITIAL_STATE__ || {};</script>"
        "<script>window.__INITIAL_STATE__ = " + json.dumps(state) + ";</script>"
    )
    items = parse_casa_html(html)
    assert len(items) == 1
    assert items[0].portal_listing_id == "5001122"

    ld = {
        "@context": "https://schema.org",
        "@type": "Apartment",
        "name": "Trilocale Bergamo",
        "url": "https://www.casa.it/immobili/889900/",
        "numberOfFullBathrooms": 2,
        "address": {"addressLocality": "Bergamo", "addressRegion": "Lombardia"},
        "offers": {"price": 240000},
        "image": ["https://img.casa.it/1.jpg"],
    }
    casa_ld_html = f'<html><script type="application/ld+json">{json.dumps(ld)}</script></html>'
    ld_items = parse_casa_html(casa_ld_html)
    assert len(ld_items) == 1
    assert ld_items[0].bathrooms == 2
    assert ld_items[0].provincia == "BG"
    assert ld_items[0].photos == ["https://img.casa.it/1.jpg"]


# ---------------------------------------------------------------------------
# Round 3 Audit Wave 2 regression tests (R3P-5..7, R3P-10..11, R3P-13, R3P-16, R3D-9)
# ---------------------------------------------------------------------------


def test_r3p5_normalize_contract_type_word_boundaries() -> None:
    from case_lombardia_mcp.portals.base import normalize_contract_type

    assert (
        normalize_contract_type(
            "https://www.casa.it/immobili/vendita-trilocale-lorenteggio-12345/"
        )
        == "sale"
    )
    assert (
        normalize_contract_type("https://www.casa.it/immobili/vendita-via-trento-99999/")
        == "sale"
    )
    assert (
        normalize_contract_type("https://www.immobiliare.it/annunci/lorenteggio-12345/")
        == "sale"
    )
    assert (
        normalize_contract_type("https://www.casa.it/affitto/appartamenti/trento/")
        == "rent"
    )
    assert normalize_contract_type("for-rent") == "rent"
    assert normalize_contract_type("locazione") == "rent"
    assert normalize_contract_type("vendita-rent-free-123") == "sale"


def test_r3p6_parse_italian_number_containers_non_price_negatives_and_portal_positivity() -> None:
    from case_lombardia_mcp.portals.base import parse_italian_number
    from case_lombardia_mcp.portals.casa import parse_casa_json
    from case_lombardia_mcp.portals.idealista import parse_idealista_element
    from case_lombardia_mcp.portals.immobiliare import parse_immobiliare_json

    assert parse_italian_number({"price": 100}) is None
    assert parse_italian_number([100]) is None
    assert parse_italian_number((100,)) is None
    assert parse_italian_number({100}) is None

    for non_price in (
        "Trattativa riservata",
        "Trattativa riservata - Rif. 1234",
        "Prezzo su richiesta",
        "Su richiesta",
        "Rif. 5678",
    ):
        assert parse_italian_number(non_price) is None, f"Expected None for {non_price!r}"

    assert parse_italian_number(-1) is None
    assert parse_italian_number("-1") is None
    assert parse_italian_number("-250.000 €") is None
    assert parse_italian_number("-1", allow_negative=True) == -1.0
    assert parse_italian_number("-250.000 €", allow_negative=True) == -250000.0
    assert parse_italian_number("Bilocale-250.000€") == 250000.0
    assert parse_italian_number(0) == 0.0

    # Portal parsers treat price <= 0 and sqm <= 0 as None (preserving condo_fees == 0)
    ad = _make_subito_ad(price="-1", size="0")
    sub_l = parse_subito_ad(ad)
    assert sub_l is not None
    assert sub_l.price_eur is None
    assert sub_l.sqm is None

    imm_l = parse_immobiliare_json(
        {
            "id": 9101,
            "title": "Test",
            "price": {"value": -1},
            "properties": [{"surface": "0 m²", "costs": {"condominiumExpenses": 0}}],
        }
    )[0]
    assert imm_l.price_eur is None
    assert imm_l.sqm is None
    assert imm_l.condo_fees_monthly == 0.0

    casa_l = parse_casa_json({"id": "9102", "price": 0, "mq": -5, "condoFees": 0})[0]
    assert casa_l.price_eur is None
    assert casa_l.sqm is None
    assert casa_l.condo_fees_monthly == 0.0

    id_l = parse_idealista_element({"propertyCode": "9103", "price": -1, "size": 0})
    assert id_l is not None
    assert id_l.price_eur is None
    assert id_l.sqm is None


def test_r3p7_parse_bool_flag_negations_anywhere() -> None:
    from case_lombardia_mcp.portals.base import parse_bool_flag

    for falsy in (
        "Ascensore non presente",
        "Box auto: no",
        "Aria condizionata assente",
        "Arredato: no",
        "0 posti auto",
        "Privo di ascensore",
        "Terrazzo mancante",
        "Nessun posto auto",
        "Giardino: senza",
    ):
        assert parse_bool_flag(falsy) is False, f"Expected False for {falsy!r}"

    assert parse_bool_flag("Box privato") is True
    assert parse_bool_flag("Ascensore presente") is True
    assert parse_bool_flag("Non indicato") is None


def test_r3p11_normalize_property_type_locali_casa_and_accessory_prefixes() -> None:
    from case_lombardia_mcp.portals.base import normalize_property_type

    assert normalize_property_type("Casa 3 locali con box") == "apartment"
    assert normalize_property_type("Soluzione 4 locali 2 camere") == "apartment"
    assert normalize_property_type("Casa con box doppio") == "apartment"
    assert normalize_property_type("Casa indipendente con box") == "villa"
    assert normalize_property_type("Ufficio con box auto") == "commercial"
    assert normalize_property_type("Immobile dotato di posto auto") != "garage"
    assert normalize_property_type("Immobile incluso garage") != "garage"
    assert normalize_property_type("Box auto singolo") == "garage"
    assert normalize_property_type("Stanza singola") == "room"


def test_r3p10_r3p16_importer_html_detection_subito_jsonld_and_manual_bools() -> None:
    # 1. Idealista HTML mentioning "immobiliare.it" in prose, with canonical + JSON-LD
    ld_idealista = {
        "@context": "https://schema.org",
        "@type": "Apartment",
        "name": "Trilocale Brera",
        "url": "https://www.idealista.it/immobile/44556677/",
        "offers": [{"@type": "Offer", "price": 510000}],
        "floorSize": {"@type": "QuantitativeValue", "value": 98},
        "address": {"addressLocality": "Milano", "addressRegion": "Lombardia"},
    }
    html_misleading = (
        '<html><head><link rel="canonical" href="https://www.idealista.it/immobile/44556677/">'
        f'<script type="application/ld+json">{json.dumps(ld_idealista)}</script></head>'
        "<body><p>Pubblicato anche su immobiliare.it e subito.it</p></body></html>"
    )
    items = import_from_html(html_misleading)
    assert len(items) == 1
    assert items[0].portal == "idealista"
    assert items[0].portal_listing_id == "44556677"
    assert items[0].price_eur == 510000.0
    assert items[0].sqm == 98.0

    # 2. Fallback across parsers if loose domain substring picks wrong portal
    html_casa_with_imm_text = (
        "<html><body><p>Confronta con immobiliare.it</p>"
        "<script>window.__INITIAL_STATE__ = "
        + json.dumps({"pdp": {"listing": {"id": "334455", "title": "Bilocale Como", "price": 220000}}})
        + ";</script></body></html>"
    )
    casa_items = import_from_html(html_casa_with_imm_text)
    assert len(casa_items) == 1
    assert casa_items[0].portal == "casa"
    assert casa_items[0].portal_listing_id == "334455"

    # 3. Subito HTML fallback preserves @graph JSON-LD structured fields (sqm, rooms, geo, offers list)
    subito_graph_ld = {
        "@context": "https://schema.org",
        "@graph": [
            {"@type": "WebSite", "name": "Subito"},
            {
                "@type": "Apartment",
                "name": "Trilocale ristrutturato Bergamo",
                "description": "Ampio trilocale con box.",
                "url": "https://www.subito.it/appartamenti/trilocale-bergamo-68123456.htm",
                "numberOfRooms": 3,
                "numberOfBathroomsTotal": 2,
                "floorSize": {"@type": "QuantitativeValue", "value": 95},
                "address": {
                    "streetAddress": "Via XX Settembre 12",
                    "addressLocality": "Bergamo",
                    "addressRegion": "Lombardia",
                },
                "geo": {"latitude": 45.6942, "longitude": 9.6701},
                "offers": [{"@type": "Offer", "price": 295000}],
            },
        ],
    }
    subito_ld_html = (
        '<html><head><link rel="canonical" href="https://www.subito.it/appartamenti/trilocale-bergamo-68123456.htm">'
        f'<script type="application/ld+json">{json.dumps(subito_graph_ld)}</script></head></html>'
    )
    sub_items = import_from_html(subito_ld_html)
    assert len(sub_items) == 1
    assert sub_items[0].portal == "subito"
    assert sub_items[0].portal_listing_id == "68123456"
    assert sub_items[0].price_eur == 295000.0
    assert sub_items[0].sqm == 95.0
    assert sub_items[0].rooms == 3
    assert sub_items[0].bathrooms == 2
    assert sub_items[0].provincia == "BG"
    assert sub_items[0].lat == pytest.approx(45.6942)

    # 4. import_manual_listing coerces string booleans cleanly via parse_bool_flag
    manual = import_manual_listing(
        {
            "title": "Bilocale test bools",
            "has_elevator": "false",
            "has_balcony": "no",
            "has_terrace": "si",
            "has_parking": "Box privato",
            "has_ac": "Aria condizionata assente",
            "is_furnished": "false",
            "is_top_floor": "false",
            "is_private_seller": "no",
        }
    )
    assert manual.has_elevator is False
    assert manual.has_balcony is False
    assert manual.has_terrace is True
    assert manual.has_parking is True
    assert manual.has_ac is False
    assert manual.is_furnished is False
    assert manual.is_top_floor is False
    assert manual.is_private_seller is False


@respx.mock
async def test_r3p13_idealista_center_warning_bathrooms_and_concurrent_401_dedup(
    tmp_db_path: Path, db: Database
) -> None:
    import asyncio

    settings = Settings(
        db_path=tmp_db_path,
        idealista_api_key="k_r3",
        idealista_api_secret="s_r3",
    )
    token_calls = 0
    captured_forms: list[str] = []

    def _token_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal token_calls
        token_calls += 1
        return httpx.Response(
            200,
            json={"access_token": f"tok_{token_calls}", "expires_in": 3600},
        )

    def _search_handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8")
        captured_forms.append(body)
        if request.headers["authorization"] == "Bearer tok_1":
            return httpx.Response(401, json={"error": "expired"})
        return httpx.Response(
            200,
            json={
                "total": 2,
                "elementList": [
                    {
                        "propertyCode": "701001",
                        "url": "https://www.idealista.it/immobile/701001/",
                        "price": 240000,
                        "size": 85,
                        "rooms": 3,
                        "bathrooms": 2,
                        "municipality": "Treviglio",
                        "province": "BG",
                    },
                    {
                        "propertyCode": "701002",
                        "url": "https://www.idealista.it/immobile/701002/",
                        "price": 250000,
                        "size": 90,
                        "rooms": 3,
                        "bathrooms": 2,
                        "municipality": "Bergamo",
                        "province": "BG",
                    },
                ],
            },
        )

    respx.post("https://api.idealista.com/oauth/token").mock(side_effect=_token_handler)
    respx.post("https://api.idealista.com/3.5/it/search").mock(side_effect=_search_handler)

    async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
        adapter = IdealistaAdapter(hc)
        # 1. Exact-match `bathrooms` MUST NOT be sent in v3.5 form
        form = adapter._build_v35_form(SearchQuery(comune="Treviglio", min_bathrooms=1))
        assert "bathrooms" not in form

        # 2. Pre-prime stale token and fire two concurrent searches that both hit 401 -> ONLY ONE refresh!
        await adapter._get_access_token()
        assert token_calls == 1
        q_a = SearchQuery(comune="Treviglio", min_bathrooms=1, max_price=300000)
        q_b = SearchQuery(comune="Treviglio", min_bathrooms=1, max_price=350000)
        out_a, out_b = await asyncio.gather(adapter.search(q_a), adapter.search(q_b))

    assert token_calls == 2  # Initial tok_1 + SINGLE refresh to tok_2 (not 3!)
    assert any("Treviglio" in w and "Bergamo" in w for w in out_a.warnings)
    # Only Treviglio listing kept (Bergamo listing filtered out), and 2-bathroom home passes min_bathrooms=1
    assert [x.portal_listing_id for x in out_a.listings] == ["701001"]
    assert [x.portal_listing_id for x in out_b.listings] == ["701001"]


def test_r3p16_r3d9_subito_key_fallback_immobiliare_dedup_and_dead_get_adapter() -> None:
    from case_lombardia_mcp.portals.immobiliare import parse_immobiliare_json

    # Subito empty/non-numeric key falls back to val while preserving 0
    ad = _make_subito_ad()
    ad["features"] = [
        {"uri": "/price", "values": [{"key": "", "value": "275.000 €"}]},
        {"uri": "/size", "values": [{"key": "n/a", "value": "88 mq"}]},
        {"uri": "/condo_fees", "values": [{"key": "0", "value": "€ 120"}]},
        {"uri": "/room", "values": [{"key": "", "value": "3 locali"}]},
        {"uri": "/bathrooms", "values": [{"key": "", "value": "2 bagni"}]},
    ]
    sub_l = parse_subito_ad(ad)
    assert sub_l is not None
    assert sub_l.price_eur == 275000.0
    assert sub_l.sqm == 88.0
    assert sub_l.condo_fees_monthly == 0.0
    assert sub_l.rooms == 3
    assert sub_l.bathrooms == 2

    # Immobiliare JSON deduplicates duplicate portal_listing_ids across results + dehydratedState
    dup_re = {
        "realEstate": {
            "id": 99887766,
            "title": "Trilocale duplicato",
            "price": {"value": 320000},
            "properties": [{"surface": "90 m²"}],
        }
    }
    imm_dedup = parse_immobiliare_json(
        {
            "props": {
                "pageProps": {
                    "results": [dup_re],
                    "dehydratedState": {"queries": [{"state": {"data": {"results": [dup_re]}}}]},
                }
            }
        }
    )
    assert len(imm_dedup) == 1
    assert imm_dedup[0].portal_listing_id == "99887766"

    # R3D-9: dead PortalRegistry.get_adapter removed
    assert not hasattr(PortalRegistry, "get_adapter")


@respx.mock
async def test_r3r1_idealista_pre_oauth_cache_hit_fresh_adapter(
    tmp_db_path: Path, db: Database
) -> None:
    settings = Settings(
        db_path=tmp_db_path,
        idealista_api_key="k_r3r1",
        idealista_api_secret="s_r3r1",
    )
    token_calls = 0
    search_calls = 0

    def _token_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal token_calls
        token_calls += 1
        return httpx.Response(200, json={"access_token": "tok_warm", "expires_in": 3600})

    def _search_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal search_calls
        search_calls += 1
        return httpx.Response(
            200,
            json={
                "total": 1,
                "elementList": [
                    {
                        "propertyCode": "8099001",
                        "url": "https://www.idealista.it/immobile/8099001/",
                        "price": 310000,
                        "size": 92,
                        "rooms": 3,
                        "bathrooms": 2,
                        "municipality": "Milano",
                        "province": "MI",
                    }
                ],
            },
        )

    respx.post("https://api.idealista.com/oauth/token").mock(side_effect=_token_handler)
    respx.post("https://api.idealista.com/3.5/it/search").mock(side_effect=_search_handler)

    q = SearchQuery(comune="Milano", provincia="MI", max_price=400000)
    async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
        # 1. Cold search warms SQLite api_cache (1 OAuth + 1 search request)
        warm_adapter = IdealistaAdapter(hc)
        out1 = await warm_adapter.search(q)
        assert len(out1.listings) == 1
        assert out1.listings[0].portal_listing_id == "8099001"
        assert token_calls == 1
        assert search_calls == 1

        # 2. Fresh IdealistaAdapter (no in-memory OAuth token) MUST hit SQLite api_cache
        # BEFORE requesting a token -> 0 additional OAuth calls and 0 additional search calls!
        fresh_adapter = IdealistaAdapter(hc)
        assert fresh_adapter._access_token is None
        out2 = await fresh_adapter.search(q)
        assert len(out2.listings) == 1
        assert out2.listings[0].portal_listing_id == "8099001"
        assert token_calls == 1
        assert search_calls == 1
        assert fresh_adapter._access_token is None


def test_r3r3_parse_bool_flag_colon_and_equals_zero() -> None:
    from case_lombardia_mcp.portals.base import parse_bool_flag

    for falsy in (
        "0 posti auto",
        "Posti auto: 0",
        "Box auto: 0",
        "Posto auto = 0",
        "Posti auto:0",
        "Box=0",
    ):
        assert parse_bool_flag(falsy) is False, f"Expected False for {falsy!r}"

    for truthy in (
        "Posti auto: 1",
        "Box auto: 2",
        "Posto auto = 1",
        "Box auto: 10",
    ):
        assert parse_bool_flag(truthy) is True, f"Expected True for {truthy!r}"


# =============================================================================
# Round 4 Hardening Regression Tests (R4P-2..R4P-5, R4P-12..R4P-14, R4D-13)
# =============================================================================


def test_r4p2_parse_bool_flag_italian_qualifiers_and_subito_balcony_terrace() -> None:
    from case_lombardia_mcp.portals.base import parse_bool_flag

    for truthy in (
        "Ascensore senza barriere architettoniche",
        "Posto auto non assegnato",
        "Posto auto non esclusivo",
        "Giardino non privato",
        "Sì, non a norma",
        "Sì, posto auto non assegnato",
        "Yes, shared garden",
    ):
        assert parse_bool_flag(truthy) is True, f"Expected True for {truthy!r}"

    assert parse_bool_flag("Impianto non a norma") is None

    for falsy in (
        "Sì, non arredato",
        "Sì, non presente",
        "Sì, non incluso",
        "Sì, non disponibile",
    ):
        assert parse_bool_flag(falsy) is False, f"Expected False for {falsy!r}"

    ad = _make_subito_ad()
    ad["features"] = [
        {"uri": "/balcony", "values": [{"key": "1", "value": "Balcone, senza terrazzo"}]},
    ]
    parsed = parse_subito_ad(ad)
    assert parsed is not None
    assert parsed.has_balcony is True
    assert parsed.has_terrace is False


def test_r4p3_contract_type_json_ld_idealista_and_past_participle() -> None:
    from case_lombardia_mcp.portals.base import normalize_contract_type, parse_json_ld_payload

    # Past-participle "affittato/a" must NOT override explicit sale markers
    assert normalize_contract_type("vendita-bilocale-affittato-a-reddito") == "sale"
    assert normalize_contract_type("Vendesi trilocale affittata a reddito") == "sale"
    assert normalize_contract_type("affitto-bilocale-milano") == "rent"
    assert normalize_contract_type("Bilocale in locazione Milano") == "rent"

    # JSON-LD businessFunction LeaseOut overrides canonical URL without 'affitto'
    ld_lease = {
        "@type": "Apartment",
        "name": "Trilocale luminoso zona Isola",
        "url": "https://www.idealista.it/immobile/123456/",
        "offers": {
            "price": 1450,
            "businessFunction": "http://purl.org/goodrelations/v1#LeaseOut",
        },
    }
    res_lease = parse_json_ld_payload(ld_lease, portal="idealista")
    assert len(res_lease) == 1
    assert res_lease[0].contract_type == "rent"

    # JSON-LD name with 'in affitto' + canonical URL
    ld_name = {
        "@type": "Apartment",
        "name": "Bilocale in affitto in Via Torino",
        "url": "https://www.idealista.it/immobile/654321/",
        "offers": {"price": 1200},
    }
    res_name = parse_json_ld_payload(ld_name, portal="idealista")
    assert len(res_name) == 1
    assert res_name[0].contract_type == "rent"

    # Idealista DOM fallback uses title + url for contract classification
    html_rent = """
    <html>
      <head><link rel="canonical" href="https://www.idealista.it/immobile/778899/" /></head>
      <body>
        <h1 class="main-info__title-main">Bilocale in affitto in via Borsieri, Milano</h1>
        <span class="info-data-price">1.350 €/mese</span>
      </body>
    </html>
    """
    dom_res = parse_idealista_html(html_rent)
    assert len(dom_res) == 1
    assert dom_res[0].contract_type == "rent"


def test_r4p4_immobiliare_feature_list_negations_and_english_types() -> None:
    from case_lombardia_mcp.portals.immobiliare import parse_immobiliare_json

    payload = {
        "id": 9044001,
        "title": "Trilocale test featureList",
        "properties": [
            {
                "surfaceValue": "85 m²",
                "rooms": "3",
                "featureList": [
                    {"type": "balcony", "label": "No"},
                    {"type": "balcony", "label": "Balcone"},  # Must NOT overwrite False -> True
                    {"type": "garage", "label": "Nessun box"},
                    {"label": "Senza aria condizionata"},
                    {"type": "terrace", "compactLabel": "Terrazzo 18 mq"},
                    {"type": "garden", "label": "Giardino condominiale"},
                ],
            }
        ],
    }
    items = parse_immobiliare_json(payload)
    assert len(items) == 1
    item = items[0]
    assert item.has_balcony is False
    assert item.has_parking is False
    assert item.has_ac is False
    assert item.has_terrace is True
    assert item.has_garden is True

    # compactLabel negation & unknown marker handling
    payload2 = {
        "id": 9044002,
        "title": "Bilocale compactLabel",
        "properties": [
            {
                "featureList": [
                    {"type": "terrace", "compactLabel": "No"},
                    {"type": "garden", "label": "No"},
                    {"type": "balcony", "label": "Non indicato"},
                ],
            }
        ],
    }
    items2 = parse_immobiliare_json(payload2)
    assert len(items2) == 1
    assert items2[0].has_terrace is False
    assert items2[0].has_garden is False
    assert items2[0].has_balcony is None


def test_r4p5_parse_monthly_condo_fees_across_portals_and_manual() -> None:
    from case_lombardia_mcp.portals.base import parse_monthly_condo_fees
    from case_lombardia_mcp.portals.casa import parse_casa_json
    from case_lombardia_mcp.portals.immobiliare import parse_immobiliare_json

    assert parse_monthly_condo_fees("€ 2.400/anno") == 200.0
    assert parse_monthly_condo_fees("1.800 € all'anno") == 150.0
    assert parse_monthly_condo_fees("1.500 € all’anno") == 125.0
    assert parse_monthly_condo_fees("1200 € annui") == 100.0
    assert parse_monthly_condo_fees("2.400 € annuali") == 200.0
    assert parse_monthly_condo_fees("1200 per anno") == 100.0
    assert parse_monthly_condo_fees("1200 yearly") == 100.0
    assert parse_monthly_condo_fees({"value": 2400, "formattedValue": "€ 2.400/anno"}) == 200.0
    assert parse_monthly_condo_fees({"amount": 150, "label": "€ 150/mese"}) == 150.0

    # Immobiliare nested dict with annual marker
    imm = parse_immobiliare_json(
        {
            "id": 9055001,
            "title": "Test Immobiliare annual fees",
            "properties": [
                {"costs": {"condominiumExpenses": {"value": 2400, "formattedValue": "€ 2.400/anno"}}}
            ],
        }
    )
    assert len(imm) == 1
    assert imm[0].condo_fees_monthly == 200.0

    # Casa.it annual string
    casa = parse_casa_json({"id": "9055002", "title": "Casa annual", "condoFees": "€ 1.800/anno"})
    assert len(casa) == 1
    assert casa[0].condo_fees_monthly == 150.0

    # Subito /condo_fees with annual marker in value
    ad = _make_subito_ad()
    ad["features"] = [
        {"uri": "/condo_fees", "values": [{"key": "2400", "value": "2.400 €/anno"}]},
    ]
    sub = parse_subito_ad(ad)
    assert sub is not None
    assert sub.condo_fees_monthly == 200.0

    # Manual import annual string
    manual = import_manual_listing({"title": "Manual annual", "condo_fees_monthly": "€ 1.200/anno"})
    assert manual.condo_fees_monthly == 100.0


@respx.mock
async def test_r4p12_idealista_is_private_energy_dict_comune_and_property_type_filter(
    db: Database, tmp_path: Path
) -> None:
    from case_lombardia_mcp.portals.base import apply_post_filters
    from case_lombardia_mcp.portals.idealista import parse_idealista_element

    elem = {
        "propertyCode": "9120001",
        "url": "https://www.idealista.it/immobile/9120001/",
        "price": 320000,
        "size": 90,
        "rooms": 3,
        "municipality": "Milano",
        "province": "MI",
        "isPrivate": "false",
        "energyCertification": {"energyConsumption": {"type": "B"}},
        "propertyType": "flat",
    }
    parsed = parse_idealista_element(elem)
    assert parsed is not None
    assert parsed.is_private_seller is False
    assert parsed.ape_class == "B"

    # Empty dict energyCertification falls back to energyClass
    elem2 = {
        "propertyCode": "9120002",
        "url": "https://www.idealista.it/immobile/9120002/",
        "price": 450000,
        "size": 140,
        "municipality": "Milano",
        "province": "MI",
        "isPrivate": "true",
        "energyCertification": {},
        "energyClass": "C",
        "propertyType": "chalet",
    }
    parsed2 = parse_idealista_element(elem2)
    assert parsed2 is not None
    assert parsed2.is_private_seller is True
    assert parsed2.ape_class == "C"
    assert parsed2.property_type == "villa"

    # apply_post_filters enforces property_type when include_core_filters=True and != "all"
    filtered_villas = apply_post_filters(
        [parsed, parsed2], SearchQuery(property_type="villa"), include_core_filters=True
    )
    assert [x.portal_listing_id for x in filtered_villas] == ["9120002"]
    filtered_all = apply_post_filters(
        [parsed, parsed2], SearchQuery(property_type="all"), include_core_filters=True
    )
    assert len(filtered_all) == 2

    # Idealista v3.5 post-filters by query.comune even for province capoluogo Milano (no center_warning)
    settings = Settings(
        db_path=tmp_path / "r4p12.db",
        idealista_api_key="key123",
        idealista_api_secret="sec456",
    )
    respx.post("https://api.idealista.com/oauth/token").mock(
        return_value=httpx.Response(200, json={"access_token": "tok_r4p12", "expires_in": 3600})
    )
    respx.post("https://api.idealista.com/3.5/it/search").mock(
        return_value=httpx.Response(
            200,
            json={
                "total": 2,
                "elementList": [
                    {
                        "propertyCode": "9120010",
                        "url": "https://www.idealista.it/immobile/9120010/",
                        "price": 300000,
                        "size": 80,
                        "municipality": "Milano",
                        "province": "MI",
                        "propertyType": "flat",
                    },
                    {
                        "propertyCode": "9120011",
                        "url": "https://www.idealista.it/immobile/9120011/",
                        "price": 290000,
                        "size": 82,
                        "municipality": "Sesto San Giovanni",
                        "province": "MI",
                        "propertyType": "flat",
                    },
                ],
            },
        )
    )
    async with HttpClient(settings=settings, db=db, host_rate_limits={}) as hc:
        adapter = IdealistaAdapter(hc)
        assert not hasattr(adapter, "_resolve_center")
        out = await adapter.search(SearchQuery(comune="Milano", provincia="MI"))
    assert [x.portal_listing_id for x in out.listings] == ["9120010"]


def test_r4p13_subito_milano_zones_and_apify_fallback() -> None:
    from case_lombardia_mcp.portals.subito import _resolve_milano_zone_key, parse_subito_json

    assert _resolve_milano_zone_key("Porta Genova") == "015146-11"
    assert _resolve_milano_zone_key("Corso 22 Marzo") == "015146-7"
    assert _resolve_milano_zone_key("Corso XXII Marzo") == "015146-7"
    assert _resolve_milano_zone_key("Bande Nere") == "015146-13"
    assert _resolve_milano_zone_key("Quarto Oggiaro") == "015146-16"
    assert _resolve_milano_zone_key("Ludovico il Moro") == "015146-12"

    # Apify-shaped Subito export without Hades subject/features falls back to ApifyActorClient.normalize_item
    apify_subito = [
        {
            "id": "555999111",
            "url": "https://www.subito.it/appartamenti/trilocale-milano-555999111.htm",
            "title": "Trilocale ristrutturato Porta Genova",
            "price": 395000,
            "size": 95,
            "rooms": 3,
            "city": "Milano",
            "province": "MI",
        }
    ]
    parsed = parse_subito_json(apify_subito)
    assert len(parsed) == 1
    assert parsed[0].portal == "subito"
    assert parsed[0].portal_listing_id == "555999111"
    assert parsed[0].title == "Trilocale ristrutturato Porta Genova"
    assert parsed[0].price_eur == 395000.0
    assert parsed[0].sqm == 95.0

    # Also through import_from_json(portal="subito")
    via_importer = import_from_json(apify_subito, portal="subito")
    assert len(via_importer) == 1
    assert via_importer[0].price_eur == 395000.0


def test_r4p14_land_boundary_json_ld_types_dedup_cap_and_manual_floor() -> None:
    from case_lombardia_mcp.portals import base as portals_base
    from case_lombardia_mcp.portals.casa import parse_casa_json

    # R4D-13: _first_present renamed to _first_dict_value; normalize_provincia rejects non-Lombardia
    assert not hasattr(portals_base, "_first_present")
    assert hasattr(portals_base, "_first_dict_value")
    assert portals_base.normalize_provincia("Lombardia") is None
    assert portals_base.normalize_provincia("TO") is None
    assert portals_base.normalize_provincia("Bergamo") == "BG"

    # Word-boundary \bland\b
    assert portals_base.normalize_property_type("Highland View") == "other"
    assert portals_base.normalize_property_type("Island Loft") == "loft"
    assert portals_base.normalize_property_type("Building land") == "land"

    # JSON-LD excludes AggregateOffer / OfferCatalog, deduplicates by portal_listing_id, extracts postalCode -> cap
    ld_graph = {
        "@graph": [
            {
                "@type": "AggregateOffer",
                "identifier": "agg-1",
                "url": "https://www.casa.it/immobili/11111/",
                "price": 300000,
            },
            {
                "@type": "OfferCatalog",
                "identifier": "cat-1",
                "url": "https://www.casa.it/immobili/22222/",
            },
            {
                "@type": "Apartment",
                "name": "Bilocale luminoso",
                "url": "https://www.casa.it/immobili/33333/",
                "offers": {"price": 265000},
                "address": {
                    "streetAddress": "Via Torino 21",
                    "addressLocality": "Milano",
                    "addressRegion": "MI",
                    "postalCode": "20123",
                },
            },
            {
                "@type": "Apartment",
                "name": "Bilocale luminoso duplicato",
                "url": "https://www.casa.it/immobili/33333/",
                "offers": {"price": 265000},
            },
        ]
    }
    parsed_ld = portals_base.parse_json_ld_payload(ld_graph, portal="casa")
    assert [x.portal_listing_id for x in parsed_ld] == ["33333"]
    assert parsed_ld[0].cap == "20123"

    # Casa JSON deduplicates by portal_listing_id
    casa_dup = parse_casa_json(
        [
            {"id": "88001", "title": "Primo", "price": 250000},
            {"id": "88001", "title": "Duplicato", "price": 250000},
        ]
    )
    assert len(casa_dup) == 1

    # import_manual_listing validates floor_num via parse_floor_info (rejects bool/NaN/Inf)
    assert import_manual_listing({"title": "Bool floor", "floor_num": True}).floor_num is None
    assert (
        import_manual_listing({"title": "NaN floor", "floor_num": float("nan")}).floor_num is None
    )
    assert (
        import_manual_listing({"title": "Inf floor", "floor_num": float("inf")}).floor_num is None
    )
    parsed_str_floor = import_manual_listing({"title": "Str floor", "floor_num": "3° piano"})
    assert parsed_str_floor.floor_num == 3.0


# ---------------------------------------------------------------------------
# Round 5 Wave 2A regression tests (R5P-4..6, R5P-8..11, R5P-15, R5P-17, R5D-7)
# ---------------------------------------------------------------------------


def test_r5p4_condo_fees_zero_phrases_and_dual_monthly_annual() -> None:
    from case_lombardia_mcp.portals.base import parse_monthly_condo_fees

    # Explicit zero-fee / included phrases return 0.0
    for zero_phrase in (
        "Nessuna spesa condominiale",
        "Zero spese condominiali",
        "Senza spese condominiali",
        "Spese condominiali incluse",
        "Spese condominiali: 0",
        "Esenti spese condominiali",
    ):
        assert parse_monthly_condo_fees(zero_phrase) == 0.0, f"Failed for {zero_phrase!r}"

    assert parse_monthly_condo_fees({"formattedValue": "Nessuna spesa condominiale"}) == 0.0
    assert parse_monthly_condo_fees({"value": None, "label": "Spese condominiali incluse"}) == 0.0

    # Dual monthly + annual markers must NOT divide monthly amount by 12
    assert parse_monthly_condo_fees("€ 150/mese (1.800 €/anno)") == 150.0
    assert (
        parse_monthly_condo_fees({"value": 150, "formattedValue": "€ 150/mese (1.800 €/anno)"})
        == 150.0
    )
    assert parse_monthly_condo_fees("150 € mensili (1.800 €/anno)") == 150.0
    # Annual-first dual string or pure annual still divides by 12
    assert parse_monthly_condo_fees("€ 1.800/anno (150 €/mese)") == 150.0
    assert parse_monthly_condo_fees("€ 1.800/anno") == 150.0
    assert parse_monthly_condo_fees({"value": 1800, "formattedValue": "€ 1.800/anno"}) == 150.0


def test_r5p5_property_types_studio_villa_subtypes_and_commercial_priority() -> None:
    from case_lombardia_mcp.portals.base import apply_post_filters, normalize_property_type
    from case_lombardia_mcp.portals.idealista import parse_idealista_element

    assert normalize_property_type("studio") == "apartment"
    for villa_sub in (
        "terracedHouse",
        "semidetachedHouse",
        "independantHouse",
        "independentHouse",
        "countryHouse",
    ):
        assert normalize_property_type(villa_sub) == "villa", f"Failed for {villa_sub!r}"

    # Commercial keywords win over _LOCALI_PROP_RE ("N locali")
    assert normalize_property_type("Ufficio 3 locali") == "commercial"
    assert normalize_property_type("Locale commerciale 2 locali") == "commercial"
    assert normalize_property_type("Negozio 2 locali") == "commercial"
    assert normalize_property_type("3 locali") == "apartment"

    # Idealista detailedType parsing & post-filtering preserve studio=apartment and subtypes=villa
    studio_elem = parse_idealista_element(
        {
            "propertyCode": "995501",
            "operation": "sale",
            "price": 195_000,
            "size": 38,
            "rooms": 1,
            "detailedType": {"typology": "flat", "subTypology": "studio"},
        }
    )
    assert studio_elem is not None
    assert studio_elem.property_type == "apartment"
    assert len(apply_post_filters([studio_elem], SearchQuery(property_type="apartment"), include_core_filters=True)) == 1

    villa_elem = parse_idealista_element(
        {
            "propertyCode": "995502",
            "operation": "sale",
            "price": 620_000,
            "size": 160,
            "rooms": 5,
            "detailedType": {"typology": "chalet", "subTypology": "independantHouse"},
        }
    )
    assert villa_elem is not None
    assert villa_elem.property_type == "villa"
    assert len(apply_post_filters([villa_elem], SearchQuery(property_type="villa"), include_core_filters=True)) == 1


def test_r5p6_has_explicit_civic_comma_whitespace_and_numbered_streets() -> None:
    from case_lombardia_mcp.portals.base import has_explicit_civic

    for addr_with_civic in (
        "Via Padova, 124",
        "Via Roma, n. 12",
        "Via Roma, n° 12",
        "Corso 22 Marzo 4",
        "Via 25 Aprile 10",
        "Via 25 Aprile, n. 10/A",
    ):
        assert has_explicit_civic(addr_with_civic) is True, f"Expected True for {addr_with_civic!r}"

    for addr_no_civic in (
        "Via Padova",
        "Corso 22 Marzo",
        "Via 25 Aprile",
        "Via Roma, 20121 Milano",
    ):
        assert has_explicit_civic(addr_no_civic) is False, f"Expected False for {addr_no_civic!r}"


def test_r5p8_html_entity_unescaping_across_portals_and_json_ld() -> None:
    from case_lombardia_mcp.intelligence.red_flags import detect_red_flags
    from case_lombardia_mcp.portals.base import parse_bool_flag, parse_json_ld_payload
    from case_lombardia_mcp.portals.casa import parse_casa_json
    from case_lombardia_mcp.portals.idealista import parse_idealista_element
    from case_lombardia_mcp.portals.immobiliare import parse_immobiliare_json

    assert parse_bool_flag("S&igrave;") is True

    # JSON-LD unescaping -> triggers NUDA_PROPRIETA and negates ASTA_GIUDIZIARIA properly
    ld_listings = parse_json_ld_payload(
        {
            "@type": "Apartment",
            "identifier": "r5p8-ld",
            "url": "https://www.casa.it/immobili/995801/",
            "name": "Trilocale in nuda propriet&agrave;",
            "description": "Non &egrave; un&#39;asta. Vendita in nuda propriet&agrave; con usufrutto.",
            "address": {"streetAddress": "Via Sant&#39;Andrea, 12", "addressLocality": "Milano"},
        },
        portal="casa",
    )
    assert len(ld_listings) == 1
    assert ld_listings[0].title == "Trilocale in nuda proprietà"
    assert ld_listings[0].description == "Non è un'asta. Vendita in nuda proprietà con usufrutto."
    assert ld_listings[0].address_raw == "Via Sant'Andrea, 12"
    codes = {rf.code for rf in detect_red_flags(title=ld_listings[0].title, description=ld_listings[0].description)}
    assert "NUDA_PROPRIETA" in codes
    assert "ASTA_GIUDIZIARIA" not in codes

    # Immobiliare, Idealista, Casa embedded JSON unescaping
    imm = parse_immobiliare_json(
        {
            "id": 995802,
            "title": "Bilocale &amp; terrazzino",
            "properties": [
                {
                    "description": "Propriet&agrave; esclusiva, non &egrave; un&#39;asta.",
                    "location": {"address": "Via Dell&#39;Orso 8", "city": "Milano"},
                }
            ],
            "advertiser": {"agency": {"displayName": "Casa &amp; Citt&agrave;"}},
        }
    )
    assert imm[0].title == "Bilocale & terrazzino"
    assert imm[0].description == "Proprietà esclusiva, non è un'asta."
    assert imm[0].address_raw == "Via Dell'Orso 8"
    assert imm[0].agency_name == "Casa & Città"

    idea = parse_idealista_element(
        {
            "propertyCode": "995803",
            "title": "Nuda propriet&agrave;",
            "description": "Non &egrave; un&#39;asta.",
            "address": "Via Sant&#39;Eufemia 5",
            "agencyName": "Agenzia D&#39;Oro",
        }
    )
    assert idea is not None
    assert idea.title == "Nuda proprietà"
    assert idea.description == "Non è un'asta."
    assert idea.agency_name == "Agenzia D'Oro"

    casa = parse_casa_json(
        {
            "id": "995804",
            "title": "Nuda propriet&agrave;",
            "description": "Non &egrave; un&#39;asta.",
            "address": "Via Sant&#39;Marco 3",
            "agency": {"name": "Studio L&#39;Immobiliare"},
        }
    )
    assert casa[0].title == "Nuda proprietà"
    assert casa[0].description == "Non è un'asta."
    assert casa[0].agency_name == "Studio L'Immobiliare"


def test_r5p9_immobiliare_box_doccia_elevator_featurelist_and_results_guard() -> None:
    from case_lombardia_mcp.portals.base import parse_bool_flag
    from case_lombardia_mcp.portals.immobiliare import parse_immobiliare_json

    assert parse_bool_flag("Box doccia") is None
    assert parse_bool_flag("Box auto") is True

    # Immobiliare featureList: "Box doccia" must NOT set has_parking, elevator featureList MUST set has_elevator
    parsed = parse_immobiliare_json(
        {
            "id": 995901,
            "title": "Trilocale ristrutturato",
            "properties": [
                {
                    "surfaceValue": "90 m²",
                    "featureList": [
                        {"type": "bathroom", "label": "Bagno con box doccia", "compactLabel": "Box doccia"},
                        {"type": "elevator", "label": "Sì", "compactLabel": "Ascensore"},
                    ],
                }
            ],
        }
    )
    assert len(parsed) == 1
    assert parsed[0].has_parking is None
    assert parsed[0].has_elevator is True

    # Negative elevator in featureList
    parsed_no_elev = parse_immobiliare_json(
        {
            "id": 995902,
            "title": "Trilocale 3° piano",
            "properties": [
                {
                    "featureList": [
                        {"type": "elevator", "label": "No", "compactLabel": "Senza ascensore"},
                    ]
                }
            ],
        }
    )
    assert parsed_no_elev[0].has_elevator is False

    # parse_immobiliare_json `results` with flat Apify items falls back to ApifyActorClient.normalize_item
    flat_results = parse_immobiliare_json(
        {
            "results": [
                {
                    "id": "995903",
                    "url": "https://www.immobiliare.it/annunci/995903/",
                    "title": "Trilocale flat Apify",
                    "price": 320_000,
                    "size": 85,
                    "rooms": 3,
                    "latitude": 45.475,
                    "longitude": 9.188,
                }
            ]
        }
    )
    assert len(flat_results) == 1
    assert flat_results[0].sqm == 85.0
    assert flat_results[0].rooms == 3
    assert flat_results[0].lat == pytest.approx(45.475)


def test_r5p10_importer_subito_next_data_and_flat_url_detection() -> None:
    # Subito __NEXT_DATA__ JSON (props.pageProps.ad) detected as 'subito', NOT 'immobiliare'
    subito_next_payload = {
        "props": {
            "pageProps": {
                "ad": _make_subito_ad(),
            }
        }
    }
    imported_subito = import_from_json(subito_next_payload)
    assert len(imported_subito) == 1
    assert imported_subito[0].portal == "subito"
    assert imported_subito[0].portal_listing_id == "id:ad:613506508:list:673002245"

    # Flat Apify/scraped JSON dict and list detect portal from item URL
    flat_casa_dict = {
        "id": "778899",
        "url": "https://www.casa.it/immobili/778899/",
        "title": "Bilocale Navigli",
        "price": 290_000,
        "mq": 65,
    }
    imported_casa = import_from_json(flat_casa_dict)
    assert len(imported_casa) == 1
    assert imported_casa[0].portal == "casa"

    flat_idealista_list = [
        {
            "id": "554433",
            "detailUrl": "https://www.idealista.it/immobile/554433/",
            "title": "Trilocale Isola",
            "price": 410_000,
            "size": 90,
        }
    ]
    imported_idea = import_from_json(flat_idealista_list)
    assert len(imported_idea) == 1
    assert imported_idea[0].portal == "idealista"


def test_r5p11_contract_type_sale_with_incidental_lease_phrases() -> None:
    from case_lombardia_mcp.portals.base import normalize_contract_type

    for sale_phrase in (
        "Vendita bilocale con contratto di locazione 4+4",
        "Vendesi appartamento in locazione a reddito",
        "Vendita monolocale ideale per affitto studenti",
        "Acquisto immobile a reddito in locazione",
    ):
        assert normalize_contract_type(sale_phrase) == "sale", f"Expected sale for {sale_phrase!r}"

    # Explicit rental-offer markers still classify as 'rent'
    for rent_phrase in (
        "Affittasi bilocale (ex vendita)",
        "Bilocale in affitto https://www.immobiliare.it/affitto-case/milano/",
        "https://www.casa.it/affitto/appartamenti/milano/ vendita arredi inclusa",
        "In locazione bilocale Milano",
    ):
        assert normalize_contract_type(rent_phrase) == "rent", f"Expected rent for {rent_phrase!r}"


def test_r5p15_idealista_search_url_room_range_and_bathroom_slugs() -> None:
    url_min2 = build_idealista_search_url(
        SearchQuery(comune="Milano", provincia="MI", min_rooms=2)
    )
    assert "bilocali,trilocali,quadrilocali,5-locali-o-piu" in url_min2

    url_range = build_idealista_search_url(
        SearchQuery(comune="Milano", provincia="MI", min_rooms=2, max_rooms=3, min_bathrooms=2)
    )
    assert "bilocali,trilocali" in url_range
    assert "quadrilocali" not in url_range
    assert "due-bagni,tre-bagni-o-piu" in url_range

    url_bath3 = build_idealista_search_url(
        SearchQuery(comune="Milano", provincia="MI", min_bathrooms=3)
    )
    assert "tre-bagni-o-piu" in url_bath3
    assert "due-bagni" not in url_bath3


@respx.mock
async def test_r5p17_space_nbsp_thousands_and_apify_actor_id_normalization(
    test_settings: Settings, db: Database
) -> None:
    from case_lombardia_mcp.portals.base import ApifyActorClient, parse_italian_number

    assert parse_italian_number("345 000 €") == 345_000.0
    assert parse_italian_number("1\u00a0250\u00a0000,50 €") == 1_250_000.5
    assert parse_italian_number("€ 1\u202f200\u202f000") == 1_200_000.0

    # Apify actor_id "owner/actor-name" normalized to "owner~actor-name"
    settings_with_apify = test_settings.model_copy(update={"apify_token": "apify_test_secret"})
    route = respx.post(
        "https://api.apify.com/v2/actors/apify~immobiliare-scraper/run-sync-get-dataset-items"
    ).mock(return_value=httpx.Response(200, json=[{"id": "1"}]))

    async with HttpClient(settings=settings_with_apify, db=db, host_rate_limits={}) as hc:
        client = ApifyActorClient(hc)
        items = await client.run_actor("  apify/immobiliare-scraper ", {"maxItems": 1})
    assert route.called
    assert items == [{"id": "1"}]


def test_r5r7_subito_html_fallback_preserves_default_url() -> None:
    """R5R-7: _parse_subito_html_fallback forwards default_url to parse_subito_json."""
    next_payload = json.dumps(
        {
            "props": {
                "pageProps": {
                    "ad": {
                        "urn": "id:ad:123456:list:999888",
                        "subject": "Trilocale luminoso Milano",
                        "body": "Ampio trilocale in zona Isola.",
                        "type": {"key": "s", "value": "In vendita"},
                        "category": {"key": "7", "value": "Appartamenti"},
                        "features": [
                            {"uri": "/price", "values": [{"key": "380000", "value": "380.000 €"}]},
                            {"uri": "/size", "values": [{"key": "85", "value": "85 mq"}]},
                        ],
                    }
                }
            }
        }
    )
    html = f'<html><head></head><body><script id="__NEXT_DATA__" type="application/json">{next_payload}</script></body></html>'
    expected_url = "https://www.subito.it/appartamenti/trilocale-luminoso-milano-123456.htm"
    listings = import_from_html(html, portal="subito", url=expected_url)
    assert len(listings) == 1
    assert listings[0].portal == "subito"
    assert listings[0].url == expected_url


def test_r5r8_condo_fees_leading_annual_qualifier_with_monthly_parenthetical() -> None:
    """R5R-8: Leading annual qualifier divides leading annual fee by 12 even with parenthetical monthly note."""
    from case_lombardia_mcp.portals.base import parse_monthly_condo_fees

    assert parse_monthly_condo_fees("Spese condominiali annue: € 1.800 (150 €/mese)") == 150.0
    assert parse_monthly_condo_fees("€ 150/mese (1.800 €/anno)") == 150.0
    assert parse_monthly_condo_fees("Spese condominiali mensili: € 150 (1.800 €/anno)") == 150.0
    assert parse_monthly_condo_fees("Spese annue: € 150/mese (totale 1.800 €/anno)") == 150.0







