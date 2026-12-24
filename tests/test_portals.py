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
async def test_subito_urn_lookup_delta_check_and_geo_endpoints(
    test_settings: Settings, db: Database
) -> None:
    urn = "id:ad:613506508:list:673002245"
    respx.get("https://hades.subito.it/v1/search/items").mock(
        return_value=httpx.Response(200, json={"count_all": 1, "ads": [_make_subito_ad()]})
    )
    respx.get("https://hades.subito.it/v1/search/items/check").mock(
        return_value=httpx.Response(200, json={"newads": True, "count": 4})
    )
    respx.get("https://hades.subito.it/v1/geo/regions/4/cities").mock(
        return_value=httpx.Response(
            200,
            json={"cities": [{"key": "8", "value": "Milano", "short_name": "MI", "istat": "015"}]},
        )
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
    respx.get("https://hades.subito.it/v1/geo/regions/4/cities/8/towns/015146/zones").mock(
        return_value=httpx.Response(
            200,
            json={"zones": [{"key": "015146-1", "value": "Centro storico"}]},
        )
    )

    async with HttpClient(settings=test_settings, db=db, host_rate_limits={}) as hc:
        adapter = SubitoAdapter(hc)
        single = await adapter.get_listing_by_urn(urn)
        delta = await adapter.check_new_listings(SearchQuery(provincia="MI"), last_urn=urn)
        provs = await adapter.list_provinces()
        towns = await adapter.list_towns(8)
        zones = await adapter.list_zones(8, "015146")

    assert single is not None
    assert single.portal_listing_id == urn
    assert delta == {"newads": True, "count": 4}
    assert len(provs) == 1 and provs[0]["short_name"] == "MI"
    assert len(towns) == 1 and towns[0]["istat"] == "015146"
    assert len(zones) == 1 and zones[0]["key"] == "015146-1"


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
    assert s.portal == "subito" and s.portal_listing_id == "673002245"

    im = parse_portal_url("https://www.immobiliare.it/annunci/115987654/")
    assert im.portal == "immobiliare" and im.portal_listing_id == "115987654"

    id_ = parse_portal_url("https://www.idealista.it/immobile/29104567/")
    assert id_.portal == "idealista" and id_.portal_listing_id == "29104567"

    ca = parse_portal_url("https://www.casa.it/immobili/49887766/")
    assert ca.portal == "casa" and ca.portal_listing_id == "49887766"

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
    hc = HttpClient(settings=test_settings, db=db, host_rate_limits={})
    client = ApifyActorClient(hc)
    with pytest.raises(ValueError, match="APIFY_TOKEN"):
        import asyncio

        asyncio.run(client.run_actor("some~actor", {"maxItems": 5}))


def test_import_from_html_and_json_autodetect_all_4_portals() -> None:
    # 1. Subito JSON auto-detect
    subito_listings = import_from_json(json.dumps({"ads": [_make_subito_ad()]}))
    assert len(subito_listings) == 1 and subito_listings[0].portal == "subito"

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

    assert imm_out.status.status == "live" and imm_out.status.backend == "apify"
    assert len(imm_out.listings) == 1 and imm_out.listings[0].provincia == "VA"
    assert id_out.status.status == "live" and id_out.status.backend == "apify"
    assert len(id_out.listings) == 1 and id_out.listings[0].provincia == "MN"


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

