from __future__ import annotations

import asyncio
import csv
import gzip
import io
import logging
import math
import sqlite3
import threading
import time
from importlib.resources import files
from pathlib import Path

import httpx
import pytest
import respx
from pydantic import ValidationError

from case_lombardia_mcp import __version__
from case_lombardia_mcp import config as config_mod
from case_lombardia_mcp.config import (
    DEFAULT_HTTP_TIMEOUT_S,
    EXCLUDED_FTTH_MCP,
    EXCLUDED_TPL_MCP,
    IDROGEO_INNER_TIMEOUT_S,
    MAX_IMPORT_BYTES,
    OVERPASS_TOTAL_BUDGET_S,
    USER_AGENT,
    Settings,
)
from case_lombardia_mcp.db import EXPECTED_TABLES, Database
from case_lombardia_mcp.geo_math import (
    CoordinateValidationError,
    geojson_bbox,
    haversine_m,
    initial_bearing_deg,
    point_in_geojson,
    point_to_polyline_distance_m,
    point_to_segment_distance_m,
    utm32n_to_wgs84,
    validate_lombardia_coords,
    wgs84_to_utm32n,
)
from case_lombardia_mcp.http_client import (
    HostRateLimiter,
    HttpClient,
    RedactedHttpError,
    make_cache_key,
    redact_headers,
    redact_secrets,
    redact_url,
)
from case_lombardia_mcp.lombardia import (
    LOMBARDIA_AIRPORTS,
    MILANO_SUBITO_ZONES,
    OMI_PROVINCE_BBOXES,
    PROVINCES,
    candidate_omi_provinces,
    get_climatic_zone,
    lookup_lombardia_comune,
    resolve_province,
    to_omi_province,
)
from case_lombardia_mcp.models import (
    ApeAssessment,
    BuyerProfile,
    CadastreInfo,
    ClusterScore,
    CommuteLeg,
    CommuteMatrixResult,
    EnvironmentCheck,
    EvaluationContext,
    GeoPoint,
    HazardAssessment,
    HydroHazard,
    Listing,
    NeighborhoodAudit,
    OmiBand,
    OmiValuation,
    PortalSearchResult,
    PortalStatus,
    PropertyCluster,
    PropertyDossier,
    RedFlag,
    RiskAnalysisResult,
    SearchPropertyType,
    SearchQuery,
    SeismicHazard,
    ShortlistItem,
    TcoMortgageResult,
)
from case_lombardia_mcp.shared_utils import (
    ENERGY_CLASS_ORDER,
    TIER_RANK,
    combine_risk_tiers,
    dedupe_preserve,
    fold_italian,
    normalize_ape_class,
    normalize_floor,
    normalize_istat_code,
    pick_arcgis_attr,
    seismic_to_tier,
    strip_accents,
)


def test_version_and_config_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert __version__ == "0.1.0"
    assert MAX_IMPORT_BYTES == 15 * 1024 * 1024
    assert EXCLUDED_FTTH_MCP == "fibra-italia-mcp"
    assert EXCLUDED_TPL_MCP == "tpl-lombardia-mcp"

    for var in (
        "CASE_LOMBARDIA_DB_PATH",
        "CASE_LOMBARDIA_IMPORT_DIR",
        "GOOGLE_MAPS_API_KEY",
        "IDEALISTA_API_KEY",
        "IDEALISTA_API_SECRET",
        "APIFY_TOKEN",
        "APIFY_MAX_CHARGE_USD",
    ):
        monkeypatch.delenv(var, raising=False)

    s = Settings.from_env()
    assert s.apify_max_charge_usd == 0.50
    assert s.google_maps_api_key is None
    assert s.import_dir is None
    caps = s.configured_capabilities()
    assert caps["google_maps"] is False
    assert caps["idealista_official"] is False
    assert caps["apify"] is False

    monkeypatch.setenv("CASE_LOMBARDIA_DB_PATH", str(tmp_path / "custom.db"))
    monkeypatch.setenv("APIFY_MAX_CHARGE_USD", "1.25")
    monkeypatch.setenv("GOOGLE_MAPS_API_KEY", "secret-gmaps-key-123")
    s2 = Settings.from_env()
    assert s2.db_path == tmp_path / "custom.db"
    assert s2.apify_max_charge_usd == 1.25
    assert s2.configured_capabilities()["google_maps"] is True
    assert "secret-gmaps-key-123" not in str(s2.configured_capabilities())


def test_lombardia_provinces_zones_airports_and_omi_bbox() -> None:
    assert len(PROVINCES) == 12
    assert set(PROVINCES.keys()) == {
        "BG", "BS", "CO", "CR", "LC", "LO", "MB", "MI", "MN", "PV", "SO", "VA"
    }
    assert len(OMI_PROVINCE_BBOXES) == 11
    assert "MB" not in OMI_PROVINCE_BBOXES
    assert to_omi_province("MB") == "MI"
    assert to_omi_province("mi") == "MI"
    assert PROVINCES["MI"].subito_ci == 8
    assert PROVINCES["MI"].immobiliare_capoluogo_id == 8042
    assert PROVINCES["MB"].omi_prov == "MI"
    assert resolve_province("Monza e della Brianza") == PROVINCES["MB"]
    assert resolve_province("015") == PROVINCES["MI"]

    assert len(MILANO_SUBITO_ZONES) == 18
    assert MILANO_SUBITO_ZONES["015146-1"] == "Centro storico"
    assert MILANO_SUBITO_ZONES["015146-18"] == "Jenner/Maciachini/Zara"

    assert len(LOMBARDIA_AIRPORTS) == 5
    assert {a.code for a in LOMBARDIA_AIRPORTS} == {"LIN", "MXP", "BGY", "VBS", "LIMB"}

    assert get_climatic_zone("SO") == "F"
    assert get_climatic_zone("MI") == "E"
    assert get_climatic_zone(None) == "E"

    # Monza (45.584, 9.273) MUST map to MI OMI province
    monza_cands = candidate_omi_provinces(45.5840, 9.2730)
    assert "MI" in monza_cands
    assert monza_cands[0] == "MI"

    # Border area between MI and BG (e.g., Cassano d'Adda 45.525, 9.520) returns both MI and BG
    border_cands = candidate_omi_provinces(45.525, 9.520)
    assert "MI" in border_cands
    assert "BG" in border_cands

    # San Colombano al Lambro (MI exclave at 45.184, 9.488) includes MI and LO
    exclave_cands = candidate_omi_provinces(45.184, 9.488)
    assert "MI" in exclave_cands
    assert "LO" in exclave_cands


def test_bundled_dpc_seismic_seed_1502_rows() -> None:
    seed_resource = files("case_lombardia_mcp.data").joinpath("dpc_seismic_lombardia_2025.csv.gz")
    raw = gzip.decompress(seed_resource.read_bytes()).decode("utf-8")
    reader = csv.DictReader(io.StringIO(raw))
    assert reader.fieldnames == [
        "cod_istat",
        "comune",
        "provincia",
        "zona_sismica",
        "ag_max",
        "source_version",
    ]
    rows = list(reader)
    assert len(rows) == 1502
    by_istat = {r["cod_istat"]: r for r in rows}
    assert by_istat["015146"]["comune"] == "Milano"
    assert by_istat["015146"]["zona_sismica"] == "3"
    assert pytest.approx(float(by_istat["015146"]["ag_max"]), rel=1e-3) == 0.054655
    assert by_istat["017170"]["comune"] == "Salò"
    assert by_istat["017170"]["zona_sismica"] == "2"
    assert pytest.approx(float(by_istat["017170"]["ag_max"]), rel=1e-3) == 0.161725


def test_geo_math_utm32n_accuracy_haversine_and_bearing() -> None:
    # Teatro alla Scala, Milano: 45.46745, 9.18955
    # Verified WGS84 -> UTM 32N (EPSG:32632): (514817.465, 5034897.777)
    e, n = wgs84_to_utm32n(45.46745, 9.18955)
    assert abs(e - 514817.465) < 0.01
    assert abs(n - 5034897.777) < 0.01

    # Round-trip accuracy across Lombardia corners must be < 1 mm (approx < 1e-8 deg)
    test_points = [
        (45.46745, 9.18955),  # Milano
        (46.53800, 10.13600),  # Livigno (SO)
        (44.75000, 9.15000),  # Oltrepò Pavese (PV)
        (45.15600, 11.35000),  # Sermide (MN east)
        (45.81760, 8.82638),  # Varese (VA west)
    ]
    for lat, lon in test_points:
        e_i, n_i = wgs84_to_utm32n(lat, lon)
        lat2, lon2 = utm32n_to_wgs84(e_i, n_i)
        err_m = haversine_m(lat, lon, lat2, lon2)
        assert err_m < 0.001, f"Round-trip error {err_m}m too large for ({lat}, {lon})"

    # Haversine Duomo -> Scala ~ 415m, bearing roughly NNW
    dist = haversine_m(45.46410, 9.19192, 45.46745, 9.18955)
    assert 400.0 < dist < 430.0
    bearing = initial_bearing_deg(45.46410, 9.19192, 45.46745, 9.18955)
    assert 320.0 < bearing < 350.0


def test_geo_math_point_in_geojson_multipolygon_with_holes() -> None:
    geom = {
        "type": "MultiPolygon",
        "coordinates": [
            [
                # Outer square: lon [9.0, 9.4], lat [45.0, 45.4]
                [[9.0, 45.0], [9.4, 45.0], [9.4, 45.4], [9.0, 45.4], [9.0, 45.0]],
                # Interior hole: lon [9.1, 9.3], lat [45.1, 45.3]
                [[9.1, 45.1], [9.3, 45.1], [9.3, 45.3], [9.1, 45.3], [9.1, 45.1]],
            ],
            [
                # Second disjoint square: lon [9.5, 9.7], lat [45.5, 45.7]
                [[9.5, 45.5], [9.7, 45.5], [9.7, 45.7], [9.5, 45.7], [9.5, 45.5]],
            ],
        ],
    }
    bbox = geojson_bbox(geom)
    assert bbox == (45.0, 9.0, 45.7, 9.7)

    # Inside outer ring, outside hole
    assert point_in_geojson(45.05, 9.05, geom) is True
    # Inside interior hole -> False!
    assert point_in_geojson(45.20, 9.20, geom) is False
    # Inside second polygon -> True!
    assert point_in_geojson(45.60, 9.60, geom) is True
    # Completely outside -> False!
    assert point_in_geojson(45.45, 9.45, geom) is False


def test_validate_lombardia_coords_rejects_swapped_lon_lat() -> None:
    assert validate_lombardia_coords(45.4642, 9.1900) == (45.4642, 9.1900)

    # Swapped (lon, lat) must be explicitly detected and rejected
    with pytest.raises(CoordinateValidationError, match="swapped"):
        validate_lombardia_coords(9.1900, 45.4642)

    # Out of Lombardia bounds (Rome) rejected by default
    with pytest.raises(CoordinateValidationError):
        validate_lombardia_coords(41.9028, 12.4964)

    # Near border allowed with explicit override
    assert validate_lombardia_coords(44.45, 9.19, allow_border_override=True) == (44.45, 9.19)

    # Even with border override, swapped (lon, lat) is still rejected
    with pytest.raises(CoordinateValidationError, match="swapped"):
        validate_lombardia_coords(9.1900, 45.4642, allow_border_override=True)


def test_models_roundtrip_all_25_dtos() -> None:
    listing = Listing(
        portal="subito",
        portal_listing_id="id:ad:1:list:2",
        url="https://www.subito.it/appartamenti/test-2.htm",
        contract_type="sale",
        property_type="apartment",
        title="Trilocale luminoso",
        description="Ottimo stato",
        price_eur=350000,
        sqm=90.0,
        rooms=3,
        provincia="MI",
        comune="Milano",
        lat=45.4642,
        lon=9.1900,
        coord_precision="exact",
    )
    assert listing.price_per_sqm == pytest.approx(350000 / 90.0)

    status = PortalStatus(portal="subito", status="live", fetched_count=1)
    query = SearchQuery(provincia="MI", comune="Milano")
    cluster = PropertyCluster(cluster_id="c1", comune="Milano", listings=[listing])
    search_res = PortalSearchResult(
        query=query,
        listings=[listing],
        portal_status={"subito": status},
        clusters=[cluster],
    )
    cadastre = CadastreInfo(lat=45.46745, lon=9.18955, codice_belfiore="F205", foglio=389, particella="97")
    band = OmiBand(destinazione="Residenziale", tipologia="Abitazioni civili", stato_conservativo="NORMALE", compr_min=8700, compr_max=11400)
    omi = OmiValuation(semestre="20261", codice_catastale="F205", zona="B12", bands=[band])
    hydro = HydroHazard(lat=45.4642, lon=9.1900, max_flood_level="none", risk_tier="low")
    seismic = SeismicHazard(lat=45.4642, lon=9.1900, cod_istat="015146", zona_sismica="3", ag_point=0.0496)
    hazard = HazardAssessment(lat=45.4642, lon=9.1900, hydro=hydro, seismic=seismic, overall_risk_tier="low")
    geo = GeoPoint(lat=45.4642, lon=9.1900, comune="Milano", provincia="MI")
    audit = NeighborhoodAudit(lat=45.4642, lon=9.1900, quietness_score=78.0, walkability_score=91.0)
    leg = CommuteLeg(destination_name="Ufficio", destination_lat=45.4835, destination_lon=9.1900, mode="bike", distance_m=3340, duration_s=715, duration_min=11.9)
    commute = CommuteMatrixResult(origin_lat=45.4642, origin_lon=9.1900, mode="bike", legs=[leg])
    env = EnvironmentCheck(lat=45.4642, lon=9.1900, elevation_m=139.0)
    rf = RedFlag(code="CENTRAL_HEATING", category="costs", severity="MEDIUM", matched_phrase="riscaldamento centralizzato")
    ape = ApeAssessment(ape_class="C", climatic_zone="E", sqm=90.0)
    risk = RiskAnalysisResult(red_flags=[rf], medium_count=1, ape_assessment=ape)
    tco = TcoMortgageResult(price_eur=350000.0, monthly_all_in_eur=1450.0)
    profile = BuyerProfile(profile_id="p1", name="Milano Prima Casa")
    ctx = EvaluationContext(
        omi_valuation=omi,
        hydro_hazard=hydro,
        seismic_hazard=seismic,
        neighborhood_audit=audit,
        commute_results=commute,
        red_flag_report=risk,
        ape_report=ape,
        tco_summary=tco,
    )
    score = ClusterScore(cluster_id="c1", profile_id="p1", passed_hard_rules=True, composite_score=82.5)
    shortlist = ShortlistItem(cluster_id="c1", status="shortlisted", user_rating=5)
    dossier = PropertyDossier(
        cluster=cluster,
        geocode=geo,
        cadastre=cadastre,
        omi_valuation=omi,
        hazard_assessment=hazard,
        neighborhood_audit=audit,
        environment_check=env,
        commute_matrix=commute,
        risk_analysis=risk,
        tco_mortgage=tco,
        cluster_score=score,
    )
    assert search_res.listings[0].portal == "subito"
    assert ctx.omi_valuation is not None
    assert profile.contract_type == "sale"
    assert shortlist.status == "shortlisted"
    assert dossier.cadastre is not None
    assert dossier.cadastre.foglio == 389


async def test_db_11_tables_and_wal_mode(db: Database, tmp_db_path: Path) -> None:
    conn = sqlite3.connect(tmp_db_path)
    try:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        assert len(tables) == 11
        assert tables == set(EXPECTED_TABLES)
    finally:
        conn.close()


async def test_db_concurrent_wal_writes_no_sqlite_busy(db: Database) -> None:
    async def writer(i: int) -> int:
        cluster_id = f"cluster-{i}"
        await db.upsert_cluster(
            PropertyCluster(
                cluster_id=cluster_id,
                contract_type="sale",
                comune="Milano",
                provincia="MI",
                min_price_eur=200000 + i * 1000,
                max_price_eur=200000 + i * 1000,
            )
        )
        lid = await db.upsert_listing(
            Listing(
                portal="subito",
                portal_listing_id=f"urn:ad:{i}",
                url=f"https://www.subito.it/appartamenti/test-{i}.htm",
                cluster_id=cluster_id,
                contract_type="sale",
                title=f"Appartamento {i}",
                price_eur=200000 + i * 1000,
                comune="Milano",
                provincia="MI",
            )
        )
        await db.set_cache(f"k:{i}", "test", "op", {"i": i}, ttl_seconds=300)
        return lid

    # 25 concurrent writers running simultaneously must complete with zero SQLITE_BUSY
    listing_ids = await asyncio.gather(*(writer(i) for i in range(25)))
    assert len(set(listing_ids)) == 25
    stats = await db.get_db_stats()
    assert stats["tables"]["listings"] == 25
    assert stats["tables"]["property_clusters"] == 25
    assert stats["tables"]["api_cache"] == 25


async def test_db_cluster_matches_idempotent_and_preserves_user_overrides(db: Database) -> None:
    await db.upsert_cluster(PropertyCluster(cluster_id="c1", comune="Milano"))
    id_a = await db.upsert_listing(
        Listing(portal="subito", portal_listing_id="a1", url="https://subito.it/a1", cluster_id="c1", comune="Milano")
    )
    id_b = await db.upsert_listing(
        Listing(portal="immobiliare", portal_listing_id="b1", url="https://immobiliare.it/b1", cluster_id="c1", comune="Milano")
    )

    # Pass reversed order (id_b, id_a) -> stored canonically as (min, max)
    await db.upsert_cluster_match("c1", id_b, id_a, 0.88, "auto_merged", {"geo": 0.9})
    # Re-upserting same pair updates confidence without duplicating
    await db.upsert_cluster_match("c1", id_a, id_b, 0.92, "auto_merged", {"geo": 0.95})
    matches = await db.get_cluster_matches("c1")
    assert len(matches) == 1
    assert matches[0]["listing_id_a"] == min(id_a, id_b)
    assert matches[0]["listing_id_b"] == max(id_a, id_b)
    assert matches[0]["confidence"] == pytest.approx(0.92)

    # User manually splits the pair -> subsequent auto_merged upsert MUST NOT overwrite user_split!
    await db.upsert_cluster_match("c1", id_a, id_b, 1.0, "user_split", {"manual": True}, force_user_override=True)
    await db.upsert_cluster_match("c1", id_a, id_b, 0.99, "auto_merged", {"geo": 1.0})
    matches_after = await db.get_cluster_matches("c1")
    assert len(matches_after) == 1
    assert matches_after[0]["match_type"] == "user_split"


async def test_db_single_flight_dataset_lock(db: Database) -> None:
    load_calls = 0

    async def lazy_load() -> str:
        nonlocal load_calls
        async with db.dataset_lock("omi_zones:MI"):
            meta = await db.get_dataset_meta("omi_zones:MI")
            if meta is not None:
                return meta["value"]
            load_calls += 1
            await asyncio.sleep(0.05)
            await db.set_dataset_meta("omi_zones:MI", "20261")
            return "20261"

    results = await asyncio.gather(*(lazy_load() for _ in range(10)))
    assert all(r == "20261" for r in results)
    assert load_calls == 1


async def test_db_api_cache_fifo_eviction_and_expired_pruning(db: Database) -> None:
    # Insert 1 expired row and 5 active rows with max_rows=3
    await db.set_cache("expired-key", "p", "op", {"v": 0}, ttl_seconds=-10, max_rows=10)
    assert await db.get_cache("expired-key") is None

    for i in range(5):
        await db.set_cache(f"key-{i}", "p", "op", {"v": i}, ttl_seconds=3600, max_rows=3)

    # Expired row pruned + oldest 2 evicted (FIFO), keeping key-2, key-3, key-4
    assert await db.get_cache("key-0") is None
    assert await db.get_cache("key-1") is None
    assert await db.get_cache("key-2") == {"v": 2}
    assert await db.get_cache("key-3") == {"v": 3}
    assert await db.get_cache("key-4") == {"v": 4}
    stats = await db.get_db_stats()
    assert stats["tables"]["api_cache"] == 3


def test_secret_redaction_url_headers_text_and_cache_key() -> None:
    raw_url = "https://maps.googleapis.com/maps/api/geocode/json?address=Milano&key=AIzaSySECRET123&token=tok999"
    clean_url = redact_url(raw_url)
    assert "AIzaSySECRET123" not in clean_url
    assert "tok999" not in clean_url
    assert "address=Milano" in clean_url
    assert "REDACTED" in clean_url

    clean_headers = redact_headers(
        {
            "Authorization": "Bearer super-secret-apify-token",
            "X-Goog-Api-Key": "AIzaSySECRET123",
            "Accept": "application/json",
        }
    )
    assert clean_headers["Authorization"] == "[REDACTED]"
    assert clean_headers["X-Goog-Api-Key"] == "[REDACTED]"
    assert clean_headers["Accept"] == "application/json"

    leaked_msg = "Failed GET https://example.com?api_key=MYKEY123 Authorization: Bearer MYTOK456"
    redacted_msg = redact_secrets(leaked_msg, extra_secrets=("EXTRA_SECRET",))
    assert "MYKEY123" not in redacted_msg
    assert "MYTOK456" not in redacted_msg

    # Cache keys MUST exclude secrets and match across different API keys
    k1 = make_cache_key("google", "geocode", "https://maps.googleapis.com/geocode?address=Milano&key=SECRET_A", {"key": "SECRET_A", "address": "Milano"})
    k2 = make_cache_key("google", "geocode", "https://maps.googleapis.com/geocode?address=Milano&key=SECRET_B", {"key": "SECRET_B", "address": "Milano"})
    assert k1 == k2
    assert "SECRET_A" not in k1
    assert "SECRET_B" not in k2


@respx.mock
async def test_http_client_redacts_errors_logs_and_validates_content_type(
    db: Database, tmp_db_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    settings = Settings(
        db_path=tmp_db_path,
        google_maps_api_key="GKEY_SUPER_SECRET_XYZ",
        apify_token="APIFY_SECRET_ABC",
    )
    respx.get("https://maps.googleapis.com/maps/api/geocode/json").mock(
        return_value=httpx.Response(403, json={"error_message": "Denied for key GKEY_SUPER_SECRET_XYZ"})
    )
    respx.get("https://re.jrc.ec.europa.eu/api/v5_3/PVcalc").mock(
        return_value=httpx.Response(200, text="<html>Maintenance</html>", headers={"Content-Type": "text/html"})
    )
    respx.get("https://api.example.com/ok").mock(
        return_value=httpx.Response(200, json={"ok": True}, headers={"Content-Type": "application/json"})
    )

    caplog.set_level(logging.DEBUG, logger="case_lombardia_mcp.http_client")
    async with HttpClient(settings=settings, db=db, host_rate_limits={}) as client:
        # 1. HTTP 403 error must redact key from exception message & logs
        with pytest.raises(RedactedHttpError) as exc_info:
            await client.get_json(
                "https://maps.googleapis.com/maps/api/geocode/json",
                params={"address": "Milano", "key": "GKEY_SUPER_SECRET_XYZ"},
                headers={"X-Goog-Api-Key": "GKEY_SUPER_SECRET_XYZ"},
            )
        assert exc_info.value.status_code == 403
        assert "GKEY_SUPER_SECRET_XYZ" not in str(exc_info.value)
        assert "GKEY_SUPER_SECRET_XYZ" not in caplog.text

        # 2. Strict Content-Type guard rejects HTML maintenance page before .json()
        with pytest.raises(RedactedHttpError, match="Content-Type"):
            await client.get_json("https://re.jrc.ec.europa.eu/api/v5_3/PVcalc")

        # 3. Valid JSON response caches cleanly in api_cache
        data1 = await client.get_json(
            "https://api.example.com/ok",
            params={"q": "milano", "token": "APIFY_SECRET_ABC"},
            cache_provider="example",
            cache_operation="ok",
            cache_ttl_seconds=300,
        )
        assert data1 == {"ok": True}
        # Second call hits cache even if mock would fail
        respx.get("https://api.example.com/ok").mock(return_value=httpx.Response(500))
        data2 = await client.get_json(
            "https://api.example.com/ok",
            params={"q": "milano", "token": "APIFY_SECRET_ABC"},
            cache_provider="example",
            cache_operation="ok",
            cache_ttl_seconds=300,
        )
        assert data2 == {"ok": True}


async def test_db_domain_crud_profiles_shortlist_seismic_and_omi(db: Database) -> None:
    # Buyer profile CRUD + single default enforcement
    p1 = await db.upsert_buyer_profile(
        BuyerProfile(profile_id="p1", name="Prima Casa", contract_type="sale", is_default=True, hard_rules={"max_price": 400000})
    )
    p2 = await db.upsert_buyer_profile(
        BuyerProfile(profile_id="p2", name="Investimento", contract_type="sale", is_default=True)
    )
    assert p1.profile_id == "p1"
    default_p = await db.get_default_buyer_profile("sale")
    assert default_p is not None
    assert default_p.profile_id == p2.profile_id
    p1_reloaded = await db.get_buyer_profile("p1")
    assert p1_reloaded is not None
    assert p1_reloaded.is_default is False

    # Shortlist & snapshots
    await db.upsert_cluster(PropertyCluster(cluster_id="c-sl", comune="Milano", min_price_eur=300000, max_price_eur=320000))
    lid = await db.upsert_listing(
        Listing(portal="subito", portal_listing_id="sl-1", url="https://subito.it/sl-1", cluster_id="c-sl", price_eur=300000, comune="Milano")
    )
    await db.add_listing_snapshot(listing_id=lid, price_eur=300000, prev_price_eur=320000, condo_fees_monthly=150, status="active")
    drops = await db.list_price_drops()
    assert len(drops) == 1
    assert drops[0]["price_delta_eur"] == -20000.0
    sl = await db.upsert_shortlist_item(ShortlistItem(cluster_id="c-sl", status="visited", user_rating=4, notes="Luminoso"))
    assert sl.status == "visited"
    assert sl.user_rating == 4

    # Seismic & OMI tables
    n_seis = await db.replace_seismic_comuni(
        [{"cod_istat": "015146", "comune": "Milano", "provincia": "MI", "zona_sismica": "3", "ag_max": 0.054655}],
        source_version="test-v1",
    )
    assert n_seis == 1
    assert (await db.get_seismic_by_istat("015146"))["zona_sismica"] == "3"
    assert (await db.find_seismic_by_comune("milano", "MI"))["cod_istat"] == "015146"

    n_zones = await db.replace_omi_zones_for_province(
        "MI",
        "20261",
        [
            {
                "codice_catastale": "F205",
                "zona": "B12",
                "comune": "Milano",
                "fascia": "B",
                "min_lat": 45.45,
                "max_lat": 45.48,
                "min_lon": 9.17,
                "max_lon": 9.21,
                "geometry_json": {"type": "Polygon", "coordinates": [[[9.17, 45.45], [9.21, 45.45], [9.21, 45.48], [9.17, 45.48], [9.17, 45.45]]]},
            }
        ],
    )
    assert n_zones == 1
    assert await db.has_omi_zones_for_province("MI") is True
    bbox_hits = await db.query_omi_zones_by_bbox(45.4642, 9.1900, prov_omi="MI")
    assert len(bbox_hits) == 1
    assert bbox_hits[0]["zona"] == "B12"

    n_q = await db.replace_omi_quotations(
        "20261",
        [
            {
                "codice_catastale": "F205",
                "comune": "Milano",
                "provincia": "MI",
                "zona": "B12",
                "destinazione": "Residenziale",
                "tipologia": "Abitazioni civili",
                "stato_conservativo": "NORMALE",
                "stato_prevalente": True,
                "compr_min": 8700.0,
                "compr_max": 11400.0,
            }
        ],
    )
    assert n_q == 1
    q_hits = await db.query_omi_quotations(codice_catastale="F205", zona="B12")
    assert len(q_hits) == 1
    assert q_hits[0]["compr_min"] == 8700.0


def test_lombardia_full_province_names_climatic_and_omi() -> None:
    """CR-5: get_climatic_zone and to_omi_province normalize full province names via resolve_province."""
    assert get_climatic_zone("SONDRIO") == "F"
    assert get_climatic_zone("Sondrio") == "F"
    assert get_climatic_zone("Milano") == "E"
    assert get_climatic_zone("Monza e della Brianza") == "E"
    assert to_omi_province("Milano") == "MI"
    assert to_omi_province("Monza e della Brianza") == "MI"
    assert to_omi_province("SONDRIO") == "SO"
    with pytest.raises(ValueError, match="Unknown Lombardia province"):
        to_omi_province("Roma")


async def test_db_upsert_preserves_coord_precision_when_coords_null(db: Database) -> None:
    """CR-11: upsert_cluster and upsert_listing preserve coord_precision when incoming lat/lon are NULL."""
    await db.upsert_cluster(
        PropertyCluster(
            cluster_id="c-prec",
            comune="Milano",
            lat=45.4642,
            lon=9.1900,
            coord_precision="exact",
        )
    )
    # Re-upsert with NULL coordinates and default coord_precision='none'
    await db.upsert_cluster(
        PropertyCluster(
            cluster_id="c-prec",
            comune="Milano",
            lat=None,
            lon=None,
            coord_precision="none",
        )
    )
    cl = await db.get_cluster("c-prec", include_listings=False)
    assert cl is not None
    assert cl.lat == pytest.approx(45.4642)
    assert cl.lon == pytest.approx(9.1900)
    assert cl.coord_precision == "exact"

    # Re-upsert with new non-null coords DOES update coord_precision
    await db.upsert_cluster(
        PropertyCluster(
            cluster_id="c-prec",
            comune="Milano",
            lat=45.4700,
            lon=9.1950,
            coord_precision="approximate",
        )
    )
    cl2 = await db.get_cluster("c-prec", include_listings=False)
    assert cl2 is not None
    assert cl2.coord_precision == "approximate"

    # Same guard for upsert_listing
    lid = await db.upsert_listing(
        Listing(
            portal="subito",
            portal_listing_id="prec-1",
            url="https://www.subito.it/appartamenti/prec-1.htm",
            cluster_id="c-prec",
            comune="Milano",
            lat=45.4642,
            lon=9.1900,
            coord_precision="exact",
        )
    )
    await db.upsert_listing(
        Listing(
            portal="subito",
            portal_listing_id="prec-1",
            url="https://www.subito.it/appartamenti/prec-1.htm",
            cluster_id="c-prec",
            comune="Milano",
            lat=None,
            lon=None,
            coord_precision="none",
        )
    )
    stored_l = await db.get_listing(lid)
    assert stored_l is not None
    assert stored_l.lat == pytest.approx(45.4642)
    assert stored_l.lon == pytest.approx(9.1900)
    assert stored_l.coord_precision == "exact"


# ----------------------------------------------------------------------
# Wave 1 Deep Fix Pass Regression & Coverage Tests
# ----------------------------------------------------------------------


def test_config_validation_user_agent_and_dead_exports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CORE-14 & DRIFT-14: finite-positive validation, USER_AGENT alignment, real timeout fields."""
    expected_ua = f"case-lombardia-mcp/{__version__}"
    assert expected_ua == USER_AGENT
    assert not hasattr(config_mod, "EXCLUDED_SCOPE_REPOS")
    assert not hasattr(config_mod, "get_settings")

    s = Settings()
    assert s.http_timeout_s == DEFAULT_HTTP_TIMEOUT_S
    assert s.idrogeo_inner_timeout_s == IDROGEO_INNER_TIMEOUT_S
    assert s.overpass_total_budget_s == OVERPASS_TOTAL_BUDGET_S

    for bad in (float("nan"), float("inf"), float("-inf"), 0.0, -2.5):
        with pytest.raises(ValidationError):
            Settings(apify_max_charge_usd=bad)
        with pytest.raises(ValidationError):
            Settings(http_timeout_s=bad)
        with pytest.raises(ValidationError):
            Settings(idrogeo_inner_timeout_s=bad)
        with pytest.raises(ValidationError):
            Settings(overpass_total_budget_s=bad)

    for raw_bad in ("nan", "inf", "-inf", "0", "-1"):
        monkeypatch.setenv("APIFY_MAX_CHARGE_USD", raw_bad)
        with pytest.raises(ValidationError):
            Settings.from_env()


def test_resolve_province_rejects_non_lombardia_and_handles_prefixes() -> None:
    """CORE-1 & TM-20: non-Lombardia 2-letter codes return None; prefixes & MB aliases work."""
    for non_lom in ("TO", "NO", "MO", "RE", "LE", "VI", "NA", "RI", "RM", "GE", "FI", "BO"):
        assert resolve_province(non_lom) is None, f"Unexpected match for {non_lom!r}"
        assert resolve_province(non_lom.lower()) is None

    with pytest.raises(ValueError, match="Unknown Lombardia province"):
        to_omi_province("TO")
    assert get_climatic_zone("RI") == "E"  # Must NOT match Sondrio (Zone F)!

    assert resolve_province("Provincia di Milano") == PROVINCES["MI"]
    assert resolve_province("Città Metropolitana di Milano") == PROVINCES["MI"]
    assert resolve_province("Citta metropolitana di Milano") == PROVINCES["MI"]
    assert resolve_province("Provincia di Monza e della Brianza") == PROVINCES["MB"]
    assert resolve_province("Monza") == PROVINCES["MB"]
    assert resolve_province("Brianza") == PROVINCES["MB"]
    assert resolve_province("Monza Brianza") == PROVINCES["MB"]
    assert resolve_province("Monza e Brianza") == PROVINCES["MB"]
    assert resolve_province("Provincia di Sondrio") == PROVINCES["SO"]
    assert resolve_province("Berg") == PROVINCES["BG"]
    assert resolve_province("Mil") is None  # < 4 chars prefix must NOT match

    # Offline Lombardia municipality seed lookup (accent- & case-insensitive)
    assert lookup_lombardia_comune("Salò") == ("BS", "017170")
    assert lookup_lombardia_comune("SALÒ") == ("BS", "017170")
    assert lookup_lombardia_comune("salo") == ("BS", "017170")
    assert lookup_lombardia_comune("Salò", provincia="BS") == ("BS", "017170")
    assert lookup_lombardia_comune("Salò", provincia="MI") is None
    assert lookup_lombardia_comune("Milano") == ("MI", "015146")
    assert lookup_lombardia_comune("Roma") is None


def test_shared_utils_istat_floor_ape_and_risk_tiers() -> None:
    """DRIFT-4, PI-3, PI-6, PI-7, TM-13, TM-21: canonical shared utilities."""
    assert strip_accents("Salò Cantù Bascapè") == "Salo Cantu Bascape"
    assert fold_italian("  SALÒ  ") == fold_italian("Salò") == fold_italian("salo") == "salo"

    # normalize_istat_code
    assert normalize_istat_code("") is None
    assert normalize_istat_code("   ") is None
    assert normalize_istat_code("000000") is None
    assert normalize_istat_code("03000000") is None
    assert normalize_istat_code("abc123") is None
    assert normalize_istat_code(True) is None
    assert normalize_istat_code(float("nan")) is None
    assert normalize_istat_code("15146") == "015146"
    assert normalize_istat_code(15146) == "015146"
    assert normalize_istat_code("03015146") == "015146"
    assert normalize_istat_code("017170") == "017170"

    # normalize_floor
    assert normalize_floor("-1") == (-1.0, False)
    assert normalize_floor("Piano -1") == (-1.0, False)
    assert normalize_floor("-2") == (-2.0, False)
    assert normalize_floor("S-1") == (-1.0, False)
    assert normalize_floor("S2") == (-2.0, False)
    assert normalize_floor(True) == (None, False)
    assert normalize_floor(False) == (None, False)
    assert normalize_floor(float("nan")) == (None, False)
    assert normalize_floor(float("inf")) == (None, False)
    assert normalize_floor("Attico con terrazzo") == (None, True)
    assert normalize_floor("5 su 5") == (5.0, True)
    assert normalize_floor("Piano 3 di 6") == (3.0, False)
    assert normalize_floor("Piano terra") == (0.0, False)
    assert normalize_floor("Rialzato") == (0.5, False)
    assert normalize_floor("Ammezzato") == (0.7, False)
    assert normalize_floor("Mezzanino") == (0.7, False)
    assert normalize_floor("Quarto piano") == (4.0, False)
    assert normalize_floor("-6") == (None, False)
    assert normalize_floor(41) == (None, False)

    # normalize_ape_class & ENERGY_CLASS_ORDER
    assert ENERGY_CLASS_ORDER["A4"] == 0
    assert ENERGY_CLASS_ORDER["A2"] == 2
    assert ENERGY_CLASS_ORDER["A1"] == 3
    assert ENERGY_CLASS_ORDER["G"] == 9
    assert normalize_ape_class("A+") == "A2"
    assert normalize_ape_class("Classe energetica A+") == "A2"
    assert normalize_ape_class("A") == "A1"
    assert normalize_ape_class("Classe A") == "A1"
    assert normalize_ape_class("Classe A4") == "A4"
    assert normalize_ape_class("g (290 kWh/m2a)") == "G"
    assert normalize_ape_class("APE: C") == "C"
    assert normalize_ape_class("Da redigere a cura del venditore") is None
    assert normalize_ape_class("A cura del proprietario") is None
    for rejected in (
        "ESENTE",
        "Non soggetto",
        "Escluso",
        "In corso",
        "Da definire",
        "Da certificare",
        "In attesa di certificazione",
        "NC",
        "N/D",
    ):
        assert normalize_ape_class(rejected) is None, f"Should reject {rejected!r}"

    # dedupe_preserve & risk tiers
    assert dedupe_preserve(["a", "", "b", "a", "c"]) == ["a", "b", "c"]
    assert TIER_RANK["very_high"] > TIER_RANK["high"] > TIER_RANK["moderate"] > TIER_RANK["low"]
    assert seismic_to_tier("1") == "very_high"
    assert seismic_to_tier("2") == "high"
    assert seismic_to_tier("3") == "moderate"
    assert seismic_to_tier("4") == "low"
    assert seismic_to_tier(None) == "unknown"
    assert combine_risk_tiers("low", "high") == "high"
    assert combine_risk_tiers("unknown", "moderate") == "moderate"


def test_geo_math_null_feature_geometry_and_polyline_distance() -> None:
    """CORE-16 & TM-15: null GeoJSON Feature geometry & polyline distance math."""
    null_feat: dict[str, object] = {"type": "Feature", "geometry": None, "properties": {}}
    assert point_in_geojson(45.4642, 9.1900, null_feat) is False
    with pytest.raises(ValueError, match="null or invalid"):
        geojson_bbox(null_feat)

    # E-W segment along lat 45.4642 from lon 9.18 to lon 9.20; query point at midpoint lat +0.001 (~111m N)
    d_mid = point_to_segment_distance_m(45.4652, 9.1900, 45.4642, 9.1800, 45.4642, 9.2000)
    assert 105.0 < d_mid < 118.0

    # Query point right on segment -> 0m
    assert point_to_segment_distance_m(45.4642, 9.1900, 45.4642, 9.1800, 45.4642, 9.2000) < 0.01

    # Degenerate zero-length segment -> equals Haversine within 0.5%
    d_deg = point_to_segment_distance_m(45.46410, 9.19192, 45.46745, 9.18955, 45.46745, 9.18955)
    d_hav = haversine_m(45.46410, 9.19192, 45.46745, 9.18955)
    assert abs(d_deg - d_hav) / d_hav < 0.005

    # Polyline with Overpass-style dicts and (lat, lon) tuples
    poly_dicts = [
        {"lat": 45.4642, "lon": 9.1800},
        {"lat": 45.4642, "lon": 9.2000},
        {"lat": 45.4700, "lon": 9.2000},
    ]
    poly_tuples = [(p["lat"], p["lon"]) for p in poly_dicts]
    assert math.isclose(
        point_to_polyline_distance_m(45.4652, 9.1900, poly_dicts),
        point_to_polyline_distance_m(45.4652, 9.1900, poly_tuples),
        rel_tol=1e-9,
    )
    assert point_to_polyline_distance_m(45.4652, 9.1900, poly_dicts) == pytest.approx(d_mid)
    assert point_to_polyline_distance_m(45.46410, 9.19192, [(45.46745, 9.18955)]) == pytest.approx(d_hav)
    with pytest.raises(ValueError, match="empty"):
        point_to_polyline_distance_m(45.4642, 9.1900, [])


def test_models_new_fields_and_search_query_bounds() -> None:
    """DRIFT-1, DRIFT-9, DRIFT-13, CORE-12, TM-9: model contracts."""
    pt: SearchPropertyType = "all"
    q = SearchQuery(property_type=pt, limit=50, offset=10)
    assert q.property_type == "all"
    with pytest.raises(ValidationError):
        SearchQuery(limit=0)
    with pytest.raises(ValidationError):
        SearchQuery(limit=501)
    with pytest.raises(ValidationError):
        SearchQuery(offset=-1)

    audit = NeighborhoodAudit(lat=45.4642, lon=9.1900, rated_places=[{"name": "Bar", "rating": 4.6}])
    assert audit.rated_places[0]["rating"] == 4.6
    omi = OmiValuation(semestre="20261", contract_type="rent")
    assert omi.contract_type == "rent"


async def test_db_unicode_folding_active_only_pagination_and_empty_replace(db: Database) -> None:
    """CORE-3, CORE-9, CORE-12, CORE-13, CORE-18, CORE-19, DRIFT-9, TM-5."""
    # CORE-3: Unicode py_fold across seismic, OMI, clusters, and listings
    await db.replace_seismic_comuni(
        [{"cod_istat": "017170", "comune": "Salò", "provincia": "BS", "zona_sismica": "2", "ag_max": 0.1617}],
        source_version="dpc-2025",
    )
    for variant in ("Salò", "SALÒ", "salo", "SALO"):
        hit = await db.find_seismic_by_comune(variant, "BS")
        assert hit is not None
        assert hit["cod_istat"] == "017170"

    await db.replace_omi_quotations(
        "20261",
        [
            {
                "codice_catastale": "H717",
                "codice_istat": "017170",
                "comune": "Salò",
                "provincia": "BS",
                "zona": "B1",
                "destinazione": "Residenziale",
                "tipologia": "Abitazioni civili",
                "stato_conservativo": "NORMALE",
                "compr_min": 2500.0,
                "compr_max": 3500.0,
            }
        ],
    )
    for variant in ("Salò", "SALÒ", "salo"):
        rows = await db.query_omi_quotations(comune=variant)
        assert len(rows) == 1
        assert rows[0]["codice_catastale"] == "H717"

    # TM-5: upsert_omi_quotations preserves existing comune/provincia/istat against Belfiore-shaped overwrites
    await db.upsert_omi_quotations(
        [
            {
                "semestre": "20261",
                "codice_catastale": "H717",
                "codice_istat": "",
                "comune": "H717",
                "provincia": "",
                "zona": "B1",
                "destinazione": "Residenziale",
                "tipologia": "Abitazioni civili",
                "stato_conservativo": "NORMALE",
                "compr_min": 2600.0,
                "compr_max": 3600.0,
            }
        ]
    )
    updated_q = await db.query_omi_quotations(codice_catastale="H717", zona="B1")
    assert len(updated_q) == 1
    assert updated_q[0]["comune"] == "Salò"
    assert updated_q[0]["provincia"] == "BS"
    assert updated_q[0]["codice_istat"] == "017170"
    assert updated_q[0]["compr_min"] == 2600.0

    # CORE-13: empty replace_* batches raise ValueError and preserve existing rows & metadata
    with pytest.raises(ValueError, match="empty row batch"):
        await db.replace_seismic_comuni([], source_version="bad")
    assert await db.count_seismic_comuni() == 1
    assert (await db.get_dataset_meta("seismic_comuni"))["value"] == "dpc-2025"

    await db.replace_omi_zones_for_province(
        "MI",
        "20261",
        [
            {
                "codice_catastale": "F205",
                "zona": "B12",
                "comune": "Milano",
                "min_lat": 45.45,
                "max_lat": 45.48,
                "min_lon": 9.17,
                "max_lon": 9.21,
                "geometry_json": {"type": "Polygon", "coordinates": [[[9.17, 45.45], [9.21, 45.45], [9.21, 45.48], [9.17, 45.48], [9.17, 45.45]]]},
            }
        ],
    )
    with pytest.raises(ValueError, match="empty row batch"):
        await db.replace_omi_zones_for_province("MI", "20262", [])
    with pytest.raises(ValueError, match="empty row batch"):
        await db.replace_omi_zones_for_comune("F205", "MI", "20262", [])
    with pytest.raises(ValueError, match="empty row batch"):
        await db.replace_omi_quotations("20261", [])
    assert await db.has_omi_zones_for_province("MI") is True
    assert await db.count_omi_quotations() == 1

    # CORE-19: get_omi_zone strips whitespace before upper()
    zone_hit = await db.get_omi_zone(" f205 ", " b12 ", " 20261 ")
    assert zone_hit is not None
    assert zone_hit["zona"] == "B12"

    # CORE-9: active_only on list_clusters & Unicode comune match
    await db.upsert_cluster(PropertyCluster(cluster_id="c-act", comune="Salò", provincia="BS", active_listing_cnt=2))
    await db.upsert_cluster(PropertyCluster(cluster_id="c-rem", comune="Salò", provincia="BS", active_listing_cnt=0))
    all_salo = await db.list_clusters(comune="SALÒ", include_listings=False)
    active_salo = await db.list_clusters(comune="salo", active_only=True, include_listings=False)
    assert {c.cluster_id for c in all_salo} == {"c-act", "c-rem"}
    assert [c.cluster_id for c in active_salo] == ["c-act"]

    # CORE-18 & DRIFT-9: upsert_listing clears removed_at on re-ingestion and reads back initial_price_eur & red_flags
    rf = RedFlag(code="ASTA_GIUDIZIARIA", category="legal", severity="CRITICAL", matched_phrase="asta")
    lid = await db.upsert_listing(
        Listing(
            portal="subito",
            portal_listing_id="salo-1",
            url="https://subito.it/salo-1",
            cluster_id="c-act",
            comune="Salò",
            price_eur=250000.0,
        ),
        red_flags=[rf],
    )
    assert await db.mark_listing_removed(listing_id=lid) is True
    raw_removed = await db.get_listing_by_portal_id("subito", "salo-1")
    assert raw_removed is not None
    assert raw_removed["removed_at"] is not None

    # Re-ingest as active with lower price -> removed_at cleared, initial_price_eur preserved, red_flags readable!
    await db.upsert_listing(
        Listing(
            portal="subito",
            portal_listing_id="salo-1",
            url="https://subito.it/salo-1",
            cluster_id="c-act",
            status="active",
            comune="Salò",
            price_eur=230000.0,
        )
    )
    raw_relisted = await db.get_listing_by_portal_id("subito", "salo-1")
    assert raw_relisted is not None
    assert raw_relisted["removed_at"] is None
    reloaded = await db.get_listing(lid)
    assert reloaded is not None
    assert reloaded.price_eur == 230000.0
    assert reloaded.initial_price_eur == 250000.0
    assert len(reloaded.red_flags) == 1
    assert reloaded.red_flags[0].code == "ASTA_GIUDIZIARIA"
    assert len(await db.list_listings(comune="SALÒ")) == 1

    # CORE-12: pagination bounds validation
    for bad_limit in (0, -1, -100):
        with pytest.raises(ValueError, match="limit"):
            await db.list_clusters(limit=bad_limit)
        with pytest.raises(ValueError, match="limit"):
            await db.list_listings(limit=bad_limit)
        with pytest.raises(ValueError, match="limit"):
            await db.list_price_drops(limit=bad_limit)
        with pytest.raises(ValueError, match="limit"):
            await db.list_shortlist_items(limit=bad_limit)
    with pytest.raises(ValueError, match="offset"):
        await db.list_clusters(offset=-1)
    with pytest.raises(ValueError, match="offset"):
        await db.list_listings(offset=-1)
    with pytest.raises(ValueError, match="offset"):
        await db.list_price_drops(offset=-1)
    with pytest.raises(ValueError, match="offset"):
        await db.list_shortlist_items(offset=-1)


async def test_db_cancelled_write_serialization_and_safe_rollback(db: Database) -> None:
    """CORE-5: threading.Lock protects concurrent writes after CancelledError & rollback checks in_transaction."""
    started = threading.Event()
    release = threading.Event()

    def slow_write(conn: sqlite3.Connection) -> None:
        conn.execute(
            "INSERT INTO dataset_meta (key, value, updated_at) VALUES ('k1', 'v1', '2026-01-01')"
        )
        started.set()
        release.wait(timeout=2.0)

    task1 = asyncio.create_task(db._run_write(slow_write))
    await asyncio.to_thread(started.wait, 2.0)
    task1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task1

    # Immediately launch a second write while thread 1 is still finishing its transaction
    task2 = asyncio.create_task(db.set_dataset_meta("k2", "v2"))
    await asyncio.sleep(0.05)
    release.set()
    await task2

    assert (await db.get_dataset_meta("k1")) is not None
    assert (await db.get_dataset_meta("k2"))["value"] == "v2"

    # Safe rollback: if callback already ended transaction before raising, original error is preserved
    def already_rolled_back(conn: sqlite3.Connection) -> None:
        conn.execute("ROLLBACK;")
        raise RuntimeError("boom-after-rollback")

    with pytest.raises(RuntimeError, match="boom-after-rollback"):
        await db._run_write(already_rolled_back)


def test_http_redaction_userinfo_encoded_secrets_and_error_url() -> None:
    """CORE-10: redact userinfo, extra_secrets in URLs/errors, and URL-encoded secret variants."""
    secret = "my+sec/ret=123&4"
    url_with_creds = (
        f"https://alice:superpass@api.example.com:8443/v1/{secret}/items"
        f"?q=milano&custom=my%2Bsec%2Fret%3D123%264&key=K999"
    )
    cleaned = redact_url(url_with_creds, extra_secrets=(secret,))
    assert "alice" not in cleaned
    assert "superpass" not in cleaned
    assert secret not in cleaned
    assert "my%2Bsec%2Fret%3D123%264" not in cleaned
    assert "K999" not in cleaned
    assert "api.example.com:8443" in cleaned
    assert "q=milano" in cleaned

    err = RedactedHttpError(
        f"Failed calling {url_with_creds}",
        status_code=500,
        url=url_with_creds,
        extra_secrets=(secret,),
    )
    assert "superpass" not in err.url
    assert secret not in err.url
    assert "my%2Bsec%2Fret%3D123%264" not in err.url
    assert secret not in str(err)
    assert "my%2Bsec%2Fret%3D123%264" not in str(err)


@respx.mock
async def test_http_client_cache_validator_status_guard_methods_and_rate_limiter(
    db: Database, tmp_db_path: Path
) -> None:
    """CORE-11, CORE-19, CORE-20, TM-2, DRIFT-14: cache_validator, >=400 guard, post/text/bytes, rate limiter."""
    settings = Settings(
        db_path=tmp_db_path,
        http_timeout_s=7.5,
        google_maps_api_key="GKEY+ENCODE/TEST=99",
    )
    async with HttpClient(settings=settings, db=db, host_rate_limits={}) as client:
        assert client._default_timeout == 7.5

        # 1. HTTP >= 400 with raise_for_status=False must NEVER be cached
        route_400 = respx.get("https://api.example.com/err").mock(
            return_value=httpx.Response(429, json={"error": "rate_limited"})
        )
        res_429 = await client.get_json(
            "https://api.example.com/err",
            cache_provider="test",
            cache_operation="err",
            cache_ttl_seconds=3600,
            raise_for_status=False,
        )
        assert res_429 == {"error": "rate_limited"}
        await client.get_json(
            "https://api.example.com/err",
            cache_provider="test",
            cache_operation="err",
            cache_ttl_seconds=3600,
            raise_for_status=False,
        )
        assert route_400.call_count == 2  # Not cached!

        # 2. HTTP 200 error payload rejected by cache_validator must NEVER be cached
        route_val = respx.get("https://api.example.com/gmaps").mock(
            return_value=httpx.Response(200, json={"status": "OVER_QUERY_LIMIT"})
        )
        res_denied = await client.get_json(
            "https://api.example.com/gmaps",
            cache_provider="gmaps",
            cache_operation="geo",
            cache_ttl_seconds=3600,
            cache_validator=lambda d: isinstance(d, dict) and d.get("status") == "OK",
        )
        assert res_denied["status"] == "OVER_QUERY_LIMIT"
        await client.get_json(
            "https://api.example.com/gmaps",
            cache_provider="gmaps",
            cache_operation="geo",
            cache_ttl_seconds=3600,
            cache_validator=lambda d: isinstance(d, dict) and d.get("status") == "OK",
        )
        assert route_val.call_count == 2

        # 3. post_json with cache_validator caches valid payloads and skips invalid ones
        route_post = respx.post("https://api.example.com/overpass").mock(
            return_value=httpx.Response(200, json={"elements": [{"id": 1}]})
        )
        p1 = await client.post_json(
            "https://api.example.com/overpass",
            json_body={"q": "test"},
            cache_provider="osm",
            cache_operation="post",
            cache_ttl_seconds=3600,
            cache_validator=lambda d: isinstance(d, dict) and "elements" in d,
        )
        p2 = await client.post_json(
            "https://api.example.com/overpass",
            json_body={"q": "test"},
            cache_provider="osm",
            cache_operation="post",
            cache_ttl_seconds=3600,
            cache_validator=lambda d: isinstance(d, dict) and "elements" in d,
        )
        assert p1 == p2 == {"elements": [{"id": 1}]}
        assert route_post.call_count == 1

        # 4. get_text caches valid text and skips HTTP >= 400 or failed validator
        route_txt = respx.get("https://api.example.com/wms").mock(
            return_value=httpx.Response(200, text="<html>OK</html>")
        )
        t1 = await client.get_text(
            "https://api.example.com/wms",
            cache_provider="wms",
            cache_operation="gfi",
            cache_ttl_seconds=3600,
            cache_validator=lambda s: "OK" in s,
        )
        t2 = await client.get_text(
            "https://api.example.com/wms",
            cache_provider="wms",
            cache_operation="gfi",
            cache_ttl_seconds=3600,
            cache_validator=lambda s: "OK" in s,
        )
        assert t1 == t2 == "<html>OK</html>"
        assert route_txt.call_count == 1

        # 5. get_bytes returns raw bytes and redacts errors
        respx.get("https://api.example.com/file.gz").mock(
            return_value=httpx.Response(200, content=b"\x1f\x8brawbytes")
        )
        assert await client.get_bytes("https://api.example.com/file.gz") == b"\x1f\x8brawbytes"

        # 6. Transport error redacts raw + URL-encoded secrets & userinfo
        respx.get("https://api.example.com/down").mock(
            side_effect=httpx.ConnectError(
                "Connection failed to https://u:p@api.example.com/down?x=GKEY%2BENCODE%2FTEST%3D99"
            )
        )
        with pytest.raises(RedactedHttpError) as exc_info:
            await client.get_json("https://u:p@api.example.com/down")
        assert "GKEY+ENCODE/TEST=99" not in str(exc_info.value)
        assert "GKEY%2BENCODE%2FTEST%3D99" not in str(exc_info.value)
        assert "u:p@" not in str(exc_info.value)
        assert "u:p@" not in exc_info.value.url

        # 7. CORE-19: _parse_json_response handles unbound httpx.Response without RuntimeError
        unbound_resp = httpx.Response(
            200, json={"unbound": True}, headers={"Content-Type": "application/json"}
        )
        assert (
            client._parse_json_response(
                unbound_resp,
                url="https://api.example.com/unbound",
                allow_text_plain_json=False,
                raise_for_status=True,
            )
            == {"unbound": True}
        )

    # 8. HostRateLimiter enforces minimum spacing between requests to same host
    limiter = HostRateLimiter({"slow.example.com": 0.08})
    t_start = time.monotonic()
    await limiter.acquire("slow.example.com")
    await limiter.acquire("SLOW.EXAMPLE.COM")
    elapsed = time.monotonic() - t_start
    assert elapsed >= 0.065


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Piano 2 - 3", (2.0, False)),
        ("1 - 2", (1.0, False)),
        ("-1", (-1.0, False)),
        ("Piano -1", (-1.0, False)),
        ("(-1)", (-1.0, False)),
        ("Piano: -1", (-1.0, False)),
        ("Piano:-1", (-1.0, False)),
        ("Piano 2 - 3 ultimo", (2.0, True)),
    ],
)
def test_r2_3_normalize_floor_range_vs_negative_floors(
    raw: str, expected: tuple[float | None, bool]
) -> None:
    """R2-3: Floor ranges ('Piano 2 - 3', '1 - 2') parse as positive floors while negative floors remain negative."""
    assert normalize_floor(raw) == expected


# ----------------------------------------------------------------------
# Round 3 Core Deep Fix Tests (RED -> GREEN)
# ----------------------------------------------------------------------


def test_r3c16_lombardia_comuni_index_decodes_utf8_bom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R3C-16: _lombardia_comuni_index decodes bundled CSV with utf-8-sig so BOM does not break headers."""
    from case_lombardia_mcp import lombardia as lombardia_mod

    bom_csv = (
        "\ufeffcod_istat,comune,provincia,zona_sismica,ag_max,source_version\n"
        "015146,Milano,MI,3,0.054655,test\n"
        "017170,Salò,BS,2,0.161725,test\n"
    ).encode("utf-8")
    gz_bytes = gzip.compress(bom_csv)

    class _FakeResource:
        def joinpath(self, _name: str) -> _FakeResource:
            return self

        def read_bytes(self) -> bytes:
            return gz_bytes

    lombardia_mod._lombardia_comuni_index.cache_clear()
    monkeypatch.setattr(lombardia_mod, "files", lambda _pkg: _FakeResource())
    try:
        assert lookup_lombardia_comune("Milano") == ("MI", "015146")
        assert lookup_lombardia_comune("salo") == ("BS", "017170")
    finally:
        lombardia_mod._lombardia_comuni_index.cache_clear()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Piano 2° - 3°", (2.0, False)),
        ("1° - 2°", (1.0, False)),
        ("3° piano - 2 livelli", (3.0, False)),
        ("Attico - 2 livelli", (None, True)),
        ("Piano 2°-3°", (2.0, False)),
        ("Piano 2° -3°", (2.0, False)),
        ("-1", (-1.0, False)),
        ("Piano -1", (-1.0, False)),
        ("(-1)", (-1.0, False)),
        ("Piano: -1", (-1.0, False)),
        ("Piano:-1", (-1.0, False)),
    ],
)
def test_r3c4_normalize_floor_duplex_and_attic_ranges(
    raw: str, expected: tuple[float | None, bool]
) -> None:
    """R3C-4: Ordinal/multi-level floor ranges must not parse as negative basements."""
    assert normalize_floor(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("G >= 175 kWh/m² anno", "G"),
        ("G ≥ 175 kWh/m2a", "G"),
        ("F - ≥ 160 kWh/m² anno", "F"),
        ("A4 <= 15 kWh/m² anno", "A4"),
        ("B < 45 kWh/m2a", "B"),
        ("Da redigere a cura del venditore", None),
    ],
)
def test_r3c5_normalize_ape_class_comparison_operators(
    raw: str, expected: str | None
) -> None:
    """R3C-5: APE strings with >=, <=, ≥, ≤, <, > before kWh metric parse cleanly."""
    assert normalize_ape_class(raw) == expected


def test_r3c14_pick_arcgis_attr_null_shadowing_and_target_normalization() -> None:
    """R3C-14: Null/None DB columns never shadow non-null aliases and targets are normalized."""
    attrs = {
        "CLASSE_FATTIBILITA": "Null",
        "Classe fattibilità": "Classe 3",
        "EFFETTI_SCENARIO": None,
        "Effetti scenario": "  ",
        "EFFETTI_LOC": "Amplificazione litologica",
        "COD_ISTAT": 15146,
    }
    assert pick_arcgis_attr(attrs, "CLASSE_FATTIBILITA") == "Classe 3"
    assert pick_arcgis_attr(attrs, "Classe fattibilità") == "Classe 3"
    assert pick_arcgis_attr(attrs, "classe fattibilita") == "Classe 3"
    assert pick_arcgis_attr(attrs, "EFFETTI_SCENARIO", "EFFETTI_LOC") == "Amplificazione litologica"
    assert pick_arcgis_attr(attrs, "COD_ISTAT") == 15146
    assert pick_arcgis_attr({"a": "<Null>", "A": "N/A"}, "a") is None


def test_r3d2_r3d8_search_query_validation_and_cap_extraction() -> None:
    """R3D-2 & R3D-8: SearchQuery validates coords/radius and Listing/PropertyCluster extract CAP."""
    # Valid coordinates & radius
    q_ok = SearchQuery(lat=45.4642, lon=9.1900, radius_m=1500)
    assert q_ok.lat == pytest.approx(45.4642)
    assert q_ok.lon == pytest.approx(9.1900)
    assert q_ok.radius_m == 1500

    # One-sided lat/lon
    with pytest.raises(ValidationError, match="Both lat and lon"):
        SearchQuery(lat=45.4642)
    with pytest.raises(ValidationError, match="Both lat and lon"):
        SearchQuery(lon=9.1900)

    # Swapped / out-of-Lombardia / NaN / Inf coords
    with pytest.raises(ValidationError, match="swapped"):
        SearchQuery(lat=9.1900, lon=45.4642)
    with pytest.raises(ValidationError, match="outside Lombardia"):
        SearchQuery(lat=41.9028, lon=12.4964)
    with pytest.raises(ValidationError):
        SearchQuery(lat=float("nan"), lon=9.1900)
    with pytest.raises(ValidationError):
        SearchQuery(lat=45.4642, lon=float("inf"))

    # Invalid radius_m (<= 0, bool, non-finite)
    for bad_r in (0, -100, True, False):
        with pytest.raises(ValidationError):
            SearchQuery(radius_m=bad_r)  # type: ignore[arg-type]

    # R3D-8: CAP extraction on Listing and PropertyCluster
    l_with_cap = Listing(
        portal="subito",
        portal_listing_id="cap-1",
        url="https://subito.it/cap-1",
        address_raw="Via Torino 12, 20123 Milano",
    )
    assert l_with_cap.cap == "20123"

    l_no_cap = Listing(
        portal="subito",
        portal_listing_id="cap-2",
        url="https://subito.it/cap-2",
        address_raw="Via Brera 10, Milano",
    )
    assert l_no_cap.cap is None

    l_explicit_cap = Listing(
        portal="subito",
        portal_listing_id="cap-3",
        url="https://subito.it/cap-3",
        cap=" 20121 ",
        address_raw="Via Brera 10",
    )
    assert l_explicit_cap.cap == "20121"

    cl_from_addr = PropertyCluster(
        cluster_id="c-cap-1",
        canonical_address="Corso Garibaldi 45 - 24122 Bergamo",
    )
    assert cl_from_addr.cap == "24122"

    cl_from_listings = PropertyCluster(
        cluster_id="c-cap-2",
        listings=[
            Listing(
                portal="immobiliare",
                portal_listing_id="cap-mn",
                url="https://immobiliare.it/cap-mn",
                address_raw="Via Roma 1, 46100 Mantova MN",
            )
        ],
    )
    assert cl_from_listings.cap == "46100"


@respx.mock
async def test_r3c2_r3c3_r3c16_http_cache_key_redaction_and_timeout_validation(
    db: Database, tmp_db_path: Path
) -> None:
    """R3C-2, R3C-3, R3C-16: cache key separation, quoted header & email redaction, timeout validation."""
    # R3C-2: make_cache_key differentiates method, response_format, and non-sensitive headers
    k_get_json = make_cache_key(
        "p", "op", "https://api.example.com/x", method="GET", response_format="json"
    )
    k_post_json = make_cache_key(
        "p", "op", "https://api.example.com/x", method="POST", response_format="json"
    )
    k_get_text = make_cache_key(
        "p", "op", "https://api.example.com/x", method="GET", response_format="text"
    )
    assert len({k_get_json, k_post_json, k_get_text}) == 3

    k_hdr_1 = make_cache_key(
        "g",
        "places",
        "https://places.googleapis.com/v1/places:searchNearby",
        method="POST",
        response_format="json",
        headers={"X-Goog-FieldMask": "places.displayName", "X-Goog-Api-Key": "SECRET_1"},
    )
    k_hdr_1_same = make_cache_key(
        "g",
        "places",
        "https://places.googleapis.com/v1/places:searchNearby",
        method="POST",
        response_format="json",
        headers={"x-goog-api-key": "SECRET_2", "x-goog-fieldmask": "places.displayName"},
    )
    k_hdr_2 = make_cache_key(
        "g",
        "places",
        "https://places.googleapis.com/v1/places:searchNearby",
        method="POST",
        response_format="json",
        headers={"X-Goog-FieldMask": "places.rating", "X-Goog-Api-Key": "SECRET_1"},
    )
    assert k_hdr_1 == k_hdr_1_same
    assert k_hdr_1 != k_hdr_2

    # End-to-end HttpClient cache isolation for method, format, and non-sensitive headers
    settings = Settings(db_path=tmp_db_path)
    route_get_json = respx.get(
        "https://api.example.com/shared", headers={"Accept": "application/json", "X-Goog-FieldMask": "a"}
    ).mock(return_value=httpx.Response(200, json={"kind": "get_a"}))
    route_get_json_b = respx.get(
        "https://api.example.com/shared", headers={"Accept": "application/json", "X-Goog-FieldMask": "b"}
    ).mock(return_value=httpx.Response(200, json={"kind": "get_b"}))
    route_post_json = respx.post("https://api.example.com/shared").mock(
        return_value=httpx.Response(200, json={"kind": "post"})
    )
    route_get_text = respx.get(
        "https://api.example.com/shared", headers={"Accept": "text/plain"}
    ).mock(return_value=httpx.Response(200, text="plain-body"))

    async with HttpClient(settings=settings, db=db, host_rate_limits={}) as client:
        assert not hasattr(client, "_timeout_s")
        assert (
            await client.get_json(
                "https://api.example.com/shared",
                headers={"X-Goog-FieldMask": "a", "X-Goog-Api-Key": "KEY_1"},
                cache_provider="shared",
                cache_operation="fetch",
                cache_ttl_seconds=300,
            )
            == {"kind": "get_a"}
        )
        # Same field mask with different secret key hits cache
        assert (
            await client.get_json(
                "https://api.example.com/shared",
                headers={"X-Goog-FieldMask": "a", "X-Goog-Api-Key": "KEY_2"},
                cache_provider="shared",
                cache_operation="fetch",
                cache_ttl_seconds=300,
            )
            == {"kind": "get_a"}
        )
        assert route_get_json.call_count == 1

        # Different field mask misses cache
        assert (
            await client.get_json(
                "https://api.example.com/shared",
                headers={"X-Goog-FieldMask": "b"},
                cache_provider="shared",
                cache_operation="fetch",
                cache_ttl_seconds=300,
            )
            == {"kind": "get_b"}
        )
        assert route_get_json_b.call_count == 1

        # POST JSON on same URL/provider/op does not collide with GET JSON
        assert (
            await client.post_json(
                "https://api.example.com/shared",
                headers={"X-Goog-FieldMask": "a"},
                cache_provider="shared",
                cache_operation="fetch",
                cache_ttl_seconds=300,
            )
            == {"kind": "post"}
        )
        assert route_post_json.call_count == 1

        # GET text on same URL/provider/op does not collide with GET JSON
        assert (
            await client.get_text(
                "https://api.example.com/shared",
                headers={"Accept": "text/plain"},
                cache_provider="shared",
                cache_operation="fetch",
                cache_ttl_seconds=300,
            )
            == "plain-body"
        )
        assert route_get_text.call_count == 1

    # R3C-3: Quoted JSON/dict header redaction & URL query/fragment email preservation
    dict_repr = "{'Authorization': 'Bearer SECRET_TOK_1', 'X-Goog-Api-Key': 'GKEY_999'}"
    redacted_dict = redact_secrets(dict_repr)
    assert "SECRET_TOK_1" not in redacted_dict
    assert "GKEY_999" not in redacted_dict

    json_repr = '{"x-api-key": "APIKEY_777", "proxy-authorization": "Basic dXNlcjpwYXNz"}'
    redacted_json = redact_secrets(json_repr)
    assert "APIKEY_777" not in redacted_json
    assert "dXNlcjpwYXNz" not in redacted_json

    assert redact_secrets("GET https://example.com?email=a@b.com") == "GET https://example.com?email=a@b.com"
    assert redact_secrets("GET https://example.com#user@host") == "GET https://example.com#user@host"
    assert (
        redact_secrets("GET https://alice:pw@example.com?email=a@b.com")
        == "GET https://example.com?email=a@b.com"
    )

    # R3C-16: timeout_s validation in HttpClient.__init__
    for bad_timeout in (0, -1.5, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError, match="timeout_s"):
            HttpClient(settings=settings, timeout_s=bad_timeout)  # type: ignore[arg-type]


async def test_r3_db_fixes_removed_at_top_floor_price_drops_istat_ckan_red_flags_and_stats(
    db: Database,
) -> None:
    """R3C-10, R3C-11, R3C-15, R3D-7, R3D-9, R3P-1, R3T-4: comprehensive DB round-3 fixes."""
    # R3C-10: upsert_listing sets removed_at on INSERT and UPDATE for removed/expired, preserves existing
    await db.upsert_cluster(PropertyCluster(cluster_id="c-r3", comune="Salò", provincia="BS", is_top_floor=True))
    lid_rem = await db.upsert_listing(
        Listing(
            portal="subito",
            portal_listing_id="r3-ins-rem",
            url="https://subito.it/r3-ins-rem",
            cluster_id="c-r3",
            status="removed",
            comune="Salò",
            provincia="BS",
        )
    )
    raw_ins_rem = await db.get_listing_by_portal_id("subito", "r3-ins-rem")
    assert raw_ins_rem is not None
    assert raw_ins_rem["removed_at"] is not None
    first_removed_at = raw_ins_rem["removed_at"]

    # Re-upserting as removed preserves original removed_at
    await asyncio.sleep(0.01)
    await db.upsert_listing(
        Listing(
            portal="subito",
            portal_listing_id="r3-ins-rem",
            url="https://subito.it/r3-ins-rem",
            cluster_id="c-r3",
            status="removed",
            comune="Salò",
            provincia="BS",
        )
    )
    raw_ins_rem2 = await db.get_listing_by_portal_id("subito", "r3-ins-rem")
    assert raw_ins_rem2 is not None
    assert raw_ins_rem2["removed_at"] == first_removed_at

    # mark_listing_removed preserves existing removed_at & normalizes portal
    await asyncio.sleep(0.01)
    assert await db.mark_listing_removed(portal="  SUBITO ", portal_listing_id="r3-ins-rem", status="expired") is True
    raw_ins_rem3 = await db.get_listing_by_portal_id("subito", "r3-ins-rem")
    assert raw_ins_rem3 is not None
    assert raw_ins_rem3["status"] == "expired"
    assert raw_ins_rem3["removed_at"] == first_removed_at

    # Updating active -> expired via upsert_listing sets removed_at
    lid_act = await db.upsert_listing(
        Listing(
            portal="immobiliare",
            portal_listing_id="r3-act-exp",
            url="https://immobiliare.it/r3-act-exp",
            cluster_id="c-r3",
            status="active",
            comune="Salò",
            provincia="BS",
            floor_raw="Attico",
            is_top_floor=True,
        )
    )
    await db.upsert_listing(
        Listing(
            portal="immobiliare",
            portal_listing_id="r3-act-exp",
            url="https://immobiliare.it/r3-act-exp",
            cluster_id="c-r3",
            status="expired",
            comune="Salò",
            provincia="BS",
        )
    )
    raw_exp = await db.get_listing_by_portal_id("immobiliare", "r3-act-exp")
    assert raw_exp is not None
    assert raw_exp["removed_at"] is not None

    # R3C-11: is_top_floor preserved on partial update lacking floor info, updated on explicit floor info
    l_partial = await db.get_listing(lid_act)
    assert l_partial is not None
    assert l_partial.is_top_floor is True

    await db.upsert_listing(
        Listing(
            portal="immobiliare",
            portal_listing_id="r3-act-exp",
            url="https://immobiliare.it/r3-act-exp",
            cluster_id="c-r3",
            status="active",
            comune="Salò",
            provincia="BS",
            floor_raw="2° piano",
            floor_num=2.0,
            is_top_floor=False,
        )
    )
    l_corrected = await db.get_listing(lid_act)
    assert l_corrected is not None
    assert l_corrected.is_top_floor is False

    # Same R3C-11 guard for upsert_cluster
    await db.upsert_cluster(PropertyCluster(cluster_id="c-r3", comune="Salò", provincia="BS", is_top_floor=False))
    cl_preserved = await db.get_cluster("c-r3", include_listings=False)
    assert cl_preserved is not None
    assert cl_preserved.is_top_floor is True

    await db.upsert_cluster(
        PropertyCluster(cluster_id="c-r3", comune="Salò", provincia="BS", floor_num=2.0, is_top_floor=False)
    )
    cl_corrected = await db.get_cluster("c-r3", include_listings=False)
    assert cl_corrected is not None
    assert cl_corrected.is_top_floor is False

    # R3P-1: _row_to_cluster hydrates PropertyCluster.red_flags from active listings in severity order
    rf_med = RedFlag(code="CENTRAL_HEATING", category="costs", severity="MEDIUM", matched_phrase="centralizzato")
    rf_crit = RedFlag(code="ASTA_GIUDIZIARIA", category="legal", severity="CRITICAL", matched_phrase="asta")
    rf_high = RedFlag(code="NUDA_PROPRIETA", category="legal", severity="HIGH", matched_phrase="nuda proprieta")
    rf_info = RedFlag(code="REMOVED_ONLY", category="misc", severity="INFO", matched_phrase="removed")
    await db.upsert_cluster(PropertyCluster(cluster_id="c-rf", comune="Milano", provincia="MI"))
    await db.upsert_listing(
        Listing(
            portal="subito",
            portal_listing_id="rf-1",
            url="https://subito.it/rf-1",
            cluster_id="c-rf",
            status="active",
            comune="Milano",
            provincia="MI",
            red_flags=[rf_med, rf_crit],
        )
    )
    await db.upsert_listing(
        Listing(
            portal="immobiliare",
            portal_listing_id="rf-2",
            url="https://immobiliare.it/rf-2",
            cluster_id="c-rf",
            status="active",
            comune="Milano",
            provincia="MI",
            red_flags=[rf_crit, rf_high],
        )
    )
    await db.upsert_listing(
        Listing(
            portal="casa",
            portal_listing_id="rf-3",
            url="https://casa.it/rf-3",
            cluster_id="c-rf",
            status="removed",
            comune="Milano",
            provincia="MI",
            red_flags=[rf_info],
        )
    )
    loaded_rf_cluster = await db.get_cluster("c-rf", include_listings=True)
    assert loaded_rf_cluster is not None
    assert [rf.code for rf in loaded_rf_cluster.red_flags] == [
        "ASTA_GIUDIZIARIA",
        "NUDA_PROPRIETA",
        "CENTRAL_HEATING",
    ]
    listed_rf_clusters = await db.list_clusters(comune="Milano", include_listings=True)
    c_rf_from_list = next(c for c in listed_rf_clusters if c.cluster_id == "c-rf")
    assert [rf.code for rf in c_rf_from_list.red_flags] == [
        "ASTA_GIUDIZIARIA",
        "NUDA_PROPRIETA",
        "CENTRAL_HEATING",
    ]

    # R3C-15: list_price_drops deterministic snapshot_id DESC tie-breaker + SQL filters
    await db.upsert_cluster(PropertyCluster(cluster_id="c-mi-rent", contract_type="rent", comune="Milano", provincia="MI"))
    lid_mi_rent = await db.upsert_listing(
        Listing(
            portal="subito",
            portal_listing_id="mi-rent-1",
            url="https://subito.it/mi-rent-1",
            cluster_id="c-mi-rent",
            contract_type="rent",
            comune="Milano",
            provincia="MI",
            price_eur=1200.0,
        )
    )
    same_ts = "2026-06-01T12:00:00+00:00"
    def _insert_tied_snapshots(conn: sqlite3.Connection) -> tuple[int, int, int]:
        c1 = conn.execute(
            """
            INSERT INTO listing_snapshots (
                listing_id, observed_at, price_eur, prev_price_eur,
                price_delta_eur, price_delta_pct, condo_fees_monthly, status, content_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (lid_act, same_ts, 280000.0, 300000.0, -20000.0, -6.67, None, "active", None),
        )
        c2 = conn.execute(
            """
            INSERT INTO listing_snapshots (
                listing_id, observed_at, price_eur, prev_price_eur,
                price_delta_eur, price_delta_pct, condo_fees_monthly, status, content_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (lid_act, same_ts, 260000.0, 280000.0, -20000.0, -7.14, None, "active", None),
        )
        c3 = conn.execute(
            """
            INSERT INTO listing_snapshots (
                listing_id, observed_at, price_eur, prev_price_eur,
                price_delta_eur, price_delta_pct, condo_fees_monthly, status, content_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (lid_mi_rent, "2026-06-02T12:00:00+00:00", 1200.0, 1400.0, -200.0, -14.29, None, "active", None),
        )
        return int(c1.lastrowid), int(c2.lastrowid), int(c3.lastrowid)

    sid1, sid2, sid3 = await db._run_write(_insert_tied_snapshots)
    salo_drops = await db.list_price_drops(comune="SALÒ", provincia="Brescia", contract_type="sale")
    assert [d["snapshot_id"] for d in salo_drops] == [sid2, sid1]
    price_filtered = await db.list_price_drops(comune="salo", min_price=270000.0, max_price=290000.0)
    assert [d["snapshot_id"] for d in price_filtered] == [sid1]
    rent_drops = await db.list_price_drops(provincia="MI", contract_type="rent", max_price=1500.0)
    assert [d["snapshot_id"] for d in rent_drops] == [sid3]
    assert lid_rem > 0

    # R3C-15 & R3D-7: replace_omi_quotations normalizes codice_istat
    await db.replace_omi_quotations(
        "20261",
        [
            {
                "codice_catastale": "F205",
                "codice_istat": "15146",
                "comune": "Milano",
                "provincia": "MI",
                "zona": "B12",
                "destinazione": "Residenziale",
                "tipologia": "Abitazioni civili",
                "stato_conservativo": "NORMALE",
            },
            {
                "codice_catastale": "H717",
                "codice_istat": "03017170",
                "comune": "Salò",
                "provincia": "BS",
                "zona": "B1",
                "destinazione": "Residenziale",
                "tipologia": "Abitazioni civili",
                "stato_conservativo": "NORMALE",
            },
            {
                "codice_catastale": "A794",
                "codice_istat": "000000",
                "comune": "Bergamo",
                "provincia": "BG",
                "zona": "B1",
                "destinazione": "Residenziale",
                "tipologia": "Abitazioni civili",
                "stato_conservativo": "NORMALE",
            },
        ],
    )
    q_mi = await db.query_omi_quotations(codice_catastale="F205")
    q_bs = await db.query_omi_quotations(comune="SALÒ")
    q_bg = await db.query_omi_quotations(codice_catastale="A794")
    assert q_mi[0]["codice_istat"] == "015146"
    assert q_bs[0]["codice_istat"] == "017170"
    assert q_bg[0]["codice_istat"] is None

    # R3T-4: replace_omi_zones_for_province("MI") atomically clears stale omi_zones:F205_ckan
    poly = {"type": "Polygon", "coordinates": [[[9.17, 45.45], [9.21, 45.45], [9.21, 45.48], [9.17, 45.48], [9.17, 45.45]]]}
    await db.replace_omi_zones_for_comune(
        "F205",
        "MI",
        "20261",
        [{"codice_catastale": "F205", "zona": "B12", "min_lat": 45.45, "max_lat": 45.48, "min_lon": 9.17, "max_lon": 9.21, "geometry_json": poly}],
        meta_key="omi_zones:F205_ckan",
    )
    assert await db.get_dataset_meta("omi_zones:F205_ckan") is not None

    # Loading another province (BG) must NOT clear omi_zones:F205_ckan
    await db.replace_omi_zones_for_province(
        "BG",
        "20261",
        [{"codice_catastale": "A794", "zona": "B1", "min_lat": 45.68, "max_lat": 45.71, "min_lon": 9.65, "max_lon": 9.69, "geometry_json": poly}],
    )
    assert await db.get_dataset_meta("omi_zones:F205_ckan") is not None

    # Loading full MI atomically deletes omi_zones:F205_ckan
    await db.replace_omi_zones_for_province(
        "MI",
        "20261",
        [{"codice_catastale": "F205", "zona": "B12", "min_lat": 45.45, "max_lat": 45.48, "min_lon": 9.17, "max_lon": 9.21, "geometry_json": poly}],
    )
    assert await db.get_dataset_meta("omi_zones:F205_ckan") is None
    assert (await db.get_dataset_meta("omi_zones:MI"))["value"] == "20261"

    # R3D-9: list_loaded_omi_provinces matches get_db_stats & clear_expired_cache works
    provs = await db.list_loaded_omi_provinces()
    assert provs == ["BG", "MI"]
    stats = await db.get_db_stats()
    assert stats["loaded_omi_provinces"] == provs

    await db.set_cache("r3-live", "p", "op", {"v": 1}, ttl_seconds=3600)
    await db.set_cache("r3-exp", "p", "op", {"v": 2}, ttl_seconds=-5)
    # Re-insert expired without triggering set_cache cleanup of other expired rows
    await db._run_write(
        lambda conn: conn.execute(
            """
            INSERT OR REPLACE INTO api_cache (cache_key, provider, operation, response_json, created_at, expires_at)
            VALUES ('r3-exp-2', 'p', 'op', '{}', '2020-01-01T00:00:00+00:00', '2020-01-01T00:01:00+00:00')
            """
        )
    )
    deleted = await db.clear_expired_cache()
    assert deleted >= 1
    assert await db.get_cache("r3-exp-2") is None
    assert await db.get_cache("r3-live") == {"v": 1}


# ----------------------------------------------------------------------
# Round 4 Core Hardening Tests (RED -> GREEN)
# ----------------------------------------------------------------------


async def test_r4c1_r4d1_listing_cap_persistence_and_legacy_db_migration(tmp_path: Path) -> None:
    """R4C-1 / R4D-1: Listing.cap persists via SQLite upsert/hydrate and migrates legacy DBs."""
    fresh_db = Database(tmp_path / "fresh_cap.db")
    await fresh_db.init_db()

    # Persist explicit cap without address_raw so hydration must come from SQLite column
    lid = await fresh_db.upsert_listing(
        Listing(
            portal="subito",
            portal_listing_id="cap-persist-1",
            url="https://subito.it/cap-persist-1",
            comune="Milano",
            cap="20123",
            address_raw=None,
        )
    )
    loaded = await fresh_db.get_listing(lid)
    assert loaded is not None
    assert loaded.cap == "20123"

    # Re-upsert with cap=None preserves existing cap via COALESCE(excluded.cap, listings.cap)
    await fresh_db.upsert_listing(
        Listing(
            portal="subito",
            portal_listing_id="cap-persist-1",
            url="https://subito.it/cap-persist-1",
            comune="Milano",
            cap=None,
            address_raw=None,
        )
    )
    preserved = await fresh_db.get_listing(lid)
    assert preserved is not None
    assert preserved.cap == "20123"

    # Re-upsert with a new explicit cap updates it
    await fresh_db.upsert_listing(
        Listing(
            portal="subito",
            portal_listing_id="cap-persist-1",
            url="https://subito.it/cap-persist-1",
            comune="Milano",
            cap="20124",
            address_raw=None,
        )
    )
    updated = await fresh_db.get_listing(lid)
    assert updated is not None
    assert updated.cap == "20124"

    # Legacy DB migration: existing listings table missing 'cap' column
    legacy_path = tmp_path / "legacy_no_cap.db"
    conn = sqlite3.connect(legacy_path)
    try:
        conn.execute(
            """
            CREATE TABLE listings (
                listing_id INTEGER PRIMARY KEY AUTOINCREMENT,
                portal TEXT NOT NULL,
                portal_listing_id TEXT NOT NULL,
                url TEXT NOT NULL,
                cluster_id TEXT,
                contract_type TEXT NOT NULL,
                property_type TEXT NOT NULL DEFAULT 'apartment',
                status TEXT NOT NULL DEFAULT 'active',
                title TEXT NOT NULL DEFAULT '',
                description TEXT NOT NULL DEFAULT '',
                price_eur REAL,
                initial_price_eur REAL,
                condo_fees_monthly REAL,
                sqm REAL,
                rooms INTEGER,
                bathrooms INTEGER,
                floor_raw TEXT,
                floor_num REAL,
                is_top_floor INTEGER NOT NULL DEFAULT 0,
                has_elevator INTEGER,
                ape_class TEXT,
                condition TEXT,
                heating_type TEXT,
                has_balcony INTEGER,
                has_terrace INTEGER,
                has_garden INTEGER,
                has_parking INTEGER,
                has_ac INTEGER,
                is_furnished INTEGER,
                provincia TEXT,
                comune TEXT,
                istat_code TEXT,
                quartiere TEXT,
                address_raw TEXT,
                street_norm TEXT,
                civic_norm TEXT,
                lat REAL,
                lon REAL,
                coord_precision TEXT NOT NULL DEFAULT 'none',
                is_private_seller INTEGER NOT NULL DEFAULT 0,
                agency_name TEXT,
                portal_published_at TEXT,
                photos_json TEXT NOT NULL DEFAULT '[]',
                red_flags_json TEXT NOT NULL DEFAULT '[]',
                raw_payload_json TEXT NOT NULL DEFAULT '{}',
                first_seen_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL,
                removed_at TEXT,
                UNIQUE(portal, portal_listing_id)
            )
            """
        )
        conn.execute(
            """
            INSERT INTO listings (
                portal, portal_listing_id, url, contract_type, first_seen_at, last_seen_at
            ) VALUES ('subito', 'old-1', 'https://subito.it/old-1', 'sale', '2026-01-01', '2026-01-01')
            """
        )
        conn.commit()
        pre_cols = {r[1] for r in conn.execute("PRAGMA table_info(listings)").fetchall()}
        assert "cap" not in pre_cols
    finally:
        conn.close()

    legacy_db = Database(legacy_path)
    await legacy_db.init_db()
    await legacy_db.init_db()  # Idempotent re-init

    conn = sqlite3.connect(legacy_path)
    try:
        post_cols = {r[1] for r in conn.execute("PRAGMA table_info(listings)").fetchall()}
        assert "cap" in post_cols
    finally:
        conn.close()

    old_listings = await legacy_db.list_listings()
    assert len(old_listings) == 1
    assert old_listings[0].cap is None

    new_lid = await legacy_db.upsert_listing(
        Listing(
            portal="immobiliare",
            portal_listing_id="new-1",
            url="https://immobiliare.it/new-1",
            cap="24121",
        )
    )
    migrated = await legacy_db.get_listing(new_lid)
    assert migrated is not None
    assert migrated.cap == "24121"


async def test_r4d3_r4c5_merge_red_flags_and_db_cluster_hydration(db: Database) -> None:
    """R4D-3 / R4C-5: Canonical merge_red_flags deduplicates by severity/penalty and sorts deterministically."""
    from case_lombardia_mcp.models import RED_FLAG_SEVERITY_RANK, merge_red_flags

    assert RED_FLAG_SEVERITY_RANK["CRITICAL"] < RED_FLAG_SEVERITY_RANK["HIGH"]
    assert RED_FLAG_SEVERITY_RANK["HIGH"] < RED_FLAG_SEVERITY_RANK["MEDIUM"]
    assert RED_FLAG_SEVERITY_RANK["MEDIUM"] < RED_FLAG_SEVERITY_RANK["INFO"]

    rf_dup_low = RedFlag(
        code="DUP_SEV", category="legal", severity="MEDIUM", matched_phrase="weak", score_penalty=15.0
    )
    rf_dup_high = RedFlag(
        code="DUP_SEV", category="legal", severity="HIGH", matched_phrase="strong", score_penalty=5.0
    )
    rf_pen_low = RedFlag(
        code="DUP_PEN", category="costs", severity="MEDIUM", matched_phrase="low", score_penalty=3.0
    )
    rf_pen_high = RedFlag(
        code="DUP_PEN", category="costs", severity="MEDIUM", matched_phrase="high", score_penalty=9.0
    )
    rf_tie_a = RedFlag(
        code="CODE_B", category="costs", severity="MEDIUM", matched_phrase="b", score_penalty=9.0
    )
    rf_tie_b = RedFlag(
        code="CODE_A", category="costs", severity="MEDIUM", matched_phrase="a", score_penalty=9.0
    )
    rf_crit = RedFlag(
        code="Z_CRIT", category="legal", severity="CRITICAL", matched_phrase="asta", score_penalty=20.0
    )
    rf_info = RedFlag(
        code="A_INFO", category="misc", severity="INFO", matched_phrase="info", score_penalty=1.0
    )

    merged = merge_red_flags(
        [rf_info, rf_dup_low, rf_pen_low, rf_tie_a, rf_tie_b, rf_crit, rf_dup_high, rf_pen_high]
    )
    assert [(rf.code, rf.severity, rf.score_penalty) for rf in merged] == [
        ("Z_CRIT", "CRITICAL", 20.0),
        ("DUP_SEV", "HIGH", 5.0),
        ("CODE_A", "MEDIUM", 9.0),
        ("CODE_B", "MEDIUM", 9.0),
        ("DUP_PEN", "MEDIUM", 9.0),
        ("A_INFO", "INFO", 1.0),
    ]

    # DB cluster hydration delegates to merge_red_flags while preserving active-only filtering
    await db.upsert_cluster(PropertyCluster(cluster_id="c-r4-rf", comune="Milano", provincia="MI"))
    await db.upsert_listing(
        Listing(
            portal="subito",
            portal_listing_id="r4-rf-1",
            url="https://subito.it/r4-rf-1",
            cluster_id="c-r4-rf",
            status="active",
            red_flags=[rf_pen_low, rf_dup_low, rf_tie_a],
        )
    )
    await db.upsert_listing(
        Listing(
            portal="immobiliare",
            portal_listing_id="r4-rf-2",
            url="https://immobiliare.it/r4-rf-2",
            cluster_id="c-r4-rf",
            status="active",
            red_flags=[rf_dup_high, rf_pen_high, rf_tie_b],
        )
    )
    await db.upsert_listing(
        Listing(
            portal="casa",
            portal_listing_id="r4-rf-3",
            url="https://casa.it/r4-rf-3",
            cluster_id="c-r4-rf",
            status="removed",
            red_flags=[rf_crit],
        )
    )
    cl = await db.get_cluster("c-r4-rf", include_listings=True)
    assert cl is not None
    assert [(rf.code, rf.severity, rf.score_penalty) for rf in cl.red_flags] == [
        ("DUP_SEV", "HIGH", 5.0),
        ("CODE_A", "MEDIUM", 9.0),
        ("CODE_B", "MEDIUM", 9.0),
        ("DUP_PEN", "MEDIUM", 9.0),
    ]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Su 3 livelli", (None, False)),
        ("3 livelli", (None, False)),
        ("Disposto su 2 livelli", (None, False)),
        ("Disposta su 2 livelli", (None, False)),
        ("Edificio di 4 piani", (None, False)),
        ("Palazzina di 4 piani totali", (None, False)),
        ("Stabile di 5 piani", (None, False)),
        ("4 piani totali", (None, False)),
        ("Attico su 2 livelli", (None, True)),
        ("3° piano", (3.0, False)),
        ("piano 3", (3.0, False)),
        ("2° piano su 3 livelli", (2.0, False)),
        ("3° piano su 3 livelli", (3.0, False)),
        ("2° piano in palazzina di 4 piani", (2.0, False)),
        ("5° piano su 5", (5.0, True)),
        ("4° piano di 4", (4.0, True)),
        ("4° piano di 4 piani", (4.0, True)),
        ("2° piano su 5", (2.0, False)),
        ("3° piano / 3", (3.0, True)),
    ],
)
def test_r4p10_normalize_floor_count_phrases_and_piano_of_total(
    raw: str, expected: tuple[float | None, bool]
) -> None:
    """R4P-10: Bare level/story counts are not floor numbers; 'N° piano su/di M' detects top floor."""
    assert normalize_floor(raw) == expected


async def test_r4c4_r4c6_r4c7_r4c8_r4c10_r4d8_db_hardening(db: Database) -> None:
    """R4C-4, R4C-6, R4C-7, R4C-8, R4C-10, R4D-8: pagination, status, seismic dupes, whitespace, OMI comune."""
    # R4C-4: Deterministic tie-breaking pagination on clusters, listings, and shortlist_items
    for cid in ("c-tie-b", "c-tie-a", "c-tie-c"):
        await db.upsert_cluster(PropertyCluster(cluster_id=cid, comune="Milano", provincia="MI"))
        await db.upsert_shortlist_item(ShortlistItem(cluster_id=cid, status="shortlisted"))
    lid1 = await db.upsert_listing(
        Listing(portal="subito", portal_listing_id="t1", url="https://subito.it/t1", cluster_id="c-tie-a", comune="Milano")
    )
    lid2 = await db.upsert_listing(
        Listing(portal="subito", portal_listing_id="t2", url="https://subito.it/t2", cluster_id="c-tie-b", comune="Milano")
    )
    lid3 = await db.upsert_listing(
        Listing(portal="subito", portal_listing_id="t3", url="https://subito.it/t3", cluster_id="c-tie-c", comune="Milano")
    )
    tied_ts = "2026-07-01T10:00:00+00:00"

    def _force_tied_timestamps(conn: sqlite3.Connection) -> None:
        conn.execute("UPDATE property_clusters SET updated_at = ?", (tied_ts,))
        conn.execute("UPDATE listings SET last_seen_at = ?", (tied_ts,))
        conn.execute("UPDATE shortlist_items SET updated_at = ?", (tied_ts,))

    await db._run_write(_force_tied_timestamps)

    cluster_pages = [
        (await db.list_clusters(include_listings=False, limit=1, offset=i))[0].cluster_id
        for i in range(3)
    ]
    assert cluster_pages == ["c-tie-a", "c-tie-b", "c-tie-c"]

    listing_pages = [
        (await db.list_listings(limit=1, offset=i))[0].listing_id for i in range(3)
    ]
    assert listing_pages == sorted([lid1, lid2, lid3])

    shortlist_pages = [
        (await db.list_shortlist_items(limit=1, offset=i))[0].cluster_id for i in range(3)
    ]
    assert shortlist_pages == ["c-tie-a", "c-tie-b", "c-tie-c"]

    # R4C-6: mark_listing_removed rejects 'active' and unknown statuses
    for bad_status in ("active", "", "deleted", "REMOVED"):
        with pytest.raises(ValueError, match="status"):
            await db.mark_listing_removed(listing_id=lid1, status=bad_status)
    raw_still_active = await db.get_listing_by_portal_id("subito", "t1")
    assert raw_still_active is not None
    assert raw_still_active["status"] == "active"
    assert raw_still_active["removed_at"] is None
    assert await db.mark_listing_removed(listing_id=lid1, status="relisted") is True
    assert await db.mark_listing_removed(listing_id=lid2, status="expired") is True
    assert await db.mark_listing_removed(listing_id=lid3, status="removed") is True

    # R4C-7: float('nan'), non-int floats, and bools raise ValueError in pagination validators
    for bad_val in (float("nan"), float("inf"), 2.5, True, False):
        with pytest.raises(ValueError, match="limit"):
            await db.list_clusters(limit=bad_val)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="limit"):
            await db.list_listings(limit=bad_val)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="limit"):
            await db.list_price_drops(limit=bad_val)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="limit"):
            await db.list_shortlist_items(limit=bad_val)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="offset"):
            await db.list_clusters(offset=bad_val)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="offset"):
            await db.list_listings(offset=bad_val)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="offset"):
            await db.list_price_drops(offset=bad_val)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="offset"):
            await db.list_shortlist_items(offset=bad_val)  # type: ignore[arg-type]

    # R4C-8: replace_seismic_comuni handles duplicate cod_istat via INSERT OR REPLACE
    await db.replace_seismic_comuni(
        [
            {"cod_istat": "015146", "comune": "Milano Old", "provincia": "MI", "zona_sismica": "4", "ag_max": 0.04},
            {"cod_istat": "015146", "comune": "Milano", "provincia": "MI", "zona_sismica": "3", "ag_max": 0.054655},
        ],
        source_version="dup-test",
    )
    assert await db.count_seismic_comuni() == 1
    mi_seis = await db.get_seismic_by_istat("015146")
    assert mi_seis is not None
    assert mi_seis["comune"] == "Milano"
    assert mi_seis["zona_sismica"] == "3"

    # R4C-10: Whitespace-only optional filters are ignored instead of filtering everything out
    await db.replace_omi_quotations(
        "20261",
        [
            {
                "codice_catastale": "F205",
                "comune": "Milano",
                "provincia": "MI",
                "zona": "B12",
                "destinazione": "Residenziale",
                "tipologia": "Abitazioni civili",
                "stato_conservativo": "NORMALE",
            }
        ],
    )
    assert (
        len(
            await db.query_omi_quotations(
                codice_catastale="   ",
                comune="  ",
                zona="\t",
                semestre=" ",
                destinazione="   ",
            )
        )
        == 1
    )
    assert (
        len(
            await db.list_listings(
                status="   ",
                contract_type="  ",
                cluster_id=" ",
                portal="\t",
            )
        )
        == 3
    )
    assert len(await db.list_shortlist_items(status="   ")) == 3
    assert len(await db.list_clusters(contract_type="   ", include_listings=False)) == 3

    # R4D-8 / R4T-15: has_omi_zones_for_comune
    assert await db.has_omi_zones_for_comune("F205") is False
    assert await db.has_omi_zones_for_comune("") is False
    assert await db.has_omi_zones_for_comune("   ") is False
    poly = {"type": "Polygon", "coordinates": [[[9.17, 45.45], [9.21, 45.45], [9.21, 45.48], [9.17, 45.48], [9.17, 45.45]]]}
    await db.replace_omi_zones_for_comune(
        "F205",
        "MI",
        "20261",
        [{"codice_catastale": "F205", "zona": "B12", "min_lat": 45.45, "max_lat": 45.48, "min_lon": 9.17, "max_lon": 9.21, "geometry_json": poly}],
    )
    assert await db.has_omi_zones_for_comune("F205") is True
    assert await db.has_omi_zones_for_comune(" f205 ") is True
    assert await db.has_omi_zones_for_comune("H717") is False


@respx.mock
async def test_r4c12_http_client_case_insensitive_header_merge(
    db: Database, tmp_db_path: Path
) -> None:
    """R4C-12: Default User-Agent and Accept headers are skipped when overridden in any casing."""
    settings = Settings(db_path=tmp_db_path)
    captured: list[httpx.Request] = []

    def _capture(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"ok": True}, headers={"Content-Type": "application/json"})

    respx.get("https://api.example.com/hdr").mock(side_effect=_capture)
    respx.post("https://api.example.com/hdr").mock(side_effect=_capture)

    async with HttpClient(settings=settings, db=db, host_rate_limits={}) as client:
        await client.request(
            "GET",
            "https://api.example.com/hdr",
            headers={"user-agent": "CustomAgent/1.0"},
        )
        await client.get_json(
            "https://api.example.com/hdr",
            headers={"accept": "application/geo+json", "USER-AGENT": "UpperAgent/2.0"},
        )
        await client.post_json(
            "https://api.example.com/hdr",
            headers={"ACCEPT": "application/vnd.custom+json"},
            json_body={"a": 1},
        )

    assert len(captured) == 3
    assert captured[0].headers.get_list("user-agent") == ["CustomAgent/1.0"]
    assert captured[1].headers.get_list("accept") == ["application/geo+json"]
    assert captured[1].headers.get_list("user-agent") == ["UpperAgent/2.0"]
    assert captured[2].headers.get_list("accept") == ["application/vnd.custom+json"]
    assert captured[2].headers.get_list("user-agent") == [USER_AGENT]


def test_r4c13_r4d12_normalize_province_code_and_climatic_zone() -> None:
    """R4C-13 / R4D-12: Canonical normalize_province_code and simplified get_climatic_zone."""
    from case_lombardia_mcp.lombardia import normalize_province_code

    assert normalize_province_code(None) is None
    assert normalize_province_code("") is None
    assert normalize_province_code("   ") is None
    assert normalize_province_code("mi") == "MI"
    assert normalize_province_code("Milano") == "MI"
    assert normalize_province_code("Monza e della Brianza") == "MB"
    assert normalize_province_code("Provincia di Sondrio") == "SO"
    assert normalize_province_code(" to ") == "TO"
    assert lookup_lombardia_comune("Salò", provincia="Brescia") == ("BS", "017170")
    assert lookup_lombardia_comune("Salò", provincia="   ") == ("BS", "017170")
    assert get_climatic_zone("SO") == "F"
    assert get_climatic_zone("Sondrio") == "F"
    assert get_climatic_zone("MI") == "E"
    assert get_climatic_zone("ZZ") == "E"
    assert get_climatic_zone(None) == "E"


# ----------------------------------------------------------------------
# Round 5 Core Hardening Tests (RED -> GREEN)
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # Apostrophe-followed letters must be rejected
        ("Classe energetica: d'ufficio", None),
        ("Classe energetica: d\u2019ufficio", None),
        ("d'ufficio", None),
        # Lowercase Italian prepositions/conjunctions followed by prose words must be rejected
        ("APE a carico del venditore", None),
        ("Certificazione energetica a cura del venditore", None),
        ("APE a norma di legge", None),
        ("Classe energetica a richiesta", None),
        ("APE e conformità urbanistica in verifica", None),
        ("APE A CARICO DEL VENDITORE", None),
        # Missing/exempt without class remain None
        ("Classe energetica: non indicata", None),
        ("In attesa di certificazione", None),
        ("Esente (ex classe A1)", None),
        # Legitimate forms must still match
        ("APE: A", "A1"),
        ("APE: A1", "A1"),
        ("Classe energetica E", "E"),
        ("classe energetica e", "E"),
        ("classe energetica a4", "A4"),
        ("classe energetica a", "A1"),
        ("classe energetica e 135 kWh/m²a", "E"),
        ("classe energetica e IPE 135 kWh/m²a", "E"),
        ("APE G 210 kWh/m²a", "G"),
        ("APE e certificazione energetica: B", "B"),
        # Leading class with |, IPE, EPgl,nren tokens
        ("G EPgl,nren 245,10 kWh/m²a", "G"),
        ("F - IPE 210 kWh/m²a", "F"),
        ("G | 245 kWh/m²a", "G"),
        ("G | EPgl,nren: 245,10 kWh/m²a", "G"),
        # Explicit class with parenthetical or metric-only missing note
        ("Classe G (EPgl non indicato)", "G"),
        ("G (IPE n.d.)", "G"),
        ("Classe G - EPgl,nren non indicato", "G"),
    ],
)
def test_r5c1_r5p14_normalize_ape_class_hardening(raw: str, expected: str | None) -> None:
    """R5C-1 & R5P-14: Apostrophes, Italian prepositions/conjunctions, EPgl/IPE/pipe, and metric notes."""
    assert normalize_ape_class(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("T/3", (0.0, False)),
        ("T/1", (0.0, True)),
        ("PT/1", (0.0, True)),
        ("T/10", (0.0, False)),
        ("R/4", (0.5, False)),
        ("R/1", (0.5, True)),
        ("S/3", (-1.0, False)),
        ("M/5", (0.7, False)),
        ("T, su 3 piani", (0.0, False)),
        ("Piano T/3", (0.0, False)),
        ("Piano R/4", (0.5, False)),
        ("Piano M/5", (0.7, False)),
    ],
)
def test_r5c8_normalize_floor_single_letter_delimiters(
    raw: str, expected: tuple[float | None, bool]
) -> None:
    """R5C-8: Single-letter floor shorthands with '/' or ',' delimiters never parse denominator as floor."""
    assert normalize_floor(raw) == expected


async def test_r5c4_db_normalizes_provincia_on_write(db: Database) -> None:
    """R5C-4: upsert_cluster and upsert_listing persist canonical provincia codes via normalize_province_code."""
    cid = await db.upsert_cluster(
        PropertyCluster(
            cluster_id="clu-r5c4-mi",
            comune="Milano",
            provincia="Milano",
            min_price_eur=350_000.0,
        )
    )
    lid = await db.upsert_listing(
        Listing(
            portal="immobiliare",
            portal_listing_id="r5c4-1",
            url="https://immobiliare.it/r5c4-1",
            cluster_id=cid,
            comune="Milano",
            provincia="Milano",
            price_eur=350_000.0,
        )
    )
    await db.upsert_cluster(
        PropertyCluster(
            cluster_id="clu-r5c4-mb",
            comune="Monza",
            provincia="Monza e della Brianza",
            min_price_eur=280_000.0,
        )
    )
    await db.add_listing_snapshot(
        listing_id=lid,
        price_eur=330_000.0,
        prev_price_eur=350_000.0,
        condo_fees_monthly=200.0,
        status="active",
    )

    loaded_cluster = await db.get_cluster(cid)
    assert loaded_cluster is not None
    assert loaded_cluster.provincia == "MI"
    assert loaded_cluster.listings[0].provincia == "MI"

    by_sigla = await db.list_clusters(provincia="MI", include_listings=False)
    by_name = await db.list_clusters(provincia="Milano", include_listings=False)
    assert [c.cluster_id for c in by_sigla] == [cid]
    assert [c.cluster_id for c in by_name] == [cid]

    mb_clusters = await db.list_clusters(provincia="MB", include_listings=False)
    assert [c.cluster_id for c in mb_clusters] == ["clu-r5c4-mb"]
    assert mb_clusters[0].provincia == "MB"

    drops_mi = await db.list_price_drops(provincia="MI")
    drops_name = await db.list_price_drops(provincia="Milano")
    assert len(drops_mi) == 1
    assert drops_mi[0]["provincia"] == "MI"
    assert len(drops_name) == 1


async def test_r5c5_db_utc_microsecond_timestamp_normalization(db: Database) -> None:
    """R5C-5: Timestamps normalize to fixed-width UTC microseconds so SQLite MIN/MAX/< compare instants."""
    from case_lombardia_mcp.db import _normalize_utc_iso, _utc_now_iso

    now_s = _utc_now_iso()
    assert len(now_s) == 32
    assert now_s.endswith("+00:00")
    assert "." in now_s
    assert _normalize_utc_iso("2026-07-01T11:30:00+02:00") == "2026-07-01T09:30:00.000000+00:00"
    assert _normalize_utc_iso("2026-07-01T10:00:00Z") == "2026-07-01T10:00:00.000000+00:00"
    assert _normalize_utc_iso("2026-07-01T10:00:00.5+00:00") == "2026-07-01T10:00:00.500000+00:00"
    assert _normalize_utc_iso("2026-07-01T10:00:00") == "2026-07-01T10:00:00.000000+00:00"

    # Insert cluster at 10:00:00Z with price 400k
    cid = "clu-r5c5-tz"
    await db.upsert_cluster(
        PropertyCluster(
            cluster_id=cid,
            comune="Milano",
            provincia="MI",
            min_price_eur=400_000.0,
            initial_min_price=400_000.0,
            earliest_seen_at="2026-07-01T10:00:00Z",
            last_seen_at="2026-07-01T10:00:00Z",
        )
    )
    # Upsert an EARLIER instant expressed in +02:00 (11:30+02:00 == 09:30Z < 10:00Z)
    # and a LATER last_seen_at with sub-second precision (10:00:00.500000+00:00 > 10:00:00Z).
    await db.upsert_cluster(
        PropertyCluster(
            cluster_id=cid,
            comune="Milano",
            provincia="MI",
            min_price_eur=420_000.0,
            initial_min_price=420_000.0,
            earliest_seen_at="2026-07-01T11:30:00+02:00",
            last_seen_at="2026-07-01T10:00:00.500000+00:00",
        )
    )
    reloaded = await db.get_cluster(cid, include_listings=False)
    assert reloaded is not None
    assert reloaded.earliest_seen_at == "2026-07-01T09:30:00.000000+00:00"
    assert reloaded.last_seen_at == "2026-07-01T10:00:00.500000+00:00"
    assert reloaded.initial_min_price == pytest.approx(420_000.0)

    lid = await db.upsert_listing(
        Listing(
            portal="subito",
            portal_listing_id="r5c5-l1",
            url="https://subito.it/r5c5-l1",
            cluster_id=cid,
            comune="Milano",
            portal_published_at="2026-06-30T22:15:00+02:00",
        )
    )
    stored_l = await db.get_listing(lid)
    assert stored_l is not None
    assert stored_l.portal_published_at == "2026-06-30T20:15:00.000000+00:00"


def test_r5c7_r5d8_search_query_numeric_bounds_bools_and_inverted_ranges() -> None:
    """R5C-7 & R5D-8: SearchQuery enforces ge=0, rejects bools on all numeric fields, and rejects inverted ranges."""
    # Valid zero and equal-bound ranges
    q_ok = SearchQuery(
        min_price=0,
        max_price=0,
        min_sqm=50,
        max_sqm=50,
        min_rooms=2,
        max_rooms=2,
        min_bathrooms=0,
        limit=10,
        offset=0,
    )
    assert q_ok.min_price == 0

    # Negative bounds rejected
    for field in ("min_price", "max_price", "min_sqm", "max_sqm", "min_rooms", "max_rooms", "min_bathrooms"):
        with pytest.raises(ValidationError):
            SearchQuery(**{field: -1})  # type: ignore[arg-type]

    # Booleans rejected on ALL numeric fields
    for field in (
        "lat",
        "lon",
        "radius_m",
        "min_price",
        "max_price",
        "min_sqm",
        "max_sqm",
        "min_rooms",
        "max_rooms",
        "min_bathrooms",
        "limit",
        "offset",
    ):
        with pytest.raises(ValidationError, match="boolean"):
            SearchQuery(**{field: True})  # type: ignore[arg-type]

    # Inverted ranges rejected
    with pytest.raises(ValidationError, match="min_price"):
        SearchQuery(min_price=500_000, max_price=300_000)
    with pytest.raises(ValidationError, match="min_sqm"):
        SearchQuery(min_sqm=120, max_sqm=80)
    with pytest.raises(ValidationError, match="min_rooms"):
        SearchQuery(min_rooms=4, max_rooms=2)


async def test_r5c9_db_read_snapshot_transaction_and_single_tx_stats(db: Database) -> None:
    """R5C-9: _run_read runs inside a BEGIN..ROLLBACK WAL snapshot; get_db_stats reads in one transaction."""
    await db.upsert_cluster(PropertyCluster(cluster_id="clu-snap-1", comune="Milano", provincia="MI"))
    poly = {
        "type": "Polygon",
        "coordinates": [[[9.17, 45.45], [9.21, 45.45], [9.21, 45.48], [9.17, 45.48], [9.17, 45.45]]],
    }
    await db.replace_omi_zones_for_comune(
        "F205",
        "MI",
        "20261",
        [{"codice_catastale": "F205", "zona": "B12", "min_lat": 45.45, "max_lat": 45.48, "min_lon": 9.17, "max_lon": 9.21, "geometry_json": poly}],
    )

    def _snapshot_probe(conn: sqlite3.Connection) -> tuple[bool, int, int]:
        in_tx = conn.in_transaction
        count_before = int(conn.execute("SELECT COUNT(*) FROM property_clusters").fetchone()[0])
        # Concurrent committed write on another connection must NOT become visible mid-snapshot
        wconn = sqlite3.connect(db.db_path, timeout=5.0, isolation_level=None)
        try:
            wconn.execute("BEGIN IMMEDIATE;")
            wconn.execute(
                """
                INSERT INTO property_clusters (
                    cluster_id, contract_type, canonical_title, comune,
                    earliest_seen_at, last_seen_at, created_at, updated_at
                ) VALUES ('clu-snap-2', 'sale', '', 'Milano', '2026-07-01T00:00:00.000000+00:00',
                          '2026-07-01T00:00:00.000000+00:00', '2026-07-01T00:00:00.000000+00:00',
                          '2026-07-01T00:00:00.000000+00:00')
                """
            )
            wconn.execute("COMMIT;")
        finally:
            wconn.close()
        count_after = int(conn.execute("SELECT COUNT(*) FROM property_clusters").fetchone()[0])
        return in_tx, count_before, count_after

    in_tx, before, after = await db._run_read(_snapshot_probe)
    assert in_tx is True
    assert before == 1
    assert after == 1  # Same WAL snapshot despite concurrent committed insert!

    # Subsequent read sees the committed row, and get_db_stats executes inside a single _run_read call
    read_calls = 0
    orig_run_read = db._run_read

    async def _counting_read(fn):  # type: ignore[no-untyped-def]
        nonlocal read_calls
        read_calls += 1
        return await orig_run_read(fn)

    db._run_read = _counting_read  # type: ignore[method-assign]
    try:
        stats = await db.get_db_stats()
    finally:
        db._run_read = orig_run_read  # type: ignore[method-assign]

    assert read_calls == 1
    assert stats["tables"]["property_clusters"] == 2
    assert stats["loaded_omi_provinces"] == ["MI"]


async def test_r5t3_upsert_omi_quotations_preserves_mb_over_mi(db: Database) -> None:
    """R5T-3: upsert_omi_quotations preserves existing 'MB' provincia when incoming row carries 'MI'."""
    base_row = {
        "semestre": "20261",
        "codice_catastale": "F704",
        "codice_istat": "108033",
        "comune": "Monza",
        "provincia": "MB",
        "zona": "B1",
        "destinazione": "Residenziale",
        "tipologia": "Abitazioni civili",
        "stato_conservativo": "NORMALE",
        "compr_min": 2800.0,
        "compr_max": 3600.0,
    }
    await db.upsert_omi_quotations([base_row])
    # Re-upsert same key with legacy OMI MI provincia -> MB must be preserved
    await db.upsert_omi_quotations([{**base_row, "provincia": "MI", "compr_max": 3700.0}])
    rows = await db.query_omi_quotations(codice_catastale="F704", zona="B1", semestre="20261")
    assert len(rows) == 1
    assert rows[0]["provincia"] == "MB"
    assert rows[0]["compr_max"] == pytest.approx(3700.0)

    # Reverse: existing 'MI' row can still be upgraded to 'MB'
    other_row = {**base_row, "codice_catastale": "E517", "comune": "Lissone", "provincia": "MI"}
    await db.upsert_omi_quotations([other_row])
    await db.upsert_omi_quotations([{**other_row, "provincia": "MB"}])
    upgraded = await db.query_omi_quotations(codice_catastale="E517", zona="B1", semestre="20261")
    assert len(upgraded) == 1
    assert upgraded[0]["provincia"] == "MB"


@respx.mock
async def test_r5c10_redirect_strips_sensitive_headers_and_redacts_fragments(
    db: Database, tmp_db_path: Path
) -> None:
    """R5C-10: Sensitive headers stripped on cross-origin/downgrade redirects; fragments redacted."""
    # Fragment redaction in redact_url and redact_secrets
    oauth_url = "https://app.example.com/cb#access_token=oauth-secret-999&state=ok"
    red_oauth = redact_url(oauth_url)
    assert "oauth-secret-999" not in red_oauth
    assert "access_token=[REDACTED]" in red_oauth
    assert "state=ok" in red_oauth

    spa_url = "https://app.example.com/#/auth?api_key=spa-key-777&view=map"
    red_spa = redact_url(spa_url)
    assert "spa-key-777" not in red_spa
    assert "api_key=[REDACTED]" in red_spa
    assert "view=map" in red_spa

    raw_text = "Redirected to https://app.example.com/cb#token=frag-tok-123&ok=1"
    red_text = redact_secrets(raw_text)
    assert "frag-tok-123" not in red_text
    assert "#token=[REDACTED]&ok=1" in red_text

    # Cookie redaction in redact_headers
    assert redact_headers({"Cookie": "sid=secret", "Accept": "application/json"}) == {
        "Cookie": "[REDACTED]",
        "Accept": "application/json",
    }

    settings = Settings(db_path=tmp_db_path)
    sensitive = {
        "Authorization": "Bearer secret-auth",
        "X-Goog-Api-Key": "secret-gmaps",
        "x-api-key": "secret-xapi",
        "Proxy-Authorization": "Basic c2VjcmV0",
        "Cookie": "session=secret-cookie",
        "X-Trace-Id": "trace-keep",
    }

    cross_seen: list[httpx.Request] = []
    downgrade_seen: list[httpx.Request] = []
    same_seen: list[httpx.Request] = []

    respx.get("https://origin.example.com/cross").mock(
        side_effect=lambda req: (
            cross_seen.append(req),
            httpx.Response(302, headers={"Location": "https://other.example.com/dest"}),
        )[1]
    )
    respx.get("https://other.example.com/dest").mock(
        side_effect=lambda req: (
            cross_seen.append(req),
            httpx.Response(200, json={"hop": "cross"}, headers={"Content-Type": "application/json"}),
        )[1]
    )

    respx.get("https://origin.example.com/downgrade").mock(
        side_effect=lambda req: (
            downgrade_seen.append(req),
            httpx.Response(302, headers={"Location": "http://origin.example.com/plain"}),
        )[1]
    )
    respx.get("http://origin.example.com/plain").mock(
        side_effect=lambda req: (
            downgrade_seen.append(req),
            httpx.Response(200, json={"hop": "plain"}, headers={"Content-Type": "application/json"}),
        )[1]
    )

    respx.get("https://origin.example.com/same").mock(
        side_effect=lambda req: (
            same_seen.append(req),
            httpx.Response(302, headers={"Location": "/same-dest"}),
        )[1]
    )
    respx.get("https://origin.example.com/same-dest").mock(
        side_effect=lambda req: (
            same_seen.append(req),
            httpx.Response(200, json={"hop": "same"}, headers={"Content-Type": "application/json"}),
        )[1]
    )

    async with HttpClient(settings=settings, db=db, host_rate_limits={}) as client:
        r_cross = await client.request("GET", "https://origin.example.com/cross", headers=sensitive)
        r_down = await client.request("GET", "https://origin.example.com/downgrade", headers=sensitive)
        r_same = await client.request("GET", "https://origin.example.com/same", headers=sensitive)

    assert r_cross.status_code == 200
    assert len(r_cross.history) == 1
    assert r_down.status_code == 200
    assert len(r_down.history) == 1
    assert r_same.status_code == 200
    assert len(r_same.history) == 1

    # First hop received all sensitive headers; cross-origin & downgrade second hops stripped ALL of them
    for seen in (cross_seen, downgrade_seen):
        assert len(seen) == 2
        assert seen[0].headers.get("x-goog-api-key") == "secret-gmaps"
        assert seen[0].headers.get("authorization") == "Bearer secret-auth"
        for hdr in ("authorization", "x-goog-api-key", "x-api-key", "proxy-authorization", "cookie"):
            assert hdr not in seen[1].headers
        assert seen[1].headers.get("x-trace-id") == "trace-keep"

    # Same-origin HTTPS redirect preserves sensitive headers
    assert len(same_seen) == 2
    assert same_seen[1].headers.get("x-goog-api-key") == "secret-gmaps"
    assert same_seen[1].headers.get("authorization") == "Bearer secret-auth"


@respx.mock
async def test_r5c12_http_client_single_flight_cache_coalescing(
    db: Database, tmp_db_path: Path
) -> None:
    """R5C-12: Concurrent cold cache misses coalesce into one upstream request and clean up idle locks."""
    settings = Settings(db_path=tmp_db_path)
    counts = {"get_json": 0, "post_json": 0, "get_text": 0}

    async def _slow_get_json(_req: httpx.Request) -> httpx.Response:
        counts["get_json"] += 1
        await asyncio.sleep(0.05)
        return httpx.Response(200, json={"v": 42}, headers={"Content-Type": "application/json"})

    async def _slow_post_json(_req: httpx.Request) -> httpx.Response:
        counts["post_json"] += 1
        await asyncio.sleep(0.05)
        return httpx.Response(200, json={"p": 99}, headers={"Content-Type": "application/json"})

    async def _slow_get_text(_req: httpx.Request) -> httpx.Response:
        counts["get_text"] += 1
        await asyncio.sleep(0.05)
        return httpx.Response(200, text="hello-single-flight", headers={"Content-Type": "text/plain"})

    respx.get("https://sf.example.com/data.json").mock(side_effect=_slow_get_json)
    respx.post("https://sf.example.com/query").mock(side_effect=_slow_post_json)
    respx.get("https://sf.example.com/doc.txt").mock(side_effect=_slow_get_text)

    async with HttpClient(settings=settings, db=db, host_rate_limits={}) as client:
        res_get = await asyncio.gather(
            *(
                client.get_json(
                    "https://sf.example.com/data.json",
                    cache_provider="test",
                    cache_operation="sf_get",
                    cache_ttl_seconds=60,
                )
                for _ in range(5)
            )
        )
        res_post = await asyncio.gather(
            *(
                client.post_json(
                    "https://sf.example.com/query",
                    json_body={"q": 1},
                    cache_provider="test",
                    cache_operation="sf_post",
                    cache_ttl_seconds=60,
                )
                for _ in range(5)
            )
        )
        res_text = await asyncio.gather(
            *(
                client.get_text(
                    "https://sf.example.com/doc.txt",
                    cache_provider="test",
                    cache_operation="sf_text",
                    cache_ttl_seconds=60,
                )
                for _ in range(5)
            )
        )
        assert len(client._inflight_locks) == 0

    assert counts == {"get_json": 1, "post_json": 1, "get_text": 1}
    assert res_get == [{"v": 42}] * 5
    assert res_post == [{"p": 99}] * 5
    assert res_text == ["hello-single-flight"] * 5


def test_r5d7_dead_code_removed_and_geo_math_none_geometry() -> None:
    """R5D-7 & --warn-unreachable: dead symbols removed and point_in_geojson accepts None cleanly."""
    from case_lombardia_mcp import lombardia as lombardia_mod

    assert not hasattr(lombardia_mod, "CLIMATIC_ZONES")
    assert not hasattr(Database, "get_match_between")
    assert point_in_geojson(45.4642, 9.1900, None) is False


def test_r5r4_ape_parenthetical_anchoring_and_stripped_metric_notes() -> None:
    """R5R-4: Reject mid-sentence parenthetical prose; accept class with trailing missing metric notes."""
    from case_lombardia_mcp.shared_utils import normalize_ape_class

    assert normalize_ape_class("A (circa) 500m dal centro") is None
    assert normalize_ape_class("E (come noto) luminoso") is None
    assert normalize_ape_class("G - EPgl,nren non indicato") == "G"
    assert normalize_ape_class("B: IPE n.d.") == "B"
    assert normalize_ape_class("g (290 kWh/m2a)") == "G"


def test_r5r5_floor_slash_abbreviations_and_single_level_exclusion() -> None:
    """R5R-5: Guard s/ascensore & s/a from basement; guard 'su 1 livello' from is_top_floor."""
    from case_lombardia_mcp.shared_utils import (
        ITALIAN_ORDINALS,
        normalize_floor,
        parse_finite_float,
    )

    assert normalize_floor("3° piano, s/ascensore") == (3.0, False)
    assert normalize_floor("2° piano s/a") == (2.0, False)
    assert normalize_floor("Piano terra su 1 livello") == (0.0, False)
    assert normalize_floor("Piano rialzato su 1 livello") == (0.5, False)
    # Valid slash-with-digit and single-story notations still work
    assert normalize_floor("s/3") == (-1.0, False)
    assert normalize_floor("t/1") == (0.0, True)
    assert normalize_floor("r/1") == (0.5, True)

    # R5DR-4: shared canonical helpers
    assert ITALIAN_ORDINALS["terzo"] == 3.0
    assert parse_finite_float("42.5") == 42.5
    assert parse_finite_float(True) is None
    assert parse_finite_float(float("nan")) is None
    assert parse_finite_float(float("inf")) is None


@respx.mock
async def test_r5r6_malformed_redirect_location_wrapped_in_redacted_http_error(
    tmp_path: Path,
) -> None:
    """R5R-6: Malformed Location header raises RedactedHttpError (not raw httpx.InvalidURL) with redaction."""
    secret = "SUPER_SECRET_REDIRECT_KEY_999"
    settings = Settings(db_path=tmp_path / "r5r6.sqlite", google_maps_api_key=secret)
    respx.get("https://redir.example.com/start").mock(
        return_value=httpx.Response(
            302,
            headers={"Location": f"http://[::1/bad?key={secret}"},
        )
    )
    async with HttpClient(settings=settings, host_rate_limits={}) as client:
        with pytest.raises(RedactedHttpError) as exc_info:
            await client.get_text("https://redir.example.com/start")
    assert secret not in str(exc_info.value)







