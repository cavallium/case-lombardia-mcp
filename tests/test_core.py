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
    CLIMATIC_ZONES,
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

    assert CLIMATIC_ZONES["SO"] == "F"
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



