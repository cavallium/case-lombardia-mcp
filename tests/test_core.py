from __future__ import annotations

import asyncio
import csv
import gzip
import io
import logging
import sqlite3
from importlib.resources import files
from pathlib import Path

import httpx
import pytest
import respx

from case_lombardia_mcp import __version__
from case_lombardia_mcp.config import (
    EXCLUDED_FTTH_MCP,
    EXCLUDED_TPL_MCP,
    MAX_IMPORT_BYTES,
    Settings,
)
from case_lombardia_mcp.db import EXPECTED_TABLES, Database
from case_lombardia_mcp.geo_math import (
    CoordinateValidationError,
    geojson_bbox,
    haversine_m,
    initial_bearing_deg,
    point_in_geojson,
    utm32n_to_wgs84,
    validate_lombardia_coords,
    wgs84_to_utm32n,
)
from case_lombardia_mcp.http_client import (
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
    SearchQuery,
    SeismicHazard,
    ShortlistItem,
    TcoMortgageResult,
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
    assert dossier.cadastre is not None and dossier.cadastre.foglio == 389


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
    assert default_p is not None and default_p.profile_id == p2.profile_id
    p1_reloaded = await db.get_buyer_profile("p1")
    assert p1_reloaded is not None and p1_reloaded.is_default is False

    # Shortlist & snapshots
    await db.upsert_cluster(PropertyCluster(cluster_id="c-sl", comune="Milano", min_price_eur=300000, max_price_eur=320000))
    lid = await db.upsert_listing(
        Listing(portal="subito", portal_listing_id="sl-1", url="https://subito.it/sl-1", cluster_id="c-sl", price_eur=300000, comune="Milano")
    )
    await db.add_listing_snapshot(listing_id=lid, price_eur=300000, prev_price_eur=320000, condo_fees_monthly=150, status="active")
    drops = await db.list_price_drops()
    assert len(drops) == 1 and drops[0]["price_delta_eur"] == -20000.0
    sl = await db.upsert_shortlist_item(ShortlistItem(cluster_id="c-sl", status="visited", user_rating=4, notes="Luminoso"))
    assert sl.status == "visited" and sl.user_rating == 4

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
    assert len(bbox_hits) == 1 and bbox_hits[0]["zona"] == "B12"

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
    assert len(q_hits) == 1 and q_hits[0]["compr_min"] == 8700.0


def test_lombardia_full_province_names_climatic_and_omi() -> None:
    """CR-5: get_climatic_zone and to_omi_province normalize full province names via resolve_province."""
    assert get_climatic_zone("SONDRIO") == "F"
    assert get_climatic_zone("Sondrio") == "F"
    assert get_climatic_zone("Milano") == "E"
    assert get_climatic_zone("Monza e della Brianza") == "E"
    assert to_omi_province("Milano") == "MI"
    assert to_omi_province("Monza e della Brianza") == "MI"
    assert to_omi_province("SONDRIO") == "SO"
    with pytest.raises(ValueError):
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


