"""Offline deterministic tests for CaseLombardiaOrchestrator and the 18-tool stdio MCP server."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from case_lombardia_mcp.config import Settings
from case_lombardia_mcp.db import Database
from case_lombardia_mcp.http_client import HttpClient
from case_lombardia_mcp.models import (
    CadastreInfo,
    CommuteLeg,
    CommuteMatrixResult,
    EnvironmentCheck,
    GeoPoint,
    HydroHazard,
    Listing,
    NeighborhoodAudit,
    OmiValuation,
    PortalSearchResult,
    PortalStatus,
    SearchQuery,
    SeismicHazard,
)
from case_lombardia_mcp.orchestrator import CaseLombardiaOrchestrator
from case_lombardia_mcp.server import EXPECTED_TOOL_NAMES, create_server

REPO_ROOT = Path(__file__).resolve().parents[1]

# Forbidden sibling-MCP domain tokens that must NEVER appear in registered tool names/schemas/descriptions
_FORBIDDEN_SCOPE_TOKENS = (
    "ftth",
    "fttc",
    "fwa",
    "openfiber",
    "open_fiber",
    "fibercop",
    "agcom",
    "broadband",
    "fibra",
    "gtfs",
    "trenord",
    "public_transport",
    "transit",
)


def _extract_tool_json_payload(result: Any) -> dict[str, Any]:
    """Extract dict payload from mcp CallToolResult across mcp 1.x / 2.x."""
    structured = getattr(result, "structured_content", None) or getattr(
        result, "structuredContent", None
    )
    if isinstance(structured, dict):
        return structured
    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", None)
        if isinstance(text, str) and text.strip():
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
            except ValueError:
                return {"raw_text": text}
    return {}


def _extract_error_text(result: Any) -> str:
    parts: list[str] = []
    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            parts.append(text)
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 1. Real MCP stdio Handshake + 18-Tool Schema & AC-8 Scope Exclusion Checks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mcp_stdio_handshake_18_tools_and_scope_exclusions(tmp_path: Path) -> None:
    """Real stdio MCP client handshake verifies all 18 tools, schemas, and AC-8 exclusions."""
    db_file = tmp_path / "stdio_mcp.db"
    env = dict(os.environ)
    env["CASE_LOMBARDIA_DB_PATH"] = str(db_file)
    # Deliberately set a dummy secret to prove system_status_and_sync never leaks values
    dummy_secret = "SUPER_SECRET_KEY_VALUE_987654321"
    env["GOOGLE_MAPS_API_KEY"] = dummy_secret
    env.pop("IDEALISTA_API_KEY", None)
    env.pop("IDEALISTA_API_SECRET", None)
    env.pop("APIFY_TOKEN", None)

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "case_lombardia_mcp.server"],
        cwd=str(REPO_ROOT),
        env=env,
    )

    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            init_res = await session.initialize()
            assert init_res.server_info.name == "case-lombardia-mcp"

            tools_res = await session.list_tools()
            tools = list(tools_res.tools)
            names = [t.name for t in tools]

            assert len(tools) == 18
            assert set(names) == set(EXPECTED_TOOL_NAMES)
            assert names == list(EXPECTED_TOOL_NAMES)

            # Verify valid JSON Schema and AC-8 zero FTTH / TPL leakage
            for tool in tools:
                schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None)
                assert isinstance(schema, dict), f"Tool {tool.name} missing JSON schema"
                assert schema.get("type") == "object"
                assert "properties" in schema

                blob = json.dumps(
                    {
                        "name": tool.name,
                        "description": tool.description or "",
                        "schema": schema,
                    },
                    ensure_ascii=False,
                ).lower()
                for token in _FORBIDDEN_SCOPE_TOKENS:
                    assert not re.search(rf"\b{re.escape(token)}\b", blob), (
                        f"Tool {tool.name} leaked forbidden excluded-scope token {token!r}"
                    )

            # AC-8 runtime check: maps_commute_matrix(mode="transit") -> clean error citing tpl-lombardia-mcp
            transit_res = await session.call_tool(
                "maps_commute_matrix",
                arguments={
                    "origin_lat": 45.4642,
                    "origin_lon": 9.1900,
                    "destinations": [{"name": "Centrale", "lat": 45.4859, "lon": 9.2043}],
                    "mode": "transit",
                },
            )
            assert transit_res.is_error is True
            err_text = _extract_error_text(transit_res)
            assert "tpl-lombardia-mcp" in err_text

            # Secret hygiene check via real MCP tool call: system_status_and_sync
            status_res = await session.call_tool("system_status_and_sync", arguments={})
            assert status_res.is_error is not True
            status_payload = _extract_tool_json_payload(status_res)
            assert status_payload["server"] == "case-lombardia-mcp"
            assert status_payload["configured_env_vars"]["GOOGLE_MAPS_API_KEY"] is True
            assert status_payload["configured_env_vars"]["APIFY_TOKEN"] is False
            serialized = json.dumps(status_payload)
            assert dummy_secret not in serialized


# ---------------------------------------------------------------------------
# 2. 3-Stage property_full_dossier Partial-Failure & Timeout Degradation Test
# ---------------------------------------------------------------------------


class _PartialFailTerritorial:
    """Stub TerritorialService: Catasto & Seismic succeed, OMI raises error, Hydro hangs -> timeout."""

    async def lookup_parcel(self, lat: float, lon: float, **_kw: Any) -> CadastreInfo:
        return CadastreInfo(
            lat=lat,
            lon=lon,
            codice_belfiore="F205",
            foglio=389,
            particella="97",
            provincia="MI",
            comune="Milano",
            parcel_area_sqm=2500.0,
            geometry_updated_at="2021-06-30",
            attributions=["Agenzia delle Entrate – Cartografia Catastale (CC-BY 4.0)"],
        )

    async def get_valuation(self, **_kw: Any) -> OmiValuation:
        raise RuntimeError("Simulated OMI upstream outage")

    async def assess_hydro(self, lat: float, lon: float, **_kw: Any) -> HydroHazard:
        await asyncio.sleep(2.0)  # Exceeds tight test timeout (0.1s)
        return HydroHazard(lat=lat, lon=lon, risk_tier="low")

    async def assess_seismic(self, lat: float | None = None, lon: float | None = None, **_kw: Any) -> SeismicHazard:
        return SeismicHazard(
            lat=lat,
            lon=lon,
            cod_istat="015146",
            comune="Milano",
            provincia="MI",
            zona_sismica="3",
            ag_max_comune=0.056,
            ag_point=0.051,
            attributions=["Dipartimento della Protezione Civile – Classificazione Sismica (Maggio 2025, CC-BY 4.0)"],
        )


class _FastStubMaps:
    """Stub MapsService where geocode, neighborhood, environment, and commute succeed quickly."""

    async def geocode(self, query: str, **_kw: Any) -> list[GeoPoint]:
        return [
            GeoPoint(
                lat=45.46745,
                lon=9.18955,
                formatted_address="Via Torino 21, Milano, MI",
                comune="Milano",
                provincia="MI",
                precision="exact",
                provider="nominatim",
                attributions=["OpenStreetMap contributors (ODbL)"],
            )
        ]

    async def neighborhood_audit(self, lat: float, lon: float, **_kw: Any) -> NeighborhoodAudit:
        return NeighborhoodAudit(
            lat=lat,
            lon=lon,
            quietness_score=74.0,
            walkability_score=92.0,
            amenity_counts={"supermarket_grocery": 6, "pharmacy_clinic": 4},
            attributions=["OpenStreetMap contributors (ODbL)"],
        )

    async def environment_check(self, lat: float, lon: float, **_kw: Any) -> EnvironmentCheck:
        return EnvironmentCheck(
            lat=lat,
            lon=lon,
            elevation_m=122.0,
            air_quality={"european_aqi": 38},
            solar={"annual_kwh_m2": 1350.0},
            attributions=["Open-Meteo (CC-BY 4.0)"],
        )

    async def commute_matrix(
        self,
        origin_lat: float,
        origin_lon: float,
        destinations: list[dict[str, Any]],
        *,
        mode: str = "drive",
        **_kw: Any,
    ) -> CommuteMatrixResult:
        return CommuteMatrixResult(
            origin_lat=origin_lat,
            origin_lon=origin_lon,
            mode=mode,  # type: ignore[arg-type]
            provider="valhalla",
            legs=[
                CommuteLeg(
                    destination_name=str(d["name"]),
                    destination_lat=float(d["lat"]),
                    destination_lon=float(d["lon"]),
                    mode=mode,  # type: ignore[arg-type]
                    distance_m=3200.0,
                    duration_s=600.0,
                    duration_min=10.0,
                    provider="valhalla",
                )
                for d in destinations
            ],
            attributions=["OpenStreetMap contributors (ODbL)"],
        )

    def provider_status(self) -> dict[str, Any]:
        return {"google_maps_enabled": False}


@pytest.mark.asyncio
async def test_property_full_dossier_3stage_partial_failure(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """When 2 Stage 2 branches timeout/fail, dossier still succeeds with fast branches & degraded_features."""
    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        territorial=_PartialFailTerritorial(),  # type: ignore[arg-type]
        maps=_FastStubMaps(),  # type: ignore[arg-type]
        branch_timeouts={
            "catasto": 1.0,
            "omi": 1.0,
            "hydro": 0.1,  # forces hydro timeout
            "seismic": 1.0,
            "neighborhood": 1.0,
            "environment": 1.0,
            "commute": 1.0,
        },
    )
    await orch.initialize()

    # Save a buyer profile so Stage 3 scoring also executes
    from case_lombardia_mcp.intelligence import build_default_profile

    prof = build_default_profile(profile_id="picky-mi", name="Picky MI", contract_type="sale")
    prof.commute_pois = [{"name": "Ufficio", "lat": 45.4859, "lon": 9.2043, "max_min": 25}]
    await orch.buyer_intel.save_profile(prof)

    dossier = await orch.property_full_dossier(
        address="Via Torino 21, Milano",
        asking_price_eur=420_000,
        sqm=85.0,
        ape_class="C",
        title="Trilocale luminoso ristrutturato",
        description="Appartamento al terzo piano con ascensore, non arredato, libero subito.",
        floor_num=3.0,
        has_elevator=True,
        profile_id="picky-mi",
        commute_mode="bike",
    )

    # Stage 1 geocode succeeded
    assert dossier.geocode is not None
    assert dossier.geocode.comune == "Milano"

    # Stage 2 fast branches succeeded
    assert dossier.cadastre is not None
    assert dossier.cadastre.codice_belfiore == "F205"
    assert dossier.cadastre.foglio == 389
    assert dossier.hazard_assessment is not None
    assert dossier.hazard_assessment.seismic is not None
    assert dossier.hazard_assessment.seismic.zona_sismica == "3"
    assert dossier.hazard_assessment.hydro is None
    assert dossier.neighborhood_audit is not None
    assert dossier.neighborhood_audit.walkability_score == 92.0
    assert dossier.environment_check is not None
    assert dossier.environment_check.elevation_m == 122.0
    assert dossier.commute_matrix is not None
    assert dossier.commute_matrix.mode == "bike"
    assert len(dossier.commute_matrix.legs) == 1

    # Stage 2 failed/timed-out branches cleanly recorded without crashing dossier
    assert dossier.omi_valuation is None
    assert "hydro_timeout" in dossier.degraded_features
    assert "omi_failed:RuntimeError" in dossier.degraded_features

    # Stage 3 risk, TCO, and scoring all ran cleanly
    assert dossier.risk_analysis is not None
    assert dossier.risk_analysis.ape_assessment is not None
    assert dossier.risk_analysis.ape_assessment.ape_class == "C"
    assert dossier.tco_mortgage is not None
    assert dossier.tco_mortgage.monthly_mortgage_eur > 0
    assert dossier.cluster_score is not None
    assert dossier.cluster_score.passed_hard_rules is True
    assert dossier.cluster_score.composite_score > 50.0

    # Deduplicated official attributions preserved
    assert len(dossier.attributions) == len(set(dossier.attributions))
    assert "OpenStreetMap contributors (ODbL)" in dossier.attributions

    # Transit mode strictly rejected in property_full_dossier too (AC-8)
    with pytest.raises(ValueError, match="tpl-lombardia-mcp"):
        await orch.property_full_dossier(
            lat=45.46745,
            lon=9.18955,
            commute_mode="transit",
        )


# ---------------------------------------------------------------------------
# 3. End-to-End Offline Workflow Test (Search/Import -> Dedup -> Inspect -> Profile -> Rank -> Shortlist -> Status)
# ---------------------------------------------------------------------------


class _StubPortalRegistry:
    """Offline portal registry returning two cross-portal duplicate listings + one risky listing."""

    async def search(self, query: SearchQuery) -> PortalSearchResult:
        l1 = Listing(
            portal="subito",
            portal_listing_id="id:ad:111111",
            url="https://www.subito.it/appartamenti/trilocale-milano-111111.htm",
            contract_type="sale",
            property_type="apartment",
            title="Trilocale ristrutturato Via Torino 21 Milano",
            description="Terzo piano con ascensore, doppia esposizione, classe B.",
            price_eur=395_000,
            condo_fees_monthly=180,
            sqm=85.0,
            rooms=3,
            bathrooms=1,
            floor_raw="3",
            floor_num=3.0,
            has_elevator=True,
            ape_class="B",
            provincia="MI",
            comune="Milano",
            quartiere="Centro",
            address_raw="Via Torino 21",
            lat=45.4628,
            lon=9.1856,
            coord_precision="exact",
            agency_name="Agenzia Alfa Milano",
        )
        l2 = Listing(
            portal="immobiliare",
            portal_listing_id="222222",
            url="https://www.immobiliare.it/annunci/222222/",
            contract_type="sale",
            property_type="apartment",
            title="Trilocale ristrutturato in Via Torino 21",
            description="Terzo piano con ascensore, luminoso, doppia esposizione.",
            price_eur=415_000,
            condo_fees_monthly=180,
            sqm=86.0,
            rooms=3,
            bathrooms=1,
            floor_raw="3",
            floor_num=3.0,
            has_elevator=True,
            ape_class="B",
            provincia="MI",
            comune="Milano",
            quartiere="Centro",
            address_raw="Via Torino, 21",
            lat=45.46281,
            lon=9.18562,
            coord_precision="exact",
            agency_name="Agenzia Beta Case",
        )
        return PortalSearchResult(
            query=query,
            listings=[l1, l2],
            portal_status={
                "subito": PortalStatus(
                    portal="subito",
                    status="live",
                    backend="subito_hades_direct",
                    search_url="https://www.subito.it/annunci-lombardia/vendita/appartamenti/milano/milano/",
                    fetched_count=1,
                ),
                "immobiliare": PortalStatus(
                    portal="immobiliare",
                    status="deep_link_only",
                    backend="direct",
                    search_url="https://www.immobiliare.it/vendita-case/milano/",
                ),
            },
        )


@pytest.mark.asyncio
async def test_end_to_end_offline_workflow(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """Full offline workflow: search -> dedup -> import -> price drop -> inspect -> profile -> rank -> shortlist -> status."""
    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        portals=_StubPortalRegistry(),  # type: ignore[arg-type]
    )
    await orch.initialize()

    # Step 1: search_listings auto-ingests and deduplicates cross-portal listings into 1 cluster w/ agency price spread
    search_res = await orch.search_listings(SearchQuery(comune="Milano", provincia="MI"))
    assert len(search_res.clusters) == 1
    good_cluster = search_res.clusters[0]
    assert good_cluster.active_listing_cnt == 2
    assert good_cluster.agency_cnt == 2
    assert good_cluster.min_price_eur == 395_000
    assert good_cluster.max_price_eur == 415_000
    assert good_cluster.price_spread_eur == 20_000

    # Step 2: import_listings offline manual import of a red-flagged listing (occupied + nuda proprietà)
    imp_res = await orch.import_listings(
        source_type="manual",
        content={
            "portal": "idealista",
            "portal_listing_id": "999001",
            "url": "https://www.idealista.it/immobile/999001/",
            "title": "Bilocale nuda proprietà",
            "description": "Non arredato, attualmente locato con contratto 4+4. Classe G.",
            "price_eur": 220_000,
            "sqm": 55,
            "rooms": 2,
            "floor_raw": "4",
            "has_elevator": False,
            "ape_class": "G",
            "provincia": "MI",
            "comune": "Milano",
            "address_raw": "Via Padova 150",
            "lat": 45.499,
            "lon": 9.235,
            "coord_precision": "exact",
        },
    )
    assert imp_res["imported_count"] == 1
    bad_cluster_id = imp_res["clusters"][0]["cluster_id"]
    bad_codes = {rf["code"] for rf in imp_res["clusters"][0]["red_flags"]}
    assert "NUDA_PROPRIETA" in bad_codes
    assert "OCCUPATO_A_REDDITO" in bad_codes

    # Step 3: re-import subito listing at reduced price -> creates price-drop snapshot
    await orch.import_listings(
        source_type="manual",
        content={
            "portal": "subito",
            "portal_listing_id": "id:ad:111111",
            "url": "https://www.subito.it/appartamenti/trilocale-milano-111111.htm",
            "title": "Trilocale ristrutturato Via Torino 21 Milano",
            "description": "Terzo piano con ascensore, doppia esposizione, classe B.",
            "price_eur": 380_000,
            "condo_fees_monthly": 180,
            "sqm": 85.0,
            "rooms": 3,
            "bathrooms": 1,
            "floor_raw": "3",
            "has_elevator": True,
            "ape_class": "B",
            "provincia": "MI",
            "comune": "Milano",
            "address_raw": "Via Torino 21",
            "lat": 45.4628,
            "lon": 9.1856,
            "coord_precision": "exact",
            "agency_name": "Agenzia Alfa Milano",
        },
    )

    # Step 4: inspect_tracked_properties (cluster detail, price_drops, price_spreads, mark_removed)
    inspected = await orch.inspect_tracked_properties(
        action="inspect", cluster_id=good_cluster.cluster_id
    )
    assert inspected["found"] is True
    assert inspected["cluster"]["min_price_eur"] == 380_000

    drops = await orch.inspect_tracked_properties(action="price_drops")
    assert drops["count"] == 1
    assert drops["price_drops"][0]["price_delta_eur"] == -15_000

    spreads = await orch.inspect_tracked_properties(action="price_spreads")
    assert spreads["count"] >= 1
    assert spreads["clusters"][0]["cluster_id"] == good_cluster.cluster_id

    # Step 5: pro_buyer_profile + pro_score_and_rank
    from case_lombardia_mcp.intelligence import build_default_profile

    prof = build_default_profile(profile_id="strict-mi", name="Strict MI", contract_type="sale")
    prof.hard_rules["max_price_eur"] = 450_000
    prof.hard_rules["min_sqm"] = 70
    await orch.buyer_intel.save_profile(prof)

    ranked = await orch.score_and_rank(profile_id="strict-mi", include_failed=True)
    assert ranked["total_evaluated"] == 2
    assert ranked["passed_count"] == 1
    assert ranked["ranked"][0]["cluster_id"] == good_cluster.cluster_id
    assert ranked["ranked"][0]["passed_hard_rules"] is True
    assert ranked["ranked"][0]["composite_score"] > 60.0
    assert ranked["ranked"][1]["cluster_id"] == bad_cluster_id
    assert ranked["ranked"][1]["passed_hard_rules"] is False
    assert ranked["ranked"][1]["composite_score"] == 0.0

    # Step 6: pro_shortlist with Italian visit checklist updates
    sl = await orch.buyer_intel.save_to_shortlist(
        good_cluster.cluster_id,
        status="visited",
        user_rating=5,
        notes="Ottima luce naturale, silenzioso sul cortile interno",
        checklist_updates={"ape_valido": True, "verbali_assemblea_2_anni": {"checked": True, "note": "Nessuna spesa"}},
    )
    assert sl.status == "visited"
    assert sl.user_rating == 5
    assert sl.visit_checklist["ape_valido"]["checked"] is True
    assert sl.visit_checklist["verbali_assemblea_2_anni"]["note"] == "Nessuna spesa"

    # Step 7: mark_removed
    rem = await orch.inspect_tracked_properties(
        action="mark_removed", portal="idealista", portal_listing_id="999001"
    )
    assert rem["updated"] is True

    # Step 8: system_status_and_sync
    status = await orch.system_status_and_sync()
    assert status["database"]["tables"]["property_clusters"] == 2
    assert status["database"]["tables"]["listings"] == 3
    assert status["database"]["tables"]["shortlist_items"] == 1
    assert status["database"]["tables"]["buyer_profiles"] == 1
    assert status["excluded_sibling_mcps"]["broadband_connectivity"] == "fibra-italia-mcp"
    assert status["excluded_sibling_mcps"]["public_transport_routing"] == "tpl-lombardia-mcp"

    # Also verify offline URL import rejects arbitrary URLs without outbound HTTP
    from case_lombardia_mcp.portals import ImportSecurityError

    with pytest.raises(ImportSecurityError):
        await orch.import_listings(source_type="url", url="https://evil.example.com/listing/1")

    parsed_url = await orch.import_listings(
        source_type="url", url="https://www.immobiliare.it/annunci/12345678/"
    )
    assert parsed_url["imported_count"] == 0
    assert parsed_url["parsed_url"]["portal"] == "immobiliare"
    assert parsed_url["parsed_url"]["portal_listing_id"] == "12345678"
    assert "id:ad:<item_id>:list:<list_id>" in parsed_url["note"]
    assert "Subito URLs/URNs" not in parsed_url["note"]

    with pytest.raises(ImportSecurityError, match=r"id:ad:<item_id>:list:<list_id>"):
        await orch.import_listings(source_type="subito_urn")


@pytest.mark.asyncio
async def test_create_server_registers_exact_18_tools(test_settings: Settings, db: Database, http_client: HttpClient) -> None:
    """In-process FastMCP/MCPServer sanity test verifying all 18 tool names."""
    orch = CaseLombardiaOrchestrator(settings=test_settings, db=db, http_client=http_client)
    server, _ = create_server(orch)
    tools = await server.list_tools()
    assert [t.name for t in tools] == list(EXPECTED_TOOL_NAMES)
    assert len(tools) == 18


@pytest.mark.asyncio
async def test_cr7_pro_buyer_profile_and_pro_shortlist_partial_updates(
    test_settings: Settings, db: Database, http_client: HttpClient
) -> None:
    """CR-7: MCP pro_buyer_profile & pro_shortlist partial updates preserve contract_type, is_default, and status."""
    from case_lombardia_mcp.models import PropertyCluster

    orch = CaseLombardiaOrchestrator(settings=test_settings, db=db, http_client=http_client)
    await orch.initialize()
    server, _ = create_server(orch)

    async def _call(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        raw = await server.call_tool(tool_name, args)
        if isinstance(raw, tuple):
            # FastMCP returns (content_blocks, structured_dict)
            if len(raw) >= 2 and isinstance(raw[1], dict):
                return raw[1]
            blocks = raw[0]
            if blocks and hasattr(blocks[0], "text"):
                return json.loads(blocks[0].text)
        if isinstance(raw, list) and raw and hasattr(raw[0], "text"):
            return json.loads(raw[0].text)
        return _extract_tool_json_payload(raw)

    # 1. Create a default 'rent' buyer profile
    p1 = await _call(
        "pro_buyer_profile",
        {
            "action": "save",
            "profile_id": "rent-mi",
            "name": "Affitto Milano",
            "contract_type": "rent",
            "is_default": True,
            "hard_rules": {"max_price_eur": 1500},
        },
    )
    assert p1["profile"]["contract_type"] == "rent"
    assert p1["profile"]["is_default"] is True

    # 2. Partial update omitting contract_type and is_default -> MUST preserve 'rent' and True!
    p2 = await _call(
        "pro_buyer_profile",
        {
            "action": "save",
            "profile_id": "rent-mi",
            "name": "Affitto Milano Aggiornato",
        },
    )
    assert p2["profile"]["contract_type"] == "rent"
    assert p2["profile"]["is_default"] is True
    assert p2["profile"]["hard_rules"]["max_price_eur"] == 1500

    # 3. Explicit is_default=False -> MUST unset is_default while preserving contract_type='rent'
    p3 = await _call(
        "pro_buyer_profile",
        {
            "action": "save",
            "profile_id": "rent-mi",
            "is_default": False,
        },
    )
    assert p3["profile"]["contract_type"] == "rent"
    assert p3["profile"]["is_default"] is False

    # 4. pro_shortlist partial update preserves status='visited'
    await db.upsert_cluster(PropertyCluster(cluster_id="clu-mcp-sl", comune="Milano"))
    sl1 = await _call(
        "pro_shortlist",
        {"action": "save", "cluster_id": "clu-mcp-sl", "status": "visited", "notes": "Vista ok"},
    )
    assert sl1["item"]["status"] == "visited"

    sl2 = await _call(
        "pro_shortlist",
        {"action": "save", "cluster_id": "clu-mcp-sl", "user_rating": 5},
    )
    assert sl2["item"]["status"] == "visited"
    assert sl2["item"]["user_rating"] == 5
    assert sl2["item"]["notes"] == "Vista ok"

    # New shortlist item without status defaults to 'shortlisted'
    await db.upsert_cluster(PropertyCluster(cluster_id="clu-mcp-sl-new", comune="Milano"))
    sl_new = await _call(
        "pro_shortlist",
        {"action": "save", "cluster_id": "clu-mcp-sl-new", "notes": "Nuovo"},
    )
    assert sl_new["item"]["status"] == "shortlisted"

