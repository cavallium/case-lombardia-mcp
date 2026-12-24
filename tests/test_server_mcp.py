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
from case_lombardia_mcp.server import EXPECTED_TOOL_NAMES, _ToolError, create_server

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

    async with (
        stdio_client(params) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as session,
    ):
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


async def _call_server_tool(server: Any, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    raw = await server.call_tool(tool_name, args)
    if isinstance(raw, tuple):
        if len(raw) >= 2 and isinstance(raw[1], dict):
            return raw[1]
        blocks = raw[0]
        if blocks and hasattr(blocks[0], "text"):
            return json.loads(blocks[0].text)
    if isinstance(raw, list) and raw and hasattr(raw[0], "text"):
        return json.loads(raw[0].text)
    return _extract_tool_json_payload(raw)


@pytest.mark.asyncio
async def test_cr7_pro_buyer_profile_and_pro_shortlist_partial_updates(
    test_settings: Settings, db: Database, http_client: HttpClient
) -> None:
    """CR-7: MCP pro_buyer_profile & pro_shortlist partial updates preserve contract_type, is_default, and status."""
    from case_lombardia_mcp.models import PropertyCluster

    orch = CaseLombardiaOrchestrator(settings=test_settings, db=db, http_client=http_client)
    await orch.initialize()
    server, _ = create_server(orch)

    # 1. Create a default 'rent' buyer profile
    p1 = await _call_server_tool(
        server,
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
    p2 = await _call_server_tool(
        server,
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
    p3 = await _call_server_tool(
        server,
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
    sl1 = await _call_server_tool(
        server,
        "pro_shortlist",
        {"action": "save", "cluster_id": "clu-mcp-sl", "status": "visited", "notes": "Vista ok"},
    )
    assert sl1["item"]["status"] == "visited"

    sl2 = await _call_server_tool(
        server,
        "pro_shortlist",
        {"action": "save", "cluster_id": "clu-mcp-sl", "user_rating": 5},
    )
    assert sl2["item"]["status"] == "visited"
    assert sl2["item"]["user_rating"] == 5
    assert sl2["item"]["notes"] == "Vista ok"

    # New shortlist item without status defaults to 'shortlisted'
    await db.upsert_cluster(PropertyCluster(cluster_id="clu-mcp-sl-new", comune="Milano"))
    sl_new = await _call_server_tool(
        server,
        "pro_shortlist",
        {"action": "save", "cluster_id": "clu-mcp-sl-new", "notes": "Nuovo"},
    )
    assert sl_new["item"]["status"] == "shortlisted"


# ---------------------------------------------------------------------------
# 4. Full 18-Tool MCP Invocation Coverage & Wave 3 Regression Suite
# ---------------------------------------------------------------------------


class _FullMockTerritorial:
    """Deterministic stub TerritorialService capturing call kwargs (including contract_type)."""

    def __init__(self) -> None:
        self.valuation_calls: list[dict[str, Any]] = []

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
            attributions=["Agenzia delle Entrate – Cartografia Catastale (CC-BY 4.0)"],
        )

    async def get_valuation(self, **kw: Any) -> OmiValuation:
        self.valuation_calls.append(dict(kw))
        ctype = kw.get("contract_type", "sale")
        asking = kw.get("asking_price_eur")
        sqm = kw.get("sqm")
        omi_mid = 20.0 if ctype == "rent" else 5000.0
        ask_per_sqm = (asking / sqm) if (asking and sqm) else None
        ratio = round(ask_per_sqm / omi_mid, 3) if ask_per_sqm is not None else None
        return OmiValuation(
            semestre="20261",
            contract_type=ctype,
            codice_catastale="F205",
            comune="Milano",
            provincia="MI",
            prov_omi="MI",
            zona="B12",
            asking_price_eur=asking,
            sqm=sqm,
            asking_price_per_sqm=ask_per_sqm,
            omi_mid_eur_sqm=omi_mid,
            fair_price_ratio=ratio,
            fairness_verdict="fair" if (ratio is not None and 0.85 <= ratio <= 1.15) else "overpriced",
            attributions=["Agenzia delle Entrate – OMI (CC-BY 4.0)"],
        )

    async def assess_hydro(self, lat: float, lon: float, **_kw: Any) -> HydroHazard:
        return HydroHazard(lat=lat, lon=lon, comune="Milano", risk_tier="low")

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
        )

    async def assess_hazards(self, lat: float, lon: float, **kw: Any) -> Any:
        from case_lombardia_mcp.models import HazardAssessment

        return HazardAssessment(
            scope=kw.get("scope", "all"),
            lat=lat,
            lon=lon,
            hydro=await self.assess_hydro(lat, lon),
            seismic=await self.assess_seismic(lat=lat, lon=lon),
            overall_risk_tier="moderate",
        )


class _FullMockMaps(_FastStubMaps):
    async def reverse_geocode(self, lat: float, lon: float, **_kw: Any) -> GeoPoint:
        return GeoPoint(
            lat=lat,
            lon=lon,
            formatted_address="Piazza del Duomo, Milano, MI",
            comune="Milano",
            provincia="MI",
            precision="exact",
            provider="nominatim",
        )


class _FullMockPortals(_StubPortalRegistry):
    class _StubSubito:
        async def get_listing_by_urn(self, urn: str) -> Listing:
            return Listing(
                portal="subito",
                portal_listing_id=urn,
                url="https://www.subito.it/appartamenti/test-subito-urn.htm",
                contract_type="sale",
                property_type="apartment",
                title="Bilocale Test URN",
                description="Luminoso piano alto",
                price_eur=250_000,
                sqm=60.0,
                rooms=2,
                floor_raw="5 su 5",
                ape_class="a+",
                provincia="MI",
                comune="Milano",
                lat=45.465,
                lon=9.190,
                coord_precision="exact",
            )

    def __init__(self) -> None:
        self.subito = self._StubSubito()
        self.resolve_location_calls: list[dict[str, Any]] = []

    async def resolve_location(self, **kw: Any) -> dict[str, Any]:
        self.resolve_location_calls.append(dict(kw))
        return {
            "provincia": {"sigla": "MI", "name": "Milano"},
            "comune": kw.get("comune"),
            "zone": kw.get("zone"),
            "subito": {"istat_code": "015146"},
            "immobiliare_matches": [{"label": "Milano"}],
            "milano_zones": {"centro": "1"},
            "all_provinces": [],
            "search_urls": {"subito": "https://www.subito.it/"},
        }


@pytest.mark.asyncio
async def test_core20_all_18_mcp_tools_callable_via_call_tool(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """CORE-20: Invoke ALL 18 MCP tools through server.call_tool and verify valid responses."""
    territorial = _FullMockTerritorial()
    maps = _FullMockMaps()
    portals = _FullMockPortals()
    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        portals=portals,  # type: ignore[arg-type]
        territorial=territorial,  # type: ignore[arg-type]
        maps=maps,  # type: ignore[arg-type]
    )
    server, _ = create_server(orch)

    invoked: set[str] = set()

    # 1. search_listings
    r1 = await _call_server_tool(server, "search_listings", {"comune": "Milano", "provincia": "MI"})
    invoked.add("search_listings")
    assert len(r1["clusters"]) == 1
    cid = r1["clusters"][0]["cluster_id"]

    # 2. inspect_tracked_properties
    r2 = await _call_server_tool(server, "inspect_tracked_properties", {"action": "inspect", "cluster_id": cid})
    invoked.add("inspect_tracked_properties")
    assert r2["found"] is True

    # 3. import_listings
    r3 = await _call_server_tool(
        server,
        "import_listings",
        {
            "source_type": "manual",
            "content": {
                "portal": "casa",
                "portal_listing_id": "casa-100",
                "url": "https://www.casa.it/immobili/100/",
                "title": "Bilocale Navigli",
                "price_eur": 310_000,
                "sqm": 60,
                "ape_class": "A+",
                "floor_raw": "3 su 3",
                "provincia": "MI",
                "comune": "Milano",
                "lat": 45.451,
                "lon": 9.177,
                "coord_precision": "exact",
            },
        },
    )
    invoked.add("import_listings")
    assert r3["imported_count"] == 1

    # 4. resolve_portal_location
    r4 = await _call_server_tool(
        server,
        "resolve_portal_location",
        {"provincia": "MI", "comune": "Milano", "property_type": "loft"},
    )
    invoked.add("resolve_portal_location")
    assert set(r4.keys()) == {
        "provincia",
        "comune",
        "zone",
        "subito",
        "immobiliare_matches",
        "milano_zones",
        "all_provinces",
        "search_urls",
    }
    assert portals.resolve_location_calls[-1]["property_type"] == "loft"

    # 5. catasto_lookup_parcel
    r5 = await _call_server_tool(server, "catasto_lookup_parcel", {"lat": 45.46745, "lon": 9.18955})
    invoked.add("catasto_lookup_parcel")
    assert r5["codice_belfiore"] == "F205"

    # 6. omi_get_valuation
    r6 = await _call_server_tool(
        server,
        "omi_get_valuation",
        {"lat": 45.4642, "lon": 9.1900, "contract_type": "rent", "asking_price_eur": 1600, "sqm": 80},
    )
    invoked.add("omi_get_valuation")
    assert r6["contract_type"] == "rent"
    assert r6["omi_mid_eur_sqm"] == 20.0
    assert r6["fair_price_ratio"] == 1.0

    # 7. hazard_assessment
    r7 = await _call_server_tool(server, "hazard_assessment", {"lat": 45.4642, "lon": 9.1900})
    invoked.add("hazard_assessment")
    assert r7["overall_risk_tier"] == "moderate"

    # 8. maps_geocode
    r8 = await _call_server_tool(server, "maps_geocode", {"query": "Via Torino 21, Milano"})
    invoked.add("maps_geocode")
    assert r8["mode"] == "forward"
    assert r8["count"] == 1

    # 9. maps_neighborhood_audit
    r9 = await _call_server_tool(server, "maps_neighborhood_audit", {"lat": 45.4642, "lon": 9.1900})
    invoked.add("maps_neighborhood_audit")
    assert r9["walkability_score"] == 92.0

    # 10. maps_commute_matrix
    r10 = await _call_server_tool(
        server,
        "maps_commute_matrix",
        {
            "origin_lat": 45.4642,
            "origin_lon": 9.1900,
            "destinations": [{"name": "Centrale", "lat": 45.4859, "lon": 9.2043}],
            "mode": "bike",
        },
    )
    invoked.add("maps_commute_matrix")
    assert r10["mode"] == "bike"
    assert len(r10["legs"]) == 1

    # 11. maps_environment_check
    r11 = await _call_server_tool(server, "maps_environment_check", {"lat": 45.4642, "lon": 9.1900})
    invoked.add("maps_environment_check")
    assert r11["elevation_m"] == 122.0

    # 12. pro_analyze_listing_risks
    r12 = await _call_server_tool(server, "pro_analyze_listing_risks", {"cluster_id": cid})
    invoked.add("pro_analyze_listing_risks")
    assert r12["ape_assessment"]["ape_class"] == "B"

    # 13. pro_calculate_tco_mortgage
    r13 = await _call_server_tool(
        server,
        "pro_calculate_tco_mortgage",
        {"price_eur": 350_000, "base_tan_pct": 0.0, "term_years": 20},
    )
    invoked.add("pro_calculate_tco_mortgage")
    assert r13["monthly_mortgage_eur"] > 0

    # 14. pro_buyer_profile
    r14 = await _call_server_tool(
        server,
        "pro_buyer_profile",
        {"action": "save", "profile_id": "all18-prof", "name": "All 18"},
    )
    invoked.add("pro_buyer_profile")
    assert r14["profile"]["profile_id"] == "all18-prof"

    # 15. pro_score_and_rank
    r15 = await _call_server_tool(server, "pro_score_and_rank", {"profile_id": "all18-prof"})
    invoked.add("pro_score_and_rank")
    assert r15["total_evaluated"] >= 1

    # 16. pro_shortlist
    r16 = await _call_server_tool(
        server,
        "pro_shortlist",
        {"action": "save", "cluster_id": cid, "status": "shortlisted"},
    )
    invoked.add("pro_shortlist")
    assert r16["item"]["cluster_id"] == cid

    # 17. property_full_dossier
    r17 = await _call_server_tool(
        server,
        "property_full_dossier",
        {"cluster_id": cid, "profile_id": "all18-prof"},
    )
    invoked.add("property_full_dossier")
    assert r17["cadastre"]["codice_belfiore"] == "F205"

    # 18. system_status_and_sync
    r18 = await _call_server_tool(server, "system_status_and_sync", {})
    invoked.add("system_status_and_sync")
    assert r18["server"] == "case-lombardia-mcp"

    assert invoked == set(EXPECTED_TOOL_NAMES)


@pytest.mark.asyncio
async def test_core2_rent_omi_contract_type_forwarding(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """CORE-2: Rent clusters forward contract_type='rent' to territorial.get_valuation in dossier & score_and_rank."""
    territorial = _FullMockTerritorial()
    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        territorial=territorial,  # type: ignore[arg-type]
        maps=_FullMockMaps(),  # type: ignore[arg-type]
    )
    await orch.initialize()

    imp = await orch.import_listings(
        source_type="manual",
        content={
            "portal": "subito",
            "portal_listing_id": "rent-001",
            "url": "https://www.subito.it/affitti/rent-001.htm",
            "contract_type": "rent",
            "title": "Trilocale in affitto Milano",
            "price_eur": 1600,
            "sqm": 80,
            "provincia": "MI",
            "comune": "Milano",
            "lat": 45.4642,
            "lon": 9.1900,
            "coord_precision": "exact",
        },
    )
    rent_cid = imp["clusters"][0]["cluster_id"]

    dossier = await orch.property_full_dossier(cluster_id=rent_cid)
    assert dossier.omi_valuation is not None
    assert dossier.omi_valuation.contract_type == "rent"
    assert dossier.omi_valuation.fair_price_ratio == 1.0

    await orch.score_and_rank(contract_type="rent", enrich_live=True)
    assert len(territorial.valuation_calls) >= 2
    assert all(call["contract_type"] == "rent" for call in territorial.valuation_calls)


@pytest.mark.asyncio
async def test_core4_drift11_multi_listing_cluster_risk_aggregation(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """CORE-4 / DRIFT-11: Red flags aggregate across ALL active cluster listings and agree everywhere."""
    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        territorial=_FullMockTerritorial(),  # type: ignore[arg-type]
        maps=_FullMockMaps(),  # type: ignore[arg-type]
    )
    server, _ = create_server(orch)

    # Listing 1: very long clean description; Listing 2: shorter description mentioning nuda proprietà
    imp = await orch.import_listings(
        source_type="manual",
        content=[
            {
                "portal": "subito",
                "portal_listing_id": "multi-rf-1",
                "url": "https://www.subito.it/appartamenti/multi-rf-1.htm",
                "title": "Trilocale Via Torino 40 Milano",
                "description": (
                    "Splendido appartamento luminoso al terzo piano con ascensore in palazzo d'epoca "
                    "ristrutturato, doppia esposizione sul cortile interno, cucina abitabile, bagno "
                    "finestrato, infissi nuovi con doppi vetri e aria condizionata canalizzata."
                ),
                "price_eur": 390_000,
                "sqm": 85,
                "rooms": 3,
                "floor_raw": "3",
                "has_elevator": True,
                "ape_class": "C",
                "provincia": "MI",
                "comune": "Milano",
                "address_raw": "Via Torino 40",
                "lat": 45.4631,
                "lon": 9.1861,
                "coord_precision": "exact",
                "agency_name": "Agenzia Alfa",
            },
            {
                "portal": "immobiliare",
                "portal_listing_id": "multi-rf-2",
                "url": "https://www.immobiliare.it/annunci/multi-rf-2/",
                "title": "Trilocale Via Torino 40",
                "description": "Vendesi nuda proprietà con usufruttuario ottantenne.",
                "price_eur": 395_000,
                "sqm": 85,
                "rooms": 3,
                "floor_raw": "3",
                "has_elevator": True,
                "ape_class": "C",
                "provincia": "MI",
                "comune": "Milano",
                "address_raw": "Via Torino 40",
                "lat": 45.4631,
                "lon": 9.1861,
                "coord_precision": "exact",
                "agency_name": "Agenzia Beta",
            },
        ],
    )
    assert len(imp["clusters"]) == 1
    cid = imp["clusters"][0]["cluster_id"]

    risk_tool = await _call_server_tool(server, "pro_analyze_listing_risks", {"cluster_id": cid})
    dossier = await orch.property_full_dossier(cluster_id=cid)

    tool_codes = {rf["code"] for rf in risk_tool["red_flags"]}
    dossier_risk_codes = {rf.code for rf in dossier.risk_analysis.red_flags}
    dossier_cluster_codes = {rf.code for rf in (dossier.cluster.red_flags if dossier.cluster else [])}

    assert "NUDA_PROPRIETA" in tool_codes
    assert tool_codes == dossier_risk_codes == dossier_cluster_codes
    assert risk_tool["critical_count"] == dossier.risk_analysis.critical_count >= 1
    assert risk_tool["total_penalty"] == dossier.risk_analysis.total_penalty > 0


@pytest.mark.asyncio
async def test_core6_tool_errors_for_shortlist_integrity_and_bad_commute_destinations(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """CORE-6: Nonexistent shortlist cluster, raw IntegrityError, and lat=None commute emit clean ToolError."""
    import sqlite3

    from case_lombardia_mcp.server import _handle_tool_errors

    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        maps=_FullMockMaps(),  # type: ignore[arg-type]
    )
    server, _ = create_server(orch)

    # Nonexistent cluster in pro_shortlist -> ToolError (not raw sqlite3.IntegrityError)
    with pytest.raises(_ToolError, match="not found"):
        await server.call_tool(
            "pro_shortlist",
            {"action": "save", "cluster_id": "nonexistent-cluster-id", "status": "shortlisted"},
        )

    # Direct IntegrityError inside _handle_tool_errors -> redacted clean ToolError
    @_handle_tool_errors
    async def _boom_integrity() -> None:
        raise sqlite3.IntegrityError("FOREIGN KEY constraint failed on secret_table")

    with pytest.raises(_ToolError, match="Database integrity error") as exc_info:
        await _boom_integrity()
    assert "secret_table" not in str(exc_info.value)

    # lat=None / lon=True in maps_commute_matrix -> clean ToolError (not raw TypeError)
    for bad_dest in (
        [{"name": "Bad", "lat": None, "lon": 9.19}],
        [{"name": "Bool", "lat": True, "lon": 9.19}],
        [{"name": "NaN", "lat": float("nan"), "lon": 9.19}],
    ):
        with pytest.raises(_ToolError, match="finite numeric"):
            await server.call_tool(
                "maps_commute_matrix",
                {
                    "origin_lat": 45.4642,
                    "origin_lon": 9.1900,
                    "destinations": bad_dest,
                },
            )


@pytest.mark.asyncio
async def test_core7_cancelled_error_propagates_not_swallowed(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """CORE-7: asyncio.CancelledError in Stage 2 dossier or score_and_rank MUST propagate."""

    class _CancellingTerritorial(_FullMockTerritorial):
        async def get_valuation(self, **kw: Any) -> OmiValuation:
            raise asyncio.CancelledError()

    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        territorial=_CancellingTerritorial(),  # type: ignore[arg-type]
        maps=_FullMockMaps(),  # type: ignore[arg-type]
    )
    await orch.initialize()

    with pytest.raises(asyncio.CancelledError):
        await orch.property_full_dossier(lat=45.4642, lon=9.1900)

    imp = await orch.import_listings(
        source_type="manual",
        content={
            "portal": "subito",
            "portal_listing_id": "cancel-1",
            "url": "https://www.subito.it/appartamenti/cancel-1.htm",
            "title": "Cancel Test",
            "price_eur": 300_000,
            "sqm": 70,
            "provincia": "MI",
            "comune": "Milano",
            "lat": 45.4642,
            "lon": 9.1900,
            "coord_precision": "exact",
        },
    )
    assert imp["imported_count"] == 1
    with pytest.raises(asyncio.CancelledError):
        await orch.score_and_rank(enrich_live=True)


@pytest.mark.asyncio
async def test_core8_drift11_dossier_financial_ctx_and_eval_target_overrides(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """CORE-8 / DRIFT-11: Dossier uses profile.financial_ctx safely, respects overrides, and updates eval_target."""
    from case_lombardia_mcp.intelligence import build_default_profile

    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        territorial=_FullMockTerritorial(),  # type: ignore[arg-type]
        maps=_FullMockMaps(),  # type: ignore[arg-type]
    )
    await orch.initialize()

    imp = await orch.import_listings(
        source_type="manual",
        content={
            "portal": "subito",
            "portal_listing_id": "ov-1",
            "url": "https://www.subito.it/appartamenti/ov-1.htm",
            "title": "Trilocale Milano",
            "price_eur": 350_000,
            "sqm": 85,
            "rooms": 3,
            "floor_raw": "3",
            "has_elevator": True,
            "ape_class": "B",
            "condo_fees_monthly": 150,
            "provincia": "MI",
            "comune": "Milano",
            "lat": 45.4642,
            "lon": 9.1900,
            "coord_precision": "exact",
        },
    )
    cid = imp["clusters"][0]["cluster_id"]

    # Profile with custom financial_ctx and hard rules
    prof = build_default_profile(profile_id="fin-prof", name="Custom Fin", contract_type="sale")
    prof.hard_rules["max_price_eur"] = 400_000
    prof.hard_rules["min_sqm"] = 70
    prof.hard_rules["min_ape_class"] = "C"
    prof.financial_ctx = {
        "prima_casa": False,
        "seller_type": "builder",
        "down_payment_pct": 30.0,
        "base_tan_pct": 2.2,
        "term_years": 20,
        "net_monthly_income": 5500.0,
    }
    await orch.buyer_intel.save_profile(prof)

    # 1. Omitted TCO args -> fall back to profile.financial_ctx
    d1 = await orch.property_full_dossier(cluster_id=cid, profile_id="fin-prof")
    assert d1.tco_mortgage is not None
    assert d1.tco_mortgage.prima_casa is False
    assert d1.tco_mortgage.seller_type == "builder"
    assert d1.tco_mortgage.base_tan_pct == 2.2
    assert d1.tco_mortgage.term_years == 20
    assert d1.tco_mortgage.ltv_pct == 70.0
    assert d1.cluster_score is not None
    assert d1.cluster_score.passed_hard_rules is True

    # 2. Explicit caller overrides win for BOTH TCO and eval_target scoring
    d2 = await orch.property_full_dossier(
        cluster_id=cid,
        profile_id="fin-prof",
        asking_price_eur=550_000,
        sqm=50.0,
        ape_class="G",
        prima_casa=True,
        seller_type="private",
        down_payment_pct=20.0,
        base_tan_pct=4.0,
        term_years=30,
    )
    assert d2.tco_mortgage is not None
    assert d2.tco_mortgage.prima_casa is True
    assert d2.tco_mortgage.seller_type == "private"
    assert d2.tco_mortgage.base_tan_pct == 4.0
    assert d2.tco_mortgage.term_years == 30
    assert d2.tco_mortgage.ltv_pct == 80.0
    assert d2.cluster_score is not None
    assert d2.cluster_score.passed_hard_rules is False
    failed_joined = " | ".join(d2.cluster_score.failed_rules)
    assert "max_price_eur" in failed_joined
    assert "min_sqm" in failed_joined
    assert "min_ape_class" in failed_joined

    # 3. Malformed profile.financial_ctx is rejected on save_profile AND if corrupt in DB never crashes dossier/score_and_rank
    bad_prof = build_default_profile(profile_id="malformed-fin", name="Bad Fin", contract_type="sale")
    bad_prof.financial_ctx = {
        "prima_casa": "not-a-bool",
        "seller_type": 12345,
        "down_payment_pct": "oops",
        "base_tan_pct": None,
        "term_years": {"bad": 1},
        "net_monthly_income": "N/A",
    }
    with pytest.raises(ValueError, match="financial_ctx"):
        await orch.buyer_intel.save_profile(bad_prof)
    await orch.db.upsert_buyer_profile(bad_prof)
    d3 = await orch.property_full_dossier(cluster_id=cid, profile_id="malformed-fin")
    assert d3.tco_mortgage is not None
    assert d3.tco_mortgage.term_years == 25
    ranked = await orch.score_and_rank(profile_id="malformed-fin")
    assert ranked["total_evaluated"] == 1


@pytest.mark.asyncio
async def test_core9_active_only_excludes_removed_clusters(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """CORE-9: score_and_rank and price_spreads exclude clusters with active_listing_cnt == 0."""
    orch = CaseLombardiaOrchestrator(settings=test_settings, db=db, http_client=http_client)
    await orch.initialize()

    imp = await orch.import_listings(
        source_type="manual",
        content=[
            {
                "portal": "subito",
                "portal_listing_id": "rem-a",
                "url": "https://www.subito.it/appartamenti/rem-a.htm",
                "title": "Via Brera 10",
                "price_eur": 400_000,
                "sqm": 80,
                "rooms": 3,
                "provincia": "MI",
                "comune": "Milano",
                "address_raw": "Via Brera 10",
                "lat": 45.472,
                "lon": 9.188,
                "coord_precision": "exact",
                "agency_name": "Agenzia 1",
            },
            {
                "portal": "immobiliare",
                "portal_listing_id": "rem-b",
                "url": "https://www.immobiliare.it/annunci/rem-b/",
                "title": "Via Brera 10 Milano",
                "price_eur": 420_000,
                "sqm": 80,
                "rooms": 3,
                "provincia": "MI",
                "comune": "Milano",
                "address_raw": "Via Brera 10",
                "lat": 45.472,
                "lon": 9.188,
                "coord_precision": "exact",
                "agency_name": "Agenzia 2",
            },
        ],
    )
    assert len(imp["clusters"]) == 1
    assert (await orch.score_and_rank())["total_evaluated"] == 1
    assert (await orch.inspect_tracked_properties(action="price_spreads"))["count"] == 1

    # Mark both listings removed -> active_listing_cnt == 0
    await orch.inspect_tracked_properties(
        action="mark_removed", portal="subito", portal_listing_id="rem-a"
    )
    await orch.inspect_tracked_properties(
        action="mark_removed", portal="immobiliare", portal_listing_id="rem-b"
    )

    assert (await orch.score_and_rank())["total_evaluated"] == 0
    assert (await orch.inspect_tracked_properties(action="price_spreads"))["count"] == 0


@pytest.mark.asyncio
async def test_core12_core15_core19_drift5_drift7_drift10_drift13_drift14(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """Regression suite covering CORE-12, CORE-15, CORE-19, DRIFT-5, DRIFT-7, DRIFT-10, DRIFT-13, DRIFT-14."""
    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        portals=_FullMockPortals(),  # type: ignore[arg-type]
        territorial=_FullMockTerritorial(),  # type: ignore[arg-type]
        maps=_FullMockMaps(),  # type: ignore[arg-type]
    )
    server, _ = create_server(orch)

    # DRIFT-13: resolve_portal_location schema property_type matches SearchPropertyType
    tools = {t.name: t for t in await server.list_tools()}
    rpl_schema = getattr(tools["resolve_portal_location"], "input_schema", None) or getattr(
        tools["resolve_portal_location"], "inputSchema", None
    )
    assert set(rpl_schema["properties"]["property_type"]["enum"]) == {
        "apartment",
        "villa",
        "loft",
        "room",
        "garage",
        "commercial",
        "land",
        "all",
    }

    # CORE-12: limit <= 0 rejected
    for bad_limit in (0, -1):
        with pytest.raises(_ToolError, match="limit"):
            await server.call_tool(
                "inspect_tracked_properties",
                {"action": "list_clusters", "limit": bad_limit},
            )
        with pytest.raises(_ToolError, match="limit"):
            await server.call_tool("pro_score_and_rank", {"limit": bad_limit})
        with pytest.raises(_ToolError, match="limit"):
            await server.call_tool("maps_geocode", {"query": "Milano", "limit": bad_limit})

    # CORE-15: empty query / {} structured falls through to reverse geocoding; blank IDs rejected
    rev1 = await _call_server_tool(
        server, "maps_geocode", {"query": "", "lat": 45.4642, "lon": 9.1900}
    )
    assert rev1["mode"] == "reverse"
    assert rev1["count"] == 1
    rev2 = await _call_server_tool(
        server, "maps_geocode", {"query": "   ", "structured": {}, "lat": 45.4642, "lon": 9.1900}
    )
    assert rev2["mode"] == "reverse"
    assert rev2["count"] == 1

    with pytest.raises(_ToolError, match="Provide at least one"):
        await server.call_tool("property_full_dossier", {"address": "  "})
    with pytest.raises(_ToolError, match="cluster_id must not be blank"):
        await server.call_tool("property_full_dossier", {"cluster_id": "   ", "address": "  "})
    with pytest.raises(_ToolError, match="profile_id"):
        await server.call_tool("pro_buyer_profile", {"action": "save", "profile_id": "   "})
    with pytest.raises(_ToolError, match="cluster_id"):
        await server.call_tool("pro_shortlist", {"action": "save", "cluster_id": "   "})

    # DRIFT-5: ephemeral default profile returns found=False, ephemeral_default=True
    ephem = await _call_server_tool(server, "pro_buyer_profile", {"action": "get"})
    assert ephem["found"] is False
    assert ephem["ephemeral_default"] is True
    assert ephem["profile"]["profile_id"] == "default-picky-sale"

    await _call_server_tool(server, "pro_buyer_profile", {"action": "create_default"})
    persisted = await _call_server_tool(server, "pro_buyer_profile", {"action": "get"})
    assert persisted["found"] is True
    assert persisted["ephemeral_default"] is False

    # DRIFT-14: unconditional commute_mode validation even when enrich_live=False
    with pytest.raises(_ToolError, match="tpl-lombardia-mcp"):
        await server.call_tool(
            "pro_score_and_rank",
            {"commute_mode": "transit", "enrich_live": False},
        )

    # DRIFT-10: hydrated top-level listings in search_listings, import_listings, subito_urn
    s_res = await orch.search_listings(SearchQuery(comune="Milano", provincia="MI"), ingest=True)
    assert all(x.listing_id is not None and x.cluster_id is not None for x in s_res.listings)

    i_res = await orch.import_listings(
        source_type="manual",
        content={
            "portal": "casa",
            "portal_listing_id": "hyd-1",
            "url": "https://www.casa.it/immobili/hyd-1/",
            "title": "Hydration test",
            "price_eur": 290_000,
            "sqm": 65,
            "ape_class": "A+",
            "floor_raw": "4 su 4",
            "provincia": "BG",
            "comune": "Bergamo",
            "lat": 45.698,
            "lon": 9.677,
            "coord_precision": "exact",
        },
        ingest=True,
    )
    top_listing = i_res["listings"][0]
    cl_listing = i_res["clusters"][0]["listings"][0]
    assert top_listing["listing_id"] == cl_listing["listing_id"] is not None
    assert top_listing["cluster_id"] == cl_listing["cluster_id"] is not None
    assert top_listing["ape_class"] == "A2"
    assert top_listing["floor_num"] == 4.0

    urn_res = await orch.inspect_tracked_properties(
        action="inspect", subito_urn="id:ad:123456:list:654321"
    )
    assert urn_res["found"] is True
    assert urn_res["listing"]["listing_id"] is not None
    assert urn_res["listing"]["cluster_id"] is not None
    assert urn_res["listing"]["ape_class"] == "A2"
    assert urn_res["listing"]["floor_num"] == 5.0

    # CORE-19: duplicate cluster_ids deduplicated in score_and_rank
    bg_cid = i_res["clusters"][0]["cluster_id"]
    dedup_rank = await orch.score_and_rank(cluster_ids=[bg_cid, bg_cid, f" {bg_cid} "])
    assert dedup_rank["total_evaluated"] == 1

    # CORE-19: price_drops honors comune/provincia/contract_type/min_price/max_price
    await orch.import_listings(
        source_type="manual",
        content={
            "portal": "casa",
            "portal_listing_id": "hyd-1",
            "url": "https://www.casa.it/immobili/hyd-1/",
            "title": "Hydration test",
            "price_eur": 270_000,
            "sqm": 65,
            "provincia": "BG",
            "comune": "Bergamo",
            "lat": 45.698,
            "lon": 9.677,
            "coord_precision": "exact",
        },
        ingest=True,
    )
    drops_bg = await orch.inspect_tracked_properties(
        action="price_drops", comune="Bergamo", provincia="BG", contract_type="sale", min_price=260_000, max_price=280_000
    )
    assert drops_bg["count"] == 1
    drops_mi = await orch.inspect_tracked_properties(action="price_drops", comune="Milano")
    assert drops_mi["count"] == 0
    drops_rent = await orch.inspect_tracked_properties(action="price_drops", contract_type="rent")
    assert drops_rent["count"] == 0

    # DRIFT-7: system_status_and_sync reports ALL 10 env var boolean flags
    status = await _call_server_tool(server, "system_status_and_sync", {})
    expected_env_keys = {
        "CASE_LOMBARDIA_DB_PATH",
        "CASE_LOMBARDIA_IMPORT_DIR",
        "GOOGLE_MAPS_API_KEY",
        "IDEALISTA_API_KEY",
        "IDEALISTA_API_SECRET",
        "APIFY_TOKEN",
        "APIFY_MAX_CHARGE_USD",
        "IMMOBILIARE_APIFY_ACTOR",
        "IDEALISTA_APIFY_ACTOR",
        "CASA_APIFY_ACTOR",
    }
    assert set(status["configured_env_vars"].keys()) == expected_env_keys
    assert all(isinstance(v, bool) for v in status["configured_env_vars"].values())


def test_core17_server_import_is_lazy_without_env_side_effects() -> None:
    """CORE-17: Importing case_lombardia_mcp.server must NOT eagerly run create_server() / Settings.from_env()."""
    import subprocess

    env = dict(os.environ)
    # Invalid env var would crash Settings.from_env() if create_server() ran eagerly at import time
    env["APIFY_MAX_CHARGE_USD"] = "nan"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import case_lombardia_mcp.server as s; "
                "assert not hasattr(s, '_default_orchestrator'); "
                "assert not hasattr(s, 'mcp'); "
                "assert len(s.EXPECTED_TOOL_NAMES) == 18"
            ),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Eager import failed: {proc.stderr}"


# ---------------------------------------------------------------------------
# 5. Round 3 Wave 3 Regression Tests (R3C-1..13, R3D-2..11)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r3c1_tool_error_scrubs_configured_extra_secrets_literal_and_urlencoded(
    tmp_path: Path,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R3C-1: ToolError MUST redact configured raw & URL-encoded API keys via extra_secrets."""
    from urllib.parse import quote

    raw_google_key = "AIzaSySecretKey+With/Chars=99"
    raw_apify_token = "apify_api_SuperSecretToken+77/X"
    encoded_google_key = quote(raw_google_key, safe="")
    encoded_apify_token = quote(raw_apify_token, safe="")

    secret_settings = Settings(
        db_path=tmp_path / "secret_scrub.db",
        google_maps_api_key=raw_google_key,
        apify_token=raw_apify_token,
    )

    class _LeakyMaps(_FullMockMaps):
        async def geocode(self, query: str, **_kw: Any) -> list[GeoPoint]:
            raise ValueError(
                f"Upstream geocode failure literal={raw_google_key} "
                f"encoded={encoded_google_key} apify_raw={raw_apify_token} "
                f"apify_enc={encoded_apify_token}"
            )

    orch = CaseLombardiaOrchestrator(
        settings=secret_settings,
        db=db,
        http_client=http_client,
        maps=_LeakyMaps(),  # type: ignore[arg-type]
    )
    server, _ = create_server(orch)

    with pytest.raises(_ToolError) as exc_info:
        await server.call_tool("maps_geocode", {"query": "Via Torino 21, Milano"})

    msg = str(exc_info.value)
    assert "[REDACTED]" in msg
    assert raw_google_key not in msg
    assert encoded_google_key not in msg
    assert raw_apify_token not in msg
    assert encoded_apify_token not in msg


@pytest.mark.asyncio
async def test_r3d2_search_listings_coordinate_and_radius_validation(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R3D-2: search_listings rejects swapped/out-of-Lombardia coords, one-sided lat, and radius_m <= 0."""
    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        portals=_FullMockPortals(),  # type: ignore[arg-type]
    )
    server, _ = create_server(orch)

    # Swapped (lon, lat)
    with pytest.raises(_ToolError):
        await server.call_tool("search_listings", {"lat": 9.19, "lon": 45.46})
    # Out of Lombardia (Roma)
    with pytest.raises(_ToolError):
        await server.call_tool("search_listings", {"lat": 41.9028, "lon": 12.4964})
    # One-sided lat without lon
    with pytest.raises(_ToolError):
        await server.call_tool("search_listings", {"lat": 45.4642})
    # radius_m <= 0
    for bad_radius in (0, -250):
        with pytest.raises(_ToolError):
            await server.call_tool(
                "search_listings",
                {"lat": 45.4642, "lon": 9.1900, "radius_m": bad_radius},
            )


@pytest.mark.asyncio
async def test_r3c6_score_and_rank_empty_cluster_ids_evaluates_zero(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R3C-6 / R3D-3: pro_score_and_rank(cluster_ids=[]) returns total_evaluated=0, ranked=[]."""
    from case_lombardia_mcp.models import PropertyCluster

    orch = CaseLombardiaOrchestrator(settings=test_settings, db=db, http_client=http_client)
    await orch.initialize()
    await db.upsert_cluster(
        PropertyCluster(
            cluster_id="clu-should-not-rank",
            comune="Milano",
            provincia="MI",
            min_price_eur=300_000,
            max_price_eur=300_000,
            active_listing_cnt=1,
        )
    )
    server, _ = create_server(orch)

    res = await _call_server_tool(server, "pro_score_and_rank", {"cluster_ids": []})
    assert res["total_evaluated"] == 0
    assert res["passed_count"] == 0
    assert res["returned_count"] == 0
    assert res["ranked"] == []
    assert res["truncated"] is False


@pytest.mark.asyncio
async def test_r3c7_pagination_past_150_clusters_and_min_spread_pct_guard(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R3C-7 / R3D-4: price_spreads, possible_duplicates, and score_and_rank paginate past 150 clusters."""
    from case_lombardia_mcp.models import PropertyCluster

    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        territorial=_FullMockTerritorial(),  # type: ignore[arg-type]
        maps=_FullMockMaps(),  # type: ignore[arg-type]
    )
    await orch.initialize()

    # Seed 165 active clusters. Put the highest-spread cluster and a possible-duplicate cluster
    # at the very beginning (earliest updated_at -> falls past offset 150 under ORDER BY updated_at DESC!).
    await db.upsert_cluster(
        PropertyCluster(
            cluster_id="clu-old-high-spread",
            canonical_title="Super Spread Cluster",
            comune="Milano",
            provincia="MI",
            min_price_eur=200_000,
            max_price_eur=350_000,
            sqm=80.0,
            ape_class="A2",
            lat=45.4642,
            lon=9.1900,
            coord_precision="exact",
            active_listing_cnt=2,
            agency_cnt=2,
            portal_cnt=2,
            possible_duplicates=[{"cluster_id": "clu-old-dup-peer", "confidence": 0.72}],
        )
    )
    for i in range(164):
        await db.upsert_cluster(
            PropertyCluster(
                cluster_id=f"clu-filler-{i:03d}",
                canonical_title=f"Filler {i}",
                comune="Milano",
                provincia="MI",
                min_price_eur=300_000,
                max_price_eur=300_000,
                sqm=70.0,
                ape_class="D",
                lat=45.4642,
                lon=9.1900,
                coord_precision="exact",
                active_listing_cnt=1,
                agency_cnt=1,
                portal_cnt=1,
            )
        )

    server, _ = create_server(orch)

    # 1. price_spreads MUST find clu-old-high-spread beyond offset 150
    spreads = await _call_server_tool(
        server, "inspect_tracked_properties", {"action": "price_spreads", "limit": 5}
    )
    assert spreads["count"] == 1
    assert spreads["clusters"][0]["cluster_id"] == "clu-old-high-spread"

    # 2. possible_duplicates MUST find clu-old-high-spread beyond offset 150
    dups = await _call_server_tool(
        server, "inspect_tracked_properties", {"action": "possible_duplicates", "limit": 5}
    )
    assert dups["count"] == 1
    assert dups["clusters"][0]["cluster_id"] == "clu-old-high-spread"

    # 3. score_and_rank(enrich_live=False) MUST evaluate all 165 clusters with truncated=False
    ranked_offline = await _call_server_tool(
        server, "pro_score_and_rank", {"enrich_live": False, "limit": 5}
    )
    assert ranked_offline["total_evaluated"] == 165
    assert ranked_offline["truncated"] is False

    # 4. score_and_rank(enrich_live=True) MUST cap live calls & set truncated=True + warning
    ranked_live = await _call_server_tool(
        server, "pro_score_and_rank", {"enrich_live": True, "limit": 5}
    )
    assert ranked_live["truncated"] is True
    assert ranked_live["total_evaluated"] < 165
    assert any("cap" in w.lower() or "truncat" in w.lower() for w in ranked_live["warnings"])

    # 5. min_spread_pct validation rejects NaN / Inf via MCP ToolError and bool in orchestrator
    for bad_pct in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(_ToolError, match="min_spread_pct"):
            await server.call_tool(
                "inspect_tracked_properties",
                {"action": "price_spreads", "min_spread_pct": bad_pct},
            )
    with pytest.raises(ValueError, match="min_spread_pct"):
        await orch.inspect_tracked_properties(action="price_spreads", min_spread_pct=True)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_r3c8_score_and_rank_live_enrichment_logs_and_reports_degraded(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """R3C-8: score_and_rank(enrich_live=True) logs and surfaces degraded/warnings on branch failure/timeout."""
    import logging

    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        territorial=_PartialFailTerritorial(),  # OMI raises RuntimeError, Hydro sleeps 2s -> timeout
        maps=_FullMockMaps(),  # type: ignore[arg-type]
        branch_timeouts={
            "omi": 1.0,
            "hydro": 0.05,
            "seismic": 1.0,
            "neighborhood": 1.0,
            "commute": 1.0,
        },
    )
    await orch.initialize()
    imp = await orch.import_listings(
        source_type="manual",
        content={
            "portal": "subito",
            "portal_listing_id": "r3c8-1",
            "url": "https://www.subito.it/appartamenti/r3c8-1.htm",
            "title": "Trilocale Milano",
            "price_eur": 350_000,
            "sqm": 80,
            "provincia": "MI",
            "comune": "Milano",
            "lat": 45.4642,
            "lon": 9.1900,
            "coord_precision": "exact",
        },
    )
    cid = imp["clusters"][0]["cluster_id"]
    server, _ = create_server(orch)

    with caplog.at_level(logging.WARNING):
        res = await _call_server_tool(
            server,
            "pro_score_and_rank",
            {"cluster_ids": [cid], "enrich_live": True},
        )

    assert cid in res["degraded"]
    assert "hydro_timeout" in res["degraded"][cid]
    assert "omi_failed:RuntimeError" in res["degraded"][cid]
    assert res["ranked"][0]["degraded_features"] == res["degraded"][cid]
    assert any(cid in w and "hydro_timeout" in w for w in res["warnings"])
    assert any("hydro" in rec.message or "omi" in rec.message for rec in caplog.records)


@pytest.mark.asyncio
async def test_r3c9_dossier_nonexistent_cluster_skips_fake_100_score(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R3C-9: property_full_dossier(cluster_id='nonexistent') skips scoring with cluster_score=None."""
    from case_lombardia_mcp.intelligence import build_default_profile

    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        territorial=_FullMockTerritorial(),  # type: ignore[arg-type]
        maps=_FullMockMaps(),  # type: ignore[arg-type]
    )
    await orch.initialize()
    prof = build_default_profile(profile_id="r3c9-prof", name="R3C9", contract_type="sale")
    await orch.buyer_intel.save_profile(prof)
    server, _ = create_server(orch)

    res = await _call_server_tool(
        server,
        "property_full_dossier",
        {"cluster_id": "nonexistent-cluster-999", "profile_id": "r3c9-prof"},
    )
    assert res["cluster"] is None
    assert res["cluster_score"] is None
    assert "cluster_not_found:nonexistent-cluster-999" in res["degraded_features"]
    assert "scoring_skipped_insufficient_data" in res["degraded_features"]


@pytest.mark.asyncio
async def test_r3c12_buyer_profile_save_validates_commute_pois_before_persisting(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R3C-12: pro_buyer_profile(action='save') validates commute_pois before writing to SQLite."""
    orch = CaseLombardiaOrchestrator(settings=test_settings, db=db, http_client=http_client)
    server, _ = create_server(orch)

    for bad_pois in (
        [{"name": "Ufficio", "lat": None, "lon": 9.19}],
        [{"name": "Ufficio", "lat": True, "lon": 9.19}],
        [{"name": "Ufficio", "lat": float("nan"), "lon": 9.19}],
        ["not-a-dict"],
    ):
        with pytest.raises(_ToolError):
            await server.call_tool(
                "pro_buyer_profile",
                {
                    "action": "save",
                    "profile_id": "bad-commute-prof",
                    "name": "Bad POIs",
                    "commute_pois": bad_pois,
                },
            )

    # Confirm nothing was persisted
    assert await orch.buyer_intel.get_profile("bad-commute-prof") is None


@pytest.mark.asyncio
async def test_r3c13_provincia_normalization_sql_price_drops_and_unknown_action(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R3C-13: Full province names normalize via resolve_province; unknown action raises ValueError."""
    orch = CaseLombardiaOrchestrator(settings=test_settings, db=db, http_client=http_client)
    await orch.initialize()

    # Ingest two listings in MB (Monza) with agency spread and a price drop, plus one in MI (Milano)
    await orch.import_listings(
        source_type="manual",
        content=[
            {
                "portal": "subito",
                "portal_listing_id": "mb-1",
                "url": "https://www.subito.it/appartamenti/mb-1.htm",
                "title": "Trilocale Via Italia 10 Monza",
                "price_eur": 310_000,
                "sqm": 85,
                "rooms": 3,
                "provincia": "MB",
                "comune": "Monza",
                "address_raw": "Via Italia 10",
                "lat": 45.584,
                "lon": 9.273,
                "coord_precision": "exact",
                "agency_name": "Agenzia Monza 1",
            },
            {
                "portal": "immobiliare",
                "portal_listing_id": "mb-2",
                "url": "https://www.immobiliare.it/annunci/mb-2/",
                "title": "Trilocale Via Italia 10 Monza",
                "price_eur": 335_000,
                "sqm": 85,
                "rooms": 3,
                "provincia": "MB",
                "comune": "Monza",
                "address_raw": "Via Italia 10",
                "lat": 45.584,
                "lon": 9.273,
                "coord_precision": "exact",
                "agency_name": "Agenzia Monza 2",
            },
            {
                "portal": "casa",
                "portal_listing_id": "mi-1",
                "url": "https://www.casa.it/immobili/mi-1/",
                "title": "Bilocale Via Torino 5 Milano",
                "price_eur": 290_000,
                "sqm": 60,
                "rooms": 2,
                "provincia": "MI",
                "comune": "Milano",
                "address_raw": "Via Torino 5",
                "lat": 45.464,
                "lon": 9.189,
                "coord_precision": "exact",
            },
        ],
    )
    # Trigger price drop in Monza (MB)
    await orch.import_listings(
        source_type="manual",
        content={
            "portal": "subito",
            "portal_listing_id": "mb-1",
            "url": "https://www.subito.it/appartamenti/mb-1.htm",
            "title": "Trilocale Via Italia 10 Monza",
            "price_eur": 295_000,
            "sqm": 85,
            "rooms": 3,
            "provincia": "MB",
            "comune": "Monza",
            "address_raw": "Via Italia 10",
            "lat": 45.584,
            "lon": 9.273,
            "coord_precision": "exact",
            "agency_name": "Agenzia Monza 1",
        },
    )

    server, _ = create_server(orch)

    # Full province names work across inspect_tracked_properties and pro_score_and_rank
    mi_list = await _call_server_tool(
        server, "inspect_tracked_properties", {"action": "list_clusters", "provincia": "Milano"}
    )
    assert mi_list["count"] == 1
    assert mi_list["clusters"][0]["provincia"] == "MI"

    mb_drops = await _call_server_tool(
        server,
        "inspect_tracked_properties",
        {"action": "price_drops", "provincia": "Monza e della Brianza", "comune": "   "},
    )
    assert mb_drops["count"] == 1
    assert mb_drops["price_drops"][0]["provincia"] == "MB"

    mb_spreads = await _call_server_tool(
        server,
        "inspect_tracked_properties",
        {"action": "price_spreads", "provincia": "Monza e della Brianza"},
    )
    assert mb_spreads["count"] == 1
    assert mb_spreads["clusters"][0]["provincia"] == "MB"

    mi_rank = await _call_server_tool(
        server, "pro_score_and_rank", {"provincia": "Milano"}
    )
    assert mi_rank["total_evaluated"] == 1

    mb_rank = await _call_server_tool(
        server, "pro_score_and_rank", {"provincia": "Monza e della Brianza"}
    )
    assert mb_rank["total_evaluated"] == 1

    # Unknown action raises ValueError directly on orchestrator (no silent fallthrough!)
    with pytest.raises(ValueError, match="Unsupported action"):
        await orch.inspect_tracked_properties(action="nonexistent_action")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_r3d6_import_listings_manual_fallbacks_and_no_ingest_red_flags(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R3D-6: import_listings(source_type='manual') applies portal/url fallbacks & populates red_flags_summary when ingest=False."""
    orch = CaseLombardiaOrchestrator(settings=test_settings, db=db, http_client=http_client)
    server, _ = create_server(orch)

    res = await _call_server_tool(
        server,
        "import_listings",
        {
            "source_type": "manual",
            "portal": "immobiliare",
            "url": "https://www.immobiliare.it/annunci/777888/",
            "content": {
                "title": "Bilocale nuda proprietà Milano",
                "description": "Attualmente locato con contratto 4+4.",
                "price_eur": 240_000,
                "sqm": 58,
                "comune": "Milano",
                "provincia": "MI",
            },
            "ingest": False,
        },
    )
    assert res["imported_count"] == 1
    assert res["clusters"] == []
    assert res["listings"][0]["portal"] == "immobiliare"
    assert res["listings"][0]["url"] == "https://www.immobiliare.it/annunci/777888/"
    assert len(res["red_flags_summary"]) == 1
    assert "NUDA_PROPRIETA" in res["red_flags_summary"][0]["codes"]
    assert "OCCUPATO_A_REDDITO" in res["red_flags_summary"][0]["codes"]
    assert res["red_flags_summary"][0]["critical_count"] >= 1


@pytest.mark.asyncio
async def test_r3d10_blank_ids_partial_portal_and_nonfinite_dossier_inputs(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R3D-10: Blank IDs, partial portal XOR portal_listing_id, and invalid asking_price_eur/sqm raise ToolError."""
    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        territorial=_FullMockTerritorial(),  # type: ignore[arg-type]
        maps=_FullMockMaps(),  # type: ignore[arg-type]
    )
    server, _ = create_server(orch)

    # Blank cluster_id rejected even when valid coords are provided
    with pytest.raises(_ToolError, match="cluster_id must not be blank"):
        await server.call_tool(
            "property_full_dossier",
            {"cluster_id": "   ", "lat": 45.4642, "lon": 9.1900},
        )

    # Non-finite / <= 0 asking_price_eur & sqm rejected via MCP ToolError; bool rejected in orchestrator
    for bad_price in (float("nan"), float("inf"), 0, -100):
        with pytest.raises(_ToolError, match="asking_price_eur"):
            await server.call_tool(
                "property_full_dossier",
                {"lat": 45.4642, "lon": 9.1900, "asking_price_eur": bad_price},
            )
    with pytest.raises(ValueError, match="asking_price_eur"):
        await orch.property_full_dossier(lat=45.4642, lon=9.1900, asking_price_eur=True)  # type: ignore[arg-type]

    for bad_sqm in (float("nan"), float("-inf"), 0, -50):
        with pytest.raises(_ToolError, match="sqm"):
            await server.call_tool(
                "property_full_dossier",
                {"lat": 45.4642, "lon": 9.1900, "sqm": bad_sqm},
            )
    with pytest.raises(ValueError, match="sqm"):
        await orch.property_full_dossier(lat=45.4642, lon=9.1900, sqm=True)  # type: ignore[arg-type]

    # inspect_tracked_properties(action='inspect') rejects blank subito_urn / cluster_id and portal XOR portal_listing_id
    with pytest.raises(_ToolError, match="subito_urn"):
        await server.call_tool(
            "inspect_tracked_properties",
            {"action": "inspect", "subito_urn": "   "},
        )
    with pytest.raises(_ToolError, match="cluster_id"):
        await server.call_tool(
            "inspect_tracked_properties",
            {"action": "inspect", "cluster_id": "   "},
        )
    with pytest.raises(_ToolError, match="portal"):
        await server.call_tool(
            "inspect_tracked_properties",
            {"action": "inspect", "portal": "subito"},
        )
    with pytest.raises(_ToolError, match="portal"):
        await server.call_tool(
            "inspect_tracked_properties",
            {"action": "inspect", "portal_listing_id": "12345"},
        )


@pytest.mark.asyncio
async def test_r3d11_remaining_subactions_and_sync_flags_via_call_tool(
    tmp_path: Path,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R3D-11: Cover sync flags, profile list/delete, shortlist get/list/remove, inspect modes, and import modes."""
    import_dir = tmp_path / "imports"
    import_dir.mkdir(exist_ok=True)
    sample_json_file = import_dir / "saved_export.json"
    sample_json_file.write_text(
        json.dumps(
            [
                {
                    "portal": "casa",
                    "portal_listing_id": "file-1",
                    "url": "https://www.casa.it/immobili/file-1/",
                    "title": "Trilocale File Import",
                    "price_eur": 330_000,
                    "sqm": 78,
                    "comune": "Milano",
                    "provincia": "MI",
                }
            ]
        ),
        encoding="utf-8",
    )

    settings = Settings(db_path=tmp_path / "r3d11.db", import_dir=import_dir)

    class _SyncTerritorial(_FullMockTerritorial):
        class _StubSeismic:
            def __init__(self) -> None:
                self.refresh_calls = 0

            async def refresh_from_live(self) -> dict[str, Any]:
                self.refresh_calls += 1
                return {"refreshed": True, "rows": 1502}

        def __init__(self) -> None:
            super().__init__()
            self.seismic = self._StubSeismic()
            self.omi_sync_forces: list[bool] = []

        async def sync_all_lombardia_omi(self, *, force: bool = False) -> dict[str, Any]:
            self.omi_sync_forces.append(force)
            return {"synced": True, "force": force}

    territorial = _SyncTerritorial()
    orch = CaseLombardiaOrchestrator(
        settings=settings,
        db=db,
        http_client=http_client,
        portals=_FullMockPortals(),  # type: ignore[arg-type]
        territorial=territorial,  # type: ignore[arg-type]
        maps=_FullMockMaps(),  # type: ignore[arg-type]
    )
    server, _ = create_server(orch)

    # 1. system_status_and_sync with sync flags
    sync_res = await _call_server_tool(
        server,
        "system_status_and_sync",
        {"sync_omi_all": True, "refresh_seismic": True, "force_sync": True},
    )
    assert territorial.omi_sync_forces == [True]
    assert territorial.seismic.refresh_calls == 1
    assert sync_res["sync_results"]["omi_all_lombardia"]["force"] is True
    assert sync_res["sync_results"]["seismic"]["refreshed"] is True

    # 2. import_listings modes: html, json, file, subito_urn, ingest=False
    html_payload = """
    <html><head><script type="application/ld+json">
    {"@context":"https://schema.org","@type":"Apartment","name":"Trilocale HTML Import",
     "url":"https://www.immobiliare.it/annunci/555111/",
     "offers":{"@type":"Offer","price":"340000","priceCurrency":"EUR"},
     "floorSize":{"@type":"QuantitativeValue","value":80}}
    </script></head><body></body></html>
    """
    r_html = await _call_server_tool(
        server,
        "import_listings",
        {"source_type": "html", "portal": "immobiliare", "content": html_payload, "ingest": False},
    )
    assert r_html["imported_count"] == 1
    assert r_html["clusters"] == []

    r_json = await _call_server_tool(
        server,
        "import_listings",
        {
            "source_type": "json",
            "content": [
                {
                    "portal": "immobiliare",
                    "portal_listing_id": "json-1",
                    "url": "https://www.immobiliare.it/annunci/json-1/",
                    "title": "Bilocale JSON Import",
                    "price_eur": 260_000,
                    "sqm": 60,
                    "comune": "Milano",
                    "provincia": "MI",
                }
            ],
            "ingest": True,
        },
    )
    assert r_json["imported_count"] == 1
    json_lid = r_json["listings"][0]["listing_id"]
    json_cid = r_json["clusters"][0]["cluster_id"]

    r_file = await _call_server_tool(
        server,
        "import_listings",
        {"source_type": "file", "file_path": "saved_export.json", "ingest": True},
    )
    assert r_file["imported_count"] == 1

    r_urn = await _call_server_tool(
        server,
        "import_listings",
        {"source_type": "subito_urn", "content": "id:ad:123456:list:654321", "ingest": True},
    )
    assert r_urn["imported_count"] == 1

    # 3. inspect_tracked_properties sub-actions: list_clusters, possible_duplicates, listing_id, portal+portal_listing_id
    r_list_cl = await _call_server_tool(
        server, "inspect_tracked_properties", {"action": "list_clusters"}
    )
    assert r_list_cl["action"] == "list_clusters"
    assert r_list_cl["count"] >= 3

    r_dups = await _call_server_tool(
        server, "inspect_tracked_properties", {"action": "possible_duplicates"}
    )
    assert r_dups["action"] == "possible_duplicates"

    r_by_lid = await _call_server_tool(
        server, "inspect_tracked_properties", {"action": "inspect", "listing_id": json_lid}
    )
    assert r_by_lid["found"] is True
    assert r_by_lid["mode"] == "listing"
    assert r_by_lid["listing"]["listing_id"] == json_lid

    r_by_pid = await _call_server_tool(
        server,
        "inspect_tracked_properties",
        {"action": "inspect", "portal": "immobiliare", "portal_listing_id": "json-1"},
    )
    assert r_by_pid["found"] is True
    assert r_by_pid["mode"] == "listing"
    assert r_by_pid["listing"]["portal_listing_id"] == "json-1"

    # 4. pro_buyer_profile list & delete
    await _call_server_tool(
        server, "pro_buyer_profile", {"action": "save", "profile_id": "r3d11-p", "name": "Temp"}
    )
    p_list = await _call_server_tool(server, "pro_buyer_profile", {"action": "list"})
    assert p_list["action"] == "list"
    assert any(p["profile_id"] == "r3d11-p" for p in p_list["profiles"])

    p_del = await _call_server_tool(
        server, "pro_buyer_profile", {"action": "delete", "profile_id": "r3d11-p"}
    )
    assert p_del["deleted"] is True

    # 5. pro_shortlist get, list, remove
    await _call_server_tool(
        server, "pro_shortlist", {"action": "save", "cluster_id": json_cid, "status": "contacted"}
    )
    sl_get = await _call_server_tool(
        server, "pro_shortlist", {"action": "get", "cluster_id": json_cid}
    )
    assert sl_get["found"] is True
    assert sl_get["item"]["status"] == "contacted"

    sl_list = await _call_server_tool(server, "pro_shortlist", {"action": "list"})
    assert sl_list["count"] == 1

    sl_rem = await _call_server_tool(
        server, "pro_shortlist", {"action": "remove", "cluster_id": json_cid}
    )
    assert sl_rem["removed"] is True


# ---------------------------------------------------------------------------
# 6. Round 4 Wave 3 Regression Tests (R4C-2..13, R4D-2..13, R4P-7)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r4c2_dossier_preserves_per_listing_floor_elevator_heating_attrs(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R4C-2: property_full_dossier passes caller_* attrs to analyze_cluster_risks so cluster defaults don't clobber per-listing attrs."""
    from case_lombardia_mcp.models import PropertyCluster

    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        territorial=_FullMockTerritorial(),  # type: ignore[arg-type]
        maps=_FullMockMaps(),  # type: ignore[arg-type]
    )
    await orch.initialize()

    # Cluster canonical defaults say floor=2, has_elevator=True, heating='autonomo',
    # while individual listing #2 reveals floor=5, has_elevator=False, heating='gasolio'.
    cid = "clu-r4c2-attrs"
    await db.upsert_cluster(
        PropertyCluster(
            cluster_id=cid,
            canonical_title="Trilocale Via Torino 50",
            comune="Milano",
            provincia="MI",
            lat=45.4642,
            lon=9.1900,
            coord_precision="exact",
            sqm=80.0,
            floor_num=2.0,
            has_elevator=True,
            heating_type="autonomo",
            min_price_eur=350_000,
            max_price_eur=360_000,
            active_listing_cnt=2,
        )
    )
    await db.upsert_listing(
        Listing(
            cluster_id=cid,
            portal="subito",
            portal_listing_id="r4c2-1",
            url="https://www.subito.it/appartamenti/r4c2-1.htm",
            title="Trilocale luminoso",
            description="Secondo piano con ascensore.",
            price_eur=350_000,
            sqm=80.0,
            floor_num=2.0,
            has_elevator=True,
            heating_type="autonomo",
            comune="Milano",
            provincia="MI",
        )
    )
    await db.upsert_listing(
        Listing(
            cluster_id=cid,
            portal="immobiliare",
            portal_listing_id="r4c2-2",
            url="https://www.immobiliare.it/annunci/r4c2-2/",
            title="Trilocale quinto piano",
            description="Luminoso appartamento in contesto tranquillo.",
            price_eur=360_000,
            sqm=80.0,
            floor_num=5.0,
            has_elevator=False,
            heating_type="centralizzato a gasolio",
            comune="Milano",
            provincia="MI",
        )
    )

    dossier = await orch.property_full_dossier(cluster_id=cid)
    assert dossier.risk_analysis is not None
    codes = {rf.code for rf in dossier.risk_analysis.red_flags}
    assert "NO_ELEVATOR_HIGH_FLOOR" in codes
    assert "CENTRAL_HEATING" in codes

    # Explicit caller overrides still win when intentionally passed
    dossier_override = await orch.property_full_dossier(
        cluster_id=cid,
        has_elevator=True,
        heating_type="autonomo",
    )
    assert dossier_override.risk_analysis is not None
    override_codes = {rf.code for rf in dossier_override.risk_analysis.red_flags}
    assert "NO_ELEVATOR_HIGH_FLOOR" not in override_codes
    assert "CENTRAL_HEATING" not in override_codes


@pytest.mark.asyncio
async def test_r4c3_score_and_rank_propagates_degraded_features_and_handles_missing_coords(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R4C-3: score_and_rank(enrich_live=True) surfaces per-result degraded_features & runs municipality OMI/seismic without coords."""
    from case_lombardia_mcp.intelligence import build_default_profile
    from case_lombardia_mcp.models import PropertyCluster

    class _DegradedTerritorial(_FullMockTerritorial):
        def __init__(self) -> None:
            super().__init__()
            self.seismic_calls: list[dict[str, Any]] = []

        async def get_valuation(self, **kw: Any) -> OmiValuation:
            res = await super().get_valuation(**kw)
            return res.model_copy(
                update={"degraded_features": ["omi_fallback_band", "shared_flag"]}
            )

        async def assess_hydro(self, lat: float, lon: float, **_kw: Any) -> HydroHazard:
            return HydroHazard(
                lat=lat,
                lon=lon,
                comune="Milano",
                risk_tier="low",
                degraded_features=["idrogeo_point_timeout", "shared_flag"],
            )

        async def assess_seismic(self, **kw: Any) -> SeismicHazard:
            self.seismic_calls.append(dict(kw))
            return SeismicHazard(
                lat=kw.get("lat"),
                lon=kw.get("lon"),
                cod_istat="015146",
                comune=kw.get("comune") or "Milano",
                provincia=kw.get("provincia") or "MI",
                zona_sismica="3",
                ag_max_comune=0.056,
                degraded_features=["rl_seismic_timeout"],
            )

    class _DegradedMaps(_FullMockMaps):
        async def neighborhood_audit(self, lat: float, lon: float, **_kw: Any) -> NeighborhoodAudit:
            res = await super().neighborhood_audit(lat, lon)
            return res.model_copy(update={"degraded_features": ["overpass_partial"]})

        async def commute_matrix(
            self, origin_lat: float, origin_lon: float, destinations: list[dict[str, Any]], **kw: Any
        ) -> CommuteMatrixResult:
            res = await super().commute_matrix(origin_lat, origin_lon, destinations, **kw)
            return res.model_copy(update={"degraded_features": ["valhalla_fallback_osrm"]})

    terr = _DegradedTerritorial()
    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        territorial=terr,  # type: ignore[arg-type]
        maps=_DegradedMaps(),  # type: ignore[arg-type]
    )
    await orch.initialize()

    prof = build_default_profile(profile_id="r4c3-prof", name="R4C3", contract_type="sale")
    prof.commute_pois = [{"name": "Centrale", "lat": 45.4859, "lon": 9.2043, "max_min": 25}]
    await orch.buyer_intel.save_profile(prof)

    # Cluster 1: has coordinates -> all 5 branches propagate degraded_features deduplicated
    await db.upsert_cluster(
        PropertyCluster(
            cluster_id="clu-r4c3-coords",
            canonical_title="Con coordinate",
            comune="Milano",
            provincia="MI",
            lat=45.4642,
            lon=9.1900,
            coord_precision="exact",
            sqm=80.0,
            min_price_eur=380_000,
            max_price_eur=380_000,
            active_listing_cnt=1,
        )
    )
    # Cluster 2: missing coordinates -> coordinates_unavailable + municipality OMI & seismic still run
    await db.upsert_cluster(
        PropertyCluster(
            cluster_id="clu-r4c3-nocoords",
            canonical_title="Senza coordinate",
            comune="Milano",
            provincia="MI",
            lat=None,
            lon=None,
            coord_precision="none",
            sqm=80.0,
            min_price_eur=380_000,
            max_price_eur=380_000,
            active_listing_cnt=1,
        )
    )

    res = await orch.score_and_rank(
        profile_id="r4c3-prof",
        cluster_ids=["clu-r4c3-coords", "clu-r4c3-nocoords"],
        enrich_live=True,
    )
    deg_coords = res["degraded"]["clu-r4c3-coords"]
    assert deg_coords == [
        "omi_fallback_band",
        "shared_flag",
        "idrogeo_point_timeout",
        "rl_seismic_timeout",
        "overpass_partial",
        "valhalla_fallback_osrm",
    ]
    deg_nocoords = res["degraded"]["clu-r4c3-nocoords"]
    assert deg_nocoords == [
        "coordinates_unavailable",
        "omi_fallback_band",
        "shared_flag",
        "rl_seismic_timeout",
    ]
    # Verify municipality-only OMI & seismic calls actually happened for clu-r4c3-nocoords
    assert any(
        c.get("lat") is None and c.get("comune") == "Milano" for c in terr.valuation_calls
    )
    assert any(
        c.get("lat") is None and c.get("comune") == "Milano" for c in terr.seismic_calls
    )


@pytest.mark.asyncio
async def test_r4c5_r4d3_r4p7_cluster_risks_inactive_fallback_rental_and_canonical_merge(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R4C-5 / R4D-3 / R4P-7: inactive fallback control, rental contract_type forwarding, and canonical merge_red_flags ordering."""
    from case_lombardia_mcp.models import PropertyCluster
    from case_lombardia_mcp.orchestrator import analyze_cluster_risks

    orch = CaseLombardiaOrchestrator(settings=test_settings, db=db, http_client=http_client)
    await orch.initialize()
    server, _ = create_server(orch)

    # 1. Removed listing cluster: list_clusters/hydration must NOT re-attach removed flags,
    #    whereas explicit pro_analyze_listing_risks(cluster_id=...) still falls back to inactive listings.
    imp = await orch.import_listings(
        source_type="manual",
        content={
            "portal": "idealista",
            "portal_listing_id": "r4c5-rem-1",
            "url": "https://www.idealista.it/immobile/r4c5-rem-1/",
            "title": "Bilocale nuda proprietà Milano",
            "description": "Vendita di nuda proprietà, immobile all'asta.",
            "price_eur": 200_000,
            "sqm": 55,
            "comune": "Milano",
            "provincia": "MI",
        },
    )
    rem_cid = imp["clusters"][0]["cluster_id"]
    await orch.inspect_tracked_properties(
        action="mark_removed", portal="idealista", portal_listing_id="r4c5-rem-1"
    )

    listed = await _call_server_tool(
        server, "inspect_tracked_properties", {"action": "list_clusters"}
    )
    rem_row = next(c for c in listed["clusters"] if c["cluster_id"] == rem_cid)
    assert rem_row["active_listing_cnt"] == 0
    assert rem_row["red_flags"] == []

    explicit_risk = await _call_server_tool(
        server, "pro_analyze_listing_risks", {"cluster_id": rem_cid}
    )
    explicit_codes = {rf["code"] for rf in explicit_risk["red_flags"]}
    assert "NUDA_PROPRIETA" in explicit_codes

    # 2. Rental listing must NOT trigger OCCUPATO_A_REDDITO in analyze_cluster_risks
    rent_imp = await orch.import_listings(
        source_type="manual",
        content={
            "portal": "subito",
            "portal_listing_id": "r4d3-rent-1",
            "url": "https://www.subito.it/affitti/r4d3-rent-1.htm",
            "contract_type": "rent",
            "title": "Bilocale in affitto contratto 4+4",
            "description": "Attualmente locato con contratto 4+4, libero dal mese prossimo.",
            "price_eur": 1200,
            "sqm": 55,
            "comune": "Milano",
            "provincia": "MI",
        },
    )
    rent_cid = rent_imp["clusters"][0]["cluster_id"]
    rent_risk = await _call_server_tool(
        server, "pro_analyze_listing_risks", {"cluster_id": rent_cid}
    )
    assert "OCCUPATO_A_REDDITO" not in {rf["code"] for rf in rent_risk["red_flags"]}

    # 3. Canonical merge_red_flags ordering (CRITICAL before MEDIUM/INFO regardless of listing order)
    cl_order = PropertyCluster(
        cluster_id="clu-r4p7-order",
        comune="Milano",
        provincia="MI",
        listings=[
            Listing(
                portal="subito",
                portal_listing_id="ord-1",
                url="https://www.subito.it/a/ord-1.htm",
                title="Trilocale piano rialzato",
                description="Bagno cieco, da personalizzare.",
                floor_num=1.0,
                has_elevator=False,
            ),
            Listing(
                portal="immobiliare",
                portal_listing_id="ord-2",
                url="https://www.immobiliare.it/annunci/ord-2/",
                title="Trilocale nuda proprietà",
                description="Vendita nuda proprietà.",
            ),
        ],
    )
    merged_res = analyze_cluster_risks(cl_order)
    severities = [rf.severity for rf in merged_res.red_flags]
    assert severities[0] == "CRITICAL"
    rank_map = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "INFO": 3}
    assert [rank_map[s] for s in severities] == sorted(rank_map[s] for s in severities)


@pytest.mark.asyncio
async def test_r4c6_r4d6_inspect_tracked_validation_and_mark_removed_normalization(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R4C-6 / R4D-6: inspect_tracked_properties validates removed_status, min/max price, listing_id, and normalizes mark_removed echo."""
    orch = CaseLombardiaOrchestrator(settings=test_settings, db=db, http_client=http_client)
    await orch.initialize()
    server, _ = create_server(orch)

    await orch.import_listings(
        source_type="manual",
        content={
            "portal": "subito",
            "portal_listing_id": "r4c6-id",
            "url": "https://www.subito.it/appartamenti/r4c6-id.htm",
            "title": "Bilocale Milano",
            "price_eur": 250_000,
            "sqm": 60,
            "comune": "Milano",
            "provincia": "MI",
        },
    )

    # Invalid removed_status rejected (including 'active' and 'relisted')
    for bad_status in ("active", "relisted", "deleted"):
        with pytest.raises(ValueError, match="removed_status"):
            await orch.inspect_tracked_properties(
                action="mark_removed",
                portal="subito",
                portal_listing_id="r4c6-id",
                removed_status=bad_status,  # type: ignore[arg-type]
            )

    # mark_removed normalizes echoed portal & portal_listing_id
    marked = await _call_server_tool(
        server,
        "inspect_tracked_properties",
        {
            "action": "mark_removed",
            "portal": "  SuBiTo  ",
            "portal_listing_id": "  r4c6-id  ",
            "removed_status": "expired",
        },
    )
    assert marked["updated"] is True
    assert marked["status"] == "expired"
    assert marked["portal"] == "subito"
    assert marked["portal_listing_id"] == "r4c6-id"

    # min_price / max_price validation (negative, NaN, Inf, bool, min > max)
    for bad_val in (-1, float("nan"), float("inf")):
        with pytest.raises(_ToolError, match="min_price"):
            await server.call_tool(
                "inspect_tracked_properties", {"action": "list_clusters", "min_price": bad_val}
            )
        with pytest.raises(_ToolError, match="max_price"):
            await server.call_tool(
                "inspect_tracked_properties", {"action": "list_clusters", "max_price": bad_val}
            )
    with pytest.raises(ValueError, match="min_price"):
        await orch.inspect_tracked_properties(action="list_clusters", min_price=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_price"):
        await orch.inspect_tracked_properties(action="list_clusters", max_price=False)  # type: ignore[arg-type]
    with pytest.raises(_ToolError, match="min_price"):
        await server.call_tool(
            "inspect_tracked_properties",
            {"action": "list_clusters", "min_price": 400_000, "max_price": 200_000},
        )

    # bool / non-int listing_id rejected
    for bad_lid in (True, False, 1.5, "42"):
        with pytest.raises(ValueError, match="listing_id"):
            await orch.inspect_tracked_properties(
                action="inspect",
                listing_id=bad_lid,  # type: ignore[arg-type]
            )


@pytest.mark.asyncio
async def test_r4c7_maps_geocode_rejects_bool_and_non_int_limit(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R4C-7: maps_geocode rejects bool, float, and < 1 limit values cleanly via ToolError."""
    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        maps=_FullMockMaps(),  # type: ignore[arg-type]
    )
    server, _ = create_server(orch)

    # Direct MCP calls for invalid limit types
    for bad_limit in (0, -2, True, False, 1.5):
        with pytest.raises(_ToolError):
            await server.call_tool("maps_geocode", {"query": "Milano", "limit": bad_limit})


@pytest.mark.asyncio
async def test_r4c9_import_listings_subito_urn_strips_url_before_content_fallback(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R4C-9: import_listings(source_type='subito_urn') strips whitespace-only url before falling back to content."""
    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        portals=_FullMockPortals(),  # type: ignore[arg-type]
    )
    server, _ = create_server(orch)

    res = await _call_server_tool(
        server,
        "import_listings",
        {
            "source_type": "subito_urn",
            "url": "   ",
            "content": "  id:ad:123456:list:654321  ",
            "ingest": False,
        },
    )
    assert res["imported_count"] == 1
    assert res["listings"][0]["portal_listing_id"] == "id:ad:123456:list:654321"


@pytest.mark.asyncio
async def test_r4c11_buyer_profile_name_strip_bool_soft_weights_and_shortlist_action_first(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R4C-11: pro_buyer_profile strips whitespace name & rejects bool soft_weights before BuyerProfile(); pro_shortlist checks action first."""
    orch = CaseLombardiaOrchestrator(settings=test_settings, db=db, http_client=http_client)
    server, _ = create_server(orch)

    # Whitespace-only name falls back cleanly on create_default and save
    d_prof = await _call_server_tool(
        server, "pro_buyer_profile", {"action": "create_default", "name": "   "}
    )
    assert d_prof["profile"]["name"].strip() != ""

    s_prof = await _call_server_tool(
        server,
        "pro_buyer_profile",
        {"action": "save", "profile_id": "ws-name-prof", "name": "   "},
    )
    assert s_prof["profile"]["name"] == "ws-name-prof"

    # Partial update with whitespace-only name preserves existing name
    await _call_server_tool(
        server,
        "pro_buyer_profile",
        {"action": "save", "profile_id": "ws-name-prof", "name": "  Nome Valido  "},
    )
    s_prof2 = await _call_server_tool(
        server,
        "pro_buyer_profile",
        {"action": "save", "profile_id": "ws-name-prof", "name": "   "},
    )
    assert s_prof2["profile"]["name"] == "Nome Valido"

    # bool and non-finite soft_weights rejected BEFORE BuyerProfile coercion (nothing persisted)
    for bad_weights in (
        {"price_vs_omi": True},
        {"price_vs_omi": False},
        {"price_vs_omi": float("nan")},
        {"price_vs_omi": -0.5},
    ):
        with pytest.raises(_ToolError, match="soft_weights"):
            await server.call_tool(
                "pro_buyer_profile",
                {
                    "action": "save",
                    "profile_id": "bad-bool-weights",
                    "soft_weights": bad_weights,
                },
            )
    assert await orch.buyer_intel.get_profile("bad-bool-weights") is None

    # pro_shortlist validates action BEFORE checking cluster_id
    # Invoke underlying wrapped tool directly to bypass FastMCP Literal schema pre-check as well
    tool_obj = server._tool_manager.get_tool("pro_shortlist") if hasattr(server, "_tool_manager") else None
    if tool_obj is not None and hasattr(tool_obj, "fn"):
        with pytest.raises(_ToolError, match="Unsupported pro_shortlist action"):
            await tool_obj.fn(action="bogus_action")
    else:
        with pytest.raises(_ToolError):
            await server.call_tool("pro_shortlist", {"action": "bogus_action"})


@pytest.mark.asyncio
async def test_r4d2_tco_mortgage_defaults_provincia_none_and_infers_from_comune(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R4D-2: pro_calculate_tco_mortgage defaults provincia=None so comune='Sondrio' infers SO (Zone F)."""
    orch = CaseLombardiaOrchestrator(settings=test_settings, db=db, http_client=http_client)
    server, _ = create_server(orch)

    tco_sondrio = await _call_server_tool(
        server,
        "pro_calculate_tco_mortgage",
        {"price_eur": 250_000, "comune": "Sondrio", "ape_class": "G", "sqm": 80.0},
    )
    tco_milano = await _call_server_tool(
        server,
        "pro_calculate_tco_mortgage",
        {"price_eur": 250_000, "comune": "Milano", "ape_class": "G", "sqm": 80.0},
    )
    tco_default = await _call_server_tool(
        server,
        "pro_calculate_tco_mortgage",
        {"price_eur": 250_000, "ape_class": "G", "sqm": 80.0},
    )
    # Sondrio (SO, Zone F) MUST have strictly higher estimated energy cost than Milano (MI, Zone E)
    assert (
        tco_sondrio["monthly_breakdown"]["energy_monthly"]
        > tco_milano["monthly_breakdown"]["energy_monthly"]
    )
    # Omitting both provincia and comune falls back to MI (same energy estimate as Milano)
    assert (
        tco_default["monthly_breakdown"]["energy_monthly"]
        == tco_milano["monthly_breakdown"]["energy_monthly"]
    )


@pytest.mark.asyncio
async def test_r4d4_dossier_bridges_offline_seismic_for_indicative_and_outage_cases(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R4D-4: property_full_dossier invokes territorial.bridge_offline_seismic for indicative fallback and RL outages."""

    class _BridgingTerritorial(_FullMockTerritorial):
        def __init__(self, *, mode: str) -> None:
            super().__init__()
            self.mode = mode
            self.bridge_calls: list[dict[str, Any]] = []

        async def assess_hydro(self, lat: float, lon: float, **_kw: Any) -> HydroHazard:
            return HydroHazard(
                lat=lat,
                lon=lon,
                comune="Salò",
                cod_istat="017170",
                risk_tier="low",
            )

        async def assess_seismic(self, lat: float | None = None, lon: float | None = None, **_kw: Any) -> SeismicHazard:
            if self.mode == "outage":
                raise RuntimeError("RL seismic upstream outage")
            return SeismicHazard(
                lat=lat,
                lon=lon,
                zona_sismica="3",
                ag_point=0.145,
                degraded_features=["zona_derived_from_point_ag", "rl_attestato_timeout"],
                attributions=["Regione Lombardia"],
            )

        async def bridge_offline_seismic(
            self,
            seismic_res: SeismicHazard | None,
            *,
            cod_istat: str | None = None,
            comune: str | None = None,
            provincia: str | None = None,
            lat: float | None = None,
            lon: float | None = None,
        ) -> SeismicHazard | None:
            self.bridge_calls.append(
                {
                    "seismic_res": seismic_res,
                    "cod_istat": cod_istat,
                    "comune": comune,
                    "provincia": provincia,
                }
            )
            if seismic_res is None:
                return SeismicHazard(
                    lat=lat,
                    lon=lon,
                    cod_istat=cod_istat or "017170",
                    comune=comune or "Salò",
                    provincia=provincia or "BS",
                    zona_sismica="2",
                    ag_max_comune=0.172,
                    degraded_features=["offline_dpc_bridged"],
                    attributions=["DPC May 2025"],
                )
            merged_deg = [
                f for f in seismic_res.degraded_features if f != "zona_derived_from_point_ag"
            ]
            return seismic_res.model_copy(
                update={
                    "cod_istat": cod_istat or "017170",
                    "comune": comune or "Salò",
                    "provincia": "BS",
                    "zona_sismica": "2",
                    "ag_max_comune": 0.172,
                    "degraded_features": merged_deg,
                    "attributions": [*seismic_res.attributions, "DPC May 2025"],
                }
            )

    # Case A: indicative zona_derived_from_point_ag -> bridged to official Zona 2 & flag cleared in dossier.degraded_features
    terr_indic = _BridgingTerritorial(mode="indicative")
    orch_a = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        territorial=terr_indic,  # type: ignore[arg-type]
        maps=_FullMockMaps(),  # type: ignore[arg-type]
    )
    d_a = await orch_a.property_full_dossier(lat=45.606, lon=10.523)
    assert len(terr_indic.bridge_calls) == 1
    assert terr_indic.bridge_calls[0]["cod_istat"] == "017170"
    assert d_a.hazard_assessment is not None
    assert d_a.hazard_assessment.seismic is not None
    assert d_a.hazard_assessment.seismic.zona_sismica == "2"
    assert "zona_derived_from_point_ag" not in d_a.degraded_features
    assert "zona_derived_from_point_ag" not in d_a.hazard_assessment.degraded_features
    assert "rl_attestato_timeout" in d_a.degraded_features
    assert "DPC May 2025" in d_a.attributions

    # Case B: RL seismic outage -> bridged from None to offline DPC Zona 2
    terr_out = _BridgingTerritorial(mode="outage")
    orch_b = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        territorial=terr_out,  # type: ignore[arg-type]
        maps=_FullMockMaps(),  # type: ignore[arg-type]
    )
    d_b = await orch_b.property_full_dossier(lat=45.606, lon=10.523)
    assert len(terr_out.bridge_calls) == 1
    assert terr_out.bridge_calls[0]["seismic_res"] is None
    assert d_b.hazard_assessment is not None
    assert d_b.hazard_assessment.seismic is not None
    assert d_b.hazard_assessment.seismic.zona_sismica == "2"
    assert "seismic_failed:RuntimeError" in d_b.degraded_features
    assert "offline_dpc_bridged" in d_b.degraded_features
    assert "seismic_unavailable" not in d_b.hazard_assessment.degraded_features


@pytest.mark.asyncio
async def test_r4d7_dossier_explicit_empty_commute_pois_disables_profile_fallback(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R4D-7: property_full_dossier(commute_pois=[]) disables commute routing even when profile has commute_pois."""
    from case_lombardia_mcp.intelligence import build_default_profile

    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        territorial=_FullMockTerritorial(),  # type: ignore[arg-type]
        maps=_FullMockMaps(),  # type: ignore[arg-type]
    )
    await orch.initialize()
    prof = build_default_profile(profile_id="r4d7-prof", name="R4D7", contract_type="sale")
    prof.commute_pois = [{"name": "Centrale", "lat": 45.4859, "lon": 9.2043, "max_min": 25}]
    await orch.buyer_intel.save_profile(prof)

    # Omitted commute_pois=None -> uses profile.commute_pois
    d_default = await orch.property_full_dossier(
        lat=45.4642, lon=9.1900, profile_id="r4d7-prof"
    )
    assert d_default.commute_matrix is not None
    assert len(d_default.commute_matrix.legs) == 1

    # Explicit commute_pois=[] -> skips commute routing
    d_empty = await orch.property_full_dossier(
        lat=45.4642, lon=9.1900, profile_id="r4d7-prof", commute_pois=[]
    )
    assert d_empty.commute_matrix is None


@pytest.mark.asyncio
async def test_r4d13_system_status_and_sync_purges_expired_cache(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R4D-13: system_status_and_sync purges expired api_cache entries on sync and reports expired_cache_purged."""
    import sqlite3

    orch = CaseLombardiaOrchestrator(settings=test_settings, db=db, http_client=http_client)
    await orch.initialize()
    server, _ = create_server(orch)

    # Seed one live cache row and two already-expired cache rows
    await db.set_cache("r4d13-fresh", "test", "op", {"v": 3}, ttl_seconds=3600)
    with sqlite3.connect(db.db_path) as conn:
        conn.execute(
            "INSERT INTO api_cache (cache_key, provider, operation, response_json, created_at, expires_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("r4d13-expired-1", "test", "op", '{"v":1}', "2020-01-01T00:00:00+00:00", "2020-01-01T00:01:00+00:00"),
        )
        conn.execute(
            "INSERT INTO api_cache (cache_key, provider, operation, response_json, created_at, expires_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("r4d13-expired-2", "test", "op", '{"v":2}', "2020-01-01T00:00:00+00:00", "2020-01-01T00:02:00+00:00"),
        )
        conn.commit()

    # Read-only status call does not mutate cache or emit sync_results["expired_cache_purged"]
    st_readonly = await _call_server_tool(server, "system_status_and_sync", {})
    assert "expired_cache_purged" not in st_readonly["sync_results"]

    # Sync call purges expired rows and reports exact purged count
    st_sync = await _call_server_tool(server, "system_status_and_sync", {"force_sync": True})
    assert st_sync["sync_results"]["expired_cache_purged"] == 2
    assert await db.get_cache("r4d13-fresh") == {"v": 3}

    # Second sync call finds 0 expired rows remaining
    st_sync2 = await _call_server_tool(server, "system_status_and_sync", {"force_sync": True})
    assert st_sync2["sync_results"]["expired_cache_purged"] == 0


def test_r4d11_docs_tools_contract_completeness() -> None:
    """R4D-5 / R4D-6 / R4D-11 / R4D-13: Every tool in docs/tools.md has ### Errors and accurate contracts."""
    tools_doc = (REPO_ROOT / "docs" / "tools.md").read_text(encoding="utf-8")
    sections = re.split(r"(?m)^## \d+\.\s+", tools_doc)[1:]
    assert len(sections) == 18
    for idx, section in enumerate(sections, start=1):
        assert "### Errors" in section, f"Tool #{idx} in docs/tools.md is missing ### Errors"
    assert "imu_rate_pct" not in tools_doc
    assert "expired_cache_purged" in tools_doc


@pytest.mark.asyncio
async def test_r4r2_r4dr2_mcp_boundary_rejects_booleans_and_accepts_json_numbers(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R4R-2 / R4DR-2: NonBoolInt/NonBoolFloat reject JSON booleans on all numeric MCP params while accepting whole floats & ints."""
    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        portals=_FullMockPortals(),  # type: ignore[arg-type]
        territorial=_FullMockTerritorial(),  # type: ignore[arg-type]
        maps=_FullMockMaps(),  # type: ignore[arg-type]
    )
    await orch.initialize()
    server, _ = create_server(orch)

    # Seed one tracked cluster for pro_shortlist test
    imp = await orch.import_listings(
        source_type="manual",
        content={
            "portal": "subito",
            "portal_listing_id": "r4r2-seed-1",
            "url": "https://www.subito.it/appartamenti/r4r2-seed-1.htm",
            "title": "Bilocale Milano",
            "price_eur": 250_000,
            "sqm": 60,
            "comune": "Milano",
            "provincia": "MI",
        },
    )
    seed_cid = imp["clusters"][0]["cluster_id"]

    # 1. Booleans MUST be rejected with ToolError at the MCP boundary across all tools
    bool_rejection_cases: list[tuple[str, dict[str, Any]]] = [
        ("maps_geocode", {"query": "Milano", "limit": True}),
        ("maps_geocode", {"query": "Milano", "limit": False}),
        ("inspect_tracked_properties", {"action": "inspect", "listing_id": True}),
        ("inspect_tracked_properties", {"action": "list_clusters", "min_price": True}),
        ("inspect_tracked_properties", {"action": "list_clusters", "max_price": False}),
        ("inspect_tracked_properties", {"action": "price_spreads", "min_spread_pct": True}),
        ("omi_get_valuation", {"comune": "Milano", "asking_price_eur": True}),
        ("omi_get_valuation", {"comune": "Milano", "sqm": False}),
        ("pro_calculate_tco_mortgage", {"price_eur": True, "term_years": True}),
        ("pro_calculate_tco_mortgage", {"price_eur": 250_000, "term_years": True}),
        (
            "pro_calculate_tco_mortgage",
            {"price_eur": 1_200, "contract_type": "rent", "deposit_months": True},
        ),
        ("pro_shortlist", {"action": "save", "cluster_id": seed_cid, "user_rating": True}),
        (
            "pro_buyer_profile",
            {
                "action": "save",
                "profile_id": "r4r2-bad-bool",
                "soft_weights": {"quietness": True},
            },
        ),
        (
            "property_full_dossier",
            {"lat": 45.4642, "lon": 9.1900, "asking_price_eur": True},
        ),
        ("search_listings", {"comune": "Milano", "limit": True}),
        ("search_listings", {"comune": "Milano", "radius_m": True}),
    ]
    for tool_name, args in bool_rejection_cases:
        with pytest.raises(_ToolError):
            await server.call_tool(tool_name, args)

    # 2. Valid JSON whole-number float for int param & int for float param MUST succeed cleanly
    geo_res = await _call_server_tool(
        server, "maps_geocode", {"query": "Milano", "limit": 3.0}
    )
    assert geo_res["mode"] == "forward"
    assert geo_res["count"] >= 1

    prof_res = await _call_server_tool(
        server,
        "pro_buyer_profile",
        {
            "action": "save",
            "profile_id": "r4r2-int-weight",
            "soft_weights": {"quietness": 1},
        },
    )
    assert prof_res["profile"]["soft_weights"]["quietness"] == 1.0


@pytest.mark.asyncio
async def test_r4r4_score_and_rank_inactive_cluster_does_not_reinject_removed_red_flags(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R4R-4: score_and_rank(cluster_ids=[inactive_cid]) passes include_inactive_fallback=False so removed listings' red flags are not re-injected."""
    orch = CaseLombardiaOrchestrator(settings=test_settings, db=db, http_client=http_client)
    await orch.initialize()
    server, _ = create_server(orch)

    imp = await orch.import_listings(
        source_type="manual",
        content={
            "portal": "idealista",
            "portal_listing_id": "r4r4-rem-1",
            "url": "https://www.idealista.it/immobile/r4r4-rem-1/",
            "title": "Bilocale nuda proprietà Milano",
            "description": "Vendita di nuda proprietà, immobile all'asta giudiziaria.",
            "price_eur": 200_000,
            "sqm": 55,
            "comune": "Milano",
            "provincia": "MI",
        },
    )
    inactive_cid = imp["clusters"][0]["cluster_id"]
    await orch.inspect_tracked_properties(
        action="mark_removed", portal="idealista", portal_listing_id="r4r4-rem-1"
    )

    ranked = await _call_server_tool(
        server,
        "pro_score_and_rank",
        {"cluster_ids": [inactive_cid], "include_failed": True},
    )
    assert ranked["total_evaluated"] == 1
    entry = ranked["ranked"][0]
    assert entry["cluster_id"] == inactive_cid
    assert entry["passed_hard_rules"] is True
    assert not any("NUDA_PROPRIETA" in r or "ASTA_GIUDIZIARIA" in r for r in entry["failed_rules"])
    assert entry["subscores"]["red_flags"] == 100.0


# ---------------------------------------------------------------------------
# Round 5 Regression & Real-Service MCP Boundary Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r5c2_r5d2_nonfinite_float_contract_type_equity_rate_and_risk_validation(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R5C-2 / R5D-2: Global NaN/Inf rejection on NonBoolFloat, contract_type on risk tool, equity_opportunity_rate_pct, and sqm/floor/condo validation."""
    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        portals=_FullMockPortals(),  # type: ignore[arg-type]
        territorial=_FullMockTerritorial(),  # type: ignore[arg-type]
        maps=_FullMockMaps(),  # type: ignore[arg-type]
    )
    await orch.initialize()
    server, _ = create_server(orch)

    # 1. Global non-finite float rejection (float NaN/Inf/-Inf AND JSON string "nan"/"inf"/"-inf")
    nonfinite_cases: list[tuple[str, dict[str, Any]]] = [
        ("pro_analyze_listing_risks", {"title": "Test", "sqm": float("nan")}),
        ("pro_analyze_listing_risks", {"title": "Test", "sqm": "nan"}),
        ("pro_analyze_listing_risks", {"title": "Test", "sqm": "inf"}),
        ("pro_analyze_listing_risks", {"title": "Test", "floor_num": float("inf")}),
        ("pro_analyze_listing_risks", {"title": "Test", "floor_num": "-inf"}),
        ("pro_calculate_tco_mortgage", {"price_eur": float("nan")}),
        ("pro_calculate_tco_mortgage", {"price_eur": "inf"}),
        (
            "pro_calculate_tco_mortgage",
            {"price_eur": 300_000, "equity_opportunity_rate_pct": "nan"},
        ),
        (
            "pro_calculate_tco_mortgage",
            {"price_eur": 300_000, "equity_opportunity_rate_pct": float("-inf")},
        ),
        ("property_full_dossier", {"lat": 45.4642, "lon": 9.1900, "floor_num": float("nan")}),
        ("property_full_dossier", {"lat": 45.4642, "lon": 9.1900, "floor_num": "inf"}),
        (
            "property_full_dossier",
            {"lat": 45.4642, "lon": 9.1900, "condo_fees_monthly": float("nan")},
        ),
        (
            "property_full_dossier",
            {"lat": 45.4642, "lon": 9.1900, "condo_fees_monthly": "-inf"},
        ),
        ("catasto_lookup_parcel", {"lat": "nan", "lon": 9.19}),
        ("hazard_assessment", {"lat": 45.46, "lon": "inf"}),
        ("maps_neighborhood_audit", {"lat": float("-inf"), "lon": 9.19}),
        ("maps_environment_check", {"lat": 45.46, "lon": float("nan")}),
        ("maps_geocode", {"lat": "nan", "lon": 9.19}),
        (
            "maps_commute_matrix",
            {
                "origin_lat": "inf",
                "origin_lon": 9.19,
                "destinations": [{"name": "Duomo", "lat": 45.4642, "lon": 9.19}],
            },
        ),
        (
            "pro_buyer_profile",
            {
                "action": "save",
                "profile_id": "nan-w-prof",
                "soft_weights": {"quietness": "nan"},
            },
        ),
    ]
    for tool_name, args in nonfinite_cases:
        with pytest.raises(_ToolError):
            await server.call_tool(tool_name, args)

    # 2. pro_analyze_listing_risks contract_type="rent" suppresses OCCUPATO_A_REDDITO vs "sale"
    rent_text = "Bilocale attualmente locato con regolare contratto 4+4 in corso."
    sale_risk = await _call_server_tool(
        server,
        "pro_analyze_listing_risks",
        {"title": "Bilocale Milano", "description": rent_text, "contract_type": "sale"},
    )
    rent_risk = await _call_server_tool(
        server,
        "pro_analyze_listing_risks",
        {"title": "Bilocale Milano", "description": rent_text, "contract_type": "rent"},
    )
    assert any(rf["code"] == "OCCUPATO_A_REDDITO" for rf in sale_risk["red_flags"])
    assert not any(rf["code"] == "OCCUPATO_A_REDDITO" for rf in rent_risk["red_flags"])

    # 3. sqm <= 0 / negative condo_fees_monthly / direct orchestrator non-finite checks
    with pytest.raises(_ToolError, match="sqm"):
        await server.call_tool("pro_analyze_listing_risks", {"title": "Test", "sqm": 0})
    with pytest.raises(_ToolError, match="sqm"):
        await server.call_tool("pro_analyze_listing_risks", {"title": "Test", "sqm": -25})
    with pytest.raises(ValueError, match="floor_num"):
        await orch.analyze_listing_risks(title="Test", floor_num=float("nan"))
    with pytest.raises(ValueError, match="floor_num"):
        await orch.analyze_listing_risks(title="Test", floor_num=True)  # type: ignore[arg-type]
    with pytest.raises(_ToolError, match="condo_fees_monthly"):
        await server.call_tool(
            "property_full_dossier",
            {"lat": 45.4642, "lon": 9.1900, "condo_fees_monthly": -10},
        )
    with pytest.raises(ValueError, match="floor_num"):
        await orch.property_full_dossier(lat=45.4642, lon=9.1900, floor_num=float("inf"))
    with pytest.raises(ValueError, match="condo_fees_monthly"):
        await orch.property_full_dossier(lat=45.4642, lon=9.1900, condo_fees_monthly=-1.0)

    # 4. pro_calculate_tco_mortgage exposes equity_opportunity_rate_pct and validates bounds
    tco_low = await _call_server_tool(
        server,
        "pro_calculate_tco_mortgage",
        {
            "price_eur": 350_000,
            "comparable_monthly_rent_eur": 1_400,
            "equity_opportunity_rate_pct": 0.0,
        },
    )
    tco_high = await _call_server_tool(
        server,
        "pro_calculate_tco_mortgage",
        {
            "price_eur": 350_000,
            "comparable_monthly_rent_eur": 1_400,
            "equity_opportunity_rate_pct": 6.0,
        },
    )
    assert tco_low["buy_vs_rent"] is not None
    assert tco_high["buy_vs_rent"] is not None
    assert tco_low["buy_vs_rent"]["equity_opportunity_rate_pct"] == 0.0
    assert tco_high["buy_vs_rent"]["equity_opportunity_rate_pct"] == 6.0
    assert tco_low["buy_vs_rent"]["opportunity_cost_10yr_eur"] == 0.0
    assert tco_high["buy_vs_rent"]["opportunity_cost_10yr_eur"] > 0.0
    assert (
        tco_high["buy_vs_rent"]["buy_unrecoverable_10yr_eur"]
        > tco_low["buy_vs_rent"]["buy_unrecoverable_10yr_eur"]
    )
    for bad_rate in (-1.0, 35.0, True):
        with pytest.raises(_ToolError):
            await server.call_tool(
                "pro_calculate_tco_mortgage",
                {"price_eur": 350_000, "equity_opportunity_rate_pct": bad_rate},
            )


@pytest.mark.asyncio
async def test_r5c3_r5d3_r5d8_buyer_profile_validation_and_commute_destinations(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R5C-3 / R5D-3 / R5D-8: pro_buyer_profile checks action before init, validates hard_rules/financial_ctx/commute_pois (with border override), and validate_commute_destinations enforces name/bounds/max_min/weight."""
    from case_lombardia_mcp.geo_math import CoordinateValidationError
    from case_lombardia_mcp.orchestrator import validate_commute_destinations

    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        maps=_FullMockMaps(),  # type: ignore[arg-type]
    )
    server, _ = create_server(orch)

    # 1. Invalid action on pro_buyer_profile rejected BEFORE orch.initialize()
    assert orch._initialized is False
    tool_obj = (
        server._tool_manager.get_tool("pro_buyer_profile")
        if hasattr(server, "_tool_manager")
        else None
    )
    if tool_obj is not None and hasattr(tool_obj, "fn"):
        with pytest.raises(_ToolError, match="Unsupported pro_buyer_profile action"):
            await tool_obj.fn(action="bogus_action")
        assert orch._initialized is False
    else:
        with pytest.raises(_ToolError):
            await server.call_tool("pro_buyer_profile", {"action": "bogus_action"})
        assert orch._initialized is False

    # 2. Malformed hard_rules, financial_ctx, and commute_pois rejected before persisting
    bad_save_payloads: list[dict[str, Any]] = [
        {"hard_rules": {"max_price_eur": -100}},
        {"hard_rules": {"max_dti_pct": 120}},
        {"hard_rules": {"min_ape_class": "Z9"}},
        {"hard_rules": {"max_hydro_risk": "extreme"}},
        {"hard_rules": {"forbid_auction": "yes"}},
        {"hard_rules": {"min_rooms": True}},
        {"financial_ctx": {"prima_casa": "yes"}},
        {"financial_ctx": {"seller_type": "agency"}},
        {"financial_ctx": {"down_payment_pct": 150}},
        {"financial_ctx": {"term_years": 0}},
        {"financial_ctx": {"equity_opportunity_rate_pct": 45}},
        {"commute_pois": [{"name": "   ", "lat": 45.4642, "lon": 9.1900}]},
        {"commute_pois": [{"lat": 45.4642, "lon": 9.1900}]},
        {"commute_pois": [{"name": "Swapped", "lat": 9.1900, "lon": 45.4642}]},
        {"commute_pois": [{"name": "Roma", "lat": 41.9028, "lon": 12.4964}]},
        {"commute_pois": [{"name": "Ufficio", "lat": 45.4642, "lon": 9.1900, "max_min": 0}]},
        {"commute_pois": [{"name": "Ufficio", "lat": 45.4642, "lon": 9.1900, "max_min": -5}]},
        {"commute_pois": [{"name": "Ufficio", "lat": 45.4642, "lon": 9.1900, "weight": 0}]},
        {"commute_pois": [{"name": "Ufficio", "lat": 45.4642, "lon": 9.1900, "weight": True}]},
    ]
    for extra in bad_save_payloads:
        with pytest.raises(_ToolError):
            await server.call_tool(
                "pro_buyer_profile",
                {"action": "save", "profile_id": "r5-invalid-prof", **extra},
            )
    assert await orch.buyer_intel.get_profile("r5-invalid-prof") is None

    # 3. Border office POI (Piacenza / Lugano) is ACCEPTED in pro_buyer_profile(action="save")
    saved = await _call_server_tool(
        server,
        "pro_buyer_profile",
        {
            "action": "save",
            "profile_id": "r5-border-prof",
            "name": "Commuter Border",
            "hard_rules": {"max_price_eur": 350_000, "min_ape_class": "c", "max_hydro_risk": "HIGH"},
            "financial_ctx": {"prima_casa": True, "term_years": 25, "equity_opportunity_rate_pct": 4.0},
            "commute_pois": [
                {"name": "Ufficio Piacenza", "lat": 45.0526, "lon": 9.6930, "max_min": 40, "weight": 1.5},
                {"name": "Lugano Hub", "lat": 46.0037, "lon": 8.9511, "max_min": 50, "weight": 1.0},
            ],
        },
    )
    assert saved["profile"]["hard_rules"]["min_ape_class"] == "C"
    assert saved["profile"]["hard_rules"]["max_hydro_risk"] == "high"
    assert len(saved["profile"]["commute_pois"]) == 2

    # 4. validate_commute_destinations enforces Lombardia bounds unless allow_border_override=True
    border_poi = [{"name": "Verona Border", "lat": 45.4384, "lon": 10.9916}]
    # Verona is within LOMBARDIA_BOUNDS; test Torino (45.07, 7.69) which is strictly border-only
    torino_poi = [{"name": "Torino Ufficio", "lat": 45.0703, "lon": 7.6869, "max_min": 60, "weight": 1.0}]
    validate_commute_destinations(border_poi, allow_border_override=False)
    with pytest.raises(CoordinateValidationError):
        validate_commute_destinations(torino_poi, allow_border_override=False)
    validate_commute_destinations(torino_poi, allow_border_override=True)

    # maps_commute_matrix forwards allow_border_override into validate_commute_destinations
    with pytest.raises(_ToolError):
        await server.call_tool(
            "maps_commute_matrix",
            {
                "origin_lat": 45.4642,
                "origin_lon": 9.1900,
                "destinations": torino_poi,
                "allow_border_override": False,
            },
        )
    ok_border = await _call_server_tool(
        server,
        "maps_commute_matrix",
        {
            "origin_lat": 45.4642,
            "origin_lon": 9.1900,
            "destinations": torino_poi,
            "allow_border_override": True,
        },
    )
    assert len(ok_border["legs"]) == 1


@pytest.mark.asyncio
async def test_r5c6_dossier_explicit_address_geocoded_before_cluster_coords(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R5C-6: property_full_dossier geocodes explicit address override first before falling back to cluster (lat, lon)."""

    class _TrackingMaps(_FullMockMaps):
        def __init__(self) -> None:
            self.geocode_queries: list[str] = []
            self.neighborhood_coords: list[tuple[float, float]] = []
            self.mode: str = "ok"

        async def geocode(
            self,
            query: str,
            *,
            structured: dict[str, str] | None = None,
            limit: int = 3,
            allow_border_override: bool = False,
        ) -> list[GeoPoint]:
            self.geocode_queries.append(query)
            if self.mode == "empty":
                return []
            if self.mode == "error":
                raise RuntimeError("nominatim down")
            return [
                GeoPoint(
                    lat=45.4628,
                    lon=9.1865,
                    formatted_address="Via Torino 21, 20123 Milano MI",
                    comune="Milano",
                    provincia="MI",
                    provider="nominatim",
                )
            ]

        async def neighborhood_audit(
            self,
            lat: float,
            lon: float,
            *,
            radius_m: int = 700,
            include_ratings: bool = False,
            allow_border_override: bool = False,
        ) -> NeighborhoodAudit:
            self.neighborhood_coords.append((lat, lon))
            return await super().neighborhood_audit(
                lat,
                lon,
                radius_m=radius_m,
                include_ratings=include_ratings,
                allow_border_override=allow_border_override,
            )

    maps = _TrackingMaps()
    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        territorial=_FullMockTerritorial(),  # type: ignore[arg-type]
        maps=maps,  # type: ignore[arg-type]
    )
    await orch.initialize()

    imp = await orch.import_listings(
        source_type="manual",
        content={
            "portal": "subito",
            "portal_listing_id": "r5c6-1",
            "url": "https://www.subito.it/appartamenti/r5c6-1.htm",
            "title": "Trilocale Loreto",
            "price_eur": 320_000,
            "sqm": 80,
            "provincia": "MI",
            "comune": "Milano",
            "lat": 45.4900,
            "lon": 9.2100,
            "coord_precision": "approximate",
        },
    )
    cid = imp["clusters"][0]["cluster_id"]

    # 1. Explicit address override without (lat, lon) geocodes FIRST and uses geocoded coords
    d1 = await orch.property_full_dossier(cluster_id=cid, address="Via Torino 21, Milano")
    assert maps.geocode_queries == ["Via Torino 21, Milano"]
    assert d1.geocode is not None
    assert d1.geocode.lat == pytest.approx(45.4628)
    assert maps.neighborhood_coords[-1] == (pytest.approx(45.4628), pytest.approx(9.1865))

    # 2. When geocode returns no results, falls back to cluster (45.4900, 9.2100)
    maps.mode = "empty"
    d2 = await orch.property_full_dossier(cluster_id=cid, address="Via Inesistente 999, Milano")
    assert "geocode_no_results" in d2.degraded_features
    assert d2.geocode is None
    assert maps.neighborhood_coords[-1] == (pytest.approx(45.4900), pytest.approx(9.2100))

    # 3. When geocode raises an error, falls back to cluster (45.4900, 9.2100)
    maps.mode = "error"
    d3 = await orch.property_full_dossier(cluster_id=cid, address="Via Errore 1, Milano")
    assert "geocode_failed:RuntimeError" in d3.degraded_features
    assert d3.geocode is None
    assert maps.neighborhood_coords[-1] == (pytest.approx(45.4900), pytest.approx(9.2100))


@pytest.mark.asyncio
async def test_r5c11_explicit_limit_upper_bounds(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R5C-11: DB tools cap limit at 500 and maps_geocode caps limit at 50."""
    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
        maps=_FullMockMaps(),  # type: ignore[arg-type]
    )
    await orch.initialize()
    server, _ = create_server(orch)

    # Boundary valid values succeed
    r_insp = await _call_server_tool(
        server, "inspect_tracked_properties", {"action": "list_clusters", "limit": 500}
    )
    assert r_insp["action"] == "list_clusters"
    r_rank = await _call_server_tool(server, "pro_score_and_rank", {"limit": 500})
    assert r_rank["total_evaluated"] == 0
    r_geo = await _call_server_tool(server, "maps_geocode", {"query": "Milano", "limit": 50})
    assert r_geo["mode"] == "forward"

    # Over-cap values fail cleanly with ToolError
    with pytest.raises(_ToolError, match="500"):
        await server.call_tool(
            "inspect_tracked_properties", {"action": "list_clusters", "limit": 501}
        )
    with pytest.raises(_ToolError, match="500"):
        await server.call_tool("pro_score_and_rank", {"limit": 501})
    with pytest.raises(_ToolError, match="50"):
        await server.call_tool("maps_geocode", {"query": "Milano", "limit": 51})


@pytest.mark.asyncio
async def test_r5d1_mark_removed_portal_xor_and_no_partial_echo(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R5D-1: mark_removed enforces portal XOR portal_listing_id and non-blank checks, and never echoes unused partial portal."""
    orch = CaseLombardiaOrchestrator(settings=test_settings, db=db, http_client=http_client)
    await orch.initialize()
    server, _ = create_server(orch)

    imp = await orch.import_listings(
        source_type="manual",
        content={
            "portal": "subito",
            "portal_listing_id": "r5d1-id",
            "url": "https://www.subito.it/appartamenti/r5d1-id.htm",
            "title": "Bilocale Porta Venezia",
            "price_eur": 290_000,
            "sqm": 62,
            "comune": "Milano",
            "provincia": "MI",
        },
    )
    lid = imp["listings"][0]["listing_id"]
    assert lid is not None

    # Partial or blank portal / portal_listing_id rejected on mark_removed even when listing_id is present
    for bad_args in (
        {"action": "mark_removed", "listing_id": lid, "portal": "subito"},
        {"action": "mark_removed", "listing_id": lid, "portal_listing_id": "r5d1-id"},
        {"action": "mark_removed", "portal": "subito"},
        {"action": "mark_removed", "portal_listing_id": "r5d1-id"},
        {"action": "mark_removed", "portal": "subito", "portal_listing_id": "   "},
        {"action": "mark_removed", "portal": "   ", "portal_listing_id": "r5d1-id"},
        {"action": "mark_removed"},
    ):
        with pytest.raises(_ToolError):
            await server.call_tool("inspect_tracked_properties", bad_args)

    # Valid listing_id-only mark_removed succeeds and echoes portal=None, portal_listing_id=None
    res = await _call_server_tool(
        server,
        "inspect_tracked_properties",
        {"action": "mark_removed", "listing_id": lid, "removed_status": "removed"},
    )
    assert res["updated"] is True
    assert res["listing_id"] == lid
    assert res["portal"] is None
    assert res["portal_listing_id"] is None


@pytest.mark.asyncio
async def test_r5d6_real_services_respx_mcp_boundary_for_5_tools(
    test_settings: Settings,
    db: Database,
    http_client: HttpClient,
) -> None:
    """R5D-6: Wire real territorial/maps/portals services via respx and exercise MCP boundary validation on all 5 previously stub-only tools."""
    import httpx
    import respx

    from case_lombardia_mcp.maps.open_meteo import (
        OPEN_METEO_AQI_URL,
        OPEN_METEO_ELEVATION_URL,
        OPEN_METEO_FORECAST_URL,
        RL_PRIM_RADON_IDENTIFY_URL,
    )
    from case_lombardia_mcp.maps.osm import OVERPASS_MIRRORS
    from case_lombardia_mcp.portals.immobiliare import IMMOBILIARE_GEO_URL
    from case_lombardia_mcp.portals.subito import HADES_BASE_URL
    from case_lombardia_mcp.territorial.catasto import ADE_WMS_URL, RL_CATASTO_BASE_URL
    from case_lombardia_mcp.territorial.hydro import (
        IDROGEO_BASE_URL,
        RL_ATTESTATO_IDENTIFY_URL,
    )
    from case_lombardia_mcp.territorial.seismic import RL_PERIC_SISMICA_IDENTIFY_URL

    # Real CaseLombardiaOrchestrator — NO mock territorial, maps, or portals!
    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
    )
    await orch.initialize()
    server, _ = create_server(orch)

    ade_html = """<html><body><table>
        <tr><th>InspireId localId</th><td>IT.AGE.PLA.F205_038400.123</td></tr>
        <tr><th>NationalCadastralReference</th><td>F205_038400.123</td></tr>
    </table></body></html>"""

    with respx.mock(assert_all_called=False) as mock:
        # Catasto mocks
        mock.get(ADE_WMS_URL).mock(return_value=httpx.Response(200, text=ade_html))
        mock.get(f"{RL_CATASTO_BASE_URL}/16/query").mock(
            return_value=httpx.Response(
                200,
                json={
                    "features": [
                        {
                            "attributes": {
                                "NOME_COM": "MILANO",
                                "PROVINCIA": "MI",
                                "DESC_QUALITA": "ENTE URBANO",
                                "SHAPE.AREA": 420.5,
                                "SHAPE.LEN": 84.0,
                            },
                            "geometry": {
                                "rings": [
                                    [
                                        [514800.0, 5034800.0],
                                        [514820.0, 5034800.0],
                                        [514820.0, 5034820.0],
                                        [514800.0, 5034820.0],
                                        [514800.0, 5034800.0],
                                    ]
                                ]
                            },
                        }
                    ]
                },
            )
        )

        # Hazard mocks (Hydro + Seismic)
        mock.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            return_value=httpx.Response(
                200,
                json={
                    "cod_istat": "015146",
                    "comune": "Milano",
                    "pericolosita_alluvioni": [{"classe": "P1 - Scarsa"}],
                    "pericolosita_frane": [],
                },
            )
        )
        mock.get(f"{IDROGEO_BASE_URL}/pir/comuni/015146").mock(
            return_value=httpx.Response(200, json={"popolazione_esposta": 0})
        )
        mock.get(RL_ATTESTATO_IDENTIFY_URL).mock(
            return_value=httpx.Response(200, json={"results": []})
        )
        mock.get(RL_PERIC_SISMICA_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200,
                json={"results": [{"attributes": {"AG": "0.049"}}]},
            )
        )

        # Overpass mock (neighborhood_audit)
        mock.post(OVERPASS_MIRRORS[0]).mock(
            return_value=httpx.Response(
                200,
                json={
                    "elements": [
                        {
                            "type": "node",
                            "id": 1,
                            "lat": 45.4648,
                            "lon": 9.1905,
                            "tags": {"shop": "supermarket", "name": "Esselunga"},
                        },
                        {
                            "type": "node",
                            "id": 2,
                            "lat": 45.4651,
                            "lon": 9.1895,
                            "tags": {"amenity": "pharmacy", "name": "Farmacia Duomo"},
                        },
                    ]
                },
            )
        )

        # Open-Meteo + RL PRIM Radon mocks (environment_check)
        mock.get(OPEN_METEO_AQI_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "current": {
                        "european_aqi": 38,
                        "pm2_5": 11.2,
                        "pm10": 19.5,
                        "nitrogen_dioxide": 22.0,
                    }
                },
            )
        )
        mock.get(OPEN_METEO_FORECAST_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "daily": {
                        "shortwave_radiation_sum": [14.5, 15.0, 14.0],
                        "sunshine_duration": [28800, 30000, 27000],
                    }
                },
            )
        )
        mock.get(OPEN_METEO_ELEVATION_URL).mock(
            return_value=httpx.Response(200, json={"elevation": [122.0]})
        )
        mock.get(RL_PRIM_RADON_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200,
                json={"results": [{"attributes": {"CLASSE": "Bassa"}}]},
            )
        )

        # Portal location mocks (Subito Hades + Immobiliare geo autocomplete)
        mock.get(f"{HADES_BASE_URL}/geo/regions/9/cities/8/towns").mock(
            return_value=httpx.Response(
                200,
                json={
                    "towns": [
                        {"id": "015146", "value": "Milano", "istat": "015146"},
                    ]
                },
            )
        )
        mock.get(IMMOBILIARE_GEO_URL).mock(
            return_value=httpx.Response(
                200,
                json=[{"id": "8042", "label": "Milano (MI)", "type": 2}],
            )
        )

        # 1. catasto_lookup_parcel — real service + MCP boundary validation
        r_cat = await _call_server_tool(
            server, "catasto_lookup_parcel", {"lat": 45.4642, "lon": 9.1900, "provincia": "MI"}
        )
        assert r_cat["codice_belfiore"] == "F205"
        assert r_cat["foglio"] == 384
        assert r_cat["particella"] == "123"
        for bad_cat in (
            {"lat": 9.19, "lon": 45.46},  # swapped
            {"lat": 41.90, "lon": 12.50},  # Roma out-of-Lombardia
            {"lat": True, "lon": 9.19},
            {"lat": float("nan"), "lon": 9.19},
        ):
            with pytest.raises(_ToolError):
                await server.call_tool("catasto_lookup_parcel", bad_cat)

        # 2. hazard_assessment — real service + MCP boundary validation
        r_haz = await _call_server_tool(
            server,
            "hazard_assessment",
            {"lat": 45.4642, "lon": 9.1900, "scope": "all", "comune": "Milano", "provincia": "MI"},
        )
        assert r_haz["scope"] == "all"
        assert r_haz["hydro"] is not None
        assert r_haz["seismic"] is not None
        for bad_haz in (
            {"lat": 45.4642, "lon": 9.1900, "scope": "wildfire"},
            {"lat": 45.4642, "lon": 9.1900, "radius_meter": True},
            {"lat": 9.19, "lon": 45.46},
            {"lat": "inf", "lon": 9.19},
        ):
            with pytest.raises(_ToolError):
                await server.call_tool("hazard_assessment", bad_haz)

        # 3. maps_neighborhood_audit — real service + MCP boundary validation
        r_neigh = await _call_server_tool(
            server, "maps_neighborhood_audit", {"lat": 45.4642, "lon": 9.1900, "radius_m": 600}
        )
        assert r_neigh["provider"] == "overpass"
        assert 0.0 <= r_neigh["quietness_score"] <= 100.0
        assert 0.0 <= r_neigh["walkability_score"] <= 100.0
        for bad_neigh in (
            {"lat": 45.4642, "lon": 9.1900, "radius_m": False},
            {"lat": 9.19, "lon": 45.46},
            {"lat": 45.4642, "lon": float("nan")},
        ):
            with pytest.raises(_ToolError):
                await server.call_tool("maps_neighborhood_audit", bad_neigh)

        # 4. maps_environment_check — real service + MCP boundary validation
        r_env = await _call_server_tool(
            server, "maps_environment_check", {"lat": 45.4642, "lon": 9.1900, "include_radon": True}
        )
        assert r_env["elevation_m"] == 122.0
        assert r_env["air_quality"] is not None
        for bad_env in (
            {"lat": 9.19, "lon": 45.46},
            {"lat": 41.90, "lon": 12.50},
            {"lat": float("nan"), "lon": 9.19},
            {"lat": 45.4642, "lon": "inf"},
        ):
            with pytest.raises(_ToolError):
                await server.call_tool("maps_environment_check", bad_env)

        # 5. resolve_portal_location — real service + MCP boundary enum validation
        r_loc = await _call_server_tool(
            server,
            "resolve_portal_location",
            {"provincia": "MI", "comune": "Milano", "contract_type": "sale", "property_type": "apartment"},
        )
        assert r_loc["provincia"]["sigla"] == "MI"
        assert "subito" in r_loc["search_urls"]
        assert "immobiliare" in r_loc["search_urls"]
        assert len(r_loc["immobiliare_matches"]) == 1
        for bad_loc in (
            {"provincia": "MI", "contract_type": "lease"},
            {"provincia": "MI", "property_type": "castle"},
        ):
            with pytest.raises(_ToolError):
                await server.call_tool("resolve_portal_location", bad_loc)


async def test_r5r3_r5dr1_saved_border_office_poi_in_dossier_and_score_and_rank(
    test_settings: Settings, db: Database, http_client: HttpClient
) -> None:
    """R5R-3 & R5DR-1: Saved profile border-office POI (Torino) routes cleanly in dossier & score_and_rank."""
    import httpx
    import respx

    from case_lombardia_mcp.maps.open_meteo import (
        OPEN_METEO_AQI_URL,
        OPEN_METEO_ELEVATION_URL,
        OPEN_METEO_FORECAST_URL,
        RL_PRIM_RADON_IDENTIFY_URL,
    )
    from case_lombardia_mcp.maps.osm import OVERPASS_MIRRORS, VALHALLA_BASE_URL
    from case_lombardia_mcp.territorial.catasto import ADE_WMS_URL, RL_CATASTO_BASE_URL
    from case_lombardia_mcp.territorial.hydro import (
        IDROGEO_BASE_URL,
        RL_ATTESTATO_IDENTIFY_URL,
    )
    from case_lombardia_mcp.territorial.seismic import RL_PERIC_SISMICA_IDENTIFY_URL

    orch = CaseLombardiaOrchestrator(
        settings=test_settings,
        db=db,
        http_client=http_client,
    )
    await orch.initialize()
    server, _ = create_server(orch)

    torino_poi = {"name": "Ufficio Torino", "lat": 45.0703, "lon": 7.6869, "max_min": 120}
    await _call_server_tool(
        server,
        "pro_buyer_profile",
        {
            "action": "save",
            "profile_id": "border-torino-profile",
            "name": "Commuter Milano-Torino",
            "contract_type": "sale",
            "commute_pois": [torino_poi],
        },
    )

    imp = await _call_server_tool(
        server,
        "import_listings",
        {
            "source_type": "manual",
            "content": {
                "portal": "manual",
                "portal_listing_id": "r5r3-mi-1",
                "title": "Trilocale Milano Centro",
                "description": "Luminoso trilocale ristrutturato",
                "contract_type": "sale",
                "price_eur": 350_000,
                "sqm": 85,
                "rooms": 3,
                "comune": "Milano",
                "provincia": "MI",
                "lat": 45.4642,
                "lon": 9.1900,
            },
        },
    )
    cid = imp["clusters"][0]["cluster_id"]

    with respx.mock(assert_all_called=False) as mock:
        mock.get(ADE_WMS_URL).mock(return_value=httpx.Response(200, text="<html></html>"))
        mock.get(f"{RL_CATASTO_BASE_URL}/16/query").mock(
            return_value=httpx.Response(200, json={"features": []})
        )
        mock.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            return_value=httpx.Response(
                200,
                json={
                    "cod_istat": "015146",
                    "comune": "Milano",
                    "pericolosita_alluvioni": [],
                    "pericolosita_frane": [],
                },
            )
        )
        mock.get(f"{IDROGEO_BASE_URL}/pir/comuni/015146").mock(
            return_value=httpx.Response(200, json={"popolazione_esposta": 0})
        )
        mock.get(RL_ATTESTATO_IDENTIFY_URL).mock(
            return_value=httpx.Response(200, json={"results": []})
        )
        mock.get(RL_PERIC_SISMICA_IDENTIFY_URL).mock(
            return_value=httpx.Response(200, json={"results": []})
        )
        mock.post(OVERPASS_MIRRORS[0]).mock(
            return_value=httpx.Response(200, json={"elements": []})
        )
        mock.get(OPEN_METEO_AQI_URL).mock(
            return_value=httpx.Response(200, json={"current": {"european_aqi": 30}})
        )
        mock.get(OPEN_METEO_FORECAST_URL).mock(
            return_value=httpx.Response(
                200,
                json={"daily": {"shortwave_radiation_sum": [14.0], "sunshine_duration": [28800]}},
            )
        )
        mock.get(OPEN_METEO_ELEVATION_URL).mock(
            return_value=httpx.Response(200, json={"elevation": [122.0]})
        )
        mock.get(RL_PRIM_RADON_IDENTIFY_URL).mock(
            return_value=httpx.Response(200, json={"results": []})
        )
        mock.post(f"{VALHALLA_BASE_URL}/sources_to_targets").mock(
            return_value=httpx.Response(
                200,
                json={"sources_to_targets": [[{"distance": 141.5, "time": 5400.0}]]},
            )
        )

        # 1. property_full_dossier with saved border-office profile (default allow_border_override=False)
        dossier = await _call_server_tool(
            server,
            "property_full_dossier",
            {"cluster_id": cid, "profile_id": "border-torino-profile"},
        )
        assert dossier["commute_matrix"] is not None
        assert len(dossier["commute_matrix"]["legs"]) == 1
        assert dossier["commute_matrix"]["legs"][0]["destination_name"] == "Ufficio Torino"
        assert dossier["commute_matrix"]["legs"][0]["status"] == "ok"
        assert dossier["commute_matrix"]["legs"][0]["duration_min"] == 90.0
        assert not any(
            d.startswith("commute_failed") for d in dossier.get("degraded_features", [])
        )

        # 2. pro_score_and_rank(enrich_live=True) with saved border-office profile
        ranked = await _call_server_tool(
            server,
            "pro_score_and_rank",
            {
                "profile_id": "border-torino-profile",
                "cluster_ids": [cid],
                "enrich_live": True,
            },
        )
        assert ranked["total_evaluated"] == 1
        top_entry = ranked["ranked"][0]
        assert "commute" in top_entry["subscores"]
        assert top_entry["passed_hard_rules"] is True
        assert not any(
            d.startswith("commute_failed") for d in top_entry.get("degraded_features", [])
        )

        # 3. Ad-hoc caller commute_pois outside strict Lombardia bounds still rejected when allow_border_override=False
        with pytest.raises(_ToolError):
            await server.call_tool(
                "property_full_dossier",
                {"cluster_id": cid, "commute_pois": [torino_poi]},
            )






