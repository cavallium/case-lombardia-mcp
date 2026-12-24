"""Live network integration tests against real Lombardia/Italian/OSM/Open-Meteo endpoints.

Excluded from default `uv run pytest` (via pyproject.toml addopts = "-m 'not live'").
Run explicitly with: `uv run pytest -v -m live`
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from case_lombardia_mcp.config import Settings
from case_lombardia_mcp.db import Database
from case_lombardia_mcp.http_client import HttpClient
from case_lombardia_mcp.models import SearchQuery
from case_lombardia_mcp.orchestrator import CaseLombardiaOrchestrator

pytestmark = pytest.mark.live


@pytest.fixture
async def live_orchestrator(tmp_path: Path) -> AsyncIterator[CaseLombardiaOrchestrator]:
    settings = Settings(
        db_path=tmp_path / "live_case_lombardia.db",
        google_maps_api_key=None,
        idealista_api_key=None,
        idealista_api_secret=None,
        apify_token=None,
    )
    db = Database(settings.db_path)
    http = HttpClient(settings=settings, db=db)
    orch = CaseLombardiaOrchestrator(settings=settings, db=db, http_client=http)
    async with orch:
        yield orch


@pytest.mark.asyncio
async def test_live_subito_milano_search(live_orchestrator: CaseLombardiaOrchestrator) -> None:
    """Live Subito Hades API search in Milano (sale apartments) + SQLite ingest."""
    res = await live_orchestrator.search_listings(
        SearchQuery(
            contract_type="sale",
            property_type="apartment",
            provincia="MI",
            comune="Milano",
            portals=["subito"],
            limit=5,
        )
    )
    status = res.portal_status["subito"]
    assert status.search_url is not None
    assert status.status == "live", f"Subito degraded: {status.reason}"
    assert len(res.listings) >= 1
    assert len(res.clusters) >= 1
    assert all(item.portal == "subito" for item in res.listings)


@pytest.mark.asyncio
async def test_live_immobiliare_geo_autocomplete(
    live_orchestrator: CaseLombardiaOrchestrator,
) -> None:
    """Live Immobiliare.it geography autocomplete resolves Milano & Lombardia locations."""
    loc = await live_orchestrator.portals.resolve_location(
        provincia="MI",
        comune="Milano",
        contract_type="sale",
    )
    matches = loc["immobiliare_matches"]
    assert isinstance(matches, list)
    assert len(matches) >= 1
    assert any("milano" in str(m).lower() for m in matches)
    assert "immobiliare" in loc["search_urls"]
    assert "subito" in loc["search_urls"]
    assert "idealista" in loc["search_urls"]
    assert "casa" in loc["search_urls"]


@pytest.mark.asyncio
async def test_live_catasto_teatro_alla_scala(
    live_orchestrator: CaseLombardiaOrchestrator,
) -> None:
    """Live AdE INSPIRE WMS 1.3.0 + RL catastoRL/16 against Teatro alla Scala."""
    info = await live_orchestrator.territorial.lookup_parcel(45.46745, 9.18955, provincia="MI")
    assert info.codice_belfiore == "F205"
    assert info.foglio == 389
    assert info.particella == "97"
    assert info.getmap_url is not None
    assert "GetMap" in info.getmap_url
    assert info.rl_layer_used == 16
    assert info.parcel_area_sqm is not None
    assert info.parcel_area_sqm > 1000
    assert info.geometry_updated_at == "2021-06-30"


@pytest.mark.asyncio
async def test_live_omi_milano_and_monza_mb_to_mi(
    live_orchestrator: CaseLombardiaOrchestrator,
) -> None:
    """Live OMI 2026/1 point-in-polygon for Milano (F205 B12) and Monza (F704 via MB->MI)."""
    mi = await live_orchestrator.territorial.get_valuation(
        lat=45.4642,
        lon=9.1900,
        asking_price_eur=650_000,
        sqm=80.0,
    )
    assert mi.codice_catastale == "F205"
    assert mi.zona is not None
    assert mi.zona.startswith("B")
    assert mi.semestre.startswith("202")
    assert len(mi.bands) >= 1
    assert mi.fair_price_ratio is not None
    assert mi.fair_price_ratio > 0

    mb = await live_orchestrator.territorial.get_valuation(
        lat=45.5845,
        lon=9.2744,
        asking_price_eur=280_000,
        sqm=90.0,
    )
    assert mb.codice_catastale == "F704"
    assert mb.prov_omi == "MI"
    assert mb.zona is not None
    assert len(mb.bands) >= 1


@pytest.mark.asyncio
async def test_live_hazards_milano_lambro_salo(
    live_orchestrator: CaseLombardiaOrchestrator,
) -> None:
    """Live hydro + seismic hazards: Milano Duomo (Zona 3), Lambro/Blevio hazard, Salò (Zona 2 ~0.16g)."""
    duomo = await live_orchestrator.territorial.assess_hazards(
        45.4642, 9.1900, scope="all", comune="Milano", provincia="MI"
    )
    assert duomo.seismic is not None
    assert duomo.seismic.zona_sismica == "3"
    assert duomo.seismic.ag_point is not None
    assert 0.03 <= duomo.seismic.ag_point <= 0.09
    assert duomo.seismic.local_amplification
    assert duomo.hydro is not None

    # Lambro corridor in eastern Milano (known PGRA flood area & Classe fattibilità)
    lambro = await live_orchestrator.territorial.assess_hydro(
        45.4890, 9.2560, radius_meter=150
    )
    # Blevio hillside/shoreline on Lake Como (known PGRA/PAI/IFFI hazard area)
    blevio = await live_orchestrator.territorial.assess_hydro(
        45.8390, 9.1010, radius_meter=200
    )
    assert (
        bool(lambro.flood_hazard_levels)
        or lambro.classe_fattibilita_geologica is not None
        or bool(blevio.flood_hazard_levels)
        or bool(blevio.landslide_hazard_levels)
        or blevio.iffi_landslides_count > 0
    )

    # Salò (BS) — Seismic Zona 2, ag ~ 0.16g
    salo = await live_orchestrator.territorial.assess_seismic(
        lat=45.6075, lon=10.5210, comune="Salò", provincia="BS"
    )
    assert salo.zona_sismica == "2"
    assert salo.ag_point is not None
    assert 0.12 <= salo.ag_point <= 0.22


@pytest.mark.asyncio
async def test_live_maps_nominatim_rodano_fix(
    live_orchestrator: CaseLombardiaOrchestrator,
) -> None:
    """Live Nominatim geocoding: 'Via Torino 21, Milano' MUST resolve comune='Milano' NOT 'Rodano'."""
    pts = await live_orchestrator.maps.geocode("Via Torino 21, Milano", limit=3)
    assert len(pts) >= 1
    top = pts[0]
    assert top.comune is not None
    assert top.comune.lower() == "milano"
    assert "rodano" not in top.comune.lower()
    assert 45.45 <= top.lat <= 45.48
    assert 9.17 <= top.lon <= 9.20


@pytest.mark.asyncio
async def test_live_maps_overpass_neighborhood_and_airports(
    live_orchestrator: CaseLombardiaOrchestrator,
) -> None:
    """Live Overpass neighborhood audit + static Lombardia airport corridor near Segrate/Linate."""
    audit = await live_orchestrator.maps.neighborhood_audit(45.4642, 9.1900, radius_m=500)
    assert 0.0 <= audit.quietness_score <= 100.0
    assert 0.0 <= audit.walkability_score <= 100.0
    assert len(audit.attributions) >= 1

    # Near Milano Linate corridor (Forlanini/Segrate)
    lin_audit = await live_orchestrator.maps.neighborhood_audit(45.4580, 9.2760, radius_m=400)
    assert any(a.get("airport_code") == "LIN" for a in lin_audit.airport_exposure)


@pytest.mark.asyncio
async def test_live_maps_valhalla_drive_bike_walk(
    live_orchestrator: CaseLombardiaOrchestrator,
) -> None:
    """Live Valhalla FOSSGIS / FOSSGIS OSRM routing for drive, bike, and walk."""
    dests = [{"name": "Milano Centrale", "lat": 45.4859, "lon": 9.2043}]
    for mode in ("drive", "bike", "walk"):
        mat = await live_orchestrator.maps.commute_matrix(
            45.4642, 9.1900, dests, mode=mode
        )
        assert mat.mode == mode
        assert len(mat.legs) == 1
        leg = mat.legs[0]
        assert leg.status == "ok"
        assert leg.distance_m is not None
        assert 2000 <= leg.distance_m <= 8000
        assert leg.duration_min is not None
        assert leg.duration_min > 0


@pytest.mark.asyncio
async def test_live_maps_open_meteo_environment(
    live_orchestrator: CaseLombardiaOrchestrator,
) -> None:
    """Live Open-Meteo Air Quality (CAMS), Solar, Elevation DEM, and optional RL PRIM Radon."""
    env = await live_orchestrator.maps.environment_check(45.4642, 9.1900, include_radon=True)
    assert env.air_quality is not None
    assert env.po_valley_caveat is not None
    assert env.solar is not None
    assert env.elevation_m is not None
    assert 80.0 <= env.elevation_m <= 180.0
    assert env.street_view is not None
    assert env.street_view.get("street_view_url")


@pytest.mark.asyncio
async def test_live_property_full_dossier_end_to_end(
    live_orchestrator: CaseLombardiaOrchestrator,
) -> None:
    """Live end-to-end 3-stage concurrent property_full_dossier for Via Torino 21, Milano."""
    dossier = await live_orchestrator.property_full_dossier(
        address="Via Torino 21, Milano",
        asking_price_eur=550_000,
        sqm=90.0,
        ape_class="D",
        title="Trilocale centro Milano",
        description="Luminoso terzo piano con ascensore, riscaldamento autonomo.",
        floor_num=3.0,
        has_elevator=True,
        commute_pois=[{"name": "Milano Centrale", "lat": 45.4859, "lon": 9.2043}],
        commute_mode="bike",
        radius_m=500,
    )
    assert dossier.geocode is not None
    assert dossier.geocode.comune
    assert dossier.geocode.comune.lower() == "milano"
    assert dossier.cadastre is not None
    assert dossier.cadastre.codice_belfiore == "F205"
    assert dossier.omi_valuation is not None
    assert len(dossier.omi_valuation.bands) >= 1
    assert dossier.hazard_assessment is not None
    assert dossier.hazard_assessment.seismic is not None
    assert dossier.hazard_assessment.seismic.zona_sismica == "3"
    assert dossier.neighborhood_audit is not None
    assert dossier.environment_check is not None
    assert dossier.environment_check.elevation_m is not None
    assert dossier.commute_matrix is not None
    assert len(dossier.commute_matrix.legs) == 1
    assert dossier.risk_analysis is not None
    assert dossier.tco_mortgage is not None
    assert dossier.tco_mortgage.monthly_mortgage_eur > 0
    assert len(dossier.attributions) >= 3
