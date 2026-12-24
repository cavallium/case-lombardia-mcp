"""Offline unit and respx-mocked tests for territorial services (Catasto, OMI, Hydro, Seismic)."""

from __future__ import annotations

import asyncio
import gzip
import json
from typing import Any

import httpx
import pytest
import respx

from case_lombardia_mcp.db import Database
from case_lombardia_mcp.geo_math import (
    CoordinateValidationError,
    point_in_geojson,
    utm32n_to_wgs84,
    validate_lombardia_coords,
    wgs84_to_utm32n,
)
from case_lombardia_mcp.http_client import HttpClient
from case_lombardia_mcp.territorial import (
    CatastoService,
    HydroService,
    OmiService,
    SeismicService,
    TerritorialService,
)
from case_lombardia_mcp.territorial.catasto import (
    ADE_WMS_URL,
    RL_CATASTO_BASE_URL,
    RL_GEOMETRY_UPDATED_AT,
    build_getmap_url,
    parse_ade_getfeatureinfo_html,
)
from case_lombardia_mcp.territorial.hydro import (
    IDROGEO_BASE_URL,
    IDROGEO_WMS_URL,
    RL_ATTESTATO_IDENTIFY_URL,
)
from case_lombardia_mcp.territorial.omi import (
    ADE_GEOPOI_BASE,
    ADE_GEOPOI_REFERER,
    MILANO_CKAN_GEOJSON_URL,
    OMI_PORTALE_BASE,
)
from case_lombardia_mcp.territorial.seismic import (
    RL_PERIC_SISMICA_IDENTIFY_URL,
)

# ---------------------------------------------------------------------------
# Sample payloads (modeled on live-verified 2026-12-24 responses)
# ---------------------------------------------------------------------------

ADE_SCALA_HTML = """<!DOCTYPE html>
<html><body>
<table>
  <caption>CP.CadastralParcel</caption>
  <tr><th>InspireId localId</th><td>IT.AGE.PLA.F205_038900.97</td></tr>
  <tr><th>Label</th><td>97</td></tr>
  <tr><th>NationalCadastralReference</th><td>F205_038900.97</td></tr>
</table>
<table>
  <caption>CP.CadastralZoning</caption>
  <tr><th>InspireId localId</th><td>IT.AGE.MAP.F205_038900</td></tr>
  <tr><th>Label</th><td>389</td></tr>
  <tr><th>NationalCadastralZoningReference</th><td>F205_038900</td></tr>
</table>
</body></html>
"""

ADE_ZONING_ONLY_HTML = """<!DOCTYPE html>
<html><body>
<table>
  <caption>CP.CadastralZoning</caption>
  <tr><th>InspireId localId</th><td>IT.AGE.MAP.F205_038900</td></tr>
  <tr><th>Label</th><td>389</td></tr>
  <tr><th>NationalCadastralZoningReference</th><td>F205_038900</td></tr>
</table>
</body></html>
"""

ADE_SEZIONE_HTML = """<!DOCTYPE html>
<html><body>
<table>
  <tr><th>NationalCadastralReference</th><td>G388A_001200.45</td></tr>
  <tr><th>InspireId localId</th><td>IT.AGE.PLA.G388A_001200.45</td></tr>
</table>
</body></html>
"""

ADE_PV_HTML = """<!DOCTYPE html>
<html><body>
<table>
  <tr><th>NationalCadastralReference</th><td>G388_001500.120</td></tr>
  <tr><th>InspireId localId</th><td>IT.AGE.PLA.G388_001500.120</td></tr>
</table>
</body></html>
"""

ADE_MONZA_ZONING_HTML = """<!DOCTYPE html>
<html><body>
<table>
  <tr><th>NationalCadastralZoningReference</th><td>F704_004200</td></tr>
  <tr><th>InspireId localId</th><td>IT.AGE.MAP.F704_004200</td></tr>
</table>
</body></html>
"""

SAMPLE_OMI_CSV = "\n".join(
    [
        "semestre,codice_istat,codice_catastale,comune,sigla_provincia,zona,link_zona,fascia,"
        "descrizione_zona,destinazione,tipologia,stato_conservativo,compravendita_min,"
        "compravendita_max,superficie_compravendita,locazione_min,locazione_max,superficie_locazione",
        "20261,015146,F205,MILANO,MI,B12,MI00003228,B,CENTRO STORICO - DUOMO,Residenziale,"
        "Abitazioni civili,NORMALE,8700,11400,L,26.0,35.0,L",
        "20261,015146,F205,MILANO,MI,B12,MI00003228,B,CENTRO STORICO - DUOMO,Residenziale,"
        "Abitazioni signorili,Ottimo,13500,21000,L,42.1,60.0,L",
        "20261,108033,F704,MONZA,MB,B1,MI00004001,B,CENTRO STORICO MONZA,Residenziale,"
        "Abitazioni civili,NORMALE,3600,4800,L,12.5,16.5,L",
        "20261,016024,A794,BERGAMO,BG,C1,BG00001001,C,SEMICENTRO BERGAMO,Residenziale,"
        "Abitazioni civili,NORMALE,2400,3200,L,9.0,12.0,L",
        # Non-Lombardia row must be filtered out
        "20261,058091,H501,ROMA,RM,B1,RM00000001,B,CENTRO ROMA,Residenziale,"
        "Abitazioni civili,NORMALE,6000,8000,L,20.0,30.0,L",
    ]
)

SAMPLE_STAMPAOMI_HTML = """<!DOCTYPE html>
<html><body>
<table>
  <tr>
    <th>Tipologia</th><th>Stato conservativo</th>
    <th>Valore Mercato Min</th><th>Valore Mercato Max</th><th>Superficie</th>
    <th>Valore Locazione Min</th><th>Valore Locazione Max</th><th>Superficie</th>
  </tr>
  <tr>
    <td>Abitazioni civili</td><td>NORMALE</td>
    <td>3600</td><td>4800</td><td>L</td>
    <td>12,5</td><td>16,5</td><td>L</td>
  </tr>
  <tr>
    <td>Box</td><td>NORMALE</td>
    <td>1800</td><td>2500</td><td>L</td>
    <td>7,0</td><td>10,0</td><td>L</td>
  </tr>
</table>
</body></html>
"""


def _square_polygon(min_lon: float, min_lat: float, max_lon: float, max_lat: float) -> dict[str, Any]:
    return {
        "type": "Polygon",
        "coordinates": [
            [
                [min_lon, min_lat],
                [max_lon, min_lat],
                [max_lon, max_lat],
                [min_lon, max_lat],
                [min_lon, min_lat],
            ]
        ],
    }


def _gz_bytes(text: str) -> bytes:
    return gzip.compress(text.encode("utf-8"))


# ---------------------------------------------------------------------------
# Geo math sanity checks (UTM32N, ray-casting, swapped coord guard)
# ---------------------------------------------------------------------------


def test_geo_math_utm32n_pip_and_swapped_coords() -> None:
    lat, lon = 45.46745, 9.18955
    e, n = wgs84_to_utm32n(lat, lon)
    assert 514_700 < e < 515_000
    assert 5_034_700 < n < 5_035_200
    lat2, lon2 = utm32n_to_wgs84(e, n)
    assert abs(lat2 - lat) < 1e-6
    assert abs(lon2 - lon) < 1e-6

    poly = _square_polygon(9.18, 45.46, 9.20, 45.48)
    assert point_in_geojson(45.46745, 9.18955, poly) is True
    assert point_in_geojson(45.50, 9.18955, poly) is False

    with pytest.raises(CoordinateValidationError, match="swapped"):
        validate_lombardia_coords(9.18955, 45.46745)


# ---------------------------------------------------------------------------
# Catasto tests
# ---------------------------------------------------------------------------


def test_parse_ade_getfeatureinfo_html_variants() -> None:
    parsed = parse_ade_getfeatureinfo_html(ADE_SCALA_HTML)
    assert parsed["codice_belfiore"] == "F205"
    assert parsed["sezione"] is None
    assert parsed["foglio"] == 389
    assert parsed["particella"] == "97"
    assert parsed["national_cadastral_ref"] == "F205_038900.97"
    assert parsed["inspire_local_id"] == "IT.AGE.PLA.F205_038900.97"
    assert parsed["has_parcel"] is True

    zoning = parse_ade_getfeatureinfo_html(ADE_ZONING_ONLY_HTML)
    assert zoning["has_parcel"] is False
    assert zoning["has_zoning"] is True
    assert zoning["codice_belfiore"] == "F205"
    assert zoning["foglio"] == 389

    with_sez = parse_ade_getfeatureinfo_html(ADE_SEZIONE_HTML)
    assert with_sez["codice_belfiore"] == "G388"
    assert with_sez["sezione"] == "A"
    assert with_sez["foglio"] == 12
    assert with_sez["particella"] == "45"


def test_build_getmap_url_uses_epsg6706_and_lat_lon_bbox() -> None:
    url = build_getmap_url(45.46745, 9.18955, delta=0.001)
    assert "VERSION=1.3.0" in url
    assert "CRS=EPSG%3A6706" in url or "CRS=EPSG:6706" in url
    assert "LAYERS=CP.CadastralParcel%2Cfabbricati%2Ccodice_plla" in url or (
        "LAYERS=CP.CadastralParcel,fabbricati,codice_plla" in url
    )
    assert "STYLES=%2C%2C" in url or "STYLES=,," in url
    assert "45.466450,9.188550,45.468450,9.190550" in url or (
        "45.466450%2C9.188550%2C45.468450%2C9.190550" in url
    )


@pytest.mark.asyncio
async def test_catasto_lookup_primary_and_rl_enrichment_with_cache(
    http_client: HttpClient,
    db: Database,
) -> None:
    svc = CatastoService(http_client, db)
    with respx.mock(assert_all_called=True) as mock:
        ade_route = mock.get(ADE_WMS_URL).mock(
            return_value=httpx.Response(200, text=ADE_SCALA_HTML, headers={"content-type": "text/html"})
        )
        rl_route = mock.get(f"{RL_CATASTO_BASE_URL}/16/query").mock(
            return_value=httpx.Response(
                200,
                json={
                    "features": [
                        {
                            "attributes": {
                                "CODICE_BELFIORE": "F205",
                                "PROVINCIA": "MILANO",
                                "NOME_COMUNE": "MILANO",
                                "SEZIONE": "_",
                                "FOGLIO": 389,
                                "NUMERO": "97",
                                "DESC_QUALITA": "ENTE URBANO",
                                "Shape_Area": 3210.5,
                                "Shape_Length": 250.2,
                            },
                            "geometry": {
                                "rings": [
                                    [
                                        [9.1893, 45.4673],
                                        [9.1898, 45.4673],
                                        [9.1898, 45.4676],
                                        [9.1893, 45.4676],
                                        [9.1893, 45.4673],
                                    ]
                                ]
                            },
                        }
                    ]
                },
            )
        )

        info = await svc.lookup_parcel(45.46745, 9.18955)
        assert info.codice_belfiore == "F205"
        assert info.foglio == 389
        assert info.particella == "97"
        assert info.desc_qualita == "ENTE URBANO"
        assert info.parcel_area_sqm == pytest.approx(3210.5)
        assert info.parcel_geometry_geojson is not None
        assert info.parcel_geometry_geojson["type"] == "Polygon"
        assert info.geometry_stale_or_split is False
        assert info.geometry_updated_at == RL_GEOMETRY_UPDATED_AT
        assert info.rl_layer_used == 16
        assert info.getmap_url is not None and "CP.CadastralParcel" in info.getmap_url
        assert any("CC-BY 4.0" in a for a in info.attributions)

        # Verify request parameters: EPSG:6706, VERSION=1.3.0, STYLES=,, inSR=32632, outSR=4326
        ade_req = ade_route.calls[0].request
        assert ade_req.url.params["VERSION"] == "1.3.0"
        assert ade_req.url.params["CRS"] == "EPSG:6706"
        assert ade_req.url.params["STYLES"] == ","
        assert ade_req.url.params["INFO_FORMAT"] == "text/html"
        assert ade_req.url.params["WIDTH"] == "101"
        assert ade_req.url.params["I"] == "50"
        bbox_vals = [float(x) for x in ade_req.url.params["BBOX"].split(",")]
        assert bbox_vals[0] < 45.46745 < bbox_vals[2]
        assert bbox_vals[1] < 9.18955 < bbox_vals[3]

        rl_req = rl_route.calls[0].request
        assert rl_req.url.params["inSR"] == "32632"
        assert rl_req.url.params["outSR"] == "4326"

        # Second call at same 5-decimal grid hits SQLite api_cache with zero extra HTTP calls
        info2 = await svc.lookup_parcel(45.467451, 9.189552)
        assert info2.particella == "97"
        assert ade_route.call_count == 1
        assert rl_route.call_count == 1


@pytest.mark.asyncio
async def test_catasto_road_offset_retry_and_zoning_only(
    http_client: HttpClient,
    db: Database,
) -> None:
    svc = CatastoService(http_client, db)
    with respx.mock:
        call_idx = {"n": 0}

        def _ade_side_effect(request: httpx.Request) -> httpx.Response:
            call_idx["n"] += 1
            if call_idx["n"] == 1:
                return httpx.Response(200, text=ADE_ZONING_ONLY_HTML, headers={"content-type": "text/html"})
            return httpx.Response(200, text=ADE_SCALA_HTML, headers={"content-type": "text/html"})

        respx.get(ADE_WMS_URL).mock(side_effect=_ade_side_effect)
        respx.get(f"{RL_CATASTO_BASE_URL}/16/query").mock(
            return_value=httpx.Response(200, json={"features": []})
        )
        respx.get(f"{RL_CATASTO_BASE_URL}/17/query").mock(
            return_value=httpx.Response(200, json={"features": []})
        )

        info = await svc.lookup_parcel(45.46745, 9.18955)
        assert info.particella == "97"
        assert info.offset_retry_used is True
        assert info.zoning_only is False
        assert call_idx["n"] == 2

    # When all 4 offsets also return zoning only -> zoning_only=True
    with respx.mock:
        zoning_route = respx.get(ADE_WMS_URL).mock(
            return_value=httpx.Response(200, text=ADE_ZONING_ONLY_HTML, headers={"content-type": "text/html"})
        )
        info_z = await svc.lookup_parcel(45.46800, 9.19000)
        assert info_z.zoning_only is True
        assert info_z.offset_retry_used is False
        assert info_z.codice_belfiore == "F205"
        assert info_z.foglio == 389
        assert info_z.particella is None
        assert zoning_route.call_count == 5  # 1 center + 4 offsets


@pytest.mark.asyncio
async def test_catasto_pv_so_layer17_routing_and_parcel_mismatch_flag(
    http_client: HttpClient,
    db: Database,
) -> None:
    svc = CatastoService(http_client, db)

    # 1) Explicit PV routes straight to Layer 17
    with respx.mock(assert_all_called=True) as mock:
        mock.get(ADE_WMS_URL).mock(
            return_value=httpx.Response(200, text=ADE_PV_HTML, headers={"content-type": "text/html"})
        )
        l17 = mock.get(f"{RL_CATASTO_BASE_URL}/17/query").mock(
            return_value=httpx.Response(
                200,
                json={
                    "features": [
                        {
                            "attributes": {
                                "CODICE_BELFIORE": "G388",
                                "PROVINCIA": "PAVIA",
                                "NOME_COMUNE": "PAVIA",
                                "SEZIONE": "_",
                                "FOGLIO": 15,
                                "NUMERO": "120",
                                "DESC_QUALITA": "ENTE URBANO",
                                "Shape_Area": 980.0,
                                "Shape_Length": 130.0,
                            },
                            "geometry": {"rings": [[[9.15, 45.18], [9.16, 45.18], [9.16, 45.19], [9.15, 45.18]]]},
                        }
                    ]
                },
            )
        )
        info_pv = await svc.lookup_parcel(45.1859, 9.1566, provincia="PV")
        assert info_pv.rl_layer_used == 17
        assert info_pv.particella == "120"
        assert info_pv.geometry_stale_or_split is False
        assert l17.call_count == 1

    # 2) RL parcel mismatch (post-2021 parcel split) -> do NOT attach polygon/area, set geometry_stale_or_split=True
    with respx.mock:
        respx.get(ADE_WMS_URL).mock(
            return_value=httpx.Response(200, text=ADE_SCALA_HTML, headers={"content-type": "text/html"})
        )
        respx.get(f"{RL_CATASTO_BASE_URL}/16/query").mock(
            return_value=httpx.Response(
                200,
                json={
                    "features": [
                        {
                            "attributes": {
                                "CODICE_BELFIORE": "F205",
                                "PROVINCIA": "MILANO",
                                "NOME_COMUNE": "MILANO",
                                "SEZIONE": "_",
                                "FOGLIO": 389,
                                "NUMERO": "999",  # Mismatched parcel number!
                                "DESC_QUALITA": "ENTE URBANO",
                                "Shape_Area": 9999.0,
                                "Shape_Length": 400.0,
                            },
                            "geometry": {"rings": [[[9.18, 45.46], [9.19, 45.46], [9.19, 45.47], [9.18, 45.46]]]},
                        }
                    ]
                },
            )
        )
        info_split = await svc.lookup_parcel(45.46700, 9.18900)
        assert info_split.particella == "97"
        assert info_split.geometry_stale_or_split is True
        assert info_split.parcel_geometry_geojson is None
        assert info_split.parcel_area_sqm is None
        assert info_split.geometry_updated_at == RL_GEOMETRY_UPDATED_AT
        assert "rl_parcel_geometry_mismatch" in info_split.degraded_features


# ---------------------------------------------------------------------------
# OMI tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_omi_monza_mb_to_mi_and_fairness_verdicts(
    http_client: HttpClient,
    db: Database,
) -> None:
    svc = OmiService(http_client, db)
    mi_geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"codice_catastale": "F704", "zona": "B1", "comune": "MONZA"},
                "geometry": _square_polygon(9.25, 45.57, 9.30, 45.60),
            },
            {
                "type": "Feature",
                "properties": {"codice_catastale": "F205", "zona": "B12", "comune": "MILANO"},
                "geometry": _square_polygon(9.18, 45.46, 9.20, 45.47),
            },
        ],
    }

    with respx.mock:
        respx.get(f"{OMI_PORTALE_BASE}/stato.json").mock(
            return_value=httpx.Response(200, json={"ultimo_semestre_pubblicato": "20261"})
        )
        respx.get(f"{OMI_PORTALE_BASE}/quotazioni/OMI_20261.csv.gz").mock(
            return_value=httpx.Response(200, content=_gz_bytes(SAMPLE_OMI_CSV))
        )
        # Monza (45.584, 9.273) is inside MI bbox (MB -> MI) and might overlap BG/LC/CO; mock all candidates
        respx.get(f"{OMI_PORTALE_BASE}/perimetri/MI.geojson.gz").mock(
            return_value=httpx.Response(200, content=_gz_bytes(json.dumps(mi_geojson)))
        )
        for other in ("BG", "LC", "CO", "LO", "PV", "VA"):
            respx.get(f"{OMI_PORTALE_BASE}/perimetri/{other}.geojson.gz").mock(
                return_value=httpx.Response(
                    200,
                    content=_gz_bytes(json.dumps({"type": "FeatureCollection", "features": []})),
                )
            )

        val = await svc.get_valuation(
            lat=45.5840,
            lon=9.2730,
            asking_price_eur=420_000,
            sqm=100,
        )
        assert val.semestre == "20261"
        assert val.codice_catastale == "F704"
        assert val.zona == "B1"
        assert val.prov_omi == "MI"
        assert val.match_method == "polygon"
        assert val.omi_mid_eur_sqm == pytest.approx(4200.0)
        assert val.fair_price_ratio == pytest.approx(1.0)
        assert val.fairness_verdict == "fair"
        # Non-Lombardia Roma row must not be stored in DB
        roma_rows = await db.query_omi_quotations(codice_catastale="H501")
        assert roma_rows == []

        # Fairness verdicts: undervalued, overpriced, severely_overpriced
        val_under = await svc.get_valuation(comune="Monza", zona="B1", asking_price_eur=300_000, sqm=100)
        assert val_under.fairness_verdict == "undervalued"
        val_over = await svc.get_valuation(comune="Monza", zona="B1", asking_price_eur=520_000, sqm=100)
        assert val_over.fairness_verdict == "overpriced"
        val_sev = await svc.get_valuation(comune="Monza", zona="B1", asking_price_eur=650_000, sqm=100)
        assert val_sev.fairness_verdict == "severely_overpriced"


@pytest.mark.asyncio
async def test_omi_multi_province_border_loads_all_candidates(
    http_client: HttpClient,
    db: Database,
) -> None:
    svc = OmiService(http_client, db)
    # Point in MI/BG overlap (45.55, 9.52) where true polygon belongs to BG
    bg_geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"codice_catastale": "A794", "zona": "C1", "comune": "BERGAMO"},
                "geometry": _square_polygon(9.50, 45.53, 9.55, 45.57),
            }
        ],
    }

    with respx.mock:
        respx.get(f"{OMI_PORTALE_BASE}/stato.json").mock(
            return_value=httpx.Response(200, json={"ultimo_semestre_pubblicato": "20261"})
        )
        respx.get(f"{OMI_PORTALE_BASE}/quotazioni/OMI_20261.csv.gz").mock(
            return_value=httpx.Response(200, content=_gz_bytes(SAMPLE_OMI_CSV))
        )
        mi_route = respx.get(f"{OMI_PORTALE_BASE}/perimetri/MI.geojson.gz").mock(
            return_value=httpx.Response(
                200,
                content=_gz_bytes(json.dumps({"type": "FeatureCollection", "features": []})),
            )
        )
        bg_route = respx.get(f"{OMI_PORTALE_BASE}/perimetri/BG.geojson.gz").mock(
            return_value=httpx.Response(200, content=_gz_bytes(json.dumps(bg_geojson)))
        )

        val = await svc.get_valuation(lat=45.55, lon=9.52)
        assert mi_route.called
        assert bg_route.called
        assert val.codice_catastale == "A794"
        assert val.zona == "C1"
        assert val.prov_omi == "BG"


@pytest.mark.asyncio
async def test_omi_milano_ckan_fallback_when_mirror_fails(
    http_client: HttpClient,
    db: Database,
) -> None:
    svc = OmiService(http_client, db)
    ckan_geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "CODZONA": "B12",
                    "FASCIA": "B",
                    "DESCRIZIONE": "CENTRO STORICO - DUOMO",
                },
                "geometry": _square_polygon(9.18, 45.46, 9.20, 45.47),
            }
        ],
    }
    with respx.mock:
        respx.get(f"{OMI_PORTALE_BASE}/stato.json").mock(
            return_value=httpx.Response(200, json={"ultimo_semestre_pubblicato": "20261"})
        )
        respx.get(f"{OMI_PORTALE_BASE}/quotazioni/OMI_20261.csv.gz").mock(
            return_value=httpx.Response(200, content=_gz_bytes(SAMPLE_OMI_CSV))
        )
        respx.get(f"{OMI_PORTALE_BASE}/perimetri/MI.geojson.gz").mock(
            return_value=httpx.Response(503, text="mirror down")
        )
        respx.get(MILANO_CKAN_GEOJSON_URL).mock(
            return_value=httpx.Response(200, json=ckan_geojson)
        )

        val = await svc.get_valuation(lat=45.4641, lon=9.1919)
        assert val.codice_catastale == "F205"
        assert val.zona == "B12"
        assert val.match_method == "milano_ckan_polygon"
        assert "omi_milano_ckan_fallback" in val.degraded_features
        assert len(val.bands) >= 1


@pytest.mark.asyncio
async def test_omi_degraded_catasto_to_geopoi_fallback(
    http_client: HttpClient,
    db: Database,
) -> None:
    catasto = CatastoService(http_client, db)
    svc = OmiService(http_client, db, catasto=catasto)

    with respx.mock:
        # omi-portale completely down + Milano CKAN doesn't cover Monza
        respx.get(f"{OMI_PORTALE_BASE}/stato.json").mock(return_value=httpx.Response(503))
        respx.get(f"{OMI_PORTALE_BASE}/quotazioni/OMI_20261.csv.gz").mock(
            return_value=httpx.Response(503)
        )
        for prov in ("MI", "BG", "LC", "CO", "LO", "PV", "VA"):
            respx.get(f"{OMI_PORTALE_BASE}/perimetri/{prov}.geojson.gz").mock(
                return_value=httpx.Response(503)
            )
        respx.get(MILANO_CKAN_GEOJSON_URL).mock(return_value=httpx.Response(503))

        # Sibling catasto CP.CadastralZoning resolves F704 (Monza)
        respx.get(ADE_WMS_URL).mock(
            return_value=httpx.Response(
                200, text=ADE_MONZA_ZONING_HTML, headers={"content-type": "text/html"}
            )
        )

        # AdE geopoi_omi endpoints (verify Referer header!)
        zone_route = respx.get(f"{ADE_GEOPOI_BASE}/zoneomi.php").mock(
            side_effect=lambda req: (
                httpx.Response(200, json=[{"SEMESTRE": "20261"}])
                if req.url.params.get("richiesta") == "5"
                else httpx.Response(
                    200,
                    json=[
                        {
                            "LINK_ZONA": "MI00004001",
                            "FASCIA": "B",
                            "ZONA": "B1",
                            "DIZIONE": "CENTRO STORICO MONZA",
                        }
                    ],
                )
            )
        )
        stampa_route = respx.get(f"{ADE_GEOPOI_BASE}/stampaomi.php").mock(
            return_value=httpx.Response(
                200, text=SAMPLE_STAMPAOMI_HTML, headers={"content-type": "text/html"}
            )
        )

        val = await svc.get_valuation(lat=45.5840, lon=9.2730, asking_price_eur=420_000, sqm=100)
        assert val.codice_catastale == "F704"
        assert "omi_point_in_polygon_unavailable" in val.degraded_features
        assert val.match_method == "geopoi_municipality_fallback"
        assert len(val.bands) >= 1
        assert val.omi_mid_eur_sqm == pytest.approx(4200.0)
        assert zone_route.called
        assert stampa_route.called
        assert stampa_route.calls[0].request.headers.get("referer") == ADE_GEOPOI_REFERER


# ---------------------------------------------------------------------------
# Hydro tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hydro_idrogeo_clamping_and_rl_attestato_single_call(
    http_client: HttpClient,
    db: Database,
) -> None:
    svc = HydroService(http_client, db)
    with respx.mock(assert_all_called=True) as mock:
        pt_route = mock.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            return_value=httpx.Response(
                200,
                json={
                    "cod_com": 15146,
                    "nome_com": "Milano",
                    "nome_adbd": "Po",
                    "pericolosita_idraulica": ["1", "2", "3"],
                    "pericolosita_frane": None,
                    "elenco_frane": [],
                    "elenco_eventi": [{"uid": "EIT202600001", "tipo_movimento": 0}],
                },
            )
        )
        mock.get(f"{IDROGEO_BASE_URL}/pir/comuni/015146").mock(
            return_value=httpx.Response(200, json={"comune": "Milano", "ar_kmq": 181.7})
        )
        mock.get(f"{IDROGEO_BASE_URL}/iffi/comuni/015146").mock(
            return_value=httpx.Response(200, json={"frane_totali": 0})
        )
        rl_route = mock.get(RL_ATTESTATO_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "results": [
                        {"layerId": 4, "layerName": "PGRA", "attributes": {"CODSCENAR": "M"}},
                        {
                            "layerId": 10,
                            "layerName": "Classe fattibilita geologica",
                            "attributes": {
                                "CLASSE_FATTIBILITA": "classe 2",
                                "INFO_CLASSE_FATTIB": "fattibilita' con modeste limitazioni",
                            },
                        },
                        {"layerId": 29, "layerName": "Vincolo idrogeologico", "attributes": {"TIPO": "SI"}},
                    ]
                },
            )
        )

        # Pass out-of-range radius_meter=5 -> must be clamped to 30
        res = await svc.assess_hydro(45.4890, 9.2560, radius_meter=5)
        assert res.radius_meter == 30
        assert pt_route.calls[0].request.url.params["radius_meter"] == "30"
        assert pt_route.calls[0].request.url.params["center_wkt"] == "POINT(9.256000 45.489000)"
        assert rl_route.call_count == 1  # single-call RL attestato
        assert res.max_flood_level == "P3"
        assert res.classe_fattibilita_geologica == "classe 2"
        assert "Vincolo idrogeologico" in res.vincoli
        assert res.risk_tier == "very_high"
        assert res.historical_events_count == 1

    # Also test upper clamp (>500 -> 500)
    with respx.mock:
        pt_hi = respx.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            return_value=httpx.Response(
                200,
                json={
                    "cod_com": 15146,
                    "nome_com": "Milano",
                    "nome_adbd": "Po",
                    "pericolosita_idraulica": None,
                    "pericolosita_frane": None,
                    "elenco_frane": [],
                    "elenco_eventi": [],
                },
            )
        )
        respx.get(f"{IDROGEO_BASE_URL}/pir/comuni/015146").mock(return_value=httpx.Response(200, json={}))
        respx.get(f"{IDROGEO_BASE_URL}/iffi/comuni/015146").mock(return_value=httpx.Response(200, json={}))
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(return_value=httpx.Response(200, json={"results": []}))
        res_hi = await svc.assess_hydro(45.4641, 9.1919, radius_meter=9999)
        assert res_hi.radius_meter == 500
        assert pt_hi.calls[0].request.url.params["radius_meter"] == "500"
        assert res_hi.risk_tier == "low"


@pytest.mark.asyncio
async def test_hydro_idrogeo_inner_timeout_and_ispra_wms_fallback(
    http_client: HttpClient,
    db: Database,
) -> None:
    svc = HydroService(http_client, db, idrogeo_timeout_s=0.05)

    # 1) IdroGEO times out -> degrades gracefully, fast RL attestato still succeeds!
    async def _slow_idrogeo(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.5)
        return httpx.Response(200, json={})

    with respx.mock:
        respx.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            side_effect=_slow_idrogeo
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "results": [
                        {"layerId": 4, "layerName": "PGRA", "attributes": {"CODSCENAR": "M"}},
                        {
                            "layerId": 10,
                            "layerName": "Classe fattibilita",
                            "attributes": {"CLASSE_FATTIBILITA": "classe 3"},
                        },
                    ]
                },
            )
        )
        res = await svc.assess_hydro(45.4890, 9.2560)
        assert "idrogeo_point_timeout" in res.degraded_features
        assert res.max_flood_level == "P2"
        assert res.classe_fattibilita_geologica == "classe 3"
        assert res.risk_tier == "high"

    # 2) RL attestato returns error -> falls back to ISPRA GeoServer WMS (EPSG:4326 lat,lon JSON)
    with respx.mock:
        respx.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            return_value=httpx.Response(503)
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(
            return_value=httpx.Response(200, json={"error": {"code": 500, "message": "Service failed"}})
        )
        wms_route = respx.get(IDROGEO_WMS_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "type": "FeatureCollection",
                    "features": [
                        {"id": "p2.1", "properties": {"scenariop2": "Aree a pericolosita' idraulica media P2"}}
                    ],
                },
            )
        )
        res2 = await svc.assess_hydro(45.5150, 9.1950)
        assert wms_route.called
        wms_req = wms_route.calls[0].request
        assert wms_req.url.params["VERSION"] == "1.3.0"
        assert wms_req.url.params["CRS"] == "EPSG:4326"
        assert wms_req.url.params["INFO_FORMAT"] == "application/json"
        bbox_vals = [float(x) for x in wms_req.url.params["BBOX"].split(",")]
        assert bbox_vals[0] < 45.5150 < bbox_vals[2]
        assert res2.max_flood_level == "P2"
        assert "rl_attestato_unavailable" in res2.degraded_features


# ---------------------------------------------------------------------------
# Seismic & TerritorialService facade tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_seismic_bundled_seed_1502_legacy_istat_and_peric_sismica_identify(
    http_client: HttpClient,
    db: Database,
) -> None:
    svc = SeismicService(http_client, db)
    await svc.ensure_seeded()
    assert await db.count_seismic_comuni() == 1502

    # Offline lookup by exact ISTAT (no HTTP needed!)
    salo = await svc.assess_seismic(cod_istat="017170")
    assert salo.comune == "Salò"
    assert salo.zona_sismica == "2"
    assert salo.ag_max_comune == pytest.approx(0.161725)

    # Legacy 6-digit Subito ISTAT code absent from DPC 1,502 table -> fallback via normalized comune + coords
    with respx.mock(assert_all_called=True) as mock:
        pga_route = mock.get(RL_PERIC_SISMICA_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "results": [
                        {"layerId": 0, "attributes": {"Classify.Pixel Value": "0.049630"}}
                    ]
                },
            )
        )
        att_route = mock.get(RL_ATTESTATO_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "results": [
                        {"layerId": 64, "attributes": {"zona_sism": "3", "COMUNE": "MILANO"}},
                        {
                            "layerId": 65,
                            "attributes": {"EFFETTI_SCENARIO": "amplificazioni litologiche e geometriche"},
                        },
                    ]
                },
            )
        )

        # Legacy fake ISTAT "015999" with pre-merger name "Vermezzo" -> resolves to "Vermezzo con Zelo" (Zona 4)
        res = await svc.assess_seismic(
            lat=45.4641,
            lon=9.1919,
            cod_istat="015999",
            comune="Vermezzo",
            provincia="MI",
        )
        assert pga_route.called
        assert "/identify" in str(pga_route.calls[0].request.url)
        assert att_route.calls[0].request.url.params["layers"] == "all:64,65"
        assert res.cod_istat == "015251"
        assert res.comune == "Vermezzo con Zelo"
        assert res.zona_sismica == "4"
        assert "legacy_istat_resolved_by_name" in res.degraded_features
        assert res.ag_point == pytest.approx(0.049630)
        assert "amplificazioni litologiche e geometriche" in res.local_amplification

        # Completely unmapped legacy ISTAT & unknown comune -> falls back via RL Layer 64 + peric_sismica
        res_unknown = await svc.assess_seismic(
            lat=45.4641,
            lon=9.1919,
            cod_istat="015888",
            comune="Comune Estinto XYZ",
        )
        assert res_unknown.comune == "Milano"
        assert res_unknown.zona_sismica == "3"
        assert res_unknown.ag_point == pytest.approx(0.049630)


@pytest.mark.asyncio
async def test_omi_sync_all_and_concurrent_single_flight(
    http_client: HttpClient,
    db: Database,
) -> None:
    svc = OmiService(http_client, db)

    with respx.mock:
        respx.get(f"{OMI_PORTALE_BASE}/stato.json").mock(
            return_value=httpx.Response(200, json={"ultimo_semestre_pubblicato": "20261"})
        )
        q_route = respx.get(f"{OMI_PORTALE_BASE}/quotazioni/OMI_20261.csv.gz").mock(
            return_value=httpx.Response(200, content=_gz_bytes(SAMPLE_OMI_CSV))
        )
        for idx, prov in enumerate(("BG", "BS", "CO", "CR", "LC", "LO", "MI", "MN", "PV", "SO", "VA")):
            prov_fc = _gz_bytes(
                json.dumps(
                    {
                        "type": "FeatureCollection",
                        "features": [
                            {
                                "type": "Feature",
                                "properties": {
                                    "codice_catastale": f"Z{idx:03d}",
                                    "zona": "B1",
                                    "comune": prov,
                                },
                                "geometry": _square_polygon(9.10, 45.40, 9.20, 45.50),
                            }
                        ],
                    }
                )
            )
            respx.get(f"{OMI_PORTALE_BASE}/perimetri/{prov}.geojson.gz").mock(
                return_value=httpx.Response(200, content=prov_fc)
            )

        # Concurrent single-flight quotation load only downloads CSV once
        await asyncio.gather(
            svc.ensure_quotations_loaded(),
            svc.ensure_quotations_loaded(),
            svc.ensure_quotations_loaded(),
        )
        assert q_route.call_count == 1

        summary = await svc.sync_all_lombardia_omi(force=False)
        assert summary["semestre"] == "20261"
        assert summary["quotations_loaded"] is True
        assert len(summary["provinces_synced"]) == 11
        assert summary["provinces_failed"] == []


@pytest.mark.asyncio
async def test_seismic_refresh_from_live_preserves_seed_on_failure(
    http_client: HttpClient,
    db: Database,
) -> None:
    svc = SeismicService(http_client, db)
    await svc.ensure_seeded()
    with respx.mock:
        respx.get(
            "https://rischi.protezionecivile.gov.it/page-data/it/sismico/attivita/classificazione-sismica/page-data.json"
        ).mock(return_value=httpx.Response(503))
        respx.get(
            "https://rischi.protezionecivile.gov.it/static/4717c6a369cdc298b69730c9d740e39a/classificazione-sismica-aggiornata-maggio-2025.csv"
        ).mock(return_value=httpx.Response(503))
        result = await svc.refresh_from_live()
        assert result["refreshed"] is False
        assert await db.count_seismic_comuni() == 1502


@pytest.mark.asyncio
async def test_all_territorial_services_reject_swapped_coords(
    http_client: HttpClient,
    db: Database,
) -> None:
    facade = TerritorialService(http_client, db)
    with pytest.raises(CoordinateValidationError):
        await facade.lookup_parcel(9.19, 45.46)
    with pytest.raises(CoordinateValidationError):
        await facade.get_valuation(lat=9.19, lon=45.46)
    with pytest.raises(CoordinateValidationError):
        await facade.assess_hydro(9.19, 45.46)
    with pytest.raises(CoordinateValidationError):
        await facade.assess_seismic(lat=9.19, lon=45.46)
    with pytest.raises(CoordinateValidationError):
        await facade.assess_hazards(9.19, 45.46)


@pytest.mark.asyncio
async def test_catasto_empty_layer16_falls_back_to_layer17(
    http_client: HttpClient,
    db: Database,
) -> None:
    svc = CatastoService(http_client, db)
    with respx.mock(assert_all_called=True) as mock:
        mock.get(ADE_WMS_URL).mock(
            return_value=httpx.Response(200, text=ADE_PV_HTML, headers={"content-type": "text/html"})
        )
        # Point near MI/PV border -> tries Layer 16 first (empty), falls back to Layer 17
        l16 = mock.get(f"{RL_CATASTO_BASE_URL}/16/query").mock(
            return_value=httpx.Response(200, json={"features": []})
        )
        l17 = mock.get(f"{RL_CATASTO_BASE_URL}/17/query").mock(
            return_value=httpx.Response(
                200,
                json={
                    "features": [
                        {
                            "attributes": {
                                "CODICE_BELFIORE": "G388",
                                "PROVINCIA": "PAVIA",
                                "NOME_COMUNE": "PAVIA",
                                "SEZIONE": "",
                                "FOGLIO": 15,
                                "NUMERO": "120",
                                "DESC_QUALITA": "ENTE URBANO",
                                "Shape_Area": 500.0,
                                "Shape_Length": 90.0,
                            },
                            "geometry": {"rings": [[[9.15, 45.30], [9.16, 45.30], [9.16, 45.31], [9.15, 45.30]]]},
                        }
                    ]
                },
            )
        )
        info = await svc.lookup_parcel(45.30, 9.15)
        assert l16.called
        assert l17.called
        assert info.rl_layer_used == 17
        assert info.parcel_area_sqm == pytest.approx(500.0)
        assert info.geometry_stale_or_split is False


@pytest.mark.asyncio
async def test_territorial_facade_assess_hazards_scopes(
    http_client: HttpClient,
    db: Database,
) -> None:
    facade = TerritorialService(http_client, db)
    with respx.mock:
        respx.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            return_value=httpx.Response(
                200,
                json={
                    "cod_com": 15146,
                    "nome_com": "Milano",
                    "nome_adbd": "Po",
                    "pericolosita_idraulica": None,
                    "pericolosita_frane": None,
                    "elenco_frane": [],
                    "elenco_eventi": [],
                },
            )
        )
        respx.get(f"{IDROGEO_BASE_URL}/pir/comuni/015146").mock(return_value=httpx.Response(200, json={}))
        respx.get(f"{IDROGEO_BASE_URL}/iffi/comuni/015146").mock(return_value=httpx.Response(200, json={}))
        respx.get(RL_PERIC_SISMICA_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200, json={"results": [{"layerId": 0, "attributes": {"Classify.Pixel Value": "0.049630"}}]}
            )
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(
            side_effect=lambda req: (
                httpx.Response(
                    200,
                    json={"results": [{"layerId": 64, "attributes": {"zona_sism": "3", "COMUNE": "MILANO"}}]},
                )
                if req.url.params.get("layers") == "all:64,65"
                else httpx.Response(200, json={"results": []})
            )
        )

        full = await facade.assess_hazards(45.4641, 9.1919, scope="all")
        assert full.hydro is not None
        assert full.seismic is not None
        assert full.hydro.risk_tier == "low"
        assert full.seismic.zona_sismica == "3"
        assert full.overall_risk_tier == "moderate"

        hydro_only = await facade.assess_hazards(45.4641, 9.1919, scope="hydro")
        assert hydro_only.hydro is not None
        assert hydro_only.seismic is None

        seismic_only = await facade.assess_hazards(45.4641, 9.1919, scope="seismic")
        assert seismic_only.hydro is None
        assert seismic_only.seismic is not None


# ---------------------------------------------------------------------------
# Phase 5 CR-4, CR-5, CR-9 regression tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_omi_milano_ckan_preserves_monza_and_empty_geojson_not_stamped(
    http_client: HttpClient,
    db: Database,
) -> None:
    """CR-4: Milano CKAN fallback preserves Monza F704 and never stamps omi_zones:MI; empty GeoJSON returns False."""
    svc = OmiService(http_client, db)

    # Pre-seed Monza F704 in omi_zones (prov_omi='MI')
    await db.replace_omi_zones_for_province(
        "MI",
        "20261",
        [
            {
                "codice_catastale": "F704",
                "zona": "B1",
                "comune": "MONZA",
                "min_lat": 45.57,
                "max_lat": 45.60,
                "min_lon": 9.25,
                "max_lon": 9.30,
                "geometry_json": _square_polygon(9.25, 45.57, 9.30, 45.60),
            }
        ],
    )
    # Remove omi_zones:MI meta so MI mirror is retried and fails
    await db._run_write(lambda conn: conn.execute("DELETE FROM dataset_meta WHERE key = 'omi_zones:MI'"))

    ckan_geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"CODZONA": "B12", "FASCIA": "B", "DESCRIZIONE": "DUOMO"},
                "geometry": _square_polygon(9.18, 45.46, 9.20, 45.47),
            }
        ],
    }

    with respx.mock:
        respx.get(MILANO_CKAN_GEOJSON_URL).mock(return_value=httpx.Response(200, json=ckan_geojson))
        ok_ckan = await svc._load_milano_ckan_zones("20261")
        assert ok_ckan is True

    # Both Milano F205 and Monza F704 must exist!
    assert await db.get_omi_zone("F205", "B12") is not None
    assert await db.get_omi_zone("F704", "B1") is not None
    # Dedicated meta key stamped, NOT omi_zones:MI!
    assert await db.get_dataset_meta("omi_zones:F205_ckan") is not None
    assert await db.get_dataset_meta("omi_zones:MI") is None

    # Empty GeoJSON must return False and NOT stamp dataset_meta
    with respx.mock:
        respx.get(f"{OMI_PORTALE_BASE}/perimetri/BG.geojson.gz").mock(
            return_value=httpx.Response(
                200,
                content=_gz_bytes(json.dumps({"type": "FeatureCollection", "features": []})),
            )
        )
        ok_empty = await svc.ensure_province_zones_loaded("BG", "20261")
        assert ok_empty is False
        assert await db.get_dataset_meta("omi_zones:BG") is None


@pytest.mark.asyncio
async def test_catasto_normalizes_provincia_and_skips_cache_on_rl_unavailable(
    http_client: HttpClient,
    db: Database,
) -> None:
    """CR-5 & CR-9: CatastoService normalizes 'SONDRIO' -> 'SO' and skips caching when RL is unavailable."""
    from case_lombardia_mcp.intelligence.red_flags import assess_ape_epbd

    svc = CatastoService(http_client, db)
    ade_so_html = """<html><body><table>
        <tr><th>NationalCadastralReference</th><td>I829_001000.55</td></tr>
    </table></body></html>"""

    # 1) Transient RL outage -> must NOT cache the degraded response
    with respx.mock:
        respx.get(ADE_WMS_URL).mock(
            return_value=httpx.Response(200, text=ade_so_html, headers={"content-type": "text/html"})
        )
        respx.get(f"{RL_CATASTO_BASE_URL}/17/query").mock(return_value=httpx.Response(503))
        respx.get(f"{RL_CATASTO_BASE_URL}/16/query").mock(return_value=httpx.Response(503))

        outage_info = await svc.lookup_parcel(46.1713, 9.8693, provincia="SONDRIO")
        assert "rl_catasto_unavailable" in outage_info.degraded_features

    # 2) Subsequent call retries RL (proving outage was not cached) and normalizes 'SONDRIO' -> 'SO'
    with respx.mock(assert_all_called=True) as mock:
        mock.get(ADE_WMS_URL).mock(
            return_value=httpx.Response(200, text=ade_so_html, headers={"content-type": "text/html"})
        )
        mock.get(f"{RL_CATASTO_BASE_URL}/17/query").mock(
            return_value=httpx.Response(
                200,
                json={
                    "features": [
                        {
                            "attributes": {
                                "CODICE_BELFIORE": "I829",
                                "PROVINCIA": "SONDRIO",
                                "NOME_COMUNE": "SONDRIO",
                                "SEZIONE": "_",
                                "FOGLIO": 10,
                                "NUMERO": "55",
                                "DESC_QUALITA": "ENTE URBANO",
                                "Shape_Area": 400.0,
                                "Shape_Length": 80.0,
                            },
                            "geometry": {"rings": [[[9.86, 46.17], [9.87, 46.17], [9.87, 46.18], [9.86, 46.17]]]},
                        }
                    ]
                },
            )
        )
        ok_info = await svc.lookup_parcel(46.1713, 9.8693, provincia="SONDRIO")
        assert ok_info.provincia == "SO"
        assert ok_info.rl_layer_used == 17
        assert assess_ape_epbd("G", provincia=ok_info.provincia, sqm=100.0).climatic_zone == "F"


@pytest.mark.asyncio
async def test_hydro_wms_null_scenariop3_and_no_cache_on_unavailable(
    http_client: HttpClient,
    db: Database,
) -> None:
    """CR-9: WMS null/zero scenariop3 does not trigger P3 flood, and *_unavailable responses are not cached."""
    svc = HydroService(http_client, db)

    with respx.mock:
        respx.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            return_value=httpx.Response(503)
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(
            return_value=httpx.Response(503)
        )
        respx.get(IDROGEO_WMS_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "type": "FeatureCollection",
                    "features": [
                        {
                            "id": "alluvioni.1",
                            "properties": {
                                "scenariop3": None,
                                "scenariop2": "0",
                                "scenariop1": "",
                            },
                        }
                    ],
                },
            )
        )
        res = await svc.assess_hydro(45.5200, 9.2100)
        assert res.max_flood_level is None
        assert res.flood_hazard_levels == []
        assert "rl_attestato_unavailable" in res.degraded_features
        assert "idrogeo_point_unavailable" in res.degraded_features

    # Must NOT be cached -> next call hits live endpoints again!
    with respx.mock(assert_all_called=True) as mock:
        pt_route = mock.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            return_value=httpx.Response(
                200,
                json={
                    "cod_com": 15146,
                    "nome_com": "Milano",
                    "pericolosita_idraulica": ["1"],
                    "pericolosita_frane": None,
                    "elenco_frane": [],
                    "elenco_eventi": [],
                },
            )
        )
        mock.get(f"{IDROGEO_BASE_URL}/pir/comuni/015146").mock(return_value=httpx.Response(200, json={}))
        mock.get(f"{IDROGEO_BASE_URL}/iffi/comuni/015146").mock(return_value=httpx.Response(200, json={}))
        mock.get(RL_ATTESTATO_IDENTIFY_URL).mock(return_value=httpx.Response(200, json={"results": []}))

        res2 = await svc.assess_hydro(45.5200, 9.2100)
        assert pt_route.call_count == 1
        assert res2.max_flood_level == "P1"

