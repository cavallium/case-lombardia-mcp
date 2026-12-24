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
        assert info.getmap_url is not None
        assert "CP.CadastralParcel" in info.getmap_url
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
        assert info_split.geometry_updated_at is None
        assert info_split.comune == "MILANO"
        assert info_split.provincia == "MI"
        assert any("CatastoRL" in a for a in info_split.attributions)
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
        mock.get(RL_ATTESTATO_IDENTIFY_URL).mock(return_value=httpx.Response(200, json={"results": []}))

        res2 = await svc.assess_hydro(45.5200, 9.2100)
        assert pt_route.call_count == 1
        assert res2.max_flood_level == "P1"


# ---------------------------------------------------------------------------
# Wave 2 audit regression tests (TM-2..TM-21, DRIFT-3, DRIFT-12, DRIFT-14)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hydro_point_sources_failed_with_pir_comuni_returns_unknown_and_no_iffi_call(
    http_client: HttpClient,
    db: Database,
) -> None:
    """TM-3 & DRIFT-3: All point sources failing + pir/comuni succeeding must stay risk_tier='unknown' and never call iffi/comuni."""
    svc = HydroService(http_client, db)
    with respx.mock(assert_all_called=True) as mock:
        mock.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            return_value=httpx.Response(503)
        )
        mock.get(RL_ATTESTATO_IDENTIFY_URL).mock(return_value=httpx.Response(503))
        mock.get(IDROGEO_WMS_URL).mock(return_value=httpx.Response(503))
        mock.get(f"{IDROGEO_BASE_URL}/pir/comuni/015146").mock(
            return_value=httpx.Response(200, json={"comune": "Milano", "ar_kmq": 181.7})
        )

        # Pass 8-digit RL-prefixed ISTAT '03015146' -> normalized to '015146' (TM-13)
        res = await svc.assess_hydro(45.4641, 9.1919, cod_com="03015146")
        assert res.cod_istat == "015146"
        assert res.comune == "Milano"
        assert res.municipality_stats == {"comune": "Milano", "ar_kmq": 181.7}
        assert "ispra_idrogeo_comune" in res.sources_used
        assert res.risk_tier == "unknown"


@pytest.mark.asyncio
async def test_hydro_timeout_message_detection_and_settings_timeout(
    http_client: HttpClient,
    db: Database,
) -> None:
    """TM-21 & DRIFT-14: Detect 'timeout' (not just 'timed out') and read settings.idrogeo_inner_timeout_s directly."""
    http_client.settings.idrogeo_inner_timeout_s = 7.5
    svc = HydroService(http_client, db)
    assert svc._effective_idrogeo_timeout() == pytest.approx(7.5)

    with respx.mock:
        respx.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            side_effect=httpx.ReadTimeout("Read timeout exceeded")
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(
            return_value=httpx.Response(200, json={"results": []})
        )
        res = await svc.assess_hydro(45.4700, 9.1800, cod_com="   ")
        assert "idrogeo_point_timeout" in res.degraded_features
        assert res.cod_istat is None


@pytest.mark.asyncio
async def test_hydro_feasibility_roman_subclasses_max_retention_and_avalanche_risk_tier(
    http_client: HttpClient,
    db: Database,
) -> None:
    """TM-12: Parse Arabic/Roman/subclass feasibility classes, retain max, elevate avalanche to >=high, strict WMS landslide regex."""
    svc = HydroService(http_client, db)

    # 1) Layer 10 returns 'classe 4a' followed by 'classe 2' -> must retain max ('classe 4a', very_high)
    with respx.mock:
        respx.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            return_value=httpx.Response(503)
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "layerId": 10,
                            "layerName": "Fattibilita",
                            "attributes": {
                                "CLASSE_FATTIBILITA": "4a",
                                "INFO_CLASSE_FATTIB": "gravi limitazioni",
                            },
                        },
                        {
                            "layerId": 10,
                            "layerName": "Fattibilita",
                            "attributes": {
                                "CLASSE_FATTIBILITA": "classe 2",
                                "INFO_CLASSE_FATTIB": "modeste limitazioni",
                            },
                        },
                    ]
                },
            )
        )
        res = await svc.assess_hydro(45.8000, 9.4000)
        assert res.classe_fattibilita_geologica == "4a"
        assert res.classe_fattibilita_info == "gravi limitazioni"
        assert res.risk_tier == "very_high"

    # 2) Roman numeral Classe IV & Classe III & avalanche layer 37 -> risk_tier >= high
    with respx.mock:
        respx.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            return_value=httpx.Response(503)
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "layerId": 10,
                            "layerName": "Fattibilita",
                            "attributes": {"CLASSE_FATTIBILITA": "Classe I"},
                        },
                        {
                            "layerId": 37,
                            "layerName": "Valanghe",
                            "attributes": {"TIPO": "SI"},
                        },
                    ]
                },
            )
        )
        res_av = await svc.assess_hydro(46.2000, 9.9000)
        assert "Pericolo valanghe" in res_av.vincoli
        assert res_av.risk_tier == "high"

    with respx.mock:
        respx.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            return_value=httpx.Response(503)
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "layerId": 10,
                            "layerName": "Fattibilita",
                            "attributes": {"CLASSE_FATTIBILITA": "Classe IV"},
                        }
                    ]
                },
            )
        )
        res_iv = await svc.assess_hydro(46.2100, 9.9100)
        assert res_iv.risk_tier == "very_high"

    # 3) ISPRA WMS fallback: ignore unanchored 'aa' in non-hazard properties, match \b(P[1-4]|AA)\b on hazard keys, elevate valanghe
    with respx.mock:
        respx.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            return_value=httpx.Response(503)
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(return_value=httpx.Response(503))
        respx.get(IDROGEO_WMS_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "type": "FeatureCollection",
                    "features": [
                        {
                            "id": "pericolosita_frane.1",
                            "properties": {
                                "comune": "Baaard",
                                "codice_id": "AA1234",
                                "nome_bacino": "Saan",
                                "classe_pericolosita": "Nessuna (saal)",
                            },
                        }
                    ],
                },
            )
        )
        res_wms = await svc.assess_hydro(46.2200, 9.9200)
        assert res_wms.landslide_hazard_levels == []
        assert res_wms.risk_tier == "low"

    with respx.mock:
        respx.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            return_value=httpx.Response(503)
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(return_value=httpx.Response(503))
        respx.get(IDROGEO_WMS_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "type": "FeatureCollection",
                    "features": [
                        {
                            "id": "idrogeo_valanghe_pericolosita.1",
                            "properties": {"pericolosita": "Elevata"},
                        }
                    ],
                },
            )
        )
        res_wms_av = await svc.assess_hydro(46.2300, 9.9300)
        assert "Pericolo valanghe" in res_wms_av.vincoli
        assert res_wms_av.risk_tier == "high"


def test_catasto_11char_and_12char_sezione_refs_and_first_feature_wins() -> None:
    """TM-4 & TM-17: Support official 11-char sezioni (Bergamo/Brescia) + 12-char refs, keep FIRST feature on FEATURE_COUNT=5."""
    bg_html = """<html><body><table>
        <tr><th>NationalCadastralReference</th><td>A794A001200.45</td></tr>
        <tr><th>InspireId localId</th><td>IT.AGE.PLA.A794A001200.45</td></tr>
    </table></body></html>"""
    parsed_bg = parse_ade_getfeatureinfo_html(bg_html)
    assert parsed_bg["has_parcel"] is True
    assert parsed_bg["codice_belfiore"] == "A794"
    assert parsed_bg["sezione"] == "A"
    assert parsed_bg["foglio"] == 12
    assert parsed_bg["particella"] == "45"

    bs_html = """<html><body>
        <p>IT.AGE.PLA.B157B004200.12 and IT.AGE.MAP.B157B004200</p>
    </body></html>"""
    parsed_bs = parse_ade_getfeatureinfo_html(bs_html)
    assert parsed_bs["has_parcel"] is True
    assert parsed_bs["has_zoning"] is True
    assert parsed_bs["codice_belfiore"] == "B157"
    assert parsed_bs["sezione"] == "B"
    assert parsed_bs["foglio"] == 42
    assert parsed_bs["particella"] == "12"

    # Multi-feature HTML (FEATURE_COUNT=5): FIRST feature must win, NOT be overwritten by second!
    multi_html = """<html><body>
    <table>
        <tr><th>InspireId localId</th><td>IT.AGE.PLA.F205_038900.97</td></tr>
        <tr><th>NationalCadastralReference</th><td>F205_038900.97</td></tr>
    </table>
    <table>
        <tr><th>InspireId localId</th><td>IT.AGE.PLA.F205_038900.98</td></tr>
        <tr><th>NationalCadastralReference</th><td>F205_038900.98</td></tr>
    </table>
    </body></html>"""
    parsed_multi = parse_ade_getfeatureinfo_html(multi_html)
    assert parsed_multi["particella"] == "97"
    assert parsed_multi["national_cadastral_ref"] == "F205_038900.97"
    assert parsed_multi["inspire_local_id"] == "IT.AGE.PLA.F205_038900.97"


@pytest.mark.asyncio
async def test_catasto_road_offset_outage_marks_unavailable_and_skips_cache(
    http_client: HttpClient,
    db: Database,
) -> None:
    """TM-17: Road-offset HTTP/WMS outage must mark ade_wms_unavailable and skip 30-day caching instead of caching zoning_only=True."""
    svc = CatastoService(http_client, db)
    calls = {"n": 0}

    def _center_then_503(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(200, text=ADE_ZONING_ONLY_HTML, headers={"content-type": "text/html"})
        return httpx.Response(503, text="AdE WMS down")

    with respx.mock:
        respx.get(ADE_WMS_URL).mock(side_effect=_center_then_503)
        respx.get(f"{RL_CATASTO_BASE_URL}/16/query").mock(return_value=httpx.Response(200, json={"features": []}))
        respx.get(f"{RL_CATASTO_BASE_URL}/17/query").mock(return_value=httpx.Response(200, json={"features": []}))

        info = await svc.lookup_parcel(45.46900, 9.19100)
        assert info.zoning_only is False
        assert "ade_wms_unavailable" in info.degraded_features

    # Next call must NOT hit cache -> invokes AdE WMS again!
    with respx.mock:
        retry_route = respx.get(ADE_WMS_URL).mock(
            return_value=httpx.Response(200, text=ADE_SCALA_HTML, headers={"content-type": "text/html"})
        )
        respx.get(f"{RL_CATASTO_BASE_URL}/16/query").mock(return_value=httpx.Response(200, json={"features": []}))
        respx.get(f"{RL_CATASTO_BASE_URL}/17/query").mock(return_value=httpx.Response(200, json={"features": []}))

        info2 = await svc.lookup_parcel(45.46900, 9.19100)
        assert retry_route.called
        assert info2.particella == "97"


@pytest.mark.asyncio
async def test_catasto_arcgis_multipolygon_and_rl_attribution_only_when_matched(
    http_client: HttpClient,
    db: Database,
) -> None:
    """TM-17: Clockwise ArcGIS exterior rings build MultiPolygon; geometry_updated_at & rl_catasto attribution only set on RL match."""
    from case_lombardia_mcp.lombardia import ATTRIBUTIONS
    from case_lombardia_mcp.territorial.catasto import _arcgis_rings_to_geojson

    # Two clockwise exterior rings + one CCW hole inside exterior 1
    ext1_cw = [[9.0, 45.0], [9.0, 45.1], [9.1, 45.1], [9.1, 45.0], [9.0, 45.0]]
    hole1_ccw = [[9.02, 45.02], [9.08, 45.02], [9.08, 45.08], [9.02, 45.08], [9.02, 45.02]]
    ext2_cw = [[9.2, 45.0], [9.2, 45.1], [9.3, 45.1], [9.3, 45.0], [9.2, 45.0]]

    multi = _arcgis_rings_to_geojson({"rings": [ext1_cw, hole1_ccw, ext2_cw]})
    assert multi is not None
    assert multi["type"] == "MultiPolygon"
    assert len(multi["coordinates"]) == 2
    assert multi["coordinates"][0] == [list(reversed(ext1_cw)), list(reversed(hole1_ccw))]
    assert multi["coordinates"][1] == [list(reversed(ext2_cw))]

    poly_with_hole = _arcgis_rings_to_geojson({"rings": [ext1_cw, hole1_ccw]})
    assert poly_with_hole is not None
    assert poly_with_hole["type"] == "Polygon"
    assert poly_with_hole["coordinates"] == [list(reversed(ext1_cw)), list(reversed(hole1_ccw))]

    # When zoning_only=True, RL was never used -> geometry_updated_at is None and rl_catasto not in attributions
    svc = CatastoService(http_client, db)
    with respx.mock:
        respx.get(ADE_WMS_URL).mock(
            return_value=httpx.Response(200, text=ADE_ZONING_ONLY_HTML, headers={"content-type": "text/html"})
        )
        info_z = await svc.lookup_parcel(45.47100, 9.19200)
        assert info_z.zoning_only is True
        assert info_z.geometry_updated_at is None
        assert ATTRIBUTIONS["rl_catasto"] not in info_z.attributions


@pytest.mark.asyncio
async def test_omi_local_db_before_geopoi_and_never_stores_belfiore_as_comune(
    http_client: HttpClient,
    db: Database,
) -> None:
    """TM-5 & DRIFT-12: Check local DB quotations for cod_cat before live geopoi_omi; never store Belfiore code as comune."""
    catasto = CatastoService(http_client, db)
    svc = OmiService(http_client, db, catasto=catasto)

    # Pre-load quotations into local DB
    await db.replace_omi_quotations(
        "20261",
        [
            {
                "semestre": "20261",
                "codice_catastale": "F704",
                "codice_istat": "108033",
                "comune": "MONZA",
                "provincia": "MB",
                "zona": "B1",
                "destinazione": "Residenziale",
                "tipologia": "Abitazioni civili",
                "stato_conservativo": "NORMALE",
                "stato_prevalente": True,
                "compr_min": 3600.0,
                "compr_max": 4800.0,
                "loc_min": 12.5,
                "loc_max": 16.5,
            }
        ],
    )

    with respx.mock:
        for prov in ("MI", "BG", "LC", "CO", "LO", "PV", "VA"):
            respx.get(f"{OMI_PORTALE_BASE}/perimetri/{prov}.geojson.gz").mock(
                return_value=httpx.Response(503)
            )
        respx.get(ADE_WMS_URL).mock(
            return_value=httpx.Response(200, text=ADE_MONZA_ZONING_HTML, headers={"content-type": "text/html"})
        )
        geopoi_route = respx.get(f"{ADE_GEOPOI_BASE}/zoneomi.php").mock(
            return_value=httpx.Response(200, json=[])
        )

        val = await svc.get_valuation(lat=45.5840, lon=9.2730, asking_price_eur=420_000, sqm=100)
        assert not geopoi_route.called
        assert val.codice_catastale == "F704"
        assert val.comune == "MONZA"
        assert val.omi_mid_eur_sqm == pytest.approx(4200.0)

    # Live geopoi_omi upsert must NEVER store Belfiore code 'E507' in comune column
    with respx.mock:
        respx.get(f"{ADE_GEOPOI_BASE}/zoneomi.php").mock(
            side_effect=lambda req: (
                httpx.Response(200, json=[{"SEMESTRE": "20261"}])
                if req.url.params.get("richiesta") == "5"
                else httpx.Response(
                    200,
                    json=[{"LINK_ZONA": "LC00001001", "FASCIA": "B", "ZONA": "B1", "DIZIONE": "CENTRO"}],
                )
            )
        )
        respx.get(f"{ADE_GEOPOI_BASE}/stampaomi.php").mock(
            return_value=httpx.Response(200, text=SAMPLE_STAMPAOMI_HTML, headers={"content-type": "text/html"})
        )
        await svc._fetch_ade_geopoi_omi("E507", zona="B1", semestre="20261")
        rows = await db.query_omi_quotations(codice_catastale="E507")
        assert len(rows) >= 1
        assert all(r["comune"] != "E507" for r in rows)


@pytest.mark.asyncio
async def test_omi_historical_semestre_does_not_pin_default_and_never_mixes_semesters(
    http_client: HttpClient,
    db: Database,
) -> None:
    """TM-6: Requesting historical semestre='20251' must not pin omi_quotations meta; semestre=None never mixes semesters."""
    svc = OmiService(http_client, db)
    csv_20251 = SAMPLE_OMI_CSV.replace("20261", "20251").replace("8700,11400", "7000,9000")

    with respx.mock:
        respx.get(f"{OMI_PORTALE_BASE}/stato.json").mock(
            return_value=httpx.Response(200, json={"ultimo_semestre_pubblicato": "20261"})
        )
        respx.get(f"{OMI_PORTALE_BASE}/quotazioni/OMI_20251.csv.gz").mock(
            return_value=httpx.Response(200, content=_gz_bytes(csv_20251))
        )
        respx.get(f"{OMI_PORTALE_BASE}/quotazioni/OMI_20261.csv.gz").mock(
            return_value=httpx.Response(200, content=_gz_bytes(SAMPLE_OMI_CSV))
        )

        # Request historical 20251 first
        val_old = await svc.get_valuation(
            comune="Milano", zona="B12", semestre="20251", asking_price_eur=800_000, sqm=100
        )
        assert val_old.semestre == "20251"
        assert val_old.omi_mid_eur_sqm == pytest.approx(8000.0)
        assert await db.get_dataset_meta("omi_quotations") is None
        assert await db.get_dataset_meta("omi_quotations:20251") is not None

        # Default call (semestre=None) must still load latest 20261 (NOT pinned to 20251!)
        val_new = await svc.get_valuation(
            comune="Milano", zona="B12", asking_price_eur=1_005_000, sqm=100
        )
        assert val_new.semestre == "20261"
        assert val_new.omi_mid_eur_sqm == pytest.approx(10050.0)
        meta = await db.get_dataset_meta("omi_quotations")
        assert meta is not None
        assert meta["value"] == "20261"

    # Now DB has BOTH 20251 and 20261 rows; simulate stale meta + mirror down so fallback queries semestre=None
    await db._run_write(lambda conn: conn.execute("DELETE FROM dataset_meta WHERE key = 'omi_quotations'"))
    with respx.mock:
        respx.get(f"{OMI_PORTALE_BASE}/stato.json").mock(return_value=httpx.Response(503))
        respx.get(f"{OMI_PORTALE_BASE}/quotazioni/OMI_20261.csv.gz").mock(return_value=httpx.Response(503))
        val_fallback = await svc.get_valuation(
            comune="Milano", zona="B12", asking_price_eur=1_005_000, sqm=100
        )
        assert val_fallback.semestre == "20261"
        assert val_fallback.omi_mid_eur_sqm == pytest.approx(10050.0)
        assert len(val_fallback.bands) == 2  # only 20261 rows, NOT 4 mixed rows!


@pytest.mark.asyncio
async def test_omi_milano_ckan_freshness_bbox_guard_and_mi_meta_isolation(
    http_client: HttpClient,
    db: Database,
) -> None:
    """TM-7: CKAN F205 rows must not poison ensure_province_zones_loaded('MI'); second Milano call still flags CKAN; Monza skips CKAN."""
    from case_lombardia_mcp.lombardia import ATTRIBUTIONS

    svc = OmiService(http_client, db)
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
        respx.get(f"{OMI_PORTALE_BASE}/stato.json").mock(
            return_value=httpx.Response(200, json={"ultimo_semestre_pubblicato": "20261"})
        )
        respx.get(f"{OMI_PORTALE_BASE}/quotazioni/OMI_20261.csv.gz").mock(
            return_value=httpx.Response(200, content=_gz_bytes(SAMPLE_OMI_CSV))
        )
        respx.get(f"{OMI_PORTALE_BASE}/perimetri/MI.geojson.gz").mock(return_value=httpx.Response(503))
        for other in ("BG", "LC", "CO", "LO", "PV", "VA"):
            respx.get(f"{OMI_PORTALE_BASE}/perimetri/{other}.geojson.gz").mock(
                return_value=httpx.Response(503)
            )
        ckan_route = respx.get(MILANO_CKAN_GEOJSON_URL).mock(
            return_value=httpx.Response(200, json=ckan_geojson)
        )

        # Call 1: Milano Duomo loads CKAN once
        val1 = await svc.get_valuation(lat=45.4641, lon=9.1919)
        assert val1.match_method == "milano_ckan_polygon"
        assert "omi_milano_ckan_fallback" in val1.degraded_features
        assert ATTRIBUTIONS["milano_ckan"] in val1.attributions
        assert ckan_route.call_count == 1

        # ensure_province_zones_loaded("MI") must STILL return False while MI mirror is 503!
        assert await svc.ensure_province_zones_loaded("MI", "20261") is False

        # Call 2: Milano Duomo must STILL report CKAN fallback + attribution and NOT re-download CKAN!
        val2 = await svc.get_valuation(lat=45.4641, lon=9.1919)
        assert val2.match_method == "milano_ckan_polygon"
        assert "omi_milano_ckan_fallback" in val2.degraded_features
        assert ATTRIBUTIONS["milano_ckan"] in val2.attributions
        assert ckan_route.call_count == 1

    # Point outside Milano bbox (Monza 45.584, 9.273) must NEVER call CKAN
    await db._run_write(lambda conn: conn.execute("DELETE FROM dataset_meta WHERE key = 'omi_zones:F205_ckan'"))
    with respx.mock:
        for prov in ("MI", "BG", "LC", "CO", "LO", "PV", "VA"):
            respx.get(f"{OMI_PORTALE_BASE}/perimetri/{prov}.geojson.gz").mock(
                return_value=httpx.Response(503)
            )
        ckan_monza = respx.get(MILANO_CKAN_GEOJSON_URL).mock(return_value=httpx.Response(200, json=ckan_geojson))
        respx.get(ADE_WMS_URL).mock(
            return_value=httpx.Response(200, text=ADE_MONZA_ZONING_HTML, headers={"content-type": "text/html"})
        )
        await svc.get_valuation(lat=45.5840, lon=9.2730)
        assert not ckan_monza.called


def test_omi_parse_it_float_thousands_and_nested_stampaomi_tables() -> None:
    """TM-8: '8.700' parses to 8700.0 (not 8.7); nested layout tables in stampaomi HTML never duplicate bands."""
    from case_lombardia_mcp.territorial.omi import _parse_it_float, parse_stampaomi_html

    assert _parse_it_float("8.700") == pytest.approx(8700.0)
    assert _parse_it_float("1.250.000") == pytest.approx(1_250_000.0)
    assert _parse_it_float("26.0") == pytest.approx(26.0)
    assert _parse_it_float("12,5") == pytest.approx(12.5)
    assert _parse_it_float("1.234,56") == pytest.approx(1234.56)

    nested_html = """<html><body>
    <table><tr><td>
        <table>
            <tr>
                <td>Abitazioni civili</td><td>NORMALE</td>
                <td>8.700</td><td>11.400</td><td>L</td>
                <td>26,0</td><td>35,0</td><td>L</td>
            </tr>
        </table>
    </td></tr></table>
    </body></html>"""
    bands = parse_stampaomi_html(nested_html)
    assert len(bands) == 1
    assert bands[0].compr_min == pytest.approx(8700.0)
    assert bands[0].compr_max == pytest.approx(11400.0)
    assert bands[0].loc_min == pytest.approx(26.0)
    assert bands[0].loc_max == pytest.approx(35.0)


@pytest.mark.asyncio
async def test_omi_contract_type_rent_fairness_and_strict_destinazione_tipologia(
    http_client: HttpClient,
    db: Database,
) -> None:
    """TM-9 & CORE-2: Rent fairness uses loc_min/loc_max; explicit missing destinazione/tipologia returns None instead of substituting."""
    facade = TerritorialService(http_client, db)
    with respx.mock:
        respx.get(f"{OMI_PORTALE_BASE}/stato.json").mock(
            return_value=httpx.Response(200, json={"ultimo_semestre_pubblicato": "20261"})
        )
        respx.get(f"{OMI_PORTALE_BASE}/quotazioni/OMI_20261.csv.gz").mock(
            return_value=httpx.Response(200, content=_gz_bytes(SAMPLE_OMI_CSV))
        )

        # Rent valuation for Monza B1: loc_min=12.5, loc_max=16.5 -> mid=14.5 €/m²/month
        rent_val = await facade.get_valuation(
            comune="Monza",
            zona="B1",
            contract_type="rent",
            asking_price_eur=1450.0,
            sqm=100.0,
        )
        assert rent_val.contract_type == "rent"
        assert rent_val.asking_price_per_sqm == pytest.approx(14.5)
        assert rent_val.omi_mid_eur_sqm == pytest.approx(14.5)
        assert rent_val.fair_price_ratio == pytest.approx(1.0)
        assert rent_val.fairness_verdict == "fair"

        # Explicit missing destinazione -> must NOT silently fall back to Residenziale!
        miss_dest = await facade.get_valuation(
            comune="Monza",
            zona="B1",
            destinazione="Commerciale",
            asking_price_eur=420_000,
            sqm=100,
        )
        assert miss_dest.asking_price_per_sqm == pytest.approx(4200.0)
        assert miss_dest.omi_mid_eur_sqm is None
        assert miss_dest.fair_price_ratio is None
        assert miss_dest.fairness_verdict is None

        # Explicit missing tipologia -> must NOT silently fall back to Abitazioni civili!
        miss_tip = await facade.get_valuation(
            comune="Monza",
            zona="B1",
            tipologia="Box",
            asking_price_eur=420_000,
            sqm=100,
        )
        assert miss_tip.asking_price_per_sqm == pytest.approx(4200.0)
        assert miss_tip.omi_mid_eur_sqm is None
        assert miss_tip.fair_price_ratio is None
        assert miss_tip.fairness_verdict is None


@pytest.mark.asyncio
async def test_omi_candidate_province_loop_breaks_on_first_match(
    http_client: HttpClient,
    db: Database,
) -> None:
    """TM-19: Stop loading candidate provinces immediately once _match_zone_in_db matches."""
    svc = OmiService(http_client, db)
    # Point (45.55, 9.52) falls in overlapping MI + BG bboxes; MI is checked first and matches -> BG must NOT be called!
    mi_geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"codice_catastale": "F704", "zona": "B1", "comune": "MONZA"},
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
            return_value=httpx.Response(200, content=_gz_bytes(json.dumps(mi_geojson)))
        )
        bg_route = respx.get(f"{OMI_PORTALE_BASE}/perimetri/BG.geojson.gz").mock(
            return_value=httpx.Response(
                200,
                content=_gz_bytes(json.dumps({"type": "FeatureCollection", "features": []})),
            )
        )

        val = await svc.get_valuation(lat=45.55, lon=9.52)
        assert val.codice_catastale == "F704"
        assert mi_route.called
        assert not bg_route.called


@pytest.mark.asyncio
async def test_arcgis_http200_error_body_never_cached(
    http_client: HttpClient,
    db: Database,
) -> None:
    """TM-2 & R3T-16: HTTP 200 ArcGIS {'error': ...} responses are never cached and dead _valid_arcgis_json is removed."""
    import case_lombardia_mcp.territorial.catasto as catasto_mod
    import case_lombardia_mcp.territorial.hydro as hydro_mod
    import case_lombardia_mcp.territorial.seismic as seismic_mod

    for mod in (catasto_mod, hydro_mod, seismic_mod):
        assert not hasattr(mod, "_valid_arcgis_json")

    err_payload = {"error": {"code": 500, "message": "Service failed"}}

    # 1. Seismic HTTP 200 ArcGIS error is not cached and retries on next call
    svc = SeismicService(http_client, db)
    with respx.mock:
        respx.get(RL_PERIC_SISMICA_IDENTIFY_URL).mock(return_value=httpx.Response(200, json=err_payload))
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(return_value=httpx.Response(200, json=err_payload))
        r1 = await svc.assess_seismic(lat=45.4800, lon=9.1900)
        assert "rl_peric_sismica_unavailable" in r1.degraded_features
        assert "rl_attestato_seismic_unavailable" in r1.degraded_features

    with respx.mock(assert_all_called=True) as mock:
        mock.get(RL_PERIC_SISMICA_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200,
                json={"results": [{"layerId": 0, "attributes": {"Classify.Pixel Value": "0.055"}}]},
            )
        )
        mock.get(RL_ATTESTATO_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200,
                json={"results": [{"layerId": 64, "attributes": {"zona_sism": "Zona 3", "COD_ISTAT": "015146"}}]},
            )
        )
        r2 = await svc.assess_seismic(lat=45.4800, lon=9.1900)
        assert r2.ag_point == pytest.approx(0.055)
        assert r2.zona_sismica == "3"

    # 2. Hydro HTTP 200 ArcGIS error is not cached and retries on next call
    hydro = HydroService(http_client, db)
    with respx.mock:
        respx.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            return_value=httpx.Response(503)
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(return_value=httpx.Response(200, json=err_payload))
        respx.get(IDROGEO_WMS_URL).mock(return_value=httpx.Response(503))
        h1 = await hydro.assess_hydro(45.4810, 9.1910)
        assert "rl_attestato_unavailable" in h1.degraded_features

    with respx.mock(assert_all_called=True) as mock:
        mock.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            return_value=httpx.Response(
                200,
                json={
                    "cod_com": 15146,
                    "nome_com": "Milano",
                    "pericolosita_idraulica": None,
                    "pericolosita_frane": None,
                    "elenco_frane": [],
                    "elenco_eventi": [],
                },
            )
        )
        mock.get(f"{IDROGEO_BASE_URL}/pir/comuni/015146").mock(return_value=httpx.Response(200, json={}))
        mock.get(RL_ATTESTATO_IDENTIFY_URL).mock(return_value=httpx.Response(200, json={"results": []}))
        h2 = await hydro.assess_hydro(45.4810, 9.1910)
        assert "rl_attestato_unavailable" not in h2.degraded_features

    # 3. Catasto HTTP 200 ArcGIS error is not cached and retries on next call
    catasto = CatastoService(http_client, db)
    with respx.mock:
        respx.get(ADE_WMS_URL).mock(
            return_value=httpx.Response(200, text=ADE_SCALA_HTML, headers={"content-type": "text/html"})
        )
        respx.get(f"{RL_CATASTO_BASE_URL}/16/query").mock(return_value=httpx.Response(200, json=err_payload))
        respx.get(f"{RL_CATASTO_BASE_URL}/17/query").mock(return_value=httpx.Response(200, json=err_payload))
        c1 = await catasto.lookup_parcel(45.4820, 9.1920)
        assert "rl_catasto_unavailable" in c1.degraded_features

    with respx.mock(assert_all_called=True) as mock:
        mock.get(ADE_WMS_URL).mock(
            return_value=httpx.Response(200, text=ADE_SCALA_HTML, headers={"content-type": "text/html"})
        )
        mock.get(f"{RL_CATASTO_BASE_URL}/16/query").mock(return_value=httpx.Response(200, json={"features": []}))
        mock.get(f"{RL_CATASTO_BASE_URL}/17/query").mock(return_value=httpx.Response(200, json={"features": []}))
        c2 = await catasto.lookup_parcel(45.4820, 9.1920)
        assert "rl_catasto_unavailable" not in c2.degraded_features


@pytest.mark.asyncio
async def test_seismic_istat_normalization_ag_bounds_zona_normalization_and_token_matching(
    http_client: HttpClient,
    db: Database,
) -> None:
    """TM-13 & TM-14: Normalize ISTAT/zona_sism, bound ag_point to [0, 2.0], whole-token comune matching with ambiguity rejection."""
    from case_lombardia_mcp.territorial.seismic import _match_bundled_comune

    # TM-14: raw character substring 'Com' must NOT match 'Como', ambiguous 'San Giorgio' without provincia -> None
    assert _match_bundled_comune("Com") is None
    assert _match_bundled_comune("San Giorgio") is None
    sg_mi = _match_bundled_comune("San Giorgio", provincia="MI")
    assert sg_mi is not None
    assert "San Giorgio" in sg_mi["comune"]

    svc = SeismicService(http_client, db)
    with respx.mock:
        respx.get(RL_PERIC_SISMICA_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200,
                json={"results": [{"layerId": 0, "attributes": {"Classify.Pixel Value": "-3.4e38"}}]},
            )
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "layerId": 64,
                            "attributes": {
                                "zona_sism": "Zona 3",
                                "COMUNE": "Comune Inesistente",
                                "COD_ISTAT": "03015146",
                            },
                        }
                    ]
                },
            )
        )
        # Empty/whitespace cod_istat must NOT become '000000'; 8-digit RL ISTAT '03015146' -> '015146'
        res = await svc.assess_seismic(lat=45.4641, lon=9.1919, cod_istat="   ")
        assert res.ag_point is None  # -3.4e38 NoData sentinel rejected!
        assert res.cod_istat == "015146"
        assert res.zona_sismica == "3"

    # Also test float zona_sism (3.0 -> '3') and negative NoData (-9999) when DPC row is absent
    with respx.mock:
        respx.get(RL_PERIC_SISMICA_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200,
                json={"results": [{"layerId": 0, "attributes": {"Classify.Pixel Value": "-9999"}}]},
            )
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "layerId": 64,
                            "attributes": {"zona_sism": 3.0, "COD_ISTAT": "   "},
                        }
                    ]
                },
            )
        )
        res2 = await svc.assess_seismic(lat=45.4741, lon=9.1819, cod_istat="   ")
        assert res2.ag_point is None
        assert res2.cod_istat is None
        assert res2.zona_sismica == "3"
        assert res2.zona_descrizione is not None


@pytest.mark.asyncio
async def test_catasto_rl_sr_fallback_4326_and_32632_conversion(
    http_client: HttpClient,
    db: Database,
) -> None:
    """CatastoService retries inSR=4326/outSR=4326 then inSR=32632/outSR=32632 when 32632->4326 errors."""
    svc = CatastoService(http_client, db)
    ade_html = """<html><body><table>
        <tr><th>NationalCadastralReference</th><td>F205_038900.97</td></tr>
    </table></body></html>"""

    # Case 1: inSR=32632/outSR=4326 returns ArcGIS error -> inSR=4326/outSR=4326 fallback succeeds
    seen_sr: list[tuple[str, str]] = []

    def _rl_handler_4326(request: httpx.Request) -> httpx.Response:
        in_sr = request.url.params.get("inSR", "")
        out_sr = request.url.params.get("outSR", "")
        seen_sr.append((in_sr, out_sr))
        if (in_sr, out_sr) == ("32632", "4326"):
            return httpx.Response(200, json={"error": {"code": 400, "message": "Failed to execute query."}})
        return httpx.Response(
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
                            "Shape_Area": 6327.5,
                            "Shape_Length": 357.8,
                        },
                        "geometry": {
                            "rings": [[[9.188, 45.467], [9.190, 45.467], [9.190, 45.468], [9.188, 45.467]]]
                        },
                    }
                ]
            },
        )

    with respx.mock:
        respx.get(ADE_WMS_URL).mock(
            return_value=httpx.Response(200, text=ade_html, headers={"content-type": "text/html"})
        )
        respx.get(f"{RL_CATASTO_BASE_URL}/16/query").mock(side_effect=_rl_handler_4326)

        info = await svc.lookup_parcel(45.46745, 9.18955, provincia="MI")
        assert seen_sr == [("32632", "4326"), ("4326", "4326")]
        assert info.rl_layer_used == 16
        assert info.provincia == "MI"
        assert info.parcel_area_sqm == 6327.5
        assert info.geometry_updated_at == "2021-06-30"
        assert "rl_catasto_unavailable" not in info.degraded_features

    # Case 2: Both 32632->4326 and 4326->4326 error -> 32632->32632 fallback converts UTM rings to WGS84
    seen_sr_2: list[tuple[str, str]] = []

    def _rl_handler_32632(request: httpx.Request) -> httpx.Response:
        in_sr = request.url.params.get("inSR", "")
        out_sr = request.url.params.get("outSR", "")
        seen_sr_2.append((in_sr, out_sr))
        if (in_sr, out_sr) != ("32632", "32632"):
            return httpx.Response(200, json={"error": {"code": 400, "message": "Failed to execute query."}})
        return httpx.Response(
            200,
            json={
                "features": [
                    {
                        "attributes": {
                            "CODICE_BELFIORE": "F205",
                            "PROVINCIA": "MILANO",
                            "NOME_COMUNE": "MILANO",
                            "FOGLIO": 389,
                            "NUMERO": "97",
                            "Shape_Area": 6327.5,
                        },
                        "geometry": {
                            "rings": [
                                [
                                    [514800.0, 5034880.0],
                                    [514850.0, 5034880.0],
                                    [514850.0, 5034920.0],
                                    [514800.0, 5034880.0],
                                ]
                            ]
                        },
                    }
                ]
            },
        )

    with respx.mock:
        respx.get(ADE_WMS_URL).mock(
            return_value=httpx.Response(200, text=ade_html, headers={"content-type": "text/html"})
        )
        respx.get(f"{RL_CATASTO_BASE_URL}/16/query").mock(side_effect=_rl_handler_32632)

        info2 = await svc.lookup_parcel(45.46750, 9.18960, provincia="MI")
        assert seen_sr_2 == [("32632", "4326"), ("4326", "4326"), ("32632", "32632")]
        assert info2.rl_layer_used == 16
        assert info2.parcel_geometry_geojson is not None
        first_ring = info2.parcel_geometry_geojson["coordinates"][0]
        lon0, lat0 = first_ring[0]
        assert 9.15 <= lon0 <= 9.25
        assert 45.40 <= lat0 <= 45.55


@pytest.mark.asyncio
async def test_r2_1_territorial_cancelled_error_propagates(
    http_client: HttpClient,
    db: Database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2-1: asyncio.CancelledError propagates cleanly from TerritorialService, HydroService, and SeismicService."""

    async def _cancel(*args: Any, **kwargs: Any) -> Any:
        raise asyncio.CancelledError

    # 1. TerritorialService.assess_hazards(scope="all") — hydro cancelled
    terr = TerritorialService(http_client, db)

    async def _ok_seismic(*args: Any, **kwargs: Any) -> Any:
        from case_lombardia_mcp.models import SeismicHazard

        return SeismicHazard(lat=45.4642, lon=9.1900, zona_sismica="3")

    monkeypatch.setattr(terr.hydro, "assess_hydro", _cancel)
    monkeypatch.setattr(terr.seismic, "assess_seismic", _ok_seismic)
    with pytest.raises(asyncio.CancelledError):
        await terr.assess_hazards(45.4642, 9.1900, scope="all")

    # 1b. TerritorialService.assess_hazards(scope="all") — seismic cancelled
    terr2 = TerritorialService(http_client, db)

    async def _ok_hydro(*args: Any, **kwargs: Any) -> Any:
        from case_lombardia_mcp.models import HydroHazard

        return HydroHazard(lat=45.4642, lon=9.1900, risk_tier="low")

    monkeypatch.setattr(terr2.hydro, "assess_hydro", _ok_hydro)
    monkeypatch.setattr(terr2.seismic, "assess_seismic", _cancel)
    with pytest.raises(asyncio.CancelledError):
        await terr2.assess_hazards(45.4642, 9.1900, scope="all")

    # 2. HydroService.assess_hydro — IdroGEO or RL attestato cancelled (must NOT trigger WMS fallback!)
    hydro = HydroService(http_client, db)
    wms_called = False

    async def _track_wms(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        nonlocal wms_called
        wms_called = True
        return []

    async def _ok_rl(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        return []

    async def _ok_idrogeo(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(hydro, "_fetch_ispra_wms_fallback", _track_wms)
    monkeypatch.setattr(hydro, "_fetch_idrogeo_point", _cancel)
    monkeypatch.setattr(hydro, "_fetch_rl_attestato_hydro", _ok_rl)
    with pytest.raises(asyncio.CancelledError):
        await hydro.assess_hydro(45.4642, 9.1900)
    assert wms_called is False

    monkeypatch.setattr(hydro, "_fetch_idrogeo_point", _ok_idrogeo)
    monkeypatch.setattr(hydro, "_fetch_rl_attestato_hydro", _cancel)
    with pytest.raises(asyncio.CancelledError):
        await hydro.assess_hydro(45.4642, 9.1900)
    assert wms_called is False

    # 3. SeismicService._fetch_point_seismic / assess_seismic — either ArcGIS call cancelled
    seismic = SeismicService(http_client, db)

    async def _cancel_pga(url: str, *args: Any, **kwargs: Any) -> Any:
        if url == RL_PERIC_SISMICA_IDENTIFY_URL:
            raise asyncio.CancelledError
        return {"results": []}

    monkeypatch.setattr(seismic.http, "get_json", _cancel_pga)
    with pytest.raises(asyncio.CancelledError):
        await seismic.assess_seismic(lat=45.4642, lon=9.1900)

    async def _cancel_att(url: str, *args: Any, **kwargs: Any) -> Any:
        if url == RL_ATTESTATO_IDENTIFY_URL:
            raise asyncio.CancelledError
        return {"results": []}

    monkeypatch.setattr(seismic.http, "get_json", _cancel_att)
    with pytest.raises(asyncio.CancelledError):
        await seismic.assess_seismic(lat=45.4642, lon=9.1900)


@pytest.mark.asyncio
async def test_rl_attestato_live_identify_field_aliases_hydro_and_seismic(
    http_client: HttpClient,
    db: Database,
) -> None:
    """Verify live RL attestato_territorio_master /identify Italian field aliases & item.value fallback."""
    # 1. Hydro: exact live /identify payloads for Layer 4 (PGRA Flood) and Layer 10 (Classe fattibilità)
    hydro = HydroService(http_client, db)
    with respx.mock:
        respx.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            side_effect=httpx.ReadTimeout("idrogeo slow")
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "layerId": 4,
                            "layerName": "Dir. alluvioni - Aree allagabili sul reticolo principale",
                            "value": "M",
                            "attributes": {
                                "OBJECTID": "41",
                                "Shape": "Polygon",
                                "Scenario di rischio": "M",
                            },
                        },
                        {
                            "layerId": 10,
                            "layerName": "Classe fattibilità geologica",
                            "value": "classe 2",
                            "attributes": {
                                "OBJECTID": "96449",
                                "Shape": "Polygon",
                                "Classe fattibilità": "classe 2",
                                "Info classe di fattibilità": "fattibilita' con modeste limitazioni",
                                "Problematica geologica": "non specificata",
                            },
                        },
                    ]
                },
            )
        )
        h_res = await hydro.assess_hydro(45.4890, 9.2560, radius_meter=150)
        assert h_res.flood_hazard_levels == ["P2"]
        assert h_res.max_flood_level == "P2"
        assert h_res.classe_fattibilita_geologica == "classe 2"
        assert h_res.classe_fattibilita_info == "fattibilita' con modeste limitazioni"
        assert h_res.risk_tier == "high"

    # 1b. Hydro Layer 7 where item.value is basin ('ADDA') while attributes has 'Scenario di rischio': 'H'/'L'
    with respx.mock:
        respx.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            side_effect=httpx.ReadTimeout("idrogeo slow")
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "layerId": 7,
                            "layerName": "Dir. alluvioni - Aree allagabili aree costiere lacuali",
                            "value": "ADDA",
                            "attributes": {"Scenario di rischio": "H"},
                        },
                        {
                            "layerId": 7,
                            "layerName": "Dir. alluvioni - Aree allagabili aree costiere lacuali",
                            "value": "ADDA",
                            "attributes": {"Scenario di rischio": "L"},
                        },
                    ]
                },
            )
        )
        h_blevio = await hydro.assess_hydro(45.8390, 9.1010, radius_meter=200)
        assert h_blevio.flood_hazard_levels == ["P1", "P3"]
        assert h_blevio.max_flood_level == "P3"
        assert h_blevio.risk_tier == "very_high"

    # 2. Seismic: exact live /identify payloads for Layer 64 (Zona sismica) and Layer 65 (PSL)
    seismic = SeismicService(http_client, db)
    with respx.mock:
        respx.get(RL_PERIC_SISMICA_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200,
                json={"results": [{"attributes": {"Classify.Pixel Value": "0.0546"}}]},
            )
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "layerId": 64,
                            "layerName": "Zona sismica",
                            "value": "3",
                            "attributes": {"OBJECTID": "2", "Zona sismica": "3"},
                        },
                        {
                            "layerId": 65,
                            "layerName": "Pericolosità sismica locale",
                            "value": "Z4a",
                            "attributes": {
                                "OBJECTID": "31548",
                                "Effetti scenario": "amplificazioni litologiche e geometriche",
                            },
                        },
                    ]
                },
            )
        )
        s_res = await seismic.assess_seismic(lat=45.4642, lon=9.1900)
        assert s_res.zona_sismica == "3"
        assert "amplificazioni litologiche e geometriche" in s_res.local_amplification
        assert "Z4a" in s_res.local_amplification


# ---------------------------------------------------------------------------
# Round 3 regression tests (R3D-1, R3D-7, R3T-4..R3T-13, R3T-16)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r3_omi_blank_guards_province_norm_and_istat_norm(
    http_client: HttpClient,
    db: Database,
) -> None:
    """R3D-1 & R3D-7: Whitespace-only location params rejected; provincia normalized via resolve_province; ISTAT normalized on CSV ingest."""
    svc = OmiService(http_client, db)

    # Blank comune / codice_catastale must raise ValueError BEFORE querying DB
    with pytest.raises(ValueError, match="comune or codice_catastale"):
        await svc.get_valuation(comune="   ", codice_catastale="  ")
    with pytest.raises(ValueError, match="comune or codice_catastale"):
        await svc.get_valuation(comune="\t\n")

    # R3D-7: unpadded/RL-prefixed ISTAT in CSV is normalized on ingest
    csv_unpadded = "\n".join(
        [
            "semestre,codice_istat,codice_catastale,comune,sigla_provincia,zona,link_zona,fascia,"
            "descrizione_zona,destinazione,tipologia,stato_conservativo,compravendita_min,"
            "compravendita_max,superficie_compravendita,locazione_min,locazione_max,superficie_locazione",
            "20261,03015146,F205,MILANO,MI,B12,MI00003228,B,DUOMO,Residenziale,"
            "Abitazioni civili,NORMALE,8700,11400,L,26.0,35.0,L",
            "20261,000000,F704,MONZA,MB,B1,MI00004001,B,CENTRO,Residenziale,"
            "Abitazioni civili,NORMALE,3600,4800,L,12.5,16.5,L",
        ]
    )
    with respx.mock:
        respx.get(f"{OMI_PORTALE_BASE}/stato.json").mock(
            return_value=httpx.Response(200, json={"ultimo_semestre_pubblicato": "20261"})
        )
        respx.get(f"{OMI_PORTALE_BASE}/quotazioni/OMI_20261.csv.gz").mock(
            return_value=httpx.Response(200, content=_gz_bytes(csv_unpadded))
        )
        sem, ok = await svc.ensure_quotations_loaded()
        assert sem == "20261"
        assert ok is True

    mi_rows = await db.query_omi_quotations(codice_catastale="F205")
    assert len(mi_rows) == 1
    assert mi_rows[0]["codice_istat"] == "015146"
    mb_rows = await db.query_omi_quotations(codice_catastale="F704")
    assert len(mb_rows) == 1
    assert mb_rows[0]["codice_istat"] is None

    # R3D-1: provincia full name normalized via resolve_province; blank zona/provincia stripped to None
    val = await svc.get_valuation(
        comune="Monza",
        provincia="Monza e della Brianza",
        zona="   ",
    )
    assert val.provincia == "MB"
    assert val.prov_omi == "MI"
    assert val.zona is None

    # Unmatched lookup still preserves normalized provincia sigla (not raw full name!)
    val_miss = await svc.get_valuation(
        comune="Comune Sconosciuto",
        provincia="Milano",
    )
    assert val_miss.provincia == "MI"
    assert val_miss.prov_omi == "MI"

    # Blank provincia string does not raise ValueError("Unknown Lombardia province code: ''")
    val_blank_prov = await svc.get_valuation(comune="Milano", provincia="   ", zona="B12")
    assert val_blank_prov.codice_catastale == "F205"


@pytest.mark.asyncio
async def test_r3_omi_ckan_vs_mi_state_machine(
    http_client: HttpClient,
    db: Database,
) -> None:
    """R3T-4: CKAN checks F205 existence, never overwrites fresh full MI, and always flags CKAN polygons."""
    from case_lombardia_mcp.lombardia import ATTRIBUTIONS

    svc = OmiService(http_client, db)
    mi_full_geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"codice_catastale": "F205", "zona": "B12", "comune": "MILANO"},
                "geometry": _square_polygon(9.18, 45.46, 9.20, 45.47),
            }
        ],
    }
    ckan_geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"CODZONA": "B99", "FASCIA": "B", "DESCRIZIONE": "CKAN OLD"},
                "geometry": _square_polygon(9.10, 45.40, 9.25, 45.52),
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
            return_value=httpx.Response(200, content=_gz_bytes(json.dumps(mi_full_geojson)))
        )
        for other in ("BG", "LC", "CO", "LO", "PV", "VA"):
            respx.get(f"{OMI_PORTALE_BASE}/perimetri/{other}.geojson.gz").mock(
                return_value=httpx.Response(
                    200,
                    content=_gz_bytes(json.dumps({"type": "FeatureCollection", "features": []})),
                )
            )
        ckan_route = respx.get(MILANO_CKAN_GEOJSON_URL).mock(
            return_value=httpx.Response(200, json=ckan_geojson)
        )
        respx.get(ADE_WMS_URL).mock(return_value=httpx.Response(503))

        # 1) Fresh MI loaded; point in Milano bbox outside B12 polygon with codice_catastale="F205"
        # must NOT invoke CKAN or overwrite fresh MI F205 polygons!
        await svc.get_valuation(lat=45.4200, lon=9.1500, codice_catastale="F205")
        assert not ckan_route.called
        assert await db.get_omi_zone("F205", "B12") is not None
        assert await db.get_omi_zone("F205", "B99") is None

    # 2) If omi_zones:F205_ckan meta is fresh but F205 rows were deleted, _load_milano_ckan_zones must re-fetch!
    await db.set_dataset_meta("omi_zones:F205_ckan", "20261")
    await db._run_write(lambda conn: conn.execute("DELETE FROM omi_zones WHERE codice_catastale = 'F205'"))
    with respx.mock(assert_all_called=True) as mock:
        ckan_refetch = mock.get(MILANO_CKAN_GEOJSON_URL).mock(
            return_value=httpx.Response(200, json=ckan_geojson)
        )
        ok = await svc._load_milano_ckan_zones("20261")
        assert ok is True
        assert ckan_refetch.call_count == 1
        assert await db.get_omi_zone("F205", "B99") is not None

    # 3) Even when omi_zones:MI meta exists (so loaded_ok['MI'] is True), CKAN polygons loaded AFTER mi_meta
    # MUST still report match_method='milano_ckan_polygon', 'omi_milano_ckan_fallback', and ATTRIBUTIONS['milano_ckan']!
    val_ckan = await svc.get_valuation(lat=45.4641, lon=9.1919)
    assert val_ckan.zona == "B99"
    assert val_ckan.match_method == "milano_ckan_polygon"
    assert "omi_milano_ckan_fallback" in val_ckan.degraded_features
    assert ATTRIBUTIONS["milano_ckan"] in val_ckan.attributions

    # 4) Once full MI reloads (force=True), replace_omi_zones_for_province deletes omi_zones:F205_ckan
    # and subsequent lookup reports clean match_method='polygon' without CKAN attribution.
    with respx.mock:
        respx.get(f"{OMI_PORTALE_BASE}/perimetri/MI.geojson.gz").mock(
            return_value=httpx.Response(200, content=_gz_bytes(json.dumps(mi_full_geojson)))
        )
        assert await svc.ensure_province_zones_loaded("MI", "20261", force=True) is True
        assert await db.get_dataset_meta("omi_zones:F205_ckan") is None

    val_full = await svc.get_valuation(lat=45.4641, lon=9.1919)
    assert val_full.zona == "B12"
    assert val_full.match_method == "polygon"
    assert "omi_milano_ckan_fallback" not in val_full.degraded_features
    assert ATTRIBUTIONS["milano_ckan"] not in val_full.attributions


@pytest.mark.asyncio
async def test_r3_omi_geopoi_destinazione_cache_miss_triggers_fetch(
    http_client: HttpClient,
    db: Database,
) -> None:
    """R3T-5: Cached Residenziale from GeoPOI must NOT block subsequent Commerciale GeoPOI fetch when mirror is down."""
    svc = OmiService(http_client, db)
    commerciale_html = """<html><body><table>
        <tr><td>Negozi</td><td>NORMALE</td><td>5000</td><td>7000</td><td>L</td><td>20,0</td><td>30,0</td><td>L</td></tr>
    </table></body></html>"""

    # Seed MI polygon so polygon path is exercised too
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

    with respx.mock:
        respx.get(f"{OMI_PORTALE_BASE}/stato.json").mock(return_value=httpx.Response(503))
        respx.get(f"{OMI_PORTALE_BASE}/quotazioni/OMI_20261.csv.gz").mock(return_value=httpx.Response(503))
        respx.get(f"{ADE_GEOPOI_BASE}/zoneomi.php").mock(
            side_effect=lambda req: (
                httpx.Response(200, json=[{"SEMESTRE": "20261"}])
                if req.url.params.get("richiesta") == "5"
                else httpx.Response(
                    200,
                    json=[{"LINK_ZONA": "MI00004001", "FASCIA": "B", "ZONA": "B1", "DIZIONE": "CENTRO MONZA"}],
                )
            )
        )
        stampa_route = respx.get(f"{ADE_GEOPOI_BASE}/stampaomi.php").mock(
            side_effect=lambda req: (
                httpx.Response(200, text=commerciale_html, headers={"content-type": "text/html"})
                if "/C/" in str(req.url)
                else httpx.Response(200, text=SAMPLE_STAMPAOMI_HTML, headers={"content-type": "text/html"})
            )
        )

        # 1) First query Residenziale -> caches Residenziale in DB via GeoPOI
        v_res = await svc.get_valuation(
            lat=45.5840, lon=9.2730, destinazione="Residenziale", asking_price_eur=420_000, sqm=100
        )
        assert v_res.omi_mid_eur_sqm == pytest.approx(4200.0)
        assert stampa_route.call_count == 1

        # 2) Second query Commerciale on same zone -> MUST invoke GeoPOI with /C/ (NOT blocked by Residenziale!)
        v_comm = await svc.get_valuation(
            lat=45.5840, lon=9.2730, destinazione="Commerciale", asking_price_eur=600_000, sqm=100
        )
        assert stampa_route.call_count == 2
        assert "/C/" in str(stampa_route.calls[1].request.url)
        assert v_comm.omi_mid_eur_sqm == pytest.approx(6000.0)
        assert v_comm.fairness_verdict == "fair"

        # 3) Non-coordinate lookup for Terziaria -> MUST also invoke GeoPOI with /T/
        v_terz = await svc.get_valuation(
            codice_catastale="F704", zona="B1", destinazione="Terziaria", asking_price_eur=600_000, sqm=100
        )
        assert stampa_route.call_count == 3
        assert "/T/" in str(stampa_route.calls[2].request.url)
        assert len(v_terz.bands) >= 1


def test_r3_omi_compute_fairness_zero_bands_and_non_finite_guards() -> None:
    """R3T-6: _compute_fairness rejects NaN/Inf/bool inputs and excludes 0.0 unquoted OMI sub-bands."""
    from case_lombardia_mcp.models import OmiBand
    from case_lombardia_mcp.territorial.omi import _compute_fairness

    bands = [
        OmiBand(
            destinazione="Residenziale",
            tipologia="Abitazioni civili",
            stato_conservativo="NORMALE",
            stato_prevalente=True,
            compr_min=4000.0,
            compr_max=6000.0,
            loc_min=15.0,
            loc_max=25.0,
        ),
        OmiBand(
            destinazione="Residenziale",
            tipologia="Abitazioni civili",
            stato_conservativo="OTTIMO",
            stato_prevalente=True,
            compr_min=0.0,
            compr_max=0.0,
            loc_min=0.0,
            loc_max=0.0,
        ),
    ]

    # Zero-value sub-band must be excluded so omi_mid stays 5000.0 (not halved to 2500.0!)
    ask_sqm, omi_mid, ratio, verdict = _compute_fairness(
        bands, asking_price_eur=500_000.0, sqm=100.0, contract_type="sale"
    )
    assert ask_sqm == pytest.approx(5000.0)
    assert omi_mid == pytest.approx(5000.0)
    assert ratio == pytest.approx(1.0)
    assert verdict == "fair"

    ask_r, mid_r, ratio_r, verd_r = _compute_fairness(
        bands, asking_price_eur=2000.0, sqm=100.0, contract_type="rent"
    )
    assert ask_r == pytest.approx(20.0)
    assert mid_r == pytest.approx(20.0)
    assert ratio_r == pytest.approx(1.0)
    assert verd_r == "fair"

    # Non-finite and boolean asking_price_eur / sqm must return all None
    for bad_price, bad_sqm in (
        (float("nan"), 100.0),
        (float("inf"), 100.0),
        (500_000.0, float("nan")),
        (500_000.0, float("inf")),
        (True, 100.0),
        (500_000.0, True),
    ):
        assert _compute_fairness(bands, asking_price_eur=bad_price, sqm=bad_sqm) == (
            None,
            None,
            None,
            None,
        )


@pytest.mark.asyncio
async def test_r3_omi_corrupt_gzip_and_non_dict_geojson_handled(
    http_client: HttpClient,
    db: Database,
) -> None:
    """R3T-7: Truncated gzip (EOFError), corrupt deflate (zlib.error), and non-dict JSON root never crash."""
    svc = OmiService(http_client, db)
    truncated_gz = _gz_bytes(SAMPLE_OMI_CSV)[:20]  # valid gzip header, truncated payload -> EOFError
    valid_gz_body = bytearray(_gz_bytes(json.dumps({"type": "FeatureCollection", "features": []})))
    valid_gz_body[12] ^= 0xFF  # corrupt deflate stream -> zlib.error / BadGzipFile

    with respx.mock:
        respx.get(f"{OMI_PORTALE_BASE}/stato.json").mock(
            return_value=httpx.Response(200, json={"ultimo_semestre_pubblicato": "20261"})
        )
        respx.get(f"{OMI_PORTALE_BASE}/quotazioni/OMI_20261.csv.gz").mock(
            return_value=httpx.Response(200, content=truncated_gz)
        )
        sem, ok = await svc.ensure_quotations_loaded()
        assert sem == "20261"
        assert ok is False

    with respx.mock:
        respx.get(f"{OMI_PORTALE_BASE}/perimetri/MI.geojson.gz").mock(
            return_value=httpx.Response(200, content=truncated_gz)
        )
        assert await svc.ensure_province_zones_loaded("MI", "20261") is False

    with respx.mock:
        respx.get(f"{OMI_PORTALE_BASE}/perimetri/BG.geojson.gz").mock(
            return_value=httpx.Response(200, content=bytes(valid_gz_body))
        )
        assert await svc.ensure_province_zones_loaded("BG", "20261") is False

    with respx.mock:
        respx.get(f"{OMI_PORTALE_BASE}/perimetri/CO.geojson.gz").mock(
            return_value=httpx.Response(200, content=_gz_bytes(json.dumps(["not", "a", "dict"])))
        )
        assert await svc.ensure_province_zones_loaded("CO", "20261") is False


@pytest.mark.asyncio
async def test_r3_hydro_descriptive_flood_codes_wms_alluvioni_and_feasibility_variants(
    http_client: HttpClient,
    db: Database,
) -> None:
    """R3T-8 & R3T-9: Descriptive PGRA flood strings, WMS alluvioni parsing, and float/ordinal/subclass feasibility."""
    from case_lombardia_mcp.territorial.hydro import (
        _map_flood_code,
        _parse_feasibility_class_rank,
    )

    # R3T-8: _map_flood_code descriptive tokens
    assert _map_flood_code("P3 - H (Alluvioni frequenti)") == "P3"
    assert _map_flood_code("Elevata probabilità (P3)") == "P3"
    assert _map_flood_code("P2 - M (Alluvioni poco frequenti)") == "P2"
    assert _map_flood_code("Media probabilità") == "P2"
    assert _map_flood_code("Scarsa probabilità di alluvioni") == "P1"
    assert _map_flood_code("Bassa pericolosità") == "P1"
    assert _map_flood_code("Scenario H") == "P3"
    assert _map_flood_code("Scenario L") == "P1"
    assert _map_flood_code("ADDA") is None
    assert _map_flood_code("L'Adda") is None
    assert _map_flood_code("500 m") is None
    assert _map_flood_code(True) is None

    # R3T-9: _parse_feasibility_class_rank numeric float, ordinal, underscore/hyphen subclass
    assert _parse_feasibility_class_rank(4.0) == 4  # type: ignore[arg-type]
    assert _parse_feasibility_class_rank("4.0") == 4
    assert _parse_feasibility_class_rank("3°") == 3
    assert _parse_feasibility_class_rank("3º") == 3
    assert _parse_feasibility_class_rank("Classe 3°") == 3
    assert _parse_feasibility_class_rank("3b_1") == 3
    assert _parse_feasibility_class_rank("Classe 3b-1") == 3
    assert _parse_feasibility_class_rank("Classe IIIb_1") == 3
    assert _parse_feasibility_class_rank("4.5") == 0
    assert _parse_feasibility_class_rank("10") == 0

    svc = HydroService(http_client, db)

    # RL Layer 4-7 'Scenario rischio' / 'Pericolosità idraulica' + Layer 10 '3b_1'
    with respx.mock:
        respx.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            return_value=httpx.Response(503)
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "layerId": 5,
                            "layerName": "PGRA secondario",
                            "attributes": {"Scenario rischio": "P3 - H (Alluvioni frequenti)"},
                        },
                        {
                            "layerId": 6,
                            "layerName": "PGRA costiero",
                            "attributes": {"Pericolosità idraulica": "Media probabilità"},
                        },
                        {
                            "layerId": 10,
                            "layerName": "Fattibilità",
                            "attributes": {"CLASSE_FATTIBILITA": "3b_1"},
                        },
                    ]
                },
            )
        )
        res = await svc.assess_hydro(45.5500, 9.2500)
        assert res.flood_hazard_levels == ["P2", "P3"]
        assert res.max_flood_level == "P3"
        assert res.classe_fattibilita_geologica == "3b_1"
        assert res.risk_tier == "very_high"

    # ISPRA WMS fallback with "alluvion" in feat_id and descriptive property (without 'scenariop3' key)
    with respx.mock:
        respx.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            return_value=httpx.Response(503)
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(return_value=httpx.Response(503))
        respx.get(IDROGEO_WMS_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "type": "FeatureCollection",
                    "features": [
                        {
                            "id": "pericolosita_alluvioni.42",
                            "properties": {
                                "id": 1,  # non-hazard id must NOT trigger P1!
                                "pericolosita": "Elevata probabilità (P3)",
                            },
                        }
                    ],
                },
            )
        )
        res_wms = await svc.assess_hydro(45.5600, 9.2600)
        assert res_wms.flood_hazard_levels == ["P3"]
        assert res_wms.max_flood_level == "P3"
        assert res_wms.risk_tier == "very_high"


@pytest.mark.asyncio
async def test_r3_catasto_safe_int_particella_norm_island_in_hole_and_road_outage_no_hybrid(
    http_client: HttpClient,
    db: Database,
) -> None:
    """R3T-10, R3T-11, R3T-12: Integral float foglio + zero-padded particella match, island-in-hole geometry, no hybrid road overwrite."""
    from case_lombardia_mcp.territorial.catasto import (
        _arcgis_rings_to_geojson,
        _norm_particella,
        _safe_int,
    )

    # R3T-10 helpers
    assert _safe_int(389.0) == 389
    assert _safe_int("389.0") == 389
    assert _safe_int(389.5) is None
    assert _safe_int(True) is None
    assert _safe_int(float("nan")) is None
    assert _safe_int(float("inf")) is None

    assert _norm_particella("00097") == "97"
    assert _norm_particella(97.0) == "97"
    assert _norm_particella("97.0") == "97"
    assert _norm_particella("000") == "0"
    assert _norm_particella("0") == "0"
    assert _norm_particella("A") == "A"

    # R3T-10 integration: RL returns FOGLIO=389.0, NUMERO="00097" -> matches AdE foglio=389, particella="97"!
    svc = CatastoService(http_client, db)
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
                                "FOGLIO": 389.0,
                                "NUMERO": "00097",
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
                                    ]  # intentionally unclosed!
                                ]
                            },
                        }
                    ]
                },
            )
        )
        info = await svc.lookup_parcel(45.46745, 9.18955)
        assert info.geometry_stale_or_split is False
        assert info.parcel_area_sqm == pytest.approx(3210.5)
        assert info.parcel_geometry_geojson is not None
        ring0 = info.parcel_geometry_geojson["coordinates"][0]
        assert len(ring0) == 5
        assert ring0[0] == ring0[-1]  # closed!

    # R3T-11: Island-in-hole topology + degenerate zero-area ring dropped
    # Outer CW box [9.0..9.4, 45.0..45.4], big CCW hole [9.05..9.35, 45.05..45.35],
    # island CW box [9.1..9.3, 45.1..45.3], tiny CCW hole inside island [9.15..9.25, 45.15..45.25]
    outer_cw = [[9.0, 45.0], [9.0, 45.4], [9.4, 45.4], [9.4, 45.0]]  # unclosed CW
    hole_big_ccw = [[9.05, 45.05], [9.35, 45.05], [9.35, 45.35], [9.05, 45.35]]  # unclosed CCW
    island_cw = [[9.1, 45.1], [9.1, 45.3], [9.3, 45.3], [9.3, 45.1]]  # unclosed CW
    hole_tiny_ccw = [[9.15, 45.15], [9.25, 45.15], [9.25, 45.25], [9.15, 45.25]]  # unclosed CCW
    degenerate = [[9.0, 45.0], [9.1, 45.0], [9.2, 45.0], [9.0, 45.0]]  # collinear zero area

    geom = _arcgis_rings_to_geojson(
        {"rings": [outer_cw, hole_big_ccw, island_cw, hole_tiny_ccw, degenerate]}
    )
    assert geom is not None
    assert geom["type"] == "MultiPolygon"
    assert len(geom["coordinates"]) == 2
    # Point inside outer ring (outside big hole) -> True
    assert point_in_geojson(45.02, 9.02, geom) is True
    # Point inside big hole (outside island) -> False
    assert point_in_geojson(45.07, 9.07, geom) is False
    # Point inside island (outside tiny hole) -> True
    assert point_in_geojson(45.12, 9.12, geom) is True
    # Point inside tiny hole inside island -> MUST be False (proves tiny hole attached to island, not outer!)
    assert point_in_geojson(45.20, 9.20, geom) is False

    # Degenerate-only geometry returns None
    assert _arcgis_rings_to_geojson({"rings": [degenerate]}) is None

    # R3T-12: AdE confirmed road point (has_zoning=True, has_parcel=False) + offset retry 503
    # must NOT overwrite with unrelated RL parcel (creating hybrid AdE zoning + RL parcel record)!
    calls = {"n": 0}

    def _road_then_503(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(200, text=ADE_ZONING_ONLY_HTML, headers={"content-type": "text/html"})
        return httpx.Response(503, text="AdE offset 503")

    with respx.mock:
        respx.get(ADE_WMS_URL).mock(side_effect=_road_then_503)
        respx.get(f"{RL_CATASTO_BASE_URL}/16/query").mock(
            return_value=httpx.Response(
                200,
                json={
                    "features": [
                        {
                            "attributes": {
                                "CODICE_BELFIORE": "G388",
                                "PROVINCIA": "PAVIA",
                                "NOME_COMUNE": "PAVIA",
                                "FOGLIO": 1,
                                "NUMERO": "999",
                            },
                            "geometry": {"rings": [[[9.18, 45.46], [9.19, 45.46], [9.19, 45.47], [9.18, 45.46]]]},
                        }
                    ]
                },
            )
        )
        road_info = await svc.lookup_parcel(45.47500, 9.19500)
        assert road_info.codice_belfiore == "F205"
        assert road_info.foglio == 389
        assert road_info.particella is None
        assert road_info.inspire_local_id == "IT.AGE.MAP.F205_038900"
        assert "ade_wms_unavailable" in road_info.degraded_features


@pytest.mark.asyncio
async def test_r3_seismic_province_norm_rl_fallback_and_assess_hazards_hydro_bridge(
    http_client: HttpClient,
    db: Database,
) -> None:
    """R3T-13: SeismicService normalizes provincia, preserves RL cod_istat/comune + source_version, and assess_hazards bridges hydro -> offline seismic."""
    from case_lombardia_mcp.territorial.seismic import _match_bundled_comune

    # 1) _match_bundled_comune & assess_seismic normalize full province names via resolve_province()
    sg_full = _match_bundled_comune("San Giorgio", provincia="Milano")
    assert sg_full is not None
    assert sg_full["provincia"] == "MI"

    svc = SeismicService(http_client, db)
    s_norm = await svc.assess_seismic(comune="San Giorgio", provincia="Milano")
    assert s_norm.provincia == "MI"
    assert s_norm.zona_sismica is not None

    # 2) When DPC row is None and RL Layer 64 succeeds, preserve RL cod_istat/comune & source_version='rl-attestato-live'
    with respx.mock:
        respx.get(RL_PERIC_SISMICA_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200, json={"results": [{"layerId": 0, "attributes": {"Classify.Pixel Value": "0.062"}}]}
            )
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "layerId": 64,
                            "attributes": {
                                "zona_sism": "Zona 3",
                                "COD_ISTAT": "015998",
                                "COMUNE": "Comune Fuso RL",
                            },
                        }
                    ]
                },
            )
        )
        s_live = await svc.assess_seismic(lat=45.4900, lon=9.2200)
        assert s_live.cod_istat == "015998"
        assert s_live.comune == "Comune Fuso RL"
        assert s_live.zona_sismica == "3"
        assert s_live.source_version == "rl-attestato-live"

    # 3) TerritorialService.assess_hazards(scope="all"): RL seismic down -> bridges hydro cod_istat ('017170' Salò) to offline DPC table!
    facade = TerritorialService(http_client, db)
    with respx.mock:
        respx.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            return_value=httpx.Response(
                200,
                json={
                    "cod_com": 17170,
                    "nome_com": "Salò",
                    "nome_adbd": "Po",
                    "pericolosita_idraulica": None,
                    "pericolosita_frane": None,
                    "elenco_frane": [],
                    "elenco_eventi": [],
                },
            )
        )
        respx.get(f"{IDROGEO_BASE_URL}/pir/comuni/017170").mock(return_value=httpx.Response(200, json={}))
        respx.get(RL_PERIC_SISMICA_IDENTIFY_URL).mock(return_value=httpx.Response(503))
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(
            side_effect=lambda req: (
                httpx.Response(503)
                if req.url.params.get("layers") == "all:64,65"
                else httpx.Response(200, json={"results": []})
            )
        )

        hz = await facade.assess_hazards(45.6070, 10.5220, scope="all")
        assert hz.hydro is not None
        assert hz.hydro.cod_istat == "017170"
        assert hz.seismic is not None
        assert hz.seismic.cod_istat == "017170"
        assert hz.seismic.comune == "Salò"
        assert hz.seismic.zona_sismica == "2"
        assert hz.seismic.ag_max_comune == pytest.approx(0.161725)
        assert hz.overall_risk_tier == "high"


# ---------------------------------------------------------------------------
# Round 4 regression tests (R4T-3..5, R4T-8..9, R4T-11, R4T-13, R4T-15, R4D-4/6/8/12)
# ---------------------------------------------------------------------------


def test_r4t3_ring_signed_area_precision_containment_all_ccw_and_rfc7946_winding() -> None:
    """R4T-3: Shifted shoelace precision, strict hole containment, all-CCW disjoint MultiPolygon, RFC 7946 winding."""
    from case_lombardia_mcp.territorial.catasto import _arcgis_rings_to_geojson, _ring_signed_area

    # 1) Tiny 1e-7 deg (~1 cm) parcel in Lombardia: shifted shoelace avoids float64 cancellation
    x0, y0, d = 9.18955, 45.46745, 1e-7
    tiny_ccw = [[x0, y0], [x0 + d, y0], [x0 + d, y0 + d], [x0, y0 + d], [x0, y0]]
    assert _ring_signed_area(tiny_ccw) == pytest.approx(1e-14, rel=1e-6)
    tiny_cw = list(reversed(tiny_ccw))
    assert _ring_signed_area(tiny_cw) == pytest.approx(-1e-14, rel=1e-6)

    # 2) Single CW ArcGIS ring normalized to RFC 7946 CCW exterior (positive signed area)
    ext_cw = [[9.0, 45.0], [9.0, 45.1], [9.1, 45.1], [9.1, 45.0], [9.0, 45.0]]
    single = _arcgis_rings_to_geojson({"rings": [ext_cw]})
    assert single is not None
    assert single["type"] == "Polygon"
    assert _ring_signed_area(single["coordinates"][0]) > 0

    # 3) Oversized, partially overlapping, and disjoint CCW rings must NOT attach to polygons[0]
    oversized_ccw = [[8.9, 44.9], [9.2, 44.9], [9.2, 45.2], [8.9, 45.2], [8.9, 44.9]]
    overlapping_ccw = [[9.05, 45.05], [9.15, 45.05], [9.15, 45.08], [9.05, 45.08], [9.05, 45.05]]
    disjoint_ccw = [[9.3, 45.0], [9.35, 45.0], [9.35, 45.05], [9.3, 45.05], [9.3, 45.0]]
    clean = _arcgis_rings_to_geojson(
        {"rings": [ext_cw, oversized_ccw, overlapping_ccw, disjoint_ccw]}
    )
    assert clean is not None
    assert clean["type"] == "Polygon"
    assert len(clean["coordinates"]) == 1  # none of the invalid holes attached!
    assert _ring_signed_area(clean["coordinates"][0]) > 0

    # 4) Concave C-shaped exterior with a CCW ring sitting in its mouth (all vertices ON exterior boundary,
    #    centroid OUTSIDE exterior) must NOT attach as a hole!
    c_shape_cw = [
        [9.0, 45.0],
        [9.0, 45.10],
        [9.10, 45.10],
        [9.10, 45.08],
        [9.02, 45.08],
        [9.02, 45.02],
        [9.10, 45.02],
        [9.10, 45.0],
        [9.0, 45.0],
    ]
    assert _ring_signed_area(c_shape_cw) < 0
    mouth_ccw = [
        [9.02, 45.02],
        [9.10, 45.02],
        [9.10, 45.08],
        [9.02, 45.08],
        [9.02, 45.02],
    ]
    assert _ring_signed_area(mouth_ccw) > 0
    c_geom = _arcgis_rings_to_geojson({"rings": [c_shape_cw, mouth_ccw]})
    assert c_geom is not None
    assert c_geom["type"] == "Polygon"
    assert len(c_geom["coordinates"]) == 1

    # 5) All-CCW disjoint rings -> MultiPolygon (NOT single Polygon packing second exterior as hole!)
    ccw_a = [[9.0, 45.0], [9.1, 45.0], [9.1, 45.1], [9.0, 45.1], [9.0, 45.0]]
    ccw_b = [[9.2, 45.0], [9.3, 45.0], [9.3, 45.1], [9.2, 45.1], [9.2, 45.0]]
    all_ccw_multi = _arcgis_rings_to_geojson({"rings": [ccw_a, ccw_b]})
    assert all_ccw_multi is not None
    assert all_ccw_multi["type"] == "MultiPolygon"
    assert len(all_ccw_multi["coordinates"]) == 2
    assert all(_ring_signed_area(poly[0]) > 0 for poly in all_ccw_multi["coordinates"])
    assert point_in_geojson(45.05, 9.05, all_ccw_multi) is True
    assert point_in_geojson(45.05, 9.25, all_ccw_multi) is True

    # 6) All-CCW nested rings -> Polygon with CCW exterior (>0) + CW hole (<0)
    ccw_hole = [[9.02, 45.02], [9.08, 45.02], [9.08, 45.08], [9.02, 45.08], [9.02, 45.02]]
    all_ccw_nested = _arcgis_rings_to_geojson({"rings": [ccw_a, ccw_hole]})
    assert all_ccw_nested is not None
    assert all_ccw_nested["type"] == "Polygon"
    assert len(all_ccw_nested["coordinates"]) == 2
    assert _ring_signed_area(all_ccw_nested["coordinates"][0]) > 0
    assert _ring_signed_area(all_ccw_nested["coordinates"][1]) < 0
    assert point_in_geojson(45.01, 9.01, all_ccw_nested) is True
    assert point_in_geojson(45.05, 9.05, all_ccw_nested) is False


def test_r4t4_utm32n_conversion_skips_malformed_and_non_finite_vertices() -> None:
    """R4T-4: _convert_utm32n_features_to_wgs84 guards bool, bad types, NaN/Inf, and overflow."""
    from case_lombardia_mcp.territorial.catasto import _convert_utm32n_features_to_wgs84

    features: list[dict[str, Any]] = [
        {
            "attributes": {"NUMERO": "97"},
            "geometry": {
                "rings": [
                    [
                        [True, 5034880.0],
                        [514800.0, False],
                        ["bad", 5034880.0],
                        [None, 5034880.0],
                        [float("nan"), 5034880.0],
                        [float("inf"), 5034880.0],
                        [1e300, 1e300],
                        [514800.0, 5034880.0],
                        [514850.0, 5034880.0],
                        [514850.0, 5034920.0],
                    ]
                ]
            },
        }
    ]
    out = _convert_utm32n_features_to_wgs84(features)
    assert len(out) == 1
    rings = out[0]["geometry"]["rings"]
    assert len(rings) == 1
    assert len(rings[0]) == 3
    for lon, lat in rings[0]:
        assert 9.15 <= lon <= 9.25
        assert 45.40 <= lat <= 45.55


@pytest.mark.asyncio
async def test_r4t5_hydro_wms_exceptions_malformed_features_and_numeric_landslide_codes(
    http_client: HttpClient,
    db: Database,
) -> None:
    """R4T-5: WMS exceptions/non-list features degrade to unknown; malformed entries skipped; numeric landslide codes parsed."""
    from case_lombardia_mcp.territorial.hydro import _map_landslide_code

    # _map_landslide_code bool + integral float guards
    assert _map_landslide_code(True) is None
    assert _map_landslide_code(False) is None
    assert _map_landslide_code(3.0) == "P3"
    assert _map_landslide_code("4.0") == "P4"
    assert _map_landslide_code(3.5) is None
    assert _map_landslide_code(float("nan")) is None
    assert _map_landslide_code(float("inf")) is None

    svc = HydroService(http_client, db)

    # 1) WMS JSON ServiceException payload -> raises RedactedHttpError -> risk_tier='unknown'
    with respx.mock:
        respx.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            return_value=httpx.Response(503)
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(return_value=httpx.Response(503))
        respx.get(IDROGEO_WMS_URL).mock(
            return_value=httpx.Response(
                200,
                json={"version": "1.3.0", "exceptions": [{"code": "LayerNotDefined", "text": "bad"}]},
            )
        )
        res_exc = await svc.assess_hydro(45.5700, 9.2700)
        assert "ispra_wms_fallback_unavailable" in res_exc.degraded_features
        assert "ispra_wms_fallback" not in res_exc.sources_used
        assert res_exc.risk_tier == "unknown"

    # 2) WMS non-dict JSON root or missing features list -> degraded, risk_tier='unknown'
    for bad_payload in (["unexpected", "list"], {"type": "FeatureCollection", "features": "oops"}):
        with respx.mock:
            respx.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
                return_value=httpx.Response(503)
            )
            respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(return_value=httpx.Response(503))
            respx.get(IDROGEO_WMS_URL).mock(return_value=httpx.Response(200, json=bad_payload))
            res_bad = await svc.assess_hydro(45.5710, 9.2710)
            assert "ispra_wms_fallback_unavailable" in res_bad.degraded_features
            assert res_bad.risk_tier == "unknown"

    # 3) Malformed feat/properties entries skipped + numeric landslide code (3 / 4.0) mapped via _map_landslide_code
    with respx.mock:
        respx.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            return_value=httpx.Response(503)
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(return_value=httpx.Response(503))
        respx.get(IDROGEO_WMS_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "type": "FeatureCollection",
                    "features": [
                        "not_a_dict",
                        {"id": "pericolosita_frane.1", "properties": "not_a_dict"},
                        {
                            "id": "pericolosita_frane.2",
                            "properties": {"classe_pericolosita": 3.0, "grado_frana": True},
                        },
                    ],
                },
            )
        )
        res_ls = await svc.assess_hydro(45.5720, 9.2720)
        assert res_ls.landslide_hazard_levels == ["P3"]
        assert res_ls.max_landslide_level == "P3"
        assert res_ls.risk_tier == "high"


@pytest.mark.asyncio
async def test_r4t8_r4d4_bridge_offline_seismic_replaces_derived_zone(
    http_client: HttpClient,
    db: Database,
) -> None:
    """R4T-8 & R4D-4: bridge_offline_seismic upgrades zona_derived_from_point_ag to authoritative DPC zone and strips flag."""
    from case_lombardia_mcp.models import SeismicHazard

    facade = TerritorialService(http_client, db)

    # 1) Direct call to public bridge_offline_seismic when zona was derived from point ag
    derived = SeismicHazard(
        lat=45.4641,
        lon=9.1919,
        zona_sismica="4",
        ag_point=0.049,
        source_version="dpc-2025-05+rl-c4xr-erjg",
        degraded_features=["rl_attestato_seismic_unavailable", "zona_derived_from_point_ag"],
    )
    bridged = await facade.bridge_offline_seismic(derived, cod_istat="015146")
    assert bridged is not None
    assert bridged.cod_istat == "015146"
    assert bridged.comune == "Milano"
    assert bridged.zona_sismica == "3"
    assert bridged.ag_max_comune is not None
    assert "zona_derived_from_point_ag" not in bridged.degraded_features
    assert "rl_attestato_seismic_unavailable" in bridged.degraded_features

    # 2) Direct call when seismic_res is None
    from_none = await facade.bridge_offline_seismic(None, cod_istat="017170")
    assert from_none is not None
    assert from_none.comune == "Salò"
    assert from_none.zona_sismica == "2"

    # 3) End-to-end via assess_hazards(scope="all"): RL peric_sismica returns ag=0.049 (derives Zona 4),
    #    RL attestato fails (503), IdroGEO returns Milano (015146) -> bridged to authoritative Zona 3!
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
        respx.get(RL_PERIC_SISMICA_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200,
                json={"results": [{"layerId": 0, "attributes": {"Classify.Pixel Value": "0.049"}}]},
            )
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(
            side_effect=lambda req: (
                httpx.Response(503)
                if req.url.params.get("layers") == "all:64,65"
                else httpx.Response(200, json={"results": []})
            )
        )
        hz = await facade.assess_hazards(45.4641, 9.1919, scope="all")
        assert hz.seismic is not None
        assert hz.seismic.zona_sismica == "3"
        assert hz.seismic.comune == "Milano"
        assert "zona_derived_from_point_ag" not in hz.seismic.degraded_features
        assert "zona_derived_from_point_ag" not in hz.degraded_features
        assert hz.overall_risk_tier == "moderate"


@pytest.mark.asyncio
async def test_r4t9_r4t11_r4t13_r4d6_r4d8_r4d12_omi_hardening(
    http_client: HttpClient,
    db: Database,
) -> None:
    """R4T-9, R4T-11, R4T-13, R4T-15/R4D-8, R4D-6, R4D-12 for OmiService."""
    from case_lombardia_mcp.lombardia import ATTRIBUTIONS
    from case_lombardia_mcp.territorial.omi import _hydrate_omi_metadata_from_row, _parse_it_float

    svc = OmiService(http_client, db)
    assert not hasattr(svc, "_has_f205_zones_in_db")
    assert callable(_hydrate_omi_metadata_from_row)

    # R4T-13: _parse_it_float rejects bool and non-finite floats/strings
    for bad_val in (True, False, float("nan"), float("inf"), float("-inf"), "NaN", "inf", "-Infinity"):
        assert _parse_it_float(bad_val) is None

    # R4D-6: get_valuation validates asking_price_eur and sqm as finite positive non-bool floats
    for bad_price in (True, False, 0, -100.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="asking_price_eur"):
            await svc.get_valuation(comune="Milano", asking_price_eur=bad_price, sqm=100.0)
    for bad_sqm in (True, False, 0, -50.0, float("nan"), float("-inf")):
        with pytest.raises(ValueError, match="sqm"):
            await svc.get_valuation(comune="Milano", asking_price_eur=300_000.0, sqm=bad_sqm)

    # Seed Milano F205 B12 (20261) and MI polygon so we can test R4T-9, R4T-11, and R4T-15 0-zone alignment
    await db.replace_omi_quotations(
        "20261",
        [
            {
                "semestre": "20261",
                "codice_catastale": "F205",
                "codice_istat": "015146",
                "comune": "MILANO",
                "provincia": "MI",
                "zona": "B12",
                "destinazione": "Residenziale",
                "tipologia": "Abitazioni civili",
                "stato_conservativo": "NORMALE",
                "stato_prevalente": True,
                "compr_min": 8700.0,
                "compr_max": 11400.0,
                "loc_min": 26.0,
                "loc_max": 35.0,
            }
        ],
    )

    # R4T-9: Non-coordinate lookup by comune="Milano" for missing zone/semestre resolves F205 from DB and calls GeoPOI!
    with respx.mock:
        respx.get(f"{OMI_PORTALE_BASE}/quotazioni/OMI_20251.csv.gz").mock(return_value=httpx.Response(503))
        geopoi_zone = respx.get(f"{ADE_GEOPOI_BASE}/zoneomi.php").mock(
            return_value=httpx.Response(
                200,
                json=[{"LINK_ZONA": "MI00009999", "FASCIA": "C", "ZONA": "C99", "DIZIONE": "ZONA C99"}],
            )
        )
        geopoi_stampa = respx.get(f"{ADE_GEOPOI_BASE}/stampaomi.php").mock(
            return_value=httpx.Response(200, text=SAMPLE_STAMPAOMI_HTML, headers={"content-type": "text/html"})
        )
        val_hist = await svc.get_valuation(comune="Milano", zona="C99", semestre="20251")
        assert geopoi_zone.called
        assert geopoi_stampa.called
        assert val_hist.codice_catastale == "F205"
        assert val_hist.match_method == "geopoi_live"
        assert len(val_hist.bands) >= 1

    # R4T-11: match_method == "polygon" adds ATTRIBUTIONS["omi_portale"] even when quot_ok is False,
    # and appends "omi_quotations_unavailable" when both mirror and GeoPOI fail with bands == []
    await db._run_write(lambda conn: conn.execute("DELETE FROM omi_quotations"))
    await db._run_write(lambda conn: conn.execute("DELETE FROM dataset_meta WHERE key LIKE 'omi_quotations%'"))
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
    with respx.mock:
        respx.get(f"{OMI_PORTALE_BASE}/stato.json").mock(return_value=httpx.Response(503))
        respx.get(f"{OMI_PORTALE_BASE}/quotazioni/OMI_20261.csv.gz").mock(return_value=httpx.Response(503))
        respx.get(f"{ADE_GEOPOI_BASE}/zoneomi.php").mock(return_value=httpx.Response(503))
        val_unavail = await svc.get_valuation(lat=45.5840, lon=9.2730)
        assert val_unavail.match_method == "polygon"
        assert ATTRIBUTIONS["omi_portale"] in val_unavail.attributions
        assert val_unavail.bands == []
        assert "omi_quotations_unavailable" in val_unavail.degraded_features

    # R4T-15: 0-zone GeoJSON refresh preserves existing full-province zones when meta exists (aligned with lines 516/524)
    with respx.mock:
        respx.get(f"{OMI_PORTALE_BASE}/perimetri/MI.geojson.gz").mock(
            return_value=httpx.Response(
                200,
                content=_gz_bytes(json.dumps({"type": "FeatureCollection", "features": []})),
            )
        )
        assert await svc.ensure_province_zones_loaded("MI", "20261", force=True) is True
        assert await db.get_omi_zone("F704", "B1") is not None


@pytest.mark.asyncio
async def test_r4t11_r4t15_r4d12_catasto_and_seismic_guards_and_attributions(
    http_client: HttpClient,
    db: Database,
) -> None:
    """R4T-11, R4T-15, R4D-12: Case-insensitive AdE exception reports, RL seismic malformed results & conditional rl_geoportale attribution."""
    import case_lombardia_mcp.territorial.catasto as catasto_mod
    import case_lombardia_mcp.territorial.seismic as seismic_mod
    from case_lombardia_mcp.lombardia import ATTRIBUTIONS

    # R4D-12: local _norm_provincia removed in favor of lombardia.normalize_province_code
    assert not hasattr(catasto_mod, "_norm_provincia")
    assert not hasattr(seismic_mod, "_norm_provincia")

    # R4T-15: case-insensitive serviceexception / exceptionreport detection
    low_exc = parse_ade_getfeatureinfo_html("<serviceexception>Invalid layer</serviceexception>")
    assert low_exc["service_exception"] is True
    assert "Invalid layer" in str(low_exc["error_message"])

    ows_exc = parse_ade_getfeatureinfo_html(
        "<ows:ExceptionReport><ows:Exception><ows:ExceptionText>Bad CRS</ows:ExceptionText></ows:Exception></ows:ExceptionReport>"
    )
    assert ows_exc["service_exception"] is True
    assert "Bad CRS" in str(ows_exc["error_message"])

    # R4T-11: Seismic rl_geoportale attribution omitted when BOTH RL endpoints fail, included when >=1 succeeds
    svc = SeismicService(http_client, db)
    with respx.mock:
        respx.get(RL_PERIC_SISMICA_IDENTIFY_URL).mock(return_value=httpx.Response(503))
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(return_value=httpx.Response(503))
        both_fail = await svc.assess_seismic(lat=45.4641, lon=9.1919, cod_istat="015146")
        assert ATTRIBUTIONS["rl_geoportale"] not in both_fail.attributions

    with respx.mock:
        respx.get(RL_PERIC_SISMICA_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200, json={"results": [{"layerId": 0, "attributes": {"Classify.Pixel Value": "0.055"}}]}
            )
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(return_value=httpx.Response(503))
        one_ok = await svc.assess_seismic(lat=45.4651, lon=9.1929, cod_istat="015146")
        assert ATTRIBUTIONS["rl_geoportale"] in one_ok.attributions

    # R4T-15: Malformed non-list results / non-dict items in _fetch_point_seismic never crash
    with respx.mock:
        respx.get(RL_PERIC_SISMICA_IDENTIFY_URL).mock(
            return_value=httpx.Response(200, json={"results": "not_a_list"})
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200,
                json={"results": ["bad_item", {"layerId": 64, "attributes": "bad_attrs", "value": "3"}]},
            )
        )
        malformed_res = await svc.assess_seismic(lat=45.4661, lon=9.1939)
        assert malformed_res.ag_point is None
        assert malformed_res.zona_sismica == "3"
        assert ATTRIBUTIONS["rl_geoportale"] in malformed_res.attributions


@pytest.mark.asyncio
async def test_r4r3_omi_hydrate_preserves_monza_mb_provincia_and_polygon_zone_fields(
    http_client: HttpClient,
    db: Database,
) -> None:
    """R4R-3: _hydrate_omi_metadata_from_row never clobbers existing provincia='MB' or polygon zone metadata."""
    svc = OmiService(http_client, db)
    await db.replace_omi_zones_for_province(
        "MI",
        "20261",
        [
            {
                "codice_catastale": "F704",
                "zona": "B1",
                "comune": "Monza",
                "fascia": "B",
                "descrizione": "CENTRO STORICO MONZA",
                "link_zona": "MI00007777",
                "min_lat": 45.57,
                "max_lat": 45.60,
                "min_lon": 9.25,
                "max_lon": 9.30,
                "geometry_json": _square_polygon(9.25, 45.57, 9.30, 45.60),
            }
        ],
    )
    # OMI quotation CSV carries provincia='MI' (OMI province mapping for MB) and different zone strings
    await db.replace_omi_quotations(
        "20261",
        [
            {
                "semestre": "20261",
                "codice_catastale": "F704",
                "codice_istat": "108033",
                "comune": "MONZA",
                "provincia": "MI",
                "zona": "B1",
                "fascia": "C",
                "descrizione_zona": "QUOTATION_ROW_DESC",
                "link_zona": "MI99999999",
                "destinazione": "Residenziale",
                "tipologia": "Abitazioni civili",
                "stato_conservativo": "NORMALE",
                "stato_prevalente": True,
                "compr_min": 3100.0,
                "compr_max": 4200.0,
                "loc_min": 11.0,
                "loc_max": 15.0,
            }
        ],
    )

    # Coordinate lookup with caller provincia="MB": must keep provincia="MB", prov_omi="MI", and polygon fascia/desc/link
    val_poly = await svc.get_valuation(
        lat=45.5840,
        lon=9.2730,
        comune="Monza",
        provincia="MB",
    )
    assert val_poly.codice_catastale == "F704"
    assert val_poly.provincia == "MB"
    assert val_poly.prov_omi == "MI"
    assert val_poly.comune == "Monza"
    assert val_poly.codice_istat == "108033"
    assert val_poly.fascia == "B"
    assert val_poly.descrizione_zona == "CENTRO STORICO MONZA"
    assert val_poly.link_zona == "MI00007777"

    # Non-coordinate lookup with caller provincia="MB" & codice_catastale="F704": must keep provincia="MB" & prov_omi="MI"
    val_noncoord = await svc.get_valuation(
        comune="Monza",
        provincia="MB",
        codice_catastale="F704",
        zona="B1",
    )
    assert val_noncoord.provincia == "MB"
    assert val_noncoord.prov_omi == "MI"
    assert val_noncoord.comune == "Monza"
    assert val_noncoord.codice_istat == "108033"
    assert val_noncoord.fascia == "C"
    assert val_noncoord.descrizione_zona == "QUOTATION_ROW_DESC"
    assert val_noncoord.link_zona == "MI99999999"


# ---------------------------------------------------------------------------
# Round 5 regression tests (R5T-1..R5T-5, R5T-9, R5D-5)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r5t1_omi_semestre_codcom_validation_url_encoding_and_numeric_sort(
    http_client: HttpClient,
    db: Database,
) -> None:
    """R5T-1: Strict semestre/codice_catastale validation, URL-encoded stampaomi segments, numeric semestre sort."""
    from case_lombardia_mcp.territorial.omi import (
        _filter_latest_semestre,
        _normalize_semestre,
    )

    # _normalize_semestre accepts YYYY[12] and YYYY/[12] and YYYY-[12] within 1990..2100
    assert _normalize_semestre(None) is None
    assert _normalize_semestre("") is None
    assert _normalize_semestre("   ") is None
    assert _normalize_semestre("20261") == "20261"
    assert _normalize_semestre("20252") == "20252"
    assert _normalize_semestre("2026/1") == "20261"
    assert _normalize_semestre("2025/2") == "20252"
    assert _normalize_semestre("2024-1") == "20241"
    assert _normalize_semestre("2024-2") == "20242"

    for bad_sem in ("../../foo", "20263", "20260", "19891", "21011", "abc", "20261/../../x"):
        with pytest.raises(ValueError, match="semestre"):
            _normalize_semestre(bad_sem)

    # _filter_latest_semestre sorts numerically by (year, half) and ranks malformed strings below valid ones
    sem_pick, filtered = _filter_latest_semestre(
        [
            {"semestre": "999", "tipologia": "bad"},
            {"semestre": "ZZZ", "tipologia": "bad2"},
            {"semestre": "20252", "tipologia": "older"},
            {"semestre": "2026/1", "tipologia": "newest"},
        ]
    )
    assert sem_pick == "20261"
    assert len(filtered) == 1
    assert filtered[0]["tipologia"] == "newest"

    svc = OmiService(http_client, db)

    # get_valuation rejects malformed semestre & codice_catastale before making any HTTP call
    with pytest.raises(ValueError, match="semestre"):
        await svc.get_valuation(comune="Milano", semestre="../../foo")
    for bad_cod in ("../../etc", "1234", "F20", "F2055", "F205/x"):
        with pytest.raises(ValueError, match="codice_catastale"):
            await svc.get_valuation(codice_catastale=bad_cod)

    # _discover_latest_semestre rejects traversal in stato.json and falls back to DEFAULT_SEMESTRE
    with respx.mock:
        respx.get(f"{OMI_PORTALE_BASE}/stato.json").mock(
            return_value=httpx.Response(200, json={"ultimo_semestre_pubblicato": "../../evil"})
        )
        assert await svc._discover_latest_semestre() == "20261"

    with respx.mock:
        respx.get(f"{OMI_PORTALE_BASE}/stato.json").mock(
            return_value=httpx.Response(200, json={"ultimo_semestre_pubblicato": "2025/2"})
        )
        assert await svc._discover_latest_semestre() == "20252"

    # stampaomi.php path segments are URL-encoded with safe=""
    with respx.mock:
        respx.get(f"{ADE_GEOPOI_BASE}/zoneomi.php").mock(
            return_value=httpx.Response(
                200,
                json=[
                    {
                        "LINK_ZONA": "../MI00004001/evil",
                        "FASCIA": "B",
                        "ZONA": "B1/x",
                        "DIZIONE": "CENTRO",
                    }
                ],
            )
        )
        stampa_route = respx.get(f"{ADE_GEOPOI_BASE}/stampaomi.php").mock(
            return_value=httpx.Response(200, text=SAMPLE_STAMPAOMI_HTML, headers={"content-type": "text/html"})
        )
        sem_out, _, bands = await svc._fetch_ade_geopoi_omi(
            "F704",
            semestre="2026/1",
            comune_name="Monza",
        )
        assert sem_out == "20261"
        assert len(bands) >= 1
        req_url = str(stampa_route.calls[0].request.url)
        assert "..%2FMI00004001%2Fevil" in req_url
        assert "B1%2FX" in req_url


def test_r5t2_catasto_kv_table_headers_and_zoning_national_ref() -> None:
    """R5T-2: Vertical KV tables with Campo/Valore or Attribute/Value headers and CP.CadastralZoning NationalCadastralReference."""
    # 1) Vertical KV table with <th>Campo</th><th>Valore</th> header and <th>/<td> rows below
    kv_campo_valore = """<!DOCTYPE html><html><body><table>
      <tr><th>Campo</th><th>Valore</th></tr>
      <tr><th>NationalCadastralReference</th><td>F205_038900.97</td></tr>
      <tr><th>Label</th><td>97</td></tr>
    </table></body></html>"""
    parsed_cv = parse_ade_getfeatureinfo_html(kv_campo_valore)
    assert parsed_cv["has_parcel"] is True
    assert parsed_cv["codice_belfiore"] == "F205"
    assert parsed_cv["foglio"] == 389
    assert parsed_cv["particella"] == "97"

    # 2) Vertical KV table with <th>Attribute</th><th>Value</th> header and <td>/<td> rows below
    kv_attr_val = """<!DOCTYPE html><html><body><table>
      <tr><th>Attribute</th><th>Value</th></tr>
      <tr><td>NationalCadastralReference</td><td>F205_038900.97</td></tr>
    </table></body></html>"""
    parsed_av = parse_ade_getfeatureinfo_html(kv_attr_val)
    assert parsed_av["has_parcel"] is True
    assert parsed_av["codice_belfiore"] == "F205"
    assert parsed_av["particella"] == "97"

    # 3) Vertical KV table with arbitrary 2-<th> header row and <th> key cells in data rows
    kv_custom_th = """<!DOCTYPE html><html><body><table>
      <tr><th>Proprietà catastale</th><th>Contenuto</th></tr>
      <tr><th>NationalCadastralReference</th><td>A794A001200.45</td></tr>
    </table></body></html>"""
    parsed_ct = parse_ade_getfeatureinfo_html(kv_custom_th)
    assert parsed_ct["has_parcel"] is True
    assert parsed_ct["codice_belfiore"] == "A794"
    assert parsed_ct["sezione"] == "A"
    assert parsed_ct["foglio"] == 12
    assert parsed_ct["particella"] == "45"

    # 4) True horizontal header table (no <th> in data rows, non-generic headers) still works
    horiz_html = """<!DOCTYPE html><html><body><table>
      <tr><th>NationalCadastralReference</th><th>Label</th></tr>
      <tr><td>F205_038900.97</td><td>97</td></tr>
    </table></body></html>"""
    parsed_h = parse_ade_getfeatureinfo_html(horiz_html)
    assert parsed_h["has_parcel"] is True
    assert parsed_h["particella"] == "97"

    # 5) CP.CadastralZoning reporting F205_038900 under NationalCadastralReference (without localId)
    zoning_nat_ref_html = """<!DOCTYPE html><html><body><table>
      <caption>CP.CadastralZoning</caption>
      <tr><th>NationalCadastralReference</th><td>F205_038900</td></tr>
      <tr><th>Label</th><td>389</td></tr>
    </table></body></html>"""
    parsed_z = parse_ade_getfeatureinfo_html(zoning_nat_ref_html)
    assert parsed_z["has_parcel"] is False
    assert parsed_z["has_zoning"] is True
    assert parsed_z["codice_belfiore"] == "F205"
    assert parsed_z["foglio"] == 389
    assert parsed_z["national_cadastral_zoning_ref"] == "F205_038900"


@pytest.mark.asyncio
async def test_r5t3_omi_geopoi_filters_non_dict_zones_and_resolves_monza_mb_metadata(
    http_client: HttpClient,
    db: Database,
) -> None:
    """R5T-3: GeoPOI filters non-dict zone_list entries and resolves Monza (F704) as provincia='MB', codice_istat='108033'."""
    svc = OmiService(http_client, db)
    with respx.mock:
        respx.get(f"{ADE_GEOPOI_BASE}/zoneomi.php").mock(
            return_value=httpx.Response(
                200,
                json=[
                    "malformed_string",
                    123,
                    None,
                    {
                        "LINK_ZONA": "MI00004001",
                        "FASCIA": "B",
                        "ZONA": "B1",
                        "DIZIONE": "CENTRO STORICO MONZA",
                    },
                ],
            )
        )
        respx.get(f"{ADE_GEOPOI_BASE}/stampaomi.php").mock(
            return_value=httpx.Response(200, text=SAMPLE_STAMPAOMI_HTML, headers={"content-type": "text/html"})
        )

        sem, chosen, bands = await svc._fetch_ade_geopoi_omi(
            "F704",
            zona="B1",
            semestre="20261",
            comune_name="Monza",
        )
        assert sem == "20261"
        assert len(chosen) == 1
        assert len(bands) >= 1

        cached_rows = await db.query_omi_quotations(codice_catastale="F704", zona="B1")
        assert len(cached_rows) >= 1
        for row in cached_rows:
            assert row["provincia"] == "MB"
            assert row["codice_istat"] == "108033"


@pytest.mark.asyncio
async def test_r5t4_omi_destinazione_normalization_and_unknown_rejection(
    http_client: HttpClient,
    db: Database,
) -> None:
    """R5T-4: Canonical _normalize_destinazione maps Italian aliases consistently and rejects unknown non-empty values."""
    from case_lombardia_mcp.models import OmiBand
    from case_lombardia_mcp.territorial.omi import (
        _compute_fairness,
        _has_requested_destinazione,
        _normalize_destinazione,
    )

    assert _normalize_destinazione(None) == "Residenziale"
    assert _normalize_destinazione("") == "Residenziale"
    assert _normalize_destinazione("   ") == "Residenziale"
    assert _normalize_destinazione("residenziale") == "Residenziale"
    assert _normalize_destinazione("Residenziali") == "Residenziale"
    assert _normalize_destinazione("commerciale") == "Commerciale"
    assert _normalize_destinazione("Commerciali") == "Commerciale"
    assert _normalize_destinazione("terziaria") == "Terziaria"
    assert _normalize_destinazione("terziario") == "Terziaria"
    assert _normalize_destinazione("uffici") == "Terziaria"
    assert _normalize_destinazione("produttiva") == "Produttiva"
    assert _normalize_destinazione("produttivo") == "Produttiva"
    assert _normalize_destinazione("industriale") == "Produttiva"
    assert _normalize_destinazione("box") == "Residenziale"
    assert _normalize_destinazione("box/posti auto") == "Residenziale"
    assert _normalize_destinazione("autorimesse") == "Residenziale"

    for bad_dest in ("agricola", "alberghiera", "unknown_sector"):
        with pytest.raises(ValueError, match="destinazione"):
            _normalize_destinazione(bad_dest)

    # Consistent alias matching in _has_requested_destinazione & _compute_fairness
    assert _has_requested_destinazione([{"destinazione": "Terziaria"}], "uffici") is True
    assert _has_requested_destinazione([{"destinazione": "Produttiva"}], "industriale") is True
    terz_band = OmiBand(
        destinazione="Terziaria",
        tipologia="Uffici",
        stato_conservativo="NORMALE",
        stato_prevalente=True,
        compr_min=3000.0,
        compr_max=5000.0,
    )
    _, mid, ratio, verdict = _compute_fairness(
        [terz_band],
        asking_price_eur=400_000.0,
        sqm=100.0,
        destinazione="uffici",
    )
    assert mid == pytest.approx(4000.0)
    assert ratio == pytest.approx(1.0)
    assert verdict == "fair"

    svc = OmiService(http_client, db)
    with pytest.raises(ValueError, match="destinazione"):
        await svc.get_valuation(comune="Milano", destinazione="agricola")

    # Alias "uffici" queries GeoPOI with /T/ (not silently /R/)
    with respx.mock:
        respx.get(f"{OMI_PORTALE_BASE}/stato.json").mock(return_value=httpx.Response(503))
        respx.get(f"{OMI_PORTALE_BASE}/quotazioni/OMI_20261.csv.gz").mock(return_value=httpx.Response(503))
        respx.get(f"{ADE_GEOPOI_BASE}/zoneomi.php").mock(
            side_effect=lambda req: (
                httpx.Response(200, json=[{"SEMESTRE": "20261"}])
                if req.url.params.get("richiesta") == "5"
                else httpx.Response(
                    200,
                    json=[{"LINK_ZONA": "MI00004001", "FASCIA": "B", "ZONA": "B1", "DIZIONE": "CENTRO"}],
                )
            )
        )
        stampa_route = respx.get(f"{ADE_GEOPOI_BASE}/stampaomi.php").mock(
            return_value=httpx.Response(200, text=SAMPLE_STAMPAOMI_HTML, headers={"content-type": "text/html"})
        )
        val = await svc.get_valuation(codice_catastale="F704", zona="B1", destinazione="uffici")
        assert stampa_route.called
        assert "/T/" in str(stampa_route.calls[0].request.url)
        assert all(b.destinazione == "Terziaria" for b in val.bands)


@pytest.mark.asyncio
async def test_r5d5_omi_coord_municipality_fallback_province_disambiguation(
    http_client: HttpClient,
    db: Database,
) -> None:
    """R5D-5: Coordinate municipality fallback disambiguates homonymous comuni by provincia via shared resolver."""
    svc = OmiService(http_client, db)
    assert hasattr(svc, "_resolve_quotations_with_geopoi_fallback")
    assert hasattr(svc, "_resolve_codcom_by_comune")

    await db.replace_omi_quotations(
        "20261",
        [
            {
                "semestre": "20261",
                "codice_catastale": "C301",
                "codice_istat": "013058",
                "comune": "CASTIGLIONE",
                "provincia": "CO",
                "zona": "B1",
                "destinazione": "Residenziale",
                "tipologia": "Abitazioni civili",
                "stato_conservativo": "NORMALE",
                "stato_prevalente": True,
                "compr_min": 1800.0,
                "compr_max": 2200.0,
            },
            {
                "semestre": "20261",
                "codice_catastale": "C312",
                "codice_istat": "020017",
                "comune": "CASTIGLIONE",
                "provincia": "MN",
                "zona": "B1",
                "destinazione": "Residenziale",
                "tipologia": "Abitazioni civili",
                "stato_conservativo": "NORMALE",
                "stato_prevalente": True,
                "compr_min": 1200.0,
                "compr_max": 1600.0,
            },
        ],
    )

    # Coordinate lookup where polygon mirror fails -> must pick MN (C312), NOT q_by_name[0] (CO / C301)!
    with respx.mock:
        for prov in ("BG", "BS", "CO", "CR", "LC", "LO", "MI", "MN", "PV", "SO", "VA"):
            respx.get(f"{OMI_PORTALE_BASE}/perimetri/{prov}.geojson.gz").mock(
                return_value=httpx.Response(503)
            )
        val = await svc.get_valuation(
            lat=45.3900,
            lon=10.4870,
            comune="Castiglione",
            provincia="MN",
        )
        assert val.codice_catastale == "C312"
        assert val.provincia == "MN"
        assert val.match_method == "local_municipality_fallback"
        assert val.bands[0].compr_min == pytest.approx(1200.0)


@pytest.mark.asyncio
async def test_r5t5_hydro_wms_falsy_avalanche_hml_dot_lookarounds_and_pgra_key_iteration(
    http_client: HttpClient,
    db: Database,
) -> None:
    """R5T-5: Dot lookarounds in _FLOOD_HML_TOKEN_RE, ISPRA WMS falsy/positive checks, and RL PGRA multi-key fallback."""
    from case_lombardia_mcp.territorial.hydro import _map_flood_code

    # 1) Dot lookarounds prevent Italian legal/altitude abbreviations from falsely mapping to P1/P2
    assert _map_flood_code("L.R. 12/2005") is None
    assert _map_flood_code("D.M. 14/01/2008") is None
    assert _map_flood_code("Quota 120 m s.l.m.") is None
    assert _map_flood_code("Scenario H") == "P3"
    assert _map_flood_code("Scenario M") == "P2"
    assert _map_flood_code("Scenario L") == "P1"

    svc = HydroService(http_client, db)

    # 2) ISPRA WMS falsy values ("no", "n", "assente", "nessuna", "nessuno", "0.0", "0,0") and
    #    non-affirmative metadata on valanghe/scenariop* must NOT falsely raise flood or avalanche hazards
    with respx.mock:
        respx.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            return_value=httpx.Response(503)
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(return_value=httpx.Response(503))
        respx.get(IDROGEO_WMS_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "type": "FeatureCollection",
                    "features": [
                        {
                            "id": "pericolosita_alluvioni.1",
                            "properties": {
                                "scenariop3": "no",
                                "scenariop2": "assente",
                                "scenariop1": "0,0",
                                "scenariop3_alt": "nessuna",
                                "scenariop2_alt": "0.0",
                                "scenariop1_alt": "n",
                                "scenariop3_note": "non applicabile",
                                "pericolosita": "L.R. 12/2005",
                            },
                        },
                        {
                            "id": "idrogeo_valanghe_pericolosita.1",
                            "properties": {
                                "ogc_fid": 42,
                                "comune": "Bormio",
                                "valanghe": "nessuno",
                                "pericolosita": "assente",
                            },
                        },
                    ],
                },
            )
        )
        res_clean = await svc.assess_hydro(46.4670, 10.3710)
        assert res_clean.flood_hazard_levels == []
        assert res_clean.max_flood_level is None
        assert "Pericolo valanghe" not in res_clean.vincoli
        assert res_clean.risk_tier == "low"

    # 3) RL PGRA layers 4-7 iterate candidate keys past unmapped "RP" until _map_flood_code matches
    with respx.mock:
        respx.get(f"{IDROGEO_BASE_URL}/pir/verifica_pericolosita_at_point").mock(
            return_value=httpx.Response(503)
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "layerId": 4,
                            "layerName": "PGRA Reticolo Principale",
                            "attributes": {
                                "SCENARIO": "RP",
                                "PERICOLOSITA": "P2",
                            },
                        },
                        {
                            "layerId": 5,
                            "layerName": "PGRA Reticolo Secondario",
                            "attributes": {
                                "CODSCENAR": "RP",
                                "CLASSE": "Elevata",
                            },
                        },
                    ]
                },
            )
        )
        res_pgra = await svc.assess_hydro(45.5100, 9.2100)
        assert res_pgra.flood_hazard_levels == ["P2", "P3"]
        assert res_pgra.max_flood_level == "P3"
        assert res_pgra.risk_tier == "very_high"


@pytest.mark.asyncio
async def test_r5t9_bridge_offline_seismic_hydrates_missing_ag_max_or_cod_istat_preserving_live_zona(
    http_client: HttpClient,
    db: Database,
) -> None:
    """R5T-9: bridge_offline_seismic hydrates missing ag_max_comune/cod_istat while preserving authoritative RL Layer 64 zona_sismica."""
    from case_lombardia_mcp.models import SeismicHazard

    facade = TerritorialService(http_client, db)

    # 1) Direct bridge call: authoritative live RL Layer 64 zona_sismica="2" with missing ag_max_comune & cod_istat
    live_rl = SeismicHazard(
        lat=45.4641,
        lon=9.1919,
        zona_sismica="2",
        zona_descrizione="Zona 2 – Sismicità medio-alta (0.15g < ag <= 0.25g)",
        ag_max_comune=None,
        ag_point=0.055,
        source_version="rl-attestato-live",
        degraded_features=[],
    )
    bridged = await facade.bridge_offline_seismic(live_rl, cod_istat="015146")
    assert bridged is not None
    assert bridged.cod_istat == "015146"
    assert bridged.comune == "Milano"
    assert bridged.provincia == "MI"
    assert bridged.ag_max_comune is not None
    # Authoritative live RL Layer 64 zona_sismica MUST be preserved (not overwritten by DPC "3")!
    assert bridged.zona_sismica == "2"

    # 2) End-to-end via assess_hazards(scope="all"): RL Layer 64 returns zona_sism="3" without cod_istat/comune,
    #    IdroGEO resolves Milano (015146) -> bridge hydrates cod_istat, comune, provincia, ag_max_comune!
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
        respx.get(RL_PERIC_SISMICA_IDENTIFY_URL).mock(
            return_value=httpx.Response(
                200,
                json={"results": [{"layerId": 0, "attributes": {"Classify.Pixel Value": "0.051"}}]},
            )
        )
        respx.get(RL_ATTESTATO_IDENTIFY_URL).mock(
            side_effect=lambda req: (
                httpx.Response(
                    200,
                    json={"results": [{"layerId": 64, "attributes": {"zona_sism": "Zona 3"}}]},
                )
                if req.url.params.get("layers") == "all:64,65"
                else httpx.Response(200, json={"results": []})
            )
        )
        hz = await facade.assess_hazards(45.4641, 9.1919, scope="all")
        assert hz.seismic is not None
        assert hz.seismic.zona_sismica == "3"
        assert hz.seismic.cod_istat == "015146"
        assert hz.seismic.comune == "Milano"
        assert hz.seismic.provincia == "MI"
        assert hz.seismic.ag_max_comune is not None







