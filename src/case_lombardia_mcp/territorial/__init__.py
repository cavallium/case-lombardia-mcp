"""Territorial due-diligence services (Catasto, OMI, Hydro, Seismic) and unified facade."""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from case_lombardia_mcp.db import Database
from case_lombardia_mcp.geo_math import validate_lombardia_coords
from case_lombardia_mcp.http_client import HttpClient
from case_lombardia_mcp.models import (
    CadastreInfo,
    HazardAssessment,
    HazardRiskTier,
    HydroHazard,
    OmiValuation,
    SeismicHazard,
)
from case_lombardia_mcp.territorial.catasto import (
    CatastoService,
    build_getmap_url,
    parse_ade_getfeatureinfo_html,
)
from case_lombardia_mcp.territorial.hydro import HydroService
from case_lombardia_mcp.territorial.omi import OmiService
from case_lombardia_mcp.territorial.seismic import SeismicService

__all__ = [
    "CatastoService",
    "HydroService",
    "OmiService",
    "SeismicService",
    "TerritorialService",
    "build_getmap_url",
    "parse_ade_getfeatureinfo_html",
]

_TIER_RANK: dict[HazardRiskTier, int] = {
    "unknown": 0,
    "low": 1,
    "moderate": 2,
    "high": 3,
    "very_high": 4,
}


def _seismic_to_tier(seismic: SeismicHazard | None) -> HazardRiskTier:
    if seismic is None or not seismic.zona_sismica:
        return "unknown"
    mapping: dict[str, HazardRiskTier] = {
        "1": "very_high",
        "2": "high",
        "3": "moderate",
        "4": "low",
    }
    return mapping.get(str(seismic.zona_sismica).strip(), "unknown")


def _combine_risk_tiers(*tiers: HazardRiskTier) -> HazardRiskTier:
    best: HazardRiskTier = "unknown"
    best_rank = 0
    for t in tiers:
        r = _TIER_RANK.get(t, 0)
        if r > best_rank:
            best = t
            best_rank = r
    return best


def _dedupe_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


class TerritorialService:
    """Unified facade combining Catasto, OMI, Hydro, and Seismic territorial services."""

    def __init__(
        self,
        http: HttpClient,
        db: Database,
        *,
        idrogeo_timeout_s: float | None = None,
    ) -> None:
        self.catasto = CatastoService(http, db)
        self.omi = OmiService(http, db, catasto=self.catasto)
        self.hydro = HydroService(http, db, idrogeo_timeout_s=idrogeo_timeout_s)
        self.seismic = SeismicService(http, db)

    async def lookup_parcel(
        self,
        lat: float,
        lon: float,
        *,
        provincia: str | None = None,
        allow_border_override: bool = False,
    ) -> CadastreInfo:
        return await self.catasto.lookup_parcel(
            lat,
            lon,
            provincia=provincia,
            allow_border_override=allow_border_override,
        )

    async def get_valuation(
        self,
        *,
        lat: float | None = None,
        lon: float | None = None,
        comune: str | None = None,
        codice_catastale: str | None = None,
        provincia: str | None = None,
        zona: str | None = None,
        destinazione: str = "Residenziale",
        tipologia: str | None = None,
        asking_price_eur: float | None = None,
        sqm: float | None = None,
        semestre: str | None = None,
        allow_border_override: bool = False,
    ) -> OmiValuation:
        return await self.omi.get_valuation(
            lat=lat,
            lon=lon,
            comune=comune,
            codice_catastale=codice_catastale,
            provincia=provincia,
            zona=zona,
            destinazione=destinazione,
            tipologia=tipologia,
            asking_price_eur=asking_price_eur,
            sqm=sqm,
            semestre=semestre,
            allow_border_override=allow_border_override,
        )

    async def sync_all_lombardia_omi(self, *, force: bool = False) -> dict[str, Any]:
        return await self.omi.sync_all_lombardia_omi(force=force)

    async def assess_hydro(
        self,
        lat: float,
        lon: float,
        *,
        radius_meter: int = 50,
        cod_com: str | None = None,
        allow_border_override: bool = False,
    ) -> HydroHazard:
        return await self.hydro.assess_hydro(
            lat,
            lon,
            radius_meter=radius_meter,
            cod_com=cod_com,
            allow_border_override=allow_border_override,
        )

    async def assess_seismic(
        self,
        *,
        lat: float | None = None,
        lon: float | None = None,
        cod_istat: str | None = None,
        comune: str | None = None,
        provincia: str | None = None,
        allow_border_override: bool = False,
    ) -> SeismicHazard:
        return await self.seismic.assess_seismic(
            lat=lat,
            lon=lon,
            cod_istat=cod_istat,
            comune=comune,
            provincia=provincia,
            allow_border_override=allow_border_override,
        )

    async def assess_hazards(
        self,
        lat: float,
        lon: float,
        *,
        scope: Literal["all", "hydro", "seismic"] = "all",
        radius_meter: int = 50,
        cod_istat: str | None = None,
        comune: str | None = None,
        provincia: str | None = None,
        allow_border_override: bool = False,
    ) -> HazardAssessment:
        """Run unified hydro and/or seismic hazard assessment for Lombardia coordinates."""
        if scope not in ("all", "hydro", "seismic"):
            raise ValueError(f"Invalid hazard scope {scope!r}; expected 'all', 'hydro', or 'seismic'")
        lat, lon = validate_lombardia_coords(
            lat, lon, allow_border_override=allow_border_override
        )

        hydro_res: HydroHazard | None = None
        seismic_res: SeismicHazard | None = None
        degraded: list[str] = []
        attributions: list[str] = []

        if scope == "all":
            h_out, s_out = await asyncio.gather(
                self.hydro.assess_hydro(
                    lat,
                    lon,
                    radius_meter=radius_meter,
                    cod_com=cod_istat,
                    allow_border_override=allow_border_override,
                ),
                self.seismic.assess_seismic(
                    lat=lat,
                    lon=lon,
                    cod_istat=cod_istat,
                    comune=comune,
                    provincia=provincia,
                    allow_border_override=allow_border_override,
                ),
                return_exceptions=True,
            )
            if isinstance(h_out, HydroHazard):
                hydro_res = h_out
            else:
                degraded.append("hydro_branch_failed")
            if isinstance(s_out, SeismicHazard):
                seismic_res = s_out
            else:
                degraded.append("seismic_branch_failed")
        elif scope == "hydro":
            hydro_res = await self.hydro.assess_hydro(
                lat,
                lon,
                radius_meter=radius_meter,
                cod_com=cod_istat,
                allow_border_override=allow_border_override,
            )
        else:
            seismic_res = await self.seismic.assess_seismic(
                lat=lat,
                lon=lon,
                cod_istat=cod_istat,
                comune=comune,
                provincia=provincia,
                allow_border_override=allow_border_override,
            )

        if hydro_res is not None:
            degraded.extend(hydro_res.degraded_features)
            attributions.extend(hydro_res.attributions)
        if seismic_res is not None:
            degraded.extend(seismic_res.degraded_features)
            attributions.extend(seismic_res.attributions)

        overall_tier = _combine_risk_tiers(
            hydro_res.risk_tier if hydro_res is not None else "unknown",
            _seismic_to_tier(seismic_res),
        )

        return HazardAssessment(
            scope=scope,
            lat=lat,
            lon=lon,
            hydro=hydro_res,
            seismic=seismic_res,
            overall_risk_tier=overall_tier,
            degraded_features=_dedupe_preserve(degraded),
            attributions=_dedupe_preserve(attributions),
        )
