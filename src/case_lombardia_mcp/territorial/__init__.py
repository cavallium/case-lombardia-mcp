"""Territorial due-diligence services (Catasto, OMI, Hydro, Seismic) and unified facade."""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from case_lombardia_mcp.db import Database
from case_lombardia_mcp.geo_math import validate_lombardia_coords
from case_lombardia_mcp.http_client import HttpClient
from case_lombardia_mcp.models import (
    CadastreInfo,
    ContractType,
    HazardAssessment,
    HydroHazard,
    OmiValuation,
    SeismicHazard,
)
from case_lombardia_mcp.shared_utils import (
    TIER_RANK,
    combine_risk_tiers,
    dedupe_preserve,
    seismic_to_tier,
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
    "TIER_RANK",
    "CatastoService",
    "HydroService",
    "OmiService",
    "SeismicService",
    "TerritorialService",
    "build_getmap_url",
    "combine_risk_tiers",
    "dedupe_preserve",
    "parse_ade_getfeatureinfo_html",
    "seismic_to_tier",
]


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
        contract_type: ContractType = "sale",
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
            contract_type=contract_type,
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
        """Bridge a municipality identity to the offline DPC seismic table when live seismic data is missing, derived, or incomplete."""
        if not (cod_istat or comune):
            return seismic_res
        needs_bridge = (
            seismic_res is None
            or seismic_res.zona_sismica is None
            or "zona_derived_from_point_ag" in seismic_res.degraded_features
            or seismic_res.ag_max_comune is None
            or seismic_res.cod_istat is None
        )
        if not needs_bridge:
            return seismic_res

        try:
            offline_seismic = await self.seismic.assess_seismic(
                cod_istat=cod_istat,
                comune=comune,
                provincia=provincia,
            )
        except Exception:
            return seismic_res

        if offline_seismic.zona_sismica is None:
            return seismic_res

        if seismic_res is None:
            if lat is not None and lon is not None:
                return offline_seismic.model_copy(update={"lat": lat, "lon": lon})
            return offline_seismic

        has_authoritative_live_zona = (
            seismic_res.zona_sismica is not None
            and "zona_derived_from_point_ag" not in seismic_res.degraded_features
        )
        final_zona = (
            seismic_res.zona_sismica
            if has_authoritative_live_zona
            else offline_seismic.zona_sismica
        )
        final_zona_desc = (
            seismic_res.zona_descrizione or offline_seismic.zona_descrizione
            if has_authoritative_live_zona
            else offline_seismic.zona_descrizione
        )
        merged_degraded = [
            flag
            for flag in dedupe_preserve(
                [
                    *seismic_res.degraded_features,
                    *offline_seismic.degraded_features,
                ]
            )
            if flag != "zona_derived_from_point_ag"
        ]
        return seismic_res.model_copy(
            update={
                "cod_istat": offline_seismic.cod_istat or seismic_res.cod_istat,
                "comune": offline_seismic.comune or seismic_res.comune,
                "provincia": offline_seismic.provincia or seismic_res.provincia,
                "zona_sismica": final_zona,
                "zona_descrizione": final_zona_desc,
                "ag_max_comune": (
                    offline_seismic.ag_max_comune
                    if offline_seismic.ag_max_comune is not None
                    else seismic_res.ag_max_comune
                ),
                "source_version": offline_seismic.source_version,
                "degraded_features": merged_degraded,
                "attributions": dedupe_preserve(
                    [
                        *seismic_res.attributions,
                        *offline_seismic.attributions,
                    ]
                ),
            }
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
        raw_scope: Any = scope
        if raw_scope not in ("all", "hydro", "seismic"):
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
            for res in (h_out, s_out):
                if isinstance(res, BaseException) and not isinstance(res, Exception):
                    raise res
            if isinstance(h_out, HydroHazard):
                hydro_res = h_out
            else:
                degraded.append("hydro_branch_failed")
            if isinstance(s_out, SeismicHazard):
                seismic_res = s_out
            else:
                degraded.append("seismic_branch_failed")

            # Bridge hydro-resolved (or input / seismic-resolved) cod_istat/comune to offline DPC
            # seismic table when live seismic data is missing, derived, or lacks ag_max_comune/cod_istat.
            bridge_cod_istat = (
                (hydro_res.cod_istat if hydro_res is not None else None)
                or cod_istat
                or (seismic_res.cod_istat if seismic_res is not None else None)
            )
            bridge_comune = (
                (hydro_res.comune if hydro_res is not None else None)
                or comune
                or (seismic_res.comune if seismic_res is not None else None)
            )
            if bridge_cod_istat or bridge_comune:
                seismic_res = await self.bridge_offline_seismic(
                    seismic_res,
                    cod_istat=bridge_cod_istat,
                    comune=bridge_comune,
                    provincia=provincia,
                    lat=lat,
                    lon=lon,
                )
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

        overall_tier = combine_risk_tiers(
            hydro_res.risk_tier if hydro_res is not None else "unknown",
            seismic_to_tier(seismic_res.zona_sismica if seismic_res is not None else None),
        )

        return HazardAssessment(
            scope=scope,
            lat=lat,
            lon=lon,
            hydro=hydro_res,
            seismic=seismic_res,
            overall_risk_tier=overall_tier,
            degraded_features=dedupe_preserve(degraded),
            attributions=dedupe_preserve(attributions),
        )
