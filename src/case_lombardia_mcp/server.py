"""Unified case-lombardia-mcp stdio MCP server exposing all 18 real-estate & due-diligence tools."""

from __future__ import annotations

import functools
import logging
import math
import sqlite3
from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal, TypeVar, overload

from pydantic import AfterValidator, BeforeValidator

try:
    from mcp.server.mcpserver import MCPServer as _MCPServerBase
    from mcp.server.mcpserver.exceptions import ToolError as _ToolError
except ImportError:  # pragma: no cover - fallback for mcp 1.x
    from mcp.server.fastmcp import FastMCP as _MCPServerBase  # type: ignore[attr-defined,no-redef]
    from mcp.server.fastmcp.exceptions import ToolError as _ToolError  # type: ignore[no-redef]

from case_lombardia_mcp import __version__
from case_lombardia_mcp.geo_math import CoordinateValidationError
from case_lombardia_mcp.http_client import RedactedHttpError, redact_secrets
from case_lombardia_mcp.intelligence import (
    build_default_profile,
    calculate_tco_mortgage,
    validate_financial_ctx,
    validate_hard_rules,
    validate_soft_weights,
)
from case_lombardia_mcp.models import (
    BuyerProfile,
    ContractType,
    PortalName,
    SearchPropertyType,
    SearchQuery,
    ShortlistStatus,
)
from case_lombardia_mcp.orchestrator import (
    MAX_GEOCODE_LIMIT,
    CaseLombardiaOrchestrator,
    validate_commute_destinations,
)
from case_lombardia_mcp.portals import ImportParseError, ImportSecurityError

logger = logging.getLogger(__name__)

_F = TypeVar("_F", bound=Callable[..., Any])


def _reject_bool(v: Any) -> Any:
    """Reject JSON/Python booleans on numeric MCP parameters while preserving whole-float/int coercion."""
    if isinstance(v, bool):
        raise ValueError(f"Boolean value {v!r} is not allowed for numeric parameter")
    return v


def _require_finite(v: float) -> float:
    """Reject NaN and +/-Infinity on float MCP parameters (including JSON strings)."""
    if not math.isfinite(v):
        raise ValueError(f"Numeric parameter must be finite, got {v!r}")
    return v


NonBoolInt = Annotated[int, BeforeValidator(_reject_bool)]
NonBoolFloat = Annotated[
    float,
    BeforeValidator(_reject_bool),
    AfterValidator(_require_finite),
]

_ANTICIPATED_TOOL_ERRORS = (
    ValueError,
    KeyError,
    TypeError,
    CoordinateValidationError,
    ImportSecurityError,
    ImportParseError,
    RedactedHttpError,
)


@overload
def _handle_tool_errors(fn: _F) -> _F: ...


@overload
def _handle_tool_errors(
    fn: None = None,
    *,
    extra_secrets: Callable[[], Iterable[str]] | Iterable[str] = (),
) -> Callable[[_F], _F]: ...


def _handle_tool_errors(
    fn: _F | None = None,
    *,
    extra_secrets: Callable[[], Iterable[str]] | Iterable[str] = (),
) -> Any:
    """Convert anticipated domain/validation exceptions into secret-redacted MCP ToolError."""

    def _decorator(inner: _F) -> _F:
        @functools.wraps(inner)
        async def _wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                return await inner(*args, **kwargs)
            except sqlite3.IntegrityError:
                raise _ToolError(
                    "Database integrity error: referenced record does not exist or violates a constraint."
                ) from None
            except _ANTICIPATED_TOOL_ERRORS as exc:
                secrets = extra_secrets() if callable(extra_secrets) else extra_secrets
                raise _ToolError(redact_secrets(str(exc), extra_secrets=secrets)) from None

        return _wrapper  # type: ignore[return-value]

    if fn is not None:
        return _decorator(fn)
    return _decorator

EXPECTED_TOOL_NAMES: tuple[str, ...] = (
    "search_listings",
    "inspect_tracked_properties",
    "import_listings",
    "resolve_portal_location",
    "catasto_lookup_parcel",
    "omi_get_valuation",
    "hazard_assessment",
    "maps_geocode",
    "maps_neighborhood_audit",
    "maps_commute_matrix",
    "maps_environment_check",
    "pro_analyze_listing_risks",
    "pro_calculate_tco_mortgage",
    "pro_buyer_profile",
    "pro_score_and_rank",
    "pro_shortlist",
    "property_full_dossier",
    "system_status_and_sync",
)


def create_server(
    orchestrator: CaseLombardiaOrchestrator | None = None,
) -> tuple[Any, CaseLombardiaOrchestrator]:
    """Create and configure the unified case-lombardia-mcp server with all 18 tools."""
    orch = orchestrator or CaseLombardiaOrchestrator()

    @asynccontextmanager
    async def _lifespan(_server: Any) -> AsyncIterator[dict[str, Any]]:
        await orch.initialize()
        try:
            yield {"orchestrator": orch}
        finally:
            await orch.aclose()

    mcp = _MCPServerBase(
        "case-lombardia-mcp",
        instructions=(
            "Unified real-estate search, Italian cadastre/OMI/hazard due-diligence, "
            "geospatial audit (driving, cycling, walking), and picky-buyer intelligence "
            "server for Lombardia, Italy."
        ),
        lifespan=_lifespan,
    )
    _tool_error_guard = _handle_tool_errors(
        extra_secrets=lambda: orch.settings.secret_values()
    )

    # ------------------------------------------------------------------
    # 1. search_listings
    # ------------------------------------------------------------------
    @mcp.tool()
    @_tool_error_guard
    async def search_listings(
        contract_type: ContractType = "sale",
        property_type: SearchPropertyType = "apartment",
        provincia: str | None = None,
        comune: str | None = None,
        istat_code: str | None = None,
        zone: str | None = None,
        keywords: str | None = None,
        min_price: NonBoolInt | None = None,
        max_price: NonBoolInt | None = None,
        min_sqm: NonBoolInt | None = None,
        max_sqm: NonBoolInt | None = None,
        min_rooms: NonBoolInt | None = None,
        max_rooms: NonBoolInt | None = None,
        min_bathrooms: NonBoolInt | None = None,
        energy_class: str | None = None,
        is_furnished: bool | None = None,
        seller_type: Literal["all", "private", "agency"] = "all",
        lat: NonBoolFloat | None = None,
        lon: NonBoolFloat | None = None,
        radius_m: NonBoolInt | None = None,
        portals: list[str] | None = None,
        sort: Literal["date_desc", "price_asc", "price_desc", "relevance"] = "date_desc",
        limit: NonBoolInt = 30,
        offset: NonBoolInt = 0,
        ingest: bool = True,
    ) -> dict[str, Any]:
        """Search Lombardia real-estate listings across Subito, Immobiliare, Idealista, and Casa.

        Auto-ingests results into SQLite, deduplicates cross-portal listings into canonical clusters,
        runs Italian red-flag NLP, and returns honest per-portal status with pre-filtered search URLs.
        """
        query = SearchQuery(
            contract_type=contract_type,
            property_type=property_type,
            provincia=provincia,
            comune=comune,
            istat_code=istat_code,
            zone=zone,
            keywords=keywords,
            min_price=min_price,
            max_price=max_price,
            min_sqm=min_sqm,
            max_sqm=max_sqm,
            min_rooms=min_rooms,
            max_rooms=max_rooms,
            min_bathrooms=min_bathrooms,
            energy_class=energy_class,
            is_furnished=is_furnished,
            seller_type=seller_type,
            lat=lat,
            lon=lon,
            radius_m=radius_m,
            portals=portals or ["subito", "immobiliare", "idealista", "casa"],
            sort=sort,
            limit=limit,
            offset=offset,
        )
        res = await orch.search_listings(query, ingest=ingest)
        return res.model_dump()

    # ------------------------------------------------------------------
    # 2. inspect_tracked_properties
    # ------------------------------------------------------------------
    @mcp.tool()
    @_tool_error_guard
    async def inspect_tracked_properties(
        action: Literal[
            "inspect",
            "list_clusters",
            "price_drops",
            "price_spreads",
            "possible_duplicates",
            "mark_removed",
        ] = "inspect",
        subito_urn: str | None = None,
        cluster_id: str | None = None,
        listing_id: NonBoolInt | None = None,
        portal: str | None = None,
        portal_listing_id: str | None = None,
        comune: str | None = None,
        provincia: str | None = None,
        contract_type: ContractType | None = None,
        min_price: NonBoolFloat | None = None,
        max_price: NonBoolFloat | None = None,
        min_spread_pct: NonBoolFloat = 0.0,
        removed_status: Literal["removed", "expired"] = "removed",
        limit: NonBoolInt = 50,
    ) -> dict[str, Any]:
        """Inspect a live Subito URN or tracked listing/cluster, list price drops/spreads, or mark removed.

        Supports price-drop snapshot history, multi-agency price spreads, possible duplicates,
        relisting history, and explicit mark_removed status updates.
        """
        return await orch.inspect_tracked_properties(
            action=action,
            subito_urn=subito_urn,
            cluster_id=cluster_id,
            listing_id=listing_id,
            portal=portal,
            portal_listing_id=portal_listing_id,
            comune=comune,
            provincia=provincia,
            contract_type=contract_type,
            min_price=min_price,
            max_price=max_price,
            min_spread_pct=min_spread_pct,
            removed_status=removed_status,
            limit=limit,
        )

    # ------------------------------------------------------------------
    # 3. import_listings
    # ------------------------------------------------------------------
    @mcp.tool()
    @_tool_error_guard
    async def import_listings(
        source_type: Literal["html", "json", "file", "manual", "url", "subito_urn"],
        content: str | dict[str, Any] | list[Any] | None = None,
        file_path: str | None = None,
        url: str | None = None,
        portal: PortalName | None = None,
        ingest: bool = True,
    ) -> dict[str, Any]:
        """Import listings offline from saved HTML/JSON/manual data, confined import dir, or allowlisted Subito URN.

        Enforces strict security guards: never fetches arbitrary URLs, confines local files to
        CASE_LOMBARDIA_IMPORT_DIR (.html/.htm/.json, <=15 MiB), and runs deduplication + red-flag NLP.
        """
        return await orch.import_listings(
            source_type=source_type,
            content=content,
            file_path=file_path,
            url=url,
            portal=portal,
            ingest=ingest,
        )

    # ------------------------------------------------------------------
    # 4. resolve_portal_location
    # ------------------------------------------------------------------
    @mcp.tool()
    @_tool_error_guard
    async def resolve_portal_location(
        provincia: str | None = None,
        comune: str | None = None,
        zone: str | None = None,
        contract_type: ContractType = "sale",
        property_type: SearchPropertyType = "apartment",
    ) -> dict[str, Any]:
        """Resolve Lombardia province/comune/zone IDs across Subito & Immobiliare plus canonical search URLs."""
        await orch.initialize()
        return await orch.portals.resolve_location(
            provincia=provincia,
            comune=comune,
            zone=zone,
            contract_type=contract_type,
            property_type=property_type,
        )

    # ------------------------------------------------------------------
    # 5. catasto_lookup_parcel
    # ------------------------------------------------------------------
    @mcp.tool()
    @_tool_error_guard
    async def catasto_lookup_parcel(
        lat: NonBoolFloat,
        lon: NonBoolFloat,
        provincia: str | None = None,
        allow_border_override: bool = False,
    ) -> dict[str, Any]:
        """Look up official Italian cadastral parcel (codice Belfiore, foglio, particella) and RL polygon.

        Queries Agenzia delle Entrate INSPIRE WMS 1.3.0 (EPSG:6706) enriched with Regione Lombardia
        CatastoRL vector geometry, area, desc_qualita, and a ready-to-open GetMap PNG URL.
        """
        await orch.initialize()
        res = await orch.territorial.lookup_parcel(
            lat,
            lon,
            provincia=provincia,
            allow_border_override=allow_border_override,
        )
        return res.model_dump()

    # ------------------------------------------------------------------
    # 6. omi_get_valuation
    # ------------------------------------------------------------------
    @mcp.tool()
    @_tool_error_guard
    async def omi_get_valuation(
        lat: NonBoolFloat | None = None,
        lon: NonBoolFloat | None = None,
        comune: str | None = None,
        codice_catastale: str | None = None,
        provincia: str | None = None,
        zona: str | None = None,
        contract_type: ContractType = "sale",
        destinazione: str = "Residenziale",
        tipologia: str | None = None,
        asking_price_eur: NonBoolFloat | None = None,
        sqm: NonBoolFloat | None = None,
        semestre: str | None = None,
        allow_border_override: bool = False,
    ) -> dict[str, Any]:
        """Retrieve Lombardia 2026/1 OMI EUR/m2 sale & rent bands, zone polygon match, and fair price ratio."""
        await orch.initialize()
        res = await orch.territorial.get_valuation(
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
        return res.model_dump()

    # ------------------------------------------------------------------
    # 7. hazard_assessment
    # ------------------------------------------------------------------
    @mcp.tool()
    @_tool_error_guard
    async def hazard_assessment(
        lat: NonBoolFloat,
        lon: NonBoolFloat,
        scope: Literal["all", "hydro", "seismic"] = "all",
        radius_meter: NonBoolInt = 50,
        cod_istat: str | None = None,
        comune: str | None = None,
        provincia: str | None = None,
        allow_border_override: bool = False,
    ) -> dict[str, Any]:
        """Run Lombardia hydrogeological (PGRA flood, PAI/IFFI landslides, RL geological class) & seismic hazard audit."""
        await orch.initialize()
        res = await orch.territorial.assess_hazards(
            lat,
            lon,
            scope=scope,
            radius_meter=radius_meter,
            cod_istat=cod_istat,
            comune=comune,
            provincia=provincia,
            allow_border_override=allow_border_override,
        )
        return res.model_dump()

    # ------------------------------------------------------------------
    # 8. maps_geocode
    # ------------------------------------------------------------------
    @mcp.tool()
    @_tool_error_guard
    async def maps_geocode(
        query: str | None = None,
        lat: NonBoolFloat | None = None,
        lon: NonBoolFloat | None = None,
        structured: dict[str, str] | None = None,
        limit: NonBoolInt = 3,
        allow_border_override: bool = False,
    ) -> dict[str, Any]:
        """Forward or reverse geocode an address or coordinate in Lombardia (Google Maps -> Nominatim fallback)."""
        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit < 1
            or limit > MAX_GEOCODE_LIMIT
        ):
            raise ValueError(
                f"limit must be an integer between 1 and {MAX_GEOCODE_LIMIT}, got {limit!r}"
            )
        await orch.initialize()
        if (query and query.strip()) or structured:
            points = await orch.maps.geocode(
                (query or "").strip(),
                structured=structured,
                limit=limit,
                allow_border_override=allow_border_override,
            )
            return {
                "mode": "forward",
                "count": len(points),
                "results": [pt.model_dump() for pt in points],
            }
        if lat is not None and lon is not None:
            pt = await orch.maps.reverse_geocode(
                lat,
                lon,
                allow_border_override=allow_border_override,
            )
            return {
                "mode": "reverse",
                "count": 1,
                "results": [pt.model_dump()],
            }
        raise ValueError("Provide either 'query'/'structured' for forward geocoding or (lat, lon) for reverse geocoding.")

    # ------------------------------------------------------------------
    # 9. maps_neighborhood_audit
    # ------------------------------------------------------------------
    @mcp.tool()
    @_tool_error_guard
    async def maps_neighborhood_audit(
        lat: NonBoolFloat,
        lon: NonBoolFloat,
        radius_m: NonBoolInt = 700,
        include_ratings: bool = False,
        allow_border_override: bool = False,
    ) -> dict[str, Any]:
        """Audit nearby amenities, road/rail/industrial noise sources, Lombardia airport corridors, and 0-100 scores."""
        await orch.initialize()
        res = await orch.maps.neighborhood_audit(
            lat,
            lon,
            radius_m=radius_m,
            include_ratings=include_ratings,
            allow_border_override=allow_border_override,
        )
        return res.model_dump()

    # ------------------------------------------------------------------
    # 10. maps_commute_matrix
    # ------------------------------------------------------------------
    @mcp.tool()
    @_tool_error_guard
    async def maps_commute_matrix(
        origin_lat: NonBoolFloat,
        origin_lon: NonBoolFloat,
        destinations: list[dict[str, Any]],
        mode: str = "drive",
        departure_time: str | None = None,
        allow_border_override: bool = False,
    ) -> dict[str, Any]:
        """Compute multi-POI travel times and distances for private road/path modes: drive, bike, or walk only.

        Each destination dict must include 'name', 'lat', and 'lon'. Uses Google Routes v2 when
        configured, falling back automatically to Valhalla FOSSGIS and FOSSGIS OSRM.
        """
        validate_commute_destinations(
            destinations,
            allow_border_override=allow_border_override,
        )
        await orch.initialize()
        res = await orch.maps.commute_matrix(
            origin_lat,
            origin_lon,
            destinations,
            mode=mode,
            departure_time=departure_time,
            allow_border_override=allow_border_override,
        )
        return res.model_dump()

    # ------------------------------------------------------------------
    # 11. maps_environment_check
    # ------------------------------------------------------------------
    @mcp.tool()
    @_tool_error_guard
    async def maps_environment_check(
        lat: NonBoolFloat,
        lon: NonBoolFloat,
        include_radon: bool = True,
        allow_border_override: bool = False,
    ) -> dict[str, Any]:
        """Check Air Quality (CAMS/Google), Solar irradiance, Elevation DEM, Street View metadata, and RL PRIM Radon."""
        await orch.initialize()
        res = await orch.maps.environment_check(
            lat,
            lon,
            include_radon=include_radon,
            allow_border_override=allow_border_override,
        )
        return res.model_dump()

    # ------------------------------------------------------------------
    # 12. pro_analyze_listing_risks
    # ------------------------------------------------------------------
    @mcp.tool()
    @_tool_error_guard
    async def pro_analyze_listing_risks(
        title: str = "",
        description: str = "",
        cluster_id: str | None = None,
        ape_class: str | None = None,
        provincia: str | None = None,
        sqm: NonBoolFloat | None = None,
        floor_num: NonBoolFloat | None = None,
        has_elevator: bool | None = None,
        heating_type: str | None = None,
        contract_type: ContractType | None = None,
    ) -> dict[str, Any]:
        """Run deterministic clause-bounded Italian red-flag NLP and APE / EU EPBD 2024/1275 Zone E/F audit."""
        res = await orch.analyze_listing_risks(
            title=title,
            description=description,
            cluster_id=cluster_id,
            ape_class=ape_class,
            provincia=provincia,
            sqm=sqm,
            floor_num=floor_num,
            has_elevator=has_elevator,
            heating_type=heating_type,
            contract_type=contract_type,
        )
        return res.model_dump()

    # ------------------------------------------------------------------
    # 13. pro_calculate_tco_mortgage
    # ------------------------------------------------------------------
    @mcp.tool()
    @_tool_error_guard
    async def pro_calculate_tco_mortgage(
        price_eur: NonBoolFloat,
        contract_type: ContractType = "sale",
        prima_casa: bool = True,
        seller_type: Literal["private", "builder"] = "private",
        is_luxury: bool = False,
        rendita_catastale: NonBoolFloat | None = None,
        provincia: str | None = None,
        comune: str | None = None,
        sqm: NonBoolFloat | None = None,
        ape_class: str | None = None,
        condo_fees_monthly: NonBoolFloat = 0.0,
        annual_energy_cost_eur: NonBoolFloat | None = None,
        agency_fee_pct: NonBoolFloat | None = None,
        down_payment_eur: NonBoolFloat | None = None,
        down_payment_pct: NonBoolFloat = 20.0,
        base_tan_pct: NonBoolFloat = 3.0,
        term_years: NonBoolInt = 25,
        net_monthly_income: NonBoolFloat | None = None,
        renovation_capex_eur: NonBoolFloat = 0.0,
        comparable_monthly_rent_eur: NonBoolFloat | None = None,
        equity_opportunity_rate_pct: NonBoolFloat = 3.0,
        deposit_months: NonBoolInt = 3,
        cedolare_secca: bool = True,
    ) -> dict[str, Any]:
        """Compute Italian closing costs (Registro vs IVA), French mortgage stress tests (+50..+300 bps), and 1/5/10-yr TCO."""
        res = calculate_tco_mortgage(
            price_eur=price_eur,
            contract_type=contract_type,
            prima_casa=prima_casa,
            seller_type=seller_type,
            is_luxury=is_luxury,
            rendita_catastale=rendita_catastale,
            provincia=provincia,
            comune=comune,
            sqm=sqm,
            ape_class=ape_class,
            condo_fees_monthly=condo_fees_monthly,
            annual_energy_cost_eur=annual_energy_cost_eur,
            agency_fee_pct=agency_fee_pct,
            down_payment_eur=down_payment_eur,
            down_payment_pct=down_payment_pct,
            base_tan_pct=base_tan_pct,
            term_years=term_years,
            net_monthly_income=net_monthly_income,
            renovation_capex_eur=renovation_capex_eur,
            comparable_monthly_rent_eur=comparable_monthly_rent_eur,
            equity_opportunity_rate_pct=equity_opportunity_rate_pct,
            deposit_months=deposit_months,
            cedolare_secca=cedolare_secca,
        )
        return res.model_dump()

    # ------------------------------------------------------------------
    # 14. pro_buyer_profile
    # ------------------------------------------------------------------
    @mcp.tool()
    @_tool_error_guard
    async def pro_buyer_profile(
        action: Literal["save", "get", "list", "delete", "create_default"] = "list",
        profile_id: str | None = None,
        name: str | None = None,
        contract_type: ContractType | None = None,
        is_default: bool | None = None,
        hard_rules: dict[str, Any] | None = None,
        soft_weights: dict[str, NonBoolFloat] | None = None,
        commute_pois: list[dict[str, Any]] | None = None,
        financial_ctx: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create, update, inspect, list, or delete named picky-buyer profiles stored in SQLite."""
        raw_action: Any = action
        if raw_action not in ("save", "get", "list", "delete", "create_default"):
            raise ValueError(f"Unsupported pro_buyer_profile action: {action!r}")
        await orch.initialize()
        pid = profile_id.strip() if profile_id is not None else None
        clean_name = name.strip() if isinstance(name, str) and name.strip() else None

        if action == "list":
            profiles = await orch.buyer_intel.list_profiles()
            return {
                "action": "list",
                "count": len(profiles),
                "profiles": [p.model_dump() for p in profiles],
            }

        if action == "get":
            if profile_id is not None:
                if not pid:
                    raise ValueError(
                        "Provide a non-empty 'profile_id' or omit it to fetch the default profile."
                    )
                found = await orch.buyer_intel.get_profile(pid)
                return {
                    "action": "get",
                    "found": found is not None,
                    "profile": found.model_dump() if found else None,
                }
            default_prof = await orch.buyer_intel.get_default_profile(
                contract_type=contract_type or "sale"
            )
            if default_prof.created_at is None:
                return {
                    "action": "get",
                    "found": False,
                    "ephemeral_default": True,
                    "profile": default_prof.model_dump(),
                }
            return {
                "action": "get",
                "found": True,
                "ephemeral_default": False,
                "profile": default_prof.model_dump(),
            }

        if action == "delete":
            if not pid:
                raise ValueError("Provide a non-empty 'profile_id' when action='delete'.")
            deleted = await orch.buyer_intel.delete_profile(pid)
            return {"action": "delete", "profile_id": pid, "deleted": deleted}

        if action == "create_default":
            if profile_id is not None and not pid:
                raise ValueError("Provide a non-empty 'profile_id' when specified.")
            base = build_default_profile(
                profile_id=pid,
                name=clean_name,
                contract_type=contract_type or "sale",
                is_default=True,
            )
            saved = await orch.buyer_intel.save_profile(base)
            return {"action": "create_default", "profile": saved.model_dump()}

        # action == "save"
        if not pid:
            raise ValueError("Provide a non-empty 'profile_id' when action='save'.")
        if commute_pois:
            validate_commute_destinations(commute_pois, allow_border_override=True)
        validated_weights = validate_soft_weights(soft_weights) if soft_weights is not None else None
        validated_rules = validate_hard_rules(hard_rules) if hard_rules is not None else None
        validated_fin = validate_financial_ctx(financial_ctx) if financial_ctx is not None else None
        existing = await orch.buyer_intel.get_profile(pid)
        eff_contract_type: ContractType = (
            contract_type
            if contract_type is not None
            else (existing.contract_type if existing is not None else "sale")
        )
        eff_is_default: bool = (
            is_default
            if is_default is not None
            else (existing.is_default if existing is not None else False)
        )
        base = existing or build_default_profile(
            profile_id=pid,
            name=clean_name or pid,
            contract_type=eff_contract_type,
            is_default=eff_is_default,
        )
        merged_rules = dict(base.hard_rules)
        if validated_rules is not None:
            merged_rules.update(validated_rules)
        merged_weights = dict(base.soft_weights)
        if validated_weights is not None:
            merged_weights.update(validated_weights)
        merged_fin = dict(base.financial_ctx)
        if validated_fin is not None:
            merged_fin.update(validated_fin)

        prof = BuyerProfile(
            profile_id=pid,
            name=clean_name or base.name,
            contract_type=eff_contract_type,
            is_default=eff_is_default,
            hard_rules=merged_rules,
            soft_weights=merged_weights,
            commute_pois=commute_pois if commute_pois is not None else base.commute_pois,
            financial_ctx=merged_fin,
            created_at=base.created_at,
        )
        saved = await orch.buyer_intel.save_profile(prof)
        return {"action": "save", "profile": saved.model_dump()}

    # ------------------------------------------------------------------
    # 15. pro_score_and_rank
    # ------------------------------------------------------------------
    @mcp.tool()
    @_tool_error_guard
    async def pro_score_and_rank(
        profile_id: str | None = None,
        contract_type: ContractType | None = None,
        cluster_ids: list[str] | None = None,
        comune: str | None = None,
        provincia: str | None = None,
        include_failed: bool = True,
        enrich_live: bool = False,
        commute_mode: str = "drive",
        limit: NonBoolInt = 50,
    ) -> dict[str, Any]:
        """Evaluate and rank tracked property clusters (0-100) on-demand against a buyer profile."""
        return await orch.score_and_rank(
            profile_id=profile_id,
            contract_type=contract_type,
            cluster_ids=cluster_ids,
            comune=comune,
            provincia=provincia,
            include_failed=include_failed,
            enrich_live=enrich_live,
            commute_mode=commute_mode,
            limit=limit,
        )

    # ------------------------------------------------------------------
    # 16. pro_shortlist
    # ------------------------------------------------------------------
    @mcp.tool()
    @_tool_error_guard
    async def pro_shortlist(
        action: Literal["save", "get", "list", "remove"] = "list",
        cluster_id: str | None = None,
        status: ShortlistStatus | None = None,
        user_rating: NonBoolInt | None = None,
        rejection_reason: str | None = None,
        notes: str | None = None,
        checklist_updates: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Manage saved property shortlist statuses, ratings, notes, and Italian due-diligence visit checklists."""
        raw_action: Any = action
        if raw_action not in ("save", "get", "list", "remove"):
            raise ValueError(f"Unsupported pro_shortlist action: {action!r}")

        await orch.initialize()

        if action == "list":
            items = await orch.buyer_intel.list_shortlist(status=status)
            return {
                "action": "list",
                "count": len(items),
                "items": [it.model_dump() for it in items],
            }

        cid = cluster_id.strip() if cluster_id is not None else None
        if not cid:
            raise ValueError(f"Provide a non-empty 'cluster_id' when action={action!r}.")

        if action == "get":
            item = await orch.buyer_intel.get_shortlist_item(cid)
            return {
                "action": "get",
                "found": item is not None,
                "item": item.model_dump() if item else None,
            }

        if action == "remove":
            removed = await orch.buyer_intel.remove_from_shortlist(cid)
            return {"action": "remove", "cluster_id": cid, "removed": removed}

        # action == "save"
        saved = await orch.buyer_intel.save_to_shortlist(
            cid,
            status=status,
            user_rating=user_rating,
            rejection_reason=rejection_reason,
            notes=notes,
            checklist_updates=checklist_updates,
        )
        return {"action": "save", "item": saved.model_dump()}

    # ------------------------------------------------------------------
    # 17. property_full_dossier
    # ------------------------------------------------------------------
    @mcp.tool()
    @_tool_error_guard
    async def property_full_dossier(
        cluster_id: str | None = None,
        lat: NonBoolFloat | None = None,
        lon: NonBoolFloat | None = None,
        address: str | None = None,
        comune: str | None = None,
        provincia: str | None = None,
        asking_price_eur: NonBoolFloat | None = None,
        sqm: NonBoolFloat | None = None,
        ape_class: str | None = None,
        title: str = "",
        description: str = "",
        contract_type: ContractType = "sale",
        floor_num: NonBoolFloat | None = None,
        has_elevator: bool | None = None,
        heating_type: str | None = None,
        condo_fees_monthly: NonBoolFloat | None = None,
        profile_id: str | None = None,
        commute_pois: list[dict[str, Any]] | None = None,
        commute_mode: str = "drive",
        radius_m: NonBoolInt = 700,
        hydro_radius_m: NonBoolInt = 50,
        include_radon: bool = True,
        prima_casa: bool | None = None,
        seller_type: Literal["private", "builder"] | None = None,
        rendita_catastale: NonBoolFloat | None = None,
        down_payment_pct: NonBoolFloat | None = None,
        base_tan_pct: NonBoolFloat | None = None,
        term_years: NonBoolInt | None = None,
        net_monthly_income: NonBoolFloat | None = None,
        allow_border_override: bool = False,
    ) -> dict[str, Any]:
        """Generate a complete 3-stage concurrent due-diligence dossier for a Lombardia property.

        Combines Catasto, OMI 2026/1 valuation, Hydro/Seismic hazards, Neighborhood audit,
        Environment check, drive/bike/walk Commute matrix, Red-Flag/APE analysis, TCO/Mortgage,
        and BuyerProfile scoring with graceful partial-failure degradation.
        """
        dossier = await orch.property_full_dossier(
            cluster_id=cluster_id,
            lat=lat,
            lon=lon,
            address=address,
            comune=comune,
            provincia=provincia,
            asking_price_eur=asking_price_eur,
            sqm=sqm,
            ape_class=ape_class,
            title=title,
            description=description,
            contract_type=contract_type,
            floor_num=floor_num,
            has_elevator=has_elevator,
            heating_type=heating_type,
            condo_fees_monthly=condo_fees_monthly,
            profile_id=profile_id,
            commute_pois=commute_pois,
            commute_mode=commute_mode,
            radius_m=radius_m,
            hydro_radius_m=hydro_radius_m,
            include_radon=include_radon,
            prima_casa=prima_casa,
            seller_type=seller_type,
            rendita_catastale=rendita_catastale,
            down_payment_pct=down_payment_pct,
            base_tan_pct=base_tan_pct,
            term_years=term_years,
            net_monthly_income=net_monthly_income,
            allow_border_override=allow_border_override,
        )
        return dossier.model_dump()

    # ------------------------------------------------------------------
    # 18. system_status_and_sync
    # ------------------------------------------------------------------
    @mcp.tool()
    @_tool_error_guard
    async def system_status_and_sync(
        sync_omi_all: bool = False,
        refresh_seismic: bool = False,
        force_sync: bool = False,
    ) -> dict[str, Any]:
        """Report active providers, configured env flags (no secrets), DB/cache stats, and optional OMI/seismic sync."""
        return await orch.system_status_and_sync(
            sync_omi_all=sync_omi_all,
            refresh_seismic=refresh_seismic,
            force_sync=force_sync,
        )

    return mcp, orch


def main() -> None:
    """CLI entrypoint running the unified case-lombardia-mcp server over stdio transport."""
    logging.basicConfig(level=logging.WARNING)
    logger.info("Starting case-lombardia-mcp v%s over stdio", __version__)
    mcp, _ = create_server()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
