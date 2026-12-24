"""Cross-slice orchestrator unifying portals, territorial, maps, intelligence, and SQLite DB."""

from __future__ import annotations

import asyncio
import logging
import math
import os
from collections.abc import Coroutine, Mapping, Sequence
from typing import Any, Literal, TypeVar

from case_lombardia_mcp import __version__
from case_lombardia_mcp.config import (
    DEFAULT_CASA_APIFY_ACTOR,
    DEFAULT_DB_PATH,
    DEFAULT_IDEALISTA_APIFY_ACTOR,
    DEFAULT_IMMOBILIARE_APIFY_ACTOR,
    DOSSIER_BRANCH_TIMEOUTS_S,
    EXCLUDED_FTTH_MCP,
    EXCLUDED_TPL_MCP,
    Settings,
)
from case_lombardia_mcp.db import Database
from case_lombardia_mcp.geo_math import validate_lombardia_coords
from case_lombardia_mcp.http_client import HttpClient
from case_lombardia_mcp.intelligence import (
    BuyerIntelligenceService,
    DeduplicationEngine,
    analyze_listing_risks,
    assess_ape_epbd,
    calculate_tco_mortgage,
    detect_red_flags,
)
from case_lombardia_mcp.lombardia import normalize_province_code
from case_lombardia_mcp.maps import MapsService, validate_commute_mode
from case_lombardia_mcp.models import (
    BuyerProfile,
    CadastreInfo,
    ClusterScore,
    CommuteMatrixResult,
    ContractType,
    EnvironmentCheck,
    EvaluationContext,
    GeoPoint,
    HazardAssessment,
    HydroHazard,
    Listing,
    NeighborhoodAudit,
    OmiValuation,
    PortalName,
    PortalSearchResult,
    PropertyCluster,
    PropertyDossier,
    RedFlag,
    RiskAnalysisResult,
    SearchQuery,
    SeismicHazard,
    TcoMortgageResult,
    merge_red_flags,
)
from case_lombardia_mcp.portals import (
    ImportParseError,
    ImportSecurityError,
    PortalRegistry,
    fetch_allowlisted_subito_urn,
    import_from_file,
    import_from_html,
    import_from_json,
    import_manual_listing,
    parse_portal_url,
)
from case_lombardia_mcp.shared_utils import (
    TIER_RANK,
    combine_risk_tiers,
    dedupe_preserve,
    seismic_to_tier,
    validate_finite_float,
    validate_non_negative_float,
    validate_positive_float,
)
from case_lombardia_mcp.territorial import TerritorialService

__all__ = [
    "MAX_DB_LIMIT",
    "MAX_GEOCODE_LIMIT",
    "TIER_RANK",
    "CaseLombardiaOrchestrator",
    "analyze_cluster_risks",
    "combine_risk_tiers",
    "dedupe_preserve",
    "seismic_to_tier",
    "validate_commute_destinations",
]

logger = logging.getLogger(__name__)

T = TypeVar("T")

MAX_LIVE_ENRICH_CLUSTERS = 50
MAX_DB_LIMIT = 500
MAX_GEOCODE_LIMIT = 50
_CLUSTER_PAGE_SIZE = 200
_VALID_INSPECT_ACTIONS: frozenset[str] = frozenset(
    {
        "inspect",
        "list_clusters",
        "price_drops",
        "price_spreads",
        "possible_duplicates",
        "mark_removed",
    }
)


def _merge_manual_defaults(
    item: dict[str, Any],
    *,
    portal: PortalName | None,
    url: str | None,
) -> dict[str, Any]:
    merged = dict(item)
    if portal is not None and not merged.get("portal"):
        merged["portal"] = portal
    if url is not None and url.strip() and not merged.get("url"):
        merged["url"] = url.strip()
    return merged


def _validate_limit(
    limit: int,
    *,
    offset: int = 0,
    max_limit: int | None = None,
) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError(f"limit must be an integer >= 1, got {limit!r}")
    if max_limit is not None and limit > max_limit:
        raise ValueError(f"limit must be <= {max_limit}, got {limit!r}")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError(f"offset must be an integer >= 0, got {offset!r}")


def _validate_portal_listing_pair(
    portal: str | None,
    portal_listing_id: str | None,
) -> tuple[str | None, str | None]:
    """Enforce that portal and portal_listing_id are either both non-blank or both omitted."""
    has_portal = portal is not None
    has_plid = portal_listing_id is not None
    if has_portal != has_plid:
        raise ValueError(
            "Provide both 'portal' and 'portal_listing_id' together, or omit both."
        )
    if not has_portal:
        return None, None
    clean_portal = portal.strip().lower() if isinstance(portal, str) else ""
    clean_plid = portal_listing_id.strip() if isinstance(portal_listing_id, str) else ""
    if not clean_portal or not clean_plid:
        raise ValueError(
            "Both 'portal' and 'portal_listing_id' must be non-empty strings when provided."
        )
    return clean_portal, clean_plid


def validate_commute_destinations(
    destinations: Sequence[Mapping[str, Any]],
    *,
    allow_border_override: bool = False,
) -> None:
    """Validate commute destinations: non-empty name, valid Lombardia coords, optional positive max_min/weight."""
    for idx, dest in enumerate(destinations):
        raw_dest: Any = dest
        if not isinstance(raw_dest, Mapping):
            raise ValueError(
                f"Destination at index {idx} must be a dict with 'name', 'lat', and 'lon'."
            )
        name = dest.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                f"Destination at index {idx} must include a non-empty string 'name' (got {name!r})."
            )
        lat = dest.get("lat")
        lon = dest.get("lon")
        if isinstance(lat, bool) or not isinstance(lat, (int, float)) or not math.isfinite(lat):
            raise ValueError(
                f"Destination at index {idx} must include a finite numeric 'lat' (got {lat!r})."
            )
        if isinstance(lon, bool) or not isinstance(lon, (int, float)) or not math.isfinite(lon):
            raise ValueError(
                f"Destination at index {idx} must include a finite numeric 'lon' (got {lon!r})."
            )
        validate_lombardia_coords(
            float(lat),
            float(lon),
            allow_border_override=allow_border_override,
        )
        if "max_min" in dest and dest["max_min"] is not None:
            validate_positive_float(f"destinations[{idx}]['max_min']", dest["max_min"])
        if "weight" in dest and dest["weight"] is not None:
            validate_positive_float(f"destinations[{idx}]['weight']", dest["weight"])


def analyze_cluster_risks(
    cluster: PropertyCluster,
    *,
    extra_title: str = "",
    extra_description: str = "",
    ape_class: str | None = None,
    provincia: str | None = None,
    sqm: float | None = None,
    floor_num: float | None = None,
    has_elevator: bool | None = None,
    heating_type: str | None = None,
    contract_type: ContractType | None = None,
    include_inactive_fallback: bool = True,
) -> RiskAnalysisResult:
    """Aggregate deduplicated red flags across ALL active listings in a cluster + APE/EPBD audit."""
    collected: list[RedFlag] = []
    active_sources = [x for x in cluster.listings if x.status == "active"]
    if active_sources:
        sources = active_sources
    elif include_inactive_fallback:
        sources = list(cluster.listings)
    else:
        sources = []

    if sources:
        for item in sources:
            eff_floor = (
                floor_num
                if floor_num is not None
                else (item.floor_num if item.floor_num is not None else cluster.floor_num)
            )
            eff_elev = (
                has_elevator
                if has_elevator is not None
                else (item.has_elevator if item.has_elevator is not None else cluster.has_elevator)
            )
            eff_heat = (
                heating_type
                if heating_type is not None
                else (item.heating_type or cluster.heating_type)
            )
            collected.extend(
                detect_red_flags(
                    title=item.title,
                    description=item.description,
                    floor_num=eff_floor,
                    has_elevator=eff_elev,
                    heating_type=eff_heat,
                    contract_type=(
                        contract_type if contract_type is not None else item.contract_type
                    ),
                )
            )
    elif include_inactive_fallback or (not cluster.listings and cluster.active_listing_cnt > 0):
        collected.extend(
            detect_red_flags(
                title=cluster.canonical_title,
                description="",
                floor_num=floor_num if floor_num is not None else cluster.floor_num,
                has_elevator=has_elevator if has_elevator is not None else cluster.has_elevator,
                heating_type=heating_type if heating_type is not None else cluster.heating_type,
                contract_type=(
                    contract_type if contract_type is not None else cluster.contract_type
                ),
            )
        )

    if extra_title.strip() or extra_description.strip():
        collected.extend(
            detect_red_flags(
                title=extra_title,
                description=extra_description,
                floor_num=floor_num if floor_num is not None else cluster.floor_num,
                has_elevator=has_elevator if has_elevator is not None else cluster.has_elevator,
                heating_type=heating_type if heating_type is not None else cluster.heating_type,
                contract_type=(
                    contract_type if contract_type is not None else cluster.contract_type
                ),
            )
        )

    flags = merge_red_flags(collected)
    eff_ape = ape_class if ape_class is not None else cluster.ape_class
    eff_prov = provincia if provincia is not None else cluster.provincia
    eff_sqm = sqm if sqm is not None else cluster.sqm
    ape = assess_ape_epbd(eff_ape, provincia=eff_prov, sqm=eff_sqm)

    return RiskAnalysisResult(
        red_flags=flags,
        critical_count=sum(1 for f in flags if f.severity == "CRITICAL"),
        high_count=sum(1 for f in flags if f.severity == "HIGH"),
        medium_count=sum(1 for f in flags if f.severity == "MEDIUM"),
        info_count=sum(1 for f in flags if f.severity == "INFO"),
        total_penalty=round(sum(f.score_penalty for f in flags), 2),
        ape_assessment=ape,
    )


def _hydrate_cluster_red_flags(cluster: PropertyCluster) -> PropertyCluster:
    """Attach deduplicated red flags from all active listings onto a PropertyCluster."""
    cluster.red_flags = analyze_cluster_risks(
        cluster,
        include_inactive_fallback=False,
    ).red_flags
    return cluster


def _hydrate_ingested_listings(
    original: Sequence[Listing],
    clusters: Sequence[PropertyCluster],
) -> list[Listing]:
    """Replace pre-ingest listings with persisted DB listings hydrated via clusters."""
    by_key: dict[tuple[str, str], Listing] = {}
    for cl in clusters:
        for item in cl.listings:
            by_key[(item.portal, item.portal_listing_id)] = item
    return [by_key.get((item.portal, item.portal_listing_id), item) for item in original]


def _parse_fctx_bool(raw: Any, default: bool) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        if math.isfinite(raw) and raw in (0, 1):
            return bool(raw)
        return default
    if isinstance(raw, str):
        norm = raw.strip().lower()
        if norm in ("true", "1", "yes", "si", "sì"):
            return True
        if norm in ("false", "0", "no"):
            return False
    return default


def _parse_fctx_seller_type(
    raw: Any, default: Literal["private", "builder"]
) -> Literal["private", "builder"]:
    if isinstance(raw, str):
        norm = raw.strip().lower()
        if norm == "private":
            return "private"
        if norm == "builder":
            return "builder"
    return default


def _parse_fctx_float(raw: Any, default: float | None) -> float | None:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        val = float(raw)
    except (ValueError, TypeError):
        return default
    return val if math.isfinite(val) else default


def _parse_fctx_int(raw: Any, default: int) -> int:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        if isinstance(raw, float) and not math.isfinite(raw):
            return default
        return int(raw)
    except (ValueError, TypeError):
        return default


def _resolve_tco_params(
    *,
    fctx: Mapping[str, Any] | None,
    prima_casa: bool | None = None,
    seller_type: Literal["private", "builder"] | None = None,
    down_payment_pct: float | None = None,
    base_tan_pct: float | None = None,
    term_years: int | None = None,
    net_monthly_income: float | None = None,
) -> tuple[bool, Literal["private", "builder"], float, float, int, float | None]:
    """Resolve effective TCO params: explicit caller override > profile.financial_ctx > defaults."""
    ctx = fctx if isinstance(fctx, Mapping) else {}
    eff_prima_casa = (
        prima_casa
        if prima_casa is not None
        else _parse_fctx_bool(ctx.get("prima_casa"), True)
    )
    eff_seller_type: Literal["private", "builder"] = (
        seller_type
        if seller_type is not None
        else _parse_fctx_seller_type(ctx.get("seller_type"), "private")
    )
    if down_payment_pct is not None:
        eff_down_pct = down_payment_pct
    else:
        parsed_down = _parse_fctx_float(ctx.get("down_payment_pct"), 20.0)
        eff_down_pct = parsed_down if parsed_down is not None else 20.0
    if base_tan_pct is not None:
        eff_tan_pct = base_tan_pct
    else:
        parsed_tan = _parse_fctx_float(ctx.get("base_tan_pct"), 3.0)
        eff_tan_pct = parsed_tan if parsed_tan is not None else 3.0
    eff_term = (
        term_years
        if term_years is not None
        else _parse_fctx_int(ctx.get("term_years"), 25)
    )
    eff_income = (
        net_monthly_income
        if net_monthly_income is not None
        else _parse_fctx_float(ctx.get("net_monthly_income"), None)
    )
    return (
        eff_prima_casa,
        eff_seller_type,
        eff_down_pct,
        eff_tan_pct,
        eff_term,
        eff_income,
    )


class CaseLombardiaOrchestrator:
    """Unified orchestrator coordinating all slices, SQLite persistence, and 3-stage dossiers."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        db: Database | None = None,
        http_client: HttpClient | None = None,
        portals: PortalRegistry | None = None,
        territorial: TerritorialService | None = None,
        maps: MapsService | None = None,
        deduplicator: DeduplicationEngine | None = None,
        buyer_intel: BuyerIntelligenceService | None = None,
        branch_timeouts: Mapping[str, float] | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.db = db or Database(self.settings.db_path)
        self.http_client = http_client or HttpClient(settings=self.settings, db=self.db)
        self.portals = portals or PortalRegistry(self.http_client)
        self.territorial = territorial or TerritorialService(self.http_client, self.db)
        self.maps = maps or MapsService(self.http_client, settings=self.settings)
        self.deduplicator = deduplicator or DeduplicationEngine(self.db)
        self.buyer_intel = buyer_intel or BuyerIntelligenceService(self.db)
        self.branch_timeouts: dict[str, float] = dict(DOSSIER_BRANCH_TIMEOUTS_S)
        if branch_timeouts:
            self.branch_timeouts.update({k: float(v) for k, v in branch_timeouts.items()})

        self._initialized = False
        self._init_lock = asyncio.Lock()

    async def initialize(self) -> None:
        """Idempotently initialize the SQLite WAL schema once."""
        if self._initialized:
            return
        async with self._init_lock:
            if not self._initialized:
                await self.db.init_db()
                self._initialized = True

    async def aclose(self) -> None:
        """Close the underlying shared async HTTP client."""
        await self.http_client.aclose()

    async def __aenter__(self) -> CaseLombardiaOrchestrator:
        await self.initialize()
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    async def _run_timed(self, coro: Coroutine[Any, Any, T], timeout_s: float) -> T:
        return await asyncio.wait_for(coro, timeout=timeout_s)

    async def _list_all_clusters(
        self,
        *,
        comune: str | None = None,
        provincia: str | None = None,
        contract_type: ContractType | None = None,
        min_price: float | None = None,
        max_price: float | None = None,
        active_only: bool = False,
        include_listings: bool = True,
        page_size: int = _CLUSTER_PAGE_SIZE,
        max_total: int | None = None,
    ) -> tuple[list[PropertyCluster], bool]:
        """Paginate db.list_clusters across all pages, optionally capping at max_total."""
        all_clusters: list[PropertyCluster] = []
        seen_ids: set[str] = set()
        offset = 0
        truncated = False
        while True:
            fetch_limit = page_size
            if max_total is not None:
                remaining = max_total - len(all_clusters)
                if remaining <= 0:
                    probe = await self.db.list_clusters(
                        comune=comune,
                        provincia=provincia,
                        contract_type=contract_type,
                        min_price=min_price,
                        max_price=max_price,
                        active_only=active_only,
                        include_listings=False,
                        limit=1,
                        offset=offset,
                    )
                    truncated = bool(probe)
                    break
                fetch_limit = min(page_size, remaining + 1)

            page = await self.db.list_clusters(
                comune=comune,
                provincia=provincia,
                contract_type=contract_type,
                min_price=min_price,
                max_price=max_price,
                active_only=active_only,
                include_listings=include_listings,
                limit=fetch_limit,
                offset=offset,
            )
            if not page:
                break
            for cl in page:
                if cl.cluster_id in seen_ids:
                    continue
                if max_total is not None and len(all_clusters) >= max_total:
                    truncated = True
                    return all_clusters, truncated
                seen_ids.add(cl.cluster_id)
                all_clusters.append(cl)
            if len(page) < fetch_limit:
                break
            offset += len(page)
        return all_clusters, truncated

    async def analyze_listing_risks(
        self,
        *,
        title: str = "",
        description: str = "",
        cluster_id: str | None = None,
        ape_class: str | None = None,
        provincia: str | None = None,
        sqm: float | None = None,
        floor_num: float | None = None,
        has_elevator: bool | None = None,
        heating_type: str | None = None,
        contract_type: ContractType | None = None,
    ) -> RiskAnalysisResult:
        """Analyze risks for a tracked cluster (all active listings) or standalone text."""
        raw_ct: Any = contract_type
        if raw_ct is not None and raw_ct not in ("sale", "rent"):
            raise ValueError(f"contract_type must be 'sale' or 'rent', got {contract_type!r}")
        if sqm is not None:
            sqm = validate_positive_float("sqm", sqm)
        if floor_num is not None:
            floor_num = validate_finite_float("floor_num", floor_num)
        await self.initialize()
        if cluster_id is not None:
            cid = cluster_id.strip()
            if not cid:
                raise ValueError("cluster_id must be a non-empty string when provided.")
            cl = await self.db.get_cluster(cid, include_listings=True)
            if cl is None:
                raise ValueError(f"Cluster {cid!r} not found.")
            return analyze_cluster_risks(
                cl,
                extra_title=title,
                extra_description=description,
                ape_class=ape_class,
                provincia=provincia,
                sqm=sqm,
                floor_num=floor_num,
                has_elevator=has_elevator,
                heating_type=heating_type,
                contract_type=contract_type,
            )
        return analyze_listing_risks(
            title=title,
            description=description,
            ape_class=ape_class,
            provincia=provincia,
            sqm=sqm,
            floor_num=floor_num,
            has_elevator=has_elevator,
            heating_type=heating_type,
            contract_type=contract_type,
        )

    # ------------------------------------------------------------------
    # Pipeline 1: Multi-portal Search -> Ingest -> Dedup -> Red Flags
    # ------------------------------------------------------------------

    async def search_listings(
        self,
        query: SearchQuery,
        *,
        ingest: bool = True,
    ) -> PortalSearchResult:
        """Search requested portals, auto-ingest/deduplicate into SQLite, and attach red flags."""
        _validate_limit(query.limit, offset=query.offset, max_limit=MAX_DB_LIMIT)
        await self.initialize()
        result = await self.portals.search(query)
        if ingest and result.listings:
            clusters = await self.deduplicator.ingest_listings(
                result.listings,
                run_red_flags=True,
            )
            result.clusters = clusters
            result.listings = _hydrate_ingested_listings(result.listings, clusters)
        return result

    # ------------------------------------------------------------------
    # Pipeline 2: Inspect Tracked Properties / Subito URN / Price Drops / Mark Removed
    # ------------------------------------------------------------------

    async def inspect_tracked_properties(
        self,
        *,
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
        listing_id: int | None = None,
        portal: str | None = None,
        portal_listing_id: str | None = None,
        comune: str | None = None,
        provincia: str | None = None,
        contract_type: ContractType | None = None,
        min_price: float | None = None,
        max_price: float | None = None,
        min_spread_pct: float = 0.0,
        removed_status: Literal["removed", "expired"] = "removed",
        limit: int = 50,
    ) -> dict[str, Any]:
        """Inspect live Subito URN, tracked clusters/listings, price drops/spreads, or mark removed."""
        if action not in _VALID_INSPECT_ACTIONS:
            raise ValueError(
                f"Unsupported action {action!r}. Expected one of: "
                f"{', '.join(sorted(_VALID_INSPECT_ACTIONS))}."
            )
        _validate_limit(limit, max_limit=MAX_DB_LIMIT)
        min_spread_pct = validate_finite_float("min_spread_pct", min_spread_pct)
        if min_price is not None:
            min_price = validate_non_negative_float("min_price", min_price)
        if max_price is not None:
            max_price = validate_non_negative_float("max_price", max_price)
        if min_price is not None and max_price is not None and min_price > max_price:
            raise ValueError(
                f"min_price ({min_price}) must be <= max_price ({max_price})."
            )
        if listing_id is not None and (
            isinstance(listing_id, bool) or not isinstance(listing_id, int)
        ):
            raise ValueError(f"listing_id must be an integer, got {listing_id!r}")
        clean_comune = comune.strip() if comune and comune.strip() else None
        norm_provincia = normalize_province_code(provincia)
        await self.initialize()

        if action == "mark_removed":
            raw_removed_status: Any = removed_status
            if raw_removed_status not in ("removed", "expired"):
                raise ValueError(
                    f"removed_status must be 'removed' or 'expired', got {removed_status!r}"
                )
            norm_portal, norm_plid = _validate_portal_listing_pair(portal, portal_listing_id)
            if listing_id is None and norm_portal is None:
                raise ValueError(
                    "Provide 'listing_id' or both 'portal' and 'portal_listing_id' when action='mark_removed'."
                )
            ok = await self.deduplicator.mark_listing_removed(
                listing_id=listing_id,
                portal=norm_portal,
                portal_listing_id=norm_plid,
                status=removed_status,
            )
            return {
                "action": "mark_removed",
                "updated": ok,
                "status": removed_status,
                "listing_id": listing_id,
                "portal": norm_portal,
                "portal_listing_id": norm_plid,
            }

        if action == "price_drops":
            drops = await self.db.list_price_drops(
                limit=limit,
                comune=clean_comune,
                provincia=norm_provincia,
                contract_type=contract_type,
                min_price=min_price,
                max_price=max_price,
            )
            return {
                "action": "price_drops",
                "count": len(drops),
                "price_drops": drops,
            }

        if action == "price_spreads":
            clusters, _ = await self._list_all_clusters(
                comune=clean_comune,
                provincia=norm_provincia,
                contract_type=contract_type,
                min_price=min_price,
                max_price=max_price,
                active_only=True,
                include_listings=True,
            )
            spread_clusters = [
                _hydrate_cluster_red_flags(cl)
                for cl in clusters
                if (cl.price_spread_eur > 0 or cl.agency_cnt >= 2)
                and cl.price_spread_pct >= min_spread_pct
            ]
            spread_clusters.sort(
                key=lambda c: (c.price_spread_pct, c.price_spread_eur), reverse=True
            )
            trimmed = spread_clusters[:limit]
            return {
                "action": "price_spreads",
                "count": len(trimmed),
                "clusters": [c.model_dump() for c in trimmed],
            }

        if action == "possible_duplicates":
            dup_clusters: list[PropertyCluster] = []
            seen_ids: set[str] = set()
            offset = 0
            while len(dup_clusters) < limit:
                page = await self.db.list_clusters(
                    comune=clean_comune,
                    provincia=norm_provincia,
                    contract_type=contract_type,
                    min_price=min_price,
                    max_price=max_price,
                    include_listings=True,
                    limit=_CLUSTER_PAGE_SIZE,
                    offset=offset,
                )
                if not page:
                    break
                for cl in page:
                    if cl.cluster_id in seen_ids:
                        continue
                    seen_ids.add(cl.cluster_id)
                    if cl.possible_duplicates:
                        dup_clusters.append(_hydrate_cluster_red_flags(cl))
                        if len(dup_clusters) >= limit:
                            break
                if len(page) < _CLUSTER_PAGE_SIZE:
                    break
                offset += len(page)
            return {
                "action": "possible_duplicates",
                "count": len(dup_clusters),
                "clusters": [c.model_dump() for c in dup_clusters],
            }

        if action == "list_clusters":
            clusters = await self.db.list_clusters(
                comune=clean_comune,
                provincia=norm_provincia,
                contract_type=contract_type,
                min_price=min_price,
                max_price=max_price,
                include_listings=True,
                limit=limit,
            )
            hydrated = [_hydrate_cluster_red_flags(cl) for cl in clusters]
            return {
                "action": "list_clusters",
                "count": len(hydrated),
                "clusters": [c.model_dump() for c in hydrated],
            }

        # action == "inspect"
        if subito_urn is not None and not subito_urn.strip():
            raise ValueError("subito_urn must not be blank when provided.")
        if cluster_id is not None and not cluster_id.strip():
            raise ValueError("cluster_id must not be blank when provided.")
        clean_portal, clean_plid = _validate_portal_listing_pair(portal, portal_listing_id)

        clean_subito_urn = subito_urn.strip() if subito_urn else ""
        if clean_subito_urn:
            live_listing = await fetch_allowlisted_subito_urn(clean_subito_urn, self.portals.subito)
            if live_listing is None:
                return {
                    "action": "inspect",
                    "mode": "subito_urn",
                    "found": False,
                    "subito_urn": clean_subito_urn,
                }
            ingested_clusters = await self.deduplicator.ingest_listings(
                [live_listing],
                run_red_flags=True,
            )
            hydrated_live = _hydrate_ingested_listings([live_listing], ingested_clusters)[0]
            lid = hydrated_live.listing_id
            if lid is None:
                row = await self.db.get_listing_by_portal_id(
                    live_listing.portal, live_listing.portal_listing_id
                )
                lid = int(row["listing_id"]) if row else None
                if lid is not None:
                    db_item = await self.db.get_listing(lid)
                    if db_item is not None:
                        hydrated_live = db_item
            snapshots = await self.db.get_listing_snapshots(lid) if lid is not None else []
            cluster = ingested_clusters[0] if ingested_clusters else None
            return {
                "action": "inspect",
                "mode": "subito_urn",
                "found": True,
                "listing_id": lid,
                "listing": hydrated_live.model_dump(),
                "cluster": cluster.model_dump() if cluster is not None else None,
                "snapshots": snapshots,
                "red_flags": [rf.model_dump() for rf in (cluster.red_flags if cluster else [])],
            }

        clean_cluster_id = cluster_id.strip() if cluster_id else ""
        if clean_cluster_id:
            inspected_cl = await self.db.get_cluster(clean_cluster_id, include_listings=True)
            if inspected_cl is None:
                return {
                    "action": "inspect",
                    "mode": "cluster",
                    "found": False,
                    "cluster_id": clean_cluster_id,
                }
            inspected_cl = _hydrate_cluster_red_flags(inspected_cl)
            snapshots_by_listing: dict[str, list[dict[str, Any]]] = {}
            for item in inspected_cl.listings:
                if item.listing_id is not None:
                    snapshots_by_listing[str(item.listing_id)] = (
                        await self.db.get_listing_snapshots(item.listing_id)
                    )
            matches = await self.db.get_cluster_matches(clean_cluster_id)
            shortlist_item = await self.db.get_shortlist_item(clean_cluster_id)
            return {
                "action": "inspect",
                "mode": "cluster",
                "found": True,
                "cluster": inspected_cl.model_dump(),
                "snapshots_by_listing": snapshots_by_listing,
                "matches": matches,
                "shortlist": shortlist_item.model_dump() if shortlist_item else None,
            }

        if listing_id is not None or (clean_portal and clean_plid):
            listing: Listing | None = None
            if listing_id is not None:
                listing = await self.db.get_listing(listing_id)
            elif clean_portal and clean_plid:
                row = await self.db.get_listing_by_portal_id(clean_portal, clean_plid)
                if row is not None:
                    listing = await self.db.get_listing(int(row["listing_id"]))
            if listing is None:
                return {
                    "action": "inspect",
                    "mode": "listing",
                    "found": False,
                    "listing_id": listing_id,
                    "portal": clean_portal,
                    "portal_listing_id": clean_plid,
                }
            snapshots = (
                await self.db.get_listing_snapshots(listing.listing_id)
                if listing.listing_id is not None
                else []
            )
            parent_cl = (
                _hydrate_cluster_red_flags(c)
                if listing.cluster_id
                and (c := await self.db.get_cluster(listing.cluster_id, include_listings=True))
                else None
            )
            rflags = detect_red_flags(
                title=listing.title,
                description=listing.description,
                floor_num=listing.floor_num,
                has_elevator=listing.has_elevator,
                heating_type=listing.heating_type,
                contract_type=listing.contract_type,
            )
            return {
                "action": "inspect",
                "mode": "listing",
                "found": True,
                "listing": listing.model_dump(),
                "snapshots": snapshots,
                "cluster": parent_cl.model_dump() if parent_cl else None,
                "red_flags": [rf.model_dump() for rf in rflags],
            }

        # Default fallback when no specific ID provided: list tracked clusters
        clusters = await self.db.list_clusters(
            comune=clean_comune,
            provincia=norm_provincia,
            contract_type=contract_type,
            min_price=min_price,
            max_price=max_price,
            include_listings=True,
            limit=limit,
        )
        hydrated = [_hydrate_cluster_red_flags(cl) for cl in clusters]
        return {
            "action": "list_clusters",
            "count": len(hydrated),
            "clusters": [c.model_dump() for c in hydrated],
        }

    # ------------------------------------------------------------------
    # Pipeline 3: Hardened Offline / Allowlisted-Subito Import -> Dedup -> Red Flags
    # ------------------------------------------------------------------

    async def import_listings(
        self,
        *,
        source_type: Literal["html", "json", "file", "manual", "url", "subito_urn"],
        content: str | dict[str, Any] | list[Any] | None = None,
        file_path: str | None = None,
        url: str | None = None,
        portal: PortalName | None = None,
        ingest: bool = True,
    ) -> dict[str, Any]:
        """Import listings via hardened portals/importer.py (ZERO arbitrary URL fetching)."""
        raw_source_type: Any = source_type
        if raw_source_type not in ("html", "json", "file", "manual", "url", "subito_urn"):
            raise ValueError(f"Unsupported source_type: {source_type!r}")
        await self.initialize()

        parsed_url_info: dict[str, Any] | None = None
        imported: list[Listing] = []

        if source_type == "url":
            if not url:
                raise ImportParseError("Provide 'url' when source_type='url'.")
            parsed = parse_portal_url(url)
            parsed_url_info = parsed.model_dump()
            return {
                "source_type": "url",
                "imported_count": 0,
                "parsed_url": parsed_url_info,
                "listings": [],
                "clusters": [],
                "note": (
                    "Arbitrary URL fetching is disabled by security policy. "
                    "For full Subito URNs ('id:ad:<item_id>:list:<list_id>') use source_type='subito_urn'; "
                    "for Subito web URLs, Immobiliare, Idealista, or Casa save the page HTML/JSON locally "
                    "and import via source_type='html', 'json', or 'file'."
                ),
            }

        if source_type == "subito_urn":
            target = (url.strip() if isinstance(url, str) else "") or (
                content.strip() if isinstance(content, str) else ""
            )
            if not target:
                raise ImportSecurityError(
                    "Provide a full Subito URN ('id:ad:<item_id>:list:<list_id>')."
                )
            live = await fetch_allowlisted_subito_urn(target, self.portals.subito)
            if live is not None:
                imported = [live]
        elif source_type == "html":
            if not isinstance(content, str) or not content.strip():
                raise ImportParseError("Provide non-empty HTML string in 'content'.")
            imported = import_from_html(content, portal=portal, url=url)
        elif source_type == "json":
            if content is None:
                raise ImportParseError("Provide JSON string, dict, or list in 'content'.")
            imported = import_from_json(content, portal=portal, url=url)
        elif source_type == "file":
            if not file_path:
                raise ImportSecurityError("Provide 'file_path' when source_type='file'.")
            imported = import_from_file(
                file_path,
                settings=self.settings,
                portal=portal,
                url=url,
            )
        elif source_type == "manual":
            if isinstance(content, dict):
                imported = [
                    import_manual_listing(
                        _merge_manual_defaults(content, portal=portal, url=url)
                    )
                ]
            elif isinstance(content, list) and all(isinstance(x, dict) for x in content):
                imported = [
                    import_manual_listing(
                        _merge_manual_defaults(x, portal=portal, url=url)
                    )
                    for x in content
                ]
            else:
                raise ImportParseError(
                    "Provide a listing dict or list of listing dicts in 'content' for source_type='manual'."
                )

        clusters: list[PropertyCluster] = []
        if ingest and imported:
            clusters = await self.deduplicator.ingest_listings(imported, run_red_flags=True)
            imported = _hydrate_ingested_listings(imported, clusters)

        rf_summary: list[dict[str, Any]] = []
        if clusters:
            for cl in clusters:
                if cl.red_flags:
                    rf_summary.append(
                        {
                            "cluster_id": cl.cluster_id,
                            "codes": [rf.code for rf in cl.red_flags],
                            "critical_count": sum(
                                1 for rf in cl.red_flags if rf.severity == "CRITICAL"
                            ),
                            "high_count": sum(
                                1 for rf in cl.red_flags if rf.severity == "HIGH"
                            ),
                        }
                    )
        elif imported:
            for item in imported:
                flags = item.red_flags or detect_red_flags(
                    title=item.title,
                    description=item.description,
                    floor_num=item.floor_num,
                    has_elevator=item.has_elevator,
                    heating_type=item.heating_type,
                    contract_type=item.contract_type,
                )
                if flags:
                    item.red_flags = list(flags)
                    rf_summary.append(
                        {
                            "cluster_id": item.cluster_id,
                            "portal": item.portal,
                            "portal_listing_id": item.portal_listing_id,
                            "codes": [rf.code for rf in flags],
                            "critical_count": sum(
                                1 for rf in flags if rf.severity == "CRITICAL"
                            ),
                            "high_count": sum(
                                1 for rf in flags if rf.severity == "HIGH"
                            ),
                        }
                    )

        return {
            "source_type": source_type,
            "imported_count": len(imported),
            "parsed_url": parsed_url_info,
            "listings": [item.model_dump() for item in imported],
            "clusters": [cl.model_dump() for cl in clusters],
            "red_flags_summary": rf_summary,
        }

    # ------------------------------------------------------------------
    # Pipeline 4: On-Demand Buyer Profile Evaluation & Ranking
    # ------------------------------------------------------------------

    async def _build_eval_context_for_cluster(
        self,
        cluster: PropertyCluster,
        profile: BuyerProfile,
        *,
        enrich_live: bool = False,
        commute_mode: str = "drive",
    ) -> tuple[EvaluationContext, list[str]]:
        risk = analyze_cluster_risks(cluster, include_inactive_fallback=False)
        cluster_degraded: list[str] = []

        tco: TcoMortgageResult | None = None
        if cluster.min_price_eur is not None and cluster.min_price_eur > 0:
            (
                eff_prima_casa,
                eff_seller_type,
                eff_down_pct,
                eff_tan_pct,
                eff_term,
                eff_income,
            ) = _resolve_tco_params(fctx=profile.financial_ctx)
            try:
                tco = calculate_tco_mortgage(
                    price_eur=cluster.min_price_eur,
                    contract_type=cluster.contract_type,
                    prima_casa=eff_prima_casa,
                    seller_type=eff_seller_type,
                    provincia=cluster.provincia,
                    comune=cluster.comune or None,
                    sqm=cluster.sqm,
                    ape_class=cluster.ape_class,
                    condo_fees_monthly=cluster.condo_fees_monthly or 0.0,
                    down_payment_pct=eff_down_pct,
                    base_tan_pct=eff_tan_pct,
                    term_years=eff_term,
                    net_monthly_income=eff_income,
                )
            except (ValueError, TypeError) as exc:
                logger.debug("Skipping TCO during scoring for %s: %s", cluster.cluster_id, exc)

        omi_val: OmiValuation | None = None
        hydro_val: HydroHazard | None = None
        seismic_val: SeismicHazard | None = None
        neigh_val: NeighborhoodAudit | None = None
        commute_val: CommuteMatrixResult | None = None

        if enrich_live:
            branch_names: list[str] = []
            tasks: list[Coroutine[Any, Any, Any]] = []
            clean_comune = (
                cluster.comune.strip() if cluster.comune and cluster.comune.strip() else None
            )

            if cluster.lat is not None and cluster.lon is not None:
                valid_mode = validate_commute_mode(commute_mode)
                branch_names = ["omi", "hydro", "seismic", "neighborhood"]
                tasks = [
                    self._run_timed(
                        self.territorial.get_valuation(
                            lat=cluster.lat,
                            lon=cluster.lon,
                            comune=clean_comune,
                            provincia=cluster.provincia,
                            contract_type=cluster.contract_type,
                            asking_price_eur=cluster.min_price_eur,
                            sqm=cluster.sqm,
                        ),
                        self.branch_timeouts["omi"],
                    ),
                    self._run_timed(
                        self.territorial.assess_hydro(cluster.lat, cluster.lon),
                        self.branch_timeouts["hydro"],
                    ),
                    self._run_timed(
                        self.territorial.assess_seismic(
                            lat=cluster.lat,
                            lon=cluster.lon,
                            comune=clean_comune,
                            provincia=cluster.provincia,
                        ),
                        self.branch_timeouts["seismic"],
                    ),
                    self._run_timed(
                        self.maps.neighborhood_audit(cluster.lat, cluster.lon),
                        self.branch_timeouts["neighborhood"],
                    ),
                ]
                if profile.commute_pois:
                    origin_valid = False
                    try:
                        validate_lombardia_coords(
                            cluster.lat,
                            cluster.lon,
                            allow_border_override=False,
                        )
                        origin_valid = True
                    except ValueError as exc:
                        logger.warning(
                            "score_and_rank live enrichment branch commute failed for cluster %s: %s",
                            cluster.cluster_id,
                            exc,
                        )
                        cluster_degraded.append(f"commute_failed:{type(exc).__name__}")
                    if origin_valid:
                        branch_names.append("commute")
                        tasks.append(
                            self._run_timed(
                                self.maps.commute_matrix(
                                    cluster.lat,
                                    cluster.lon,
                                    profile.commute_pois,
                                    mode=valid_mode,
                                    allow_border_override=True,
                                ),
                                self.branch_timeouts["commute"],
                            )
                        )
            else:
                cluster_degraded.append("coordinates_unavailable")
                if clean_comune:
                    branch_names = ["omi", "seismic"]
                    tasks = [
                        self._run_timed(
                            self.territorial.get_valuation(
                                comune=clean_comune,
                                provincia=cluster.provincia,
                                contract_type=cluster.contract_type,
                                asking_price_eur=cluster.min_price_eur,
                                sqm=cluster.sqm,
                            ),
                            self.branch_timeouts["omi"],
                        ),
                        self._run_timed(
                            self.territorial.assess_seismic(
                                comune=clean_comune,
                                provincia=cluster.provincia,
                            ),
                            self.branch_timeouts["seismic"],
                        ),
                    ]

            if tasks:
                results = await asyncio.gather(*tasks, return_exceptions=True)
                for res in results:
                    if isinstance(res, BaseException) and not isinstance(res, Exception):
                        raise res
                for name, res in zip(branch_names, results, strict=True):
                    if isinstance(res, TimeoutError):
                        logger.warning(
                            "score_and_rank live enrichment branch %s timed out for cluster %s",
                            name,
                            cluster.cluster_id,
                        )
                        cluster_degraded.append(f"{name}_timeout")
                        continue
                    if isinstance(res, Exception):
                        logger.warning(
                            "score_and_rank live enrichment branch %s failed for cluster %s: %s",
                            name,
                            cluster.cluster_id,
                            res,
                        )
                        cluster_degraded.append(f"{name}_failed:{type(res).__name__}")
                        continue
                    if name == "omi" and isinstance(res, OmiValuation):
                        omi_val = res
                        cluster_degraded.extend(res.degraded_features)
                    elif name == "hydro" and isinstance(res, HydroHazard):
                        hydro_val = res
                        cluster_degraded.extend(res.degraded_features)
                    elif name == "seismic" and isinstance(res, SeismicHazard):
                        seismic_val = res
                        cluster_degraded.extend(res.degraded_features)
                    elif name == "neighborhood" and isinstance(res, NeighborhoodAudit):
                        neigh_val = res
                        cluster_degraded.extend(res.degraded_features)
                    elif name == "commute" and isinstance(res, CommuteMatrixResult):
                        commute_val = res
                        cluster_degraded.extend(res.degraded_features)

        return (
            EvaluationContext(
                omi_valuation=omi_val,
                hydro_hazard=hydro_val,
                seismic_hazard=seismic_val,
                neighborhood_audit=neigh_val,
                commute_results=commute_val,
                red_flag_report=risk,
                ape_report=risk.ape_assessment,
                tco_summary=tco,
            ),
            dedupe_preserve(cluster_degraded),
        )

    async def score_and_rank(
        self,
        *,
        profile_id: str | None = None,
        contract_type: ContractType | None = None,
        cluster_ids: list[str] | None = None,
        comune: str | None = None,
        provincia: str | None = None,
        include_failed: bool = True,
        enrich_live: bool = False,
        commute_mode: str = "drive",
        limit: int = 50,
    ) -> dict[str, Any]:
        """Load BuyerProfile, evaluate tracked clusters on-demand, and return ranked 0-100 scores."""
        _validate_limit(limit, max_limit=MAX_DB_LIMIT)
        validate_commute_mode(commute_mode)
        clean_comune = comune.strip() if comune and comune.strip() else None
        norm_provincia = normalize_province_code(provincia)
        await self.initialize()

        profile: BuyerProfile | None = None
        if profile_id is not None:
            pid = profile_id.strip()
            if not pid:
                raise ValueError("profile_id must be a non-empty string when provided.")
            profile = await self.buyer_intel.get_profile(pid)
            if profile is None:
                raise ValueError(f"BuyerProfile {pid!r} not found.")
        else:
            profile = await self.buyer_intel.get_default_profile(
                contract_type=contract_type or "sale"
            )

        effective_contract = contract_type or profile.contract_type

        clusters: list[PropertyCluster] = []
        truncated = False
        warnings: list[str] = []

        if cluster_ids is not None:
            unique_cids = dedupe_preserve(cid.strip() for cid in cluster_ids if cid and cid.strip())
            if enrich_live and len(unique_cids) > MAX_LIVE_ENRICH_CLUSTERS:
                unique_cids = unique_cids[:MAX_LIVE_ENRICH_CLUSTERS]
                truncated = True
                warnings.append(
                    f"Live enrichment capped at {MAX_LIVE_ENRICH_CLUSTERS} clusters; "
                    "remaining cluster_ids were not evaluated."
                )
            for cid in unique_cids:
                cl = await self.db.get_cluster(cid, include_listings=True)
                if cl is not None:
                    clusters.append(_hydrate_cluster_red_flags(cl))
        else:
            raw_clusters, truncated = await self._list_all_clusters(
                comune=clean_comune,
                provincia=norm_provincia,
                contract_type=effective_contract,
                active_only=True,
                include_listings=True,
                max_total=(MAX_LIVE_ENRICH_CLUSTERS if enrich_live else None),
            )
            if truncated:
                warnings.append(
                    f"Live enrichment capped at {MAX_LIVE_ENRICH_CLUSTERS} clusters; "
                    "narrow filters or pass explicit cluster_ids to evaluate remaining clusters."
                )
            clusters = [_hydrate_cluster_red_flags(cl) for cl in raw_clusters]

        eval_contexts: dict[str, EvaluationContext] = {}
        degraded_by_cluster: dict[str, list[str]] = {}
        for cl in clusters:
            ctx, cl_degraded = await self._build_eval_context_for_cluster(
                cl,
                profile,
                enrich_live=enrich_live,
                commute_mode=commute_mode,
            )
            eval_contexts[cl.cluster_id] = ctx
            if cl_degraded:
                degraded_by_cluster[cl.cluster_id] = cl_degraded
                warnings.append(
                    f"Cluster {cl.cluster_id}: live enrichment degraded "
                    f"({', '.join(cl_degraded)}); affected hard rules/subscores could not be verified."
                )

        ranked = self.buyer_intel.rank_clusters(clusters, profile, eval_contexts)
        if not include_failed:
            ranked = [s for s in ranked if s.passed_hard_rules]

        passed_count = sum(1 for s in ranked if s.passed_hard_rules)
        trimmed = ranked[:limit]
        return {
            "profile": profile.model_dump(),
            "total_evaluated": len(clusters),
            "passed_count": passed_count,
            "returned_count": len(trimmed),
            "truncated": truncated,
            "degraded": degraded_by_cluster,
            "warnings": warnings,
            "ranked": [
                {
                    **s.model_dump(),
                    "degraded_features": degraded_by_cluster.get(s.cluster_id, []),
                }
                for s in trimmed
            ],
        }

    # ------------------------------------------------------------------
    # Pipeline 5: 3-Stage Concurrent property_full_dossier DAG
    # ------------------------------------------------------------------

    async def property_full_dossier(
        self,
        *,
        cluster_id: str | None = None,
        lat: float | None = None,
        lon: float | None = None,
        address: str | None = None,
        comune: str | None = None,
        provincia: str | None = None,
        asking_price_eur: float | None = None,
        sqm: float | None = None,
        ape_class: str | None = None,
        title: str = "",
        description: str = "",
        contract_type: ContractType = "sale",
        floor_num: float | None = None,
        has_elevator: bool | None = None,
        heating_type: str | None = None,
        condo_fees_monthly: float | None = None,
        profile_id: str | None = None,
        commute_pois: list[dict[str, Any]] | None = None,
        commute_mode: str = "drive",
        radius_m: int = 700,
        hydro_radius_m: int = 50,
        include_radon: bool = True,
        prima_casa: bool | None = None,
        seller_type: Literal["private", "builder"] | None = None,
        rendita_catastale: float | None = None,
        down_payment_pct: float | None = None,
        base_tan_pct: float | None = None,
        term_years: int | None = None,
        net_monthly_income: float | None = None,
        allow_border_override: bool = False,
    ) -> PropertyDossier:
        """Execute the 3-stage concurrent property due-diligence DAG with per-branch timeouts."""
        await self.initialize()

        # Always enforce strict drive/bike/walk-only scope upfront (rejects 'transit' -> tpl-lombardia-mcp)
        valid_commute_mode = validate_commute_mode(commute_mode)

        if cluster_id is not None and not cluster_id.strip():
            raise ValueError("cluster_id must not be blank.")
        if asking_price_eur is not None:
            asking_price_eur = validate_positive_float("asking_price_eur", asking_price_eur)
        if sqm is not None:
            sqm = validate_positive_float("sqm", sqm)
        if floor_num is not None:
            floor_num = validate_finite_float("floor_num", floor_num)
        if condo_fees_monthly is not None:
            condo_fees_monthly = validate_non_negative_float(
                "condo_fees_monthly", condo_fees_monthly
            )

        clean_cluster_id = cluster_id.strip() if cluster_id else ""
        clean_address = address.strip() if address else ""
        if not clean_cluster_id and (lat is None or lon is None) and not clean_address:
            raise ValueError(
                "Provide at least one of: (lat, lon), address, or cluster_id for property_full_dossier."
            )
        if (lat is None) != (lon is None):
            raise ValueError("Provide both lat and lon together, or neither.")

        caller_title = title
        caller_description = description
        caller_asking_price_override = asking_price_eur is not None
        caller_floor_num = floor_num
        caller_has_elevator = has_elevator
        caller_heating_type = heating_type
        caller_comune = comune
        caller_provincia = provincia
        explicit_address_override = bool(clean_address) and lat is None and lon is None

        degraded: list[str] = []
        attributions: list[str] = []

        # ==================================================================
        # STAGE 1: Resolve Cluster Metadata, BuyerProfile & Coordinates
        # ==================================================================
        cluster: PropertyCluster | None = None
        address_eff: str | None = clean_address or None
        cluster_fallback_coords: tuple[float, float] | None = None
        if clean_cluster_id:
            loaded = await self.db.get_cluster(clean_cluster_id, include_listings=True)
            if loaded is None:
                degraded.append(f"cluster_not_found:{clean_cluster_id}")
            else:
                cluster = _hydrate_cluster_red_flags(loaded)
                if lat is None and lon is None and cluster.lat is not None and cluster.lon is not None:
                    if explicit_address_override:
                        cluster_fallback_coords = (cluster.lat, cluster.lon)
                    else:
                        lat = cluster.lat
                        lon = cluster.lon
                if not address_eff and cluster.canonical_address:
                    address_eff = (
                        f"{cluster.canonical_address}, {cluster.comune}"
                        if cluster.comune and cluster.comune.lower() not in cluster.canonical_address.lower()
                        else cluster.canonical_address
                    )
                comune = comune or cluster.comune or None
                provincia = provincia or cluster.provincia
                asking_price_eur = (
                    asking_price_eur if asking_price_eur is not None else cluster.min_price_eur
                )
                sqm = sqm if sqm is not None else cluster.sqm
                ape_class = ape_class if ape_class is not None else cluster.ape_class
                contract_type = cluster.contract_type
                floor_num = floor_num if floor_num is not None else cluster.floor_num
                has_elevator = has_elevator if has_elevator is not None else cluster.has_elevator
                heating_type = heating_type if heating_type is not None else cluster.heating_type
                condo_fees_monthly = (
                    condo_fees_monthly
                    if condo_fees_monthly is not None
                    else cluster.condo_fees_monthly
                )
                title = title or cluster.canonical_title

        profile: BuyerProfile | None = None
        if profile_id is not None:
            clean_profile_id = profile_id.strip()
            if not clean_profile_id:
                raise ValueError("profile_id must be a non-empty string when provided.")
            profile = await self.buyer_intel.get_profile(clean_profile_id)
            if profile is None:
                degraded.append(f"profile_not_found:{clean_profile_id}")

        if commute_pois is not None:
            active_pois: list[dict[str, Any]] = list(commute_pois)
        elif profile is not None and profile.commute_pois:
            active_pois = list(profile.commute_pois)
        else:
            active_pois = []
        if active_pois:
            validate_commute_destinations(
                active_pois,
                allow_border_override=(allow_border_override if commute_pois is not None else True),
            )

        geocode: GeoPoint | None = None
        if (lat is None or lon is None) and address_eff:
            try:
                pts = await self._run_timed(
                    self.maps.geocode(
                        address_eff,
                        limit=1,
                        allow_border_override=allow_border_override,
                    ),
                    timeout_s=10.0,
                )
                if pts:
                    geocode = pts[0]
                    lat = geocode.lat
                    lon = geocode.lon
                    if explicit_address_override:
                        comune = caller_comune or geocode.comune or comune
                        provincia = caller_provincia or geocode.provincia or provincia
                    else:
                        comune = comune or geocode.comune
                        provincia = provincia or geocode.provincia
                    degraded.extend(geocode.degraded_features)
                    attributions.extend(geocode.attributions)
                else:
                    degraded.append("geocode_no_results")
            except TimeoutError:
                degraded.append("geocode_timeout")
            except Exception as exc:
                logger.warning("Stage 1 geocode failed: %s", exc)
                degraded.append(f"geocode_failed:{type(exc).__name__}")

        if (lat is None or lon is None) and cluster_fallback_coords is not None:
            lat, lon = cluster_fallback_coords

        if lat is not None and lon is not None:
            lat, lon = validate_lombardia_coords(
                lat, lon, allow_border_override=allow_border_override
            )

        # ==================================================================
        # STAGE 2: 7 Separate Concurrent Branches w/ Per-Branch Timeouts
        # ==================================================================
        cadastre: CadastreInfo | None = None
        omi_val: OmiValuation | None = None
        hydro_val: HydroHazard | None = None
        seismic_val: SeismicHazard | None = None
        neighborhood: NeighborhoodAudit | None = None
        environment: EnvironmentCheck | None = None
        commute: CommuteMatrixResult | None = None

        if lat is not None and lon is not None:
            branches: list[tuple[str, Coroutine[Any, Any, Any]]] = [
                (
                    "catasto",
                    self._run_timed(
                        self.territorial.lookup_parcel(
                            lat,
                            lon,
                            provincia=provincia,
                            allow_border_override=allow_border_override,
                        ),
                        self.branch_timeouts["catasto"],
                    ),
                ),
                (
                    "omi",
                    self._run_timed(
                        self.territorial.get_valuation(
                            lat=lat,
                            lon=lon,
                            comune=comune,
                            provincia=provincia,
                            contract_type=contract_type,
                            asking_price_eur=asking_price_eur,
                            sqm=sqm,
                            allow_border_override=allow_border_override,
                        ),
                        self.branch_timeouts["omi"],
                    ),
                ),
                (
                    "hydro",
                    self._run_timed(
                        self.territorial.assess_hydro(
                            lat,
                            lon,
                            radius_meter=hydro_radius_m,
                            allow_border_override=allow_border_override,
                        ),
                        self.branch_timeouts["hydro"],
                    ),
                ),
                (
                    "seismic",
                    self._run_timed(
                        self.territorial.assess_seismic(
                            lat=lat,
                            lon=lon,
                            comune=comune,
                            provincia=provincia,
                            allow_border_override=allow_border_override,
                        ),
                        self.branch_timeouts["seismic"],
                    ),
                ),
                (
                    "neighborhood",
                    self._run_timed(
                        self.maps.neighborhood_audit(
                            lat,
                            lon,
                            radius_m=radius_m,
                            allow_border_override=allow_border_override,
                        ),
                        self.branch_timeouts["neighborhood"],
                    ),
                ),
                (
                    "environment",
                    self._run_timed(
                        self.maps.environment_check(
                            lat,
                            lon,
                            include_radon=include_radon,
                            allow_border_override=allow_border_override,
                        ),
                        self.branch_timeouts["environment"],
                    ),
                ),
            ]
            if active_pois:
                branches.append(
                    (
                        "commute",
                        self._run_timed(
                            self.maps.commute_matrix(
                                lat,
                                lon,
                                active_pois,
                                mode=valid_commute_mode,
                                allow_border_override=(
                                    allow_border_override if commute_pois is not None else True
                                ),
                            ),
                            self.branch_timeouts["commute"],
                        ),
                    )
                )

            raw_results = await asyncio.gather(
                *(coro for _, coro in branches),
                return_exceptions=True,
            )

            for res in raw_results:
                if isinstance(res, BaseException) and not isinstance(res, Exception):
                    raise res

            seismic_branch_err: str | None = None
            for (name, _), res in zip(branches, raw_results, strict=True):
                if isinstance(res, TimeoutError):
                    degraded.append(f"{name}_timeout")
                    if name == "seismic":
                        seismic_branch_err = "seismic_timeout"
                    continue
                if isinstance(res, Exception):
                    logger.warning("Dossier Stage 2 branch %s failed: %s", name, res)
                    err_tag = f"{name}_failed:{type(res).__name__}"
                    degraded.append(err_tag)
                    if name == "seismic":
                        seismic_branch_err = err_tag
                    continue

                if name == "catasto" and isinstance(res, CadastreInfo):
                    cadastre = res
                    degraded.extend(res.degraded_features)
                    attributions.extend(res.attributions)
                    provincia = provincia or res.provincia
                    comune = comune or res.comune
                elif name == "omi" and isinstance(res, OmiValuation):
                    omi_val = res
                    degraded.extend(res.degraded_features)
                    attributions.extend(res.attributions)
                    provincia = provincia or res.provincia
                    comune = comune or res.comune
                elif name == "hydro" and isinstance(res, HydroHazard):
                    hydro_val = res
                    degraded.extend(res.degraded_features)
                    attributions.extend(res.attributions)
                    comune = comune or res.comune
                elif name == "seismic" and isinstance(res, SeismicHazard):
                    seismic_val = res
                    provincia = provincia or res.provincia
                    comune = comune or res.comune
                elif name == "neighborhood" and isinstance(res, NeighborhoodAudit):
                    neighborhood = res
                    degraded.extend(res.degraded_features)
                    attributions.extend(res.attributions)
                elif name == "environment" and isinstance(res, EnvironmentCheck):
                    environment = res
                    degraded.extend(res.degraded_features)
                    attributions.extend(res.attributions)
                elif name == "commute" and isinstance(res, CommuteMatrixResult):
                    commute = res
                    degraded.extend(res.degraded_features)
                    attributions.extend(res.attributions)

            bridge_cod_istat = (
                (hydro_val.cod_istat if hydro_val is not None else None)
                or (omi_val.codice_istat if omi_val is not None else None)
                or (
                    next(
                        (item.istat_code for item in cluster.listings if item.istat_code),
                        None,
                    )
                    if cluster is not None
                    else None
                )
            )
            bridge_comune = (
                (hydro_val.comune if hydro_val is not None else None)
                or (omi_val.comune if omi_val is not None else None)
                or comune
                or (cluster.comune or None if cluster is not None else None)
            )
            bridge_provincia = (
                provincia
                or (omi_val.provincia if omi_val is not None else None)
                or (cluster.provincia if cluster is not None else None)
            )
            if (bridge_cod_istat or bridge_comune) and hasattr(
                self.territorial, "bridge_offline_seismic"
            ):
                seismic_val = await self.territorial.bridge_offline_seismic(
                    seismic_val,
                    cod_istat=bridge_cod_istat,
                    comune=bridge_comune,
                    provincia=bridge_provincia,
                    lat=lat,
                    lon=lon,
                )
            if seismic_val is not None:
                degraded.extend(seismic_val.degraded_features)
                attributions.extend(seismic_val.attributions)
                provincia = provincia or seismic_val.provincia
                comune = comune or seismic_val.comune
        else:
            seismic_branch_err = None
            degraded.append("coordinates_unavailable")

        hazard_assessment: HazardAssessment | None = None
        if lat is not None and lon is not None and (hydro_val is not None or seismic_val is not None):
            h_degraded: list[str] = []
            h_attrs: list[str] = []
            if hydro_val is not None:
                h_degraded.extend(hydro_val.degraded_features)
                h_attrs.extend(hydro_val.attributions)
            else:
                h_degraded.append("hydro_unavailable")
            if seismic_branch_err is not None:
                h_degraded.append(seismic_branch_err)
            if seismic_val is not None:
                h_degraded.extend(seismic_val.degraded_features)
                h_attrs.extend(seismic_val.attributions)
            else:
                h_degraded.append("seismic_unavailable")
            hazard_assessment = HazardAssessment(
                scope="all",
                lat=lat,
                lon=lon,
                hydro=hydro_val,
                seismic=seismic_val,
                overall_risk_tier=combine_risk_tiers(
                    hydro_val.risk_tier if hydro_val is not None else "unknown",
                    seismic_to_tier(seismic_val.zona_sismica if seismic_val is not None else None),
                ),
                degraded_features=dedupe_preserve(h_degraded),
                attributions=dedupe_preserve(h_attrs),
            )

        # ==================================================================
        # STAGE 3: Risk Analysis, TCO/Mortgage & Profile Evaluation
        # ==================================================================
        if cluster is not None:
            risk_analysis = analyze_cluster_risks(
                cluster,
                extra_title=caller_title,
                extra_description=caller_description,
                ape_class=ape_class,
                provincia=provincia,
                sqm=sqm,
                floor_num=caller_floor_num,
                has_elevator=caller_has_elevator,
                heating_type=caller_heating_type,
            )
            cluster.red_flags = list(risk_analysis.red_flags)
        else:
            risk_analysis = analyze_listing_risks(
                title=title,
                description=description,
                ape_class=ape_class,
                provincia=provincia,
                sqm=sqm,
                floor_num=floor_num,
                has_elevator=has_elevator,
                heating_type=heating_type,
                contract_type=contract_type,
            )

        tco_mortgage: TcoMortgageResult | None = None
        if asking_price_eur is not None and asking_price_eur > 0:
            (
                eff_prima_casa,
                eff_seller_type,
                eff_down_pct,
                eff_tan_pct,
                eff_term,
                eff_income,
            ) = _resolve_tco_params(
                fctx=profile.financial_ctx if profile is not None else None,
                prima_casa=prima_casa,
                seller_type=seller_type,
                down_payment_pct=down_payment_pct,
                base_tan_pct=base_tan_pct,
                term_years=term_years,
                net_monthly_income=net_monthly_income,
            )
            try:
                tco_mortgage = calculate_tco_mortgage(
                    price_eur=asking_price_eur,
                    contract_type=contract_type,
                    prima_casa=eff_prima_casa,
                    seller_type=eff_seller_type,
                    rendita_catastale=rendita_catastale,
                    provincia=provincia,
                    comune=comune,
                    sqm=sqm,
                    ape_class=ape_class,
                    condo_fees_monthly=condo_fees_monthly or 0.0,
                    down_payment_pct=eff_down_pct,
                    base_tan_pct=eff_tan_pct,
                    term_years=eff_term,
                    net_monthly_income=eff_income,
                )
            except (ValueError, TypeError) as exc:
                degraded.append(f"tco_invalid:{exc}")

        cluster_score: ClusterScore | None = None
        if profile is not None:
            has_property_data = (
                cluster is not None
                or (lat is not None and lon is not None)
                or bool(address_eff)
                or (asking_price_eur is not None and asking_price_eur > 0)
                or (sqm is not None and sqm > 0)
                or bool(title.strip())
                or bool(description.strip())
            )
            if not has_property_data:
                degraded.append("scoring_skipped_insufficient_data")
            else:
                eval_ctx = EvaluationContext(
                    omi_valuation=omi_val,
                    hydro_hazard=hydro_val,
                    seismic_hazard=seismic_val,
                    neighborhood_audit=neighborhood,
                    commute_results=commute,
                    red_flag_report=risk_analysis,
                    ape_report=risk_analysis.ape_assessment,
                    tco_summary=tco_mortgage,
                )
                if cluster is not None:
                    coord_prec = (
                        "exact"
                        if (
                            lat is not None
                            and lon is not None
                            and (
                                cluster.lat is None
                                or cluster.lon is None
                                or lat != cluster.lat
                                or lon != cluster.lon
                            )
                        )
                        else cluster.coord_precision
                    )
                    eval_target = cluster.model_copy(
                        update={
                            "contract_type": contract_type,
                            "comune": comune or cluster.comune,
                            "provincia": provincia or cluster.provincia,
                            "canonical_address": address_eff or cluster.canonical_address,
                            "lat": lat,
                            "lon": lon,
                            "coord_precision": coord_prec,
                            "min_price_eur": asking_price_eur,
                            "max_price_eur": (
                                asking_price_eur
                                if caller_asking_price_override
                                else cluster.max_price_eur
                            ),
                            "sqm": sqm,
                            "ape_class": ape_class,
                            "floor_num": floor_num,
                            "has_elevator": has_elevator,
                            "heating_type": heating_type,
                            "condo_fees_monthly": condo_fees_monthly,
                            "red_flags": list(risk_analysis.red_flags),
                        }
                    )
                else:
                    eval_target = PropertyCluster(
                        cluster_id=clean_cluster_id or "ephemeral_dossier",
                        contract_type=contract_type,
                        canonical_title=title or address_eff or "Valutazione immobile",
                        comune=comune or "",
                        provincia=provincia,
                        canonical_address=address_eff,
                        lat=lat,
                        lon=lon,
                        coord_precision=(
                            "exact" if (lat is not None and lon is not None) else "none"
                        ),
                        sqm=sqm,
                        floor_num=floor_num,
                        has_elevator=has_elevator,
                        ape_class=ape_class,
                        heating_type=heating_type,
                        condo_fees_monthly=condo_fees_monthly,
                        min_price_eur=asking_price_eur,
                        max_price_eur=asking_price_eur,
                        red_flags=list(risk_analysis.red_flags),
                    )
                cluster_score = self.buyer_intel.evaluate_cluster(eval_target, profile, eval_ctx)

        return PropertyDossier(
            cluster=cluster,
            geocode=geocode,
            cadastre=cadastre,
            omi_valuation=omi_val,
            hazard_assessment=hazard_assessment,
            neighborhood_audit=neighborhood,
            environment_check=environment,
            commute_matrix=commute,
            risk_analysis=risk_analysis,
            tco_mortgage=tco_mortgage,
            cluster_score=cluster_score,
            degraded_features=dedupe_preserve(degraded),
            attributions=dedupe_preserve(attributions),
        )

    # ------------------------------------------------------------------
    # Pipeline 6: System Status & Dataset Sync (ZERO secret values exposed!)
    # ------------------------------------------------------------------

    async def system_status_and_sync(
        self,
        *,
        sync_omi_all: bool = False,
        refresh_seismic: bool = False,
        force_sync: bool = False,
    ) -> dict[str, Any]:
        """Report providers, boolean-only env status, DB/cache stats, and optional dataset sync."""
        await self.initialize()

        sync_results: dict[str, Any] = {}
        if sync_omi_all:
            sync_results["omi_all_lombardia"] = await self.territorial.sync_all_lombardia_omi(
                force=force_sync
            )
        if refresh_seismic:
            sync_results["seismic"] = await self.territorial.seismic.refresh_from_live()
        if sync_omi_all or refresh_seismic or force_sync:
            expired_purged = await self.db.clear_expired_cache()
            sync_results["expired_cache_purged"] = expired_purged

        db_stats = await self.db.get_db_stats()
        idealista_official = bool(
            self.settings.idealista_api_key and self.settings.idealista_api_secret
        )
        apify_on = bool(self.settings.apify_token)

        return {
            "server": "case-lombardia-mcp",
            "version": __version__,
            "configured_env_vars": {
                "CASE_LOMBARDIA_DB_PATH": (
                    bool(os.environ.get("CASE_LOMBARDIA_DB_PATH", "").strip())
                    or self.settings.db_path != DEFAULT_DB_PATH
                ),
                "CASE_LOMBARDIA_IMPORT_DIR": self.settings.import_dir is not None,
                "GOOGLE_MAPS_API_KEY": bool(self.settings.google_maps_api_key),
                "IDEALISTA_API_KEY": bool(self.settings.idealista_api_key),
                "IDEALISTA_API_SECRET": bool(self.settings.idealista_api_secret),
                "APIFY_TOKEN": apify_on,
                "APIFY_MAX_CHARGE_USD": (
                    bool(os.environ.get("APIFY_MAX_CHARGE_USD", "").strip())
                    or self.settings.apify_max_charge_usd != 0.50
                ),
                "IMMOBILIARE_APIFY_ACTOR": (
                    bool(os.environ.get("IMMOBILIARE_APIFY_ACTOR", "").strip())
                    or self.settings.immobiliare_apify_actor != DEFAULT_IMMOBILIARE_APIFY_ACTOR
                ),
                "IDEALISTA_APIFY_ACTOR": (
                    bool(os.environ.get("IDEALISTA_APIFY_ACTOR", "").strip())
                    or self.settings.idealista_apify_actor != DEFAULT_IDEALISTA_APIFY_ACTOR
                ),
                "CASA_APIFY_ACTOR": (
                    bool(os.environ.get("CASA_APIFY_ACTOR", "").strip())
                    or self.settings.casa_apify_actor != DEFAULT_CASA_APIFY_ACTOR
                ),
            },
            "capabilities": self.settings.configured_capabilities(),
            "active_providers": {
                "portals": {
                    "subito": "subito_hades_direct (deep_link_fallback)",
                    "immobiliare": (
                        "geo_autocomplete_direct+apify"
                        if apify_on
                        else "geo_autocomplete_direct+deep_link_only"
                    ),
                    "idealista": (
                        "official_oauth2_v3.5"
                        if idealista_official
                        else ("apify" if apify_on else "deep_link_only")
                    ),
                    "casa": "apify" if apify_on else "deep_link_only",
                },
                "territorial": {
                    "catasto": "ade_inspire_wms_1.3.0+rl_catastoRL",
                    "omi": "omi_portale_2026_1->milano_ckan->ade_geopoi_omi",
                    "hydro": "ispra_idrogeo_v3.3.1+rl_attestato->ispra_wms",
                    "seismic": "dpc_2025_05_seed+rl_peric_sismica+rl_attestato",
                },
                "maps": self.maps.provider_status(),
            },
            "excluded_sibling_mcps": {
                "broadband_connectivity": EXCLUDED_FTTH_MCP,
                "public_transport_routing": EXCLUDED_TPL_MCP,
            },
            "database": db_stats,
            "sync_results": sync_results,
        }
