"""Cross-slice orchestrator unifying portals, territorial, maps, intelligence, and SQLite DB."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Coroutine, Mapping, Sequence
from typing import Any, Literal, TypeVar

from case_lombardia_mcp import __version__
from case_lombardia_mcp.config import (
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
    calculate_tco_mortgage,
    detect_red_flags,
)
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
    HazardRiskTier,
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
from case_lombardia_mcp.territorial import TerritorialService

logger = logging.getLogger(__name__)

T = TypeVar("T")

_TIER_RANK: dict[HazardRiskTier, int] = {
    "unknown": 0,
    "low": 1,
    "moderate": 2,
    "high": 3,
    "very_high": 4,
}


def _dedupe_preserve(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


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
    for tier in tiers:
        rank = _TIER_RANK.get(tier, 0)
        if rank > best_rank:
            best = tier
            best_rank = rank
    return best


def _hydrate_cluster_red_flags(cluster: PropertyCluster) -> PropertyCluster:
    """Attach deduplicated red flags from active listings onto a PropertyCluster."""
    if cluster.red_flags:
        return cluster
    rf_by_code: dict[str, RedFlag] = {}
    sources = [x for x in cluster.listings if x.status == "active"] or list(cluster.listings)
    if sources:
        for item in sources:
            for rf in detect_red_flags(
                title=item.title,
                description=item.description,
                floor_num=item.floor_num,
                has_elevator=item.has_elevator,
                heating_type=item.heating_type,
            ):
                rf_by_code.setdefault(rf.code, rf)
    else:
        for rf in detect_red_flags(
            title=cluster.canonical_title,
            description="",
            floor_num=cluster.floor_num,
            has_elevator=cluster.has_elevator,
            heating_type=cluster.heating_type,
        ):
            rf_by_code.setdefault(rf.code, rf)
    cluster.red_flags = list(rf_by_code.values())
    return cluster


def _cluster_primary_text(cluster: PropertyCluster) -> tuple[str, str]:
    active = [x for x in cluster.listings if x.status == "active"] or list(cluster.listings)
    if not active:
        return cluster.canonical_title, ""
    best = max(active, key=lambda x: len(x.description or "") + len(x.title or ""))
    return best.title or cluster.canonical_title, best.description or ""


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
        await self.initialize()
        result = await self.portals.search(query)
        if ingest and result.listings:
            clusters = await self.deduplicator.ingest_listings(
                result.listings,
                run_red_flags=True,
            )
            result.clusters = clusters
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
        await self.initialize()

        if action == "mark_removed":
            ok = await self.deduplicator.mark_listing_removed(
                listing_id=listing_id,
                portal=portal,
                portal_listing_id=portal_listing_id,
                status=removed_status,
            )
            return {
                "action": "mark_removed",
                "updated": ok,
                "status": removed_status,
                "listing_id": listing_id,
                "portal": portal,
                "portal_listing_id": portal_listing_id,
            }

        if action == "price_drops":
            drops = await self.db.list_price_drops(limit=limit)
            return {
                "action": "price_drops",
                "count": len(drops),
                "price_drops": drops,
            }

        if action == "price_spreads":
            clusters = await self.db.list_clusters(
                comune=comune,
                provincia=provincia,
                contract_type=contract_type,
                min_price=min_price,
                max_price=max_price,
                include_listings=True,
                limit=max(limit * 3, 150),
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
            clusters = await self.db.list_clusters(
                comune=comune,
                provincia=provincia,
                contract_type=contract_type,
                include_listings=True,
                limit=max(limit * 3, 150),
            )
            dup_clusters = [
                _hydrate_cluster_red_flags(cl) for cl in clusters if cl.possible_duplicates
            ][:limit]
            return {
                "action": "possible_duplicates",
                "count": len(dup_clusters),
                "clusters": [c.model_dump() for c in dup_clusters],
            }

        if action == "list_clusters":
            clusters = await self.db.list_clusters(
                comune=comune,
                provincia=provincia,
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
        if subito_urn:
            live_listing = await fetch_allowlisted_subito_urn(subito_urn, self.portals.subito)
            if live_listing is None:
                return {
                    "action": "inspect",
                    "mode": "subito_urn",
                    "found": False,
                    "subito_urn": subito_urn,
                }
            ingested_clusters = await self.deduplicator.ingest_listings(
                [live_listing],
                run_red_flags=True,
            )
            row = await self.db.get_listing_by_portal_id(
                live_listing.portal, live_listing.portal_listing_id
            )
            lid = int(row["listing_id"]) if row else None
            snapshots = await self.db.get_listing_snapshots(lid) if lid is not None else []
            cluster = ingested_clusters[0] if ingested_clusters else None
            return {
                "action": "inspect",
                "mode": "subito_urn",
                "found": True,
                "listing_id": lid,
                "listing": live_listing.model_dump(),
                "cluster": cluster.model_dump() if cluster is not None else None,
                "snapshots": snapshots,
                "red_flags": [rf.model_dump() for rf in (cluster.red_flags if cluster else [])],
            }

        if cluster_id:
            cl = await self.db.get_cluster(cluster_id, include_listings=True)
            if cl is None:
                return {
                    "action": "inspect",
                    "mode": "cluster",
                    "found": False,
                    "cluster_id": cluster_id,
                }
            cl = _hydrate_cluster_red_flags(cl)
            snapshots_by_listing: dict[str, list[dict[str, Any]]] = {}
            for item in cl.listings:
                if item.listing_id is not None:
                    snapshots_by_listing[str(item.listing_id)] = (
                        await self.db.get_listing_snapshots(item.listing_id)
                    )
            matches = await self.db.get_cluster_matches(cluster_id)
            shortlist_item = await self.db.get_shortlist_item(cluster_id)
            return {
                "action": "inspect",
                "mode": "cluster",
                "found": True,
                "cluster": cl.model_dump(),
                "snapshots_by_listing": snapshots_by_listing,
                "matches": matches,
                "shortlist": shortlist_item.model_dump() if shortlist_item else None,
            }

        if listing_id is not None or (portal and portal_listing_id):
            listing: Listing | None = None
            if listing_id is not None:
                listing = await self.db.get_listing(listing_id)
            elif portal and portal_listing_id:
                row = await self.db.get_listing_by_portal_id(portal, portal_listing_id)
                if row is not None:
                    listing = await self.db.get_listing(int(row["listing_id"]))
            if listing is None:
                return {
                    "action": "inspect",
                    "mode": "listing",
                    "found": False,
                    "listing_id": listing_id,
                    "portal": portal,
                    "portal_listing_id": portal_listing_id,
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
            comune=comune,
            provincia=provincia,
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
            target = (url or (content if isinstance(content, str) else "") or "").strip()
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
                imported = [import_manual_listing(content)]
            elif isinstance(content, list) and all(isinstance(x, dict) for x in content):
                imported = [import_manual_listing(x) for x in content]
            else:
                raise ImportParseError(
                    "Provide a listing dict or list of listing dicts in 'content' for source_type='manual'."
                )
        else:
            raise ValueError(f"Unsupported source_type: {source_type!r}")

        clusters: list[PropertyCluster] = []
        if ingest and imported:
            clusters = await self.deduplicator.ingest_listings(imported, run_red_flags=True)

        rf_summary: list[dict[str, Any]] = []
        for cl in clusters:
            if cl.red_flags:
                rf_summary.append(
                    {
                        "cluster_id": cl.cluster_id,
                        "codes": [rf.code for rf in cl.red_flags],
                        "critical_count": sum(1 for rf in cl.red_flags if rf.severity == "CRITICAL"),
                        "high_count": sum(1 for rf in cl.red_flags if rf.severity == "HIGH"),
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
    ) -> EvaluationContext:
        title, desc = _cluster_primary_text(cluster)
        risk = analyze_listing_risks(
            title=title,
            description=desc,
            ape_class=cluster.ape_class,
            provincia=cluster.provincia,
            sqm=cluster.sqm,
            floor_num=cluster.floor_num,
            has_elevator=cluster.has_elevator,
            heating_type=cluster.heating_type,
        )

        tco: TcoMortgageResult | None = None
        if cluster.min_price_eur is not None and cluster.min_price_eur > 0:
            fctx = profile.financial_ctx or {}
            try:
                tco = calculate_tco_mortgage(
                    price_eur=cluster.min_price_eur,
                    contract_type=cluster.contract_type,
                    prima_casa=bool(fctx.get("prima_casa", True)),
                    seller_type=fctx.get("seller_type", "private"),
                    provincia=cluster.provincia or "MI",
                    comune=cluster.comune or None,
                    sqm=cluster.sqm,
                    ape_class=cluster.ape_class,
                    condo_fees_monthly=cluster.condo_fees_monthly or 0.0,
                    down_payment_pct=float(fctx.get("down_payment_pct", 20.0)),
                    base_tan_pct=float(fctx.get("base_tan_pct", 3.0)),
                    term_years=int(fctx.get("term_years", 25)),
                    net_monthly_income=(
                        float(fctx["net_monthly_income"])
                        if fctx.get("net_monthly_income") is not None
                        else None
                    ),
                )
            except ValueError as exc:
                logger.debug("Skipping TCO during scoring for %s: %s", cluster.cluster_id, exc)

        omi_val: OmiValuation | None = None
        hydro_val: HydroHazard | None = None
        seismic_val: SeismicHazard | None = None
        neigh_val: NeighborhoodAudit | None = None
        commute_val: CommuteMatrixResult | None = None

        if enrich_live and cluster.lat is not None and cluster.lon is not None:
            valid_mode = validate_commute_mode(commute_mode)
            branch_names: list[str] = ["omi", "hydro", "seismic", "neighborhood"]
            tasks: list[Coroutine[Any, Any, Any]] = [
                self._run_timed(
                    self.territorial.get_valuation(
                        lat=cluster.lat,
                        lon=cluster.lon,
                        comune=cluster.comune or None,
                        provincia=cluster.provincia,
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
                        comune=cluster.comune or None,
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
                branch_names.append("commute")
                tasks.append(
                    self._run_timed(
                        self.maps.commute_matrix(
                            cluster.lat,
                            cluster.lon,
                            profile.commute_pois,
                            mode=valid_mode,
                        ),
                        self.branch_timeouts["commute"],
                    )
                )

            results = await asyncio.gather(*tasks, return_exceptions=True)
            for name, res in zip(branch_names, results, strict=True):
                if isinstance(res, BaseException):
                    continue
                if name == "omi" and isinstance(res, OmiValuation):
                    omi_val = res
                elif name == "hydro" and isinstance(res, HydroHazard):
                    hydro_val = res
                elif name == "seismic" and isinstance(res, SeismicHazard):
                    seismic_val = res
                elif name == "neighborhood" and isinstance(res, NeighborhoodAudit):
                    neigh_val = res
                elif name == "commute" and isinstance(res, CommuteMatrixResult):
                    commute_val = res

        return EvaluationContext(
            omi_valuation=omi_val,
            hydro_hazard=hydro_val,
            seismic_hazard=seismic_val,
            neighborhood_audit=neigh_val,
            commute_results=commute_val,
            red_flag_report=risk,
            ape_report=risk.ape_assessment,
            tco_summary=tco,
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
        await self.initialize()
        if enrich_live:
            validate_commute_mode(commute_mode)

        profile: BuyerProfile | None = None
        if profile_id:
            profile = await self.buyer_intel.get_profile(profile_id)
            if profile is None:
                raise ValueError(f"BuyerProfile {profile_id!r} not found.")
        else:
            profile = await self.buyer_intel.get_default_profile(
                contract_type=contract_type or "sale"
            )

        effective_contract = contract_type or profile.contract_type

        clusters: list[PropertyCluster] = []
        if cluster_ids:
            for cid in cluster_ids:
                cl = await self.db.get_cluster(cid, include_listings=True)
                if cl is not None:
                    clusters.append(_hydrate_cluster_red_flags(cl))
        else:
            raw_clusters = await self.db.list_clusters(
                comune=comune,
                provincia=provincia,
                contract_type=effective_contract,
                include_listings=True,
                limit=max(limit * 2, 100),
            )
            clusters = [_hydrate_cluster_red_flags(cl) for cl in raw_clusters]

        eval_contexts: dict[str, EvaluationContext] = {}
        for cl in clusters:
            eval_contexts[cl.cluster_id] = await self._build_eval_context_for_cluster(
                cl,
                profile,
                enrich_live=enrich_live,
                commute_mode=commute_mode,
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
            "ranked": [s.model_dump() for s in trimmed],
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
        prima_casa: bool = True,
        seller_type: Literal["private", "builder"] = "private",
        rendita_catastale: float | None = None,
        down_payment_pct: float = 20.0,
        base_tan_pct: float = 3.0,
        term_years: int = 25,
        net_monthly_income: float | None = None,
        allow_border_override: bool = False,
    ) -> PropertyDossier:
        """Execute the 3-stage concurrent property due-diligence DAG with per-branch timeouts."""
        await self.initialize()

        # Always enforce strict drive/bike/walk-only scope upfront (rejects 'transit' -> tpl-lombardia-mcp)
        valid_commute_mode = validate_commute_mode(commute_mode)

        if cluster_id is None and (lat is None or lon is None) and not address:
            raise ValueError(
                "Provide at least one of: (lat, lon), address, or cluster_id for property_full_dossier."
            )
        if (lat is None) != (lon is None):
            raise ValueError("Provide both lat and lon together, or neither.")

        degraded: list[str] = []
        attributions: list[str] = []

        # ==================================================================
        # STAGE 1: Resolve Cluster Metadata, BuyerProfile & Coordinates
        # ==================================================================
        cluster: PropertyCluster | None = None
        if cluster_id:
            loaded = await self.db.get_cluster(cluster_id, include_listings=True)
            if loaded is None:
                degraded.append(f"cluster_not_found:{cluster_id}")
            else:
                cluster = _hydrate_cluster_red_flags(loaded)
                if lat is None and lon is None and cluster.lat is not None and cluster.lon is not None:
                    lat = cluster.lat
                    lon = cluster.lon
                if not address and cluster.canonical_address:
                    address = (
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
                c_title, c_desc = _cluster_primary_text(cluster)
                title = title or c_title
                description = description or c_desc

        profile: BuyerProfile | None = None
        if profile_id:
            profile = await self.buyer_intel.get_profile(profile_id)
            if profile is None:
                degraded.append(f"profile_not_found:{profile_id}")

        active_pois: list[dict[str, Any]] = list(commute_pois or [])
        if not active_pois and profile is not None and profile.commute_pois:
            active_pois = list(profile.commute_pois)

        geocode: GeoPoint | None = None
        if (lat is None or lon is None) and address:
            try:
                pts = await self._run_timed(
                    self.maps.geocode(
                        address,
                        limit=1,
                        allow_border_override=allow_border_override,
                    ),
                    timeout_s=10.0,
                )
                if pts:
                    geocode = pts[0]
                    lat = geocode.lat
                    lon = geocode.lon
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
                                allow_border_override=allow_border_override,
                            ),
                            self.branch_timeouts["commute"],
                        ),
                    )
                )

            raw_results = await asyncio.gather(
                *(coro for _, coro in branches),
                return_exceptions=True,
            )

            for (name, _), res in zip(branches, raw_results, strict=True):
                if isinstance(res, TimeoutError):
                    degraded.append(f"{name}_timeout")
                    continue
                if isinstance(res, BaseException):
                    logger.warning("Dossier Stage 2 branch %s failed: %s", name, res)
                    degraded.append(f"{name}_failed:{type(res).__name__}")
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
                    degraded.extend(res.degraded_features)
                    attributions.extend(res.attributions)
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
        else:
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
                overall_risk_tier=_combine_risk_tiers(
                    hydro_val.risk_tier if hydro_val is not None else "unknown",
                    _seismic_to_tier(seismic_val),
                ),
                degraded_features=_dedupe_preserve(h_degraded),
                attributions=_dedupe_preserve(h_attrs),
            )

        # ==================================================================
        # STAGE 3: Risk Analysis, TCO/Mortgage & Profile Evaluation
        # ==================================================================
        risk_analysis: RiskAnalysisResult = analyze_listing_risks(
            title=title,
            description=description,
            ape_class=ape_class,
            provincia=provincia,
            sqm=sqm,
            floor_num=floor_num,
            has_elevator=has_elevator,
            heating_type=heating_type,
        )

        tco_mortgage: TcoMortgageResult | None = None
        if asking_price_eur is not None and asking_price_eur > 0:
            fctx = profile.financial_ctx if profile is not None else {}
            eff_income = (
                net_monthly_income
                if net_monthly_income is not None
                else (
                    float(fctx["net_monthly_income"])
                    if fctx.get("net_monthly_income") is not None
                    else None
                )
            )
            try:
                tco_mortgage = calculate_tco_mortgage(
                    price_eur=asking_price_eur,
                    contract_type=contract_type,
                    prima_casa=prima_casa,
                    seller_type=seller_type,
                    rendita_catastale=rendita_catastale,
                    provincia=provincia or "MI",
                    comune=comune,
                    sqm=sqm,
                    ape_class=ape_class,
                    condo_fees_monthly=condo_fees_monthly or 0.0,
                    down_payment_pct=down_payment_pct,
                    base_tan_pct=base_tan_pct,
                    term_years=term_years,
                    net_monthly_income=eff_income,
                )
            except ValueError as exc:
                degraded.append(f"tco_invalid:{exc}")

        cluster_score: ClusterScore | None = None
        if profile is not None:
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
            eval_target = cluster or PropertyCluster(
                cluster_id=cluster_id or "ephemeral_dossier",
                contract_type=contract_type,
                canonical_title=title or address or "Valutazione immobile",
                comune=comune or "",
                provincia=provincia,
                canonical_address=address,
                lat=lat,
                lon=lon,
                coord_precision="exact" if (lat is not None and lon is not None) else "none",
                sqm=sqm,
                floor_num=floor_num,
                has_elevator=has_elevator,
                ape_class=ape_class,
                heating_type=heating_type,
                condo_fees_monthly=condo_fees_monthly,
                min_price_eur=asking_price_eur,
                max_price_eur=asking_price_eur,
                red_flags=risk_analysis.red_flags,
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
            degraded_features=_dedupe_preserve(degraded),
            attributions=_dedupe_preserve(attributions),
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

        db_stats = await self.db.get_db_stats()
        idealista_official = bool(
            self.settings.idealista_api_key and self.settings.idealista_api_secret
        )
        apify_on = bool(self.settings.apify_token)

        return {
            "server": "case-lombardia-mcp",
            "version": __version__,
            "configured_env_vars": {
                "GOOGLE_MAPS_API_KEY": bool(self.settings.google_maps_api_key),
                "IDEALISTA_API_KEY": bool(self.settings.idealista_api_key),
                "IDEALISTA_API_SECRET": bool(self.settings.idealista_api_secret),
                "APIFY_TOKEN": apify_on,
                "CASE_LOMBARDIA_IMPORT_DIR": self.settings.import_dir is not None,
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
