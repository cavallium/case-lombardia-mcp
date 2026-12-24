"""Cross-portal deduplication engine with safety vetoes, complete-linkage clustering & relisting."""

from __future__ import annotations

import hashlib
import statistics
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from case_lombardia_mcp.db import Database
from case_lombardia_mcp.geo_math import haversine_m
from case_lombardia_mcp.intelligence.normalizer import (
    normalize_address,
    normalize_agency_name,
    normalize_text,
    tokenize_italian,
)
from case_lombardia_mcp.intelligence.red_flags import detect_red_flags
from case_lombardia_mcp.models import Listing, PropertyCluster, RedFlag, merge_red_flags
from case_lombardia_mcp.shared_utils import normalize_ape_class, normalize_floor

# Stage 2 signal weights (sum = 1.00)
WEIGHT_GEO = 0.22
WEIGHT_GEO_CENTROID_DOWNWEIGHTED = 0.08
WEIGHT_ADDRESS = 0.20
WEIGHT_SQM = 0.18
WEIGHT_PRICE = 0.12
WEIGHT_ROOMS_BATHS = 0.10
WEIGHT_FLOOR = 0.08
WEIGHT_TEXT_FEATURES = 0.10

MIN_AVAILABLE_WEIGHT_AUTO_MERGE = 0.60
AUTO_MERGE_THRESHOLD = 0.82
POSSIBLE_DUPLICATE_THRESHOLD = 0.68
RELISTING_THRESHOLD = 0.85
RELISTING_WINDOW_DAYS = 180.0

CENTROID_NO_STREET_CAP = 0.75
DISTINCT_CIVIC_CAP = 0.55
DISTINCT_FLOOR_CAP = 0.60
SAME_PORTAL_SAME_AGENCY_CAP = 0.75

_RESIDENTIAL_COMPAT_GROUP: frozenset[str] = frozenset({"apartment", "loft"})
_PRECISION_RANK: dict[str, int] = {"exact": 3, "approximate": 2, "centroid": 1, "none": 0}


class PairScore(BaseModel):
    """Explainable multi-signal similarity score and veto audit between two listings."""

    score: float
    raw_score: float
    available_weight: float
    signals: dict[str, float | None] = Field(default_factory=dict)
    vetoes_applied: list[str] = Field(default_factory=list)
    can_auto_merge: bool = False
    match_type: Literal["auto_merged", "possible_duplicate", "no_match"] = "no_match"


def _compatible_property_types(type_a: str, type_b: str) -> bool:
    if type_a == type_b:
        return True
    return type_a in _RESIDENTIAL_COMPAT_GROUP and type_b in _RESIDENTIAL_COMPAT_GROUP


def _listing_street_civic(listing: Listing) -> tuple[str | None, str | None]:
    return normalize_address(listing.address_raw)


def _listing_floor_num(listing: Listing) -> float | None:
    if listing.floor_num is not None:
        return float(listing.floor_num)
    if listing.floor_raw:
        fnum, _ = normalize_floor(listing.floor_raw)
        return fnum
    return None


def _agencies_match(agency_a: str | None, agency_b: str | None) -> bool:
    na = normalize_agency_name(agency_a)
    nb = normalize_agency_name(agency_b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    return fuzz.token_sort_ratio(na, nb) >= 88.0


def _content_hash_text(title: str, description: str) -> str:
    payload = f"{normalize_text(title)}|{normalize_text(description)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _row_to_opt_bool(val: Any) -> bool | None:
    if val is None:
        return None
    return bool(val)


def _parse_iso_utc(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


class DeduplicationEngine:
    """Two-stage Italian real-estate deduplication, deterministic clustering & relisting engine."""

    def __init__(self, db: Database | None = None) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Stage 1: Fast Candidate Blocking
    # ------------------------------------------------------------------

    def passes_blocking(self, a: Listing, b: Listing) -> bool:
        """Return True iff listings `(a, b)` satisfy all Stage 1 blocking rules."""
        if a.contract_type != b.contract_type:
            return False
        if not _compatible_property_types(a.property_type, b.property_type):
            return False

        prov_a = a.provincia.strip().upper() if a.provincia and a.provincia.strip() else None
        prov_b = b.provincia.strip().upper() if b.provincia and b.provincia.strip() else None
        if prov_a and prov_b and prov_a != prov_b:
            return False
        same_provincia = bool(prov_a and prov_b and prov_a == prov_b)

        # Geographic blocking
        street_a, _ = _listing_street_civic(a)
        street_b, _ = _listing_street_civic(b)
        comune_a = normalize_text(a.comune)
        comune_b = normalize_text(b.comune)
        quart_a = normalize_text(a.quartiere)
        quart_b = normalize_text(b.quartiere)

        same_comune = bool(comune_a and comune_b and comune_a == comune_b)
        same_street = bool(
            street_a
            and street_b
            and (street_a == street_b or fuzz.token_sort_ratio(street_a, street_b) >= 88.0)
        )
        same_quartiere = bool(quart_a and quart_b and quart_a == quart_b)

        if a.lat is not None and a.lon is not None and b.lat is not None and b.lon is not None:
            dist = haversine_m(a.lat, a.lon, b.lat, b.lon)
            if dist > 500.0:
                # Allow centroid-geocoded listing on identical street+comune up to 1.5km
                either_centroid = a.coord_precision == "centroid" or b.coord_precision == "centroid"
                if not (either_centroid and same_comune and same_street and dist <= 1500.0):
                    return False
        else:
            if comune_a and comune_b and not same_comune:
                return False
            if same_comune:
                if not (same_street or same_quartiere):
                    return False
            elif not (same_street and same_provincia):
                return False

        # Surface area blocking: <= 20% or <= 12 m²
        if a.sqm is not None and b.sqm is not None and a.sqm > 0 and b.sqm > 0:
            diff_m2 = abs(a.sqm - b.sqm)
            diff_pct = diff_m2 / max(a.sqm, b.sqm)
            if diff_pct > 0.20 and diff_m2 > 12.0:
                return False

        # Price blocking: <= 25%
        if (
            a.price_eur is not None
            and b.price_eur is not None
            and a.price_eur > 0
            and b.price_eur > 0
        ):
            price_diff_pct = abs(a.price_eur - b.price_eur) / max(a.price_eur, b.price_eur)
            if price_diff_pct > 0.25:
                return False

        return True

    # ------------------------------------------------------------------
    # Stage 2: Multi-Signal Weighted Scorer + Critical Safety Vetoes
    # ------------------------------------------------------------------

    def score_pair(self, a: Listing, b: Listing) -> PairScore:
        """Compute multi-signal similarity score (0.0-1.0) with all DC-6 safety vetoes."""
        street_a, civic_a = _listing_street_civic(a)
        street_b, civic_b = _listing_street_civic(b)
        floor_a = _listing_floor_num(a)
        floor_b = _listing_floor_num(b)

        centroid_missing_street = (
            (a.coord_precision != "exact" or b.coord_precision != "exact")
            and (not street_a or not street_b)
        )

        signals: dict[str, float | None] = {
            "geo": None,
            "address": None,
            "sqm": None,
            "price": None,
            "rooms_baths": None,
            "floor": None,
            "text_features": None,
        }
        weighted_sum = 0.0
        avail_weight = 0.0

        # 1. Geo distance signal
        if a.lat is not None and a.lon is not None and b.lat is not None and b.lon is not None:
            dist = haversine_m(a.lat, a.lon, b.lat, b.lon)
            if dist <= 30.0:
                geo_s = 1.0
            elif dist <= 150.0:
                geo_s = 0.85
            elif dist <= 300.0:
                geo_s = 0.60
            elif dist <= 500.0:
                geo_s = 0.25
            else:
                geo_s = 0.0
            w_geo = WEIGHT_GEO_CENTROID_DOWNWEIGHTED if centroid_missing_street else WEIGHT_GEO
            signals["geo"] = geo_s
            weighted_sum += geo_s * w_geo
            avail_weight += w_geo

        # 2. Normalized address signal
        same_street_flag = False
        if street_a and street_b:
            if street_a == street_b:
                same_street_flag = True
                addr_s = (1.0 if civic_a == civic_b else 0.10) if civic_a and civic_b else 0.78
            else:
                ratio = fuzz.token_sort_ratio(street_a, street_b)
                if ratio >= 88.0:
                    same_street_flag = True
                    addr_s = (0.90 if civic_a == civic_b else 0.10) if civic_a and civic_b else 0.70
                else:
                    addr_s = 0.0
            signals["address"] = addr_s
            weighted_sum += addr_s * WEIGHT_ADDRESS
            avail_weight += WEIGHT_ADDRESS

        # 3. Surface area (sqm) signal
        if a.sqm is not None and b.sqm is not None and a.sqm > 0 and b.sqm > 0:
            diff_m2 = abs(a.sqm - b.sqm)
            diff_pct = diff_m2 / max(a.sqm, b.sqm)
            if diff_pct <= 0.02 or diff_m2 <= 2.0:
                sqm_s = 1.0
            elif diff_pct <= 0.06:
                sqm_s = 0.80
            elif diff_pct <= 0.10:
                sqm_s = 0.50
            elif diff_pct <= 0.15:
                sqm_s = 0.20
            else:
                sqm_s = 0.0
            signals["sqm"] = sqm_s
            weighted_sum += sqm_s * WEIGHT_SQM
            avail_weight += WEIGHT_SQM

        # 4. Price similarity signal
        if (
            a.price_eur is not None
            and b.price_eur is not None
            and a.price_eur > 0
            and b.price_eur > 0
        ):
            p_diff = abs(a.price_eur - b.price_eur) / max(a.price_eur, b.price_eur)
            if p_diff <= 0.02:
                price_s = 1.0
            elif p_diff <= 0.06:
                price_s = 0.80
            elif p_diff <= 0.12:
                price_s = 0.45
            elif p_diff <= 0.20:
                price_s = 0.15
            else:
                price_s = 0.0
            signals["price"] = price_s
            weighted_sum += price_s * WEIGHT_PRICE
            avail_weight += WEIGHT_PRICE

        # 5. Rooms + Bathrooms signal
        if a.rooms is not None and b.rooms is not None:
            if a.rooms == b.rooms:
                if a.bathrooms is not None and b.bathrooms is not None:
                    if a.bathrooms == b.bathrooms:
                        rb_s = 1.0
                    elif abs(a.bathrooms - b.bathrooms) == 1:
                        rb_s = 0.75
                    else:
                        rb_s = 0.35
                else:
                    rb_s = 0.75
            elif abs(a.rooms - b.rooms) == 1:
                rb_s = 0.25
            else:
                rb_s = 0.0
            signals["rooms_baths"] = rb_s
            weighted_sum += rb_s * WEIGHT_ROOMS_BATHS
            avail_weight += WEIGHT_ROOMS_BATHS

        # 6. Floor signal
        if floor_a is not None and floor_b is not None:
            if floor_a == floor_b:
                floor_s = 1.0
            elif {floor_a, floor_b} == {0.0, 0.5}:
                floor_s = 0.60
            elif abs(floor_a - floor_b) <= 1.0:
                floor_s = 0.20
            else:
                floor_s = 0.0
            signals["floor"] = floor_s
            weighted_sum += floor_s * WEIGHT_FLOOR
            avail_weight += WEIGHT_FLOOR

        # 7. Text (RapidFuzz + Italian stopword Jaccard) & structured feature overlap
        text_a = normalize_text(f"{a.title} {a.description}")
        text_b = normalize_text(f"{b.title} {b.description}")
        tok_a = tokenize_italian(text_a)
        tok_b = tokenize_italian(text_b)
        text_s: float | None = None
        if tok_a and tok_b:
            jaccard = len(tok_a & tok_b) / len(tok_a | tok_b)
            rf_sim = fuzz.token_set_ratio(text_a, text_b) / 100.0
            text_s = 0.5 * jaccard + 0.5 * rf_sim

        feat_matches = 0
        feat_total = 0
        ape_a = normalize_ape_class(a.ape_class)
        ape_b = normalize_ape_class(b.ape_class)
        if ape_a and ape_b:
            feat_total += 1
            if ape_a == ape_b:
                feat_matches += 1
        for attr in ("has_elevator", "has_parking", "has_terrace", "has_balcony"):
            va = getattr(a, attr)
            vb = getattr(b, attr)
            if va is not None and vb is not None:
                feat_total += 1
                if va == vb:
                    feat_matches += 1
        if a.agency_name and b.agency_name:
            feat_total += 1
            if _agencies_match(a.agency_name, b.agency_name):
                feat_matches += 1

        feat_s: float | None = (feat_matches / feat_total) if feat_total > 0 else None
        tf_s: float | None = None
        if text_s is not None and feat_s is not None:
            tf_s = 0.6 * text_s + 0.4 * feat_s
        elif text_s is not None:
            tf_s = text_s
        elif feat_s is not None:
            tf_s = feat_s

        if tf_s is not None:
            signals["text_features"] = round(tf_s, 4)
            weighted_sum += tf_s * WEIGHT_TEXT_FEATURES
            avail_weight += WEIGHT_TEXT_FEATURES

        raw_score = (weighted_sum / avail_weight) if avail_weight > 0 else 0.0
        final_score = raw_score
        vetoes: list[str] = []

        # --- CRITICAL SAFETY VETOES (DC-6) ---
        # Veto 1: Centroid/non-exact coords + missing normalized street -> cap <= 0.75
        if centroid_missing_street:
            final_score = min(final_score, CENTROID_NO_STREET_CAP)
            vetoes.append("centroid_no_street_cap")

        # Veto 2: Distinct explicit civic numbers on same street -> cap <= 0.55
        if same_street_flag and civic_a and civic_b and civic_a != civic_b:
            final_score = min(final_score, DISTINCT_CIVIC_CAP)
            vetoes.append("distinct_civic_veto")

        # Veto 3: Distinct explicit floors (|floor_a - floor_b| >= 2) -> cap <= 0.60
        if floor_a is not None and floor_b is not None and abs(floor_a - floor_b) >= 2.0:
            final_score = min(final_score, DISTINCT_FLOOR_CAP)
            vetoes.append("distinct_floor_veto")

        # Veto 4: Active same-portal + same-agency distinct portal_listing_id -> cap <= 0.75
        if (
            a.status == "active"
            and b.status == "active"
            and a.portal == b.portal
            and a.portal_listing_id != b.portal_listing_id
            and _agencies_match(a.agency_name, b.agency_name)
        ):
            final_score = min(final_score, SAME_PORTAL_SAME_AGENCY_CAP)
            vetoes.append("same_portal_same_agency_cap")

        final_score = round(max(0.0, min(1.0, final_score)), 4)
        raw_score = round(max(0.0, min(1.0, raw_score)), 4)
        avail_weight = round(avail_weight, 4)

        can_auto_merge = (
            final_score >= AUTO_MERGE_THRESHOLD
            and avail_weight >= MIN_AVAILABLE_WEIGHT_AUTO_MERGE
            and not vetoes
        )
        if can_auto_merge:
            match_type: Literal["auto_merged", "possible_duplicate", "no_match"] = "auto_merged"
        elif final_score >= POSSIBLE_DUPLICATE_THRESHOLD:
            match_type = "possible_duplicate"
        else:
            match_type = "no_match"

        return PairScore(
            score=final_score,
            raw_score=raw_score,
            available_weight=avail_weight,
            signals=signals,
            vetoes_applied=vetoes,
            can_auto_merge=can_auto_merge,
            match_type=match_type,
        )

    # ------------------------------------------------------------------
    # Deterministic Complete-Linkage Clustering (In-Memory)
    # ------------------------------------------------------------------

    @staticmethod
    def _canonical_listing_key(listing: Listing) -> tuple[str, str]:
        return (listing.portal, listing.portal_listing_id)

    def cluster_in_memory(
        self,
        listings: Sequence[Listing],
        *,
        user_splits: set[tuple[int, int]] | None = None,
        user_confirmed: set[tuple[int, int]] | None = None,
    ) -> tuple[list[list[Listing]], list[tuple[Listing, Listing, PairScore]]]:
        """Deterministically partition listings using descending-score complete-linkage clustering.

        Every cross-cluster pair is verified against threshold (`>= 0.82`), available weight
        (`>= 0.60`), ALL safety vetoes, and `user_splits` before two clusters are merged.
        """
        splits = user_splits or set()
        confirmed = user_confirmed or set()

        # Sort canonically so clustering is 100% independent of input order
        ordered = sorted(
            listings,
            key=lambda x: (x.listing_id if x.listing_id is not None else 10**12, x.portal, x.portal_listing_id),
        )
        n = len(ordered)
        if n == 0:
            return [], []

        def _pair_id_key(i: int, j: int) -> tuple[int, int] | None:
            li, lj = ordered[i].listing_id, ordered[j].listing_id
            if li is None or lj is None:
                return None
            return (li, lj) if li < lj else (lj, li)

        pair_cache: dict[tuple[int, int], PairScore] = {}
        auto_candidates: list[tuple[float, tuple[str, str], tuple[str, str], int, int]] = []
        recorded_pairs: list[tuple[Listing, Listing, PairScore]] = []

        for i in range(n):
            for j in range(i + 1, n):
                pk = _pair_id_key(i, j)
                is_split = pk in splits if pk is not None else False
                is_conf = pk in confirmed if pk is not None else False

                if is_split:
                    continue

                if is_conf or self.passes_blocking(ordered[i], ordered[j]):
                    ps = self.score_pair(ordered[i], ordered[j])
                    pair_cache[(i, j)] = ps
                    if is_conf or ps.can_auto_merge:
                        priority = 2.0 if is_conf else ps.score
                        auto_candidates.append(
                            (
                                priority,
                                self._canonical_listing_key(ordered[i]),
                                self._canonical_listing_key(ordered[j]),
                                i,
                                j,
                            )
                        )
                    if ps.match_type != "no_match" or is_conf:
                        recorded_pairs.append((ordered[i], ordered[j], ps))

        # Sort candidate merge edges by descending score, then deterministic canonical keys
        auto_candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

        # Maintain disjoint clusters as index sets
        clusters: list[set[int]] = [{i} for i in range(n)]
        member_to_cluster: dict[int, int] = {i: i for i in range(n)}

        for _priority, _ka, _kb, i, j in auto_candidates:
            ci = member_to_cluster[i]
            cj = member_to_cluster[j]
            if ci == cj:
                continue

            # Complete-linkage check across EVERY cross-cluster pair (x in ci, y in cj)
            can_merge = True
            for x in clusters[ci]:
                for y in clusters[cj]:
                    lo, hi = (x, y) if x < y else (y, x)
                    pk = _pair_id_key(lo, hi)
                    if pk is not None and pk in splits:
                        can_merge = False
                        break
                    if pk is not None and pk in confirmed:
                        continue
                    pair_ps: PairScore | None = pair_cache.get((lo, hi))
                    if pair_ps is None:
                        if not self.passes_blocking(ordered[lo], ordered[hi]):
                            can_merge = False
                            break
                        pair_ps = self.score_pair(ordered[lo], ordered[hi])
                        pair_cache[(lo, hi)] = pair_ps
                    if not pair_ps.can_auto_merge:
                        can_merge = False
                        break
                if not can_merge:
                    break

            if can_merge:
                # Merge smaller index cluster ID as canonical survivor
                keep, drop = (ci, cj) if ci < cj else (cj, ci)
                for idx in clusters[drop]:
                    clusters[keep].add(idx)
                    member_to_cluster[idx] = keep
                clusters[drop].clear()

        result_clusters = [
            [ordered[idx] for idx in sorted(grp)]
            for grp in clusters
            if grp
        ]
        return result_clusters, recorded_pairs

    # ------------------------------------------------------------------
    # Full SQLite Persistence, Snapshots, Price Spread & Relisting
    # ------------------------------------------------------------------

    def _normalize_listing_in_place(self, listing: Listing) -> tuple[Listing, str | None, str | None]:
        street_norm, civic_norm = normalize_address(listing.address_raw)
        floor_num = listing.floor_num
        is_top = listing.is_top_floor
        if listing.floor_raw:
            parsed_floor, parsed_top = normalize_floor(listing.floor_raw)
            if floor_num is None:
                floor_num = parsed_floor
            is_top = is_top or parsed_top
        ape_norm = normalize_ape_class(listing.ape_class)
        updated = listing.model_copy(
            update={
                "floor_num": floor_num,
                "is_top_floor": is_top,
                "ape_class": ape_norm,
            }
        )
        return updated, street_norm, civic_norm

    async def _load_all_listings(
        self,
        *,
        status: str | None = None,
        statuses: Sequence[str] | None = None,
        contract_type: str | None = None,
        page_size: int = 1000,
    ) -> list[Listing]:
        """Paginate through db.list_listings without silently truncating at 500."""
        assert self.db is not None
        rows: list[Listing] = []
        offset = 0
        while True:
            batch = await self.db.list_listings(
                status=status,
                statuses=statuses,
                contract_type=contract_type,
                limit=page_size,
                offset=offset,
            )
            if not batch:
                break
            rows.extend(batch)
            if len(batch) < page_size:
                break
            offset += page_size
        return rows

    async def _load_all_clusters(
        self,
        *,
        contract_type: str | None = None,
        page_size: int = 1000,
    ) -> list[PropertyCluster]:
        """Paginate through db.list_clusters without silently truncating."""
        assert self.db is not None
        rows: list[PropertyCluster] = []
        offset = 0
        while True:
            batch = await self.db.list_clusters(
                contract_type=contract_type,
                include_listings=False,
                limit=page_size,
                offset=offset,
            )
            if not batch:
                break
            rows.extend(batch)
            if len(batch) < page_size:
                break
            offset += page_size
        return rows

    async def ingest_listings(
        self,
        listings: Sequence[Listing],
        *,
        run_red_flags: bool = True,
    ) -> list[PropertyCluster]:
        """Ingest listings into SQLite, log change snapshots, detect relistings, and cluster."""
        if self.db is None:
            raise RuntimeError("DeduplicationEngine requires a Database instance for ingest_listings")
        if not listings:
            return []

        db = self.db
        newly_created_ids: set[int] = set()
        contract_types_seen: set[str] = set()
        ingested_listing_ids: set[int] = set()
        listing_red_flags: dict[int, list[RedFlag]] = {}
        forced_changed_cids: set[str] = set()
        prior_affected_cids: set[str] = set()
        ctype_changed_listing_ids: set[int] = set()

        # Step 1: Upsert each listing & record snapshots on creation or change
        for raw_listing in listings:
            listing, street_norm, civic_norm = self._normalize_listing_in_place(raw_listing)
            contract_types_seen.add(listing.contract_type)

            existing_row = await db.get_listing_by_portal_id(
                listing.portal, listing.portal_listing_id
            )
            if existing_row is not None:
                eff_title = (
                    listing.title
                    if listing.title != ""
                    else str(existing_row.get("title") or "")
                )
                eff_description = (
                    listing.description
                    if listing.description != ""
                    else str(existing_row.get("description") or "")
                )
                raw_ex_floor = existing_row.get("floor_num")
                eff_floor_num = (
                    listing.floor_num
                    if listing.floor_num is not None
                    else (float(raw_ex_floor) if raw_ex_floor is not None else None)
                )
                eff_has_elevator = (
                    listing.has_elevator
                    if listing.has_elevator is not None
                    else _row_to_opt_bool(existing_row.get("has_elevator"))
                )
                raw_ex_heating = existing_row.get("heating_type")
                eff_heating_type = (
                    listing.heating_type
                    if listing.heating_type is not None
                    else (str(raw_ex_heating) if raw_ex_heating is not None else None)
                )
            else:
                eff_title = listing.title
                eff_description = listing.description
                eff_floor_num = listing.floor_num
                eff_has_elevator = listing.has_elevator
                eff_heating_type = listing.heating_type
            eff_contract_type = listing.contract_type

            chash = _content_hash_text(eff_title, eff_description)
            rflags = (
                detect_red_flags(
                    title=eff_title,
                    description=eff_description,
                    floor_num=eff_floor_num,
                    has_elevator=eff_has_elevator,
                    heating_type=eff_heating_type,
                    contract_type=eff_contract_type,
                )
                if run_red_flags
                else None
            )

            lid = await db.upsert_listing(
                listing,
                street_norm=street_norm,
                civic_norm=civic_norm,
                red_flags=rflags,
            )
            ingested_listing_ids.add(lid)
            if rflags is not None:
                listing_red_flags[lid] = rflags

            if existing_row is None:
                newly_created_ids.add(lid)
                await db.add_listing_snapshot(
                    listing_id=lid,
                    price_eur=listing.price_eur,
                    prev_price_eur=None,
                    condo_fees_monthly=listing.condo_fees_monthly,
                    status=listing.status,
                    content_hash=chash,
                )
            else:
                prev_cid = existing_row.get("cluster_id")
                prev_status = existing_row.get("status")
                prev_ctype = existing_row.get("contract_type")
                if prev_ctype and prev_ctype != listing.contract_type:
                    contract_types_seen.add(str(prev_ctype))
                    ctype_changed_listing_ids.add(lid)
                    if prev_cid:
                        forced_changed_cids.add(str(prev_cid))
                        prior_affected_cids.add(str(prev_cid))
                if prev_status != listing.status and prev_cid:
                    forced_changed_cids.add(str(prev_cid))
                    prior_affected_cids.add(str(prev_cid))

                snapshots = await db.get_listing_snapshots(lid)
                last_hash = snapshots[-1]["content_hash"] if snapshots else None
                changed = (
                    (listing.price_eur is not None and listing.price_eur != existing_row["price_eur"])
                    or (
                        listing.condo_fees_monthly is not None
                        and listing.condo_fees_monthly != existing_row["condo_fees_monthly"]
                    )
                    or (listing.status != existing_row["status"])
                    or (last_hash is not None and chash != last_hash)
                )
                if changed:
                    await db.add_listing_snapshot(
                        listing_id=lid,
                        price_eur=listing.price_eur,
                        prev_price_eur=existing_row["price_eur"],
                        condo_fees_monthly=listing.condo_fees_monthly,
                        status=listing.status,
                        content_hash=chash,
                    )

        # Step 2: Relisting detection for newly created active listings vs removed listings
        relisting_links: dict[int, tuple[str, dict[str, Any], int, PairScore]] = {}
        claimed_old_ids: set[int] = set()
        now_utc = datetime.now(UTC)

        for ctype in sorted(contract_types_seen):
            removed_listings = await self._load_all_listings(
                statuses=("removed", "expired"), contract_type=ctype
            )
            if not removed_listings:
                continue
            old_row_ts_cache: dict[int, datetime | None] = {}
            for new_lid in sorted(newly_created_ids):
                new_l = await db.get_listing(new_lid)
                if new_l is None or new_l.status != "active" or new_l.contract_type != ctype:
                    continue
                best_match: tuple[float, Listing, PairScore, float] | None = None
                for old_l in removed_listings:
                    if (
                        old_l.listing_id is None
                        or old_l.listing_id == new_lid
                        or old_l.listing_id in claimed_old_ids
                    ):
                        continue
                    if not self.passes_blocking(new_l, old_l):
                        continue
                    if old_l.listing_id not in old_row_ts_cache:
                        old_row = await db.get_listing_by_portal_id(
                            old_l.portal, old_l.portal_listing_id
                        )
                        old_row_ts_cache[old_l.listing_id] = _parse_iso_utc(
                            (old_row or {}).get("removed_at") or (old_row or {}).get("last_seen_at")
                        )
                    ref_dt = old_row_ts_cache[old_l.listing_id]
                    gap_days = (
                        max(0.0, (now_utc - ref_dt).total_seconds() / 86400.0)
                        if ref_dt is not None
                        else 0.0
                    )
                    if gap_days > RELISTING_WINDOW_DAYS:
                        continue
                    ps = self.score_pair(new_l, old_l)
                    if (
                        ps.score >= RELISTING_THRESHOLD
                        and ps.available_weight >= MIN_AVAILABLE_WEIGHT_AUTO_MERGE
                        and not ps.vetoes_applied
                        and (best_match is None or ps.score > best_match[0])
                    ):
                        best_match = (ps.score, old_l, ps, gap_days)

                if best_match is not None:
                    score_val, old_l, ps, gap_days = best_match
                    old_id = int(old_l.listing_id)  # type: ignore[arg-type]
                    claimed_old_ids.add(old_id)
                    target_cid = old_l.cluster_id or f"clu_{uuid.uuid4().hex[:12]}"
                    event = {
                        "old_listing_id": old_id,
                        "new_listing_id": new_lid,
                        "old_portal": old_l.portal,
                        "new_portal": new_l.portal,
                        "old_portal_listing_id": old_l.portal_listing_id,
                        "new_portal_listing_id": new_l.portal_listing_id,
                        "old_price_eur": old_l.price_eur,
                        "new_price_eur": new_l.price_eur,
                        "gap_days": round(gap_days, 2),
                        "confidence": score_val,
                        "detected_at": now_utc.isoformat(),
                    }
                    relisting_links[new_lid] = (target_cid, event, old_id, ps)

        # Step 3: Cluster active listings per contract_type respecting user overrides
        affected_cluster_ids: list[str] = []
        rebuilt_active_cids: set[str] = set()
        all_user_overrides = await db.list_user_match_overrides()

        for ctype in sorted(contract_types_seen):
            active_listings = await self._load_all_listings(status="active", contract_type=ctype)
            if not active_listings:
                continue

            # Snapshot prior cluster membership so untouched clusters can be skipped cleanly
            prev_members_by_cid: dict[str, set[int]] = {}
            for item in active_listings:
                if (
                    item.cluster_id
                    and item.listing_id is not None
                    and item.listing_id not in ctype_changed_listing_ids
                ):
                    prev_members_by_cid.setdefault(item.cluster_id, set()).add(item.listing_id)

            # Collect user overrides for candidate pairs via single O(1) DB read
            user_splits: set[tuple[int, int]] = set()
            user_confirmed: set[tuple[int, int]] = set()
            ids_present = {x.listing_id for x in active_listings if x.listing_id is not None}
            for ov in all_user_overrides:
                id1, id2 = int(ov["listing_id_a"]), int(ov["listing_id_b"])
                if id1 not in ids_present or id2 not in ids_present:
                    continue
                pair_key = (id1, id2) if id1 < id2 else (id2, id1)
                if ov["match_type"] == "user_split":
                    user_splits.add(pair_key)
                elif ov["match_type"] == "user_confirmed":
                    user_confirmed.add(pair_key)

            grouped, recorded_pairs = self.cluster_in_memory(
                active_listings,
                user_splits=user_splits,
                user_confirmed=user_confirmed,
            )

            # Track which cluster_ids are actively owned by existing members of each group
            cid_owner_groups: dict[str, set[int]] = {}
            for g_idx, grp in enumerate(grouped):
                for item in grp:
                    if item.cluster_id and item.listing_id not in ctype_changed_listing_ids:
                        cid_owner_groups.setdefault(item.cluster_id, set()).add(g_idx)

            # Pass 1: Assign surviving cluster_id for EVERY group before computing absorptions
            used_cluster_ids: set[str] = set()
            group_cluster_ids: list[str] = []
            group_candidate_cids: list[list[str]] = []

            for g_idx, grp in enumerate(grouped):
                # Prefer relisting target_cid ONLY when NOT actively owned by another group
                candidate_cids: list[str] = []
                for item in grp:
                    if item.listing_id in relisting_links:
                        tcid = relisting_links[item.listing_id][0]
                        owned_by_other = bool(cid_owner_groups.get(tcid, set()) - {g_idx})
                        if not owned_by_other and tcid not in candidate_cids:
                            candidate_cids.append(tcid)
                for item in grp:
                    if (
                        item.cluster_id
                        and item.listing_id not in ctype_changed_listing_ids
                        and item.cluster_id not in candidate_cids
                    ):
                        candidate_cids.append(item.cluster_id)

                chosen_cid: str | None = None
                for cid in candidate_cids:
                    if cid not in used_cluster_ids:
                        chosen_cid = cid
                        break
                if chosen_cid is None:
                    chosen_cid = f"clu_{uuid.uuid4().hex[:12]}"

                used_cluster_ids.add(chosen_cid)
                group_cluster_ids.append(chosen_cid)
                group_candidate_cids.append(candidate_cids)

            rebuilt_active_cids.update(group_cluster_ids)

            # Pass 2: Only non-surviving candidate cluster_ids can be absorbed (prevents split+merge theft!)
            all_surviving_cids = set(group_cluster_ids)
            claimed_absorbed: set[str] = set()
            absorbed_cluster_ids: dict[str, set[str]] = {}
            for chosen_cid, cand_cids in zip(group_cluster_ids, group_candidate_cids, strict=True):
                abs_set = {
                    c
                    for c in cand_cids
                    if c not in all_surviving_cids and c not in claimed_absorbed
                }
                absorbed_cluster_ids[chosen_cid] = abs_set
                claimed_absorbed.update(abs_set)

            listing_to_cid: dict[int, str] = {}
            new_members_by_cid: dict[str, set[int]] = {}
            for cid, grp in zip(group_cluster_ids, grouped, strict=True):
                members: set[int] = set()
                for item in grp:
                    if item.listing_id is not None:
                        listing_to_cid[item.listing_id] = cid
                        members.add(item.listing_id)
                new_members_by_cid[cid] = members

            # Build possible_duplicates map per cluster_id
            possible_dups_by_cid: dict[str, list[dict[str, Any]]] = {cid: [] for cid in group_cluster_ids}
            for la, lb, ps in recorded_pairs:
                if la.listing_id is None or lb.listing_id is None:
                    continue
                cid_a = listing_to_cid.get(la.listing_id)
                cid_b = listing_to_cid.get(lb.listing_id)
                if (
                    cid_a
                    and cid_b
                    and cid_a != cid_b
                    and ps.match_type in ("possible_duplicate", "auto_merged")
                ):
                    entry = {
                        "listing_id_a": min(la.listing_id, lb.listing_id),
                        "listing_id_b": max(la.listing_id, lb.listing_id),
                        "other_cluster_id": cid_b,
                        "confidence": ps.score,
                        "vetoes": ps.vetoes_applied,
                        "signals": ps.signals,
                    }
                    possible_dups_by_cid[cid_a].append(entry)
                    entry_b = dict(entry)
                    entry_b["other_cluster_id"] = cid_a
                    possible_dups_by_cid[cid_b].append(entry_b)

            existing_clusters_by_cid = {
                cl.cluster_id: cl for cl in await self._load_all_clusters(contract_type=ctype)
            }

            # Determine which clusters actually changed (skip rewriting completely untouched clusters)
            changed_cids: set[str] = set()
            for cid, grp in zip(group_cluster_ids, grouped, strict=True):
                existing_cl = existing_clusters_by_cid.get(cid)
                if (
                    cid in forced_changed_cids
                    or existing_cl is None
                    or any(item.listing_id in ingested_listing_ids for item in grp)
                    or any(item.listing_id in relisting_links for item in grp)
                    or bool(absorbed_cluster_ids.get(cid))
                    or prev_members_by_cid.get(cid) != new_members_by_cid.get(cid)
                    or any(item.cluster_id != cid for item in grp)
                    or existing_cl.possible_duplicates != possible_dups_by_cid.get(cid, [])
                ):
                    changed_cids.add(cid)

            # Propagate possible_duplicates invalidations so no dangling other_cluster_id remains
            while True:
                added = False
                referenced_dirty = changed_cids | claimed_absorbed | prior_affected_cids
                for cid in group_cluster_ids:
                    if cid in changed_cids:
                        continue
                    existing_cl = existing_clusters_by_cid.get(cid)
                    persisted_dups = existing_cl.possible_duplicates if existing_cl else []
                    all_dups = (*possible_dups_by_cid.get(cid, []), *persisted_dups)
                    for dup in all_dups:
                        if (
                            dup.get("listing_id_a") in ingested_listing_ids
                            or dup.get("listing_id_b") in ingested_listing_ids
                            or dup.get("other_cluster_id") in referenced_dirty
                        ):
                            changed_cids.add(cid)
                            added = True
                            break
                if not added:
                    break

            # Upsert changed clusters, update listing cluster_ids, and persist cluster_matches
            for cid, grp in zip(group_cluster_ids, grouped, strict=True):
                if cid not in changed_cids:
                    continue
                # Merge existing cluster metadata (earliest_seen_at, initial_min_price, relisting_history)
                existing_cluster = existing_clusters_by_cid.get(cid) or await db.get_cluster(
                    cid, include_listings=False
                )
                relist_hist: list[dict[str, Any]] = (
                    list(existing_cluster.relisting_history) if existing_cluster else []
                )
                earliest_candidates: list[str] = []
                initial_price_candidates: list[tuple[str, float]] = []
                if existing_cluster:
                    if existing_cluster.earliest_seen_at:
                        earliest_candidates.append(existing_cluster.earliest_seen_at)
                    if existing_cluster.initial_min_price is not None:
                        initial_price_candidates.append(
                            (existing_cluster.earliest_seen_at or "9999", existing_cluster.initial_min_price)
                        )

                # Also absorb metadata & removed listings from merged-away clusters
                for old_cid in absorbed_cluster_ids.get(cid, set()):
                    old_cl = await db.get_cluster(old_cid, include_listings=True)
                    if old_cl is not None:
                        if old_cl.earliest_seen_at:
                            earliest_candidates.append(old_cl.earliest_seen_at)
                        if old_cl.initial_min_price is not None:
                            initial_price_candidates.append(
                                (old_cl.earliest_seen_at or "9999", old_cl.initial_min_price)
                            )
                        relist_hist.extend(old_cl.relisting_history)
                        for old_member in old_cl.listings:
                            if old_member.listing_id is not None and old_member.status != "active":
                                await db.update_listing_cluster(old_member.listing_id, cid)

                initial_price_candidates.sort(key=lambda pair: (pair[0], pair[1]))
                baseline_initial_min = (
                    initial_price_candidates[0][1] if initial_price_candidates else None
                )

                # Add any new relisting events deduplicated by (old_listing_id, new_listing_id)
                seen_relist_keys = {
                    (ev.get("old_listing_id"), ev.get("new_listing_id")) for ev in relist_hist
                }
                for item in grp:
                    if item.listing_id in relisting_links:
                        _tcid, ev, _old_id, _ps = relisting_links[item.listing_id]
                        rk = (ev["old_listing_id"], ev["new_listing_id"])
                        if rk not in seen_relist_keys:
                            relist_hist.append(ev)
                            seen_relist_keys.add(rk)

                # Gather first_seen_at / last_seen_at across all active + removed listings in cluster
                last_candidates: list[str] = []
                for item in grp:
                    row = await db.get_listing_by_portal_id(item.portal, item.portal_listing_id)
                    if row:
                        if row.get("first_seen_at"):
                            earliest_candidates.append(str(row["first_seen_at"]))
                        if row.get("last_seen_at"):
                            last_candidates.append(str(row["last_seen_at"]))

                cluster_model = self._build_canonical_cluster(
                    cluster_id=cid,
                    active_listings=grp,
                    relisting_history=relist_hist,
                    possible_duplicates=possible_dups_by_cid.get(cid, []),
                    earliest_seen_at=min(earliest_candidates) if earliest_candidates else None,
                    last_seen_at=max(last_candidates) if last_candidates else None,
                    listing_red_flags=listing_red_flags,
                    initial_min_price=baseline_initial_min,
                )

                # Persist cluster BEFORE matches & listing FK updates
                await db.upsert_cluster(cluster_model)
                for item in grp:
                    if item.listing_id is not None:
                        await db.update_listing_cluster(item.listing_id, cid)

                # Persist relisting match rows, transition old listing to 'relisted', & link to survivor
                for item in grp:
                    if item.listing_id in relisting_links:
                        _tcid, _ev, old_id, ps = relisting_links[item.listing_id]
                        await db.mark_listing_removed(listing_id=old_id, status="relisted")
                        await db.update_listing_cluster(old_id, cid)
                        await db.upsert_cluster_match(
                            cid,
                            old_id,
                            item.listing_id,
                            ps.score,
                            "relisting",
                            {"signals": ps.signals, "vetoes": ps.vetoes_applied},
                        )

                # Migrate matches & clean up absorbed clusters if now empty
                for old_cid in absorbed_cluster_ids.get(cid, set()):
                    old_matches = await db.get_cluster_matches(old_cid)
                    for om in old_matches:
                        mtype = str(om["match_type"])
                        await db.upsert_cluster_match(
                            cid,
                            int(om["listing_id_a"]),
                            int(om["listing_id_b"]),
                            float(om["confidence"]),
                            mtype,
                            om.get("signals") or {},
                            force_user_override=(mtype in ("user_confirmed", "user_split")),
                        )
                    rem = await db.list_listings(cluster_id=old_cid, limit=1)
                    if not rem:
                        await db.migrate_shortlist_item(old_cid, cid)
                        await db.delete_cluster(old_cid)

                if any(item.listing_id in ingested_listing_ids for item in grp) or cid in forced_changed_cids:
                    affected_cluster_ids.append(cid)

            # Persist pairwise matches (auto_merged & possible_duplicate); preserves user overrides!
            for la, lb, ps in recorded_pairs:
                if la.listing_id is None or lb.listing_id is None:
                    continue
                cid_a = listing_to_cid.get(la.listing_id)
                cid_b = listing_to_cid.get(lb.listing_id)
                if not cid_a or (cid_a not in changed_cids and cid_b not in changed_cids):
                    continue
                if cid_a == cid_b:
                    mtype = "auto_merged" if ps.can_auto_merge else "possible_duplicate"
                    await db.upsert_cluster_match(
                        cid_a,
                        la.listing_id,
                        lb.listing_id,
                        ps.score,
                        mtype,
                        {"signals": ps.signals, "vetoes": ps.vetoes_applied},
                    )
                elif cid_b and ps.match_type in ("possible_duplicate", "auto_merged"):
                    await db.upsert_cluster_match(
                        cid_a,
                        la.listing_id,
                        lb.listing_id,
                        ps.score,
                        "possible_duplicate",
                        {"signals": ps.signals, "vetoes": ps.vetoes_applied},
                    )

        # Zero out counts for any previously-affected cluster left with zero active listings
        for prev_cid in sorted(prior_affected_cids):
            if prev_cid in rebuilt_active_cids:
                continue
            cl = await db.get_cluster(prev_cid, include_listings=True)
            if cl is None:
                continue
            active_remaining = [
                x for x in cl.listings if x.status == "active" and x.contract_type == cl.contract_type
            ]
            if not active_remaining:
                cl.active_listing_cnt = 0
                cl.agency_cnt = 0
                cl.portal_cnt = 0
                cl.possible_duplicates = []
                await db.upsert_cluster(cl)
                affected_cluster_ids.append(prev_cid)

        # Return fresh canonical clusters from DB (hydrated with listings & red flags)
        results: list[PropertyCluster] = []
        for cid in dict.fromkeys(affected_cluster_ids):
            hydrated = await db.get_cluster(cid, include_listings=True)
            if hydrated is not None:
                # Attach deduplicated red flags across active listings (highest severity wins)
                collected_rfs: list[RedFlag] = []
                for item in hydrated.listings:
                    if item.status != "active":
                        continue
                    rfs = listing_red_flags.get(item.listing_id or -1)
                    if rfs is None:
                        if item.red_flags:
                            rfs = item.red_flags
                        elif run_red_flags:
                            rfs = detect_red_flags(
                                title=item.title,
                                description=item.description,
                                floor_num=item.floor_num,
                                has_elevator=item.has_elevator,
                                heating_type=item.heating_type,
                                contract_type=item.contract_type,
                            )
                    if rfs:
                        collected_rfs.extend(rfs)
                hydrated.red_flags = merge_red_flags(collected_rfs)
                results.append(hydrated)
        return results

    async def mark_listing_removed(
        self,
        *,
        listing_id: int | None = None,
        portal: str | None = None,
        portal_listing_id: str | None = None,
        status: str = "removed",
    ) -> bool:
        """Mark a listing as removed/expired and update its parent cluster statistics."""
        if self.db is None:
            raise RuntimeError("DeduplicationEngine requires a Database instance")
        db = self.db

        portal_norm = portal.strip().lower() if portal is not None else None
        pid_norm = portal_listing_id.strip() if portal_listing_id is not None else None

        target_cluster_id: str | None = None
        resolved_listing_id: int | None = listing_id
        target_contract_type: str | None = None
        if listing_id is not None:
            existing = await db.get_listing(listing_id)
            if existing is not None:
                target_cluster_id = existing.cluster_id
                target_contract_type = existing.contract_type
        elif portal_norm and pid_norm:
            row = await db.get_listing_by_portal_id(portal_norm, pid_norm)
            if row:
                target_cluster_id = row["cluster_id"]
                resolved_listing_id = int(row["listing_id"])
                target_contract_type = str(row["contract_type"]) if row.get("contract_type") else None

        ok = await db.mark_listing_removed(
            listing_id=listing_id,
            portal=portal_norm,
            portal_listing_id=pid_norm,
            status=status,
        )
        if not ok:
            return False

        cluster_emptied = False
        if target_cluster_id:
            cl = await db.get_cluster(target_cluster_id, include_listings=True)
            if cl is not None:
                if target_contract_type is None:
                    target_contract_type = cl.contract_type
                active = [x for x in cl.listings if x.status == "active"]
                if active:
                    remaining_dups = [
                        dup
                        for dup in cl.possible_duplicates
                        if resolved_listing_id is None
                        or (
                            dup.get("listing_id_a") != resolved_listing_id
                            and dup.get("listing_id_b") != resolved_listing_id
                        )
                    ]
                    rebuilt = self._build_canonical_cluster(
                        cluster_id=target_cluster_id,
                        active_listings=active,
                        relisting_history=cl.relisting_history,
                        possible_duplicates=remaining_dups,
                        earliest_seen_at=cl.earliest_seen_at,
                        last_seen_at=cl.last_seen_at,
                        listing_red_flags={},
                        initial_min_price=cl.initial_min_price,
                    )
                    await db.upsert_cluster(rebuilt)
                else:
                    cluster_emptied = True
                    cl.active_listing_cnt = 0
                    cl.agency_cnt = 0
                    cl.portal_cnt = 0
                    cl.possible_duplicates = []
                    await db.upsert_cluster(cl)

        # Prune stale possible_duplicates entries referencing the removed listing or emptied cluster from peer clusters
        if resolved_listing_id is not None or (cluster_emptied and target_cluster_id):
            peer_clusters = await self._load_all_clusters(contract_type=target_contract_type)
            for peer in peer_clusters:
                if peer.cluster_id == target_cluster_id or not peer.possible_duplicates:
                    continue
                filtered_dups = [
                    dup
                    for dup in peer.possible_duplicates
                    if not (
                        (
                            resolved_listing_id is not None
                            and (
                                dup.get("listing_id_a") == resolved_listing_id
                                or dup.get("listing_id_b") == resolved_listing_id
                            )
                        )
                        or (
                            cluster_emptied
                            and target_cluster_id is not None
                            and dup.get("other_cluster_id") == target_cluster_id
                        )
                    )
                ]
                if len(filtered_dups) != len(peer.possible_duplicates):
                    peer.possible_duplicates = filtered_dups
                    await db.upsert_cluster(peer)
        return True

    async def set_user_match_override(
        self,
        listing_id_1: int,
        listing_id_2: int,
        match_type: Literal["user_confirmed", "user_split"],
    ) -> None:
        """Persist a user-confirmed merge or user-split override preserved across future ingests."""
        if self.db is None:
            raise RuntimeError("DeduplicationEngine requires a Database instance")
        db = self.db
        l1 = await db.get_listing(listing_id_1)
        l2 = await db.get_listing(listing_id_2)
        if l1 is None or l2 is None:
            raise ValueError("Both listings must exist in the database")
        cid = l1.cluster_id or l2.cluster_id
        if cid is None:
            raise ValueError("Listings must belong to a cluster before setting a match override")
        ps = self.score_pair(l1, l2)
        await db.upsert_cluster_match(
            cid,
            listing_id_1,
            listing_id_2,
            ps.score,
            match_type,
            {"signals": ps.signals, "vetoes": ps.vetoes_applied, "override": match_type},
            force_user_override=True,
        )

    def _build_canonical_cluster(
        self,
        *,
        cluster_id: str,
        active_listings: Sequence[Listing],
        relisting_history: list[dict[str, Any]],
        possible_duplicates: list[dict[str, Any]],
        earliest_seen_at: str | None,
        last_seen_at: str | None,
        listing_red_flags: dict[int, list[RedFlag]],
        initial_min_price: float | None = None,
    ) -> PropertyCluster:
        # Pick best geo/address representative
        geo_rep = max(
            active_listings,
            key=lambda x: (
                _PRECISION_RANK.get(x.coord_precision, 0),
                1 if (x.lat is not None and x.lon is not None) else 0,
                1 if x.address_raw else 0,
            ),
        )
        addr_rep = max(
            active_listings,
            key=lambda x: (
                1 if _listing_street_civic(x)[1] else 0,
                1 if _listing_street_civic(x)[0] else 0,
                len(x.address_raw or ""),
            ),
        )
        street_norm, civic_norm = _listing_street_civic(addr_rep)
        title_rep = max(active_listings, key=lambda x: len(x.title or ""))

        prices = [x.price_eur for x in active_listings if x.price_eur is not None and x.price_eur > 0]
        min_price = min(prices) if prices else None
        max_price = max(prices) if prices else None
        spread_eur = (max_price - min_price) if (min_price is not None and max_price is not None) else 0.0
        spread_pct = (spread_eur / min_price * 100.0) if (min_price and spread_eur > 0) else 0.0

        sqms = [x.sqm for x in active_listings if x.sqm is not None and x.sqm > 0]
        rooms_list = [x.rooms for x in active_listings if x.rooms is not None]
        baths_list = [x.bathrooms for x in active_listings if x.bathrooms is not None]
        floors = [f for x in active_listings if (f := _listing_floor_num(x)) is not None]
        condos = [x.condo_fees_monthly for x in active_listings if x.condo_fees_monthly is not None]

        # Agency count (distinct normalized agencies; private sellers counted distinctly as private)
        agencies: set[str] = set()
        for x in active_listings:
            ag = normalize_agency_name(x.agency_name)
            if ag:
                agencies.add(ag)
            elif x.is_private_seller:
                agencies.add("__private__")
        agency_cnt = len(agencies) if agencies else (1 if active_listings else 0)
        portal_cnt = len({x.portal for x in active_listings})

        has_elevator = next((x.has_elevator for x in active_listings if x.has_elevator is not None), None)
        ape_class = next(
            (ape for x in active_listings if (ape := normalize_ape_class(x.ape_class)) is not None),
            None,
        )
        heating_type = next((x.heating_type for x in active_listings if x.heating_type), None)
        comune = next((x.comune for x in active_listings if x.comune), "")
        provincia = next((x.provincia for x in active_listings if x.provincia), None)
        quartiere = next((x.quartiere for x in active_listings if x.quartiere), None)
        cap = next((x.cap for x in active_listings if x.cap), None)

        merged_rfs = merge_red_flags(
            rf
            for x in active_listings
            for rf in (
                listing_red_flags[x.listing_id]
                if (x.listing_id is not None and x.listing_id in listing_red_flags)
                else x.red_flags
            )
        )

        return PropertyCluster(
            cluster_id=cluster_id,
            contract_type=active_listings[0].contract_type,
            property_type=active_listings[0].property_type,
            canonical_title=title_rep.title,
            comune=comune,
            provincia=provincia,
            quartiere=quartiere,
            cap=cap,
            canonical_address=addr_rep.address_raw,
            street_norm=street_norm,
            civic_norm=civic_norm,
            lat=geo_rep.lat,
            lon=geo_rep.lon,
            coord_precision=geo_rep.coord_precision,
            sqm=round(statistics.median(sqms), 1) if sqms else None,
            rooms=round(statistics.median(rooms_list)) if rooms_list else None,
            bathrooms=round(statistics.median(baths_list)) if baths_list else None,
            floor_num=floors[0] if floors else None,
            is_top_floor=any(x.is_top_floor for x in active_listings),
            has_elevator=has_elevator,
            ape_class=ape_class,
            heating_type=heating_type,
            condo_fees_monthly=round(statistics.median(condos), 2) if condos else None,
            min_price_eur=min_price,
            max_price_eur=max_price,
            initial_min_price=initial_min_price if initial_min_price is not None else min_price,
            price_spread_eur=round(spread_eur, 2),
            price_spread_pct=round(spread_pct, 2),
            active_listing_cnt=len(active_listings),
            agency_cnt=agency_cnt,
            portal_cnt=portal_cnt,
            relisting_cnt=len(relisting_history),
            earliest_seen_at=earliest_seen_at,
            last_seen_at=last_seen_at,
            relisting_history=relisting_history,
            possible_duplicates=possible_duplicates,
            red_flags=merged_rfs,
        )
