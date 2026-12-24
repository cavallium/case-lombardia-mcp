"""Buyer profile CRUD, deterministic 0-100 composite cluster scoring & Italian shortlist manager."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import UTC, datetime
from typing import Any

from case_lombardia_mcp.db import Database
from case_lombardia_mcp.intelligence.normalizer import normalize_ape_class
from case_lombardia_mcp.models import (
    BuyerProfile,
    ClusterScore,
    ContractType,
    EvaluationContext,
    PropertyCluster,
    RedFlag,
    ShortlistItem,
    ShortlistStatus,
    merge_red_flags,
)
from case_lombardia_mcp.shared_utils import ENERGY_CLASS_ORDER, validate_non_negative_float

DEFAULT_SOFT_WEIGHTS: dict[str, float] = {
    "price_vs_omi": 22.0,
    "quietness": 18.0,
    "walkability": 16.0,
    "commute": 14.0,
    "ape_epbd": 10.0,
    "hazards": 8.0,
    "red_flags": 7.0,
    "building_features": 5.0,
}

DEFAULT_HARD_RULES_SALE: dict[str, Any] = {
    "max_price_eur": None,
    "min_sqm": None,
    "min_rooms": None,
    "max_condo_fees_monthly": None,
    "min_ape_class": None,
    "forbid_ground_or_basement": False,
    "require_elevator_above_floor": 2,
    "forbid_nuda_proprieta": True,
    "forbid_auction": True,
    "forbid_non_residential": True,
    "forbid_occupied": True,
    "forbid_abuso_agibilita": True,
    "forbid_diritto_superficie": False,
    "max_hydro_risk": "high",
    "max_commute_min": None,
    "max_dti_pct": None,
    "forbid_red_flags": [],
}

DEFAULT_HARD_RULES_RENT: dict[str, Any] = {
    "max_price_eur": None,
    "min_sqm": None,
    "min_rooms": None,
    "max_condo_fees_monthly": None,
    "min_ape_class": None,
    "forbid_ground_or_basement": False,
    "require_elevator_above_floor": 2,
    "forbid_nuda_proprieta": True,
    "forbid_auction": True,
    "forbid_non_residential": True,
    "forbid_occupied": False,
    "forbid_abuso_agibilita": False,
    "forbid_diritto_superficie": False,
    "max_hydro_risk": "high",
    "max_commute_min": None,
    "max_dti_pct": None,
    "forbid_red_flags": [],
}

DEFAULT_ITALIAN_VISIT_CHECKLIST: dict[str, dict[str, Any]] = {
    "verbali_assemblea_2_anni": {
        "label": "Verbali assemblea condominiale ultimi 2 anni (lavori straordinari / morosità)",
        "checked": False,
        "note": "",
    },
    "ape_valido": {
        "label": "APE valido con codice identificativo CENED Lombardia",
        "checked": False,
        "note": "",
    },
    "visura_conformita_catastale_urbanistica": {
        "label": "Visura/planimetria catastale e conformità urbanistica + agibilità",
        "checked": False,
        "note": "",
    },
    "certificazioni_impianti": {
        "label": "Certificazioni impianti elettrico e gas/termico (DiCo/DiRi) + libretto CURIT",
        "checked": False,
        "note": "",
    },
    "spese_condominiali_termovalvole": {
        "label": "Consuntivo/preventivo spese condominiali, millesimi e termovalvole",
        "checked": False,
        "note": "",
    },
    "provenienza_ipoteche": {
        "label": "Atto di provenienza (attenzione a donazioni) e assenza ipoteche/pignoramenti",
        "checked": False,
        "note": "",
    },
}

_MAX_APE_IDX = max(ENERGY_CLASS_ORDER.values())
_APE_RANK: dict[str, int] = {
    cls: (_MAX_APE_IDX - idx + 1) for cls, idx in ENERGY_CLASS_ORDER.items()
}

_APE_SCORE: dict[str, float] = {
    "A4": 100.0,
    "A3": 96.0,
    "A2": 92.0,
    "A1": 88.0,
    "B": 80.0,
    "C": 68.0,
    "D": 52.0,
    "E": 38.0,
    "F": 22.0,
    "G": 10.0,
}

_HYDRO_RANK: dict[str, int] = {"low": 1, "moderate": 2, "high": 3, "very_high": 4}
_HYDRO_SCORE: dict[str, float] = {"low": 100.0, "moderate": 70.0, "high": 35.0, "very_high": 5.0}

_FLAG_RULE_MAP: tuple[tuple[str, str], ...] = (
    ("forbid_nuda_proprieta", "NUDA_PROPRIETA"),
    ("forbid_auction", "ASTA_GIUDIZIARIA"),
    ("forbid_non_residential", "NON_RESIDENTIAL_CAT"),
    ("forbid_occupied", "OCCUPATO_A_REDDITO"),
    ("forbid_abuso_agibilita", "ABUSO_AGIBILITA"),
    ("forbid_diritto_superficie", "DIRITTO_SUPERFICIE"),
)


def default_visit_checklist() -> dict[str, dict[str, Any]]:
    """Return a fresh copy of the standard Italian due-diligence property visit checklist."""
    return deepcopy(DEFAULT_ITALIAN_VISIT_CHECKLIST)


def build_default_profile(
    *,
    profile_id: str | None = None,
    name: str | None = None,
    contract_type: ContractType = "sale",
    is_default: bool = True,
) -> BuyerProfile:
    """Create a sensible default picky-buyer profile for Lombardia sale or rent searches."""
    pid = profile_id or f"default-picky-{contract_type}"
    pname = name or (
        "Picky Lombardia Buyer (Acquisto)"
        if contract_type == "sale"
        else "Picky Lombardia Renter (Affitto)"
    )
    hard_rules = deepcopy(
        DEFAULT_HARD_RULES_SALE if contract_type == "sale" else DEFAULT_HARD_RULES_RENT
    )
    return BuyerProfile(
        profile_id=pid,
        name=pname,
        contract_type=contract_type,
        is_default=is_default,
        hard_rules=hard_rules,
        soft_weights=dict(DEFAULT_SOFT_WEIGHTS),
        commute_pois=[],
        financial_ctx={"prima_casa": True, "max_dti_pct": 33.0},
    )


_ZONA_PREFIX_RE = re.compile(r"^ZONA\s+", re.IGNORECASE)


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    if isinstance(val, bool) or not math.isfinite(val):
        return lo
    return max(lo, min(hi, val))


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def validate_soft_weights(weights: Mapping[str, Any]) -> dict[str, float]:
    """Validate that every soft weight is a finite non-negative non-bool float."""
    return {
        dim: validate_non_negative_float(f"soft_weights[{dim!r}]", raw_w)
        for dim, raw_w in weights.items()
    }


def _parse_checklist_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return False
    if isinstance(val, (int, float)):
        return bool(val) if math.isfinite(val) else False
    if isinstance(val, str):
        low = val.strip().lower()
        if low in {"1", "true", "yes", "si", "sì", "y", "on"}:
            return True
        if low in {"0", "false", "no", "n", "off", "", "none", "null"}:
            return False
        return False
    return bool(val)


def _score_price_vs_omi(fair_price_ratio: float) -> float:
    if fair_price_ratio <= 0.85:
        return 100.0
    if fair_price_ratio <= 1.00:
        return 100.0 - ((fair_price_ratio - 0.85) / 0.15) * 18.0
    if fair_price_ratio <= 1.15:
        return 82.0 - ((fair_price_ratio - 1.00) / 0.15) * 22.0
    if fair_price_ratio <= 1.35:
        return 60.0 - ((fair_price_ratio - 1.15) / 0.20) * 35.0
    if fair_price_ratio <= 1.50:
        return 25.0 - ((fair_price_ratio - 1.35) / 0.15) * 25.0
    return 0.0


def _score_commute_leg(duration_min: float, max_min: float) -> float:
    target = max(5.0, max_min)
    if duration_min <= 0.5 * target:
        return 100.0
    if duration_min <= target:
        return 100.0 - ((duration_min - 0.5 * target) / (0.5 * target)) * 35.0
    if duration_min <= 1.5 * target:
        return 65.0 - ((duration_min - target) / (0.5 * target)) * 45.0
    return _clamp(20.0 - (duration_min - 1.5 * target) * 2.0)


def _score_seismic_zone(zona_sismica: str | None) -> float | None:
    if not zona_sismica:
        return None
    z = _ZONA_PREFIX_RE.sub("", zona_sismica.strip()).upper()
    if z.startswith("4"):
        return 100.0
    if z.startswith("3"):
        return 85.0
    if z.startswith("2"):
        return 60.0
    if z.startswith("1"):
        return 25.0
    return None


class BuyerIntelligenceService:
    """Manages BuyerProfiles, on-demand 0-100 deterministic scoring, and Italian shortlists."""

    def __init__(self, db: Database) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # BuyerProfile CRUD
    # ------------------------------------------------------------------

    async def save_profile(self, profile: BuyerProfile) -> BuyerProfile:
        if profile.soft_weights:
            validate_soft_weights(profile.soft_weights)
        return await self.db.upsert_buyer_profile(profile)

    async def get_profile(self, profile_id: str) -> BuyerProfile | None:
        return await self.db.get_buyer_profile(profile_id)

    async def get_default_profile(self, contract_type: ContractType = "sale") -> BuyerProfile:
        existing = await self.db.get_default_buyer_profile(contract_type=contract_type)
        if existing is not None:
            return existing
        return build_default_profile(contract_type=contract_type, is_default=True)

    async def list_profiles(self) -> list[BuyerProfile]:
        return await self.db.list_buyer_profiles()

    async def delete_profile(self, profile_id: str) -> bool:
        return await self.db.delete_buyer_profile(profile_id)

    # ------------------------------------------------------------------
    # Deterministic On-Demand 0-100 Composite Evaluator
    # ------------------------------------------------------------------

    def evaluate_cluster(
        self,
        cluster: PropertyCluster,
        profile: BuyerProfile,
        eval_ctx: EvaluationContext | None = None,
    ) -> ClusterScore:
        """Evaluate a PropertyCluster against a BuyerProfile and optional EvaluationContext."""
        ctx = eval_ctx or EvaluationContext()
        rules = profile.hard_rules or {}
        failed_rules: list[str] = []

        # Validate soft_weights upfront so non-finite / negative weights never corrupt scoring
        weights = (
            validate_soft_weights(profile.soft_weights)
            if profile.soft_weights
            else dict(DEFAULT_SOFT_WEIGHTS)
        )

        # Collect deduplicated red flags from cluster + active member listings + evaluation context
        collected_flags: list[RedFlag] = list(cluster.red_flags)
        for item in cluster.listings:
            if item.status == "active":
                collected_flags.extend(item.red_flags)
        if ctx.red_flag_report is not None:
            collected_flags.extend(ctx.red_flag_report.red_flags)
        all_flags = merge_red_flags(collected_flags)

        # Determine effective APE class
        eff_ape = normalize_ape_class(
            ctx.ape_report.ape_class
            if (ctx.ape_report is not None and ctx.ape_report.ape_class)
            else cluster.ape_class
        )

        # ---- 1. Hard Dealbreakers ----
        max_price = rules.get("max_price_eur")
        if (
            max_price is not None
            and cluster.min_price_eur is not None
            and cluster.min_price_eur > float(max_price)
        ):
            failed_rules.append(
                f"max_price_eur: asking €{cluster.min_price_eur:,.0f} exceeds cap €{float(max_price):,.0f}"
            )

        min_sqm = rules.get("min_sqm")
        if min_sqm is not None and cluster.sqm is not None and cluster.sqm < float(min_sqm):
            failed_rules.append(f"min_sqm: {cluster.sqm:g} m² below minimum {float(min_sqm):g} m²")

        min_rooms = rules.get("min_rooms")
        if min_rooms is not None and cluster.rooms is not None and cluster.rooms < int(min_rooms):
            failed_rules.append(f"min_rooms: {cluster.rooms} below minimum {int(min_rooms)}")

        max_condo = rules.get("max_condo_fees_monthly")
        if (
            max_condo is not None
            and cluster.condo_fees_monthly is not None
            and cluster.condo_fees_monthly > float(max_condo)
        ):
            failed_rules.append(
                f"max_condo_fees_monthly: €{cluster.condo_fees_monthly:,.0f}/mo exceeds €{float(max_condo):,.0f}/mo"
            )

        min_ape = normalize_ape_class(rules.get("min_ape_class"))
        if (
            min_ape is not None
            and eff_ape is not None
            and _APE_RANK.get(eff_ape, 0) < _APE_RANK.get(min_ape, 0)
        ):
            failed_rules.append(f"min_ape_class: APE {eff_ape} worse than required {min_ape}")

        if rules.get("forbid_ground_or_basement") and cluster.floor_num is not None and cluster.floor_num <= 0.0:
            failed_rules.append(
                f"forbid_ground_or_basement: floor_num={cluster.floor_num:g} is ground or basement"
            )

        elev_above = rules.get("require_elevator_above_floor")
        if elev_above is not None:
            req_floor = float(elev_above)
            no_elev_flag = next(
                (rf for rf in all_flags if rf.code == "NO_ELEVATOR_HIGH_FLOOR"),
                None,
            )
            if (
                cluster.floor_num is not None
                and cluster.floor_num > req_floor
                and (
                    cluster.has_elevator is False
                    or (cluster.has_elevator is not True and no_elev_flag is not None)
                )
            ):
                failed_rules.append(
                    f"require_elevator_above_floor: floor {cluster.floor_num:g} without elevator (limit > {elev_above})"
                )
            elif (
                cluster.floor_num is None
                and cluster.has_elevator is not True
                and no_elev_flag is not None
                and no_elev_flag.severity == "HIGH"
            ):
                failed_rules.append(
                    f"require_elevator_above_floor: high-floor listing without elevator "
                    f"({no_elev_flag.matched_phrase}, limit > {elev_above})"
                )

        # Red-flag hard dealbreakers
        forbidden_codes: set[str] = {str(c).upper() for c in rules.get("forbid_red_flags") or []}
        for rule_key, flag_code in _FLAG_RULE_MAP:
            if rules.get(rule_key):
                forbidden_codes.add(flag_code)
        for rf in all_flags:
            if rf.code in forbidden_codes:
                failed_rules.append(f"forbidden_red_flag:{rf.code} ({rf.matched_phrase})")

        # Hydro hazard dealbreaker
        max_hydro = rules.get("max_hydro_risk")
        max_hydro_norm = str(max_hydro).strip().lower() if max_hydro is not None else ""
        if (
            max_hydro_norm
            and ctx.hydro_hazard is not None
            and ctx.hydro_hazard.risk_tier in _HYDRO_RANK
            and max_hydro_norm in _HYDRO_RANK
            and _HYDRO_RANK[ctx.hydro_hazard.risk_tier] > _HYDRO_RANK[max_hydro_norm]
        ):
            failed_rules.append(
                f"max_hydro_risk: tier '{ctx.hydro_hazard.risk_tier}' exceeds allowed '{max_hydro_norm}'"
            )

        # Commute dealbreakers (global or per-POI max_min)
        poi_max_map = {
            str(p.get("name", "")).strip().lower(): float(p["max_min"])
            for p in (profile.commute_pois or [])
            if p.get("name") and p.get("max_min") is not None
        }
        global_max_commute = rules.get("max_commute_min")
        if ctx.commute_results is not None:
            for leg in ctx.commute_results.legs:
                if leg.status != "ok" or leg.duration_min is None:
                    continue
                poi_limit = poi_max_map.get(leg.destination_name.strip().lower())
                limit = poi_limit if poi_limit is not None else (
                    float(global_max_commute) if global_max_commute is not None else None
                )
                if limit is not None and leg.duration_min > limit:
                    failed_rules.append(
                        f"max_commute_min:{leg.destination_name} ({leg.duration_min:.1f}m > {limit:.1f}m)"
                    )

        # Financial DTI dealbreaker (falls back to financial_ctx.max_dti_pct when hard_rules omits it)
        max_dti = rules.get("max_dti_pct")
        if max_dti is None and profile.financial_ctx:
            max_dti = profile.financial_ctx.get("max_dti_pct")
        if max_dti is not None and ctx.tco_summary is not None and ctx.tco_summary.stress_tests:
            base_dti = ctx.tco_summary.stress_tests[0].get("dti_pct")
            if base_dti is not None and float(base_dti) > float(max_dti):
                failed_rules.append(
                    f"max_dti_pct: base mortgage DTI {base_dti:.1f}% exceeds {float(max_dti):.1f}%"
                )

        passed_hard = len(failed_rules) == 0

        # ---- 2. Soft Subscores (0-100 over available dimensions) ----
        subscores: dict[str, float] = {}

        if ctx.omi_valuation is not None and _is_finite_number(ctx.omi_valuation.fair_price_ratio):
            assert ctx.omi_valuation.fair_price_ratio is not None
            subscores["price_vs_omi"] = round(
                _clamp(_score_price_vs_omi(ctx.omi_valuation.fair_price_ratio)), 2
            )

        if ctx.neighborhood_audit is not None:
            if _is_finite_number(ctx.neighborhood_audit.quietness_score):
                subscores["quietness"] = round(_clamp(ctx.neighborhood_audit.quietness_score), 2)
            if _is_finite_number(ctx.neighborhood_audit.walkability_score):
                subscores["walkability"] = round(
                    _clamp(ctx.neighborhood_audit.walkability_score), 2
                )

        if ctx.commute_results is not None:
            poi_weights = {
                str(p.get("name", "")).strip().lower(): float(p.get("weight", 1.0))
                for p in (profile.commute_pois or [])
                if p.get("name") and _is_finite_number(p.get("weight", 1.0))
            }
            leg_w_sum = 0.0
            leg_score_sum = 0.0
            for leg in ctx.commute_results.legs:
                if leg.status != "ok" or not _is_finite_number(leg.duration_min):
                    continue
                assert leg.duration_min is not None
                key = leg.destination_name.strip().lower()
                target_min = poi_max_map.get(
                    key, float(global_max_commute) if global_max_commute is not None else 30.0
                )
                w = max(0.1, poi_weights.get(key, 1.0))
                leg_score_sum += _score_commute_leg(leg.duration_min, target_min) * w
                leg_w_sum += w
            if leg_w_sum > 0:
                subscores["commute"] = round(_clamp(leg_score_sum / leg_w_sum), 2)

        if eff_ape is not None and eff_ape in _APE_SCORE:
            subscores["ape_epbd"] = _APE_SCORE[eff_ape]

        hazard_parts: list[tuple[float, float]] = []
        if ctx.hydro_hazard is not None and ctx.hydro_hazard.risk_tier in _HYDRO_SCORE:
            hazard_parts.append((_HYDRO_SCORE[ctx.hydro_hazard.risk_tier], 0.65))
        if ctx.seismic_hazard is not None:
            seis_s = _score_seismic_zone(ctx.seismic_hazard.zona_sismica)
            if seis_s is not None:
                hazard_parts.append((seis_s, 0.35))
        if hazard_parts:
            hw = sum(w for _, w in hazard_parts)
            subscores["hazards"] = round(
                _clamp(sum(s * w for s, w in hazard_parts) / hw), 2
            )

        # Red-flag subscore (always available)
        total_rf_penalty = sum(rf.score_penalty for rf in all_flags)
        subscores["red_flags"] = round(_clamp(100.0 - total_rf_penalty), 2)

        # Building features subscore
        bf_score = 50.0
        has_bf_signal = False
        if cluster.has_elevator is True:
            bf_score += 15.0
            has_bf_signal = True
        elif cluster.has_elevator is False and cluster.floor_num is not None and cluster.floor_num >= 2.0:
            bf_score -= 20.0
            has_bf_signal = True
        if cluster.is_top_floor:
            bf_score += 10.0
            has_bf_signal = True
        if cluster.floor_num is not None:
            has_bf_signal = True
            if cluster.floor_num >= 2.0:
                bf_score += 10.0
            elif cluster.floor_num <= 0.0:
                bf_score -= 15.0
        if cluster.heating_type:
            has_bf_signal = True
            ht = cluster.heating_type.lower()
            if "autonom" in ht or "pompa" in ht:
                bf_score += 10.0
            elif "central" in ht:
                bf_score -= 3.0
        active_listings = [x for x in cluster.listings if x.status == "active"]
        if active_listings:
            if any(x.has_terrace for x in active_listings):
                bf_score += 12.0
                has_bf_signal = True
            if any(x.has_balcony for x in active_listings):
                bf_score += 8.0
                has_bf_signal = True
            if any(x.has_parking for x in active_listings):
                bf_score += 10.0
                has_bf_signal = True
            if any(x.has_ac for x in active_listings):
                bf_score += 5.0
                has_bf_signal = True
            if any(x.has_garden for x in active_listings):
                bf_score += 8.0
                has_bf_signal = True
        if has_bf_signal:
            subscores["building_features"] = round(_clamp(bf_score), 2)

        # ---- 3. Weighted Composite Score ----
        if not passed_hard:
            composite = 0.0
        else:
            w_total = 0.0
            w_score = 0.0
            for dim, score_val in subscores.items():
                if not _is_finite_number(score_val):
                    continue
                w = weights.get(dim, 0.0)
                if w > 0 and math.isfinite(w):
                    w_score += score_val * w
                    w_total += w
            composite = round(_clamp(w_score / w_total), 2) if w_total > 0 else 50.0

        return ClusterScore(
            cluster_id=cluster.cluster_id,
            profile_id=profile.profile_id,
            passed_hard_rules=passed_hard,
            failed_rules=failed_rules,
            composite_score=composite,
            subscores=subscores,
            evaluated_at=datetime.now(UTC).isoformat(),
        )

    def rank_clusters(
        self,
        clusters: Sequence[PropertyCluster],
        profile: BuyerProfile,
        eval_contexts: Mapping[str, EvaluationContext] | None = None,
    ) -> list[ClusterScore]:
        """Evaluate and deterministically rank clusters (passed first, descending composite)."""
        ctxs = eval_contexts or {}
        scores = [
            self.evaluate_cluster(cl, profile, ctxs.get(cl.cluster_id))
            for cl in clusters
        ]
        scores.sort(key=lambda s: (s.passed_hard_rules, s.composite_score, s.cluster_id), reverse=True)
        return scores

    # ------------------------------------------------------------------
    # Shortlist & Italian Due-Diligence Visit Checklist CRUD
    # ------------------------------------------------------------------

    async def save_to_shortlist(
        self,
        cluster_id: str,
        *,
        status: ShortlistStatus | None = None,
        user_rating: int | None = None,
        rejection_reason: str | None = None,
        notes: str | None = None,
        checklist_updates: Mapping[str, Any] | None = None,
    ) -> ShortlistItem:
        """Create or update a shortlist item, preserving & merging Italian visit checklist items."""
        if user_rating is not None and (
            isinstance(user_rating, bool) or not (1 <= user_rating <= 5)
        ):
            raise ValueError(f"user_rating must be between 1 and 5, got {user_rating}")

        cluster = await self.db.get_cluster(cluster_id, include_listings=False)
        if cluster is None:
            raise ValueError(f"Cluster {cluster_id!r} not found.")

        existing = await self.db.get_shortlist_item(cluster_id)
        eff_status: ShortlistStatus = (
            status
            if status is not None
            else (existing.status if existing is not None else "shortlisted")
        )
        checklist = (
            deepcopy(existing.visit_checklist)
            if (existing is not None and existing.visit_checklist)
            else default_visit_checklist()
        )

        if checklist_updates:
            for key, val in checklist_updates.items():
                raw_existing = checklist.get(key)
                if isinstance(raw_existing, Mapping):
                    entry = dict(raw_existing)
                    entry.setdefault("label", key)
                    entry.setdefault("checked", False)
                    entry.setdefault("note", "")
                else:
                    entry = {"label": key, "checked": False, "note": ""}

                if isinstance(val, bool):
                    entry["checked"] = val
                elif isinstance(val, Mapping):
                    for k2, v2 in val.items():
                        if k2 == "note":
                            entry["note"] = "" if v2 is None else str(v2)
                        elif k2 == "checked":
                            entry["checked"] = _parse_checklist_bool(v2)
                        else:
                            entry[k2] = v2
                elif val is None:
                    entry["note"] = ""
                else:
                    entry["note"] = str(val)
                checklist[key] = entry

        item = ShortlistItem(
            cluster_id=cluster_id,
            status=eff_status,
            user_rating=user_rating if user_rating is not None else (existing.user_rating if existing else None),
            rejection_reason=(
                rejection_reason
                if rejection_reason is not None
                else (existing.rejection_reason if existing else None)
            ),
            notes=notes if notes is not None else (existing.notes if existing else None),
            visit_checklist=checklist,
            created_at=existing.created_at if existing else None,
        )
        return await self.db.upsert_shortlist_item(item)

    async def get_shortlist_item(self, cluster_id: str) -> ShortlistItem | None:
        return await self.db.get_shortlist_item(cluster_id)

    async def list_shortlist(self, status: ShortlistStatus | None = None) -> list[ShortlistItem]:
        return await self.db.list_shortlist_items(status=status)

    async def remove_from_shortlist(self, cluster_id: str) -> bool:
        return await self.db.delete_shortlist_item(cluster_id)
