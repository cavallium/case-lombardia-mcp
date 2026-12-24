"""Pro Italian real-estate intelligence: normalization, dedup, red flags, financials & scoring."""

from __future__ import annotations

from case_lombardia_mcp.intelligence.deduplicator import DeduplicationEngine, PairScore
from case_lombardia_mcp.intelligence.financials import (
    calculate_tco_mortgage,
    french_monthly_payment,
)
from case_lombardia_mcp.intelligence.normalizer import (
    normalize_address,
    normalize_agency_name,
    normalize_ape_class,
    normalize_floor,
    normalize_text,
    strip_accents,
    tokenize_italian,
)
from case_lombardia_mcp.intelligence.red_flags import (
    analyze_listing_risks,
    assess_ape_epbd,
    detect_red_flags,
)
from case_lombardia_mcp.intelligence.scoring import (
    DEFAULT_HARD_RULES_RENT,
    DEFAULT_HARD_RULES_SALE,
    DEFAULT_ITALIAN_VISIT_CHECKLIST,
    DEFAULT_SOFT_WEIGHTS,
    BuyerIntelligenceService,
    build_default_profile,
    default_visit_checklist,
    validate_financial_ctx,
    validate_hard_rules,
    validate_soft_weights,
)

__all__ = [
    "DEFAULT_HARD_RULES_RENT",
    "DEFAULT_HARD_RULES_SALE",
    "DEFAULT_ITALIAN_VISIT_CHECKLIST",
    "DEFAULT_SOFT_WEIGHTS",
    "BuyerIntelligenceService",
    "DeduplicationEngine",
    "PairScore",
    "analyze_listing_risks",
    "assess_ape_epbd",
    "build_default_profile",
    "calculate_tco_mortgage",
    "default_visit_checklist",
    "detect_red_flags",
    "french_monthly_payment",
    "normalize_address",
    "normalize_agency_name",
    "normalize_ape_class",
    "normalize_floor",
    "normalize_text",
    "strip_accents",
    "tokenize_italian",
    "validate_financial_ctx",
    "validate_hard_rules",
    "validate_soft_weights",
]
