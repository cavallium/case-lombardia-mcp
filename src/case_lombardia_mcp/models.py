"""Frozen canonical Pydantic v2 DTOs shared across all case-lombardia-mcp slices."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from case_lombardia_mcp.geo_math import validate_lombardia_coords

_ITALIAN_CAP_RE = re.compile(r"(?<![0-9A-Za-z._/-])([0-9]{5})(?![0-9A-Za-z._/-])")


def _extract_italian_cap(text: str | None) -> str | None:
    if not text:
        return None
    match = _ITALIAN_CAP_RE.search(text)
    if not match:
        return None
    cap = match.group(1)
    return None if cap == "00000" else cap

PortalName = Literal["subito", "immobiliare", "idealista", "casa", "manual"]
ContractType = Literal["sale", "rent"]
PropertyType = Literal[
    "apartment",
    "villa",
    "loft",
    "room",
    "garage",
    "commercial",
    "land",
    "other",
]
SearchPropertyType = Literal[
    "apartment",
    "villa",
    "loft",
    "room",
    "garage",
    "commercial",
    "land",
    "all",
]
ListingStatus = Literal["active", "removed", "relisted", "expired"]
CoordPrecision = Literal["exact", "approximate", "centroid", "none"]
CommuteMode = Literal["drive", "bike", "walk"]
HazardRiskTier = Literal["low", "moderate", "high", "very_high", "unknown"]
RedFlagSeverity = Literal["CRITICAL", "HIGH", "MEDIUM", "INFO"]
ShortlistStatus = Literal[
    "shortlisted",
    "contacted",
    "visited",
    "offer_made",
    "rejected",
    "archived",
]


class RedFlag(BaseModel):
    """Single deterministic Italian real-estate red flag finding."""

    code: str
    category: str
    severity: RedFlagSeverity
    matched_phrase: str
    context_snippet: str = ""
    buyer_advice: str = ""
    score_penalty: float = 0.0


RED_FLAG_SEVERITY_RANK: dict[str, int] = {
    "CRITICAL": 0,
    "HIGH": 1,
    "MEDIUM": 2,
    "INFO": 3,
}


def merge_red_flags(flags: Iterable[RedFlag]) -> list[RedFlag]:
    """Deduplicate red flags by code (highest severity, then highest penalty) and sort deterministically."""
    merged: dict[str, RedFlag] = {}
    for rf in flags:
        prev = merged.get(rf.code)
        if prev is None:
            merged[rf.code] = rf
            continue
        curr_rank = (RED_FLAG_SEVERITY_RANK.get(rf.severity, 99), -rf.score_penalty)
        prev_rank = (RED_FLAG_SEVERITY_RANK.get(prev.severity, 99), -prev.score_penalty)
        if curr_rank < prev_rank:
            merged[rf.code] = rf
    return sorted(
        merged.values(),
        key=lambda rf: (RED_FLAG_SEVERITY_RANK.get(rf.severity, 99), -rf.score_penalty, rf.code),
    )


class Listing(BaseModel):
    """Canonical normalized real-estate listing across all 4 portals and offline imports."""

    listing_id: int | None = None
    cluster_id: str | None = None
    portal: PortalName
    portal_listing_id: str
    url: str
    contract_type: ContractType = "sale"
    property_type: PropertyType = "apartment"
    status: ListingStatus = "active"
    title: str = ""
    description: str = ""
    price_eur: float | None = None
    initial_price_eur: float | None = None
    condo_fees_monthly: float | None = None
    sqm: float | None = None
    rooms: int | None = None
    bathrooms: int | None = None
    floor_raw: str | None = None
    floor_num: float | None = None
    is_top_floor: bool = False
    has_elevator: bool | None = None
    ape_class: str | None = None
    condition: str | None = None
    heating_type: str | None = None
    has_balcony: bool | None = None
    has_terrace: bool | None = None
    has_garden: bool | None = None
    has_parking: bool | None = None
    has_ac: bool | None = None
    is_furnished: bool | None = None
    provincia: str | None = None
    comune: str | None = None
    istat_code: str | None = None
    quartiere: str | None = None
    cap: str | None = None
    address_raw: str | None = None
    lat: float | None = None
    lon: float | None = None
    coord_precision: CoordPrecision = "none"
    is_private_seller: bool = False
    agency_name: str | None = None
    portal_published_at: str | None = None
    photos: list[str] = Field(default_factory=list)
    red_flags: list[RedFlag] = Field(default_factory=list)
    raw_payload: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _populate_cap(self) -> Listing:
        if self.cap is not None:
            cleaned = self.cap.strip()
            self.cap = cleaned or None
        if self.cap is None and self.address_raw:
            self.cap = _extract_italian_cap(self.address_raw)
        return self

    @property
    def price_per_sqm(self) -> float | None:
        if self.price_eur is not None and self.sqm is not None and self.sqm > 0:
            return self.price_eur / self.sqm
        return None


class PortalStatus(BaseModel):
    """Transparent status report for a single portal in a search response."""

    portal: str
    status: Literal["live", "deep_link_only", "degraded", "error", "disabled"]
    backend: str = "direct"
    reason: str | None = None
    search_url: str | None = None
    how_to_enable: str | None = None
    fetched_count: int = 0
    total_available: int | None = None


class SearchQuery(BaseModel):
    """Unified multi-portal Lombardia property search request."""

    contract_type: ContractType = "sale"
    property_type: SearchPropertyType = "apartment"
    provincia: str | None = None
    comune: str | None = None
    istat_code: str | None = None
    zone: str | None = None
    keywords: str | None = None
    min_price: int | None = Field(default=None, ge=0)
    max_price: int | None = Field(default=None, ge=0)
    min_sqm: int | None = Field(default=None, ge=0)
    max_sqm: int | None = Field(default=None, ge=0)
    min_rooms: int | None = Field(default=None, ge=0)
    max_rooms: int | None = Field(default=None, ge=0)
    min_bathrooms: int | None = Field(default=None, ge=0)
    energy_class: str | None = None
    is_furnished: bool | None = None
    seller_type: Literal["all", "private", "agency"] = "all"
    lat: float | None = None
    lon: float | None = None
    radius_m: int | None = None
    portals: list[str] = Field(
        default_factory=lambda: ["subito", "immobiliare", "idealista", "casa"]
    )
    sort: Literal["date_desc", "price_asc", "price_desc", "relevance"] = "date_desc"
    limit: int = Field(default=30, ge=1, le=500)
    offset: int = Field(default=0, ge=0)

    @field_validator(
        "lat",
        "lon",
        "radius_m",
        "min_price",
        "max_price",
        "min_sqm",
        "max_sqm",
        "min_rooms",
        "max_rooms",
        "min_bathrooms",
        "limit",
        "offset",
        mode="before",
    )
    @classmethod
    def _reject_bool_numeric(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError(f"Expected numeric value, got boolean {v!r}")
        return v

    @model_validator(mode="after")
    def _validate_geo_and_radius(self) -> SearchQuery:
        if (self.lat is None) != (self.lon is None):
            raise ValueError("Both lat and lon must be provided together.")
        if self.lat is not None and self.lon is not None:
            validate_lombardia_coords(self.lat, self.lon)
        if self.radius_m is not None and (
            isinstance(self.radius_m, bool)
            or not math.isfinite(self.radius_m)
            or self.radius_m <= 0
        ):
            raise ValueError(
                f"radius_m must be a finite positive integer, got {self.radius_m!r}"
            )
        if (
            self.min_price is not None
            and self.max_price is not None
            and self.min_price > self.max_price
        ):
            raise ValueError(
                f"min_price ({self.min_price}) cannot exceed max_price ({self.max_price})."
            )
        if (
            self.min_sqm is not None
            and self.max_sqm is not None
            and self.min_sqm > self.max_sqm
        ):
            raise ValueError(
                f"min_sqm ({self.min_sqm}) cannot exceed max_sqm ({self.max_sqm})."
            )
        if (
            self.min_rooms is not None
            and self.max_rooms is not None
            and self.min_rooms > self.max_rooms
        ):
            raise ValueError(
                f"min_rooms ({self.min_rooms}) cannot exceed max_rooms ({self.max_rooms})."
            )
        return self


class PropertyCluster(BaseModel):
    """Deduplicated canonical property aggregating cross-portal and multi-agency listings."""

    cluster_id: str
    contract_type: ContractType = "sale"
    property_type: str | None = None
    canonical_title: str = ""
    comune: str = ""
    provincia: str | None = None
    quartiere: str | None = None
    cap: str | None = None
    canonical_address: str | None = None
    street_norm: str | None = None
    civic_norm: str | None = None
    lat: float | None = None
    lon: float | None = None
    coord_precision: CoordPrecision = "none"
    sqm: float | None = None
    rooms: int | None = None
    bathrooms: int | None = None
    floor_num: float | None = None
    is_top_floor: bool = False
    has_elevator: bool | None = None
    ape_class: str | None = None
    heating_type: str | None = None
    condo_fees_monthly: float | None = None
    min_price_eur: float | None = None
    max_price_eur: float | None = None
    initial_min_price: float | None = None
    price_spread_eur: float = 0.0
    price_spread_pct: float = 0.0
    active_listing_cnt: int = 1
    agency_cnt: int = 1
    portal_cnt: int = 1
    relisting_cnt: int = 0
    earliest_seen_at: str | None = None
    last_seen_at: str | None = None
    cluster_dom_days: float = 0.0
    listings: list[Listing] = Field(default_factory=list)
    relisting_history: list[dict[str, Any]] = Field(default_factory=list)
    possible_duplicates: list[dict[str, Any]] = Field(default_factory=list)
    red_flags: list[RedFlag] = Field(default_factory=list)

    @model_validator(mode="after")
    def _populate_cap(self) -> PropertyCluster:
        if self.cap is not None:
            cleaned = self.cap.strip()
            self.cap = cleaned or None
        if self.cap is None and self.canonical_address:
            self.cap = _extract_italian_cap(self.canonical_address)
        if self.cap is None and self.listings:
            for item in self.listings:
                candidate = item.cap or _extract_italian_cap(item.address_raw)
                if candidate:
                    self.cap = candidate
                    break
        return self


class PortalSearchResult(BaseModel):
    """Combined multi-portal search output with per-portal status and deduplicated clusters."""

    query: SearchQuery
    listings: list[Listing] = Field(default_factory=list)
    portal_status: dict[str, PortalStatus] = Field(default_factory=dict)
    clusters: list[PropertyCluster] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class CadastreInfo(BaseModel):
    """Official Italian cadastral parcel identity (AdE INSPIRE WMS + RL CatastoRL enrichment)."""

    lat: float
    lon: float
    codice_belfiore: str | None = None
    sezione: str | None = None
    foglio: int | None = None
    particella: str | None = None
    national_cadastral_ref: str | None = None
    inspire_local_id: str | None = None
    zoning_only: bool = False
    offset_retry_used: bool = False
    provincia: str | None = None
    comune: str | None = None
    desc_qualita: str | None = None
    parcel_area_sqm: float | None = None
    parcel_perimeter_m: float | None = None
    parcel_geometry_geojson: dict[str, Any] | None = None
    geometry_updated_at: str | None = None
    geometry_stale_or_split: bool = False
    rl_layer_used: int | None = None
    getmap_url: str | None = None
    degraded_features: list[str] = Field(default_factory=list)
    attributions: list[str] = Field(default_factory=list)


class OmiBand(BaseModel):
    """Single OMI property-type valuation band (€/m² sale & €/m²/month rent)."""

    destinazione: str
    tipologia: str
    stato_conservativo: str
    stato_prevalente: bool = False
    compr_min: float | None = None
    compr_max: float | None = None
    sup_compr: str | None = None
    loc_min: float | None = None
    loc_max: float | None = None
    sup_loc: str | None = None


class OmiValuation(BaseModel):
    """OMI zone resolution, 2026/1 €/m² valuation bands, and asking-price fairness check."""

    semestre: str
    contract_type: ContractType = "sale"
    codice_catastale: str | None = None
    codice_istat: str | None = None
    comune: str | None = None
    provincia: str | None = None
    prov_omi: str | None = None
    zona: str | None = None
    fascia: str | None = None
    descrizione_zona: str | None = None
    link_zona: str | None = None
    match_method: str = "polygon"
    bands: list[OmiBand] = Field(default_factory=list)
    asking_price_eur: float | None = None
    sqm: float | None = None
    asking_price_per_sqm: float | None = None
    omi_mid_eur_sqm: float | None = None
    fair_price_ratio: float | None = None
    fairness_verdict: str | None = None
    degraded_features: list[str] = Field(default_factory=list)
    attributions: list[str] = Field(default_factory=list)


class HydroHazard(BaseModel):
    """Hydrogeological hazard report (PGRA flood, PAI/IFFI landslides, RL geological class)."""

    lat: float
    lon: float
    radius_meter: int = 50
    comune: str | None = None
    cod_istat: str | None = None
    bacino: str | None = None
    flood_hazard_levels: list[str] = Field(default_factory=list)
    max_flood_level: str | None = None
    landslide_hazard_levels: list[str] = Field(default_factory=list)
    max_landslide_level: str | None = None
    iffi_landslides_count: int = 0
    iffi_landslides: list[dict[str, Any]] = Field(default_factory=list)
    historical_events_count: int = 0
    classe_fattibilita_geologica: str | None = None
    classe_fattibilita_info: str | None = None
    vincoli: list[str] = Field(default_factory=list)
    municipality_stats: dict[str, Any] | None = None
    risk_tier: HazardRiskTier = "unknown"
    sources_used: list[str] = Field(default_factory=list)
    degraded_features: list[str] = Field(default_factory=list)
    attributions: list[str] = Field(default_factory=list)


class SeismicHazard(BaseModel):
    """Seismic classification (DPC May 2025) + MPS04 PGA ag + local amplification."""

    lat: float | None = None
    lon: float | None = None
    cod_istat: str | None = None
    comune: str | None = None
    provincia: str | None = None
    zona_sismica: str | None = None
    zona_descrizione: str | None = None
    ag_max_comune: float | None = None
    ag_point: float | None = None
    local_amplification: list[str] = Field(default_factory=list)
    source_version: str | None = None
    degraded_features: list[str] = Field(default_factory=list)
    attributions: list[str] = Field(default_factory=list)


class HazardAssessment(BaseModel):
    """Unified hydrogeological & seismic hazard assessment."""

    scope: Literal["all", "hydro", "seismic"] = "all"
    lat: float
    lon: float
    hydro: HydroHazard | None = None
    seismic: SeismicHazard | None = None
    overall_risk_tier: HazardRiskTier = "unknown"
    degraded_features: list[str] = Field(default_factory=list)
    attributions: list[str] = Field(default_factory=list)


class GeoPoint(BaseModel):
    """Geocoded or reverse-geocoded Lombardia address point."""

    lat: float
    lon: float
    formatted_address: str | None = None
    street: str | None = None
    house_number: str | None = None
    quartiere: str | None = None
    comune: str | None = None
    provincia: str | None = None
    postcode: str | None = None
    precision: CoordPrecision = "approximate"
    place_id: str | None = None
    provider: str = "nominatim"
    degraded_features: list[str] = Field(default_factory=list)
    attributions: list[str] = Field(default_factory=list)


class NeighborhoodAudit(BaseModel):
    """Neighborhood amenities, noise/nuisance factors, airport corridors, and 0-100 scores."""

    lat: float
    lon: float
    radius_m: int = 700
    provider: str = "overpass"
    quietness_score: float = 0.0
    walkability_score: float = 0.0
    amenity_counts: dict[str, int] = Field(default_factory=dict)
    nearest_amenities_m: dict[str, float] = Field(default_factory=dict)
    nuisance_counts: dict[str, int] = Field(default_factory=dict)
    nearest_nuisances_m: dict[str, float] = Field(default_factory=dict)
    quietness_penalties: list[dict[str, Any]] = Field(default_factory=list)
    airport_exposure: list[dict[str, Any]] = Field(default_factory=list)
    rated_places: list[dict[str, Any]] = Field(default_factory=list)
    degraded_features: list[str] = Field(default_factory=list)
    attributions: list[str] = Field(default_factory=list)


class CommuteLeg(BaseModel):
    """Single origin->destination commute leg (drive, bike, or walk ONLY)."""

    destination_name: str
    destination_lat: float
    destination_lon: float
    mode: CommuteMode
    distance_m: float | None = None
    duration_s: float | None = None
    duration_min: float | None = None
    static_duration_s: float | None = None
    traffic_delay_min: float | None = None
    provider: str = "valhalla"
    status: str = "ok"
    error: str | None = None


class CommuteMatrixResult(BaseModel):
    """Multi-POI commute matrix for drive, bike, or walk ONLY (no transit)."""

    origin_lat: float
    origin_lon: float
    mode: CommuteMode
    departure_time: str | None = None
    provider: str = "valhalla"
    legs: list[CommuteLeg] = Field(default_factory=list)
    degraded_features: list[str] = Field(default_factory=list)
    attributions: list[str] = Field(default_factory=list)


class EnvironmentCheck(BaseModel):
    """Air quality, solar irradiance/rooftop, elevation, street view metadata, and RL radon."""

    lat: float
    lon: float
    provider_summary: dict[str, str] = Field(default_factory=dict)
    air_quality: dict[str, Any] | None = None
    po_valley_caveat: str | None = None
    solar: dict[str, Any] | None = None
    elevation_m: float | None = None
    street_view: dict[str, Any] | None = None
    radon: dict[str, Any] | None = None
    degraded_features: list[str] = Field(default_factory=list)
    attributions: list[str] = Field(default_factory=list)


class ApeAssessment(BaseModel):
    """APE energy class & EU EPBD 2024/1275 Lombardia Zone E/F assessment."""

    ape_class: str | None = None
    climatic_zone: str = "E"
    sqm: float | None = None
    epgl_nren_range_kwh_m2_yr: tuple[float, float] | None = None
    est_energy_cost_eur_m2_yr: tuple[float, float] | None = None
    est_annual_energy_cost_eur: float | None = None
    est_monthly_energy_cost_eur: float | None = None
    epbd_risk_tier: str = "UNKNOWN"
    mutuo_green_eligible: bool = False
    est_retrofit_cost_eur_range: tuple[float, float] | None = None
    notes: list[str] = Field(default_factory=list)


class RiskAnalysisResult(BaseModel):
    """Combined Italian red-flag NLP report and APE/EPBD assessment."""

    red_flags: list[RedFlag] = Field(default_factory=list)
    critical_count: int = 0
    high_count: int = 0
    medium_count: int = 0
    info_count: int = 0
    total_penalty: float = 0.0
    ape_assessment: ApeAssessment | None = None


class TcoMortgageResult(BaseModel):
    """Italian closing-cost, French mortgage stress test, and 1/5/10-year TCO output."""

    contract_type: ContractType = "sale"
    price_eur: float
    prima_casa: bool = True
    seller_type: Literal["private", "builder"] = "private"
    valore_catastale: float | None = None
    valore_catastale_estimated: bool = False
    upfront_breakdown: dict[str, float] = Field(default_factory=dict)
    total_upfront_costs_eur: float = 0.0
    total_cash_required_eur: float = 0.0
    loan_amount_eur: float = 0.0
    ltv_pct: float = 0.0
    ltv_warning: str | None = None
    base_tan_pct: float = 0.0
    term_years: int = 0
    monthly_mortgage_eur: float = 0.0
    total_interest_eur: float = 0.0
    stress_tests: list[dict[str, Any]] = Field(default_factory=list)
    monthly_all_in_eur: float = 0.0
    monthly_breakdown: dict[str, float] = Field(default_factory=dict)
    tco_1yr_eur: float = 0.0
    tco_5yr_eur: float = 0.0
    tco_10yr_eur: float = 0.0
    buy_vs_rent: dict[str, Any] | None = None
    warnings: list[str] = Field(default_factory=list)


class BuyerProfile(BaseModel):
    """Named picky-buyer profile with hard dealbreakers, soft weights, POIs, and finances."""

    profile_id: str
    name: str
    contract_type: ContractType = "sale"
    is_default: bool = False
    hard_rules: dict[str, Any] = Field(default_factory=dict)
    soft_weights: dict[str, float] = Field(default_factory=dict)
    commute_pois: list[dict[str, Any]] = Field(default_factory=list)
    financial_ctx: dict[str, Any] = Field(default_factory=dict)
    created_at: str | None = None
    updated_at: str | None = None


class EvaluationContext(BaseModel):
    """Cross-slice context consumed by intelligence/scoring.py without importing territorial/maps."""

    omi_valuation: OmiValuation | None = None
    hydro_hazard: HydroHazard | None = None
    seismic_hazard: SeismicHazard | None = None
    neighborhood_audit: NeighborhoodAudit | None = None
    commute_results: CommuteMatrixResult | None = None
    red_flag_report: RiskAnalysisResult | None = None
    ape_report: ApeAssessment | None = None
    tco_summary: TcoMortgageResult | None = None


class ClusterScore(BaseModel):
    """Deterministic 0-100 evaluation of a PropertyCluster against a BuyerProfile."""

    cluster_id: str
    profile_id: str
    passed_hard_rules: bool
    failed_rules: list[str] = Field(default_factory=list)
    composite_score: float
    subscores: dict[str, float] = Field(default_factory=dict)
    evaluated_at: str | None = None


class ShortlistItem(BaseModel):
    """Saved shortlist tracking entry with status, notes, rating, and visit checklist."""

    cluster_id: str
    status: ShortlistStatus = "shortlisted"
    user_rating: int | None = None
    rejection_reason: str | None = None
    notes: str | None = None
    visit_checklist: dict[str, Any] = Field(default_factory=dict)
    created_at: str | None = None
    updated_at: str | None = None


class PropertyDossier(BaseModel):
    """Full 3-stage concurrent property due-diligence dossier."""

    cluster: PropertyCluster | None = None
    geocode: GeoPoint | None = None
    cadastre: CadastreInfo | None = None
    omi_valuation: OmiValuation | None = None
    hazard_assessment: HazardAssessment | None = None
    neighborhood_audit: NeighborhoodAudit | None = None
    environment_check: EnvironmentCheck | None = None
    commute_matrix: CommuteMatrixResult | None = None
    risk_analysis: RiskAnalysisResult | None = None
    tco_mortgage: TcoMortgageResult | None = None
    cluster_score: ClusterScore | None = None
    degraded_features: list[str] = Field(default_factory=list)
    attributions: list[str] = Field(default_factory=list)
