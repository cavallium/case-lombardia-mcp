"""Italian real-estate closing costs (Registro vs IVA), French mortgage stress test & TCO."""

from __future__ import annotations

from typing import Any, Literal

from case_lombardia_mcp.intelligence.red_flags import assess_ape_epbd
from case_lombardia_mcp.lombardia import lookup_lombardia_comune, normalize_province_code
from case_lombardia_mcp.models import ContractType, TcoMortgageResult
from case_lombardia_mcp.shared_utils import (
    fold_italian,
    validate_non_negative_float,
    validate_positive_float,
)

STRESS_TEST_SHOCKS_BPS: tuple[int, ...] = (0, 50, 100, 200, 300)
DTI_WARN_PCT = 30.0
DTI_FAIL_PCT = 35.0
LTV_WARN_PCT = 80.0
IRPEF_INTEREST_CAP_EUR = 4_000.0
IRPEF_DEDUCTION_RATE = 0.19
IRPEF_AGENCY_CAP_EUR = 1_000.0


def french_monthly_payment(principal: float, tan_pct: float, term_years: int) -> float:
    """Compute French mortgage amortization monthly payment (safe for `tan_pct == 0.0` & large terms)."""
    principal = validate_non_negative_float("principal", principal)
    tan_pct = validate_non_negative_float("tan_pct", tan_pct)
    if isinstance(term_years, bool) or not isinstance(term_years, int) or term_years <= 0:
        raise ValueError(f"term_years must be a positive int, got {term_years!r}")

    if principal == 0.0:
        return 0.0

    n_months = term_years * 12
    if abs(tan_pct) < 1e-12:
        return principal / n_months

    r = (tan_pct / 100.0) / 12.0
    # Overflow-safe form: (1 + r)^(-n) underflows cleanly to 0.0 for huge n/r
    denom = 1.0 - (1.0 + r) ** (-n_months)
    if denom <= 0.0:
        return principal / n_months
    return principal * r / denom


def _annual_interest_schedule(
    principal: float, tan_pct: float, term_years: int
) -> list[float]:
    """Compute exact interest paid per mortgage year (index 0 = Year 1) under French amortization."""
    if principal <= 0.0 or term_years <= 0 or abs(tan_pct) < 1e-12:
        return [0.0] * max(0, term_years)
    monthly = french_monthly_payment(principal, tan_pct, term_years)
    r = (tan_pct / 100.0) / 12.0
    balance = principal
    yearly: list[float] = []
    for _ in range(term_years):
        yr_interest = 0.0
        for _ in range(12):
            if balance <= 0.0:
                break
            interest = balance * r
            principal_paid = monthly - interest
            yr_interest += interest
            balance = max(0.0, balance - principal_paid)
        yearly.append(yr_interest)
    return yearly


def _validate_optional_non_neg(name: str, value: float | None) -> None:
    if value is not None:
        validate_non_negative_float(name, value)


def _notary_purchase_fee(price_eur: float) -> float:
    """Tiered Lombardia notary estimate for atto di compravendita (incl. taxes/visure + IVA)."""
    if price_eur <= 150_000.0:
        return 1_800.0
    if price_eur <= 300_000.0:
        return 2_400.0
    if price_eur <= 500_000.0:
        return 3_000.0
    return 3_800.0


def _notary_mortgage_fee(loan_amount: float) -> float:
    """Tiered Lombardia notary estimate for atto di mutuo."""
    if loan_amount <= 0.0:
        return 0.0
    if loan_amount <= 150_000.0:
        return 1_300.0
    if loan_amount <= 300_000.0:
        return 1_700.0
    return 2_200.0


def _estimate_annual_energy(
    *,
    annual_energy_cost_eur: float | None,
    ape_class: str | None,
    provincia: str | None,
    sqm: float | None,
) -> float:
    if annual_energy_cost_eur is not None:
        return max(0.0, annual_energy_cost_eur)
    if sqm is not None and sqm > 0:
        effective_ape = ape_class or "D"
        ape = assess_ape_epbd(effective_ape, provincia=provincia, sqm=sqm)
        if ape.est_annual_energy_cost_eur is not None:
            return ape.est_annual_energy_cost_eur
    return 0.0


def _compute_buy_vs_rent(
    *,
    price_eur: float,
    upfront_sunk_eur: float,
    down_payment_eur: float,
    annual_interests: list[float],
    eff_prima: bool,
    ongoing_non_mortgage_yr: float,
    comparable_monthly_rent_eur: float,
    annual_rent_growth_pct: float = 2.0,
    equity_opportunity_rate_pct: float = 3.0,
) -> dict[str, Any]:
    """Compare cumulative unrecoverable buy cost (incl. equity opportunity cost) vs rent over 1..30 yrs."""
    annual_rent_y1 = comparable_monthly_rent_eur * 12.0
    gross_yield = (annual_rent_y1 / price_eur) * 100.0
    price_to_rent = price_eur / annual_rent_y1
    initial_equity_cash_eur = max(0.0, down_payment_eur + upfront_sunk_eur)
    r_opp = equity_opportunity_rate_pct / 100.0

    breakeven_year: int | None = None
    buy_unrec_5 = 0.0
    opp_5 = 0.0
    rent_tot_5 = 0.0
    buy_unrec_10 = 0.0
    opp_10 = 0.0
    rent_tot_10 = 0.0

    cum_rent = 0.0
    cum_interest = 0.0
    cum_rebate = 0.0
    g = annual_rent_growth_pct / 100.0
    for yr in range(1, 31):
        cum_rent += annual_rent_y1 * ((1.0 + g) ** (yr - 1))
        yr_interest = annual_interests[yr - 1] if yr <= len(annual_interests) else 0.0
        cum_interest += yr_interest
        if eff_prima and yr <= len(annual_interests):
            cum_rebate += min(IRPEF_INTEREST_CAP_EUR, yr_interest) * IRPEF_DEDUCTION_RATE
        cum_opp = initial_equity_cash_eur * (((1.0 + r_opp) ** yr) - 1.0)
        cum_buy_unrec = (
            upfront_sunk_eur
            + cum_interest
            - cum_rebate
            + ongoing_non_mortgage_yr * yr
            + cum_opp
        )
        if yr == 5:
            buy_unrec_5 = cum_buy_unrec
            opp_5 = cum_opp
            rent_tot_5 = cum_rent
        if yr == 10:
            buy_unrec_10 = cum_buy_unrec
            opp_10 = cum_opp
            rent_tot_10 = cum_rent
        if breakeven_year is None and cum_buy_unrec <= cum_rent:
            breakeven_year = yr

    return {
        "comparable_monthly_rent_eur": round(comparable_monthly_rent_eur, 2),
        "annual_rent_growth_pct": annual_rent_growth_pct,
        "equity_opportunity_rate_pct": equity_opportunity_rate_pct,
        "initial_cash_deployed_eur": round(initial_equity_cash_eur, 2),
        "gross_rental_yield_pct": round(gross_yield, 2),
        "price_to_rent_ratio": round(price_to_rent, 2),
        "breakeven_year": breakeven_year,
        "buy_unrecoverable_5yr_eur": round(buy_unrec_5, 2),
        "opportunity_cost_5yr_eur": round(opp_5, 2),
        "rent_total_5yr_eur": round(rent_tot_5, 2),
        "buy_unrecoverable_10yr_eur": round(buy_unrec_10, 2),
        "opportunity_cost_10yr_eur": round(opp_10, 2),
        "rent_total_10yr_eur": round(rent_tot_10, 2),
        "assumptions": (
            f"Models compounded {equity_opportunity_rate_pct:g}%/yr foregone net return on "
            f"€{initial_equity_cash_eur:,.0f} upfront cash (down payment + closing costs), "
            f"{annual_rent_growth_pct:g}%/yr rent growth, owner-exclusive ongoing costs "
            "(maintenance + IMU), mortgage interest net of prima-casa IRPEF rebate, "
            "and flat real property value (0% appreciation)."
        ),
    }


def calculate_tco_mortgage(
    *,
    price_eur: float,
    contract_type: ContractType = "sale",
    prima_casa: bool = True,
    seller_type: Literal["private", "builder"] = "private",
    is_luxury: bool = False,
    rendita_catastale: float | None = None,
    provincia: str | None = None,
    comune: str | None = None,
    sqm: float | None = None,
    ape_class: str | None = None,
    condo_fees_monthly: float = 0.0,
    annual_energy_cost_eur: float | None = None,
    agency_fee_pct: float | None = None,
    down_payment_eur: float | None = None,
    down_payment_pct: float = 20.0,
    base_tan_pct: float = 3.0,
    term_years: int = 25,
    net_monthly_income: float | None = None,
    istruttoria_eur: float = 800.0,
    perizia_eur: float = 320.0,
    scoppio_incendio_eur: float = 600.0,
    renovation_capex_eur: float = 0.0,
    maintenance_rate_pct: float = 0.6,
    tari_annual_eur: float | None = None,
    imu_rate_pct: float = 1.06,
    comparable_monthly_rent_eur: float | None = None,
    equity_opportunity_rate_pct: float = 3.0,
    deposit_months: int = 3,
    cedolare_secca: bool = True,
) -> TcoMortgageResult:
    """Compute Italian closing costs, French mortgage stress test (+50..+300 bps), and 1/5/10-yr TCO."""
    raw_contract: Any = contract_type
    if raw_contract not in ("sale", "rent"):
        raise ValueError(f"contract_type must be 'sale' or 'rent', got {contract_type!r}")
    raw_seller: Any = seller_type
    if raw_seller not in ("private", "builder"):
        raise ValueError(f"seller_type must be 'private' or 'builder', got {seller_type!r}")

    price_eur = validate_positive_float("price_eur", price_eur)
    equity_opportunity_rate_pct = validate_non_negative_float(
        "equity_opportunity_rate_pct", equity_opportunity_rate_pct
    )
    if equity_opportunity_rate_pct > 30.0:
        raise ValueError(
            f"equity_opportunity_rate_pct must be between 0 and 30, got {equity_opportunity_rate_pct!r}"
        )
    _validate_optional_non_neg("rendita_catastale", rendita_catastale)
    _validate_optional_non_neg("sqm", sqm)
    _validate_optional_non_neg("condo_fees_monthly", condo_fees_monthly)
    _validate_optional_non_neg("annual_energy_cost_eur", annual_energy_cost_eur)
    _validate_optional_non_neg("agency_fee_pct", agency_fee_pct)
    _validate_optional_non_neg("down_payment_eur", down_payment_eur)
    _validate_optional_non_neg("down_payment_pct", down_payment_pct)
    _validate_optional_non_neg("base_tan_pct", base_tan_pct)
    _validate_optional_non_neg("net_monthly_income", net_monthly_income)
    _validate_optional_non_neg("istruttoria_eur", istruttoria_eur)
    _validate_optional_non_neg("perizia_eur", perizia_eur)
    _validate_optional_non_neg("scoppio_incendio_eur", scoppio_incendio_eur)
    _validate_optional_non_neg("renovation_capex_eur", renovation_capex_eur)
    _validate_optional_non_neg("maintenance_rate_pct", maintenance_rate_pct)
    _validate_optional_non_neg("tari_annual_eur", tari_annual_eur)
    _validate_optional_non_neg("imu_rate_pct", imu_rate_pct)
    _validate_optional_non_neg("comparable_monthly_rent_eur", comparable_monthly_rent_eur)
    if isinstance(term_years, bool) or not isinstance(term_years, int):
        raise ValueError(f"term_years must be an int, got {term_years!r}")
    if (
        isinstance(deposit_months, bool)
        or not isinstance(deposit_months, int)
        or not (0 <= deposit_months <= 24)
    ):
        raise ValueError(f"deposit_months must be an int between 0 and 24, got {deposit_months!r}")

    comune_clean = comune.strip() if comune and comune.strip() else None
    resolved_prov = normalize_province_code(provincia)
    if resolved_prov is None and comune_clean is not None:
        found_com = lookup_lombardia_comune(comune_clean)
        if found_com is not None:
            resolved_prov = found_com[0]
    if resolved_prov is None:
        resolved_prov = "MI"

    energy_yr = _estimate_annual_energy(
        annual_energy_cost_eur=annual_energy_cost_eur,
        ape_class=ape_class,
        provincia=resolved_prov,
        sqm=sqm,
    )
    tari_yr = (
        max(0.0, tari_annual_eur)
        if tari_annual_eur is not None
        else round(max(180.0, (sqm or 80.0) * 3.8), 2)
    )

    warnings: list[str] = []

    # ------------------------------------------------------------------
    # Rent contract mode
    # ------------------------------------------------------------------
    if contract_type == "rent":
        annual_rent = price_eur * 12.0
        eff_agency_pct = 12.0 if agency_fee_pct is None else agency_fee_pct
        deposit = round(price_eur * max(0, deposit_months), 2)
        agency_total = round(annual_rent * (eff_agency_pct / 100.0) * 1.22, 2)
        registro_rent_annual = 0.0 if cedolare_secca else round(annual_rent * 0.01, 2)
        registro_rent_y1 = 0.0 if cedolare_secca else max(33.5, registro_rent_annual)
        if not cedolare_secca:
            warnings.append(
                f"Locazione senza cedolare secca (DPR 131/1986): quota conduttore imposta di "
                f"registro Anno 1 = €{registro_rent_y1:.2f} (50% del 2% annuo, minimo €33,50 su €67) "
                f"+ rinnovo annuo stimato €{registro_rent_annual:.2f}/anno negli anni 2..10 "
                "(incluso in TCO 5 e 10 anni)."
            )

        rent_upfront: dict[str, float] = {
            "cauzione_refundable": deposit,
            "first_month_rent": round(price_eur, 2),
            "agency_fee_incl_iva": agency_total,
            "imposta_registro_locazione": registro_rent_y1,
        }
        sunk_upfront = round(agency_total + registro_rent_y1, 2)
        total_cash = round(deposit + price_eur + sunk_upfront, 2)

        monthly_breakdown = {
            "rent_monthly": round(price_eur, 2),
            "condo_fees_monthly": round(condo_fees_monthly, 2),
            "energy_monthly": round(energy_yr / 12.0, 2),
            "tari_monthly": round(tari_yr / 12.0, 2),
        }
        monthly_all_in = round(sum(monthly_breakdown.values()), 2)
        return TcoMortgageResult(
            contract_type="rent",
            price_eur=round(price_eur, 2),
            prima_casa=prima_casa,
            seller_type=seller_type,
            upfront_breakdown=rent_upfront,
            total_upfront_costs_eur=sunk_upfront,
            total_cash_required_eur=total_cash,
            monthly_all_in_eur=monthly_all_in,
            monthly_breakdown=monthly_breakdown,
            tco_1yr_eur=round(sunk_upfront + monthly_all_in * 12.0, 2),
            tco_5yr_eur=round(sunk_upfront + monthly_all_in * 60.0 + registro_rent_annual * 4.0, 2),
            tco_10yr_eur=round(
                sunk_upfront + monthly_all_in * 120.0 + registro_rent_annual * 9.0, 2
            ),
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # Purchase (sale) mode
    # ------------------------------------------------------------------
    if down_payment_eur is not None:
        if down_payment_eur < 0 or down_payment_eur > price_eur:
            raise ValueError(f"down_payment_eur must be between 0 and {price_eur}")
        down_pmt = float(down_payment_eur)
    else:
        if down_payment_pct < 0 or down_payment_pct > 100:
            raise ValueError("down_payment_pct must be between 0 and 100")
        down_pmt = round(price_eur * (down_payment_pct / 100.0), 2)

    loan_amount = round(max(0.0, price_eur - down_pmt), 2)
    if loan_amount > 0 and not (1 <= term_years <= 100):
        raise ValueError(
            f"term_years must be an int between 1 and 100 when loan_amount > 0, got {term_years!r}"
        )

    eff_prima = prima_casa and not is_luxury
    if prima_casa and is_luxury:
        warnings.append(
            "Immobile di lusso (A/1, A/8, A/9): le agevolazioni prima casa non si applicano."
        )

    upfront: dict[str, float] = {}
    valore_catastale: float | None = None
    valore_catastale_estimated = False

    if seller_type == "private":
        if rendita_catastale is not None and rendita_catastale > 0:
            mult = 115.5 if eff_prima else 126.0
            valore_catastale = round(rendita_catastale * mult, 2)
            valore_catastale_estimated = False
        else:
            is_milano = (
                comune_clean is not None and fold_italian(comune_clean) == "milano"
            ) or (comune_clean is None and resolved_prov == "MI")
            factor = 0.40 if is_milano else 0.50
            valore_catastale = round(price_eur * factor, 2)
            valore_catastale_estimated = True
            warnings.append(
                "Rendita catastale non fornita: valore catastale stimato prudenzialmente "
                f"({int(factor * 100)}% del prezzo). Verifica con visura catastale."
            )
        reg_rate = 0.02 if eff_prima else 0.09
        upfront["imposta_registro"] = max(1_000.0, round(valore_catastale * reg_rate, 2))
        upfront["imposta_ipotecaria"] = 50.0
        upfront["imposta_catastale"] = 50.0
    else:
        iva_rate = 0.22 if is_luxury else (0.04 if prima_casa else 0.10)
        upfront["iva"] = round(price_eur * iva_rate, 2)
        upfront["imposta_registro"] = 200.0
        upfront["imposta_ipotecaria"] = 200.0
        upfront["imposta_catastale"] = 200.0

    # Agency commission + 22% IVA
    eff_agency_pct = 3.5 if agency_fee_pct is None else agency_fee_pct
    agency_total = round(price_eur * (eff_agency_pct / 100.0) * 1.22, 2)
    if agency_total > 0:
        upfront["agency_fee_incl_iva"] = agency_total
        if eff_prima:
            max_agency_credit = round(IRPEF_AGENCY_CAP_EUR * IRPEF_DEDUCTION_RATE)
            cap_fmt = f"{int(IRPEF_AGENCY_CAP_EUR):,}".replace(",", ".")
            pct_fmt = round(IRPEF_DEDUCTION_RATE * 100)
            warnings.append(
                f"Nota IRPEF prima casa: detrazione {pct_fmt}% sulle provvigioni agenzia "
                f"fino a €{cap_fmt} (credito massimo €{max_agency_credit})."
            )

    # Notary
    upfront["notary_purchase"] = _notary_purchase_fee(price_eur)
    if loan_amount > 0:
        upfront["notary_mortgage"] = _notary_mortgage_fee(loan_amount)
        sost_rate = 0.0025 if eff_prima else 0.02
        upfront["imposta_sostitutiva_mutuo"] = round(loan_amount * sost_rate, 2)
        upfront["istruttoria_banca"] = round(max(0.0, istruttoria_eur), 2)
        upfront["perizia_tecnica"] = round(max(0.0, perizia_eur), 2)
        upfront["assicurazione_scoppio_incendio"] = round(max(0.0, scoppio_incendio_eur), 2)

    if renovation_capex_eur > 0:
        upfront["renovation_capex_buffer"] = round(renovation_capex_eur, 2)

    total_upfront = round(sum(upfront.values()), 2)
    total_cash = round(down_pmt + total_upfront, 2)

    # Mortgage amortization & stress tests
    ltv_pct = round((loan_amount / price_eur) * 100.0, 2)
    ltv_warning: str | None = None
    if ltv_pct > LTV_WARN_PCT:
        ltv_warning = (
            f"LTV {ltv_pct:.1f}% supera la soglia standard dell'80%: potrebbe richiedere "
            "Fondo Garanzia Prima Casa (Consap) o spread più elevato."
        )
        warnings.append(ltv_warning)

    base_monthly = (
        french_monthly_payment(loan_amount, base_tan_pct, term_years) if loan_amount > 0 else 0.0
    )
    base_total_interest = (
        max(0.0, base_monthly * term_years * 12 - loan_amount) if loan_amount > 0 else 0.0
    )

    stress_tests: list[dict[str, Any]] = []
    if loan_amount > 0:
        for bps in STRESS_TEST_SHOCKS_BPS:
            scen_tan = round(base_tan_pct + bps / 100.0, 4)
            scen_monthly = french_monthly_payment(loan_amount, scen_tan, term_years)
            scen_interest = max(0.0, scen_monthly * term_years * 12 - loan_amount)
            dti_pct: float | None = None
            dti_status = "unknown"
            if net_monthly_income is not None and net_monthly_income > 0:
                dti_pct = round((scen_monthly / net_monthly_income) * 100.0, 2)
                if dti_pct > DTI_FAIL_PCT:
                    dti_status = "fail"
                elif dti_pct > DTI_WARN_PCT:
                    dti_status = "warn"
                else:
                    dti_status = "ok"
            stress_tests.append(
                {
                    "shock_bps": bps,
                    "tan_pct": scen_tan,
                    "monthly_payment_eur": round(scen_monthly, 2),
                    "delta_monthly_eur": round(scen_monthly - base_monthly, 2),
                    "total_interest_eur": round(scen_interest, 2),
                    "dti_pct": dti_pct,
                    "dti_status": dti_status,
                }
            )
        if stress_tests and stress_tests[0]["dti_status"] == "fail":
            warnings.append(
                f"DTI base {stress_tests[0]['dti_pct']}% supera il 35%: elevato rischio rifiuto bancario."
            )
        elif stress_tests and stress_tests[0]["dti_status"] == "warn":
            warnings.append(
                f"DTI base {stress_tests[0]['dti_pct']}% oltre il 30%: margine stretto in caso di rialzo tassi."
            )

    # Exact per-year IRPEF mortgage interest rebate (prima casa: 19% up to €4,000/yr = max €760/yr)
    annual_interests = (
        _annual_interest_schedule(loan_amount, base_tan_pct, term_years) if loan_amount > 0 else []
    )
    year1_int = annual_interests[0] if annual_interests else 0.0
    irpef_rebate_y1 = (
        round(min(IRPEF_INTEREST_CAP_EUR, year1_int) * IRPEF_DEDUCTION_RATE, 2)
        if (eff_prima and loan_amount > 0)
        else 0.0
    )

    def _annual_irpef_rebate(yr: int) -> float:
        if not eff_prima or loan_amount <= 0.0 or yr > len(annual_interests):
            return 0.0
        return min(IRPEF_INTEREST_CAP_EUR, annual_interests[yr - 1]) * IRPEF_DEDUCTION_RATE

    # Ongoing monthly & 1/5/10-year TCO
    maintenance_yr = round(price_eur * (max(0.0, maintenance_rate_pct) / 100.0), 2)
    if eff_prima:
        imu_yr = 0.0
    else:
        if rendita_catastale is not None and rendita_catastale > 0:
            eff_rendita = rendita_catastale
        elif valore_catastale is not None:
            eff_rendita = valore_catastale / 126.0
        else:
            eff_rendita = (price_eur * 0.45) / 126.0
        if prima_casa and is_luxury:
            # L. 160/2019 art. 1 commi 748-749: luxury abitazione principale (A/1, A/8, A/9)
            # caps IMU rate at 0.6% with mandatory €200 annual detrazione.
            eff_imu_rate = min(imu_rate_pct, 0.6)
            raw_imu = eff_rendita * 1.05 * 160.0 * (eff_imu_rate / 100.0)
            imu_yr = round(max(0.0, raw_imu - 200.0), 2)
            warnings.append(
                f"IMU abitazione principale di lusso (A/1, A/8, A/9 — L. 160/2019): "
                f"aliquota calmierata al {eff_imu_rate:.2f}% (tetto 0,60%) con detrazione "
                "fissa di €200/anno."
            )
        else:
            imu_yr = round(eff_rendita * 1.05 * 160.0 * (imu_rate_pct / 100.0), 2)

    monthly_breakdown = {
        "mortgage_monthly": round(base_monthly, 2),
        "condo_fees_monthly": round(condo_fees_monthly, 2),
        "energy_monthly": round(energy_yr / 12.0, 2),
        "maintenance_reserve_monthly": round(maintenance_yr / 12.0, 2),
        "tari_monthly": round(tari_yr / 12.0, 2),
        "imu_monthly": round(imu_yr / 12.0, 2),
        "irpef_interest_rebate_monthly": round(-irpef_rebate_y1 / 12.0, 2),
    }
    monthly_all_in = round(sum(monthly_breakdown.values()), 2)

    non_mortgage_yr = condo_fees_monthly * 12.0 + energy_yr + maintenance_yr + tari_yr + imu_yr
    owner_exclusive_ongoing_yr = maintenance_yr + imu_yr

    def _tco_for_years(horizon_yr: int) -> float:
        mtg_months = min(horizon_yr, term_years) * 12 if loan_amount > 0 else 0
        cum_rebate = sum(_annual_irpef_rebate(yr) for yr in range(1, horizon_yr + 1))
        return round(
            total_upfront + base_monthly * mtg_months + non_mortgage_yr * horizon_yr - cum_rebate,
            2,
        )

    buy_vs_rent: dict[str, Any] | None = None
    if comparable_monthly_rent_eur is not None and comparable_monthly_rent_eur > 0:
        buy_vs_rent = _compute_buy_vs_rent(
            price_eur=price_eur,
            upfront_sunk_eur=total_upfront,
            down_payment_eur=down_pmt,
            annual_interests=annual_interests,
            eff_prima=eff_prima,
            ongoing_non_mortgage_yr=owner_exclusive_ongoing_yr,
            comparable_monthly_rent_eur=comparable_monthly_rent_eur,
            equity_opportunity_rate_pct=equity_opportunity_rate_pct,
        )

    return TcoMortgageResult(
        contract_type="sale",
        price_eur=round(price_eur, 2),
        prima_casa=prima_casa,
        seller_type=seller_type,
        valore_catastale=valore_catastale,
        valore_catastale_estimated=valore_catastale_estimated,
        upfront_breakdown=upfront,
        total_upfront_costs_eur=total_upfront,
        total_cash_required_eur=total_cash,
        loan_amount_eur=loan_amount,
        ltv_pct=ltv_pct,
        ltv_warning=ltv_warning,
        base_tan_pct=base_tan_pct,
        term_years=term_years if loan_amount > 0 else 0,
        monthly_mortgage_eur=round(base_monthly, 2),
        total_interest_eur=round(base_total_interest, 2),
        stress_tests=stress_tests,
        monthly_all_in_eur=monthly_all_in,
        monthly_breakdown=monthly_breakdown,
        tco_1yr_eur=_tco_for_years(1),
        tco_5yr_eur=_tco_for_years(5),
        tco_10yr_eur=_tco_for_years(10),
        buy_vs_rent=buy_vs_rent,
        warnings=warnings,
    )
