"""Comprehensive unit and DB-backed tests for case_lombardia_mcp.intelligence (Step 4B)."""

from __future__ import annotations

import pytest

from case_lombardia_mcp.db import Database
from case_lombardia_mcp.intelligence.deduplicator import DeduplicationEngine, PairScore
from case_lombardia_mcp.intelligence.financials import (
    calculate_tco_mortgage,
    french_monthly_payment,
)
from case_lombardia_mcp.intelligence.normalizer import (
    normalize_address,
    normalize_ape_class,
    normalize_floor,
    normalize_text,
    tokenize_italian,
)
from case_lombardia_mcp.intelligence.red_flags import (
    analyze_listing_risks,
    assess_ape_epbd,
    detect_red_flags,
)
from case_lombardia_mcp.intelligence.scoring import (
    DEFAULT_ITALIAN_VISIT_CHECKLIST,
    BuyerIntelligenceService,
    build_default_profile,
)
from case_lombardia_mcp.models import (
    CommuteLeg,
    CommuteMatrixResult,
    EvaluationContext,
    HydroHazard,
    Listing,
    NeighborhoodAudit,
    OmiValuation,
    PropertyCluster,
    SeismicHazard,
)


def _make_listing(**overrides: object) -> Listing:
    defaults: dict[str, object] = {
        "portal": "immobiliare",
        "portal_listing_id": "imm-1",
        "url": "https://www.immobiliare.it/annunci/1/",
        "contract_type": "sale",
        "property_type": "apartment",
        "status": "active",
        "title": "Trilocale luminoso ristrutturato in Via Torino 21",
        "description": "Splendido trilocale ristrutturato con balcone e ascensore, doppia esposizione.",
        "price_eur": 450_000.0,
        "condo_fees_monthly": 180.0,
        "sqm": 95.0,
        "rooms": 3,
        "bathrooms": 2,
        "floor_raw": "3° piano",
        "floor_num": 3.0,
        "is_top_floor": False,
        "has_elevator": True,
        "ape_class": "C",
        "heating_type": "autonomo",
        "has_balcony": True,
        "provincia": "MI",
        "comune": "Milano",
        "quartiere": "Centro",
        "address_raw": "Via Torino 21, Milano",
        "lat": 45.46264,
        "lon": 9.18711,
        "coord_precision": "exact",
        "is_private_seller": False,
        "agency_name": "Agenzia Alfa",
    }
    defaults.update(overrides)
    return Listing(**defaults)  # type: ignore[arg-type]


# =====================================================================
# 1. Normalizer tests
# =====================================================================


class TestNormalizer:
    @pytest.mark.parametrize(
        ("raw", "expected_street", "expected_civic"),
        [
            ("Via Torino 21", "via torino", "21"),
            ("V.le Monza 124/A, 20127 Milano (MI)", "viale monza", "124a"),
            ("V. Certosa, 15 bis", "viale certosa", "15bis"),
            ("C.so Buenos Aires, 33", "corso buenos aires", "33"),
            ("P.zza S. Babila 4B", "piazza san babila", "4b"),
            ("P.za del Duomo n. 1", "piazza del duomo", "1"),
            ("P.le Loreto 9", "piazzale loreto", "9"),
            ("L.go Augusto 7", "largo augusto", "7"),
            ("Str. Padana Superiore 18", "strada padana superiore", "18"),
            ("Via S.ta Sofia 27", "via santa sofia", "27"),
            ("Via Città di Fiume 12", "via citta di fiume", "12"),
            ("Corso 22 Marzo 15", "corso 22 marzo", "15"),
            ("Corso 22 Marzo", "corso 22 marzo", None),
            ("Via Garibaldi s.n.c.", "via garibaldi", None),
            ("", None, None),
            (None, None, None),
        ],
    )
    def test_normalize_address(
        self, raw: str | None, expected_street: str | None, expected_civic: str | None
    ) -> None:
        street, civic = normalize_address(raw)
        assert street == expected_street
        assert civic == expected_civic

    @pytest.mark.parametrize(
        ("raw", "expected_floor", "expected_top"),
        [
            ("Seminterrato", -1.0, False),
            ("S1", -1.0, False),
            ("Piano interrato", -1.0, False),
            ("Piano terra", 0.0, False),
            ("PT", 0.0, False),
            ("T", 0.0, False),
            ("Rialzato", 0.5, False),
            ("PR", 0.5, False),
            ("Ammezzato", 0.7, False),
            ("3° piano", 3.0, False),
            ("Piano 5 di 8", 5.0, False),
            ("5° e ultimo", 5.0, True),
            ("Attico 6° piano", 6.0, True),
            ("Mansarda", None, True),
            ("Ultimo piano", None, True),
            ("Quarto piano", 4.0, False),
            ("5 su 5", 5.0, True),
            (None, None, False),
        ],
    )
    def test_normalize_floor(
        self, raw: str | None, expected_floor: float | None, expected_top: bool
    ) -> None:
        floor_num, is_top = normalize_floor(raw)
        assert floor_num == expected_floor
        assert is_top is expected_top

    def test_normalize_ape_class_and_tokens(self) -> None:
        assert normalize_ape_class("Classe A4") == "A4"
        assert normalize_ape_class("g (290 kWh/m2a)") == "G"
        assert normalize_ape_class("B") == "B"
        assert normalize_ape_class("in attesa di certificazione") is None
        assert normalize_text("Città Studi, È bellissimo!") == "citta studi, e bellissimo!"
        toks = tokenize_italian("Splendido trilocale con terrazzo e cantina a Milano")
        assert "terrazzo" in toks
        assert "cantina" in toks
        assert "con" not in toks


# =====================================================================
# 2. DeduplicationEngine tests (blocking, scoring, ALL vetoes, DB)
# =====================================================================


class TestDeduplication:
    def test_cross_portal_identical_auto_merges(self) -> None:
        engine = DeduplicationEngine()
        a = _make_listing(
            portal="immobiliare",
            portal_listing_id="imm-10",
            agency_name="Agenzia Alfa",
            price_eur=450_000.0,
        )
        b = _make_listing(
            portal="idealista",
            portal_listing_id="ide-20",
            url="https://www.idealista.it/immobile/20/",
            agency_name="Agenzia Beta",
            price_eur=440_000.0,
            sqm=93.0,
            lat=45.46270,
            lon=9.18715,
            address_raw="Via Torino, 21",
        )
        assert engine.passes_blocking(a, b) is True
        ps: PairScore = engine.score_pair(a, b)
        assert ps.available_weight >= 0.60
        assert ps.score >= 0.82
        assert ps.can_auto_merge is True
        assert ps.match_type == "auto_merged"
        assert ps.vetoes_applied == []

    def test_blocking_rejects_incompatible_listings(self) -> None:
        engine = DeduplicationEngine()
        sale = _make_listing(contract_type="sale", price_eur=400_000.0)
        rent = _make_listing(contract_type="rent", price_eur=1_500.0)
        assert engine.passes_blocking(sale, rent) is False

        villa = _make_listing(property_type="villa")
        assert engine.passes_blocking(sale, villa) is False

        far = _make_listing(lat=45.55, lon=9.25)
        assert engine.passes_blocking(sale, far) is False

        huge = _make_listing(sqm=160.0)
        assert engine.passes_blocking(sale, huge) is False

        pricy = _make_listing(price_eur=700_000.0)
        assert engine.passes_blocking(sale, pricy) is False

    def test_veto_1_centroid_and_missing_street_never_auto_merges(self) -> None:
        engine = DeduplicationEngine()
        a = _make_listing(
            portal="subito",
            portal_listing_id="sub-1",
            address_raw=None,
            coord_precision="centroid",
            lat=45.4642,
            lon=9.1900,
        )
        b = _make_listing(
            portal="casa",
            portal_listing_id="cas-1",
            address_raw=None,
            coord_precision="centroid",
            lat=45.4642,
            lon=9.1900,
        )
        ps = engine.score_pair(a, b)
        assert ps.score <= 0.75
        assert ps.can_auto_merge is False
        assert "centroid_no_street_cap" in ps.vetoes_applied

    def test_veto_2_distinct_civic_numbers_same_street_capped_055(self) -> None:
        engine = DeduplicationEngine()
        a = _make_listing(portal="immobiliare", portal_listing_id="a1", address_raw="Via Torino 21")
        b = _make_listing(portal="idealista", portal_listing_id="b1", address_raw="Via Torino 25")
        ps = engine.score_pair(a, b)
        assert ps.score <= 0.55
        assert ps.can_auto_merge is False
        assert "distinct_civic_veto" in ps.vetoes_applied

    def test_veto_3_distinct_integer_floors_capped_060(self) -> None:
        engine = DeduplicationEngine()
        a = _make_listing(
            portal="immobiliare",
            portal_listing_id="a1",
            floor_raw="1° piano",
            floor_num=1.0,
        )
        b = _make_listing(
            portal="idealista",
            portal_listing_id="b1",
            floor_raw="4° piano",
            floor_num=4.0,
        )
        ps = engine.score_pair(a, b)
        assert ps.score <= 0.60
        assert ps.can_auto_merge is False
        assert "distinct_floor_veto" in ps.vetoes_applied

    def test_veto_4_same_portal_same_agency_active_capped_075(self) -> None:
        engine = DeduplicationEngine()
        a = _make_listing(
            portal="immobiliare",
            portal_listing_id="dev-unit-1",
            agency_name="Residenza Navigli Srl",
            status="active",
        )
        b = _make_listing(
            portal="immobiliare",
            portal_listing_id="dev-unit-2",
            agency_name="Residenza Navigli Srl",
            status="active",
        )
        ps = engine.score_pair(a, b)
        assert ps.score <= 0.75
        assert ps.can_auto_merge is False
        assert ps.match_type == "possible_duplicate"
        assert "same_portal_same_agency_cap" in ps.vetoes_applied

    def test_complete_linkage_descending_score_prevents_chain_merge(self) -> None:
        """A matches B (floor 2 vs 3), B matches C (floor 3 vs 4), but A vs C (floor 2 vs 4) violates floor veto!"""
        engine = DeduplicationEngine()
        a = _make_listing(
            listing_id=1,
            portal="immobiliare",
            portal_listing_id="a",
            floor_raw="2°",
            floor_num=2.0,
            price_eur=400_000.0,
        )
        b = _make_listing(
            listing_id=2,
            portal="idealista",
            portal_listing_id="b",
            floor_raw="3°",
            floor_num=3.0,
            price_eur=400_000.0,
        )
        c = _make_listing(
            listing_id=3,
            portal="casa",
            portal_listing_id="c",
            floor_raw="4°",
            floor_num=4.0,
            price_eur=405_000.0,
        )
        # Run in both orders to verify determinism
        clusters_1, _ = engine.cluster_in_memory([a, b, c])
        clusters_2, _ = engine.cluster_in_memory([c, a, b])
        # A and C MUST NOT be in the same cluster
        for clusters in (clusters_1, clusters_2):
            for cl in clusters:
                ids = {item.portal_listing_id for item in cl}
                assert not ({"a", "c"} <= ids)
        # Same partition regardless of input ordering
        part_1 = sorted(sorted(x.portal_listing_id for x in cl) for cl in clusters_1)
        part_2 = sorted(sorted(x.portal_listing_id for x in cl) for cl in clusters_2)
        assert part_1 == part_2

    async def test_db_ingest_price_spread_snapshots_and_user_overrides(self, db: Database) -> None:
        engine = DeduplicationEngine(db=db)
        l1 = _make_listing(
            portal="immobiliare",
            portal_listing_id="m-1",
            agency_name="Agenzia Alfa",
            price_eur=460_000.0,
        )
        l2 = _make_listing(
            portal="idealista",
            portal_listing_id="m-2",
            url="https://www.idealista.it/immobile/m-2/",
            agency_name="Agenzia Beta",
            price_eur=440_000.0,
            address_raw="Via Torino, 21",
        )
        clusters = await engine.ingest_listings([l1, l2])
        assert len(clusters) == 1
        c = clusters[0]
        assert c.active_listing_cnt == 2
        assert c.agency_cnt == 2
        assert c.portal_cnt == 2
        assert c.min_price_eur == 440_000.0
        assert c.max_price_eur == 460_000.0
        assert c.price_spread_eur == 20_000.0
        assert c.price_spread_pct == pytest.approx(20_000.0 / 440_000.0 * 100.0, rel=1e-2)

        # Price drop on l1 -> snapshot logged
        l1_drop = _make_listing(
            portal="immobiliare",
            portal_listing_id="m-1",
            agency_name="Agenzia Alfa",
            price_eur=435_000.0,
        )
        clusters_after = await engine.ingest_listings([l1_drop])
        assert len(clusters_after) == 1
        assert clusters_after[0].min_price_eur == 435_000.0
        drops = await db.list_price_drops()
        assert len(drops) == 1
        assert drops[0]["price_delta_eur"] == -25_000.0

        # Idempotent cluster_matches preserving user_split / user_confirmed
        stored = await db.list_listings()
        id_a, id_b = stored[0].listing_id, stored[1].listing_id
        assert id_a is not None and id_b is not None
        await engine.set_user_match_override(id_a, id_b, "user_split")
        match_before = await db.get_match_between(id_a, id_b)
        assert match_before is not None
        assert match_before["match_type"] == "user_split"

        # Re-ingest both listings: user_split MUST be preserved and listings split into 2 clusters!
        clusters_split = await engine.ingest_listings([l1_drop, l2])
        match_after = await db.get_match_between(id_a, id_b)
        assert match_after is not None
        assert match_after["match_type"] == "user_split"
        assert len(clusters_split) == 2

    async def test_mark_removed_and_relisting_detection(self, db: Database) -> None:
        engine = DeduplicationEngine(db=db)
        old_l = _make_listing(
            portal="immobiliare",
            portal_listing_id="old-100",
            agency_name="Agenzia Furba",
            price_eur=450_000.0,
        )
        clusters_1 = await engine.ingest_listings([old_l])
        orig_cluster_id = clusters_1[0].cluster_id

        # Mark old listing as removed
        removed = await engine.mark_listing_removed(
            portal="immobiliare", portal_listing_id="old-100"
        )
        assert removed is True

        # Same agency re-posts the same property with a brand new portal_listing_id
        new_l = _make_listing(
            portal="immobiliare",
            portal_listing_id="new-200",
            url="https://www.immobiliare.it/annunci/200/",
            agency_name="Agenzia Furba",
            price_eur=445_000.0,
        )
        clusters_2 = await engine.ingest_listings([new_l])
        assert len(clusters_2) == 1
        c = clusters_2[0]
        assert c.cluster_id == orig_cluster_id
        assert c.relisting_cnt == 1
        assert len(c.relisting_history) == 1
        assert c.relisting_history[0]["old_price_eur"] == 450_000.0
        assert c.relisting_history[0]["new_price_eur"] == 445_000.0

        # Re-ingesting the same new listing MUST NOT duplicate the relisting history entry
        clusters_3 = await engine.ingest_listings([new_l])
        assert clusters_3[0].relisting_cnt == 1
        assert len(clusters_3[0].relisting_history) == 1

    def test_low_available_weight_never_auto_merges(self) -> None:
        engine = DeduplicationEngine()
        a = Listing(
            portal="subito",
            portal_listing_id="sparse-1",
            url="https://www.subito.it/1",
            contract_type="sale",
            property_type="apartment",
            comune="Milano",
            quartiere="Isola",
            sqm=85.0,
            price_eur=400_000.0,
            rooms=3,
            coord_precision="none",
        )
        b = Listing(
            portal="casa",
            portal_listing_id="sparse-2",
            url="https://www.casa.it/2",
            contract_type="sale",
            property_type="apartment",
            comune="Milano",
            quartiere="Isola",
            sqm=85.0,
            price_eur=400_000.0,
            rooms=3,
            coord_precision="none",
        )
        ps = engine.score_pair(a, b)
        assert ps.available_weight < 0.60
        assert ps.can_auto_merge is False

    async def test_user_confirmed_override_merges_and_persists(self, db: Database) -> None:
        engine = DeduplicationEngine(db=db)
        a = _make_listing(
            portal="subito",
            portal_listing_id="uconf-1",
            address_raw=None,
            coord_precision="centroid",
            lat=45.4642,
            lon=9.1900,
        )
        b = _make_listing(
            portal="casa",
            portal_listing_id="uconf-2",
            address_raw=None,
            coord_precision="centroid",
            lat=45.4642,
            lon=9.1900,
        )
        initial = await engine.ingest_listings([a, b])
        assert len(initial) == 2  # Centroid cap prevents auto-merge

        stored = await db.list_listings()
        id_a, id_b = stored[0].listing_id, stored[1].listing_id
        assert id_a is not None and id_b is not None
        await engine.set_user_match_override(id_a, id_b, "user_confirmed")

        merged = await engine.ingest_listings([a, b])
        assert len(merged) == 1
        match_row = await db.get_match_between(id_a, id_b)
        assert match_row is not None
        assert match_row["match_type"] == "user_confirmed"


# =====================================================================
# 3. Red Flags & APE/EPBD tests
# =====================================================================


class TestRedFlagsAndApe:
    def test_clause_bounded_negation_guard_critical_dc11(self) -> None:
        # MUST trigger OCCUPATO_A_REDDITO despite earlier "non arredato" in prior clause!
        flags = detect_red_flags(
            title="Trilocale in centro",
            description="Appartamento non arredato, attualmente locato con rendita annua.",
        )
        codes = {f.code for f in flags}
        assert "OCCUPATO_A_REDDITO" in codes

        # Also across "ma" / "però" / "tuttavia" / punctuation clause boundaries
        for text in (
            "Immobile non arredato ma attualmente locato a studenti.",
            "Immobile non arredato però locato fino al 2027.",
            "Immobile non arredato; attualmente locato.",
            "Immobile non arredato\nAttualmente locato.",
            "Immobile non arredato, tuttavia locato.",
        ):
            res = detect_red_flags(description=text)
            assert "OCCUPATO_A_REDDITO" in {f.code for f in res}, f"Failed for: {text}"

        # MUST NOT trigger when negated in the SAME clause
        flags_neg = detect_red_flags(
            description="Immobile non locato, libero subito al rogito."
        )
        assert "OCCUPATO_A_REDDITO" not in {f.code for f in flags_neg}

    def test_all_15_red_flag_patterns(self) -> None:
        samples = {
            "NUDA_PROPRIETA": "Vendesi nuda proprietà con usufruttuario ottantenne.",
            "ASTA_GIUDIZIARIA": "Immobile in asta giudiziaria presso il tribunale di Milano.",
            "NON_RESIDENTIAL_CAT": "Loft accatastato A/10 uso ufficio in zona Tortona.",
            "OCCUPATO_A_REDDITO": "Ottimo bilocale a reddito, attualmente affittato.",
            "DIRITTO_SUPERFICIE": "Appartamento in diritto di superficie edilizia convenzionata PEEP.",
            "ABUSO_AGIBILITA": "Presenti lievi difformità catastali da sanare prima del rogito.",
            "SEMINTERRATO_INTERRATO": "Bilocale al piano seminterrato con ingresso indipendente.",
            "NO_ELEVATOR_HIGH_FLOOR": "Luminoso trilocale al 4 piano senza ascensore.",
            "FULL_RENOVATION_EUPHEMISM": "Ampio appartamento da personalizzare allo stato originario.",
            "QUOTA_INDIVISA": "Vendesi quota indivisa pari al 50% dell'immobile.",
            "CENTRAL_HEATING": "Riscaldamento centralizzato con termovalvole.",
            "RINGHIERA_BALLATOIO": "Caratteristica casa di ringhiera vecchia Milano con ballatoio.",
            "BLIND_BATH_OR_DARK": "Bilocale con bagno cieco ed esposizione interna su cortile.",
            "CONDO_WORKS_RISK": "Segnalati lavori straordinari per facciata da rifare.",
            "LONG_POSSESSION": "Immobile libero al rogito tra 12 mesi.",
        }
        for expected_code, text in samples.items():
            floor = 4.0 if expected_code == "NO_ELEVATOR_HIGH_FLOOR" else None
            flags = detect_red_flags(description=text, floor_num=floor)
            codes = {f.code for f in flags}
            assert expected_code in codes, f"Missing {expected_code} for text: {text}"

    def test_negation_guard_avoids_false_positives(self) -> None:
        text = (
            "Appartamento libero subito, non locato, no asta, già affrancato, "
            "nessuna difformità catastale, con ascensore e cantina al piano seminterrato, "
            "lavori straordinari già pagati dal venditore."
        )
        flags = detect_red_flags(description=text, floor_num=4.0, has_elevator=True)
        assert flags == []

    def test_no_elevator_severity_scales_by_floor(self) -> None:
        high = detect_red_flags(description="Senza ascensore", floor_num=4.0)
        med = detect_red_flags(description="Senza ascensore", floor_num=2.0)
        assert high[0].severity == "HIGH"
        assert med[0].severity == "MEDIUM"

    def test_ape_epbd_zone_e_vs_zone_f(self) -> None:
        mi_g = assess_ape_epbd("G", provincia="MI", sqm=100.0)
        so_g = assess_ape_epbd("G", provincia="SO", sqm=100.0)
        mi_a2 = assess_ape_epbd("A2", provincia="MI", sqm=100.0)

        assert mi_g.climatic_zone == "E"
        assert so_g.climatic_zone == "F"
        assert mi_g.epbd_risk_tier == "CRITICAL_43PCT_WORST_STOCK"
        assert mi_g.mutuo_green_eligible is False
        assert mi_a2.mutuo_green_eligible is True
        assert mi_a2.epbd_risk_tier == "COMPLIANT_FUTUREPROOF"
        assert mi_g.est_annual_energy_cost_eur is not None
        assert so_g.est_annual_energy_cost_eur is not None
        assert mi_a2.est_annual_energy_cost_eur is not None
        # Sondrio Zone F costs more than Milan Zone E for same APE & sqm
        assert so_g.est_annual_energy_cost_eur > mi_g.est_annual_energy_cost_eur
        # Class G costs substantially more than Class A2
        assert mi_g.est_annual_energy_cost_eur - mi_a2.est_annual_energy_cost_eur >= 2500.0

        risk = analyze_listing_risks(
            title="Bilocale da personalizzare",
            description="Senza ascensore al 3 piano",
            ape_class="F",
            provincia="MI",
            sqm=80.0,
            floor_num=3.0,
        )
        assert risk.high_count == 2
        assert risk.ape_assessment is not None
        assert risk.ape_assessment.epbd_risk_tier == "HIGH_43PCT_WORST_STOCK"


# =====================================================================
# 4. Financials tests (Registro vs IVA, tan==0, stress test, TCO)
# =====================================================================


class TestFinancials:
    def test_french_mortgage_zero_tan_and_validation(self) -> None:
        assert french_monthly_payment(240_000.0, 0.0, 20) == pytest.approx(1000.0, rel=1e-6)
        assert french_monthly_payment(0.0, 3.5, 25) == 0.0
        # Standard 3% 25yr on 200k ≈ €948.42
        pmt = french_monthly_payment(200_000.0, 3.0, 25)
        assert 945.0 < pmt < 952.0

        with pytest.raises(ValueError):
            french_monthly_payment(100_000.0, 3.0, 0)
        with pytest.raises(ValueError):
            french_monthly_payment(-10_000.0, 3.0, 20)
        with pytest.raises(ValueError):
            french_monthly_payment(100_000.0, -1.0, 20)

    def test_calculate_tco_invalid_inputs_rejected(self) -> None:
        with pytest.raises(ValueError):
            calculate_tco_mortgage(price_eur=0.0)
        with pytest.raises(ValueError):
            calculate_tco_mortgage(price_eur=-100_000.0)
        with pytest.raises(ValueError):
            calculate_tco_mortgage(price_eur=300_000.0, term_years=0)
        with pytest.raises(ValueError):
            calculate_tco_mortgage(price_eur=300_000.0, base_tan_pct=-0.5)

    def test_private_seller_registro_prima_vs_seconda_casa(self) -> None:
        res_prima = calculate_tco_mortgage(
            price_eur=400_000.0,
            prima_casa=True,
            seller_type="private",
            rendita_catastale=1_200.0,
            down_payment_pct=20.0,
            base_tan_pct=3.0,
            term_years=25,
            net_monthly_income=4_500.0,
            condo_fees_monthly=200.0,
            sqm=90.0,
            ape_class="D",
            provincia="MI",
        )
        # Valore catastale = 1200 * 115.5 = 138,600; registro 2% = 2,772
        assert res_prima.valore_catastale == pytest.approx(138_600.0)
        assert res_prima.valore_catastale_estimated is False
        assert res_prima.upfront_breakdown["imposta_registro"] == pytest.approx(2_772.0)
        assert res_prima.upfront_breakdown["imposta_ipotecaria"] == 50.0
        assert res_prima.upfront_breakdown["imposta_catastale"] == 50.0
        # Loan = 320,000 -> imposta sostitutiva 0.25% = 800
        assert res_prima.loan_amount_eur == pytest.approx(320_000.0)
        assert res_prima.upfront_breakdown["imposta_sostitutiva_mutuo"] == pytest.approx(800.0)
        # Agency 3.5% + 22% IVA = 17,080
        assert res_prima.upfront_breakdown["agency_fee_incl_iva"] == pytest.approx(17_080.0)
        # Stress tests: 0, +50, +100, +200, +300 bps
        assert [s["shock_bps"] for s in res_prima.stress_tests] == [0, 50, 100, 200, 300]
        assert res_prima.stress_tests[0]["dti_status"] == "warn"  # ~1517 / 4500 = 33.7% (>30, <=35)
        assert res_prima.stress_tests[-1]["dti_status"] == "fail"  # 6% rate > 35% DTI
        assert res_prima.monthly_breakdown["imu_monthly"] == 0.0
        assert res_prima.tco_10yr_eur > res_prima.tco_5yr_eur > res_prima.tco_1yr_eur

        res_seconda = calculate_tco_mortgage(
            price_eur=400_000.0,
            prima_casa=False,
            seller_type="private",
            rendita_catastale=1_200.0,
            down_payment_pct=20.0,
            base_tan_pct=3.0,
            term_years=25,
            provincia="MI",
        )
        # Valore catastale = 1200 * 126.0 = 151,200; registro 9% = 13,608
        assert res_seconda.valore_catastale == pytest.approx(151_200.0)
        assert res_seconda.upfront_breakdown["imposta_registro"] == pytest.approx(13_608.0)
        # Imposta sostitutiva 2% on 320k = 6,400
        assert res_seconda.upfront_breakdown["imposta_sostitutiva_mutuo"] == pytest.approx(6_400.0)
        # Seconda casa has IMU > 0
        assert res_seconda.monthly_breakdown["imu_monthly"] > 0.0

    def test_estimated_valore_catastale_and_min_1000_registro(self) -> None:
        res = calculate_tco_mortgage(
            price_eur=80_000.0,
            prima_casa=True,
            seller_type="private",
            rendita_catastale=None,
            provincia="MI",
        )
        assert res.valore_catastale_estimated is True
        # 80k * 0.40 = 32k -> 2% = 640 -> clamped to €1,000 minimum!
        assert res.upfront_breakdown["imposta_registro"] == 1000.0

    def test_builder_iva_rates_and_ltv_warning_and_buy_vs_rent(self) -> None:
        prima = calculate_tco_mortgage(
            price_eur=500_000.0,
            prima_casa=True,
            seller_type="builder",
            down_payment_pct=10.0,  # 90% LTV -> warning!
            base_tan_pct=0.0,  # zero TAN safe!
            term_years=25,
            comparable_monthly_rent_eur=2_000.0,
        )
        assert prima.upfront_breakdown["iva"] == pytest.approx(20_000.0)  # 4%
        assert prima.upfront_breakdown["imposta_registro"] == 200.0
        assert prima.upfront_breakdown["imposta_ipotecaria"] == 200.0
        assert prima.upfront_breakdown["imposta_catastale"] == 200.0
        assert prima.ltv_pct == 90.0
        assert prima.ltv_warning is not None
        assert prima.monthly_mortgage_eur == pytest.approx(450_000.0 / 300.0)
        assert prima.buy_vs_rent is not None
        assert prima.buy_vs_rent["gross_rental_yield_pct"] == pytest.approx(4.8)

        seconda = calculate_tco_mortgage(
            price_eur=500_000.0, prima_casa=False, seller_type="builder"
        )
        assert seconda.upfront_breakdown["iva"] == pytest.approx(50_000.0)  # 10%

        luxury = calculate_tco_mortgage(
            price_eur=500_000.0, prima_casa=True, seller_type="builder", is_luxury=True
        )
        assert luxury.upfront_breakdown["iva"] == pytest.approx(110_000.0)  # 22%

    def test_rent_tco_cedolare_secca_vs_ordinario(self) -> None:
        cedolare = calculate_tco_mortgage(
            price_eur=1_500.0,
            contract_type="rent",
            condo_fees_monthly=150.0,
            sqm=70.0,
            ape_class="C",
            cedolare_secca=True,
        )
        assert cedolare.upfront_breakdown["imposta_registro_locazione"] == 0.0
        assert cedolare.upfront_breakdown["cauzione_refundable"] == 4_500.0
        assert cedolare.monthly_all_in_eur > 1_650.0

        ordinario = calculate_tco_mortgage(
            price_eur=1_500.0,
            contract_type="rent",
            cedolare_secca=False,
        )
        assert ordinario.upfront_breakdown["imposta_registro_locazione"] == pytest.approx(180.0)


# =====================================================================
# 5. Scoring, BuyerProfile CRUD & Shortlist tests
# =====================================================================


class TestScoringAndShortlist:
    async def test_buyer_profile_crud_and_scoring(self, db: Database) -> None:
        svc = BuyerIntelligenceService(db)
        profile = build_default_profile(
            profile_id="milano-picky",
            name="Milano Picky Prima Casa",
            contract_type="sale",
            is_default=True,
        )
        profile.hard_rules["max_price_eur"] = 500_000.0
        profile.hard_rules["min_sqm"] = 80.0
        profile.hard_rules["min_ape_class"] = "D"
        profile.hard_rules["require_elevator_above_floor"] = 2
        profile.commute_pois = [{"name": "Ufficio Porta Nuova", "max_min": 25.0, "weight": 1.0}]

        saved = await svc.save_profile(profile)
        assert saved.profile_id == "milano-picky"
        assert (await svc.get_default_profile("sale")).profile_id == "milano-picky"
        assert len(await svc.list_profiles()) == 1

        good_cluster = PropertyCluster(
            cluster_id="clu-good",
            contract_type="sale",
            comune="Milano",
            provincia="MI",
            sqm=95.0,
            rooms=3,
            bathrooms=2,
            floor_num=4.0,
            has_elevator=True,
            ape_class="B",
            heating_type="autonomo",
            min_price_eur=440_000.0,
            max_price_eur=450_000.0,
        )
        ctx = EvaluationContext(
            omi_valuation=OmiValuation(semestre="2026/1", fair_price_ratio=0.92),
            hydro_hazard=HydroHazard(lat=45.46, lon=9.18, risk_tier="low"),
            seismic_hazard=SeismicHazard(zona_sismica="3"),
            neighborhood_audit=NeighborhoodAudit(
                lat=45.46, lon=9.18, quietness_score=84.0, walkability_score=90.0
            ),
            commute_results=CommuteMatrixResult(
                origin_lat=45.46,
                origin_lon=9.18,
                mode="bike",
                legs=[
                    CommuteLeg(
                        destination_name="Ufficio Porta Nuova",
                        destination_lat=45.483,
                        destination_lon=9.190,
                        mode="bike",
                        duration_min=14.0,
                    )
                ],
            ),
        )
        good_score = svc.evaluate_cluster(good_cluster, saved, ctx)
        assert good_score.passed_hard_rules is True
        assert good_score.failed_rules == []
        assert 75.0 <= good_score.composite_score <= 100.0
        assert set(good_score.subscores.keys()) >= {
            "price_vs_omi",
            "quietness",
            "walkability",
            "commute",
            "ape_epbd",
            "hazards",
            "red_flags",
            "building_features",
        }

        # Bad cluster violates price, APE, elevator, and red flag
        bad_cluster = PropertyCluster(
            cluster_id="clu-bad",
            contract_type="sale",
            comune="Milano",
            provincia="MI",
            sqm=70.0,
            floor_num=4.0,
            has_elevator=False,
            ape_class="G",
            min_price_eur=550_000.0,
            red_flags=detect_red_flags(description="Vendesi nuda proprietà"),
        )
        bad_score = svc.evaluate_cluster(bad_cluster, saved)
        assert bad_score.passed_hard_rules is False
        assert bad_score.composite_score == 0.0
        assert len(bad_score.failed_rules) >= 4

        ranked = svc.rank_clusters([bad_cluster, good_cluster], saved, {"clu-good": ctx})
        assert ranked[0].cluster_id == "clu-good"
        assert ranked[1].cluster_id == "clu-bad"

        assert await svc.delete_profile("milano-picky") is True
        assert await svc.get_profile("milano-picky") is None

    async def test_shortlist_crud_and_visit_checklist(self, db: Database) -> None:
        cluster = PropertyCluster(
            cluster_id="clu-short-1",
            contract_type="sale",
            comune="Milano",
            min_price_eur=420_000.0,
        )
        await db.upsert_cluster(cluster)

        svc = BuyerIntelligenceService(db)
        item = await svc.save_to_shortlist(
            "clu-short-1",
            status="shortlisted",
            user_rating=4,
            notes="Ottima luce nel soggiorno",
        )
        assert item.status == "shortlisted"
        assert item.user_rating == 4
        # Default Italian due-diligence checklist automatically populated
        for key in DEFAULT_ITALIAN_VISIT_CHECKLIST:
            assert key in item.visit_checklist
            assert item.visit_checklist[key]["checked"] is False

        # Update status & mark one checklist item done without losing other items
        updated = await svc.save_to_shortlist(
            "clu-short-1",
            status="visited",
            checklist_updates={"ape_valido": True, "verbali_assemblea_2_anni": {"checked": True, "note": "Nessun lavoro deliberato"}},
        )
        assert updated.status == "visited"
        assert updated.visit_checklist["ape_valido"]["checked"] is True
        assert updated.visit_checklist["verbali_assemblea_2_anni"]["checked"] is True
        assert updated.visit_checklist["verbali_assemblea_2_anni"]["note"] == "Nessun lavoro deliberato"
        assert updated.visit_checklist["certificazioni_impianti"]["checked"] is False

        with pytest.raises(ValueError):
            await svc.save_to_shortlist("clu-short-1", user_rating=6)

        listed = await svc.list_shortlist(status="visited")
        assert len(listed) == 1
        assert await svc.remove_from_shortlist("clu-short-1") is True
        assert await svc.get_shortlist_item("clu-short-1") is None

    async def test_shortlist_partial_update_preserves_status(self, db: Database) -> None:
        """CR-7: save_to_shortlist with status=None preserves existing status and defaults new items."""
        await db.upsert_cluster(PropertyCluster(cluster_id="clu-sl-part", comune="Milano"))
        svc = BuyerIntelligenceService(db)

        created = await svc.save_to_shortlist("clu-sl-part", notes="Prima nota")
        assert created.status == "shortlisted"

        visited = await svc.save_to_shortlist("clu-sl-part", status="visited")
        assert visited.status == "visited"

        # Partial update omitting status -> MUST preserve 'visited'!
        updated = await svc.save_to_shortlist("clu-sl-part", user_rating=5, notes="Ottimo")
        assert updated.status == "visited"
        assert updated.user_rating == 5
        assert updated.notes == "Ottimo"


# =====================================================================
# 6. Phase 5 CR-2, CR-3, CR-6 regression tests
# =====================================================================


class TestPhase5IntelligenceRegressions:
    async def test_cr2_ingest_uses_single_override_query_not_n2(
        self, db: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """CR-2: ingest_listings uses O(1) list_user_match_overrides() instead of O(N^2) get_match_between."""
        engine = DeduplicationEngine(db=db)
        a = _make_listing(portal="immobiliare", portal_listing_id="ov-1", address_raw="Via Torino 21")
        b = _make_listing(portal="idealista", portal_listing_id="ov-2", address_raw="Via Torino 21")
        c = _make_listing(
            portal="subito",
            portal_listing_id="ov-3",
            address_raw=None,
            coord_precision="centroid",
            lat=45.4642,
            lon=9.1900,
        )
        d = _make_listing(
            portal="casa",
            portal_listing_id="ov-4",
            address_raw=None,
            coord_precision="centroid",
            lat=45.4642,
            lon=9.1900,
        )
        await engine.ingest_listings([a, b, c, d])
        by_pid = {x.portal_listing_id: x.listing_id for x in await db.list_listings()}
        await engine.set_user_match_override(by_pid["ov-1"], by_pid["ov-2"], "user_split")  # type: ignore[arg-type]
        await engine.set_user_match_override(by_pid["ov-3"], by_pid["ov-4"], "user_confirmed")  # type: ignore[arg-type]

        get_match_calls = 0
        orig_get_match = db.get_match_between

        async def _spy_get_match(id1: int, id2: int) -> dict[str, object] | None:
            nonlocal get_match_calls
            get_match_calls += 1
            return await orig_get_match(id1, id2)

        list_ov_calls = 0
        orig_list_ov = db.list_user_match_overrides

        async def _spy_list_ov() -> list[dict[str, object]]:
            nonlocal list_ov_calls
            list_ov_calls += 1
            return await orig_list_ov()

        monkeypatch.setattr(db, "get_match_between", _spy_get_match)
        monkeypatch.setattr(db, "list_user_match_overrides", _spy_list_ov)

        clusters = await engine.ingest_listings([a, b, c, d])
        assert get_match_calls == 0
        assert list_ov_calls == 1
        # ov-1 and ov-2 split (2 clusters), ov-3 and ov-4 confirmed merged (1 cluster) -> 3 total
        assert len(clusters) == 3

    async def test_cr3_shortlist_preserved_across_cluster_merge(self, db: Database) -> None:
        """CR-3: merging an absorbed shortlisted cluster migrates its shortlist_items row to the survivor."""
        engine = DeduplicationEngine(db=db)
        svc = BuyerIntelligenceService(db)
        a = _make_listing(
            portal="subito",
            portal_listing_id="slm-1",
            address_raw=None,
            coord_precision="centroid",
            lat=45.4642,
            lon=9.1900,
        )
        b = _make_listing(
            portal="casa",
            portal_listing_id="slm-2",
            address_raw=None,
            coord_precision="centroid",
            lat=45.4642,
            lon=9.1900,
        )
        initial = await engine.ingest_listings([a, b])
        assert len(initial) == 2

        # Shortlist the SECOND cluster (which will be absorbed when merged with the first!)
        absorbed_cid = initial[1].cluster_id
        await svc.save_to_shortlist(
            absorbed_cid,
            status="visited",
            user_rating=5,
            notes="Da non perdere dopo merge",
        )

        stored = {x.portal_listing_id: x.listing_id for x in await db.list_listings()}
        await engine.set_user_match_override(stored["slm-1"], stored["slm-2"], "user_confirmed")  # type: ignore[arg-type]

        merged = await engine.ingest_listings([a, b])
        assert len(merged) == 1
        surviving_cid = merged[0].cluster_id
        migrated = await svc.get_shortlist_item(surviving_cid)
        assert migrated is not None
        assert migrated.status == "visited"
        assert migrated.user_rating == 5
        assert migrated.notes == "Da non perdere dopo merge"

    async def test_cr3_relisting_detection_from_expired_listing(self, db: Database) -> None:
        """CR-3: relisting detection checks both status='removed' and status='expired' listings."""
        engine = DeduplicationEngine(db=db)
        old_l = _make_listing(
            portal="immobiliare",
            portal_listing_id="exp-100",
            agency_name="Agenzia Scaduta",
            price_eur=410_000.0,
        )
        c1 = await engine.ingest_listings([old_l])
        orig_cid = c1[0].cluster_id

        ok = await engine.mark_listing_removed(
            portal="immobiliare", portal_listing_id="exp-100", status="expired"
        )
        assert ok is True

        new_l = _make_listing(
            portal="immobiliare",
            portal_listing_id="exp-200",
            url="https://www.immobiliare.it/annunci/exp-200/",
            agency_name="Agenzia Scaduta",
            price_eur=399_000.0,
        )
        c2 = await engine.ingest_listings([new_l])
        assert len(c2) == 1
        assert c2[0].cluster_id == orig_cid
        assert c2[0].relisting_cnt == 1
        assert c2[0].relisting_history[0]["old_price_eur"] == 410_000.0
        assert c2[0].relisting_history[0]["new_price_eur"] == 399_000.0

    def test_cr6_non_residential_cat_false_positives_and_true_positives(self) -> None:
        """CR-6: box/cantina appurtenances & 'scala C 2° piano' do not trigger NON_RESIDENTIAL_CAT."""
        for safe_text in (
            "Trilocale con box C/6 incluso nel prezzo.",
            "Appartamento luminoso con cantina C/2 di pertinenza.",
            "Bilocale scala C 2° piano con ascensore.",
            "Quadrilocale edificio C 3° piano ristrutturato.",
            "Incluso garage C/6 e solaio C/2.",
            "Posto auto C/6 e autorimessa C/6 nel cortile.",
        ):
            codes = {f.code for f in detect_red_flags(description=safe_text)}
            assert "NON_RESIDENTIAL_CAT" not in codes, f"False positive for: {safe_text}"

        for risky_text in (
            "Loft accatastato come ufficio A/10 in zona Navigli.",
            "Spazio categoria C/2 uso abitativo completamente ristrutturato.",
            "Immobile accatastato C/2 al piano terra.",
            "Open space cat. C3 in cortile interno.",
        ):
            codes = {f.code for f in detect_red_flags(description=risky_text)}
            assert "NON_RESIDENTIAL_CAT" in codes, f"Missed true positive for: {risky_text}"

    def test_crr1_appurtenance_suppression_scoped_to_c_cat_span_only(self) -> None:
        """CR-R1: appurtenance suppression applies strictly to its own C/[236] span, never clause-wide."""
        for risky_text in (
            "Loft A/10 con box C/6 incluso",
            "Locale uso ufficio con cantina C/2",
            "Immobile accatastato come laboratorio con box C/6",
            "Open space C/3 con box C/6",
            "Loft accatastato C/2 (cantina)",
            "Box C/6 e laboratorio C/3",
        ):
            codes = {f.code for f in detect_red_flags(description=risky_text)}
            assert "NON_RESIDENTIAL_CAT" in codes, f"CR-R1 missed true positive for: {risky_text}"

        for safe_text in (
            "Appartamento trilocale con box C/6 incluso e cantina C/2",
            "Scala C 2° piano",
        ):
            codes = {f.code for f in detect_red_flags(description=safe_text)}
            assert "NON_RESIDENTIAL_CAT" not in codes, f"CR-R1 false positive for: {safe_text}"

