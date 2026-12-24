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
        assert id_a is not None
        assert id_b is not None
        await engine.set_user_match_override(id_a, id_b, "user_split")
        pair = (min(id_a, id_b), max(id_a, id_b))
        overrides_before = {
            (r["listing_id_a"], r["listing_id_b"]): r["match_type"]
            for r in await db.list_user_match_overrides()
        }
        assert overrides_before.get(pair) == "user_split"

        # Re-ingest both listings: user_split MUST be preserved and listings split into 2 clusters!
        clusters_split = await engine.ingest_listings([l1_drop, l2])
        overrides_after = {
            (r["listing_id_a"], r["listing_id_b"]): r["match_type"]
            for r in await db.list_user_match_overrides()
        }
        assert overrides_after.get(pair) == "user_split"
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
        assert id_a is not None
        assert id_b is not None
        await engine.set_user_match_override(id_a, id_b, "user_confirmed")

        merged = await engine.ingest_listings([a, b])
        assert len(merged) == 1
        matches = await db.get_cluster_matches(merged[0].cluster_id)
        match_row = next(
            (m for m in matches if {m["listing_id_a"], m["listing_id_b"]} == {id_a, id_b}),
            None,
        )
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

        with pytest.raises(ValueError, match="term_years"):
            french_monthly_payment(100_000.0, 3.0, 0)
        with pytest.raises(ValueError, match="principal"):
            french_monthly_payment(-10_000.0, 3.0, 20)
        with pytest.raises(ValueError, match="tan_pct"):
            french_monthly_payment(100_000.0, -1.0, 20)

    def test_calculate_tco_invalid_inputs_rejected(self) -> None:
        with pytest.raises(ValueError, match="price_eur"):
            calculate_tco_mortgage(price_eur=0.0)
        with pytest.raises(ValueError, match="price_eur"):
            calculate_tco_mortgage(price_eur=-100_000.0)
        with pytest.raises(ValueError, match="term_years"):
            calculate_tco_mortgage(price_eur=300_000.0, term_years=0)
        with pytest.raises(ValueError, match="base_tan_pct"):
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

        with pytest.raises(ValueError, match="user_rating"):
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

        assert not hasattr(db, "get_match_between")

        list_ov_calls = 0
        orig_list_ov = db.list_user_match_overrides

        async def _spy_list_ov() -> list[dict[str, object]]:
            nonlocal list_ov_calls
            list_ov_calls += 1
            return await orig_list_ov()

        monkeypatch.setattr(db, "list_user_match_overrides", _spy_list_ov)

        clusters = await engine.ingest_listings([a, b, c, d])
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


# =====================================================================
# 7. Deep Audit Wave 2 regression tests (PI-1..PI-21, DRIFT-2/4/6)
# =====================================================================


class TestDeepAuditWave2Intelligence:
    def test_pi1_a10_non_residential_guarded_against_distance_prose(self) -> None:
        for safe in (
            "Trilocale luminoso a 10 minuti dalla metro",
            "Bilocale ristrutturato a 10 passi dal parco Sempione",
            "Quadrilocale a 10 km da Bergamo",
        ):
            codes = {f.code for f in detect_red_flags(description=safe)}
            assert "NON_RESIDENTIAL_CAT" not in codes, f"PI-1 false positive: {safe}"

        for risky in (
            "Loft A/10 in zona Tortona",
            "Ufficio A10 con ingresso indipendente",
            "Spazio accatastato come a 10 al piano terra",
            "Immobile cat. A10 trasformabile",
            "Categoria A/10 uso ufficio",
        ):
            codes = {f.code for f in detect_red_flags(description=risky)}
            assert "NON_RESIDENTIAL_CAT" in codes, f"PI-1 missed true positive: {risky}"

    def test_pi2_tribunale_location_vs_auction_context(self) -> None:
        for safe in (
            "Trilocale luminoso in zona Tribunale",
            "Appartamento in vendita vicino al Tribunale di Milano",
            "Bilocale signorile a due passi dal Tribunale",
        ):
            codes = {f.code for f in detect_red_flags(description=safe)}
            assert "ASTA_GIUDIZIARIA" not in codes, f"PI-2 false positive: {safe}"

        for risky in (
            "Vendita senza incanto presso il Tribunale di Milano",
            "Tribunale di Bergamo - procedura esecutiva R.G.E. 123/2025",
            "Lotto unico Tribunale di Brescia",
            "Immobile in asta giudiziaria",
        ):
            codes = {f.code for f in detect_red_flags(description=risky)}
            assert "ASTA_GIUDIZIARIA" in codes, f"PI-2 missed true positive: {risky}"

    def test_pi11_clause_split_excl_qmark_and_occupato_negations(self) -> None:
        for risky in (
            "Immobile non arredato! Attualmente locato con rendita.",
            "Non arredato? Attualmente locato fino al 2028.",
            "Ottimo bilocale a reddito con inquilino referenziato.",
        ):
            codes = {f.code for f in detect_red_flags(description=risky)}
            assert "OCCUPATO_A_REDDITO" in codes, f"PI-11 missed: {risky}"

        for safe in (
            "Ottimo appartamento da mettere a reddito in zona università",
            "Ideale per la messa a reddito",
            "Perfetto per essere messo a reddito",
            "Immobile attualmente occupato dal proprietario, libero al rogito",
            "Casa occupata dai proprietari",
        ):
            codes = {f.code for f in detect_red_flags(description=safe)}
            assert "OCCUPATO_A_REDDITO" not in codes, f"PI-11 false positive: {safe}"

    def test_pi3_pi6_pi7_drift4_canonical_shared_utils_delegation(self) -> None:
        from case_lombardia_mcp.portals.base import (
            ENERGY_CLASS_ORDER as PORTAL_APE_ORDER,
        )
        from case_lombardia_mcp.portals.base import (
            normalize_energy_class,
            parse_floor_info,
        )
        from case_lombardia_mcp.shared_utils import (
            ENERGY_CLASS_ORDER as CANON_APE_ORDER,
        )

        assert PORTAL_APE_ORDER is CANON_APE_ORDER
        assert normalize_floor("-1") == (-1.0, False)
        assert parse_floor_info("-1") == (-1.0, False)
        assert normalize_floor(True) == (None, False)
        assert parse_floor_info(True) == (None, False)
        assert normalize_floor("Attico con terrazzo") == (None, True)
        assert parse_floor_info("Attico con terrazzo") == (None, True)
        assert normalize_floor("Ammezzato") == (0.7, False)
        assert parse_floor_info("Ammezzato") == (0.7, False)
        assert normalize_floor("5 su 5") == (5.0, True)
        assert parse_floor_info("5 su 5") == (5.0, True)

        assert normalize_ape_class("A+") == "A2"
        assert normalize_energy_class("A+") == "A2"
        assert normalize_ape_class("Da redigere a cura del venditore") is None
        assert normalize_energy_class("Da redigere a cura del venditore") is None

        engine = DeduplicationEngine()
        raw_l = _make_listing(floor_raw="5 su 5", floor_num=5.0, is_top_floor=False, ape_class="A+")
        norm_l, _, _ = engine._normalize_listing_in_place(raw_l)
        assert norm_l.floor_num == 5.0
        assert norm_l.is_top_floor is True
        assert norm_l.ape_class == "A2"

    async def test_pi8_dedup_pagination_split_merge_and_initial_min_price(
        self, db: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        engine = DeduplicationEngine(db=db)

        # 1. Simultaneous split + merge MUST NOT steal surviving cluster data:
        # Initially C1=[A] and C2=[C, D] (with shortlist on C2).
        # Then split(C, D) + confirm(A, C) -> Group 0=[A, C] has candidate_cids=[C1, C2] and picks C1,
        # while Group 1=[D] picks C2. C2 survives and MUST NOT be absorbed/deleted by C1!
        la = _make_listing(
            portal="immobiliare", portal_listing_id="sm-a", address_raw="Via Torino 21", price_eur=400_000.0
        )
        lc = _make_listing(
            portal="casa",
            portal_listing_id="sm-c",
            address_raw="Via Roma 10",
            lat=45.4750,
            lon=9.2100,
            price_eur=500_000.0,
        )
        ld = _make_listing(
            portal="subito",
            portal_listing_id="sm-d",
            address_raw="Via Roma 10",
            lat=45.4750,
            lon=9.2100,
            price_eur=505_000.0,
        )
        c_init = await engine.ingest_listings([la, lc, ld])
        assert len(c_init) == 2

        by_pid = {x.portal_listing_id: x for x in await db.list_listings()}
        cid_a = by_pid["sm-a"].cluster_id
        cid_cd = by_pid["sm-c"].cluster_id
        assert cid_a is not None
        assert cid_cd is not None
        assert cid_a != cid_cd

        svc = BuyerIntelligenceService(db)
        await svc.save_to_shortlist(cid_cd, notes="Keep on D cluster")

        await engine.set_user_match_override(by_pid["sm-c"].listing_id, by_pid["sm-d"].listing_id, "user_split")  # type: ignore[arg-type]
        await engine.set_user_match_override(by_pid["sm-a"].listing_id, by_pid["sm-c"].listing_id, "user_confirmed")  # type: ignore[arg-type]

        await engine.ingest_listings([la, lc, ld])
        after = {x.portal_listing_id: x for x in await db.list_listings()}
        assert after["sm-a"].cluster_id == cid_a
        assert after["sm-c"].cluster_id == cid_a
        assert after["sm-d"].cluster_id == cid_cd
        assert await db.get_cluster(cid_cd, include_listings=False) is not None
        sl_cd = await svc.get_shortlist_item(cid_cd)
        assert sl_cd is not None
        assert sl_cd.notes == "Keep on D cluster"

        # 2. Pagination loads beyond a small page_size without silently dropping listings
        orig_load = engine._load_all_listings

        async def _small_page_load(**kwargs: object) -> list[Listing]:
            kwargs["page_size"] = 2
            return await orig_load(**kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(engine, "_load_all_listings", _small_page_load)
        le = _make_listing(
            portal="manual",
            portal_listing_id="sm-e",
            address_raw="Via Brera 5",
            lat=45.4720,
            lon=9.1880,
            price_eur=620_000.0,
        )
        res_e = await engine.ingest_listings([le])
        assert len(res_e) == 1
        assert len(await db.list_listings(status="active", contract_type="sale")) == 4

        # 3. Absorbed cluster initial_min_price preserved on merge when survivor had None
        p_none = _make_listing(
            portal="subito",
            portal_listing_id="imp-1",
            address_raw=None,
            coord_precision="centroid",
            lat=45.5100,
            lon=9.1500,
            price_eur=None,
        )
        p_init = _make_listing(
            portal="casa",
            portal_listing_id="imp-2",
            address_raw=None,
            coord_precision="centroid",
            lat=45.5100,
            lon=9.1500,
            price_eur=480_000.0,
        )
        await engine.ingest_listings([p_none, p_init])
        # Price drops on imp-2 from 480k to 440k (its cluster still has initial_min_price=480k)
        p_drop = p_init.model_copy(update={"price_eur": 440_000.0})
        await engine.ingest_listings([p_drop])
        stored2 = {x.portal_listing_id: x for x in await db.list_listings()}
        await engine.set_user_match_override(
            stored2["imp-1"].listing_id,  # type: ignore[arg-type]
            stored2["imp-2"].listing_id,  # type: ignore[arg-type]
            "user_confirmed",
        )
        merged = await engine.ingest_listings([p_none, p_drop])
        assert len(merged) == 1
        assert merged[0].min_price_eur == 440_000.0
        assert merged[0].initial_min_price == 480_000.0

    def test_pi9_blocking_rejects_provincia_mismatch_and_unanchored_street(self) -> None:
        engine = DeduplicationEngine()
        a_mi = _make_listing(
            portal="immobiliare",
            portal_listing_id="p9-1",
            provincia="MI",
            comune="Milano",
            address_raw="Via Roma 10",
            lat=None,
            lon=None,
            coord_precision="none",
        )
        b_bg = _make_listing(
            portal="idealista",
            portal_listing_id="p9-2",
            provincia="BG",
            comune=None,
            address_raw="Via Roma 10",
            lat=None,
            lon=None,
            coord_precision="none",
        )
        assert engine.passes_blocking(a_mi, b_bg) is False

        # Even with close coordinates, distinct provinces must be rejected
        a_mi_geo = a_mi.model_copy(update={"lat": 45.55, "lon": 9.50, "coord_precision": "exact"})
        b_bg_geo = b_bg.model_copy(update={"lat": 45.55, "lon": 9.50, "coord_precision": "exact"})
        assert engine.passes_blocking(a_mi_geo, b_bg_geo) is False

        # Missing coords + missing comune + missing provincia -> street-only MUST NOT block-pass
        no_geo_1 = a_mi.model_copy(update={"comune": None, "provincia": None})
        no_geo_2 = b_bg.model_copy(update={"comune": None, "provincia": None})
        assert engine.passes_blocking(no_geo_1, no_geo_2) is False

        # Missing coords + one missing comune + SAME provincia + same street -> allowed
        same_prov = b_bg.model_copy(update={"provincia": "MI", "comune": None})
        assert engine.passes_blocking(a_mi, same_prov) is True

    def test_pi12_pi13_financials_finite_overflow_safe_and_exact_irpef(self) -> None:
        import math

        # Overflow-safe French mortgage for huge term_years / tan_pct
        pmt_huge = french_monthly_payment(200_000.0, 50.0, 1000)
        assert math.isfinite(pmt_huge)
        assert pmt_huge > 0

        # NaN/inf rejected across all numeric inputs
        for bad_kw in (
            {"condo_fees_monthly": float("nan")},
            {"renovation_capex_eur": float("inf")},
            {"down_payment_pct": float("nan")},
            {"down_payment_eur": float("nan")},
            {"rendita_catastale": float("nan")},
            {"sqm": float("nan")},
            {"annual_energy_cost_eur": float("nan")},
            {"agency_fee_pct": float("nan")},
            {"net_monthly_income": float("nan")},
            {"istruttoria_eur": float("nan")},
            {"perizia_eur": float("nan")},
            {"scoppio_incendio_eur": float("nan")},
            {"maintenance_rate_pct": float("nan")},
            {"tari_annual_eur": float("nan")},
            {"imu_rate_pct": float("nan")},
            {"comparable_monthly_rent_eur": float("nan")},
        ):
            with pytest.raises(ValueError, match="finite"):
                calculate_tco_mortgage(price_eur=300_000.0, **bad_kw)  # type: ignore[arg-type]

        # Exact per-year IRPEF schedule: 5-year mortgage has ZERO mortgage & ZERO IRPEF rebate in yrs 6..10
        res_5yr = calculate_tco_mortgage(
            price_eur=250_000.0,
            prima_casa=True,
            down_payment_pct=20.0,
            base_tan_pct=4.0,
            term_years=5,
            condo_fees_monthly=0.0,
            annual_energy_cost_eur=0.0,
            maintenance_rate_pct=0.0,
            tari_annual_eur=0.0,
            comparable_monthly_rent_eur=1_200.0,
            equity_opportunity_rate_pct=0.0,
        )
        # Years 6..10 have zero ongoing non-mortgage costs, zero mortgage, and MUST have zero IRPEF rebate!
        assert res_5yr.tco_10yr_eur == pytest.approx(res_5yr.tco_5yr_eur, abs=0.01)
        assert res_5yr.buy_vs_rent is not None
        assert res_5yr.buy_vs_rent["buy_unrecoverable_10yr_eur"] == pytest.approx(
            res_5yr.buy_vs_rent["buy_unrecoverable_5yr_eur"], abs=0.01
        )

    async def test_pi21_drift2_drift6_scoring_and_shortlist(self, db: Database) -> None:
        svc = BuyerIntelligenceService(db)

        # DRIFT-6: saving nonexistent cluster raises ValueError instead of sqlite3.IntegrityError
        with pytest.raises(ValueError, match="not found"):
            await svc.save_to_shortlist("clu-does-not-exist")

        await db.upsert_cluster(PropertyCluster(cluster_id="clu-pi21", comune="Milano"))

        # PI-21: bool rejected as user_rating
        with pytest.raises(ValueError, match="user_rating"):
            await svc.save_to_shortlist("clu-pi21", user_rating=True)  # type: ignore[arg-type]

        # PI-21: string note preserves existing checklist label
        sl = await svc.save_to_shortlist(
            "clu-pi21",
            checklist_updates={"ape_valido": "Verificato CENED #9988"},
        )
        assert sl.visit_checklist["ape_valido"]["label"] == DEFAULT_ITALIAN_VISIT_CHECKLIST["ape_valido"]["label"]
        assert sl.visit_checklist["ape_valido"]["note"] == "Verificato CENED #9988"

        # DRIFT-2 / PI-21: financial_ctx.max_dti_pct fallback works on default profile
        prof = build_default_profile(contract_type="sale")
        assert prof.hard_rules["max_dti_pct"] is None
        assert prof.financial_ctx["max_dti_pct"] == 33.0
        tco = calculate_tco_mortgage(
            price_eur=400_000.0,
            down_payment_pct=20.0,
            base_tan_pct=3.5,
            term_years=25,
            net_monthly_income=3_000.0,  # DTI > 50%
        )
        cl = PropertyCluster(cluster_id="clu-pi21", comune="Milano", min_price_eur=400_000.0)
        sc_dti = svc.evaluate_cluster(cl, prof, EvaluationContext(tco_summary=tco))
        assert sc_dti.passed_hard_rules is False
        assert any("max_dti_pct" in r for r in sc_dti.failed_rules)

        # PI-21: case-insensitive max_hydro_risk
        prof.hard_rules["max_hydro_risk"] = "MODERATE"
        sc_hydro = svc.evaluate_cluster(
            cl,
            prof,
            EvaluationContext(hydro_hazard=HydroHazard(lat=45.46, lon=9.18, risk_tier="high")),
        )
        assert sc_hydro.passed_hard_rules is False
        assert any("max_hydro_risk" in r for r in sc_hydro.failed_rules)

        # PI-21: custom non-empty soft_weights does NOT inject omitted default weights
        custom_prof = build_default_profile(contract_type="sale")
        custom_prof.soft_weights = {"price_vs_omi": 100.0}
        omi_ctx = EvaluationContext(omi_valuation=OmiValuation(semestre="2026/1", fair_price_ratio=0.80))
        # price_vs_omi score for 0.80 is 100.0, while red_flags with penalty would lower score if injected
        cl_with_flag = PropertyCluster(
            cluster_id="clu-pi21-w",
            comune="Milano",
            red_flags=detect_red_flags(description="Riscaldamento centralizzato"),
        )
        sc_custom = svc.evaluate_cluster(cl_with_flag, custom_prof, omi_ctx)
        assert sc_custom.passed_hard_rules is True
        assert sc_custom.composite_score == 100.0

    async def test_r2_2_newer_survivor_cluster_absorbs_older_initial_min_price(
        self, db: Database
    ) -> None:
        """R2-2: Newer priced survivor absorbing an older priced cluster adopts its older initial_min_price."""
        import sqlite3

        engine = DeduplicationEngine(db=db)

        # 1. Ingest newer priced listing FIRST so it gets smaller listing_id and becomes survivor on merge
        newer_l = _make_listing(
            portal="idealista",
            portal_listing_id="r2-2-newer",
            url="https://www.idealista.it/immobile/r2-2-newer/",
            address_raw=None,
            coord_precision="centroid",
            price_eur=400_000.0,
        )
        new_clusters = await engine.ingest_listings([newer_l])
        assert len(new_clusters) == 1
        newer_cid = new_clusters[0].cluster_id
        assert new_clusters[0].initial_min_price == pytest.approx(400_000.0)

        # 2. Ingest older priced listing SECOND (e.g. historical import) and backdate its timestamps
        older_l = _make_listing(
            portal="subito",
            portal_listing_id="r2-2-older",
            url="https://www.subito.it/appartamenti/r2-2-older.htm",
            address_raw=None,
            coord_precision="centroid",
            price_eur=480_000.0,
        )
        old_clusters = await engine.ingest_listings([older_l])
        assert len(old_clusters) == 1
        older_cid = old_clusters[0].cluster_id
        assert newer_cid != older_cid
        assert old_clusters[0].initial_min_price == pytest.approx(480_000.0)

        old_ts = "2026-01-01T00:00:00.000000+00:00"
        conn = sqlite3.connect(db.db_path)
        try:
            conn.execute(
                "UPDATE property_clusters SET earliest_seen_at = ? WHERE cluster_id = ?",
                (old_ts, older_cid),
            )
            conn.execute(
                "UPDATE listings SET first_seen_at = ? WHERE portal_listing_id = ?",
                (old_ts, "r2-2-older"),
            )
            conn.commit()
        finally:
            conn.close()

        # 3. Confirm match so newer survivor cluster absorbs the older cluster
        stored = await db.list_listings()
        by_pid = {item.portal_listing_id: item.listing_id for item in stored}
        older_lid = by_pid["r2-2-older"]
        newer_lid = by_pid["r2-2-newer"]
        assert older_lid is not None
        assert newer_lid is not None
        await engine.set_user_match_override(newer_lid, older_lid, "user_confirmed")

        merged = await engine.ingest_listings([newer_l])
        assert len(merged) == 1
        assert merged[0].cluster_id == newer_cid

        reloaded = await db.get_cluster(newer_cid, include_listings=False)
        assert reloaded is not None
        assert reloaded.earliest_seen_at == "2026-01-01T00:00:00.000000+00:00"
        assert reloaded.initial_min_price == pytest.approx(480_000.0)

        # 4. Subsequent price drop on the surviving cluster must preserve 480_000 initial_min_price
        dropped_newer = newer_l.model_copy(update={"price_eur": 385_000.0})
        await engine.ingest_listings([dropped_newer])
        after_drop = await db.get_cluster(newer_cid, include_listings=False)
        assert after_drop is not None
        assert after_drop.min_price_eur == pytest.approx(385_000.0)
        assert after_drop.initial_min_price == pytest.approx(480_000.0)


# =====================================================================
# 8. Round 3 Audit Wave 2 regression tests (R3P-1..4, R3P-8..9, R3P-12, R3P-14..16, R3D-8..9)
# =====================================================================


class TestRound3AuditWave2Intelligence:
    def test_r3p1_evaluate_cluster_aggregates_active_listing_red_flags(self, db: Database) -> None:
        svc = BuyerIntelligenceService(db)
        prof = build_default_profile(contract_type="sale")

        active_nuda = _make_listing(
            portal_listing_id="r3p1-active",
            status="active",
            red_flags=detect_red_flags(description="Vendesi nuda proprietà"),
        )
        removed_asta = _make_listing(
            portal_listing_id="r3p1-removed",
            status="removed",
            red_flags=detect_red_flags(description="Immobile in asta giudiziaria"),
        )
        # Cluster itself has red_flags=[] (e.g., constructed directly without hydration)
        cl = PropertyCluster(
            cluster_id="clu-r3p1",
            contract_type="sale",
            comune="Milano",
            min_price_eur=350_000.0,
            listings=[active_nuda, removed_asta],
            red_flags=[],
        )
        score = svc.evaluate_cluster(cl, prof)
        assert score.passed_hard_rules is False
        assert any("NUDA_PROPRIETA" in r for r in score.failed_rules)
        assert not any("ASTA_GIUDIZIARIA" in r for r in score.failed_rules)

    async def test_r3p2_r3d8_reingest_status_or_contract_change_updates_cluster_and_cap(
        self, db: Database
    ) -> None:
        engine = DeduplicationEngine(db=db)
        l1 = _make_listing(
            portal="immobiliare",
            portal_listing_id="r3p2-1",
            price_eur=460_000.0,
            address_raw="Via Torino 21, 20123 Milano",
        )
        l2 = _make_listing(
            portal="idealista",
            portal_listing_id="r3p2-2",
            url="https://www.idealista.it/immobile/r3p2-2/",
            agency_name="Agenzia Beta",
            price_eur=440_000.0,
            address_raw="Via Torino 21, 20123 Milano",
        )
        c_init = await engine.ingest_listings([l1, l2])
        assert len(c_init) == 1
        cid = c_init[0].cluster_id
        assert c_init[0].cap == "20123"
        assert c_init[0].active_listing_cnt == 2
        assert c_init[0].price_spread_eur == 20_000.0

        # Re-ingest l2 with status="removed" -> cluster MUST recompute counts & prices!
        l2_rem = l2.model_copy(update={"status": "removed"})
        await engine.ingest_listings([l2_rem])
        after_one_rem = await db.get_cluster(cid, include_listings=True)
        assert after_one_rem is not None
        assert after_one_rem.active_listing_cnt == 1
        assert after_one_rem.min_price_eur == 460_000.0
        assert after_one_rem.max_price_eur == 460_000.0
        assert after_one_rem.price_spread_eur == 0.0

        # Re-ingest l1 as status="expired" -> cluster left with 0 active listings MUST zero counts!
        l1_exp = l1.model_copy(update={"status": "expired"})
        await engine.ingest_listings([l1_exp])
        after_zero = await db.get_cluster(cid, include_listings=True)
        assert after_zero is not None
        assert after_zero.active_listing_cnt == 0
        assert after_zero.agency_cnt == 0
        assert after_zero.portal_cnt == 0

        # Contract type change: sale -> rent leaves old sale cluster zeroed and creates new rent cluster
        l3 = _make_listing(
            portal="casa",
            portal_listing_id="r3p2-3",
            url="https://www.casa.it/immobili/r3p2-3/",
            address_raw="Via Brera 10, 20121 Milano",
            lat=45.4725,
            lon=9.1882,
            contract_type="sale",
            price_eur=500_000.0,
        )
        c3 = await engine.ingest_listings([l3])
        old_sale_cid = c3[0].cluster_id
        l3_rent = l3.model_copy(update={"contract_type": "rent", "price_eur": 2_200.0})
        c3_rent = await engine.ingest_listings([l3_rent])
        assert len(c3_rent) >= 1
        rent_cl = next(c for c in c3_rent if c.contract_type == "rent")
        assert rent_cl.cluster_id != old_sale_cid
        assert rent_cl.cap == "20121"
        old_sale_reloaded = await db.get_cluster(old_sale_cid, include_listings=False)
        assert old_sale_reloaded is not None
        assert old_sale_reloaded.active_listing_cnt == 0
        assert old_sale_reloaded.agency_cnt == 0
        assert old_sale_reloaded.portal_cnt == 0

    async def test_r3p3_relisted_status_no_duplicate_relistings_and_no_cluster_theft(
        self, db: Database
    ) -> None:
        engine = DeduplicationEngine(db=db)
        old_l = _make_listing(
            portal="immobiliare",
            portal_listing_id="r3p3-old",
            agency_name="Agenzia Alfa",
            price_eur=450_000.0,
        )
        c1 = await engine.ingest_listings([old_l])
        orig_cid = c1[0].cluster_id
        assert await engine.mark_listing_removed(portal="immobiliare", portal_listing_id="r3p3-old")

        # Two brand-new listings arrive in the same batch matching old_l -> AT MOST ONE relisting fires!
        new_1 = _make_listing(
            portal="immobiliare",
            portal_listing_id="r3p3-new-1",
            url="https://www.immobiliare.it/annunci/r3p3-new-1/",
            agency_name="Agenzia Alfa",
            price_eur=445_000.0,
        )
        new_2 = _make_listing(
            portal="idealista",
            portal_listing_id="r3p3-new-2",
            url="https://www.idealista.it/immobile/r3p3-new-2/",
            agency_name="Agenzia Beta",
            price_eur=445_000.0,
        )
        c2 = await engine.ingest_listings([new_1, new_2])
        assert len(c2) == 1
        assert c2[0].cluster_id == orig_cid
        assert c2[0].relisting_cnt == 1

        # Old listing MUST be transitioned to status="relisted" in DB!
        old_row = await db.get_listing_by_portal_id("immobiliare", "r3p3-old")
        assert old_row is not None
        assert old_row["status"] == "relisted"

        # A third new listing arriving in a later batch MUST NOT trigger a phantom 2nd relisting from r3p3-old
        new_3 = _make_listing(
            portal="casa",
            portal_listing_id="r3p3-new-3",
            url="https://www.casa.it/immobili/r3p3-new-3/",
            agency_name="Agenzia Gamma",
            price_eur=445_000.0,
        )
        c3 = await engine.ingest_listings([new_3])
        assert c3[0].relisting_cnt == 1

        # Pass 1 theft guard: relisting tcid actively owned by another group MUST NOT be stolen!
        s_keep = _make_listing(
            portal="immobiliare",
            portal_listing_id="r3p3-keep",
            url="https://www.immobiliare.it/annunci/r3p3-keep/",
            address_raw="Via Dante 10",
            lat=45.4660,
            lon=9.1850,
            agency_name="Agenzia Uno",
            price_eur=500_000.0,
            floor_num=2.0,
            floor_raw="2° piano",
        )
        s_rem = _make_listing(
            portal="idealista",
            portal_listing_id="r3p3-rem",
            url="https://www.idealista.it/immobile/r3p3-rem/",
            address_raw="Via Dante 10",
            lat=45.4660,
            lon=9.1850,
            agency_name="Agenzia Due",
            price_eur=500_000.0,
            floor_num=3.0,
            floor_raw="3° piano",
        )
        c_pair = await engine.ingest_listings([s_keep, s_rem])
        assert len(c_pair) == 1
        owned_cid = c_pair[0].cluster_id
        assert await engine.mark_listing_removed(portal="idealista", portal_listing_id="r3p3-rem")

        # New listing on floor 4 matches s_rem (floor 3, diff=1) as relisting (tcid=owned_cid),
        # but is vetoed against s_keep (floor 2 vs 4, diff=2) -> distinct groups!
        s_relist_f4 = _make_listing(
            portal="casa",
            portal_listing_id="r3p3-f4",
            url="https://www.casa.it/immobili/r3p3-f4/",
            address_raw="Via Dante 10",
            lat=45.4660,
            lon=9.1850,
            agency_name="Agenzia Tre",
            price_eur=500_000.0,
            floor_num=4.0,
            floor_raw="4° piano",
        )
        await engine.ingest_listings([s_relist_f4])
        by_pid = {x.portal_listing_id: x for x in await db.list_listings()}
        # s_keep MUST keep owned_cid and s_relist_f4 gets a different cluster_id!
        assert by_pid["r3p3-keep"].cluster_id == owned_cid
        assert by_pid["r3p3-f4"].cluster_id != owned_cid

    async def test_r3p14_relisting_blocking_first_and_no_dangling_possible_duplicates(
        self, db: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        engine = DeduplicationEngine(db=db)
        # Ingest 3 far-apart removed listings so none pass blocking with new_l
        for idx, (lat, lon) in enumerate([(45.70, 9.66), (45.54, 10.21), (45.81, 9.08)]):
            rem = _make_listing(
                portal="immobiliare",
                portal_listing_id=f"far-rem-{idx}",
                url=f"https://www.immobiliare.it/annunci/far-rem-{idx}/",
                address_raw=f"Via Lontana {idx + 1}",
                comune=f"Citta{idx}",
                lat=lat,
                lon=lon,
            )
            await engine.ingest_listings([rem])
            await engine.mark_listing_removed(portal="immobiliare", portal_listing_id=f"far-rem-{idx}")

        # Spy on DB get_listing_by_portal_id during Step 2 relisting loop
        orig_get = db.get_listing_by_portal_id
        portal_id_lookups: list[str] = []

        async def _spy_get(portal: str, pid: str) -> dict[str, object] | None:
            portal_id_lookups.append(pid)
            return await orig_get(portal, pid)

        monkeypatch.setattr(db, "get_listing_by_portal_id", _spy_get)
        new_mi = _make_listing(
            portal="idealista",
            portal_listing_id="mi-fresh-1",
            url="https://www.idealista.it/immobile/mi-fresh-1/",
            address_raw="Via Torino 21",
            comune="Milano",
            lat=45.4626,
            lon=9.1871,
        )
        await engine.ingest_listings([new_mi])
        # Zero DB lookups for far-rem-* because passes_blocking ran FIRST!
        assert not any(pid.startswith("far-rem-") for pid in portal_id_lookups)

        # Dangling possible_duplicates cleanup when a neighbor cluster disappears
        monkeypatch.setattr(db, "get_listing_by_portal_id", orig_get)
        d1 = _make_listing(
            portal="immobiliare",
            portal_listing_id="dup-a",
            url="https://www.immobiliare.it/annunci/dup-a/",
            agency_name="Residenza Duomo Srl",
            address_raw="Via Manzoni 5",
            lat=45.4680,
            lon=9.1930,
        )
        d2 = _make_listing(
            portal="immobiliare",
            portal_listing_id="dup-b",
            url="https://www.immobiliare.it/annunci/dup-b/",
            agency_name="Residenza Duomo Srl",
            address_raw="Via Manzoni 5",
            lat=45.4680,
            lon=9.1930,
        )
        c_dups = await engine.ingest_listings([d1, d2])
        assert len(c_dups) == 2
        by_pid = {x.portal_listing_id: x for x in await db.list_listings()}
        cid_a = by_pid["dup-a"].cluster_id
        cid_b = by_pid["dup-b"].cluster_id
        assert cid_a is not None
        assert cid_b is not None
        assert cid_a != cid_b
        cl_a_before = await db.get_cluster(cid_a, include_listings=False)
        assert cl_a_before is not None
        assert any(p.get("other_cluster_id") == cid_b for p in cl_a_before.possible_duplicates)

        # Remove dup-b via re-ingest -> dup-a's persisted possible_duplicates MUST be cleared (no dangling cid_b)!
        await engine.ingest_listings([d2.model_copy(update={"status": "removed"})])
        cl_a_after = await db.get_cluster(cid_a, include_listings=False)
        assert cl_a_after is not None
        assert cl_a_after.possible_duplicates == []

    def test_r3p4_r3p12_red_flags_abbreviations_decimals_c3_and_feminine_abuso(self) -> None:
        # R3P-4: Italian abbreviations & decimal commas MUST NOT split mid-phrase
        for safe_appurtenance in (
            "Trilocale luminoso con Box auto di 15 mq. cat. C/6",
            "Appartamento con Cantina n. 4 cat. C/2",
            "Bilocale con Posto auto di 12,5 mq C/6",
        ):
            codes = {f.code for f in detect_red_flags(description=safe_appurtenance)}
            assert "NON_RESIDENTIAL_CAT" not in codes, f"False positive for: {safe_appurtenance}"

        for safe_basement_appurtenance in (
            "Appartamento al 3 piano con Cantina di 8 mq. al piano seminterrato",
            "Trilocale con Cantina al p. seminterrato",
        ):
            codes = {f.code for f in detect_red_flags(description=safe_basement_appurtenance)}
            assert "SEMINTERRATO_INTERRATO" not in codes, f"False positive for: {safe_basement_appurtenance}"

        # R3P-4: C/3 is NEVER a residential pertinenza -> MUST trigger CRITICAL NON_RESIDENTIAL_CAT
        for c3_risk in (
            "Loft C/3 completo di cantina",
            "Laboratorio C/3 incluso box auto",
        ):
            flags = detect_red_flags(description=c3_risk)
            matched = [f for f in flags if f.code == "NON_RESIDENTIAL_CAT"]
            assert matched, f"Missed C/3 NON_RESIDENTIAL_CAT for: {c3_risk}"
            assert matched[0].severity == "CRITICAL"

        # R3P-12: singular feminine difformità urbanistica & priva di agibilità
        for abuso_text in (
            "Segnalata lieve difformità urbanistica sul balcone.",
            "Unità priva di agibilità e di abitabilità.",
            "Casa priva di conformità catastale.",
        ):
            codes = {f.code for f in detect_red_flags(description=abuso_text)}
            assert "ABUSO_AGIBILITA" in codes, f"Missed ABUSO_AGIBILITA for: {abuso_text}"

    def test_r3p8_r3p9_r3p15_r3d9_financials_buy_vs_rent_luxury_imu_and_validation(self) -> None:
        # R3P-8: buy_vs_rent excludes condo/energy/TARI (paid identically by tenant & owner)
        base_bvr = calculate_tco_mortgage(
            price_eur=350_000.0,
            prima_casa=True,
            condo_fees_monthly=0.0,
            annual_energy_cost_eur=0.0,
            tari_annual_eur=0.0,
            maintenance_rate_pct=0.6,
            comparable_monthly_rent_eur=1_500.0,
        )
        high_shared_bvr = calculate_tco_mortgage(
            price_eur=350_000.0,
            prima_casa=True,
            condo_fees_monthly=350.0,
            annual_energy_cost_eur=2_400.0,
            tari_annual_eur=450.0,
            maintenance_rate_pct=0.6,
            comparable_monthly_rent_eur=1_500.0,
        )
        assert base_bvr.buy_vs_rent is not None
        assert high_shared_bvr.buy_vs_rent is not None
        assert high_shared_bvr.buy_vs_rent["buy_unrecoverable_5yr_eur"] == pytest.approx(
            base_bvr.buy_vs_rent["buy_unrecoverable_5yr_eur"], abs=0.01
        )
        assert high_shared_bvr.buy_vs_rent["buy_unrecoverable_10yr_eur"] == pytest.approx(
            base_bvr.buy_vs_rent["buy_unrecoverable_10yr_eur"], abs=0.01
        )
        # Meanwhile owner TCO still reflects condo/energy/TARI
        assert high_shared_bvr.tco_5yr_eur > base_bvr.tco_5yr_eur

        # R3P-9: Luxury prima_casa (A/1, A/8, A/9) caps IMU to 0.6% minus €200 detrazione
        lux_prima = calculate_tco_mortgage(
            price_eur=1_200_000.0,
            prima_casa=True,
            is_luxury=True,
            rendita_catastale=3_000.0,
            imu_rate_pct=1.06,
        )
        # 3000 * 1.05 * 160 * 0.006 - 200 = 3024 - 200 = 2824/yr -> 235.33/mo
        assert lux_prima.monthly_breakdown["imu_monthly"] == pytest.approx(2824.0 / 12.0, abs=0.02)
        assert any("200" in w and "IMU" in w for w in lux_prima.warnings)

        # R3P-15: Validate term_years (int 1..100) and deposit_months (int 0..24)
        for bad_term in (25.5, 10_000_000, 101, -5, True):
            with pytest.raises(ValueError, match="term_years"):
                calculate_tco_mortgage(price_eur=300_000.0, term_years=bad_term)  # type: ignore[arg-type]
        for bad_dep in (3.5, float("inf"), 25, -1, True):
            with pytest.raises(ValueError, match="deposit_months"):
                calculate_tco_mortgage(
                    price_eur=1_500.0, contract_type="rent", deposit_months=bad_dep  # type: ignore[arg-type]
                )

    async def test_r3p15_r3p16_r3d9_scoring_nan_checklist_seismic_and_dead_alias(
        self, db: Database
    ) -> None:
        import case_lombardia_mcp.intelligence as intel_pkg
        from case_lombardia_mcp.intelligence import normalizer as norm_mod
        from case_lombardia_mcp.intelligence.scoring import _clamp, _score_seismic_zone

        # R3P-15: _clamp never returns 100.0 for NaN
        assert _clamp(float("nan"), 0.0, 100.0) == 0.0
        assert _clamp(float("inf"), 0.0, 100.0) == 0.0

        # R3P-16: _score_seismic_zone strips leading "Zona "
        assert _score_seismic_zone("Zona 3") == 85.0
        assert _score_seismic_zone("zona 2") == 60.0
        assert _score_seismic_zone("ZONA 4") == 100.0
        assert _score_seismic_zone("3") == 85.0

        # R3P-15: non-finite soft_weights rejected; non-finite subscore inputs safely ignored
        svc = BuyerIntelligenceService(db)
        cl = PropertyCluster(cluster_id="clu-r3p15", comune="Milano", min_price_eur=300_000.0)
        bad_prof = build_default_profile(contract_type="sale")
        bad_prof.soft_weights = {"price_vs_omi": float("inf")}
        with pytest.raises(ValueError, match="soft_weights"):
            svc.evaluate_cluster(cl, bad_prof)

        good_prof = build_default_profile(contract_type="sale")
        nan_ctx = EvaluationContext(
            neighborhood_audit=NeighborhoodAudit(
                lat=45.46, lon=9.18, quietness_score=float("nan"), walkability_score=80.0
            )
        )
        sc = svc.evaluate_cluster(cl, good_prof, nan_ctx)
        assert "quietness" not in sc.subscores
        assert sc.subscores["walkability"] == 80.0

        # R3P-15: checklist string note preserves checked=False (or existing True), None -> ""
        await db.upsert_cluster(cl)
        sl1 = await svc.save_to_shortlist(
            "clu-r3p15",
            checklist_updates={"ape_valido": "Da verificare"},
        )
        assert sl1.visit_checklist["ape_valido"]["checked"] is False
        assert sl1.visit_checklist["ape_valido"]["note"] == "Da verificare"

        # Mark checked=True, then update note with string -> MUST preserve checked=True!
        await svc.save_to_shortlist("clu-r3p15", checklist_updates={"ape_valido": True})
        sl2 = await svc.save_to_shortlist(
            "clu-r3p15",
            checklist_updates={"ape_valido": "Verificato ok"},
        )
        assert sl2.visit_checklist["ape_valido"]["checked"] is True
        assert sl2.visit_checklist["ape_valido"]["note"] == "Verificato ok"

        # None note writes "" (never literal "None")
        sl3 = await svc.save_to_shortlist(
            "clu-r3p15",
            checklist_updates={"ape_valido": None},
        )
        assert sl3.visit_checklist["ape_valido"]["note"] == ""
        assert sl3.visit_checklist["ape_valido"]["checked"] is True

        # Non-dict corrupt existing checklist entry guarded cleanly
        sl3.visit_checklist["corrupt_key"] = "not-a-dict"  # type: ignore[assignment]
        await db.upsert_shortlist_item(sl3)
        sl4 = await svc.save_to_shortlist(
            "clu-r3p15",
            checklist_updates={"corrupt_key": "Nota pulita"},
        )
        assert sl4.visit_checklist["corrupt_key"] == {
            "label": "corrupt_key",
            "checked": False,
            "note": "Nota pulita",
        }

        # R3D-9: dead normalize_street alias removed
        assert not hasattr(norm_mod, "normalize_street")
        assert not hasattr(intel_pkg, "normalize_street")

    async def test_r3r2_mark_listing_removed_normalizes_portal_and_clears_possible_duplicates(
        self, db: Database
    ) -> None:
        engine = DeduplicationEngine(db=db)
        s1 = _make_listing(
            portal="subito",
            portal_listing_id="r3r2-sub-1",
            url="https://www.subito.it/appartamenti/r3r2-sub-1.htm",
            agency_name="Immobiliare Brera Srl",
            address_raw="Via Solferino 18",
            lat=45.4745,
            lon=9.1865,
        )
        s2 = _make_listing(
            portal="subito",
            portal_listing_id="r3r2-sub-2",
            url="https://www.subito.it/appartamenti/r3r2-sub-2.htm",
            agency_name="Immobiliare Brera Srl",
            address_raw="Via Solferino 18",
            lat=45.4745,
            lon=9.1865,
        )
        clusters = await engine.ingest_listings([s1, s2])
        assert len(clusters) == 2

        by_pid = {x.portal_listing_id: x for x in await db.list_listings()}
        cid1 = by_pid["r3r2-sub-1"].cluster_id
        cid2 = by_pid["r3r2-sub-2"].cluster_id
        assert cid1 is not None
        assert cid2 is not None
        assert cid1 != cid2

        cl1_before = await db.get_cluster(cid1, include_listings=False)
        cl2_before = await db.get_cluster(cid2, include_listings=False)
        assert cl1_before is not None
        assert cl1_before.possible_duplicates
        assert cl2_before is not None
        assert cl2_before.possible_duplicates

        # Mixed-case portal + padded listing ID
        assert await engine.mark_listing_removed(
            portal="Subito", portal_listing_id=" r3r2-sub-1 "
        ) is True
        cl1_after = await db.get_cluster(cid1, include_listings=False)
        assert cl1_after is not None
        assert cl1_after.active_listing_cnt == 0
        assert cl1_after.agency_cnt == 0
        assert cl1_after.portal_cnt == 0
        assert cl1_after.possible_duplicates == []

        # Padded uppercase portal
        assert await engine.mark_listing_removed(
            portal="  SUBITO  ", portal_listing_id="r3r2-sub-2"
        ) is True
        cl2_after = await db.get_cluster(cid2, include_listings=False)
        assert cl2_after is not None
        assert cl2_after.active_listing_cnt == 0
        assert cl2_after.possible_duplicates == []

        # Direct db.get_listing_by_portal_id also normalizes portal and portal_listing_id
        row = await db.get_listing_by_portal_id("  SuBiTo ", " r3r2-sub-1 ")
        assert row is not None
        assert row["status"] == "removed"


# =====================================================================
# 8. Round 4 Hardening Regression Tests (R4P-1, R4P-6..R4P-11, R4D-2/3/12)
# =====================================================================


class TestRound4Hardening:
    def test_r4p1_normalize_address_toponym_comma_and_dash_city_tails(self) -> None:
        assert normalize_address("Isola, Via Borsieri 12") == ("via borsieri", "12")
        assert normalize_address("Milano, Via Torino 21") == ("via torino", "21")
        assert normalize_address("20127 Milano, Via Padova 124") == ("via padova", "124")
        assert normalize_address("Via Torino, 21 - Milano") == ("via torino", "21")
        assert normalize_address("Via Torino 21 - Milano") == ("via torino", "21")
        assert normalize_address("Milano, Via Torino, 21") == ("via torino", "21")
        assert normalize_address("Isola, 20124 Milano, Via Borsieri 12") == ("via borsieri", "12")

    async def test_r4p6_cross_cluster_auto_merged_recorded_and_same_cluster_skipped(
        self, db: Database
    ) -> None:
        engine = DeduplicationEngine(db=db)
        # A and B have identical address/civic/floor/sqm/price -> auto-merge strongly.
        # B has no civic, C has distinct civic from A -> A-C fails distinct_civic_veto,
        # while B-C scores >= 0.82 (auto_merged), yet complete-linkage keeps {A, B} separate from {C}!
        la = _make_listing(
            portal="subito",
            portal_listing_id="r4p6-a",
            url="https://www.subito.it/appartamenti/r4p6-a.htm",
            address_raw="Via Torino 10",
            lat=45.4620,
            lon=9.1850,
            sqm=85.0,
            price_eur=350_000.0,
            rooms=3,
            bathrooms=1,
            floor_num=2.0,
            title="Trilocale ristrutturato Via Torino luminoso",
            description="Splendido trilocale ristrutturato con parquet e doppi vetri",
        )
        lb = _make_listing(
            portal="immobiliare",
            portal_listing_id="r4p6-b",
            url="https://www.immobiliare.it/annunci/994602/",
            address_raw="Via Torino",
            lat=45.4620,
            lon=9.1850,
            sqm=85.0,
            price_eur=350_000.0,
            rooms=3,
            bathrooms=1,
            floor_num=2.0,
            title="Trilocale ristrutturato Via Torino luminoso",
            description="Splendido trilocale ristrutturato con parquet e doppi vetri",
        )
        lc = _make_listing(
            portal="idealista",
            portal_listing_id="r4p6-c",
            url="https://www.idealista.it/immobile/994603/",
            address_raw="Via Torino 22",
            lat=45.4620,
            lon=9.1850,
            sqm=85.0,
            price_eur=360_000.0,
            rooms=3,
            bathrooms=1,
            floor_num=2.0,
            title="Trilocale ristrutturato Via Torino luminoso",
            description="Splendido trilocale ristrutturato con parquet e doppi vetri",
        )
        assert engine.score_pair(la, lb).can_auto_merge is True
        assert engine.score_pair(lb, lc).match_type == "auto_merged"
        assert "distinct_civic_veto" in engine.score_pair(la, lc).vetoes_applied

        clusters = await engine.ingest_listings([la, lb, lc])
        assert len(clusters) == 2

        by_pid = {x.portal_listing_id: x for x in await db.list_listings()}
        cid_a = by_pid["r4p6-a"].cluster_id
        cid_b = by_pid["r4p6-b"].cluster_id
        cid_c = by_pid["r4p6-c"].cluster_id
        assert cid_a == cid_b
        assert cid_c is not None
        assert cid_c != cid_b

        cl_ab = await db.get_cluster(cid_a, include_listings=False)
        cl_c = await db.get_cluster(cid_c, include_listings=False)
        assert cl_ab is not None
        assert cl_c is not None
        assert any(d["other_cluster_id"] == cid_c for d in cl_ab.possible_duplicates)
        assert any(d["other_cluster_id"] == cid_a for d in cl_c.possible_duplicates)

        # Cross-cluster auto_merged pair B-C persisted as 'possible_duplicate' in cluster_matches
        matches_ab = await db.get_cluster_matches(cid_a)
        id_b = by_pid["r4p6-b"].listing_id
        id_c = by_pid["r4p6-c"].listing_id
        assert any(
            {m["listing_id_a"], m["listing_id_b"]} == {id_b, id_c}
            and m["match_type"] == "possible_duplicate"
            for m in matches_ab
        )

        # Confirm same-cluster pairs never appear in possible_duplicates
        assert all(d["other_cluster_id"] != cid_a and d["other_cluster_id"] is not None for d in cl_ab.possible_duplicates)

    async def test_r4p7_rent_skips_occupato_a_reddito_and_broadened_negations(
        self, db: Database
    ) -> None:
        rent_flags = detect_red_flags(
            title="Bilocale in affitto",
            description="Appartamento locato con contratto di locazione 4+4.",
            contract_type="rent",
        )
        assert "OCCUPATO_A_REDDITO" not in {f.code for f in rent_flags}

        sale_flags = detect_red_flags(
            title="Bilocale in vendita",
            description="Appartamento locato con contratto di locazione 4+4.",
            contract_type="sale",
        )
        assert "OCCUPATO_A_REDDITO" in {f.code for f in sale_flags}

        # analyze_listing_risks inherits listing.contract_type
        rent_listing = _make_listing(
            portal="subito",
            portal_listing_id="r4p7-rent-1",
            url="https://www.subito.it/appartamenti/r4p7-rent-1.htm",
            contract_type="rent",
            price_eur=1_300.0,
            title="Bilocale in affitto",
            description="Immobile affittato con contratto di locazione transitorio.",
        )
        risk = analyze_listing_risks(listing=rent_listing)
        assert "OCCUPATO_A_REDDITO" not in {f.code for f in risk.red_flags}

        # DeduplicationEngine passes listing.contract_type
        engine = DeduplicationEngine(db=db)
        clusters = await engine.ingest_listings([rent_listing])
        assert len(clusters) == 1
        assert "OCCUPATO_A_REDDITO" not in {f.code for f in clusters[0].red_flags}

        # Broadened feminine 'libera' and 'dalla proprietà' negations
        for text in (
            "Casa occupata e libera al rogito.",
            "Unità occupata e libera subito.",
            "Appartamento occupato dalla proprietà.",
            "Casa occupata dalla proprietà.",
        ):
            codes = {f.code for f in detect_red_flags(description=text, contract_type="sale")}
            assert "OCCUPATO_A_REDDITO" not in codes, f"Unexpected flag for {text!r}"

    def test_r4p8_scoped_blind_bath_reversed_seminterrato_common_area_and_new_build(self) -> None:
        # 1. bagno finestrato ONLY negates bagno cieco, NOT dark/street-level exposure
        for dark_text in (
            "Appartamento piano terra su strada con bagno finestrato.",
            "Bilocale con esposizione interna e bagno finestrato.",
            "Trilocale con affaccio su cortile e bagno finestrato.",
            "Monoesposizione nord con bagno finestrato.",
        ):
            codes = {f.code for f in detect_red_flags(description=dark_text)}
            assert "BLIND_BATH_OR_DARK" in codes, f"Expected BLIND_BATH_OR_DARK for {dark_text!r}"

        assert "BLIND_BATH_OR_DARK" not in {
            f.code for f in detect_red_flags(description="Non è un bagno cieco, bagno finestrato.")
        }

        # 2. Reversed-order and di proprietà / di pertinenza appurtenances in SEMINTERRATO_INTERRATO
        for safe_basement in (
            "Al piano seminterrato ampia cantina.",
            "Al piano interrato troviamo un box doppio.",
            "Completa la proprietà al piano interrato un posto auto.",
            "Cantina di proprietà al piano seminterrato.",
            "Box auto di pertinenza al piano interrato.",
            "Locale deposito al piano seminterrato.",
        ):
            codes = {f.code for f in detect_red_flags(description=safe_basement)}
            assert "SEMINTERRATO_INTERRATO" not in codes, f"False positive for {safe_basement!r}"

        for real_basement in (
            "Appartamento al piano seminterrato con cantina.",
            "Bilocale con taverna abitabile al piano seminterrato.",
        ):
            codes = {f.code for f in detect_red_flags(description=real_basement)}
            assert "SEMINTERRATO_INTERRATO" in codes, f"Expected flag for {real_basement!r}"

        # 3. Common-area nouns before 'in comproprietà' excluded from QUOTA_INDIVISA
        for common_area in (
            "Ampio cortile in comproprietà.",
            "Giardino condominiale in comproprietà.",
            "Parti comuni in comproprietà.",
            "Spazi comuni in comproprietà.",
            "Lastrico solare in comproprietà.",
            "Terrazzo condominiale in comproprietà.",
            "Area comune in comproprietà.",
        ):
            codes = {f.code for f in detect_red_flags(description=common_area)}
            assert "QUOTA_INDIVISA" not in codes, f"False positive for {common_area!r}"

        assert "QUOTA_INDIVISA" in {
            f.code for f in detect_red_flags(description="Vendesi appartamento in comproprietà 50%.")
        }
        assert "QUOTA_INDIVISA" in {
            f.code for f in detect_red_flags(description="Quota indivisa con cortile in comproprietà.")
        }

        # 4. nuova costruzione / capitolato / finiture da personalizzare guard
        for new_build in (
            "Nuova costruzione in classe A4, appartamento da personalizzare.",
            "Ampia scelta di capitolato, interni da personalizzare.",
            "Trilocale con finiture da personalizzare.",
        ):
            codes = {f.code for f in detect_red_flags(description=new_build)}
            assert "FULL_RENOVATION_EUPHEMISM" not in codes, f"False positive for {new_build!r}"

        assert "FULL_RENOVATION_EUPHEMISM" in {
            f.code
            for f in detect_red_flags(description="Trilocale anni 60 da personalizzare internamente.")
        }
        assert "FULL_RENOVATION_EUPHEMISM" in {
            f.code for f in detect_red_flags(description="Nuova costruzione accanto, immobile da ristrutturare.")
        }

    def test_r4p9_and_r4d2_financials_rent_registro_and_province_inference(self) -> None:
        # Low rent (€250/mo -> €3,000/yr -> 1% = €30 < €33.50 minimum Year 1 tenant share)
        low_rent = calculate_tco_mortgage(
            price_eur=250.0,
            contract_type="rent",
            cedolare_secca=False,
            agency_fee_pct=0.0,
            tari_annual_eur=0.0,
            annual_energy_cost_eur=0.0,
        )
        assert low_rent.upfront_breakdown["imposta_registro_locazione"] == pytest.approx(33.5)
        assert low_rent.tco_1yr_eur == pytest.approx(33.5 + 250.0 * 12)
        assert low_rent.tco_5yr_eur == pytest.approx(33.5 + 250.0 * 60 + 30.0 * 4)
        assert low_rent.tco_10yr_eur == pytest.approx(33.5 + 250.0 * 120 + 30.0 * 9)
        assert any("DPR 131/1986" in w for w in low_rent.warnings)

        # Standard rent (€1,500/mo -> €18,000/yr -> 1% = €180/yr)
        std_rent = calculate_tco_mortgage(
            price_eur=1_500.0,
            contract_type="rent",
            cedolare_secca=False,
            agency_fee_pct=0.0,
            tari_annual_eur=0.0,
            annual_energy_cost_eur=0.0,
        )
        assert std_rent.upfront_breakdown["imposta_registro_locazione"] == pytest.approx(180.0)
        assert std_rent.tco_5yr_eur == pytest.approx(180.0 + 1_500.0 * 60 + 180.0 * 4)
        assert std_rent.tco_10yr_eur == pytest.approx(180.0 + 1_500.0 * 120 + 180.0 * 9)

        # R4D-2: Province inference when provincia is omitted
        bg = calculate_tco_mortgage(
            price_eur=200_000.0, comune="Bergamo", sqm=100.0, ape_class="F"
        )
        so = calculate_tco_mortgage(
            price_eur=200_000.0, comune="Sondrio", sqm=100.0, ape_class="F"
        )
        mi_city = calculate_tco_mortgage(
            price_eur=200_000.0, comune="Milano", sqm=100.0, ape_class="F"
        )
        rho_mi = calculate_tco_mortgage(
            price_eur=200_000.0, provincia="MI", comune="Rho", sqm=100.0, ape_class="F"
        )
        default_mi = calculate_tco_mortgage(price_eur=200_000.0, sqm=100.0, ape_class="F")

        # Bergamo, Sondrio, and Rho (MI hinterland) all use 50% factor; Milano city and default use 40%
        assert bg.valore_catastale == pytest.approx(100_000.0)
        assert so.valore_catastale == pytest.approx(100_000.0)
        assert rho_mi.valore_catastale == pytest.approx(100_000.0)
        assert mi_city.valore_catastale == pytest.approx(80_000.0)
        assert default_mi.valore_catastale == pytest.approx(80_000.0)
        # Sondrio inferred as Zone F -> +25% higher energy cost than Bergamo Zone E
        assert so.monthly_breakdown["energy_monthly"] == pytest.approx(
            bg.monthly_breakdown["energy_monthly"] * 1.25, rel=0.01
        )

    async def test_r4p11_scoring_no_elevator_flag_active_features_and_shortlist_bool(
        self, db: Database
    ) -> None:
        from case_lombardia_mcp.intelligence.scoring import _APE_RANK
        from case_lombardia_mcp.models import RedFlag
        from case_lombardia_mcp.shared_utils import ENERGY_CLASS_ORDER

        # R4D-12: _APE_RANK derived from ENERGY_CLASS_ORDER
        assert set(_APE_RANK.keys()) == set(ENERGY_CLASS_ORDER.keys())
        assert _APE_RANK["A4"] > _APE_RANK["B"] > _APE_RANK["G"]

        svc = BuyerIntelligenceService(db)
        profile = build_default_profile(profile_id="r4p11-prof", contract_type="sale")
        profile.hard_rules["require_elevator_above_floor"] = 2

        no_elev_med = RedFlag(
            code="NO_ELEVATOR_HIGH_FLOOR",
            category="building",
            severity="MEDIUM",
            matched_phrase="senza ascensore",
            score_penalty=12.0,
        )
        no_elev_high = RedFlag(
            code="NO_ELEVATOR_HIGH_FLOOR",
            category="building",
            severity="HIGH",
            matched_phrase="senza ascensore",
            score_penalty=22.0,
        )

        # Case 1: has_elevator=None + floor_num=3 > 2 + NO_ELEVATOR_HIGH_FLOOR -> FAILS
        cl_floor3 = PropertyCluster(
            cluster_id="clu-r4p11-1",
            comune="Milano",
            floor_num=3.0,
            has_elevator=None,
            red_flags=[no_elev_med],
        )
        sc1 = svc.evaluate_cluster(cl_floor3, profile)
        assert sc1.passed_hard_rules is False
        assert any("require_elevator_above_floor" in r for r in sc1.failed_rules)

        # Case 2: has_elevator=None + floor_num=None + HIGH severity flag -> FAILS
        cl_high_unknown_floor = PropertyCluster(
            cluster_id="clu-r4p11-2",
            comune="Milano",
            floor_num=None,
            has_elevator=None,
            red_flags=[no_elev_high],
        )
        sc2 = svc.evaluate_cluster(cl_high_unknown_floor, profile)
        assert sc2.passed_hard_rules is False
        assert any("require_elevator_above_floor" in r for r in sc2.failed_rules)

        # Case 3: has_elevator=True overrides flag -> PASSES
        cl_has_elev = PropertyCluster(
            cluster_id="clu-r4p11-3",
            comune="Milano",
            floor_num=4.0,
            has_elevator=True,
            red_flags=[no_elev_high],
        )
        sc3 = svc.evaluate_cluster(cl_has_elev, profile)
        assert sc3.passed_hard_rules is True

        # Building features ignore removed listings
        removed_l = _make_listing(
            portal="subito",
            portal_listing_id="r4p11-rem",
            url="https://www.subito.it/appartamenti/r4p11-rem.htm",
            status="removed",
            has_terrace=True,
            has_parking=True,
            has_garden=True,
        )
        active_l = _make_listing(
            portal="immobiliare",
            portal_listing_id="r4p11-act",
            url="https://www.immobiliare.it/annunci/994110/",
            status="active",
            has_terrace=False,
            has_parking=False,
            has_garden=False,
            has_balcony=False,
            has_ac=False,
        )
        cl_bf = PropertyCluster(
            cluster_id="clu-r4p11-bf",
            comune="Milano",
            listings=[removed_l, active_l],
        )
        sc_bf = svc.evaluate_cluster(cl_bf, profile)
        assert "building_features" not in sc_bf.subscores

        # save_to_shortlist safely parses string booleans for 'checked'
        await db.upsert_cluster(cl_bf)
        saved_false = await svc.save_to_shortlist(
            "clu-r4p11-bf",
            checklist_updates={
                "ape_valido": {"checked": "false"},
                "certificazioni_impianti": {"checked": "0"},
                "provenienza_ipoteche": {"checked": "no"},
                "verbali_assemblea_2_anni": {"checked": "true"},
            },
        )
        assert saved_false.visit_checklist["ape_valido"]["checked"] is False
        assert saved_false.visit_checklist["certificazioni_impianti"]["checked"] is False
        assert saved_false.visit_checklist["provenienza_ipoteche"]["checked"] is False
        assert saved_false.visit_checklist["verbali_assemblea_2_anni"]["checked"] is True

    async def test_r4_cap_roundtrip_and_multi_listing_no_elevator_severity_merge(
        self, db: Database
    ) -> None:
        engine = DeduplicationEngine(db=db)
        # Listing 1: explicit cap='20124' (NOT in address_raw!), floor unknown -> MEDIUM NO_ELEVATOR_HIGH_FLOOR
        # Listing 2: floor_num=4.0 -> HIGH NO_ELEVATOR_HIGH_FLOOR
        l1 = _make_listing(
            portal="subito",
            portal_listing_id="r4-merge-1",
            url="https://www.subito.it/appartamenti/r4-merge-1.htm",
            address_raw="Via Borsieri 12",
            cap="20124",
            lat=45.4885,
            lon=9.1885,
            sqm=80.0,
            price_eur=360_000.0,
            rooms=3,
            bathrooms=1,
            floor_num=None,
            floor_raw=None,
            has_elevator=False,
            title="Trilocale Isola Via Borsieri",
            description="Luminoso trilocale senza ascensore in zona Isola.",
        )
        l2 = _make_listing(
            portal="immobiliare",
            portal_listing_id="r4-merge-2",
            url="https://www.immobiliare.it/annunci/994882/",
            address_raw="Via Borsieri 12",
            cap=None,
            lat=45.4885,
            lon=9.1885,
            sqm=80.0,
            price_eur=360_000.0,
            rooms=3,
            bathrooms=1,
            floor_num=4.0,
            floor_raw="4",
            has_elevator=False,
            title="Trilocale Isola Via Borsieri",
            description="Luminoso trilocale senza ascensore in zona Isola.",
        )
        clusters = await engine.ingest_listings([l1, l2])
        assert len(clusters) == 1
        cl = clusters[0]
        # CAP round-trips through DB even without CAP in address_raw
        assert cl.cap == "20124"
        reloaded = await db.get_cluster(cl.cluster_id, include_listings=True)
        assert reloaded is not None
        assert reloaded.cap == "20124"
        # Multi-listing merge preserves HIGH severity (22.0) over MEDIUM (12.0)
        elev_flags = [rf for rf in cl.red_flags if rf.code == "NO_ELEVATOR_HIGH_FLOOR"]
        assert len(elev_flags) == 1
        assert elev_flags[0].severity == "HIGH"
        assert elev_flags[0].score_penalty == 22.0

    def test_r4r1_normalize_address_rejects_cap_civic_and_double_civic(self) -> None:
        """R4R-1: 5-digit CAP tokens and extra numeric segments must not corrupt civic numbers."""
        assert normalize_address("Via Roma 12, 20121, Milano") == ("via roma", "12")
        assert normalize_address("Via Roma, 20121, Milano") == ("via roma", None)
        assert normalize_address("Via Roma 12, 15, Milano") == ("via roma", "12")
        assert normalize_address("Via Roma, n. 12, 20121, Milano") == ("via roma", "12")
        assert normalize_address("Via Roma, n. 20121, Milano") == ("via roma", "20121")

    def test_r4r5_da_personalizzare_sentence_scoped_and_excludes_negated_or_adjacent_new_build(
        self,
    ) -> None:
        """R4R-5: new-build/capitolato suppression for 'da personalizzare' is sentence-scoped & affirmative only."""
        for should_fire in (
            "Non è una nuova costruzione. Appartamento anni 70 da personalizzare.",
            "Adiacente a nuova costruzione. Trilocale anni 60 da personalizzare.",
            "Non si tratta di nuova costruzione, appartamento anni 70 da personalizzare.",
            "Non è una nuova costruzione, interni da personalizzare.",
            "Vicino a nuova costruzione, trilocale da personalizzare.",
            "Di fronte alla nuova costruzione, bilocale da personalizzare.",
            "Accanto a nuova costruzione, appartamento da personalizzare.",
            "Nuova costruzione accanto, bilocale anni 70 da personalizzare.",
        ):
            codes = {f.code for f in detect_red_flags(description=should_fire)}
            assert "FULL_RENOVATION_EUPHEMISM" in codes, f"Missed FULL_RENOVATION_EUPHEMISM for {should_fire!r}"

        for should_not_fire in (
            "Nuova costruzione classe A4 con capitolato da personalizzare",
            "Nuova costruzione in classe A4, appartamento da personalizzare.",
            "Ampia scelta di capitolato, interni da personalizzare.",
        ):
            codes = {f.code for f in detect_red_flags(description=should_not_fire)}
            assert "FULL_RENOVATION_EUPHEMISM" not in codes, f"False positive for {should_not_fire!r}"

    async def test_r4r6_symmetric_cluster_matches_and_peer_possible_duplicates_pruning(
        self, db: Database
    ) -> None:
        """R4R-6: get_cluster_matches is symmetric across cross-cluster pairs and mark_listing_removed prunes peer possible_duplicates."""
        engine = DeduplicationEngine(db=db)
        # Same portal + same agency triggers same_portal_same_agency_cap -> separate clusters linked as possible_duplicate
        s1 = _make_listing(
            portal="immobiliare",
            portal_listing_id="r4r6-1",
            url="https://www.immobiliare.it/annunci/r4r6-1/",
            agency_name="Casa Brera Srl",
            address_raw="Via Moscova 25",
            lat=45.4765,
            lon=9.1865,
        )
        s2 = _make_listing(
            portal="immobiliare",
            portal_listing_id="r4r6-2",
            url="https://www.immobiliare.it/annunci/r4r6-2/",
            agency_name="Casa Brera Srl",
            address_raw="Via Moscova 25",
            lat=45.4765,
            lon=9.1865,
        )
        clusters = await engine.ingest_listings([s1, s2])
        assert len(clusters) == 2

        by_pid = {x.portal_listing_id: x for x in await db.list_listings()}
        cid_a = by_pid["r4r6-1"].cluster_id
        cid_b = by_pid["r4r6-2"].cluster_id
        lid_1 = by_pid["r4r6-1"].listing_id
        lid_2 = by_pid["r4r6-2"].listing_id
        assert cid_a is not None
        assert cid_b is not None
        assert cid_a != cid_b
        assert lid_1 is not None
        assert lid_2 is not None

        # Symmetric get_cluster_matches: BOTH cid_a and cid_b MUST see the cross-cluster possible_duplicate record!
        matches_a = await db.get_cluster_matches(cid_a)
        matches_b = await db.get_cluster_matches(cid_b)
        assert any(
            {m["listing_id_a"], m["listing_id_b"]} == {lid_1, lid_2}
            and m["match_type"] == "possible_duplicate"
            for m in matches_a
        )
        assert any(
            {m["listing_id_a"], m["listing_id_b"]} == {lid_1, lid_2}
            and m["match_type"] == "possible_duplicate"
            for m in matches_b
        )

        # Before removal, peer cid_b has possible_duplicates referencing cid_a / lid_1
        cl_b_before = await db.get_cluster(cid_b, include_listings=False)
        assert cl_b_before is not None
        assert any(d.get("other_cluster_id") == cid_a for d in cl_b_before.possible_duplicates)

        # mark_listing_removed on lid_1 prunes stale possible_duplicates from peer cid_b immediately
        assert await engine.mark_listing_removed(listing_id=lid_1) is True
        cl_a_after = await db.get_cluster(cid_a, include_listings=False)
        cl_b_after = await db.get_cluster(cid_b, include_listings=False)
        assert cl_a_after is not None
        assert cl_b_after is not None
        assert cl_a_after.active_listing_cnt == 0
        assert cl_a_after.possible_duplicates == []
        assert cl_b_after.possible_duplicates == []


# =====================================================================
# 10. Round 5 Wave 2A regression tests (R5P-1..3, R5P-7, R5P-12..13, R5P-16, R5D-2..4)
# =====================================================================


class TestRound5Wave2AIntelligence:
    async def test_r5p1_sparse_reingest_preserves_red_flags_and_avoids_spurious_snapshots(
        self, db: Database
    ) -> None:
        engine = DeduplicationEngine(db=db)
        rich = _make_listing(
            portal="immobiliare",
            portal_listing_id="r5p1-1",
            title="Trilocale in nuda proprietà",
            description="Vendita nuda proprietà 4° piano senza ascensore, riscaldamento centralizzato.",
            price_eur=350_000.0,
            floor_num=4.0,
            has_elevator=False,
            heating_type="Centralizzato",
        )
        clusters_1 = await engine.ingest_listings([rich])
        assert len(clusters_1) == 1
        codes_1 = {rf.code for rf in clusters_1[0].red_flags}
        assert {"NUDA_PROPRIETA", "NO_ELEVATOR_HIGH_FLOOR", "CENTRAL_HEATING"} <= codes_1

        stored_1 = await db.list_listings()
        lid = stored_1[0].listing_id
        assert lid is not None
        snaps_before = await db.get_listing_snapshots(lid)
        assert len(snaps_before) == 1

        # Sparse re-ingest (empty title/description, None floor/elevator/heating, identical price)
        sparse = Listing(
            portal="immobiliare",
            portal_listing_id="r5p1-1",
            url=rich.url,
            contract_type="sale",
            property_type="apartment",
            title="",
            description="",
            price_eur=350_000.0,
        )
        clusters_2 = await engine.ingest_listings([sparse])
        assert len(clusters_2) == 1
        codes_2 = {rf.code for rf in clusters_2[0].red_flags}
        assert {"NUDA_PROPRIETA", "NO_ELEVATOR_HIGH_FLOOR", "CENTRAL_HEATING"} <= codes_2

        # Persisted DB red_flags_json MUST NOT be wiped
        reloaded_listing = await db.get_listing(lid)
        assert reloaded_listing is not None
        assert "NUDA_PROPRIETA" in {rf.code for rf in reloaded_listing.red_flags}

        # No spurious content-hash snapshot emitted on sparse re-ingest
        snaps_after = await db.get_listing_snapshots(lid)
        assert len(snaps_after) == 1

    def test_r5p2_red_flags_evidence_gating_and_missing_dimension_shrinkage(
        self, db: Database
    ) -> None:
        svc = BuyerIntelligenceService(db)
        prof = build_default_profile(contract_type="sale")

        # 1. Completely opaque cluster with 0 metadata -> no red_flags subscore, neutral 50.0
        opaque_empty = PropertyCluster(cluster_id="clu-opaque-empty", comune="Milano")
        sc_empty = svc.evaluate_cluster(opaque_empty, prof)
        assert "red_flags" not in sc_empty.subscores
        assert sc_empty.composite_score == 50.0

        # 2. Opaque listing with ONLY title (red_flags=100, weight 7%) -> shrunk toward 50.0
        opaque_title_only = PropertyCluster(
            cluster_id="clu-opaque-title",
            comune="Milano",
            canonical_title="Appartamento Milano",
        )
        sc_title_only = svc.evaluate_cluster(opaque_title_only, prof)
        assert sc_title_only.subscores == {"red_flags": 100.0}
        assert 50.0 < sc_title_only.composite_score < 65.0

        # 3. Verified fair-priced, Class-B, quiet, walkable apartment MUST outscore opaque listing!
        verified = PropertyCluster(
            cluster_id="clu-verified",
            comune="Milano",
            canonical_title="Trilocale luminoso Classe B",
            ape_class="B",
            floor_num=3.0,
            has_elevator=True,
            heating_type="autonomo",
        )
        verified_ctx = EvaluationContext(
            omi_valuation=OmiValuation(semestre="2026/1", fair_price_ratio=0.98),
            neighborhood_audit=NeighborhoodAudit(
                lat=45.46, lon=9.18, quietness_score=80.0, walkability_score=85.0
            ),
        )
        sc_verified = svc.evaluate_cluster(verified, prof, verified_ctx)
        assert sc_verified.composite_score > sc_title_only.composite_score
        assert sc_verified.composite_score > sc_empty.composite_score

    def test_r5p3_asta_giudiziaria_triggers_and_street_non_false_positives(self) -> None:
        for positive in (
            "Immobile all'asta il 15 maggio",
            "Prezzo base d'asta 180.000 €",
            "Base d'asta € 120.000",
            "Asta immobiliare Milano centro",
            "Asta telematica asincrona lotto 1",
            "Asta senza incanto 20/06/2026",
            "Data dell'asta: 10 giugno",
            "Data asta fissata per luglio",
        ):
            codes = {f.code for f in detect_red_flags(description=positive)}
            assert "ASTA_GIUDIZIARIA" in codes, f"Missed ASTA_GIUDIZIARIA for: {positive!r}"

        for benign in (
            "Appartamento luminoso in Via Asta 12",
            "Bilocale ristrutturato vicino Piazza Asta",
            "Basta chiamare per fissare una visita",
            "Non è all'asta, vendita diretta da privato",
        ):
            codes = {f.code for f in detect_red_flags(description=benign)}
            assert "ASTA_GIUDIZIARIA" not in codes, f"False positive for: {benign!r}"

    def test_r5p7_normalizer_hamlet_roman_numerals_ss_guard_and_city_dash(self) -> None:
        # Primary street toponym beats hamlet prefix
        assert normalize_address("Frazione San Pietro, Via Roma 12") == ("via roma", "12")
        assert normalize_address("Loc. Cascina Nuova, Viale Italia 5") == ("viale italia", "5")
        # Hamlet fallback still works when no primary street toponym exists
        assert normalize_address("Frazione San Pietro 5, Milano") == ("frazione san pietro", "5")

        # Italian street Roman numerals -> Arabic
        assert normalize_address("Corso XXII Marzo 4") == normalize_address("Corso 22 Marzo 4")
        assert normalize_address("Corso XXII Marzo 4") == ("corso 22 marzo", "4")
        assert normalize_address("Via IV Novembre 10") == normalize_address("Via 4 Novembre 10")
        assert normalize_address("Via XX Settembre 18") == ("via 20 settembre", "18")
        assert normalize_address("Piazza V Giornate 1") == ("piazza 5 giornate", "1")

        # s.s. guard against s. -> san corruption
        ss_street, ss_civic = normalize_address("S.S. 36 n. 12")
        assert ss_civic == "12"
        assert ss_street is not None
        assert "san" not in ss_street

        # Leading <city> - before street toponyms
        assert normalize_address("Milano - Via Roma 12") == ("via roma", "12")
        assert normalize_address("Sesto San Giovanni - Viale Matteotti 10") == (
            "viale matteotti",
            "10",
        )

    def test_r5p12_hard_rules_seminterrato_and_no_elevator_unknown_floor(
        self, db: Database
    ) -> None:
        svc = BuyerIntelligenceService(db)
        prof = build_default_profile(contract_type="sale")
        prof.hard_rules["forbid_ground_or_basement"] = True
        prof.hard_rules["require_elevator_above_floor"] = 2

        # 1. SEMINTERRATO_INTERRATO fails forbid_ground_or_basement when floor_num is None
        cl_semi_unknown = PropertyCluster(
            cluster_id="clu-r5p12-semi",
            comune="Milano",
            floor_num=None,
            red_flags=detect_red_flags(description="Ampio appartamento seminterrato ristrutturato"),
        )
        sc_semi = svc.evaluate_cluster(cl_semi_unknown, prof)
        assert sc_semi.passed_hard_rules is False
        assert any("forbid_ground_or_basement" in r for r in sc_semi.failed_rules)

        # Unless explicit positive floor_num > 0 overrides
        cl_semi_upper = cl_semi_unknown.model_copy(update={"floor_num": 2.0})
        sc_semi_upper = svc.evaluate_cluster(cl_semi_upper, prof)
        assert not any("forbid_ground_or_basement" in r for r in sc_semi_upper.failed_rules)

        # 2. require_elevator_above_floor with floor_num=None, has_elevator=None, MEDIUM flag & req_floor <= 2 -> FAILS
        cl_no_elev_med = PropertyCluster(
            cluster_id="clu-r5p12-elev-med",
            comune="Milano",
            floor_num=None,
            has_elevator=None,
            red_flags=detect_red_flags(description="Appartamento senza ascensore"),
        )
        sc_elev_med = svc.evaluate_cluster(cl_no_elev_med, prof)
        assert sc_elev_med.passed_hard_rules is False
        assert any("require_elevator_above_floor" in r for r in sc_elev_med.failed_rules)

        # 3. req_floor = 3 with floor_num=None, MEDIUM flag, and "quarto piano" in listing text -> FAILS
        prof_f3 = build_default_profile(contract_type="sale")
        prof_f3.hard_rules["require_elevator_above_floor"] = 3
        cl_text_f4 = PropertyCluster(
            cluster_id="clu-r5p12-text-f4",
            comune="Milano",
            floor_num=None,
            has_elevator=None,
            listings=[
                _make_listing(
                    portal="subito",
                    portal_listing_id="r5p12-l1",
                    floor_num=None,
                    has_elevator=None,
                    description="Trilocale al quarto piano senza ascensore",
                    red_flags=detect_red_flags(description="Trilocale al quarto piano senza ascensore"),
                )
            ],
        )
        sc_text_f4 = svc.evaluate_cluster(cl_text_f4, prof_f3)
        assert sc_text_f4.passed_hard_rules is False
        assert any("require_elevator_above_floor" in r for r in sc_text_f4.failed_rules)

    def test_r5p13_red_flags_elevator_non_central_condo_works_and_inquilini(
        self, db: Database
    ) -> None:
        # Broadened NO_ELEVATOR_HIGH_FLOOR triggers (incl. feminine & "non dotato di ascensore")
        for text in (
            "Palazzina priva di ascensore",
            "Stabile non dotato di ascensore",
            "Palazzina non munita di ascensore",
            "Appartamento non servito da ascensore",
            "Ascensore assente",
            "Ascensore non presente",
            "Ascensore mancante",
        ):
            codes = {f.code for f in detect_red_flags(description=text)}
            assert "NO_ELEVATOR_HIGH_FLOOR" in codes, f"Missed NO_ELEVATOR_HIGH_FLOOR for: {text!r}"

        assert "NO_ELEVATOR_HIGH_FLOOR" not in {
            f.code for f in detect_red_flags(description="Stabile dotato di ascensore")
        }

        # "Non centralizzato" must NOT trigger CENTRAL_HEATING or subtract building_features points
        assert "CENTRAL_HEATING" not in {
            f.code for f in detect_red_flags(heating_type="Non centralizzato")
        }
        svc = BuyerIntelligenceService(db)
        prof = build_default_profile(contract_type="sale")
        cl_non_cent = PropertyCluster(
            cluster_id="clu-r5p13-nc",
            comune="Milano",
            heating_type="Non centralizzato",
        )
        cl_cent = PropertyCluster(
            cluster_id="clu-r5p13-c",
            comune="Milano",
            heating_type="Centralizzato",
        )
        sc_nc = svc.evaluate_cluster(cl_non_cent, prof)
        sc_c = svc.evaluate_cluster(cl_cent, prof)
        assert sc_nc.subscores["building_features"] == 50.0
        assert sc_c.subscores["building_features"] == 47.0

        # "ci sono" immediate negation & "lavori straordinari non previsti/deliberati"
        for negated_works in (
            "Non ci sono lavori straordinari",
            "Lavori straordinari non previsti",
            "Lavori straordinari non deliberati",
            "Non ci sono abusi edilizi",
        ):
            codes = {f.code for f in detect_red_flags(description=negated_works)}
            assert "CONDO_WORKS_RISK" not in codes
            assert "ABUSO_AGIBILITA" not in codes

        # Broadened OCCUPATO_A_REDDITO: "con inquilino" triggers on sale, skipped on rent, negated by libero al rogito
        assert "OCCUPATO_A_REDDITO" in {
            f.code for f in detect_red_flags(description="Trilocale con inquilino 4+4", contract_type="sale")
        }
        assert "OCCUPATO_A_REDDITO" not in {
            f.code for f in detect_red_flags(description="Trilocale con inquilino", contract_type="rent")
        }
        assert "OCCUPATO_A_REDDITO" not in {
            f.code
            for f in detect_red_flags(
                description="Attualmente con inquilini e libero al rogito", contract_type="sale"
            )
        }
        assert "OCCUPATO_A_REDDITO" not in {
            f.code
            for f in detect_red_flags(
                description="Appartamento senza inquilini", contract_type="sale"
            )
        }

    def test_r5p16_r5d4_financials_enum_validation_and_equity_opportunity_cost(self) -> None:
        # Runtime enum validation
        with pytest.raises(ValueError, match="contract_type"):
            calculate_tco_mortgage(price_eur=300_000.0, contract_type="lease")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="seller_type"):
            calculate_tco_mortgage(price_eur=300_000.0, seller_type="agency")  # type: ignore[arg-type]
        for bad_opp in (-1.0, 31.0, float("nan"), True):
            with pytest.raises(ValueError, match="equity_opportunity_rate_pct"):
                calculate_tco_mortgage(
                    price_eur=300_000.0, equity_opportunity_rate_pct=bad_opp  # type: ignore[arg-type]
                )

        # Equity opportunity cost models foregone return on down payment + upfront cash
        no_opp = calculate_tco_mortgage(
            price_eur=350_000.0,
            down_payment_pct=20.0,
            comparable_monthly_rent_eur=1_500.0,
            equity_opportunity_rate_pct=0.0,
        )
        with_opp = calculate_tco_mortgage(
            price_eur=350_000.0,
            down_payment_pct=20.0,
            comparable_monthly_rent_eur=1_500.0,
            equity_opportunity_rate_pct=3.0,
        )
        assert no_opp.buy_vs_rent is not None
        assert with_opp.buy_vs_rent is not None
        assert with_opp.buy_vs_rent["equity_opportunity_rate_pct"] == 3.0
        assert with_opp.buy_vs_rent["opportunity_cost_5yr_eur"] > 0.0
        assert with_opp.buy_vs_rent["opportunity_cost_10yr_eur"] > with_opp.buy_vs_rent["opportunity_cost_5yr_eur"]
        assert with_opp.buy_vs_rent["buy_unrecoverable_5yr_eur"] > no_opp.buy_vs_rent["buy_unrecoverable_5yr_eur"]
        assert with_opp.buy_vs_rent["buy_unrecoverable_10yr_eur"] > no_opp.buy_vs_rent["buy_unrecoverable_10yr_eur"]
        assert "assumptions" in with_opp.buy_vs_rent
        assert "3%/yr" in with_opp.buy_vs_rent["assumptions"]

    async def test_r5d2_r5d3_ape_rf_validation_and_profile_hard_rules_financial_ctx_validation(
        self, db: Database
    ) -> None:
        from case_lombardia_mcp.intelligence import validate_financial_ctx, validate_hard_rules

        # R5D-2: assess_ape_epbd validates sqm (> 0 finite non-bool); detect_red_flags validates floor_num
        for bad_sqm in (0.0, -50.0, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match="sqm"):
                assess_ape_epbd("C", sqm=bad_sqm)  # type: ignore[arg-type]
        for bad_floor in (float("nan"), float("inf"), True, "3"):
            with pytest.raises(ValueError, match="floor_num"):
                detect_red_flags(title="Test", floor_num=bad_floor)  # type: ignore[arg-type]

        # R5D-3: validate_hard_rules rejects bools, strings, negative caps, non-list forbid_red_flags, bad max_hydro_risk
        for bad_rules in (
            {"max_price_eur": True},
            {"max_price_eur": -100},
            {"max_price_eur": "500000"},
            {"min_sqm": float("nan")},
            {"min_rooms": True},
            {"min_rooms": 2.5},
            {"forbid_auction": "yes"},
            {"forbid_red_flags": "ASTA_GIUDIZIARIA"},
            {"max_hydro_risk": "extreme"},
            {"min_ape_class": "Z"},
        ):
            with pytest.raises(ValueError, match="hard_rules"):
                validate_hard_rules(bad_rules)

        # R5D-3: validate_financial_ctx rejects malformed types/ranges
        for bad_fctx in (
            {"prima_casa": "not-a-bool"},
            {"seller_type": "agency"},
            {"down_payment_pct": 120.0},
            {"base_tan_pct": -1.0},
            {"term_years": True},
            {"term_years": 0},
            {"net_monthly_income": "N/A"},
            {"max_dti_pct": float("inf")},
        ):
            with pytest.raises(ValueError, match="financial_ctx"):
                validate_financial_ctx(bad_fctx)

        # save_profile enforces validate_hard_rules & validate_financial_ctx
        svc = BuyerIntelligenceService(db)
        bad_prof = build_default_profile(profile_id="r5d3-bad", contract_type="sale")
        bad_prof.hard_rules["max_price_eur"] = -1000.0
        with pytest.raises(ValueError, match="max_price_eur"):
            await svc.save_profile(bad_prof)

        # evaluate_cluster defensively guards against malformed rules/financial_ctx without crashing
        corrupt_prof = build_default_profile(profile_id="r5d3-corrupt", contract_type="sale")
        corrupt_prof.hard_rules = {
            "max_price_eur": "oops",
            "min_sqm": True,
            "min_rooms": "3",
            "forbid_red_flags": "ASTA_GIUDIZIARIA",
            "max_hydro_risk": 123,
            "require_elevator_above_floor": "high",
            "forbid_ground_or_basement": "false",
        }
        corrupt_prof.financial_ctx = {"max_dti_pct": "invalid"}
        corrupt_prof.commute_pois = [{"name": "Duomo", "max_min": "bad"}]
        cl = PropertyCluster(cluster_id="clu-r5d3", comune="Milano", min_price_eur=350_000.0, sqm=80.0)
        sc = svc.evaluate_cluster(cl, corrupt_prof)
        assert sc.passed_hard_rules is True

    async def test_r5r1_elevator_rule_respects_extracted_text_floor(self, db: Database) -> None:
        """R5R-1: Explicit text floor (1°/piano terra/3°) governs require_elevator_above_floor when floor_num is None."""
        svc = BuyerIntelligenceService(db)
        prof_req2 = build_default_profile(profile_id="r5r1-req2", contract_type="sale")
        prof_req2.hard_rules["require_elevator_above_floor"] = 2
        prof_req4 = build_default_profile(profile_id="r5r1-req4", contract_type="sale")
        prof_req4.hard_rules["require_elevator_above_floor"] = 4

        def _make_cluster(cid: str, title: str) -> PropertyCluster:
            flags = detect_red_flags(title=title, description="")
            return PropertyCluster(
                cluster_id=cid,
                canonical_title=title,
                comune="Milano",
                min_price_eur=280_000.0,
                sqm=70.0,
                floor_num=None,
                has_elevator=None,
                red_flags=flags,
            )

        cl_first = _make_cluster("clu-r5r1-1", "Bilocale al 1° piano senza ascensore")
        sc_first = svc.evaluate_cluster(cl_first, prof_req2)
        assert not any(r.startswith("require_elevator_above_floor") for r in sc_first.failed_rules)

        cl_ground = _make_cluster("clu-r5r1-0", "Appartamento al piano terra senza ascensore")
        sc_ground = svc.evaluate_cluster(cl_ground, prof_req2)
        assert not any(r.startswith("require_elevator_above_floor") for r in sc_ground.failed_rules)

        cl_rialz = _make_cluster("clu-r5r1-r", "Trilocale al piano rialzato senza ascensore")
        sc_rialz = svc.evaluate_cluster(cl_rialz, prof_req2)
        assert not any(r.startswith("require_elevator_above_floor") for r in sc_rialz.failed_rules)

        cl_third = _make_cluster("clu-r5r1-3", "3° piano senza ascensore")
        sc_third_req4 = svc.evaluate_cluster(cl_third, prof_req4)
        assert not any(
            r.startswith("require_elevator_above_floor") for r in sc_third_req4.failed_rules
        )
        sc_third_req2 = svc.evaluate_cluster(cl_third, prof_req2)
        assert any(
            r.startswith("require_elevator_above_floor") for r in sc_third_req2.failed_rules
        )

    def test_r5r2_rge_abbreviation_triggers_asta_giudiziaria_and_r5dr3_dead_helper_removed(
        self,
    ) -> None:
        """R5R-2: Protected R.G.E. stays in one clause with Tribunale; R5DR-3: _content_hash removed."""
        from case_lombardia_mcp.intelligence import deduplicator as dedup_mod

        flags = detect_red_flags(
            title="Appartamento Milano",
            description="Tribunale di Milano R.G.E. 123/2025",
        )
        assert any(rf.code == "ASTA_GIUDIZIARIA" for rf in flags)

        flags_rev = detect_red_flags(
            title="Procedura R.G.E. 123/2025 Tribunale di Milano",
            description="",
        )
        assert any(rf.code == "ASTA_GIUDIZIARIA" for rf in flags_rev)

        assert not hasattr(dedup_mod, "_content_hash")







