"""Authoritative Lombardia reference tables (provinces, OMI bboxes, Milano zones, airports, climate)."""

from __future__ import annotations

from dataclasses import dataclass

from case_lombardia_mcp.geo_math import haversine_m


@dataclass(frozen=True)
class ProvinceInfo:
    """Canonical metadata for a Lombardia administrative province."""

    sigla: str
    name: str
    istat_prov: str
    subito_ci: int
    immobiliare_capoluogo_id: int
    immobiliare_keyurl: str
    omi_prov: str
    capoluogo_lat: float
    capoluogo_lon: float
    climatic_zone: str


PROVINCES: dict[str, ProvinceInfo] = {
    "BG": ProvinceInfo(
        sigla="BG",
        name="Bergamo",
        istat_prov="016",
        subito_ci=1,
        immobiliare_capoluogo_id=7081,
        immobiliare_keyurl="Bergamo",
        omi_prov="BG",
        capoluogo_lat=45.6947,
        capoluogo_lon=9.66871,
        climatic_zone="E",
    ),
    "BS": ProvinceInfo(
        sigla="BS",
        name="Brescia",
        istat_prov="017",
        subito_ci=2,
        immobiliare_capoluogo_id=7329,
        immobiliare_keyurl="Brescia",
        omi_prov="BS",
        capoluogo_lat=45.5398,
        capoluogo_lon=10.2229,
        climatic_zone="E",
    ),
    "CO": ProvinceInfo(
        sigla="CO",
        name="Como",
        istat_prov="013",
        subito_ci=3,
        immobiliare_capoluogo_id=7559,
        immobiliare_keyurl="Como",
        omi_prov="CO",
        capoluogo_lat=45.8120,
        capoluogo_lon=9.08546,
        climatic_zone="E",
    ),
    "CR": ProvinceInfo(
        sigla="CR",
        name="Cremona",
        istat_prov="019",
        subito_ci=4,
        immobiliare_capoluogo_id=7705,
        immobiliare_keyurl="Cremona",
        omi_prov="CR",
        capoluogo_lat=45.1335,
        capoluogo_lon=10.0261,
        climatic_zone="E",
    ),
    "LC": ProvinceInfo(
        sigla="LC",
        name="Lecco",
        istat_prov="097",
        subito_ci=5,
        immobiliare_capoluogo_id=7826,
        immobiliare_keyurl="Lecco",
        omi_prov="LC",
        capoluogo_lat=45.8530,
        capoluogo_lon=9.39007,
        climatic_zone="E",
    ),
    "LO": ProvinceInfo(
        sigla="LO",
        name="Lodi",
        istat_prov="098",
        subito_ci=6,
        immobiliare_capoluogo_id=7905,
        immobiliare_keyurl="Lodi",
        omi_prov="LO",
        capoluogo_lat=45.3129,
        capoluogo_lon=9.49785,
        climatic_zone="E",
    ),
    "MB": ProvinceInfo(
        sigla="MB",
        name="Monza e della Brianza",
        istat_prov="108",
        subito_ci=9,
        immobiliare_capoluogo_id=8044,
        immobiliare_keyurl="Monza",
        omi_prov="MI",  # AdE OMI groups all MB municipalities under MI
        capoluogo_lat=45.5840,
        capoluogo_lon=9.27301,
        climatic_zone="E",
    ),
    "MI": ProvinceInfo(
        sigla="MI",
        name="Milano",
        istat_prov="015",
        subito_ci=8,
        immobiliare_capoluogo_id=8042,
        immobiliare_keyurl="Milano",
        omi_prov="MI",
        capoluogo_lat=45.4637,
        capoluogo_lon=9.18813,
        climatic_zone="E",
    ),
    "MN": ProvinceInfo(
        sigla="MN",
        name="Mantova",
        istat_prov="020",
        subito_ci=7,
        immobiliare_capoluogo_id=8153,
        immobiliare_keyurl="Mantova",
        omi_prov="MN",
        capoluogo_lat=45.1604,
        capoluogo_lon=10.7977,
        climatic_zone="E",
    ),
    "PV": ProvinceInfo(
        sigla="PV",
        name="Pavia",
        istat_prov="018",
        subito_ci=10,
        immobiliare_capoluogo_id=8303,
        immobiliare_keyurl="Pavia",
        omi_prov="PV",
        capoluogo_lat=45.1859,
        capoluogo_lon=9.15659,
        climatic_zone="E",
    ),
    "SO": ProvinceInfo(
        sigla="SO",
        name="Sondrio",
        istat_prov="014",
        subito_ci=11,
        immobiliare_capoluogo_id=8444,
        immobiliare_keyurl="Sondrio",
        omi_prov="SO",
        capoluogo_lat=46.1713,
        capoluogo_lon=9.86933,
        climatic_zone="F",
    ),
    "VA": ProvinceInfo(
        sigla="VA",
        name="Varese",
        istat_prov="012",
        subito_ci=12,
        immobiliare_capoluogo_id=8595,
        immobiliare_keyurl="Varese",
        omi_prov="VA",
        capoluogo_lat=45.8176,
        capoluogo_lon=8.82638,
        climatic_zone="E",
    ),
}

LOMBARDIA_PROVINCE_CODES: frozenset[str] = frozenset(PROVINCES.keys())
OMI_PROVINCE_CODES: tuple[str, ...] = (
    "BG",
    "BS",
    "CO",
    "CR",
    "LC",
    "LO",
    "MI",
    "MN",
    "PV",
    "SO",
    "VA",
)

# Coarse overlapping WGS84 bboxes (min_lat, min_lon, max_lat, max_lon) for all 11 AdE OMI provinces.
# Intentionally padded so border towns and exclaves (e.g., San Colombano al Lambro in MI, MB under MI)
# always match their true OMI province.
OMI_PROVINCE_BBOXES: dict[str, tuple[float, float, float, float]] = {
    "BG": (45.40, 9.40, 46.15, 10.22),
    "BS": (45.16, 9.80, 46.38, 10.90),
    "CO": (45.62, 8.88, 46.28, 9.45),
    "CR": (44.92, 9.48, 45.52, 10.56),
    "LC": (45.62, 9.22, 46.22, 9.62),
    "LO": (45.05, 9.30, 45.48, 9.92),
    "MI": (45.14, 8.70, 45.76, 9.60),  # Covers MI + MB + San Colombano al Lambro exclave
    "MN": (44.88, 10.25, 45.45, 11.48),
    "PV": (44.65, 8.50, 45.40, 9.55),
    "SO": (46.02, 9.25, 46.68, 10.65),
    "VA": (45.55, 8.50, 46.15, 9.05),
}

# All 18 live-verified Milano Subito Hades zone keys (to=015146)
MILANO_SUBITO_ZONES: dict[str, str] = {
    "015146-1": "Centro storico",
    "015146-2": "Garibaldi/Isola/Centrale",
    "015146-3": "Testi/Monza/Via Padova",
    "015146-4": "Loreto/Abruzzi/Indipendenza",
    "015146-5": "Lambrate/Città Studi",
    "015146-6": "Argonne/Forlanini/Mecenate",
    "015146-7": "Umbria/C.so 22 Marzo",
    "015146-8": "Lodi/Corvetto/Ripamonti",
    "015146-9": "Rogoredo/Chiesa Rossa",
    "015146-10": "Tibaldi/Romolo/Famagosta",
    "015146-11": "P.ta Genova/Solari/Papiniano",
    "015146-12": "Barona/Lorenteggio/L.Moro",
    "015146-13": "Baggio/Forze Armate/B.Nere",
    "015146-14": "Vercelli/Fiera/Sempione",
    "015146-15": "San Siro/Bonola/Trenno",
    "015146-16": "Certosa/Q.Oggiaro/Bovisa",
    "015146-17": "Affori/Ornato/Niguarda",
    "015146-18": "Jenner/Maciachini/Zara",
}


@dataclass(frozen=True)
class AirportCorridor:
    """Static Lombardia airport reference for zero-Overpass aviation noise corridor checks."""

    code: str
    icao: str
    name: str
    lat: float
    lon: float
    runway_headings_deg: tuple[float, ...]
    high_noise_radius_km: float
    moderate_noise_radius_km: float
    notes: str


LOMBARDIA_AIRPORTS: tuple[AirportCorridor, ...] = (
    AirportCorridor(
        code="LIN",
        icao="LIML",
        name="Milano Linate",
        lat=45.4451,
        lon=9.2767,
        runway_headings_deg=(175.0, 355.0),
        high_noise_radius_km=3.0,
        moderate_noise_radius_km=6.0,
        notes="Runway 18/36 N-S corridor impacts Segrate, Forlanini, Peschiera Borromeo.",
    ),
    AirportCorridor(
        code="MXP",
        icao="LIMC",
        name="Milano Malpensa",
        lat=45.6306,
        lon=8.7281,
        runway_headings_deg=(170.0, 350.0),
        high_noise_radius_km=4.0,
        moderate_noise_radius_km=8.0,
        notes="Dual runways 17L/35R & 17R/35L impact Somma Lombardo, Lonate Pozzolo, Cardano al Campo.",
    ),
    AirportCorridor(
        code="BGY",
        icao="LIME",
        name="Bergamo Orio al Serio",
        lat=45.6739,
        lon=9.7042,
        runway_headings_deg=(100.0, 280.0),
        high_noise_radius_km=3.5,
        moderate_noise_radius_km=7.0,
        notes="Runway 10/28 E-W corridor impacts Orio, Grassobbio, Seriate, Bergamo Sud.",
    ),
    AirportCorridor(
        code="VBS",
        icao="LIPO",
        name="Brescia Montichiari",
        lat=45.4289,
        lon=10.3306,
        runway_headings_deg=(140.0, 320.0),
        high_noise_radius_km=3.0,
        moderate_noise_radius_km=5.5,
        notes="Runway 14/32 with cargo and night flight operations.",
    ),
    AirportCorridor(
        code="LIMB",
        icao="LIMB",
        name="Milano Bresso (GA/Heli)",
        lat=45.5416,
        lon=9.2028,
        runway_headings_deg=(180.0, 360.0),
        high_noise_radius_km=0.8,
        moderate_noise_radius_km=1.5,
        notes="General aviation & 118 medical helicopter base near Parco Nord Milano.",
    ),
)

CLIMATIC_ZONES: dict[str, str] = {sigla: info.climatic_zone for sigla, info in PROVINCES.items()}

ATTRIBUTIONS: dict[str, str] = {
    "ade_catasto": "Agenzia delle Entrate – Cartografia Catastale (CC-BY 4.0)",
    "rl_catasto": "Regione Lombardia – Geoportale (CatastoRL, CC0, geometrie al 30/06/2021)",
    "ade_omi": "Agenzia delle Entrate – OMI (CC-BY 4.0)",
    "omi_portale": "OMI Portale open-data mirror (CC-BY 4.0 from Agenzia delle Entrate)",
    "milano_ckan": "Comune di Milano Open Data – Zone OMI (CC-BY 4.0)",
    "ispra_idrogeo": "ISPRA – IdroGEO (IFFI / PAI / PGRA)",
    "rl_geoportale": "Regione Lombardia – Geoportale (Attestato Territorio / PRIM / Pericolosità Sismica, CC0)",
    "rl_opendata": "Regione Lombardia – Open Data (CC0)",
    "dpc_seismic": "Dipartimento della Protezione Civile – Classificazione Sismica (Maggio 2025, CC-BY 4.0)",
    "ingv_mps04": "INGV – MPS04 (CC-BY 4.0)",
    "osm": "OpenStreetMap contributors (ODbL)",
    "open_meteo": "Open-Meteo (CC-BY 4.0)",
    "google_maps": "Google Maps Platform",
}


def to_omi_province(sigla: str) -> str:
    """Map any of the 12 Lombardia province codes or names to its AdE OMI province (MB -> MI)."""
    info = resolve_province(sigla)
    if info is None:
        raise ValueError(f"Unknown Lombardia province code: {sigla!r}")
    return info.omi_prov


def resolve_province(query: str) -> ProvinceInfo | None:
    """Resolve a province by 2-letter sigla, name, 3-digit ISTAT code, or Subito ci."""
    q = query.strip()
    if not q:
        return None
    upper = q.upper()
    if upper in PROVINCES:
        return PROVINCES[upper]
    q_low = q.lower()
    for info in PROVINCES.values():
        if info.name.lower() == q_low or info.istat_prov == q or str(info.subito_ci) == q:
            return info
    # Partial match fallback (e.g. "monza", "monza brianza")
    if "monza" in q_low or "brianza" in q_low:
        return PROVINCES["MB"]
    for info in PROVINCES.values():
        if q_low in info.name.lower():
            return info
    return None


def get_climatic_zone(provincia: str | None) -> str:
    """Return Italian climatic zone ('F' for SO, 'E' for rest of Lombardia)."""
    if not provincia:
        return "E"
    info = resolve_province(provincia)
    if info is not None:
        return info.climatic_zone
    return CLIMATIC_ZONES.get(provincia.strip().upper(), "E")


def candidate_omi_provinces(lat: float, lon: float) -> list[str]:
    """Return ordered OMI province codes whose coarse overlapping bbox contains (lat, lon).

    Sorted nearest-first by distance to province capoluogo (taking min distance across MI & MB for MI)
    so single-province lookups hit on the first check while border points cleanly check all overlaps.
    """
    matches: list[str] = []
    for prov, (min_lat, min_lon, max_lat, max_lon) in OMI_PROVINCE_BBOXES.items():
        if min_lat <= lat <= max_lat and min_lon <= lon <= max_lon:
            matches.append(prov)

    def _dist_to_prov(prov: str) -> float:
        if prov == "MI":
            return min(
                haversine_m(lat, lon, PROVINCES["MI"].capoluogo_lat, PROVINCES["MI"].capoluogo_lon),
                haversine_m(lat, lon, PROVINCES["MB"].capoluogo_lat, PROVINCES["MB"].capoluogo_lon),
            )
        info = PROVINCES[prov]
        return haversine_m(lat, lon, info.capoluogo_lat, info.capoluogo_lon)

    if matches:
        matches.sort(key=_dist_to_prov)
        return matches

    # Border-overridden coordinate slightly outside all boxes: return 2 nearest OMI provinces
    ordered = sorted(OMI_PROVINCE_CODES, key=_dist_to_prov)
    return ordered[:2]
