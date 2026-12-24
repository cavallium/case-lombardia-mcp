"""Italian real-estate address, street/toponym, civic, floor, APE, and text normalizers."""

from __future__ import annotations

import re
import unicodedata

# Standard Italian stopwords + generic real-estate filler words for Jaccard text overlap
ITALIAN_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "ad",
        "agli",
        "ai",
        "al",
        "alla",
        "alle",
        "allo",
        "anche",
        "appartamento",
        "avere",
        "casa",
        "che",
        "chi",
        "ci",
        "come",
        "con",
        "cui",
        "da",
        "dagli",
        "dai",
        "dal",
        "dalla",
        "dalle",
        "dallo",
        "degli",
        "dei",
        "del",
        "della",
        "delle",
        "dello",
        "di",
        "e",
        "ed",
        "essere",
        "fra",
        "gli",
        "ha",
        "hanno",
        "i",
        "il",
        "immobile",
        "in",
        "la",
        "le",
        "li",
        "lo",
        "ma",
        "mq",
        "m2",
        "molto",
        "ne",
        "negli",
        "nei",
        "nel",
        "nella",
        "nelle",
        "nello",
        "non",
        "o",
        "od",
        "ogni",
        "per",
        "piu",
        "presso",
        "quella",
        "quelle",
        "quelli",
        "quello",
        "questa",
        "queste",
        "questi",
        "questo",
        "se",
        "senza",
        "si",
        "solo",
        "sono",
        "stata",
        "stato",
        "su",
        "sugli",
        "sui",
        "sul",
        "sulla",
        "sulle",
        "sullo",
        "tra",
        "tutta",
        "tutte",
        "tutti",
        "tutto",
        "un",
        "una",
        "uno",
        "vendesi",
        "vendita",
        "affittasi",
        "affitto",
        "vicino",
        "zona",
    }
)

# Ordered toponym / prefix expansions applied on lowercased, accent-stripped Italian streets.
# s.ta MUST come before s. so "s.ta" expands to "santa" rather than "san ta".
_TOPONYM_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bv\.le\.?(?=\s|$)"), "viale"),
    (re.compile(r"\bvle\.?(?=\s|$)"), "viale"),
    (re.compile(r"^v\.(?=\s)"), "viale"),
    (re.compile(r"\bc\.so\.?(?=\s|$)"), "corso"),
    (re.compile(r"\bcso\.?(?=\s|$)"), "corso"),
    (re.compile(r"\bp\.zza\.?(?=\s|$)"), "piazza"),
    (re.compile(r"\bp\.za\.?(?=\s|$)"), "piazza"),
    (re.compile(r"\bpzza\.?(?=\s|$)"), "piazza"),
    (re.compile(r"\bpza\.?(?=\s|$)"), "piazza"),
    (re.compile(r"\bp\.le\.?(?=\s|$)"), "piazzale"),
    (re.compile(r"\bple\.?(?=\s|$)"), "piazzale"),
    (re.compile(r"\bp\.ta\.?(?=\s|$)"), "porta"),
    (re.compile(r"\bl\.go\.?(?=\s|$)"), "largo"),
    (re.compile(r"\blgo\.?(?=\s|$)"), "largo"),
    (re.compile(r"\bstr\.(?=\s|$)"), "strada"),
    (re.compile(r"\bvic\.(?=\s|$)"), "vicolo"),
    (re.compile(r"\btrav\.(?=\s|$)"), "traversa"),
    (re.compile(r"\bloc\.(?=\s|$)"), "localita"),
    (re.compile(r"\bfraz\.(?=\s|$)"), "frazione"),
    (re.compile(r"\bs\.ta\.?(?=\s|$)"), "santa"),
    (re.compile(r"\bs\.(?=\s|$)"), "san"),
)

_SNC_RE = re.compile(r"(?:^|[\s,])s\.?\s*n\.?\s*c\.?(?=$|[\s,])", re.IGNORECASE)
_CAP_CITY_TAIL_RE = re.compile(r"(?:\s*[-–]\s*|\s*,\s*|\s+)\b\d{5}\b.*$")
_PROV_TAIL_RE = re.compile(r"\s*\([a-z]{2}\)\s*$")
_CIVIC_ONLY_RE = re.compile(
    r"^(?:(?:n\.?|n°|nr\.?|civ\.?)\s*)?(\d{1,5}(?:\s*[-/]\s*(?:\d{1,5}|[a-z]{1,3})|\s*(?:bis|ter|quater|[a-z]))?)$",
    re.IGNORECASE,
)
_TRAILING_CIVIC_RE = re.compile(
    r"^(.*?)(?:[\s,]+(?:n\.?|n°|nr\.?|civ\.?)\s*|[\s,]+)(\d{1,5}(?:\s*[-/]\s*(?:\d{1,5}|[a-z]{1,3})|\s*(?:bis|ter|quater|[a-z]))?)$",
    re.IGNORECASE,
)

_TOP_FLOOR_RE = re.compile(r"\b(?:ultimo|attico|superattico|mansarda|sottotetto)\b")
_SEMINTERRATO_RE = re.compile(r"\b(?:seminterrato|interrato|sottostrada|s1|s-1|-1)\b")
_RIALZATO_RE = re.compile(r"\b(?:rialzato|rialz\.?|p\.?r\.?|piano\s+rialzato)\b")
_AMMEZZATO_RE = re.compile(r"\b(?:ammezzato|mezzanino)\b|(?:^|\s)m(?:\s|$)")
_TERRA_RE = re.compile(r"\b(?:terra|p\.?t\.?|piano\s+0|piano\s+zero)\b|(?:^|\s)t(?:\s|$)")
_FLOOR_OF_TOTAL_RE = re.compile(r"\b(\d{1,2})\s*[°º]?\s*(?:su|di|/)\s*(\d{1,2})\b")
_FLOOR_INT_RE = re.compile(r"\b(\d{1,2})\s*[°º]?\b")

_ITALIAN_ORDINALS: dict[str, float] = {
    "primo": 1.0,
    "secondo": 2.0,
    "terzo": 3.0,
    "quarto": 4.0,
    "quinto": 5.0,
    "sesto": 6.0,
    "settimo": 7.0,
    "ottavo": 8.0,
    "nono": 9.0,
    "decimo": 10.0,
    "undicesimo": 11.0,
    "dodicesimo": 12.0,
}

_APE_EXPLICIT_RE = re.compile(
    r"(?:classe\s*(?:energetica\s*)?)?\b(A4|A3|A2|A1|A\+|A|B|C|D|E|F|G)\b",
    re.IGNORECASE,
)
_APE_MISSING_RE = re.compile(
    r"\b(?:esente|non\s+soggett|in\s+attesa|in\s+fase|da\s+definire|n/?d|n/?a)\b",
    re.IGNORECASE,
)


def strip_accents(text: str) -> str:
    """Strip Unicode combining diacritics using NFD normalization."""
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def normalize_text(text: str | None) -> str:
    """Lowercase, NFD accent-strip, normalize apostrophes and collapse whitespace."""
    if not text:
        return ""
    cleaned = strip_accents(text).lower()
    cleaned = cleaned.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", cleaned).strip()


def tokenize_italian(text: str | None) -> set[str]:
    """Return stopword-filtered alphanumeric tokens for Italian text overlap scoring."""
    norm = normalize_text(text)
    if not norm:
        return set()
    raw_tokens = re.findall(r"[a-z0-9]{2,}", norm)
    return {tok for tok in raw_tokens if tok not in ITALIAN_STOPWORDS and not tok.isdigit()}


def _clean_civic(raw_civic: str) -> str:
    """Canonicalize an Italian civic number (e.g. '124/A' -> '124a', '15 bis' -> '15bis')."""
    s = normalize_text(raw_civic)
    # Range of two numbers (e.g. '21-23' or '21/23') -> keep hyphenated
    range_m = re.fullmatch(r"0*(\d+)\s*[-/]\s*0*(\d+)", s)
    if range_m:
        return f"{int(range_m.group(1))}-{int(range_m.group(2))}"
    # Number + optional letter / bis / ter / quater
    alnum_m = re.fullmatch(r"0*(\d+)\s*[-/]?\s*([a-z]+)?", s)
    if alnum_m:
        num = str(int(alnum_m.group(1)))
        suffix = alnum_m.group(2) or ""
        return f"{num}{suffix}"
    return re.sub(r"[\s/]+", "", s)


def normalize_address(raw: str | None) -> tuple[str | None, str | None]:
    """Normalize an Italian address string into canonical `(street_norm, civic_norm)`.

    Handles NFD accent stripping, Italian toponym abbreviations (`v.`/`v.le`->`viale`,
    `c.so`->`corso`, `p.za`/`p.zza`->`piazza`, `p.le`->`piazzale`, `l.go`->`largo`,
    `str.`->`strada`, `s.`/`s.ta`->`san`/`santa`), CAP/city tail stripping, and clean
    street vs. civic splitting without breaking numbered street names like `Corso 22 Marzo`.
    """
    if not raw:
        return None, None

    text = normalize_text(raw)
    if not text:
        return None, None

    # Strip CAP + city tails (e.g. ", 20127 Milano (MI)" or "- 20123 Milano")
    text = _CAP_CITY_TAIL_RE.sub("", text)
    text = _PROV_TAIL_RE.sub("", text).strip(" ,;-")

    # Handle comma-separated parts: distinguish "Via Torino, 21" from "Via Torino 21, Milano"
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) >= 2:
        if _CIVIC_ONLY_RE.fullmatch(parts[1]):
            text = f"{parts[0]} {parts[1]}"
        else:
            text = parts[0]
    elif parts:
        text = parts[0]

    # Strip "s.n.c." / "snc" BEFORE expanding "s." -> "san"
    has_snc = bool(_SNC_RE.search(text))
    if has_snc:
        text = _SNC_RE.sub(" ", text).strip()

    # Expand Italian street toponyms
    for pattern, replacement in _TOPONYM_PATTERNS:
        text = pattern.sub(replacement, text)

    text = re.sub(r"\s+", " ", text).strip(" ,;-")
    if not text:
        return None, None

    civic_norm: str | None = None
    street_part = text

    if not has_snc:
        m = _TRAILING_CIVIC_RE.match(text)
        if m:
            candidate_street = m.group(1).strip(" ,;-")
            candidate_civic = m.group(2).strip()
            # Ensure we still have a meaningful street name before the civic
            if candidate_street and any(ch.isalpha() for ch in candidate_street):
                street_part = candidate_street
                civic_norm = _clean_civic(candidate_civic)

    # Clean residual punctuation from street_norm (keep internal spaces and alphanumeric)
    street_part = re.sub(r"[^\w\s']", " ", street_part)
    street_part = re.sub(r"\s+", " ", street_part).strip()

    return (street_part or None), civic_norm


normalize_street = normalize_address


def normalize_floor(raw: str | int | float | None) -> tuple[float | None, bool]:
    """Normalize an Italian floor label into `(floor_num, is_top_floor)`.

    Mappings:
      - `seminterrato` / `S1` / `interrato` -> `-1.0`
      - `terra` / `PT` / `T` -> `0.0`
      - `rialzato` / `PR` -> `0.5`
      - `ammezzato` / `M` -> `0.7`
      - `1..40` (or Italian ordinals `primo`..`dodicesimo`) -> `float`
      - `ultimo` / `attico` / `mansarda` / `N su N` -> `is_top_floor = True`
    """
    if raw is None:
        return None, False

    if isinstance(raw, (int, float)):
        val = float(raw)
        if -5.0 <= val <= 40.0:
            return val, False
        return None, False

    text = normalize_text(str(raw))
    if not text:
        return None, False

    is_top = bool(_TOP_FLOOR_RE.search(text))

    # Special named floors
    if _SEMINTERRATO_RE.search(text):
        return -1.0, is_top
    if _RIALZATO_RE.search(text):
        return 0.5, is_top
    if _AMMEZZATO_RE.search(text):
        return 0.7, is_top
    if _TERRA_RE.search(text):
        return 0.0, is_top

    # "N su M" / "N di M" / "N/M" (e.g. "5 su 5", "Piano 3 di 6")
    of_total = _FLOOR_OF_TOTAL_RE.search(text)
    if of_total:
        num = int(of_total.group(1))
        tot = int(of_total.group(2))
        if 0 <= num <= 40:
            if tot > 0 and num == tot:
                is_top = True
            return float(num), is_top

    # Italian ordinal words (primo .. dodicesimo)
    for word, val in _ITALIAN_ORDINALS.items():
        if re.search(rf"\b{word}\b", text):
            return val, is_top

    # Plain integer 0..40 (e.g. "3° piano", "Piano 4", "6")
    int_m = _FLOOR_INT_RE.search(text)
    if int_m:
        num = int(int_m.group(1))
        if 0 <= num <= 40:
            return float(num), is_top

    return None, is_top


def normalize_ape_class(raw: str | None) -> str | None:
    """Normalize an Italian APE energy class label to `A4..G` or `None` if unknown/exempt."""
    if not raw:
        return None
    text = raw.strip()
    if not text or _APE_MISSING_RE.search(text):
        return None
    m = _APE_EXPLICIT_RE.search(text)
    if not m:
        return None
    token = m.group(1).upper()
    if token == "A+":
        return "A2"
    if token == "A":
        return "A1"
    return token


def normalize_agency_name(raw: str | None) -> str | None:
    """Normalize an Italian real-estate agency name for dedup & same-agency checks."""
    if not raw:
        return None
    norm = normalize_text(raw)
    # Strip common Italian corporate suffixes
    norm = re.sub(r"\b(?:s\.?r\.?l\.?|s\.?p\.?a\.?|s\.?n\.?c\.?|s\.?a\.?s\.?|immobiliare)\b", " ", norm)
    norm = re.sub(r"[^\w\s]", " ", norm)
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm or normalize_text(raw) or None
