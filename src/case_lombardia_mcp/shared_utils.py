"""Canonical shared utilities across core, portals, territorial, maps, and intelligence layers."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable, Mapping
from typing import Any

from case_lombardia_mcp.models import HazardRiskTier

# Canonical Italian APE energy class ordering: lower rank = higher energy efficiency.
ENERGY_CLASS_ORDER: dict[str, int] = {
    "A4": 0,
    "A3": 1,
    "A2": 2,
    "A1": 3,
    "B": 4,
    "C": 5,
    "D": 6,
    "E": 7,
    "F": 8,
    "G": 9,
}

TIER_RANK: dict[HazardRiskTier, int] = {
    "unknown": 0,
    "low": 1,
    "moderate": 2,
    "high": 3,
    "very_high": 4,
}

_SEISMIC_ZONE_MAP: dict[str, HazardRiskTier] = {
    "1": "very_high",
    "2": "high",
    "3": "moderate",
    "3A": "moderate",
    "3B": "moderate",
    "3S": "moderate",
    "4": "low",
}

_TOP_FLOOR_RE = re.compile(r"\b(?:ultimo|attico|superattico|mansarda|sottotetto)\b")
_FLOOR_NEG_RE = re.compile(r"(?:^|(?<!\d)(?<!\d[°º])\s|[,:(/])-([1-5])(?:\b|$)")
_FLOOR_S_NEG_RE = re.compile(r"\bs-?([1-5])\b")
_SEMINTERRATO_RE = re.compile(
    r"\b(?:seminterrato|seminterr\.?|interrato|sottostrada|sottosuolo)\b|(?:^|\s)s(?:\s|$|,|/(?=\s*\d))"
)
_RIALZATO_RE = re.compile(
    r"\b(?:rialzato|rialz\.?|p\.?r\.?|piano\s+rialzato)\b|(?:^|\s)r(?:\s|$|,|/(?=\s*\d))"
)
_RIALZATO_SINGLE_STORY_RE = re.compile(
    r"(?:(?:^|\s)(?:r|p\.?r\.?|rialzato|piano\s+rialzato))\s*(?:/|su|di)\s*1(?!\d)(?!\s*livell[oi]\b)\b"
)
_AMMEZZATO_RE = re.compile(r"\b(?:ammezzato|mezzanino)\b|(?:^|\s)m(?:\s|$|,|/(?=\s*\d))")
_TERRA_RE = re.compile(
    r"\b(?:terra|p\.?t\.?|piano\s+0|piano\s+zero)\b|(?:^|\s)t(?:\s|$|,|/(?=\s*\d))"
)
_TERRA_SINGLE_STORY_RE = re.compile(
    r"(?:(?:^|\s)(?:t|p\.?t\.?|terra|piano\s+0|piano\s+zero))\s*(?:/|su|di)\s*1(?!\d)(?!\s*livell[oi]\b)\b"
)
_FLOOR_OF_TOTAL_RE = re.compile(
    r"(?<!-)\b(\d{1,2})\s*[°º]?(?:\s*piano)?\s*(?:su|di|/)\s*(\d{1,2})(?!\s*livell[oi]\b)\b"
)
_FLOOR_COUNT_PHRASE_RE = re.compile(
    r"(?:\b(?:dispost[oaie]\s+)?su\s+\d+\s+livell[oi]\b"
    r"|\b\d+\s+livell[oi]\b"
    r"|\b(?:(?:edificio|palazzina|stabile|contesto|fabbricato)\s+)?(?:di\s+)?\d+\s+piani(?:\s+total[ei])?\b)"
)
_FLOOR_INT_RE = re.compile(r"(?<!-)(?<!- )\b(\d{1,3})\s*[°º]?\b")

ITALIAN_ORDINALS: dict[str, float] = {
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

_APE_MISSING_RE = re.compile(
    r"\b(?:"
    r"esente|"
    r"non\s+soggett\w*|"
    r"esclus\w*|"
    r"in\s+corso|"
    r"in\s+fase|"
    r"da\s+definir\w*|"
    r"da\s+certificar\w*|"
    r"in\s+attesa|"
    r"non\s+indicat\w*|"
    r"non\s+classific\w*|"
    r"n\s*/\s*[da]|"
    r"n\.?\s*c\.?|"
    r"n\.?\s*d\.?"
    r")\b",
    re.IGNORECASE,
)

# Parenthetical or metric-only missing notes (e.g. "Classe G (EPgl non indicato)", "B: IPE n.d.")
_APE_METRIC_NOTE_RE = re.compile(
    r"\([^)]*\)|\b(?:epgl(?:[.,_\s-]*nren)?|ipe)\s*[:=–—-]?\s*(?:non\s+indicat\w*\b|n\s*/\s*[da]\b|n\.?\s*[cd](?:\.(?!\w)|\b))",
    re.IGNORECASE,
)

# Whole-string APE code or leading code followed by trailing parenthetical / kWh metric (e.g. "g (290 kWh/m2a)")
_APE_WHOLE_OR_LEADING_RE = re.compile(
    r"^\s*(A4|A3|A2|A1|A\+|[A-G])(?![A-Za-z0-9+'’])"
    r"(?:\s*(?:$|\([^)]*\)\s*$|[-–—/:|]?\s*(?:(?:ipe|ep(?:gl(?:[.,_\s-]*nren)?)?)\s*[:=]?\s*)?(?:>=|<=|[<>≥≤])?\s*[\d.,]+\s*(?:kwh|ep|m2|m²).*$))",
    re.IGNORECASE,
)

# Explicit APE context before class letter (e.g. "Classe energetica: B", "APE D", "Classe A+")
_APE_CONTEXT_RE = re.compile(
    r"\b(?:classe(?:\s+energ(?:etica|\.?))?|ape|certificaz\w*\s+energ\w*|energ(?:etica|\.?))"
    r"([\s:=–—-]{0,6})(A4|A3|A2|A1|A\+|[A-G])(?![A-Za-z0-9+'’])",
    re.IGNORECASE,
)

# Prose word following lowercase 'a'/'e' (excluding APE energy-metric keywords)
_APE_PROSE_FOLLOW_RE = re.compile(
    r"^\s+(?!(?:kwh|ipe|epgl|ep\b))[a-zà-öø-ÿ]{2,}",
    re.IGNORECASE,
)

# Unambiguous Italian boilerplate phrases after 'A' even in ALL-CAPS without explicit ':'/'=' separator
_APE_A_BOILERPLATE_FOLLOW_RE = re.compile(
    r"^\s+(?:carico|cura|norma|richiesta|disposizione)\b",
    re.IGNORECASE,
)

# Unambiguous multi-character Italian APE tokens anywhere in a clean APE field
_APE_MULTICHAR_RE = re.compile(
    r"(?<![A-Za-z0-9])(A4|A3|A2|A1|A\+)(?![A-Za-z0-9+'’])",
    re.IGNORECASE,
)


def parse_finite_float(val: Any) -> float | None:
    """Parse a scalar into a finite float, rejecting None, booleans, NaN, and Inf."""
    if val is None or isinstance(val, bool):
        return None
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def validate_finite_float(name: str, value: Any) -> float:
    """Validate that `value` is a finite non-bool real number and return it as `float`."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def validate_positive_float(name: str, value: Any) -> float:
    """Validate that `value` is a finite positive (> 0) non-bool real number."""
    val = validate_finite_float(name, value)
    if val <= 0.0:
        raise ValueError(f"{name} must be a positive finite number (> 0), got {value!r}")
    return val


def validate_non_negative_float(name: str, value: Any) -> float:
    """Validate that `value` is a finite non-negative (>= 0) non-bool real number."""
    val = validate_finite_float(name, value)
    if val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return val


def strip_accents(text: str) -> str:
    """Strip Unicode combining diacritics using NFD normalization."""
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def fold_italian(text: str) -> str:
    """Unicode NFD accent-strip, lowercase, normalize quotes, and collapse whitespace."""
    if not text:
        return ""
    cleaned = strip_accents(text).lower()
    cleaned = (
        cleaned.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_istat_code(raw: Any) -> str | None:
    """Normalize an Italian municipality ISTAT code to 6 zero-padded digits or None if invalid.

    - Rejects empty strings, booleans, non-digits, and all-zero codes (never turns '' into '000000').
    - Slices 7/8-digit Regione Lombardia prefixed codes (e.g. '03015146' -> '015146').
    """
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, float):
        if not math.isfinite(raw) or not raw.is_integer() or raw <= 0:
            return None
        s = str(int(raw))
    elif isinstance(raw, int):
        if raw <= 0:
            return None
        s = str(raw)
    else:
        s = str(raw).strip()

    if not s or not (s.isascii() and s.isdigit()):
        return None
    if len(s) in (7, 8):
        s = s[-6:]
    elif len(s) > 8:
        return None
    code = s.zfill(6)
    if code == "000000":
        return None
    return code


def normalize_floor(raw: Any) -> tuple[float | None, bool]:
    """Canonical Italian floor parser returning `(floor_num, is_top_floor)`.

    Mappings:
      - Signed negatives `-1..-5`, `S1..S5`, `S-1`, `seminterrato`, `interrato` -> `-1.0..-5.0`
      - `terra` (word-bounded), `PT`, `T`, `0` -> `0.0`
      - `rialzato`, `PR`, `R` -> `0.5`
      - `ammezzato`, `mezzanino`, `M` -> `0.7`
      - `N su M` / `N di M` / `N/M` -> `float(N)` and `is_top_floor=True` when `N == M`
      - Italian ordinals `primo`..`dodicesimo` -> `1.0..12.0`
      - Plain integers in `-5..40` -> `float`
      - `ultimo`, `attico`, `superattico`, `mansarda`, `sottotetto` -> `is_top_floor=True`
    """
    if raw is None or isinstance(raw, bool):
        return None, False

    if isinstance(raw, (int, float)):
        if not math.isfinite(raw):
            return None, False
        val = float(raw)
        if -5.0 <= val <= 40.0:
            return val, False
        return None, False

    text = fold_italian(str(raw))
    if not text:
        return None, False

    is_top = bool(_TOP_FLOOR_RE.search(text))

    # Signed negative floors BEFORE positive integers
    neg_m = _FLOOR_NEG_RE.search(text)
    if neg_m:
        return -float(int(neg_m.group(1))), is_top

    s_neg_m = _FLOOR_S_NEG_RE.search(text)
    if s_neg_m:
        return -float(int(s_neg_m.group(1))), is_top

    if _SEMINTERRATO_RE.search(text):
        return -1.0, is_top
    if _RIALZATO_RE.search(text):
        if _RIALZATO_SINGLE_STORY_RE.search(text):
            is_top = True
        return 0.5, is_top
    if _AMMEZZATO_RE.search(text):
        return 0.7, is_top
    if _TERRA_RE.search(text):
        if _TERRA_SINGLE_STORY_RE.search(text):
            is_top = True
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
    for word, val in ITALIAN_ORDINALS.items():
        if re.search(rf"\b{word}\b", text):
            return val, is_top

    # Plain positive integer 0..40 (never matching digits preceded by '-', nor bare level/story counts)
    int_text = _FLOOR_COUNT_PHRASE_RE.sub(" ", text)
    int_m = _FLOOR_INT_RE.search(int_text)
    if int_m:
        num = int(int_m.group(1))
        if 0 <= num <= 40:
            return float(num), is_top

    return None, is_top


def _match_ape_context(text: str) -> str | None:
    """Return the first valid APE class token after an explicit APE/classe/energ keyword."""
    for match in _APE_CONTEXT_RE.finditer(text):
        sep = match.group(1)
        raw_token = match.group(2)
        rest = text[match.end() :]
        if raw_token in ("a", "e") and _APE_PROSE_FOLLOW_RE.match(rest):
            continue
        if (
            raw_token.lower() == "a"
            and ":" not in sep
            and "=" not in sep
            and _APE_A_BOILERPLATE_FOLLOW_RE.match(rest)
        ):
            continue
        return raw_token
    return None


def normalize_ape_class(raw: Any) -> str | None:
    """Canonical Italian APE energy class parser returning `A4..G` or `None` if unknown/exempt.

    - Maps `"A+"` -> `"A2"` and `"A"` -> `"A1"` consistently with `ENERGY_CLASS_ORDER`.
    - Rejects exempt/pending/missing values (`ESENTE`, `NON SOGGETTO`, `IN CORSO`, `NC`, `N/D`, ...),
      while allowing parenthetical or metric-only notes like `"Classe G (EPgl non indicato)"`.
    - Requires whole-string/leading-metric match or explicit APE/classe/energ context for single letters
      so Italian prose like `"APE a carico del venditore"` or `"Classe energetica: d'ufficio"` returns `None`.
    """
    if raw is None or isinstance(raw, bool):
        return None
    text = str(raw).strip()
    if not text:
        return None

    missing_check_text = _APE_METRIC_NOTE_RE.sub(" ", text)
    if _APE_MISSING_RE.search(missing_check_text):
        return None

    stripped_missing_check = re.sub(r"[\s\-–—/:|]+$", "", missing_check_text).strip()
    raw_token: str | None = None
    leading = _APE_WHOLE_OR_LEADING_RE.search(text) or (
        _APE_WHOLE_OR_LEADING_RE.search(stripped_missing_check)
        if stripped_missing_check
        else None
    )
    if leading:
        raw_token = leading.group(1)
    else:
        raw_token = _match_ape_context(text)
        if raw_token is None:
            multi = _APE_MULTICHAR_RE.search(text)
            if multi:
                raw_token = multi.group(1)
    if raw_token is None:
        return None

    token = raw_token.upper()
    if token == "A+":
        return "A2"
    if token == "A":
        return "A1"
    return token if token in ENERGY_CLASS_ORDER else None


def dedupe_preserve(items: Iterable[str]) -> list[str]:
    """Return non-empty unique strings preserving first-seen order."""
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def seismic_to_tier(zona: str | None) -> HazardRiskTier:
    """Map Italian DPC seismic zone ('1'..'4') to canonical HazardRiskTier."""
    if not zona:
        return "unknown"
    z = re.sub(r"^ZONA\s+", "", str(zona).strip().upper())
    return _SEISMIC_ZONE_MAP.get(z, "unknown")


_TIER_BY_NAME: dict[str, tuple[HazardRiskTier, int]] = {
    tier: (tier, rank) for tier, rank in TIER_RANK.items()
}


def combine_risk_tiers(*tiers: str) -> HazardRiskTier:
    """Combine one or more HazardRiskTier strings, returning the highest severity tier."""
    best: HazardRiskTier = "unknown"
    best_rank = 0
    for tier in tiers:
        t_norm = tier.strip().lower() if isinstance(tier, str) else "unknown"
        matched = _TIER_BY_NAME.get(t_norm)
        if matched is not None and matched[1] > best_rank:
            best, best_rank = matched
    return best


_ARCGIS_NULL_VALUES: frozenset[str] = frozenset({"", "null", "none", "n/a", "<null>"})


def clean_arcgis_value(raw: Any) -> str | None:
    """Normalize an ArcGIS /identify scalar value, filtering empty and literal 'Null' strings."""
    if raw is None or isinstance(raw, bool):
        return None
    s = str(raw).strip()
    if s.lower() in _ARCGIS_NULL_VALUES:
        return None
    return s


def _normalize_arcgis_key(key: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", strip_accents(str(key)).lower()).strip()


def pick_arcgis_attr(attrs: Any, *targets: str) -> Any:
    """Pick the first non-empty ArcGIS attribute matching any accent-folded, lowercased key.

    Supports both `/query` DB column names (e.g. `CLASSE_FATTIBILITA`, `EFFETTI_SCENARIO`)
    and `/identify` Italian field aliases (e.g. `Classe fattibilità`, `Effetti scenario`).
    """
    if not isinstance(attrs, Mapping):
        return None
    norm_map: dict[str, Any] = {}
    for k, v in attrs.items():
        if v is None:
            continue
        cleaned = clean_arcgis_value(v)
        if cleaned is None:
            continue
        nk = _normalize_arcgis_key(k)
        if nk and nk not in norm_map:
            norm_map[nk] = cleaned if isinstance(v, str) else v
    for target in targets:
        nt = _normalize_arcgis_key(target)
        if nt and nt in norm_map:
            return norm_map[nt]
    return None
