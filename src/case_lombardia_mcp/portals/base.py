"""Shared portal adapter protocol, normalization helpers, and generic Apify client."""

from __future__ import annotations

import html as html_lib
import json
import math
import re
import unicodedata
from typing import Any, Protocol, runtime_checkable
from urllib.parse import quote as url_quote

from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

from case_lombardia_mcp.http_client import HttpClient
from case_lombardia_mcp.lombardia import (
    PROVINCES,
    lookup_lombardia_comune,
    normalize_province_code,
)
from case_lombardia_mcp.models import (
    ContractType,
    CoordPrecision,
    Listing,
    PortalName,
    PortalStatus,
    PropertyType,
    SearchQuery,
)
from case_lombardia_mcp.shared_utils import (
    ENERGY_CLASS_ORDER,
    fold_italian,
    normalize_ape_class,
    normalize_floor,
)

APIFY_BASE_URL = "https://api.apify.com/v2"
DEFAULT_APIFY_TIMEOUT_S = 60.0

_CIVIC_STREET_RE = re.compile(
    r"(?i)\b(?:via|viale|v\.le|corso|c\.so|piazza|p\.zza|piazzale|largo|vicolo|strada|"
    r"localit[aà]|borgo|bastioni|lungo|ripa|alzaia|galleria|passaggio)\s+"
    r"[a-z0-9àèéìòù'\-\.\s]{2,50}?(?:,\s*(?:n(?:[°º]|\.)?\s*)?|\s+n(?:[°º]|\.)?\s*|\s+)\d{1,4}[a-z]?\b"
)
_THOUSANDS_SPACE_RE = re.compile(r"(?<![\d.,])(-?\d{1,3}(?:[ \u00a0\u202f]\d{3})+)(?!\d)")
_NUM_TOKEN_RE = re.compile(r"-?\d+(?:[.,]\d+)*")
_THOUSANDS_DOT_RE = re.compile(r"^-?\d{1,3}(?:\.\d{3})+$")
_THOUSANDS_COMMA_RE = re.compile(r"^-?\d{1,3}(?:,\d{3})+$")
_NON_PRICE_PHRASE_RE = re.compile(
    r"(?i)\b(?:trattativa\s+riservata|prezzo\s+su\s+richiesta|su\s+richiesta)\b"
    r"|\brif\.(?:\s|$)"
    r"|\brif\s*[:#]\s*\w+"
)

_BOOL_UNKNOWN_TOKENS: frozenset[str] = frozenset(
    {
        "",
        "-",
        "—",
        "–",
        "n/d",
        "n/a",
        "nd",
        "na",
        "none",
        "null",
        "unknown",
        "non indicato",
        "non indicata",
        "non specificato",
        "non specificata",
        "non dichiarato",
        "non dichiarata",
        "non disponibile",
        "da definire",
    }
)
_BOOL_UNKNOWN_SUBSTRINGS: tuple[str, ...] = (
    "non indicat",
    "non specificat",
    "non dichiarat",
    "non disponibil",
)
_BOOL_FALSE_TOKENS: frozenset[str] = frozenset(
    {
        "0",
        "false",
        "no",
        "assente",
        "assenti",
        "nessuno",
        "nessuna",
        "vuoto",
        "vuota",
        "non presente",
        "non arredato",
        "non arredata",
        "senza",
    }
)
_BOOL_NEGATION_RE = re.compile(
    r"\b(?:non|senza|no|nessun[oa]?|assent[ei]|mancant[ei]|priv[oa])\b|(?:^\s*|[:=]\s*)0\b"
)
_BOOL_AFFIRMATIVE_QUALIFIER_RE = re.compile(
    r"\b(?:"
    r"senza\s+barriere(?:\s+architettoniche)?|"
    r"non\s+assegnat[oaie]|"
    r"non\s+a\s+norma|"
    r"non\s+esclusiv[oaie]|"
    r"non\s+privat[oaie]"
    r")\b"
)
_BOOL_AMENITY_NEGATION_RE = re.compile(
    r"\b(?:non\s+arredat\w*|non\s+present[ei]|non\s+inclus[oaie]|non\s+disponibil[ei])\b"
)
_ANNUAL_FEE_MARKER_RE = re.compile(
    r"/\s*anno|all['’]\s*anno|\bannu[oaie]\b|\bannual[ei]\b|\bper\s+anno\b|\byear(?:ly)?\b",
    re.IGNORECASE,
)
_MONTHLY_FEE_MARKER_RE = re.compile(
    r"/\s*mes[ei]|al\s+mese|\bmensil[ei]\b|\bper\s+month\b|\bmonthly\b|/\s*mo\b",
    re.IGNORECASE,
)
_ZERO_FEE_PHRASE_RE = re.compile(
    r"\b(?:nessun[ae]\s+spes[ae]|zero\s+spes[ae]|senza\s+spes[ae]|"
    r"esenti?(?:\s+da)?\s+spes[ae]|spes[ae](?:\s+condominial[ei])?\s+inclus[ae]|"
    r"inclus[ae]\s+nel\s+canone)\b",
    re.IGNORECASE,
)
_BOOL_TRUE_TOKENS: frozenset[str] = frozenset(
    {
        "1",
        "true",
        "yes",
        "si",
        "presente",
        "presenti",
        "incluso",
        "inclusa",
        "inclusi",
        "disponibile",
        "arredato",
        "arredata",
        "parzialmente arredato",
        "semi arredato",
        "semiarredato",
        "con cucina",
        "solo cucina",
    }
)
_BOOL_POSITIVE_AMENITY_RE = re.compile(
    r"\b(?:"
    r"box(?!\s+doccia)|garage|post[oi]\s+auto|autorimess[ae]|parcheggi\w*|"
    r"balcon\w*|terrazz\w*|giardin\w*|ascensor\w*|arredat\w*|"
    r"climatizz\w*|condizionat\w*|aria\s+condizion\w*|"
    r"autonomo|centralizzato|privato|comune|condominiale|condiviso|"
    r"coperto|scoperto|singolo|doppio"
    r")\b"
)

_CONTRACT_ITALIAN_SALE_RE = re.compile(r"(?<![a-z])(?:vendit\w*|vendesi|acquist\w*)(?![a-z])")
_CONTRACT_ITALIAN_ACTIVE_RENT_RE = re.compile(
    r"(?<![a-z])(?:affitt(?!at[oaie](?![a-z]))\w*|locaz\w*)(?![a-z])"
)
_CONTRACT_EXPLICIT_RENT_OFFER_RE = re.compile(
    r"(?<![a-z])affittasi(?![a-z])"
    r"|(?<![a-z])in\s+affitto(?![a-z])"
    r"|/affitto-"
    r"|/affitto/"
    r"|(?<![a-z])affitto-case(?![a-z])"
)
_CONTRACT_INCIDENTAL_LEASE_RE = re.compile(
    r"\b(?:contratto\s+di\s+locazione|in\s+locazione|per\s+affitto|a\s+reddito)\b"
)
_CONTRACT_SALE_RE = re.compile(r"(?<![a-z])(?:vendit\w*|vendesi|acquist\w*|sale|sell)(?![a-z])")
_CONTRACT_RENT_RE = re.compile(
    r"(?<![a-z])(?:affitt(?!at[oaie](?![a-z]))\w*|locaz\w*|rent|leaseout|lease)(?![a-z])"
)
_LAND_WORD_RE = re.compile(r"\bland\b")

_VILLA_PROP_RE = re.compile(
    r"\b(?:vill[ae]|villett[ae]|chalet|casal[ei]|casa\s+indipendente|"
    r"a\s+schiera|bifamiliar[ei]|trifamiliar[ei]|unifamiliar[ei]|singlefamilyresidence|"
    r"terraced\s*house|semi[-\s]*detached\s*house|detached\s*house|"
    r"independ[ae]nt\s*house|country\s*house)\b"
)
_STUDIO_PROP_RE = re.compile(r"\bstudio\b")
_LOCALI_PROP_RE = re.compile(r"\b\d+\s*local[ei]\b")
_CASA_RESIDENTIAL_RE = re.compile(r"\b(?:casa|home|residenzial\w*|residence|house)\b")
_ACCESSORY_PREFIX_RE = re.compile(
    r"\b(?:con|inclus[oaie]|comprensiv[oa]|dotat[oa]\s+di|provvist[oa]\s+di|munit[oa]\s+di)\s+"
    r"(?:un['’]?\s+|una\s+|il\s+|la\s+|lo\s+|i\s+|le\s+|\d+\s+)?$"
)
_ROOM_PROP_RE = re.compile(
    r"\b(?:stanz[ae]|camer[ae]|post[oi]\s+letto|bedrooms?|rooms?)\b"
)
_GARAGE_PROP_RE = re.compile(
    r"\b(?:garages?|box(?!\s+doccia)|post[oi]\s+auto|parcheggi\w*|autorimess[ae])\b"
)
_GENERIC_SCHEMA_TYPES: frozenset[str] = frozenset(
    {"realestatelisting", "product", "offer", "place"}
)
_JSON_LD_ALLOWED_TYPES: frozenset[str] = frozenset(
    {
        "apartment",
        "residence",
        "house",
        "singlefamilyresidence",
        "realestatelisting",
        "product",
        "offer",
        "accommodation",
        "apartmentcomplex",
    }
)


def as_dict(val: Any) -> dict[str, Any]:
    """Return `val` if it is a dict, otherwise an empty dict (mypy-safe nested JSON unwrapper)."""
    return val if isinstance(val, dict) else {}


def unescape_text(val: Any) -> str:
    """Decode HTML entities (e.g. '&agrave;', '&#39;') and strip outer whitespace."""
    if val is None:
        return ""
    return html_lib.unescape(str(val)).strip()


def unescape_opt_text(val: Any) -> str | None:
    """Decode HTML entities and strip outer whitespace, returning None when empty."""
    cleaned = unescape_text(val)
    return cleaned or None


def dedup_listings_by_id(listings: list[Listing]) -> list[Listing]:
    """Deduplicate listings by portal_listing_id while preserving first-seen order."""
    seen: set[str] = set()
    unique: list[Listing] = []
    for item in listings:
        if item.portal_listing_id not in seen:
            seen.add(item.portal_listing_id)
            unique.append(item)
    return unique


def is_unknown_bool_marker(raw: Any) -> bool:
    """Return True if raw text is an Italian/English unknown/placeholder boolean marker."""
    if raw is None:
        return True
    s = fold_italian(unescape_text(raw))
    return s in _BOOL_UNKNOWN_TOKENS or any(sub in s for sub in _BOOL_UNKNOWN_SUBSTRINGS)


def first_present(*vals: Any) -> Any:
    """Return the first value that is neither None nor empty string (preserves 0 and False)."""
    for val in vals:
        if val is not None and val != "":
            return val
    return None


class PortalSearchOutput(BaseModel):
    """Structured output returned by a single portal adapter search."""

    portal: str
    listings: list[Listing] = Field(default_factory=list)
    status: PortalStatus
    fetched_count: int = 0
    matched_count: int = 0
    warnings: list[str] = Field(default_factory=list)


@runtime_checkable
class PortalAdapter(Protocol):
    """Unified async contract implemented by all Lombardia real-estate portal adapters."""

    portal_name: str

    def build_search_url(self, query: SearchQuery) -> str:
        """Build a canonical pre-filtered web search deep-link URL for the query."""
        ...

    async def search(self, query: SearchQuery) -> PortalSearchOutput:
        """Execute search (live API, Apify, or honest deep-link degradation)."""
        ...


def slugify_location(name: str) -> str:
    """Convert an Italian location name into a clean lowercase URL slug."""
    normalized = unicodedata.normalize("NFKD", name.strip())
    ascii_str = normalized.encode("ascii", "ignore").decode("ascii").lower()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_str)
    return slug.strip("-")


def parse_italian_number(raw: Any, *, allow_negative: bool = False) -> float | None:
    """Parse an Italian-formatted numeric value (e.g. '345.000 €', '92,5 mq', 250000)."""
    if raw is None or isinstance(raw, (bool, dict, list, tuple, set)):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val):
            return None
        if not allow_negative and val < 0:
            return None
        return val
    text = str(raw).strip()
    if not text or _NON_PRICE_PHRASE_RE.search(text):
        return None
    # Normalize space/NBSP thousands groupings (e.g. '345 000 €', '1\u00a0250\u00a0000,50')
    text = _THOUSANDS_SPACE_RE.sub(lambda m: re.sub(r"[ \u00a0\u202f]+", "", m.group(1)), text)
    match = _NUM_TOKEN_RE.search(text)
    if not match:
        return None
    token = match.group(0)
    if token.startswith("-"):
        # Distinguish a word-separator hyphen ('Bilocale-250.000€') from a minus sign ('-1', '-250 €')
        if match.start() > 0 and text[match.start() - 1].isalpha():
            token = token[1:]
        elif not allow_negative:
            return None
    if "." in token and "," in token:
        if token.rfind(",") > token.rfind("."):
            token = token.replace(".", "").replace(",", ".")
        else:
            token = token.replace(",", "")
    elif "." in token:
        if _THOUSANDS_DOT_RE.match(token):
            token = token.replace(".", "")
    elif "," in token:
        if _THOUSANDS_COMMA_RE.match(token):
            token = token.replace(",", "")
        else:
            token = token.replace(",", ".")
    try:
        val = float(token)
        if not math.isfinite(val):
            return None
        if not allow_negative and val < 0:
            return None
        return val
    except ValueError:
        return None


def parse_positive_number(raw: Any) -> float | None:
    """Parse an Italian numeric value, returning None if missing, invalid, or <= 0."""
    val = parse_italian_number(raw, allow_negative=False)
    return val if (val is not None and val > 0) else None


def _is_annual_fee_text(text: str) -> bool:
    """Return True when condo fee text expresses an annual (not monthly) amount.

    When both monthly and annual markers appear (e.g. '€ 150/mese (1.800 €/anno)' or
    'Spese condominiali annue: € 1.800 (150 €/mese)'), checks which marker qualifies
    the extracted leading number.
    """
    if not _ANNUAL_FEE_MARKER_RE.search(text):
        return False
    if not _MONTHLY_FEE_MARKER_RE.search(text):
        return True
    norm_text = _THOUSANDS_SPACE_RE.sub(lambda m: re.sub(r"[ \u00a0\u202f]+", "", m.group(1)), text)
    num_m = _NUM_TOKEN_RE.search(norm_text)
    if num_m is None:
        return False
    head = norm_text[: num_m.start()]
    tail = norm_text[num_m.end() :]
    head_month = _MONTHLY_FEE_MARKER_RE.search(head)
    head_year = _ANNUAL_FEE_MARKER_RE.search(head)
    next_num = _NUM_TOKEN_RE.search(tail)
    immediate_tail = tail[: next_num.start()] if next_num is not None else tail
    if (
        head_year is not None
        and head_month is None
        and _MONTHLY_FEE_MARKER_RE.search(immediate_tail) is None
    ):
        return True
    if (
        head_month is not None
        and head_year is None
        and _ANNUAL_FEE_MARKER_RE.search(immediate_tail) is None
    ):
        return False
    m_month = _MONTHLY_FEE_MARKER_RE.search(tail)
    m_year = _ANNUAL_FEE_MARKER_RE.search(tail)
    if m_month is not None and (m_year is None or m_month.start() <= m_year.start()):
        return False
    return m_year is not None


def parse_monthly_condo_fees(raw: Any) -> float | None:
    """Parse condo fees (scalar or nested dict), dividing annual fees by 12.0 (rounded to 2dp)."""
    if raw is None or isinstance(raw, (bool, list, tuple, set)):
        return None
    if isinstance(raw, dict):
        period_hints = " ".join(
            unescape_text(v)
            for k in ("period", "unit")
            if isinstance((v := raw.get(k)), str)
        )
        formatted_hints = " ".join(
            unescape_text(v)
            for k in ("formattedValue", "label")
            if isinstance((v := raw.get(k)), str)
        )
        all_hints = " ".join(
            unescape_text(v)
            for k in ("formattedValue", "label", "period", "unit", "value", "amount")
            if isinstance((v := raw.get(k)), str)
        )
        if period_hints and _MONTHLY_FEE_MARKER_RE.search(period_hints):
            is_annual = False
        elif period_hints and _ANNUAL_FEE_MARKER_RE.search(period_hints):
            is_annual = True
        else:
            is_annual = _is_annual_fee_text(formatted_hints or all_hints)

        for key in ("value", "amount", "formattedValue", "label"):
            if key in raw and raw[key] is not None:
                val = parse_italian_number(raw[key], allow_negative=False)
                if val is not None:
                    return round(val / 12.0, 2) if is_annual else round(val, 2)
        if all_hints and _ZERO_FEE_PHRASE_RE.search(all_hints):
            return 0.0
        return None

    if isinstance(raw, str):
        raw_clean = unescape_text(raw)
        val = parse_italian_number(raw_clean, allow_negative=False)
        if val is None:
            if _ZERO_FEE_PHRASE_RE.search(raw_clean):
                return 0.0
            return None
        if _is_annual_fee_text(raw_clean):
            return round(val / 12.0, 2)
        return round(val, 2)

    val = parse_italian_number(raw, allow_negative=False)
    if val is None:
        return None
    return round(val, 2)


def parse_italian_int(raw: Any) -> int | None:
    """Parse an integer value from an Italian string or numeric field."""
    val = parse_italian_number(raw)
    if val is None:
        return None
    return round(val)


def parse_coord(raw: Any, *, is_lat: bool = True) -> float | None:
    """Parse a WGS84 latitude/longitude value without Italian thousands-separator stripping."""
    if raw is None or isinstance(raw, bool):
        return None
    val: float
    if isinstance(raw, (int, float)):
        val = float(raw)
    else:
        text = str(raw).strip()
        if not text:
            return None
        try:
            val = float(text.replace(",", "."))
        except ValueError:
            return None
    if not math.isfinite(val):
        return None
    limit = 90.0 if is_lat else 180.0
    if not (-limit <= val <= limit):
        return None
    return val


def parse_bool_flag(raw: Any) -> bool | None:
    """Coerce Italian/JSON boolean representations ('Sì', '1', True, 'No', '0') to bool | None.

    Returns None for empty/unknown containers, placeholder markers ('Non indicato', 'N/D', '-'),
    bare numeric enum IDs other than 0/1, and unrecognized strings.
    """
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (dict, list, tuple, set)):
        return None
    if isinstance(raw, (int, float)):
        if not math.isfinite(raw):
            return None
        if raw == 0:
            return False
        if raw == 1:
            return True
        return None
    s = fold_italian(unescape_text(raw))
    if s in _BOOL_UNKNOWN_TOKENS:
        return None
    if s.startswith(("si,", "si ", "yes,", "yes ")):
        return not _BOOL_AMENITY_NEGATION_RE.search(s)
    if any(sub in s for sub in _BOOL_UNKNOWN_SUBSTRINGS):
        return None
    s_for_neg = _BOOL_AFFIRMATIVE_QUALIFIER_RE.sub(" ", s)
    if s in _BOOL_FALSE_TOKENS or _BOOL_NEGATION_RE.search(s_for_neg):
        return False
    if s in _BOOL_TRUE_TOKENS:
        return True
    if _BOOL_POSITIVE_AMENITY_RE.search(s):
        return True
    return None


def parse_floor_info(raw: Any) -> tuple[float | None, bool]:
    """Parse Italian floor text into (floor_num, is_top_floor) via canonical shared_utils."""
    return normalize_floor(raw)


def normalize_energy_class(raw: Any) -> str | None:
    """Normalize APE energy class string to canonical A4..G via shared_utils."""
    return normalize_ape_class(raw)


def normalize_contract_type(raw: Any, default: ContractType = "sale") -> ContractType:
    """Normalize portal contract/operation string into 'sale' or 'rent'."""
    if raw is None:
        return default
    low = str(raw).strip().lower()
    if low in {"rent", "affitto", "u", "locazione", "in affitto", "affitti"}:
        return "rent"
    if low in {"sale", "vendita", "s", "acquisto", "in vendita", "vendite"}:
        return "sale"
    # Check explicit Italian contract tokens (bounded) BEFORE English 'rent'/'sale'.
    # Past-participle 'affittat[oaie]' or incidental lease phrases ('contratto di locazione',
    # 'in locazione', 'per affitto', 'a reddito') must NOT override explicit sale markers
    # unless an explicit rental-offer marker ('affittasi', 'in affitto', '/affitto-', ...) is present.
    if _CONTRACT_ITALIAN_SALE_RE.search(low):
        if not _CONTRACT_ITALIAN_ACTIVE_RENT_RE.search(low):
            return "sale"
        if not _CONTRACT_EXPLICIT_RENT_OFFER_RE.search(low):
            low_no_incidental = _CONTRACT_INCIDENTAL_LEASE_RE.sub(" ", low)
            if not _CONTRACT_ITALIAN_ACTIVE_RENT_RE.search(low_no_incidental):
                return "sale"
    if _CONTRACT_ITALIAN_ACTIVE_RENT_RE.search(low):
        return "rent"
    if _CONTRACT_RENT_RE.search(low):
        return "rent"
    if _CONTRACT_SALE_RE.search(low):
        return "sale"
    return default


def _has_standalone_prop_match(text: str, pattern: re.Pattern[str]) -> bool:
    for match in pattern.finditer(text):
        prefix = text[max(0, match.start() - 28) : match.start()]
        if not _ACCESSORY_PREFIX_RE.search(prefix):
            return True
    return False


def normalize_property_type(raw: Any, default: PropertyType = "apartment") -> PropertyType:
    """Normalize Italian/English property type label to canonical PropertyType."""
    if raw is None:
        return default
    low = fold_italian(str(raw))
    if not low or low in _GENERIC_SCHEMA_TYPES:
        return default
    # Match explicit residential apartment labels BEFORE secondary amenity words ('box', 'camere', 'villa')
    if any(
        k in low
        for k in (
            "appartament",
            "bilocal",
            "trilocal",
            "quadrilocal",
            "pentalocal",
            "monolocal",
            "attic",
            "flat",
            "apartment",
            "penthouse",
            "duplex",
        )
    ):
        return "apartment"
    if _VILLA_PROP_RE.search(low):
        return "villa"
    if any(k in low for k in ("loft", "mansard", "open space")):
        return "loft"
    if any(k in low for k in ("uffici", "negoz", "commercial", "capannon", "magazzin", "office", "premise")):
        return "commercial"
    if _STUDIO_PROP_RE.search(low) or _LOCALI_PROP_RE.search(low) or _CASA_RESIDENTIAL_RE.search(low):
        return "apartment"
    if _has_standalone_prop_match(low, _ROOM_PROP_RE):
        return "room"
    if _has_standalone_prop_match(low, _GARAGE_PROP_RE):
        return "garage"
    if any(k in low for k in ("terren", "rustic", "agricol")) or _LAND_WORD_RE.search(low):
        return "land"
    return "other"


def normalize_provincia(raw: Any) -> str | None:
    """Resolve a Lombardia province string/code to its 2-letter sigla (e.g. 'MI')."""
    if raw is None or isinstance(raw, bool):
        return None
    code = normalize_province_code(str(raw))
    return code if code in PROVINCES else None


def has_explicit_civic(address: str | None) -> bool:
    """Return True if an address string contains both a street name and an explicit civic number."""
    if not address:
        return False
    return bool(_CIVIC_STREET_RE.search(address.strip()))


def _matches_energy_class(listing_ape: str | None, requested: str) -> bool:
    norm_req = normalize_energy_class(requested) or requested.strip().upper()
    if not listing_ape:
        return False
    norm_val = normalize_energy_class(listing_ape) or listing_ape.strip().upper()
    if norm_req in ENERGY_CLASS_ORDER and norm_val in ENERGY_CLASS_ORDER:
        return ENERGY_CLASS_ORDER[norm_val] <= ENERGY_CLASS_ORDER[norm_req]
    return norm_val == norm_req


def has_post_filters(query: SearchQuery) -> bool:
    """Return True when SearchQuery requests filters not natively supported by Subito Hades."""
    return (
        query.energy_class is not None
        or query.min_bathrooms is not None
        or query.is_furnished is not None
    )


def apply_post_filters(
    listings: list[Listing],
    query: SearchQuery,
    *,
    include_core_filters: bool = False,
) -> list[Listing]:
    """Filter listings locally for unsupported upstream filters (energy_class, bathrooms, furnished)."""
    matched: list[Listing] = []
    for item in listings:
        if query.energy_class is not None and not _matches_energy_class(
            item.ape_class, query.energy_class
        ):
            continue
        if query.min_bathrooms is not None and (
            item.bathrooms is None or item.bathrooms < query.min_bathrooms
        ):
            continue
        if query.is_furnished is not None and item.is_furnished is not query.is_furnished:
            continue
        if include_core_filters:
            if query.property_type != "all" and item.property_type != query.property_type:
                continue
            if query.min_price is not None and (
                item.price_eur is None or item.price_eur < query.min_price
            ):
                continue
            if query.max_price is not None and (
                item.price_eur is None or item.price_eur > query.max_price
            ):
                continue
            if query.min_sqm is not None and (item.sqm is None or item.sqm < query.min_sqm):
                continue
            if query.max_sqm is not None and (item.sqm is None or item.sqm > query.max_sqm):
                continue
            if query.min_rooms is not None and (item.rooms is None or item.rooms < query.min_rooms):
                continue
            if query.max_rooms is not None and (item.rooms is None or item.rooms > query.max_rooms):
                continue
            if query.seller_type == "private" and not item.is_private_seller:
                continue
            if query.seller_type == "agency" and item.is_private_seller:
                continue
        matched.append(item)
    return matched


def _first_dict_value(data: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in data and data[key] is not None and data[key] != "":
            return data[key]
    return None


def _extract_nested_price(raw: Any, *, positive_only: bool = False) -> float | None:
    parser = parse_positive_number if positive_only else parse_italian_number
    if isinstance(raw, dict):
        for key in ("value", "amount", "price", "raw", "formattedValue"):
            if key in raw and raw[key] is not None:
                parsed = parser(raw[key])
                if parsed is not None:
                    return parsed
        return None
    return parser(raw)


def _extract_photos(item: dict[str, Any]) -> list[str]:
    photos: list[str] = []
    raw_media = _first_dict_value(item, "photos", "images", "pictures")
    if isinstance(raw_media, list):
        for entry in raw_media:
            if isinstance(entry, str) and entry.startswith("http"):
                photos.append(entry)
            elif isinstance(entry, dict):
                url = _first_dict_value(entry, "url", "large", "src", "href", "cdn_base_url")
                if isinstance(url, str) and url.startswith("http"):
                    photos.append(url)
                elif isinstance(entry.get("urls"), dict):
                    u2 = _first_dict_value(entry["urls"], "large", "medium", "small")
                    if isinstance(u2, str) and u2.startswith("http"):
                        photos.append(u2)
    multimedia = item.get("multimedia")
    if isinstance(multimedia, dict):
        for key in ("images", "photos"):
            imgs = multimedia.get(key)
            if isinstance(imgs, list):
                for entry in imgs:
                    if isinstance(entry, str) and entry.startswith("http"):
                        photos.append(entry)
                    elif isinstance(entry, dict):
                        u = _first_dict_value(entry, "url", "src")
                        if isinstance(u, str) and u.startswith("http"):
                            photos.append(u)
    thumb = item.get("thumbnail")
    if isinstance(thumb, str) and thumb.startswith("http") and thumb not in photos:
        photos.append(thumb)
    # Deduplicate preserving order
    return list(dict.fromkeys(photos))


def _extract_coords(item: dict[str, Any]) -> tuple[float | None, float | None]:
    lat = parse_coord(_first_dict_value(item, "latitude", "lat"), is_lat=True)
    lon = parse_coord(_first_dict_value(item, "longitude", "lon", "lng"), is_lat=False)
    if lat is not None and lon is not None:
        return lat, lon
    for container_key in ("location", "coordinates", "geo", "geography", "map"):
        sub = item.get(container_key)
        if isinstance(sub, dict):
            lat = parse_coord(_first_dict_value(sub, "latitude", "lat"), is_lat=True)
            lon = parse_coord(_first_dict_value(sub, "longitude", "lon", "lng"), is_lat=False)
            if lat is not None and lon is not None:
                return lat, lon
    return None, None


class ApifyActorClient:
    """Thin generic Apify REST client using Authorization: Bearer and maxTotalChargeUsd cap."""

    def __init__(
        self,
        http_client: HttpClient,
        *,
        timeout_s: float = DEFAULT_APIFY_TIMEOUT_S,
    ) -> None:
        self.http_client = http_client
        self.settings = http_client.settings
        self.timeout_s = timeout_s

    @property
    def is_configured(self) -> bool:
        return bool(self.settings.apify_token)

    async def run_actor(
        self,
        actor_id: str,
        run_input: dict[str, Any],
        *,
        max_charge_usd: float | None = None,
        timeout_s: float | None = None,
    ) -> list[dict[str, Any]]:
        """Execute an Apify actor synchronously and return dataset items.

        Security guarantees:
        - Sends token strictly via `Authorization: Bearer` header (NEVER `?token=` query string).
        - Enforces `maxTotalChargeUsd <= settings.apify_max_charge_usd`.
        - Uses explicit request timeout.
        """
        token = self.settings.apify_token
        if not token:
            raise ValueError("APIFY_TOKEN is not configured")

        cap = float(self.settings.apify_max_charge_usd)
        if max_charge_usd is not None:
            req_charge = float(max_charge_usd)
            if not math.isfinite(req_charge) or req_charge <= 0:
                raise ValueError("max_charge_usd must be finite and positive")
            effective_charge = min(req_charge, cap)
        else:
            effective_charge = cap
        if not math.isfinite(effective_charge) or effective_charge <= 0:
            raise ValueError("max_charge_usd must be finite and positive")

        norm_actor_id = url_quote(actor_id.strip().replace("/", "~"), safe="~")
        if not norm_actor_id:
            raise ValueError("actor_id must be a non-empty string")
        url = f"{APIFY_BASE_URL}/actors/{norm_actor_id}/run-sync-get-dataset-items"
        params = {"maxTotalChargeUsd": f"{effective_charge:.4f}".rstrip("0").rstrip(".")}
        headers = {"Authorization": f"Bearer {token}"}
        effective_timeout = float(timeout_s if timeout_s is not None else self.timeout_s)
        if not math.isfinite(effective_timeout) or effective_timeout <= 0:
            raise ValueError("timeout_s must be finite and positive")

        data = await self.http_client.post_json(
            url,
            params=params,
            headers=headers,
            json_body=run_input,
            timeout=effective_timeout,
        )
        if isinstance(data, list):
            return [row for row in data if isinstance(row, dict)]
        if isinstance(data, dict) and isinstance(data.get("items"), list):
            return [row for row in data["items"] if isinstance(row, dict)]
        return []

    @staticmethod
    def normalize_item(
        item: dict[str, Any],
        portal: PortalName,
        *,
        default_contract_type: ContractType = "sale",
        default_property_type: PropertyType = "apartment",
    ) -> Listing | None:
        """Best-effort normalizer mapping generic Apify actor output dicts to canonical Listing."""
        url = str(_first_dict_value(item, "url", "link", "detailUrl", "seoUrl") or "")
        raw_id = _first_dict_value(
            item, "portal_listing_id", "propertyCode", "id", "listingId", "adId", "urn"
        )
        if raw_id is None and url:
            m = re.search(r"(\d{5,})", url)
            if m:
                raw_id = m.group(1)
        if raw_id is None:
            return None

        title = unescape_text(_first_dict_value(item, "title", "subject", "name", "headline"))
        description = unescape_text(_first_dict_value(item, "description", "body", "comment", "text"))
        price_eur = _extract_nested_price(
            _first_dict_value(item, "price_eur", "price", "amount"), positive_only=True
        )
        condo_fees = parse_monthly_condo_fees(
            _first_dict_value(
                item, "condo_fees_monthly", "condoFees", "condominiumFees", "speseCondominiali"
            )
        )
        sqm = parse_positive_number(
            _first_dict_value(item, "sqm", "size", "surface", "area", "mq", "squareMeters")
        )
        rooms = parse_italian_int(_first_dict_value(item, "rooms", "locali", "numRooms"))
        bathrooms = parse_italian_int(_first_dict_value(item, "bathrooms", "bagni", "numBathrooms"))

        floor_val = _first_dict_value(item, "floor_raw", "floor", "piano")
        if isinstance(floor_val, dict):
            floor_val = _first_dict_value(floor_val, "value", "label", "abbreviation")
        floor_raw = unescape_opt_text(floor_val)
        floor_num, is_top_floor = parse_floor_info(floor_raw)
        if item.get("is_top_floor") is True or item.get("isTopFloor") is True:
            is_top_floor = True

        lat, lon = _extract_coords(item)
        loc = as_dict(item.get("location"))
        geo = as_dict(item.get("geo"))

        address_raw_val = (
            _first_dict_value(item, "address_raw", "address", "street")
            or _first_dict_value(loc, "address", "street")
            or _first_dict_value(geo, "address", "street")
        )
        address_raw = unescape_opt_text(address_raw_val)

        comune_val = (
            _first_dict_value(item, "comune", "municipality", "city", "town")
            or _first_dict_value(loc, "city", "municipality", "town")
            or _first_dict_value(geo, "town", "city")
        )
        comune = unescape_opt_text(comune_val)

        prov_val = (
            _first_dict_value(item, "provincia", "province", "province_code")
            or _first_dict_value(loc, "province", "provincia")
            or _first_dict_value(geo, "province", "provincia")
        )
        provincia = normalize_provincia(prov_val)

        quartiere_val = (
            _first_dict_value(item, "quartiere", "district", "zone", "macrozone", "neighborhood")
            or _first_dict_value(loc, "macrozone", "district", "zone")
            or _first_dict_value(geo, "zone", "district")
        )
        quartiere = unescape_opt_text(quartiere_val)

        cap_val = (
            _first_dict_value(item, "cap", "postalCode", "zipCode")
            or _first_dict_value(loc, "postalCode", "cap")
            or _first_dict_value(geo, "postalCode", "cap")
        )
        cap = unescape_opt_text(cap_val)

        coord_precision: CoordPrecision = "none"
        if lat is not None and lon is not None:
            if item.get("showAddress") is True or has_explicit_civic(address_raw):
                coord_precision = "exact"
            else:
                coord_precision = "approximate"

        agency_raw = _first_dict_value(item, "agency_name", "agencyName", "agency", "advertiser")
        agency_name: str | None = None
        if isinstance(agency_raw, str):
            agency_name = unescape_opt_text(agency_raw)
        elif isinstance(agency_raw, dict):
            n = _first_dict_value(agency_raw, "displayName", "name", "shop_name")
            agency_name = unescape_opt_text(n)

        is_private_raw = _first_dict_value(item, "is_private_seller", "isPrivate", "private")
        is_private = bool(parse_bool_flag(is_private_raw)) if is_private_raw is not None else (agency_name is None)

        contract_type = normalize_contract_type(
            _first_dict_value(item, "contract_type", "contract", "operation"),
            default=default_contract_type,
        )
        property_type = normalize_property_type(
            _first_dict_value(item, "property_type", "propertyType", "typology", "category"),
            default=default_property_type,
        )

        return Listing(
            portal=portal,
            portal_listing_id=str(raw_id),
            url=url,
            contract_type=contract_type,
            property_type=property_type,
            status="active",
            title=title,
            description=description,
            price_eur=price_eur,
            condo_fees_monthly=condo_fees,
            sqm=sqm,
            rooms=rooms,
            bathrooms=bathrooms,
            floor_raw=floor_raw,
            floor_num=floor_num,
            is_top_floor=is_top_floor,
            has_elevator=parse_bool_flag(
                _first_dict_value(item, "has_elevator", "hasLift", "elevator", "ascensore")
            ),
            ape_class=normalize_energy_class(
                _first_dict_value(
                    item, "ape_class", "energyClass", "energy_class", "ape", "classeEnergetica"
                )
            ),
            condition=unescape_opt_text(_first_dict_value(item, "condition", "stato")),
            heating_type=unescape_opt_text(
                _first_dict_value(item, "heating_type", "heating", "heatingType", "riscaldamento")
            ),
            has_balcony=parse_bool_flag(_first_dict_value(item, "has_balcony", "balcony", "hasBalcony")),
            has_terrace=parse_bool_flag(_first_dict_value(item, "has_terrace", "terrace", "hasTerrace")),
            has_garden=parse_bool_flag(_first_dict_value(item, "has_garden", "garden", "hasGarden")),
            has_parking=parse_bool_flag(
                _first_dict_value(item, "has_parking", "parking", "garage", "hasParking")
            ),
            has_ac=parse_bool_flag(
                _first_dict_value(item, "has_ac", "airConditioning", "hasAirConditioning")
            ),
            is_furnished=parse_bool_flag(_first_dict_value(item, "is_furnished", "furnished", "arredato")),
            provincia=provincia,
            comune=comune,
            quartiere=quartiere,
            cap=cap or None,
            address_raw=address_raw,
            lat=lat,
            lon=lon,
            coord_precision=coord_precision,
            is_private_seller=is_private,
            agency_name=agency_name,
            portal_published_at=str(
                _first_dict_value(item, "portal_published_at", "publishedAt", "publicationDate", "date")
                or ""
            )
            or None,
            photos=_extract_photos(item),
            raw_payload=item,
        )


def _norm_ld_type(raw_t: Any) -> str:
    s = str(raw_t or "").strip().lower()
    if not s:
        return ""
    return re.split(r"[/#:]", s)[-1]


def parse_json_ld_payload(
    data: Any,
    *,
    portal: PortalName,
    default_url: str | None = None,
    id_regex: re.Pattern[str] | None = None,
) -> list[Listing]:
    """Parse a decoded JSON-LD object/array (supporting @graph) into canonical Listings."""
    out: list[Listing] = []
    blocks = data if isinstance(data, list) else [data]
    for block in blocks:
        if not isinstance(block, dict):
            continue
        graph = block.get("@graph")
        nodes = graph if isinstance(graph, list) else [block]
        for node in nodes:
            if not isinstance(node, dict):
                continue
            raw_ld_type = node.get("@type")
            if isinstance(raw_ld_type, list):
                ld_types = [nt for t in raw_ld_type if (nt := _norm_ld_type(t))]
            else:
                nt = _norm_ld_type(raw_ld_type)
                ld_types = [nt] if nt else []
            if not any(t in _JSON_LD_ALLOWED_TYPES for t in ld_types):
                continue

            raw_offers = node.get("offers")
            if isinstance(raw_offers, dict):
                offers: dict[str, Any] = raw_offers
            elif isinstance(raw_offers, list):
                offers = next((o for o in raw_offers if isinstance(o, dict)), {})
            else:
                offers = {}
            addr = as_dict(node.get("address"))
            geo = as_dict(node.get("geo"))
            floor_size = as_dict(node.get("floorSize"))

            url = str(first_present(node.get("url"), offers.get("url"), default_url) or "")
            raw_id: Any = None
            if id_regex is not None and url:
                m = id_regex.search(url)
                if m:
                    raw_id = m.group(1)
            if raw_id is None:
                raw_id = first_present(node.get("identifier"), node.get("@id"))
            if raw_id is None and url:
                m_fallback = re.search(r"(\d{5,})", url)
                if m_fallback:
                    raw_id = m_fallback.group(1)
            if raw_id is None:
                continue

            lat = parse_coord(geo.get("latitude"), is_lat=True)
            lon = parse_coord(geo.get("longitude"), is_lat=False)
            address_raw = unescape_opt_text(addr.get("streetAddress"))
            postal_code = unescape_opt_text(addr.get("postalCode"))
            coord_precision: CoordPrecision = "none"
            if lat is not None and lon is not None:
                coord_precision = "exact" if has_explicit_civic(address_raw) else "approximate"

            images_raw = node.get("image")
            photos: list[str] = []
            if isinstance(images_raw, list):
                for u in images_raw:
                    if isinstance(u, str) and u.startswith("http"):
                        photos.append(u)
                    elif isinstance(u, dict):
                        u_str = first_present(u.get("url"), u.get("contentUrl"))
                        if isinstance(u_str, str) and u_str.startswith("http"):
                            photos.append(u_str)
            elif isinstance(images_raw, str) and images_raw.startswith("http"):
                photos = [images_raw]

            comune = unescape_opt_text(addr.get("addressLocality"))
            provincia = normalize_provincia(unescape_opt_text(addr.get("addressRegion"))) or normalize_provincia(comune)
            if provincia is None and comune:
                found_com = lookup_lombardia_comune(comune)
                if found_com is not None:
                    provincia = found_com[0]

            title_clean = unescape_text(node.get("name"))
            desc_clean = unescape_text(node.get("description"))

            specific_type = next(
                (t for t in ld_types if t not in _GENERIC_SCHEMA_TYPES and t != "residence"),
                None,
            )
            if specific_type:
                prop_type = normalize_property_type(specific_type, default="apartment")
            else:
                from_name = normalize_property_type(title_clean, default="apartment")
                prop_type = "apartment" if from_name == "other" else from_name

            bf = offers.get("businessFunction")
            if bf and normalize_contract_type(bf, default="sale") == normalize_contract_type(
                bf, default="rent"
            ):
                contract_type = normalize_contract_type(bf, default="sale")
            else:
                contract_hint = " ".join(
                    unescape_text(x)
                    for x in (bf, title_clean, url)
                    if x
                )
                contract_type = normalize_contract_type(contract_hint, default="sale")

            out.append(
                Listing(
                    portal=portal,
                    portal_listing_id=str(raw_id),
                    url=url,
                    contract_type=contract_type,
                    property_type=prop_type,
                    status="active",
                    title=title_clean,
                    description=desc_clean,
                    price_eur=parse_positive_number(
                        first_present(offers.get("price"), node.get("price"))
                    ),
                    sqm=parse_positive_number(
                        floor_size.get("value") if floor_size else node.get("floorSize")
                    ),
                    rooms=parse_italian_int(node.get("numberOfRooms")),
                    bathrooms=parse_italian_int(
                        first_present(
                            node.get("numberOfBathroomsTotal"),
                            node.get("numberOfFullBathrooms"),
                        )
                    ),
                    provincia=provincia,
                    comune=comune,
                    cap=postal_code,
                    address_raw=address_raw,
                    lat=lat,
                    lon=lon,
                    coord_precision=coord_precision,
                    photos=list(dict.fromkeys(photos)),
                    raw_payload=node,
                )
            )
    return dedup_listings_by_id(out)


def parse_json_ld_listings(
    html_or_soup: str | BeautifulSoup,
    *,
    portal: PortalName,
    default_url: str | None = None,
    id_regex: re.Pattern[str] | None = None,
) -> list[Listing]:
    """Extract and parse all `<script type='application/ld+json'>` blocks into canonical Listings."""
    soup = (
        html_or_soup
        if isinstance(html_or_soup, BeautifulSoup)
        else BeautifulSoup(html_or_soup, "html.parser")
    )
    listings: list[Listing] = []
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw_text = script.string or script.get_text()
        if not raw_text or not raw_text.strip():
            continue
        try:
            data = json.loads(raw_text)
        except ValueError:
            continue
        listings.extend(
            parse_json_ld_payload(
                data, portal=portal, default_url=default_url, id_regex=id_regex
            )
        )
    return dedup_listings_by_id(listings)
