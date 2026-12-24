"""Shared portal adapter protocol, normalization helpers, and generic Apify client."""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from case_lombardia_mcp.http_client import HttpClient
from case_lombardia_mcp.lombardia import resolve_province
from case_lombardia_mcp.models import (
    ContractType,
    CoordPrecision,
    Listing,
    PortalName,
    PortalStatus,
    PropertyType,
    SearchQuery,
)

APIFY_BASE_URL = "https://api.apify.com/v2"
DEFAULT_APIFY_TIMEOUT_S = 60.0

ENERGY_CLASS_ORDER: dict[str, int] = {
    "A4": 1,
    "A3": 2,
    "A2": 3,
    "A1": 4,
    "A+": 4,
    "A": 5,
    "B": 6,
    "C": 7,
    "D": 8,
    "E": 9,
    "F": 10,
    "G": 11,
}

_ENERGY_TOKEN_RE = re.compile(
    r"\b(A4|A3|A2|A1|A\+|A|B|C|D|E|F|G|ESENTE|NC)\b",
    re.IGNORECASE,
)
_CIVIC_STREET_RE = re.compile(
    r"(?i)\b(?:via|viale|v\.le|corso|c\.so|piazza|p\.zza|piazzale|largo|vicolo|strada|"
    r"localit[aà]|borgo|bastioni|lungo|ripa|alzaia|galleria|passaggio)\s+"
    r"[a-zàèéìòù'\-\.\s]{2,50}?(?:,|\s+n\.?\s*|\s+)\d{1,4}[a-z]?\b"
)
_NUM_TOKEN_RE = re.compile(r"-?\d+(?:[.,]\d+)*")
_THOUSANDS_DOT_RE = re.compile(r"^-?\d{1,3}(?:\.\d{3})+$")
_FLOOR_INT_RE = re.compile(r"(-?\d+)")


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


def parse_italian_number(raw: Any) -> float | None:
    """Parse an Italian-formatted numeric value (e.g. '345.000 €', '92,5 mq', 250000)."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else None
    text = str(raw).strip()
    if not text:
        return None
    match = _NUM_TOKEN_RE.search(text)
    if not match:
        return None
    token = match.group(0)
    if "." in token and "," in token:
        if token.rfind(",") > token.rfind("."):
            token = token.replace(".", "").replace(",", ".")
        else:
            token = token.replace(",", "")
    elif "." in token:
        if _THOUSANDS_DOT_RE.match(token):
            token = token.replace(".", "")
    elif "," in token:
        parts = token.split(",")
        if len(parts) == 2 and len(parts[1]) == 3 and len(parts[0].lstrip("-")) <= 3:
            # Ambiguous e.g. '1,200' -> treat as thousands if 3 digits after comma and looks like price
            token = token.replace(",", "")
        else:
            token = token.replace(",", ".")
    try:
        val = float(token)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def parse_italian_int(raw: Any) -> int | None:
    """Parse an integer value from an Italian string or numeric field."""
    val = parse_italian_number(raw)
    if val is None:
        return None
    return int(round(val))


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
    """Coerce Italian/JSON boolean representations ('Sì', '1', True, 'No', '0') to bool | None."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    s = str(raw).strip().lower()
    if not s:
        return None
    if s in {"1", "true", "yes", "si", "sì", "presente", "incluso", "disponibile"}:
        return True
    if s in {"0", "false", "no", "assente", "nessuno", "non presente"}:
        return False
    # Non-empty descriptive string like "Box privato" or "Balcone" counts as True
    if s.startswith("non ") or s.startswith("senza "):
        return False
    return True


def parse_floor_info(raw: Any) -> tuple[float | None, bool]:
    """Parse Italian floor text into (floor_num, is_top_floor)."""
    if raw is None:
        return None, False
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw), False
    text = str(raw).strip()
    if not text:
        return None, False
    low = text.lower()
    is_top = any(tok in low for tok in ("ultimo", "attico", "superattico", "mansarda"))
    if any(tok in low for tok in ("rialzat", "mezzanin", "ammezzat")) or low == "r":
        return 0.5, is_top
    if any(tok in low for tok in ("seminterr", "interrat", "sottosuolo")) or low in {"s", "s1", "-1"}:
        return -1.0, is_top
    if any(tok in low for tok in ("piano terra", "terra")) or low in {"t", "pt", "0"}:
        return 0.0, is_top
    match = _FLOOR_INT_RE.search(low)
    if match:
        try:
            return float(int(match.group(1))), is_top
        except ValueError:
            pass
    return None, is_top


def normalize_energy_class(raw: Any) -> str | None:
    """Normalize APE energy class string to canonical uppercase code (A4..G, ESENTE, NC)."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    upper = text.upper()
    if upper in ENERGY_CLASS_ORDER or upper in {"ESENTE", "NC"}:
        return upper
    if "ESENTE" in upper or "NON SOGGETTO" in upper:
        return "ESENTE"
    if "IN ATTESA" in upper or "NON INDICAT" in upper or "NON CLASSIFIC" in upper:
        return None
    match = _ENERGY_TOKEN_RE.search(upper)
    if match:
        return match.group(1).upper()
    return None


def normalize_contract_type(raw: Any, default: ContractType = "sale") -> ContractType:
    """Normalize portal contract/operation string into 'sale' or 'rent'."""
    if raw is None:
        return default
    low = str(raw).strip().lower()
    if low in {"rent", "affitto", "u", "locazione", "in affitto", "affitti"}:
        return "rent"
    if low in {"sale", "vendita", "s", "acquisto", "in vendita", "vendite"}:
        return "sale"
    if "affitt" in low or "rent" in low or "locaz" in low:
        return "rent"
    if "vendit" in low or "sale" in low:
        return "sale"
    return default


def normalize_property_type(raw: Any, default: PropertyType = "apartment") -> PropertyType:
    """Normalize Italian/English property type label to canonical PropertyType."""
    if raw is None:
        return default
    low = str(raw).strip().lower()
    if not low:
        return default
    if any(k in low for k in ("vill", "chalet", "casale", "casa indipendente", "schiera", "bifamiliare")):
        return "villa"
    if any(k in low for k in ("loft", "mansard", "open space")):
        return "loft"
    if any(k in low for k in ("stanz", "camer", "posto letto", "bedroom", "room")):
        return "room"
    if any(k in low for k in ("garage", "box", "posto auto", "parcheggio")):
        return "garage"
    if any(k in low for k in ("uffici", "negoz", "commercial", "capannon", "magazzin", "office", "premise")):
        return "commercial"
    if any(k in low for k in ("terren", "rustic", "agricol", "land")):
        return "land"
    if any(
        k in low
        for k in (
            "appartament",
            "bilocal",
            "trilocal",
            "quadrilocal",
            "monolocal",
            "attic",
            "flat",
            "apartment",
            "home",
            "penthouse",
            "duplex",
            "residenzial",
            "casa",
        )
    ):
        return "apartment"
    return "other"


def normalize_provincia(raw: Any) -> str | None:
    """Resolve a Lombardia province string/code to its 2-letter sigla (e.g. 'MI')."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    info = resolve_province(text)
    return info.sigla if info is not None else None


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
        if query.min_bathrooms is not None:
            if item.bathrooms is None or item.bathrooms < query.min_bathrooms:
                continue
        if query.is_furnished is not None:
            if item.is_furnished is not query.is_furnished:
                continue
        if include_core_filters:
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


def _first_present(data: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in data and data[key] is not None and data[key] != "":
            return data[key]
    return None


def _extract_nested_price(raw: Any) -> float | None:
    if isinstance(raw, dict):
        for key in ("value", "amount", "price", "raw", "formattedValue"):
            if key in raw and raw[key] is not None:
                parsed = parse_italian_number(raw[key])
                if parsed is not None:
                    return parsed
        return None
    return parse_italian_number(raw)


def _extract_photos(item: dict[str, Any]) -> list[str]:
    photos: list[str] = []
    raw_media = _first_present(item, "photos", "images", "pictures")
    if isinstance(raw_media, list):
        for entry in raw_media:
            if isinstance(entry, str) and entry.startswith("http"):
                photos.append(entry)
            elif isinstance(entry, dict):
                url = _first_present(entry, "url", "large", "src", "href", "cdn_base_url")
                if isinstance(url, str) and url.startswith("http"):
                    photos.append(url)
                elif isinstance(entry.get("urls"), dict):
                    u2 = _first_present(entry["urls"], "large", "medium", "small")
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
                        u = _first_present(entry, "url", "src")
                        if isinstance(u, str) and u.startswith("http"):
                            photos.append(u)
    thumb = item.get("thumbnail")
    if isinstance(thumb, str) and thumb.startswith("http") and thumb not in photos:
        photos.append(thumb)
    # Deduplicate preserving order
    return list(dict.fromkeys(photos))


def _extract_coords(item: dict[str, Any]) -> tuple[float | None, float | None]:
    lat = parse_coord(_first_present(item, "latitude", "lat"), is_lat=True)
    lon = parse_coord(_first_present(item, "longitude", "lon", "lng"), is_lat=False)
    if lat is not None and lon is not None:
        return lat, lon
    for container_key in ("location", "coordinates", "geo", "geography", "map"):
        sub = item.get(container_key)
        if isinstance(sub, dict):
            lat = parse_coord(_first_present(sub, "latitude", "lat"), is_lat=True)
            lon = parse_coord(_first_present(sub, "longitude", "lon", "lng"), is_lat=False)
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

        cap = self.settings.apify_max_charge_usd
        effective_charge = cap if max_charge_usd is None else min(float(max_charge_usd), cap)
        if effective_charge <= 0:
            raise ValueError("max_charge_usd must be positive")

        url = f"{APIFY_BASE_URL}/actors/{actor_id}/run-sync-get-dataset-items"
        params = {"maxTotalChargeUsd": f"{effective_charge:.4f}".rstrip("0").rstrip(".")}
        headers = {"Authorization": f"Bearer {token}"}
        effective_timeout = timeout_s if timeout_s is not None else self.timeout_s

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
        url = str(_first_present(item, "url", "link", "detailUrl", "seoUrl") or "")
        raw_id = _first_present(item, "portal_listing_id", "propertyCode", "id", "listingId", "adId", "urn")
        if raw_id is None and url:
            m = re.search(r"(\d{5,})", url)
            if m:
                raw_id = m.group(1)
        if raw_id is None:
            return None

        title = str(_first_present(item, "title", "subject", "name", "headline") or "").strip()
        description = str(_first_present(item, "description", "body", "comment", "text") or "").strip()
        price_eur = _extract_nested_price(_first_present(item, "price_eur", "price", "amount"))
        condo_fees = _extract_nested_price(
            _first_present(item, "condo_fees_monthly", "condoFees", "condominiumFees", "speseCondominiali")
        )
        sqm = parse_italian_number(_first_present(item, "sqm", "size", "surface", "area", "mq", "squareMeters"))
        rooms = parse_italian_int(_first_present(item, "rooms", "locali", "numRooms"))
        bathrooms = parse_italian_int(_first_present(item, "bathrooms", "bagni", "numBathrooms"))

        floor_val = _first_present(item, "floor_raw", "floor", "piano")
        if isinstance(floor_val, dict):
            floor_val = _first_present(floor_val, "value", "label", "abbreviation")
        floor_raw = str(floor_val) if floor_val is not None else None
        floor_num, is_top_floor = parse_floor_info(floor_raw)
        if item.get("is_top_floor") is True or item.get("isTopFloor") is True:
            is_top_floor = True

        lat, lon = _extract_coords(item)
        loc = item.get("location") if isinstance(item.get("location"), dict) else {}
        geo = item.get("geo") if isinstance(item.get("geo"), dict) else {}

        address_raw_val = _first_present(
            item, "address_raw", "address", "street"
        ) or _first_present(loc, "address", "street") or _first_present(geo, "address", "street")
        address_raw = str(address_raw_val) if address_raw_val is not None else None

        comune_val = (
            _first_present(item, "comune", "municipality", "city", "town")
            or _first_present(loc, "city", "municipality", "town")
            or _first_present(geo, "town", "city")
        )
        comune = str(comune_val) if comune_val is not None else None

        prov_val = (
            _first_present(item, "provincia", "province", "province_code")
            or _first_present(loc, "province", "provincia")
            or _first_present(geo, "province", "provincia")
        )
        provincia = normalize_provincia(prov_val)

        quartiere_val = (
            _first_present(item, "quartiere", "district", "zone", "macrozone", "neighborhood")
            or _first_present(loc, "macrozone", "district", "zone")
            or _first_present(geo, "zone", "district")
        )
        quartiere = str(quartiere_val) if quartiere_val is not None else None

        coord_precision: CoordPrecision = "none"
        if lat is not None and lon is not None:
            if item.get("showAddress") is True or has_explicit_civic(address_raw):
                coord_precision = "exact"
            else:
                coord_precision = "approximate"

        agency_raw = _first_present(item, "agency_name", "agencyName", "agency", "advertiser")
        agency_name: str | None = None
        if isinstance(agency_raw, str):
            agency_name = agency_raw.strip() or None
        elif isinstance(agency_raw, dict):
            n = _first_present(agency_raw, "displayName", "name", "shop_name")
            agency_name = str(n).strip() if n else None

        is_private_raw = _first_present(item, "is_private_seller", "isPrivate", "private")
        is_private = bool(parse_bool_flag(is_private_raw)) if is_private_raw is not None else (agency_name is None)

        contract_type = normalize_contract_type(
            _first_present(item, "contract_type", "contract", "operation"),
            default=default_contract_type,
        )
        property_type = normalize_property_type(
            _first_present(item, "property_type", "propertyType", "typology", "category"),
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
            has_elevator=parse_bool_flag(_first_present(item, "has_elevator", "hasLift", "elevator", "ascensore")),
            ape_class=normalize_energy_class(
                _first_present(item, "ape_class", "energyClass", "energy_class", "ape", "classeEnergetica")
            ),
            condition=str(_first_present(item, "condition", "stato") or "") or None,
            heating_type=str(_first_present(item, "heating_type", "heating", "heatingType", "riscaldamento") or "")
            or None,
            has_balcony=parse_bool_flag(_first_present(item, "has_balcony", "balcony", "hasBalcony")),
            has_terrace=parse_bool_flag(_first_present(item, "has_terrace", "terrace", "hasTerrace")),
            has_garden=parse_bool_flag(_first_present(item, "has_garden", "garden", "hasGarden")),
            has_parking=parse_bool_flag(_first_present(item, "has_parking", "parking", "garage", "hasParking")),
            has_ac=parse_bool_flag(_first_present(item, "has_ac", "airConditioning", "hasAirConditioning")),
            is_furnished=parse_bool_flag(_first_present(item, "is_furnished", "furnished", "arredato")),
            provincia=provincia,
            comune=comune,
            quartiere=quartiere,
            address_raw=address_raw,
            lat=lat,
            lon=lon,
            coord_precision=coord_precision,
            is_private_seller=is_private,
            agency_name=agency_name,
            portal_published_at=str(_first_present(item, "portal_published_at", "publishedAt", "publicationDate", "date") or "")
            or None,
            photos=_extract_photos(item),
            raw_payload=item,
        )
