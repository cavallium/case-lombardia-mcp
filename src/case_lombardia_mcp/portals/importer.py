"""Hardened offline listing importer (URL parser, HTML/JSON/file/manual) with strict security guards."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from bs4 import BeautifulSoup
from pydantic import BaseModel

from case_lombardia_mcp.config import ALLOWED_IMPORT_EXTENSIONS, MAX_IMPORT_BYTES, Settings
from case_lombardia_mcp.models import CoordPrecision, Listing, PortalName
from case_lombardia_mcp.portals.base import (
    ApifyActorClient,
    has_explicit_civic,
    normalize_contract_type,
    normalize_energy_class,
    normalize_property_type,
    normalize_provincia,
    parse_bool_flag,
    parse_coord,
    parse_floor_info,
    parse_italian_int,
    parse_json_ld_listings,
    parse_monthly_condo_fees,
    parse_positive_number,
)
from case_lombardia_mcp.portals.casa import parse_casa_html, parse_casa_json
from case_lombardia_mcp.portals.idealista import parse_idealista_html, parse_idealista_json
from case_lombardia_mcp.portals.immobiliare import parse_immobiliare_html, parse_immobiliare_json
from case_lombardia_mcp.portals.subito import SubitoAdapter, parse_subito_json

_ALLOWED_PORTAL_HOSTS: dict[str, PortalName] = {
    "subito.it": "subito",
    "www.subito.it": "subito",
    "immobiliare.it": "immobiliare",
    "www.immobiliare.it": "immobiliare",
    "idealista.it": "idealista",
    "www.idealista.it": "idealista",
    "casa.it": "casa",
    "www.casa.it": "casa",
}

_PORTAL_URL_PATTERNS: dict[PortalName, re.Pattern[str]] = {
    "subito": re.compile(r"^/[^/]+/[^/]+-(\d+)\.htm$"),
    "immobiliare": re.compile(r"^/annunci/(\d+)/?$"),
    "idealista": re.compile(r"^/immobile/(\d+)/?$"),
    "casa": re.compile(r"^/immobili/(\d+)/?$"),
}

_SUBITO_URL_ID_RE = re.compile(r"-(\d+)\.htm")
_SUBITO_URN_RE = re.compile(r"^id:ad:[A-Za-z0-9_-]+:list:[A-Za-z0-9_-]+$")


class ImportSecurityError(PermissionError):
    """Raised when an import request violates URL, path confinement, file-type, or size policy."""


class ImportParseError(ValueError):
    """Raised when an import payload is malformed (guaranteed never to echo raw file content)."""


class ParsedPortalUrl(BaseModel):
    """Offline-parsed portal identifier and listing ID extracted from a supported listing URL."""

    portal: PortalName
    portal_listing_id: str
    canonical_url: str
    original_url: str


def parse_portal_url(url: str) -> ParsedPortalUrl:
    """Parse a listing URL strictly offline (NEVER performs outbound HTTP requests).

    Rejects non-http(s) schemes and any host outside the 4 official Italian portal domains.
    """
    raw = url.strip()
    if not raw or "\x00" in raw:
        raise ImportSecurityError("Invalid or empty URL.")
    try:
        parts = urlsplit(raw)
    except ValueError as exc:
        raise ImportSecurityError("Malformed URL.") from exc

    if parts.scheme.lower() not in {"http", "https"}:
        raise ImportSecurityError(
            "Disallowed URL scheme: only http(s) official portal URLs are supported."
        )

    host = (parts.hostname or "").lower()
    portal = _ALLOWED_PORTAL_HOSTS.get(host)
    if portal is None:
        raise ImportSecurityError(
            "Unsupported or disallowed host: arbitrary URLs are rejected; "
            "only subito.it, immobiliare.it, idealista.it, and casa.it are allowed."
        )

    pattern = _PORTAL_URL_PATTERNS[portal]
    match = pattern.match(parts.path)
    if not match:
        raise ImportParseError(f"URL path does not match a canonical {portal} listing pattern.")

    listing_id = match.group(1)
    canonical_map: dict[PortalName, str] = {
        "subito": f"https://www.subito.it{parts.path}",
        "immobiliare": f"https://www.immobiliare.it/annunci/{listing_id}/",
        "idealista": f"https://www.idealista.it/immobile/{listing_id}/",
        "casa": f"https://www.casa.it/immobili/{listing_id}/",
    }
    return ParsedPortalUrl(
        portal=portal,
        portal_listing_id=listing_id,
        canonical_url=canonical_map[portal],
        original_url=raw,
    )


async def fetch_allowlisted_subito_urn(
    urn_or_url: str,
    subito_adapter: SubitoAdapter,
) -> Listing | None:
    """Explicitly allowlisted Subito-only URN lookup via Hades API.

    NEVER fetches arbitrary URLs or non-Subito portals.
    """
    target = urn_or_url.strip()
    if not target:
        raise ImportSecurityError("Empty Subito URN.")

    if _SUBITO_URN_RE.match(target):
        return await subito_adapter.get_listing_by_urn(target)

    if target.startswith("id:ad:"):
        raise ImportParseError(
            "Incomplete Subito URN: Hades requires a full 'id:ad:<item_id>:list:<list_id>' URN. "
            "Use search_listings to obtain the full URN, or save the page HTML/JSON and import offline."
        )

    # Validate URL strictly offline first — reject anything that is not a canonical subito.it listing URL
    parsed = parse_portal_url(target)
    if parsed.portal != "subito":
        raise ImportSecurityError(
            "Outbound URL fetching is disabled for non-Subito portals; "
            "save the page HTML/JSON locally and import offline via import_from_html / import_from_file."
        )
    raise ImportParseError(
        "Subito web URLs only contain list_id and lack the Hades ad item ID required for "
        "'id:ad:<item_id>:list:<list_id>' URN lookup; use search_listings to retrieve the full URN "
        "or save the page HTML/JSON and import via import_from_html / import_from_file."
    )


def _detect_portal_from_url(url: str | None) -> PortalName | None:
    if not url:
        return None
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return None
    return _ALLOWED_PORTAL_HOSTS.get((parts.hostname or "").lower())


def _detect_portal_from_html(html: str, url: str | None = None) -> PortalName | None:
    from_url = _detect_portal_from_url(url)
    if from_url is not None:
        return from_url

    soup = BeautifulSoup(html, "html.parser")
    # 1. Authoritative canonical / og:url links BEFORE loose domain prose
    canonical_link = soup.find("link", rel="canonical")
    if canonical_link and canonical_link.get("href"):
        from_canon = _detect_portal_from_url(str(canonical_link["href"]))
        if from_canon is not None:
            return from_canon
    og_url = soup.find("meta", attrs={"property": "og:url"})
    if og_url and og_url.get("content"):
        from_og = _detect_portal_from_url(str(og_url["content"]))
        if from_og is not None:
            return from_og

    # 2. Portal-specific structural markers BEFORE loose domain substrings
    next_script = soup.find("script", id="__NEXT_DATA__")
    if next_script is not None:
        raw_next = (next_script.string or next_script.get_text() or "").strip()
        if raw_next:
            try:
                next_data = json.loads(raw_next)
            except ValueError:
                next_data = None
            if isinstance(next_data, dict):
                props = next_data.get("props")
                page_props = props.get("pageProps") if isinstance(props, dict) else None
                if isinstance(page_props, dict):
                    if isinstance(page_props.get("ad"), dict):
                        return "subito"
                    if any(
                        k in page_props
                        for k in ("detailData", "searchList", "dehydratedState", "results", "listings")
                    ):
                        return "immobiliare"
            next_low = raw_next.lower()
            if '"detaildata"' in next_low or '"searchlist"' in next_low or '"realestate"' in next_low:
                return "immobiliare"
            if '"ad"' in next_low and '"urn"' in next_low:
                return "subito"

    low = html.lower()
    if "window.__initial_state__" in low:
        return "casa"
    if soup.select_one(".main-info__title-main") is not None or "main-info__title-main" in low:
        return "idealista"

    # 3. Loose domain substrings as lowest-priority heuristic
    if "immobiliare.it" in low:
        return "immobiliare"
    if "subito.it" in low or "hades.subito.it" in low:
        return "subito"
    if "casa.it" in low:
        return "casa"
    if "idealista.it" in low:
        return "idealista"
    if next_script is not None:
        return "immobiliare"
    return None


def _parse_subito_html_fallback(html: str, *, default_url: str | None = None) -> list[Listing]:
    soup = BeautifulSoup(html, "html.parser")
    next_script = soup.find("script", id="__NEXT_DATA__")
    if next_script is not None:
        raw_text = next_script.string or next_script.get_text()
        if raw_text and raw_text.strip():
            try:
                data = json.loads(raw_text)
                if isinstance(data, dict):
                    props = data.get("props")
                    page_props = props.get("pageProps") if isinstance(props, dict) else None
                    ad = page_props.get("ad") if isinstance(page_props, dict) else None
                    if isinstance(ad, dict):
                        return parse_subito_json(ad, default_url=default_url)
            except ValueError:
                pass
    return parse_json_ld_listings(
        soup,
        portal="subito",
        default_url=default_url,
        id_regex=_SUBITO_URL_ID_RE,
    )


def import_from_html(
    html: str,
    *,
    portal: PortalName | None = None,
    url: str | None = None,
) -> list[Listing]:
    """Parse saved portal HTML offline into canonical Listing objects (<=15 MiB ceiling)."""
    raw_size = len(html.encode("utf-8", errors="ignore"))
    if raw_size > MAX_IMPORT_BYTES:
        raise ImportSecurityError(
            f"HTML payload exceeds maximum allowed import size of {MAX_IMPORT_BYTES // (1024 * 1024)} MiB."
        )

    parsers_by_portal = {
        "immobiliare": parse_immobiliare_html,
        "idealista": parse_idealista_html,
        "casa": parse_casa_html,
        "subito": _parse_subito_html_fallback,
    }
    if portal is not None:
        parser = parsers_by_portal.get(portal)
        return parser(html, default_url=url) if parser is not None else []

    detected = _detect_portal_from_html(html, url=url)
    ordered_portals: list[str] = []
    if detected in parsers_by_portal:
        ordered_portals.append(detected)
    for name in ("immobiliare", "subito", "casa", "idealista"):
        if name not in ordered_portals:
            ordered_portals.append(name)

    for name in ordered_portals:
        found = parsers_by_portal[name](html, default_url=url)
        if found:
            return found
    return []


def _detect_portal_from_json(data: Any, url: str | None = None) -> PortalName | None:
    from_url = _detect_portal_from_url(url)
    if from_url is not None:
        return from_url
    if isinstance(data, dict):
        if data.get("portal") in {"subito", "immobiliare", "idealista", "casa", "manual"}:
            return data["portal"]
        if "ads" in data or (isinstance(data.get("urn"), str) and data["urn"].startswith("id:ad:")):
            return "subito"
        if "elementList" in data or "propertyCode" in data:
            return "idealista"
        props = data.get("props")
        if isinstance(props, dict):
            page_props = props.get("pageProps")
            if isinstance(page_props, dict) and isinstance(page_props.get("ad"), dict):
                return "subito"
            return "immobiliare"
        if "realEstate" in data:
            return "immobiliare"
        if any(k in data for k in ("pdp", "srp", "geoInfos")):
            return "casa"
        raw_item_url = data.get("url") or data.get("link") or data.get("detailUrl")
        if isinstance(raw_item_url, str):
            from_item_url = _detect_portal_from_url(raw_item_url)
            if from_item_url is not None:
                return from_item_url
    elif isinstance(data, list) and data:
        for entry in data:
            if isinstance(entry, dict):
                detected = _detect_portal_from_json(entry, url=url)
                if detected is not None:
                    return detected
    return None


def _try_canonical_listings(data: Any) -> list[Listing] | None:
    items = data if isinstance(data, list) else ([data] if isinstance(data, dict) else None)
    if not items:
        return None
    if not all(
        isinstance(x, dict) and "portal" in x and "portal_listing_id" in x for x in items
    ):
        return None
    out: list[Listing] = []
    for x in items:
        try:
            out.append(Listing.model_validate(x))
        except Exception:
            return None
    return out


def import_from_json(
    payload: str | bytes | dict[str, Any] | list[Any],
    *,
    portal: PortalName | None = None,
    url: str | None = None,
) -> list[Listing]:
    """Parse exported portal JSON offline into canonical Listing objects (never echoes raw input)."""
    data: Any
    if isinstance(payload, bytes):
        if len(payload) > MAX_IMPORT_BYTES:
            raise ImportSecurityError(
                f"JSON payload exceeds maximum allowed import size of {MAX_IMPORT_BYTES // (1024 * 1024)} MiB."
            )
        try:
            text = payload.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ImportParseError("JSON payload is not valid UTF-8.") from exc
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise ImportParseError("Invalid JSON syntax.") from exc
    elif isinstance(payload, str):
        if len(payload.encode("utf-8", errors="ignore")) > MAX_IMPORT_BYTES:
            raise ImportSecurityError(
                f"JSON payload exceeds maximum allowed import size of {MAX_IMPORT_BYTES // (1024 * 1024)} MiB."
            )
        try:
            data = json.loads(payload.lstrip("\ufeff"))
        except ValueError as exc:
            raise ImportParseError("Invalid JSON syntax.") from exc
    else:
        data = payload

    # Unwrap Apify / generic dataset envelope `{"items": [...]}`
    if (
        isinstance(data, dict)
        and isinstance(data.get("items"), list)
        and not any(
            k in data
            for k in ("ads", "elementList", "realEstate", "props", "pdp", "srp", "geoInfos")
        )
    ):
        data = data["items"]

    canonical = _try_canonical_listings(data)
    if canonical is not None:
        return canonical

    detected = portal or _detect_portal_from_json(data, url=url)
    if detected == "subito":
        return parse_subito_json(data, default_url=url)
    if detected == "immobiliare":
        return parse_immobiliare_json(data, default_url=url)
    if detected == "idealista":
        return parse_idealista_json(data, default_url=url)
    if detected == "casa":
        return parse_casa_json(data, default_url=url)

    # Generic fallback for manual/untyped dict or list of dicts
    raw_items = data if isinstance(data, list) else ([data] if isinstance(data, dict) else [])
    results: list[Listing] = []
    for item in raw_items:
        if isinstance(item, dict):
            normalized = ApifyActorClient.normalize_item(item, detected or "manual")
            if normalized is not None:
                results.append(normalized)
    return results


def import_from_file(
    file_path: str | Path,
    *,
    settings: Settings,
    portal: PortalName | None = None,
    url: str | None = None,
) -> list[Listing]:
    """Hardened offline file importer strictly confined to `settings.import_dir`.

    Security guarantees:
    1. Requires `settings.import_dir` (`CASE_LOMBARDIA_IMPORT_DIR`) to be configured.
    2. Resolves paths via `Path.resolve()` and enforces strict containment (blocks `../` & symlink escapes).
    3. Allows ONLY extensions in `{.html, .htm, .json}` (checked pre- and post-resolve).
    4. Uses non-blocking `os.open` + `os.fstat` to reject FIFOs/devices/directories and enforce
       `MAX_IMPORT_BYTES` (15 MiB) BEFORE reading bytes into memory.
    5. NEVER echoes raw file contents in any error message.
    """
    if settings.import_dir is None:
        raise ImportSecurityError(
            "Offline file import is disabled: CASE_LOMBARDIA_IMPORT_DIR is not configured."
        )

    raw_path_str = str(file_path).strip()
    if not raw_path_str or "\x00" in raw_path_str:
        raise ImportSecurityError("Invalid file path.")

    root = settings.import_dir.expanduser().resolve(strict=False)
    if not root.exists() or not root.is_dir():
        raise ImportSecurityError("Configured CASE_LOMBARDIA_IMPORT_DIR does not exist or is not a directory.")

    req_path = Path(raw_path_str)
    if req_path.suffix.lower() not in ALLOWED_IMPORT_EXTENSIONS:
        raise ImportSecurityError(
            f"Disallowed file extension: only {sorted(ALLOWED_IMPORT_EXTENSIONS)} are permitted."
        )

    candidate = req_path if req_path.is_absolute() else (root / req_path)
    resolved = candidate.resolve(strict=False)

    if resolved == root or not resolved.is_relative_to(root):
        raise ImportSecurityError(
            "Access denied: requested path escapes the configured CASE_LOMBARDIA_IMPORT_DIR."
        )

    ext = resolved.suffix.lower()
    if ext not in ALLOWED_IMPORT_EXTENSIONS:
        raise ImportSecurityError(
            f"Disallowed resolved file extension: only {sorted(ALLOWED_IMPORT_EXTENSIONS)} are permitted."
        )

    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(resolved), flags)
    except FileNotFoundError as exc:
        raise ImportSecurityError("Import file not found inside configured import directory.") from exc
    except OSError as exc:
        raise ImportSecurityError("Unable to open import file safely.") from exc

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ImportSecurityError(
                "Access denied: only regular files may be imported (directories, FIFOs, and devices are rejected)."
            )
        if st.st_size > MAX_IMPORT_BYTES:
            raise ImportSecurityError(
                f"File exceeds maximum allowed import size of {MAX_IMPORT_BYTES // (1024 * 1024)} MiB."
            )

        chunks: list[bytes] = []
        total_read = 0
        while True:
            chunk = os.read(fd, 65_536)
            if not chunk:
                break
            total_read += len(chunk)
            if total_read > MAX_IMPORT_BYTES:
                raise ImportSecurityError(
                    f"File exceeds maximum allowed import size of {MAX_IMPORT_BYTES // (1024 * 1024)} MiB."
                )
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    finally:
        os.close(fd)

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ImportParseError("Import file is not valid UTF-8 text.") from exc

    if ext == ".json":
        return import_from_json(text, portal=portal, url=url)
    return import_from_html(text, portal=portal, url=url)


def import_manual_listing(data: dict[str, Any]) -> Listing:
    """Validate and normalize a manually supplied listing dict into a canonical Listing."""
    payload = dict(data)
    portal: PortalName = payload.get("portal") or "manual"
    url = str(payload.get("url") or "")
    title = str(payload.get("title") or "").strip()

    portal_listing_id = payload.get("portal_listing_id")
    if not portal_listing_id:
        seed = json.dumps(
            {
                "portal": portal,
                "url": url,
                "title": title,
                "address_raw": payload.get("address_raw"),
                "comune": payload.get("comune"),
                "price_eur": payload.get("price_eur"),
                "sqm": payload.get("sqm"),
            },
            sort_keys=True,
            default=str,
        )
        digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]
        portal_listing_id = f"manual-{digest}"

    floor_raw = payload.get("floor_raw")
    raw_floor_num = payload.get("floor_num")
    floor_num: float | None = None
    is_top_floor = bool(parse_bool_flag(payload.get("is_top_floor")))
    if raw_floor_num is not None:
        parsed_fn, parsed_fn_top = parse_floor_info(raw_floor_num)
        floor_num = parsed_fn
        if parsed_fn_top:
            is_top_floor = True
    if floor_raw is not None:
        parsed_num, parsed_top = parse_floor_info(floor_raw)
        if floor_num is None:
            floor_num = parsed_num
        if parsed_top:
            is_top_floor = True

    lat = parse_coord(payload.get("lat"), is_lat=True)
    lon = parse_coord(payload.get("lon"), is_lat=False)
    address_raw = str(payload["address_raw"]).strip() if payload.get("address_raw") else None
    coord_precision: CoordPrecision = payload.get("coord_precision") or (
        ("exact" if has_explicit_civic(address_raw) else "approximate")
        if (lat is not None and lon is not None)
        else "none"
    )

    return Listing(
        portal=portal,
        portal_listing_id=str(portal_listing_id),
        url=url,
        contract_type=normalize_contract_type(payload.get("contract_type"), default="sale"),
        property_type=normalize_property_type(payload.get("property_type"), default="apartment"),
        status=payload.get("status") or "active",
        title=title,
        description=str(payload.get("description") or "").strip(),
        price_eur=parse_positive_number(payload.get("price_eur")),
        condo_fees_monthly=parse_monthly_condo_fees(payload.get("condo_fees_monthly")),
        sqm=parse_positive_number(payload.get("sqm")),
        rooms=parse_italian_int(payload.get("rooms")),
        bathrooms=parse_italian_int(payload.get("bathrooms")),
        floor_raw=str(floor_raw) if floor_raw is not None else None,
        floor_num=floor_num,
        is_top_floor=is_top_floor,
        has_elevator=parse_bool_flag(payload.get("has_elevator")),
        ape_class=normalize_energy_class(payload.get("ape_class")),
        condition=payload.get("condition"),
        heating_type=payload.get("heating_type"),
        has_balcony=parse_bool_flag(payload.get("has_balcony")),
        has_terrace=parse_bool_flag(payload.get("has_terrace")),
        has_garden=parse_bool_flag(payload.get("has_garden")),
        has_parking=parse_bool_flag(payload.get("has_parking")),
        has_ac=parse_bool_flag(payload.get("has_ac")),
        is_furnished=parse_bool_flag(payload.get("is_furnished")),
        provincia=normalize_provincia(payload.get("provincia")),
        comune=payload.get("comune"),
        istat_code=payload.get("istat_code"),
        quartiere=payload.get("quartiere"),
        cap=payload.get("cap"),
        address_raw=address_raw,
        lat=lat,
        lon=lon,
        coord_precision=coord_precision,
        is_private_seller=bool(parse_bool_flag(payload.get("is_private_seller"))),
        agency_name=payload.get("agency_name"),
        portal_published_at=payload.get("portal_published_at"),
        photos=(
            [p for p in payload["photos"] if isinstance(p, str)]
            if isinstance(payload.get("photos"), list)
            else []
        ),
        raw_payload=(
            dict(payload["raw_payload"])
            if isinstance(payload.get("raw_payload"), dict)
            else dict(payload)
        ),
    )
