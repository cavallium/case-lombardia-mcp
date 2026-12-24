"""Idealista.it adapter: Official OAuth2 v3.5 API, optional Apify, deep-links, HTML/JSON-LD parser."""

from __future__ import annotations

import asyncio
import base64
import json
import re
import time
from typing import Any

from bs4 import BeautifulSoup

from case_lombardia_mcp.http_client import HttpClient, RedactedHttpError, make_cache_key
from case_lombardia_mcp.lombardia import PROVINCES, resolve_province
from case_lombardia_mcp.models import (
    CoordPrecision,
    Listing,
    PortalStatus,
    SearchQuery,
)
from case_lombardia_mcp.portals.base import (
    ApifyActorClient,
    PortalSearchOutput,
    apply_post_filters,
    has_explicit_civic,
    normalize_contract_type,
    normalize_energy_class,
    normalize_property_type,
    normalize_provincia,
    parse_bool_flag,
    parse_coord,
    parse_floor_info,
    parse_italian_int,
    parse_italian_number,
    slugify_location,
)

IDEALISTA_TOKEN_URL = "https://api.idealista.com/oauth/token"
IDEALISTA_SEARCH_URL = "https://api.idealista.com/3.5/it/search"
IDEALISTA_CACHE_TTL_S = 900  # Preserve monthly Idealista API quota
IDEALISTA_DEFAULT_DISTANCE_M = 15_000
_IDEALISTA_ID_RE = re.compile(r"/immobile/(\d+)")

_PROP_TO_IDEALISTA_API: dict[str, str] = {
    "all": "homes",
    "apartment": "homes",
    "villa": "homes",
    "loft": "homes",
    "room": "bedrooms",
    "garage": "garages",
    "commercial": "premises",
    "land": "homes",
}

_PROP_TO_IDEALISTA_WEB: dict[str, tuple[str, str]] = {
    "all": ("vendita-case", "affitto-case"),
    "apartment": ("vendita-case", "affitto-case"),
    "villa": ("vendita-case", "affitto-case"),
    "loft": ("vendita-case", "affitto-case"),
    "room": ("affitto-stanze", "affitto-stanze"),
    "garage": ("vendita-garage", "affitto-garage"),
    "commercial": ("vendita-locali", "affitto-locali"),
    "land": ("vendita-terreni", "vendita-terreni"),
}

_SORT_TO_IDEALISTA: dict[str, tuple[str, str]] = {
    "date_desc": ("publicationDate", "desc"),
    "price_asc": ("price", "asc"),
    "price_desc": ("price", "desc"),
    "relevance": ("distance", "asc"),
}


def build_idealista_search_url(query: SearchQuery) -> str:
    """Build a canonical pre-filtered Idealista.it search deep-link URL."""
    sale_sec, rent_sec = _PROP_TO_IDEALISTA_WEB.get(
        query.property_type, ("vendita-case", "affitto-case")
    )
    section = sale_sec if query.contract_type == "sale" else rent_sec

    prov_info = resolve_province(query.provincia) if query.provincia else None
    if query.comune:
        com_slug = slugify_location(query.comune)
        if prov_info is not None:
            loc_slug = f"{com_slug}-{slugify_location(prov_info.name)}"
        else:
            loc_slug = f"{com_slug}-{com_slug}"
    elif prov_info is not None:
        loc_slug = f"{slugify_location(prov_info.name)}-provincia"
    else:
        loc_slug = "lombardia"

    filters: list[str] = []
    if query.max_price is not None:
        filters.append(f"prezzo_{query.max_price}")
    if query.min_price is not None:
        filters.append(f"prezzo-min_{query.min_price}")
    if query.min_sqm is not None:
        filters.append(f"dimensione_{query.min_sqm}")
    if query.max_sqm is not None:
        filters.append(f"dimensione-max_{query.max_sqm}")
    if query.min_rooms is not None:
        room_map = {1: "monolocali", 2: "bilocali", 3: "trilocali", 4: "quadrilocali"}
        if query.min_rooms in room_map:
            filters.append(room_map[query.min_rooms])
        elif query.min_rooms >= 5:
            filters.append("5-locali-o-piu")
    if query.min_bathrooms is not None and query.min_bathrooms >= 2:
        filters.append("due-bagni")
    if query.is_furnished is True:
        filters.append("arredato")

    base = f"https://www.idealista.it/{section}/{loc_slug}/"
    if filters:
        return f"{base}con-{','.join(filters)}/"
    return base


def parse_idealista_element(elem: dict[str, Any]) -> Listing | None:
    """Parse a single Idealista Official API v3.5 `elementList[]` item into canonical Listing."""
    prop_code = elem.get("propertyCode") or elem.get("id")
    url = str(elem.get("url") or "")
    if prop_code is None and url:
        m = _IDEALISTA_ID_RE.search(url)
        if m:
            prop_code = m.group(1)
    if prop_code is None:
        return None
    if not url:
        url = f"https://www.idealista.it/immobile/{prop_code}/"

    detailed = elem.get("detailedType") if isinstance(elem.get("detailedType"), dict) else {}
    prop_raw = detailed.get("subTypology") or detailed.get("typology") or elem.get("propertyType")
    contract_type = normalize_contract_type(elem.get("operation"), default="sale")
    property_type = normalize_property_type(prop_raw, default="apartment")

    floor_raw = str(elem["floor"]) if elem.get("floor") is not None else None
    floor_num, is_top_floor = parse_floor_info(floor_raw)
    if elem.get("topFloor") is True or str(prop_raw or "").lower() == "penthouse":
        is_top_floor = True

    lat = parse_coord(elem.get("latitude"), is_lat=True)
    lon = parse_coord(elem.get("longitude"), is_lat=False)
    address_raw = str(elem.get("address") or "").strip() or None
    coord_precision: CoordPrecision = "none"
    if lat is not None and lon is not None:
        if elem.get("showAddress") is True or has_explicit_civic(address_raw):
            coord_precision = "exact"
        else:
            coord_precision = "approximate"

    parking_info = elem.get("parkingSpace")
    has_parking: bool | None = None
    if isinstance(parking_info, dict):
        has_parking = parse_bool_flag(parking_info.get("hasParkingSpace"))
    elif parking_info is not None:
        has_parking = parse_bool_flag(parking_info)

    photos: list[str] = []
    if isinstance(elem.get("thumbnail"), str) and elem["thumbnail"].startswith("http"):
        photos.append(elem["thumbnail"])
    multimedia = elem.get("multimedia")
    if isinstance(multimedia, dict) and isinstance(multimedia.get("images"), list):
        for img in multimedia["images"]:
            if isinstance(img, dict) and isinstance(img.get("url"), str):
                photos.append(img["url"])

    suggested = elem.get("suggestedTexts") if isinstance(elem.get("suggestedTexts"), dict) else {}
    title = str(
        suggested.get("title")
        or elem.get("title")
        or f"{str(prop_raw or 'Immobile').capitalize()} - {elem.get('address') or elem.get('municipality') or ''}"
    ).strip(" -")

    return Listing(
        portal="idealista",
        portal_listing_id=str(prop_code),
        url=url,
        contract_type=contract_type,
        property_type=property_type,
        status="active",
        title=title,
        description=str(elem.get("description") or "").strip(),
        price_eur=parse_italian_number(elem.get("price")),
        sqm=parse_italian_number(elem.get("size")),
        rooms=parse_italian_int(elem.get("rooms")),
        bathrooms=parse_italian_int(elem.get("bathrooms")),
        floor_raw=floor_raw,
        floor_num=floor_num,
        is_top_floor=is_top_floor,
        has_elevator=parse_bool_flag(elem.get("hasLift")),
        ape_class=normalize_energy_class(elem.get("energyCertification") or elem.get("energyClass")),
        condition=str(elem.get("status") or "") or None,
        has_balcony=parse_bool_flag(elem.get("hasBalcony")),
        has_terrace=parse_bool_flag(elem.get("hasTerrace")),
        has_garden=parse_bool_flag(elem.get("hasGarden")),
        has_parking=has_parking,
        has_ac=parse_bool_flag(elem.get("hasAirConditioning")),
        is_furnished=parse_bool_flag(elem.get("furnished")),
        provincia=normalize_provincia(elem.get("province")),
        comune=str(elem.get("municipality") or "").strip() or None,
        quartiere=str(elem.get("district") or elem.get("neighborhood") or "").strip() or None,
        address_raw=address_raw,
        lat=lat,
        lon=lon,
        coord_precision=coord_precision,
        is_private_seller=bool(elem.get("isPrivate", False)),
        agency_name=str(elem.get("agencyName") or "") or None,
        portal_published_at=str(elem.get("publicationDate") or "") or None,
        photos=list(dict.fromkeys(photos)),
        raw_payload=elem,
    )


def parse_idealista_json(payload: Any, *, default_url: str | None = None) -> list[Listing]:
    """Parse Idealista v3.5 JSON (`elementList`), JSON-LD dict, or Apify export into Listings."""
    listings: list[Listing] = []
    if isinstance(payload, dict):
        if isinstance(payload.get("elementList"), list):
            for elem in payload["elementList"]:
                if isinstance(elem, dict):
                    parsed = parse_idealista_element(elem)
                    if parsed is not None:
                        listings.append(parsed)
            return listings
        if "propertyCode" in payload:
            parsed = parse_idealista_element(payload)
            return [parsed] if parsed is not None else []
        if "@type" in payload or "@graph" in payload:
            return _parse_idealista_ld_node(payload, default_url=default_url)
        parsed = ApifyActorClient.normalize_item(payload, "idealista")
        return [parsed] if parsed is not None else []

    if isinstance(payload, list):
        for item in payload:
            if not isinstance(item, dict):
                continue
            parsed = (
                parse_idealista_element(item)
                if "propertyCode" in item
                else ApifyActorClient.normalize_item(item, "idealista")
            )
            if parsed is not None:
                listings.append(parsed)
    return listings


def _parse_idealista_ld_node(node: dict[str, Any], *, default_url: str | None = None) -> list[Listing]:
    out: list[Listing] = []
    candidates = node["@graph"] if isinstance(node.get("@graph"), list) else [node]
    for item in candidates:
        if not isinstance(item, dict):
            continue
        node_type = str(item.get("@type") or "").lower()
        if not any(
            t in node_type
            for t in (
                "apartment",
                "residence",
                "house",
                "singlefamilyresidence",
                "realestatelisting",
                "product",
                "offer",
            )
        ):
            continue
        offers = item.get("offers") if isinstance(item.get("offers"), dict) else {}
        addr = item.get("address") if isinstance(item.get("address"), dict) else {}
        geo = item.get("geo") if isinstance(item.get("geo"), dict) else {}
        floor_size = item.get("floorSize") if isinstance(item.get("floorSize"), dict) else {}

        url = str(item.get("url") or offers.get("url") or default_url or "")
        m = _IDEALISTA_ID_RE.search(url)
        raw_id = m.group(1) if m else item.get("identifier") or item.get("@id")
        if raw_id is None:
            continue

        lat = parse_coord(geo.get("latitude"), is_lat=True)
        lon = parse_coord(geo.get("longitude"), is_lat=False)
        address_raw = str(addr.get("streetAddress") or "").strip() or None
        coord_precision: CoordPrecision = "none"
        if lat is not None and lon is not None:
            coord_precision = "exact" if has_explicit_civic(address_raw) else "approximate"

        images_raw = item.get("image")
        photos: list[str] = []
        if isinstance(images_raw, list):
            photos = [u for u in images_raw if isinstance(u, str) and u.startswith("http")]
        elif isinstance(images_raw, str) and images_raw.startswith("http"):
            photos = [images_raw]

        comune = str(addr.get("addressLocality") or "").strip() or None
        provincia = normalize_provincia(addr.get("addressRegion") or comune)

        out.append(
            Listing(
                portal="idealista",
                portal_listing_id=str(raw_id),
                url=url,
                contract_type=normalize_contract_type(url, default="sale"),
                property_type=normalize_property_type(node_type or item.get("name"), default="apartment"),
                status="active",
                title=str(item.get("name") or "").strip(),
                description=str(item.get("description") or "").strip(),
                price_eur=parse_italian_number(offers.get("price") or item.get("price")),
                sqm=parse_italian_number(
                    floor_size.get("value") if floor_size else item.get("floorSize")
                ),
                rooms=parse_italian_int(item.get("numberOfRooms")),
                bathrooms=parse_italian_int(
                    item.get("numberOfBathroomsTotal") or item.get("numberOfFullBathrooms")
                ),
                provincia=provincia,
                comune=comune,
                address_raw=address_raw,
                lat=lat,
                lon=lon,
                coord_precision=coord_precision,
                photos=photos,
                raw_payload=item,
            )
        )
    return out


def parse_idealista_html(html: str, *, default_url: str | None = None) -> list[Listing]:
    """Parse saved Idealista.it HTML (JSON-LD primary + basic DOM fallback) into canonical Listings."""
    soup = BeautifulSoup(html, "html.parser")
    listings: list[Listing] = []
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw_text = script.string or script.get_text()
        if not raw_text or not raw_text.strip():
            continue
        try:
            data = json.loads(raw_text)
        except ValueError:
            continue
        blocks = data if isinstance(data, list) else [data]
        for block in blocks:
            if isinstance(block, dict):
                listings.extend(_parse_idealista_ld_node(block, default_url=default_url))
    if listings:
        return listings

    # Lightweight DOM fallback when saved Idealista page has no JSON-LD
    canonical_link = soup.find("link", rel="canonical")
    url = (
        str(canonical_link.get("href"))
        if canonical_link and canonical_link.get("href")
        else (default_url or "")
    )
    m = _IDEALISTA_ID_RE.search(url)
    title_el = soup.select_one(".main-info__title-main") or soup.find("h1")
    price_el = soup.select_one(".info-data-price")
    desc_el = soup.select_one(".comment")
    if m and (title_el or price_el):
        return [
            Listing(
                portal="idealista",
                portal_listing_id=m.group(1),
                url=url,
                contract_type=normalize_contract_type(url, default="sale"),
                title=title_el.get_text(strip=True) if title_el else "",
                description=desc_el.get_text(" ", strip=True) if desc_el else "",
                price_eur=parse_italian_number(price_el.get_text(strip=True)) if price_el else None,
            )
        ]
    return []


class IdealistaAdapter:
    """Idealista.it adapter: Official OAuth2 v3.5 API -> optional Apify -> honest deep-link."""

    portal_name = "idealista"

    def __init__(self, http_client: HttpClient) -> None:
        self.http_client = http_client
        self.settings = http_client.settings
        self.apify = ApifyActorClient(http_client)
        self._access_token: str | None = None
        self._token_expires_at: float = 0.0
        self._token_lock = asyncio.Lock()

    @property
    def has_official_credentials(self) -> bool:
        return bool(self.settings.idealista_api_key and self.settings.idealista_api_secret)

    def build_search_url(self, query: SearchQuery) -> str:
        return build_idealista_search_url(query)

    async def _get_access_token(self, *, force_refresh: bool = False) -> str:
        async with self._token_lock:
            now = time.monotonic()
            if (
                not force_refresh
                and self._access_token is not None
                and now < self._token_expires_at
            ):
                return self._access_token

            key = self.settings.idealista_api_key
            secret = self.settings.idealista_api_secret
            if not key or not secret:
                raise ValueError("IDEALISTA_API_KEY and IDEALISTA_API_SECRET are not configured")

            b64 = base64.b64encode(f"{key}:{secret}".encode()).decode("ascii")
            payload = await self.http_client.post_json(
                IDEALISTA_TOKEN_URL,
                headers={
                    "Authorization": f"Basic {b64}",
                    "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8",
                },
                data={"grant_type": "client_credentials", "scope": "read"},
            )
            if not isinstance(payload, dict) or not payload.get("access_token"):
                raise RedactedHttpError(
                    "Idealista OAuth2 token response missing access_token",
                    url=IDEALISTA_TOKEN_URL,
                )
            token = str(payload["access_token"])
            expires_in = int(payload.get("expires_in") or 3600)
            self._access_token = token
            self._token_expires_at = time.monotonic() + max(0, expires_in - 60)
            return token

    def _resolve_center(self, query: SearchQuery) -> tuple[float, float]:
        if query.lat is not None and query.lon is not None:
            return query.lat, query.lon
        prov = resolve_province(query.provincia) if query.provincia else None
        if prov is None and query.comune:
            prov = resolve_province(query.comune)
        if prov is not None:
            return prov.capoluogo_lat, prov.capoluogo_lon
        mi = PROVINCES["MI"]
        return mi.capoluogo_lat, mi.capoluogo_lon

    def _build_v35_form(self, query: SearchQuery) -> dict[str, str]:
        lat, lon = self._resolve_center(query)
        max_items = min(max(query.limit, 1), 50)
        num_page = (max(query.offset, 0) // max_items) + 1
        order, sort_dir = _SORT_TO_IDEALISTA.get(query.sort, ("publicationDate", "desc"))

        form: dict[str, str] = {
            "country": "it",
            "operation": query.contract_type,
            "propertyType": _PROP_TO_IDEALISTA_API.get(query.property_type, "homes"),
            "center": f"{lat:.6f},{lon:.6f}",
            "distance": str(query.radius_m or IDEALISTA_DEFAULT_DISTANCE_M),
            "maxItems": str(max_items),
            "numPage": str(num_page),
            "order": order,
            "sort": sort_dir,
        }
        if query.min_price is not None:
            form["minPrice"] = str(query.min_price)
        if query.max_price is not None:
            form["maxPrice"] = str(query.max_price)
        if query.min_sqm is not None:
            form["minSize"] = str(query.min_sqm)
        if query.max_sqm is not None:
            form["maxSize"] = str(query.max_sqm)
        if query.min_rooms is not None:
            form["bedrooms"] = str(query.min_rooms)
        if query.min_bathrooms is not None:
            form["bathrooms"] = str(query.min_bathrooms)
        return form

    async def _search_official_v35(
        self, query: SearchQuery, search_url: str
    ) -> PortalSearchOutput:
        form = self._build_v35_form(query)
        cache_key: str | None = None
        data: Any = None
        if self.http_client.db is not None:
            cache_key = make_cache_key("idealista", "v35_search", IDEALISTA_SEARCH_URL, body=form)
            data = await self.http_client.db.get_cache(cache_key)

        if data is None:
            token = await self._get_access_token(force_refresh=False)
            resp = await self.http_client.request(
                "POST",
                IDEALISTA_SEARCH_URL,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/json",
                },
                data=form,
            )
            # Single 401 refresh retry
            if resp.status_code == 401:
                token = await self._get_access_token(force_refresh=True)
                resp = await self.http_client.request(
                    "POST",
                    IDEALISTA_SEARCH_URL,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Accept": "application/json",
                    },
                    data=form,
                )
            data = self.http_client._parse_json_response(
                resp,
                url=IDEALISTA_SEARCH_URL,
                allow_text_plain_json=False,
                raise_for_status=True,
            )
            if cache_key is not None and self.http_client.db is not None:
                await self.http_client.db.set_cache(
                    cache_key,
                    "idealista",
                    "v35_search",
                    data,
                    ttl_seconds=IDEALISTA_CACHE_TTL_S,
                )

        raw_elements = data.get("elementList") if isinstance(data, dict) else []
        fetched_count = len(raw_elements) if isinstance(raw_elements, list) else 0
        total_available = parse_italian_int(data.get("total")) if isinstance(data, dict) else None
        parsed = parse_idealista_json(data)
        matched = apply_post_filters(parsed, query)
        returned = matched[: query.limit]

        return PortalSearchOutput(
            portal=self.portal_name,
            listings=returned,
            status=PortalStatus(
                portal=self.portal_name,
                status="live",
                backend="idealista_official_v35",
                search_url=search_url,
                fetched_count=fetched_count,
                total_available=total_available,
            ),
            fetched_count=fetched_count,
            matched_count=len(matched),
        )

    async def _search_apify(self, query: SearchQuery, search_url: str) -> PortalSearchOutput:
        actor_id = self.settings.idealista_apify_actor
        run_input: dict[str, Any] = {
            "country": "it",
            "operation": query.contract_type,
            "propertyType": _PROP_TO_IDEALISTA_API.get(query.property_type, "homes"),
            "location": query.comune or query.provincia or "Milano",
            "startUrls": [{"url": search_url}],
            "maxItems": min(max(query.limit, 1), 100),
        }
        raw_items = await self.apify.run_actor(actor_id, run_input)
        parsed = [
            item
            for row in raw_items
            if (
                item := (
                    parse_idealista_element(row)
                    if "propertyCode" in row
                    else ApifyActorClient.normalize_item(
                        row,
                        "idealista",
                        default_contract_type=query.contract_type,
                        default_property_type="apartment"
                        if query.property_type == "all"
                        else query.property_type,
                    )
                )
            )
            is not None
        ]
        matched = apply_post_filters(parsed, query)
        return PortalSearchOutput(
            portal=self.portal_name,
            listings=matched[: query.limit],
            status=PortalStatus(
                portal=self.portal_name,
                status="live",
                backend="apify",
                search_url=search_url,
                fetched_count=len(raw_items),
                total_available=len(raw_items),
            ),
            fetched_count=len(raw_items),
            matched_count=len(matched),
        )

    async def search(self, query: SearchQuery) -> PortalSearchOutput:
        """Search via Official OAuth2 v3.5 -> Apify -> honest Cloudflare deep_link_only."""
        search_url = self.build_search_url(query)
        if self.has_official_credentials:
            try:
                return await self._search_official_v35(query, search_url)
            except (RedactedHttpError, ValueError) as exc:
                return PortalSearchOutput(
                    portal=self.portal_name,
                    listings=[],
                    status=PortalStatus(
                        portal=self.portal_name,
                        status="deep_link_only",
                        backend="idealista_official_v35",
                        reason=f"Idealista Official API v3.5 error — degraded to deep-link ({exc})",
                        search_url=search_url,
                        how_to_enable="Verify IDEALISTA_API_KEY/SECRET quota or import HTML/JSON via import_listings.",
                        fetched_count=0,
                    ),
                    fetched_count=0,
                    matched_count=0,
                    warnings=[f"Idealista Official API degraded: {exc}"],
                )

        if self.apify.is_configured:
            try:
                return await self._search_apify(query, search_url)
            except (RedactedHttpError, ValueError) as exc:
                return PortalSearchOutput(
                    portal=self.portal_name,
                    listings=[],
                    status=PortalStatus(
                        portal=self.portal_name,
                        status="deep_link_only",
                        backend="apify",
                        reason=f"Apify Idealista actor error — degraded to deep-link ({exc})",
                        search_url=search_url,
                        how_to_enable="Check APIFY_TOKEN/actor settings or import HTML/JSON via import_listings.",
                        fetched_count=0,
                    ),
                    fetched_count=0,
                    matched_count=0,
                    warnings=[f"Idealista Apify degraded: {exc}"],
                )

        return PortalSearchOutput(
            portal=self.portal_name,
            listings=[],
            status=PortalStatus(
                portal=self.portal_name,
                status="deep_link_only",
                backend="direct",
                reason="Cloudflare Managed Challenge HTTP 403 — direct scraping disabled by policy",
                search_url=search_url,
                how_to_enable=(
                    "Set IDEALISTA_API_KEY + IDEALISTA_API_SECRET (Official API v3.5) or APIFY_TOKEN, "
                    "or save page HTML/JSON and import via import_listings."
                ),
                fetched_count=0,
            ),
            fetched_count=0,
            matched_count=0,
        )
