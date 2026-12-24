"""Casa.it adapter: sitemap-verified deep-links, optional Apify, __INITIAL_STATE__/JSON-LD parser."""

from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import urlencode

from bs4 import BeautifulSoup

from case_lombardia_mcp.http_client import HttpClient, RedactedHttpError
from case_lombardia_mcp.lombardia import resolve_province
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

_CASA_ID_RE = re.compile(r"/immobili/(\d+)")
_INITIAL_STATE_MARKER_RE = re.compile(r"window\.__INITIAL_STATE__\s*=\s*")

_CASA_CATEGORY_SLUG: dict[str, str] = {
    "all": "residenziale",
    "apartment": "appartamenti",
    "villa": "ville",
    "loft": "loft",
    "room": "camere",
    "garage": "box-e-garage",
    "commercial": "commerciale",
    "land": "terreni",
}


def build_casa_search_url(query: SearchQuery) -> str:
    """Build a sitemap-verified canonical Casa.it search deep-link URL."""
    contract_slug = "vendita" if query.contract_type == "sale" else "affitto"
    cat_slug = _CASA_CATEGORY_SLUG.get(query.property_type, "residenziale")

    if query.comune:
        loc_slug = slugify_location(query.comune)
    elif query.provincia:
        prov_info = resolve_province(query.provincia)
        if prov_info is not None:
            loc_slug = f"{slugify_location(prov_info.name)}-provincia"
        else:
            loc_slug = f"{slugify_location(query.provincia)}-provincia"
    else:
        loc_slug = "lombardia"

    params: dict[str, Any] = {}
    if query.min_price is not None:
        params["prezzoMin"] = query.min_price
    if query.max_price is not None:
        params["prezzoMax"] = query.max_price
    if query.min_sqm is not None:
        params["mqMin"] = query.min_sqm
    if query.max_sqm is not None:
        params["mqMax"] = query.max_sqm
    if query.min_rooms is not None:
        params["localiMin"] = query.min_rooms
    if query.max_rooms is not None:
        params["localiMax"] = query.max_rooms
    if query.min_bathrooms is not None:
        params["bagniMin"] = query.min_bathrooms

    base = f"https://www.casa.it/{contract_slug}/{cat_slug}/{loc_slug}/"
    return f"{base}?{urlencode(params)}" if params else base


def _parse_casa_obj(obj: dict[str, Any], *, default_url: str | None = None) -> Listing | None:
    raw_id = obj.get("id") or obj.get("listingId") or obj.get("propertyId")
    url = str(obj.get("url") or obj.get("uri") or default_url or "")
    if url.startswith("/"):
        url = f"https://www.casa.it{url}"
    if raw_id is None and url:
        m = _CASA_ID_RE.search(url)
        if m:
            raw_id = m.group(1)
    if raw_id is None:
        return None
    if not url and str(raw_id).isdigit():
        url = f"https://www.casa.it/immobili/{raw_id}/"

    geo = obj.get("geo") if isinstance(obj.get("geo"), dict) else {}
    geo_info = obj.get("geoInfos") if isinstance(obj.get("geoInfos"), dict) else {}
    features = obj.get("features") if isinstance(obj.get("features"), dict) else {}

    lat = parse_coord(
        obj.get("lat") or obj.get("latitude") or geo.get("lat") or geo_info.get("lat"),
        is_lat=True,
    )
    lon = parse_coord(
        obj.get("lon")
        or obj.get("lng")
        or obj.get("longitude")
        or geo.get("lng")
        or geo.get("lon")
        or geo_info.get("lon"),
        is_lat=False,
    )
    address_raw = str(obj.get("address") or geo.get("address") or geo_info.get("street") or "").strip() or None
    comune = str(obj.get("city") or obj.get("town") or geo.get("town") or geo_info.get("town_name") or "").strip() or None
    quartiere = str(obj.get("zone") or geo.get("zone") or geo_info.get("district_name") or "").strip() or None
    provincia = normalize_provincia(
        obj.get("province") or geo.get("province") or geo_info.get("province_code")
    )

    coord_precision: CoordPrecision = "none"
    if lat is not None and lon is not None:
        coord_precision = "exact" if has_explicit_civic(address_raw) else "approximate"

    floor_val = obj.get("floor") or features.get("floor")
    floor_raw = str(floor_val) if floor_val is not None else None
    floor_num, is_top_floor = parse_floor_info(floor_raw)

    price_raw = obj.get("price")
    if isinstance(price_raw, dict):
        price_eur = parse_italian_number(price_raw.get("value") or price_raw.get("amount"))
    else:
        price_eur = parse_italian_number(price_raw)

    agency_obj = obj.get("agency")
    agency_name: str | None = None
    if isinstance(agency_obj, dict):
        agency_name = str(agency_obj.get("name") or agency_obj.get("displayName") or "").strip() or None
    elif isinstance(agency_obj, str):
        agency_name = agency_obj.strip() or None

    photos: list[str] = []
    for key in ("photos", "images", "media"):
        vals = obj.get(key)
        if isinstance(vals, list):
            for entry in vals:
                if isinstance(entry, str) and entry.startswith("http"):
                    photos.append(entry)
                elif isinstance(entry, dict):
                    u = entry.get("url") or entry.get("uri") or entry.get("src")
                    if isinstance(u, str) and u.startswith("http"):
                        photos.append(u)

    return Listing(
        portal="casa",
        portal_listing_id=str(raw_id),
        url=url,
        contract_type=normalize_contract_type(
            obj.get("contract") or obj.get("operation") or url, default="sale"
        ),
        property_type=normalize_property_type(
            obj.get("propertyType") or obj.get("typology") or obj.get("title"),
            default="apartment",
        ),
        status="active",
        title=str(obj.get("title") or "").strip(),
        description=str(obj.get("description") or "").strip(),
        price_eur=price_eur,
        condo_fees_monthly=parse_italian_number(
            obj.get("condoFees") or obj.get("speseCondominiali") or features.get("condoFees")
        ),
        sqm=parse_italian_number(obj.get("mq") or obj.get("sqm") or obj.get("size") or features.get("mq")),
        rooms=parse_italian_int(obj.get("rooms") or obj.get("locali") or features.get("rooms")),
        bathrooms=parse_italian_int(obj.get("bathrooms") or obj.get("bagni") or features.get("baths")),
        floor_raw=floor_raw,
        floor_num=floor_num,
        is_top_floor=is_top_floor,
        has_elevator=parse_bool_flag(obj.get("elevator") or features.get("elevator")),
        ape_class=normalize_energy_class(obj.get("energyClass") or features.get("energyClass")),
        condition=str(obj.get("condition") or features.get("condition") or "") or None,
        heating_type=str(obj.get("heating") or features.get("heating") or "") or None,
        has_balcony=parse_bool_flag(obj.get("balcony") or features.get("balcony")),
        has_terrace=parse_bool_flag(obj.get("terrace") or features.get("terrace")),
        has_garden=parse_bool_flag(obj.get("garden") or features.get("garden")),
        has_parking=parse_bool_flag(obj.get("parking") or obj.get("garage") or features.get("garage")),
        has_ac=parse_bool_flag(obj.get("airConditioning") or features.get("airConditioning")),
        is_furnished=parse_bool_flag(obj.get("furnished") or features.get("furnished")),
        provincia=provincia,
        comune=comune,
        quartiere=quartiere,
        address_raw=address_raw,
        lat=lat,
        lon=lon,
        coord_precision=coord_precision,
        is_private_seller=bool(obj.get("isPrivate")) if obj.get("isPrivate") is not None else (agency_name is None),
        agency_name=agency_name,
        portal_published_at=str(obj.get("publishedAt") or obj.get("date") or "") or None,
        photos=list(dict.fromkeys(photos)),
        raw_payload=obj,
    )


def _extract_casa_state_items(state: dict[str, Any]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for container_key in ("pdp", "detail", "property"):
        sub = state.get(container_key)
        if isinstance(sub, dict):
            if isinstance(sub.get("listing"), dict):
                found.append(sub["listing"])
            elif "id" in sub:
                found.append(sub)
    if isinstance(state.get("listing"), dict):
        found.append(state["listing"])

    for list_container_key in ("srp", "search"):
        sub = state.get(list_container_key)
        if isinstance(sub, dict):
            for lk in ("list", "listings", "results", "items"):
                vals = sub.get(lk)
                if isinstance(vals, list):
                    found.extend(v for v in vals if isinstance(v, dict))

    for lk in ("list", "listings", "results", "items"):
        vals = state.get(lk)
        if isinstance(vals, list):
            found.extend(v for v in vals if isinstance(v, dict))
    return found


def parse_casa_json(payload: Any, *, default_url: str | None = None) -> list[Listing]:
    """Parse Casa.it __INITIAL_STATE__ JSON, SRP list, PDP dict, or Apify output into Listings."""
    listings: list[Listing] = []
    if isinstance(payload, dict):
        state_items = _extract_casa_state_items(payload)
        if state_items:
            for item in state_items:
                parsed = _parse_casa_obj(item, default_url=default_url)
                if parsed is not None:
                    listings.append(parsed)
            return listings
        parsed = _parse_casa_obj(payload, default_url=default_url) or ApifyActorClient.normalize_item(
            payload, "casa"
        )
        return [parsed] if parsed is not None else []

    if isinstance(payload, list):
        for item in payload:
            if not isinstance(item, dict):
                continue
            parsed = _parse_casa_obj(item, default_url=default_url) or ApifyActorClient.normalize_item(
                item, "casa"
            )
            if parsed is not None:
                listings.append(parsed)
    return listings


def _extract_initial_state_json(html: str) -> dict[str, Any] | None:
    """Safely decode JSON object assigned to `window.__INITIAL_STATE__` using JSONDecoder.raw_decode."""
    match = _INITIAL_STATE_MARKER_RE.search(html)
    if not match:
        return None
    start_idx = match.end()
    decoder = json.JSONDecoder()
    try:
        obj, _ = decoder.raw_decode(html, start_idx)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None


def parse_casa_html(html: str, *, default_url: str | None = None) -> list[Listing]:
    """Parse saved Casa.it HTML (`window.__INITIAL_STATE__` primary, JSON-LD fallback)."""
    state = _extract_initial_state_json(html)
    if state is not None:
        parsed = parse_casa_json(state, default_url=default_url)
        if parsed:
            return parsed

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
            if not isinstance(block, dict):
                continue
            nodes = block["@graph"] if isinstance(block.get("@graph"), list) else [block]
            for node in nodes:
                if not isinstance(node, dict):
                    continue
                node_type = str(node.get("@type") or "").lower()
                if not any(
                    t in node_type
                    for t in ("apartment", "residence", "house", "realestatelisting", "product", "offer")
                ):
                    continue
                offers = node.get("offers") if isinstance(node.get("offers"), dict) else {}
                addr = node.get("address") if isinstance(node.get("address"), dict) else {}
                geo = node.get("geo") if isinstance(node.get("geo"), dict) else {}
                floor_size = node.get("floorSize") if isinstance(node.get("floorSize"), dict) else {}
                item_dict = {
                    "url": node.get("url") or offers.get("url") or default_url or "",
                    "title": node.get("name") or "",
                    "description": node.get("description") or "",
                    "price": offers.get("price") or node.get("price"),
                    "sqm": floor_size.get("value") if floor_size else node.get("floorSize"),
                    "rooms": node.get("numberOfRooms"),
                    "bathrooms": node.get("numberOfBathroomsTotal"),
                    "address": addr.get("streetAddress"),
                    "comune": addr.get("addressLocality"),
                    "provincia": addr.get("addressRegion"),
                    "lat": geo.get("latitude"),
                    "lon": geo.get("longitude"),
                }
                parsed = ApifyActorClient.normalize_item(item_dict, "casa")
                if parsed is not None:
                    listings.append(parsed)
    return listings


class CasaAdapter:
    """Casa.it adapter: optional Apify backend, sitemap-verified deep-links, HTML/JSON parser."""

    portal_name = "casa"

    def __init__(self, http_client: HttpClient) -> None:
        self.http_client = http_client
        self.apify = ApifyActorClient(http_client)

    def build_search_url(self, query: SearchQuery) -> str:
        return build_casa_search_url(query)

    async def search(self, query: SearchQuery) -> PortalSearchOutput:
        """Return live Apify results when APIFY_TOKEN is set, else honest deep_link_only."""
        search_url = self.build_search_url(query)
        if not self.apify.is_configured:
            return PortalSearchOutput(
                portal=self.portal_name,
                listings=[],
                status=PortalStatus(
                    portal=self.portal_name,
                    status="deep_link_only",
                    backend="direct",
                    reason="DataDome CloudFront Lambda@Edge HTTP 403 — direct scraping disabled by policy",
                    search_url=search_url,
                    how_to_enable=(
                        "Set APIFY_TOKEN to enable live Casa.it search, "
                        "or save page HTML/JSON and import via import_listings."
                    ),
                    fetched_count=0,
                ),
                fetched_count=0,
                matched_count=0,
            )

        actor_id = self.http_client.settings.casa_apify_actor
        run_input = {
            "startUrls": [{"url": search_url}],
            "maxItems": min(max(query.limit, 1), 100),
        }
        try:
            raw_items = await self.apify.run_actor(actor_id, run_input)
        except (RedactedHttpError, ValueError) as exc:
            return PortalSearchOutput(
                portal=self.portal_name,
                listings=[],
                status=PortalStatus(
                    portal=self.portal_name,
                    status="deep_link_only",
                    backend="apify",
                    reason=f"Apify Casa.it actor error — degraded to deep-link ({exc})",
                    search_url=search_url,
                    how_to_enable="Check APIFY_TOKEN/actor settings or import HTML/JSON via import_listings.",
                    fetched_count=0,
                ),
                fetched_count=0,
                matched_count=0,
                warnings=[f"Casa Apify degraded: {exc}"],
            )

        parsed = [
            item
            for row in raw_items
            if (
                item := (
                    _parse_casa_obj(row)
                    or ApifyActorClient.normalize_item(
                        row,
                        "casa",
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
