"""Casa.it adapter: sitemap-verified deep-links, optional Apify, __INITIAL_STATE__/JSON-LD parser."""

from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import urlencode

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
    as_dict,
    dedup_listings_by_id,
    first_present,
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
    slugify_location,
    unescape_opt_text,
    unescape_text,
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
    raw_id = first_present(obj.get("id"), obj.get("listingId"), obj.get("propertyId"))
    url = str(first_present(obj.get("url"), obj.get("uri"), default_url) or "")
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

    geo = as_dict(obj.get("geo"))
    geo_info = as_dict(obj.get("geoInfos"))
    features = as_dict(obj.get("features"))

    lat = parse_coord(
        first_present(obj.get("lat"), obj.get("latitude"), geo.get("lat"), geo_info.get("lat")),
        is_lat=True,
    )
    lon = parse_coord(
        first_present(
            obj.get("lon"),
            obj.get("lng"),
            obj.get("longitude"),
            geo.get("lng"),
            geo.get("lon"),
            geo_info.get("lon"),
        ),
        is_lat=False,
    )
    address_raw = unescape_opt_text(
        obj.get("address") or geo.get("address") or geo_info.get("street")
    )
    comune = unescape_opt_text(
        obj.get("city") or obj.get("town") or geo.get("town") or geo_info.get("town_name")
    )
    quartiere = unescape_opt_text(
        obj.get("zone") or geo.get("zone") or geo_info.get("district_name")
    )
    provincia = (
        normalize_provincia(obj.get("province"))
        or normalize_provincia(geo.get("province"))
        or normalize_provincia(geo_info.get("province_code"))
        or normalize_provincia(comune)
    )

    coord_precision: CoordPrecision = "none"
    if lat is not None and lon is not None:
        coord_precision = "exact" if has_explicit_civic(address_raw) else "approximate"

    floor_val = first_present(obj.get("floor"), features.get("floor"))
    floor_raw = unescape_opt_text(floor_val)
    floor_num, is_top_floor = parse_floor_info(floor_raw)

    price_raw = obj.get("price")
    if isinstance(price_raw, dict):
        price_eur = parse_positive_number(
            first_present(
                price_raw.get("value"),
                price_raw.get("amount"),
                price_raw.get("formattedValue"),
            )
        )
    else:
        price_eur = parse_positive_number(price_raw)

    agency_obj = obj.get("agency")
    agency_name: str | None = None
    if isinstance(agency_obj, dict):
        agency_name = unescape_opt_text(agency_obj.get("name") or agency_obj.get("displayName"))
    elif isinstance(agency_obj, str):
        agency_name = unescape_opt_text(agency_obj)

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

    priv_flag = parse_bool_flag(obj.get("isPrivate"))
    is_private_seller = priv_flag if priv_flag is not None else (agency_name is None)
    title_clean = unescape_text(obj.get("title"))

    return Listing(
        portal="casa",
        portal_listing_id=str(raw_id),
        url=url,
        contract_type=normalize_contract_type(
            first_present(obj.get("contract"), obj.get("operation"), url), default="sale"
        ),
        property_type=normalize_property_type(
            first_present(obj.get("propertyType"), obj.get("typology"), title_clean),
            default="apartment",
        ),
        status="active",
        title=title_clean,
        description=unescape_text(obj.get("description")),
        price_eur=price_eur,
        condo_fees_monthly=parse_monthly_condo_fees(
            first_present(
                obj.get("condoFees"), obj.get("speseCondominiali"), features.get("condoFees")
            )
        ),
        sqm=parse_positive_number(
            first_present(obj.get("mq"), obj.get("sqm"), obj.get("size"), features.get("mq"))
        ),
        rooms=parse_italian_int(
            first_present(obj.get("rooms"), obj.get("locali"), features.get("rooms"))
        ),
        bathrooms=parse_italian_int(
            first_present(obj.get("bathrooms"), obj.get("bagni"), features.get("baths"))
        ),
        floor_raw=floor_raw,
        floor_num=floor_num,
        is_top_floor=is_top_floor,
        has_elevator=parse_bool_flag(first_present(obj.get("elevator"), features.get("elevator"))),
        ape_class=normalize_energy_class(
            first_present(obj.get("energyClass"), features.get("energyClass"))
        ),
        condition=unescape_opt_text(obj.get("condition") or features.get("condition")),
        heating_type=unescape_opt_text(obj.get("heating") or features.get("heating")),
        has_balcony=parse_bool_flag(first_present(obj.get("balcony"), features.get("balcony"))),
        has_terrace=parse_bool_flag(first_present(obj.get("terrace"), features.get("terrace"))),
        has_garden=parse_bool_flag(first_present(obj.get("garden"), features.get("garden"))),
        has_parking=parse_bool_flag(
            first_present(
                obj.get("parking"), obj.get("garage"), features.get("parking"), features.get("garage")
            )
        ),
        has_ac=parse_bool_flag(
            first_present(obj.get("airConditioning"), features.get("airConditioning"))
        ),
        is_furnished=parse_bool_flag(first_present(obj.get("furnished"), features.get("furnished"))),
        provincia=provincia,
        comune=comune,
        quartiere=quartiere,
        address_raw=address_raw,
        lat=lat,
        lon=lon,
        coord_precision=coord_precision,
        is_private_seller=is_private_seller,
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
            return dedup_listings_by_id(listings)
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
    return dedup_listings_by_id(listings)


def _extract_initial_state_json(html: str) -> dict[str, Any] | None:
    """Safely decode JSON object assigned to `window.__INITIAL_STATE__` using JSONDecoder.raw_decode."""
    decoder = json.JSONDecoder()
    for match in _INITIAL_STATE_MARKER_RE.finditer(html):
        start_idx = match.end()
        try:
            obj, _ = decoder.raw_decode(html, start_idx)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            continue
    return None


def parse_casa_html(html: str, *, default_url: str | None = None) -> list[Listing]:
    """Parse saved Casa.it HTML (`window.__INITIAL_STATE__` primary, JSON-LD fallback)."""
    state = _extract_initial_state_json(html)
    if state is not None:
        parsed = parse_casa_json(state, default_url=default_url)
        if parsed:
            return parsed

    return parse_json_ld_listings(
        html, portal="casa", default_url=default_url, id_regex=_CASA_ID_RE
    )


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
        matched = apply_post_filters(parsed, query, include_core_filters=True)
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
