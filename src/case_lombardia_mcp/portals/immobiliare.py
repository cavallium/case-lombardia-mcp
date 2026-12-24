"""Immobiliare.it adapter: live geo autocomplete, deep-links, optional Apify, __NEXT_DATA__ parser."""

from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import urlencode

from bs4 import BeautifulSoup

from case_lombardia_mcp.http_client import HttpClient, RedactedHttpError
from case_lombardia_mcp.lombardia import LOMBARDIA_PROVINCE_CODES, resolve_province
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

IMMOBILIARE_GEO_URL = "https://www.immobiliare.it/api-next/geography/autocomplete/"
GEO_CACHE_TTL_S = 86_400

_IMMOBILIARE_ID_RE = re.compile(r"/annunci/(\d+)")

_SALE_PATH_MAP: dict[str, str] = {
    "all": "vendita-case",
    "apartment": "vendita-case",
    "villa": "vendita-ville",
    "loft": "vendita-loft",
    "room": "vendita-case",
    "garage": "vendita-garage",
    "commercial": "vendita-locali-commerciali",
    "land": "vendita-terreni",
}

_RENT_PATH_MAP: dict[str, str] = {
    "all": "affitto-case",
    "apartment": "affitto-case",
    "villa": "affitto-ville",
    "loft": "affitto-loft",
    "room": "affitto-stanze",
    "garage": "affitto-garage",
    "commercial": "affitto-locali-commerciali",
    "land": "affitto-terreni",
}


def build_immobiliare_search_url(query: SearchQuery, *, location_slug: str | None = None) -> str:
    """Build a canonical pre-filtered Immobiliare.it search deep-link URL."""
    path_map = _SALE_PATH_MAP if query.contract_type == "sale" else _RENT_PATH_MAP
    section = path_map.get(query.property_type, "vendita-case")

    if location_slug:
        loc_part = slugify_location(location_slug)
    elif query.comune:
        loc_part = slugify_location(query.comune)
    elif query.provincia:
        prov_info = resolve_province(query.provincia)
        if prov_info is not None:
            loc_part = f"{slugify_location(prov_info.name)}-provincia"
        else:
            loc_part = f"{slugify_location(query.provincia)}-provincia"
    else:
        loc_part = "lombardia"

    path_segments = [section, loc_part]
    if query.zone and query.comune:
        z_slug = slugify_location(query.zone)
        if z_slug and not z_slug.isdigit() and not re.match(r"^\d+-\d+$", z_slug):
            path_segments.append(z_slug)

    params: dict[str, Any] = {}
    if query.min_price is not None:
        params["prezzoMinimo"] = query.min_price
    if query.max_price is not None:
        params["prezzoMassimo"] = query.max_price
    if query.min_sqm is not None:
        params["superficieMinima"] = query.min_sqm
    if query.max_sqm is not None:
        params["superficieMassima"] = query.max_sqm
    if query.min_rooms is not None:
        params["localiMinimo"] = query.min_rooms
    if query.max_rooms is not None:
        params["localiMassimo"] = query.max_rooms
    if query.min_bathrooms is not None:
        params["bagni"] = query.min_bathrooms
    if query.is_furnished is True:
        params["arredato"] = "1"
    if query.keywords:
        params["parolaChiave"] = query.keywords

    if query.sort == "price_asc":
        params["criterio"] = "prezzo"
        params["ordine"] = "asc"
    elif query.sort == "price_desc":
        params["criterio"] = "prezzo"
        params["ordine"] = "desc"
    elif query.sort == "date_desc":
        params["criterio"] = "dataModifica"
        params["ordine"] = "desc"

    base = f"https://www.immobiliare.it/{'/'.join(path_segments)}/"
    return f"{base}?{urlencode(params)}" if params else base


def _parse_real_estate_obj(
    re_obj: dict[str, Any],
    *,
    default_url: str | None = None,
) -> Listing | None:
    """Parse an Immobiliare.it Next.js `realEstate` object into a canonical Listing."""
    if not isinstance(re_obj, dict):
        return None

    # Unwrap search-list wrapper `{ "realEstate": {...}, "seo": {"url": ...} }`
    seo_url: str | None = None
    if "realEstate" in re_obj and isinstance(re_obj["realEstate"], dict):
        seo = re_obj.get("seo")
        if isinstance(seo, dict) and isinstance(seo.get("url"), str):
            seo_url = seo["url"]
        re_obj = re_obj["realEstate"]

    raw_id = re_obj.get("id") or re_obj.get("uuid")
    url = str(seo_url or re_obj.get("url") or default_url or "")
    if raw_id is None and url:
        m = _IMMOBILIARE_ID_RE.search(url)
        if m:
            raw_id = m.group(1)
    if raw_id is None:
        return None
    if not url and str(raw_id).isdigit():
        url = f"https://www.immobiliare.it/annunci/{raw_id}/"

    props_list = re_obj.get("properties")
    prop: dict[str, Any] = (
        props_list[0] if isinstance(props_list, list) and props_list and isinstance(props_list[0], dict) else {}
    )

    title = str(re_obj.get("title") or prop.get("caption") or "").strip()
    description = str(prop.get("description") or re_obj.get("description") or "").strip()

    price_obj = re_obj.get("price") if isinstance(re_obj.get("price"), dict) else {}
    price_eur = parse_italian_number(
        price_obj.get("value") if price_obj else re_obj.get("price")
    )

    costs = prop.get("costs") if isinstance(prop.get("costs"), dict) else {}
    condo_fees = parse_italian_number(
        costs.get("condominiumExpenses") or prop.get("condominiumExpenses")
    )

    sqm = parse_italian_number(prop.get("surfaceValue") or prop.get("surface"))
    rooms = parse_italian_int(prop.get("rooms"))
    bathrooms = parse_italian_int(prop.get("bathrooms"))

    floor_obj = prop.get("floor")
    floor_raw: str | None = None
    if isinstance(floor_obj, dict):
        floor_raw = str(floor_obj.get("value") or floor_obj.get("abbreviation") or "") or None
    elif floor_obj is not None:
        floor_raw = str(floor_obj)
    floor_num, is_top_floor = parse_floor_info(floor_raw)

    has_elevator = parse_bool_flag(prop.get("elevator"))

    energy = prop.get("energy") if isinstance(prop.get("energy"), dict) else {}
    energy_cls = energy.get("class")
    if isinstance(energy_cls, dict):
        energy_raw = energy_cls.get("name") or energy_cls.get("value")
    else:
        energy_raw = energy_cls or prop.get("energyClass")
    ape_class = normalize_energy_class(energy_raw)

    condition = str(prop.get("ga4Condition") or prop.get("condition") or "").strip() or None
    heating_type = str(prop.get("ga4Heating") or prop.get("heating") or "").strip() or None

    # Features / amenities
    has_balcony = parse_bool_flag(prop.get("balcony"))
    has_terrace = parse_bool_flag(prop.get("terrace"))
    has_garden = parse_bool_flag(prop.get("garden"))
    has_parking = parse_bool_flag(prop.get("ga4Garage") or prop.get("garage") or prop.get("parking"))
    has_ac = parse_bool_flag(prop.get("airConditioning"))
    is_furnished = parse_bool_flag(prop.get("furniture") or prop.get("furnished"))

    feature_list = prop.get("featureList")
    if isinstance(feature_list, list):
        for f in feature_list:
            if not isinstance(f, dict):
                continue
            ftype = str(f.get("type") or "").lower()
            flabel = str(f.get("label") or "").lower()
            if "balcon" in ftype or "balcon" in flabel:
                has_balcony = True
            if "terrazz" in ftype or "terrazz" in flabel:
                has_terrace = True
            if "giardin" in ftype or "giardin" in flabel:
                has_garden = True
            if "garage" in ftype or "box" in flabel or "posto auto" in flabel:
                has_parking = True
            if "climatizz" in flabel or "aria condizion" in flabel:
                has_ac = True
            if "arredat" in flabel:
                is_furnished = "non arredat" not in flabel

    loc = prop.get("location") if isinstance(prop.get("location"), dict) else {}
    lat = parse_coord(loc.get("latitude"), is_lat=True)
    lon = parse_coord(loc.get("longitude"), is_lat=False)
    address_raw = str(loc.get("address") or "").strip() or None
    comune = str(loc.get("city") or "").strip() or None
    quartiere = str(loc.get("macrozone") or loc.get("microzone") or "").strip() or None
    provincia = normalize_provincia(loc.get("province") or loc.get("region"))

    coord_precision: CoordPrecision = "none"
    if lat is not None and lon is not None:
        coord_precision = "exact" if has_explicit_civic(address_raw) else "approximate"

    adv = re_obj.get("advertiser") if isinstance(re_obj.get("advertiser"), dict) else {}
    agency = adv.get("agency") if isinstance(adv.get("agency"), dict) else {}
    agency_name = str(agency.get("displayName") or agency.get("name") or "").strip() or None
    is_private = agency_name is None

    photos: list[str] = []
    multimedia = prop.get("multimedia") if isinstance(prop.get("multimedia"), dict) else {}
    for p in multimedia.get("photos") or []:
        if isinstance(p, dict):
            urls = p.get("urls") if isinstance(p.get("urls"), dict) else {}
            u = urls.get("large") or urls.get("medium") or urls.get("small") or p.get("url")
            if isinstance(u, str) and u.startswith("http"):
                photos.append(u)
        elif isinstance(p, str) and p.startswith("http"):
            photos.append(p)

    typology = re_obj.get("typology")
    typ_name = typology.get("name") if isinstance(typology, dict) else typology
    contract_type = normalize_contract_type(re_obj.get("contract") or url, default="sale")
    property_type = normalize_property_type(typ_name or title, default="apartment")

    return Listing(
        portal="immobiliare",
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
        has_elevator=has_elevator,
        ape_class=ape_class,
        condition=condition,
        heating_type=heating_type,
        has_balcony=has_balcony,
        has_terrace=has_terrace,
        has_garden=has_garden,
        has_parking=has_parking,
        has_ac=has_ac,
        is_furnished=is_furnished,
        provincia=provincia,
        comune=comune,
        quartiere=quartiere,
        address_raw=address_raw,
        lat=lat,
        lon=lon,
        coord_precision=coord_precision,
        is_private_seller=is_private,
        agency_name=agency_name,
        portal_published_at=str(re_obj.get("lastModified") or "") or None,
        photos=list(dict.fromkeys(photos)),
        raw_payload=re_obj,
    )


def _extract_next_data_results(next_data: dict[str, Any]) -> list[dict[str, Any]]:
    page_props = next_data.get("props", {}).get("pageProps", {})
    if not isinstance(page_props, dict):
        return []
    found: list[dict[str, Any]] = []

    detail = page_props.get("detailData")
    if isinstance(detail, dict) and isinstance(detail.get("realEstate"), dict):
        found.append(detail["realEstate"])

    for key in ("results", "listings"):
        vals = page_props.get(key)
        if isinstance(vals, list):
            found.extend(v for v in vals if isinstance(v, dict))

    search_list = page_props.get("searchList")
    if isinstance(search_list, dict) and isinstance(search_list.get("results"), list):
        found.extend(v for v in search_list["results"] if isinstance(v, dict))

    dehydrated = page_props.get("dehydratedState")
    if isinstance(dehydrated, dict) and isinstance(dehydrated.get("queries"), list):
        for q in dehydrated["queries"]:
            if not isinstance(q, dict):
                continue
            state_data = q.get("state", {}).get("data")
            if isinstance(state_data, dict):
                if isinstance(state_data.get("results"), list):
                    found.extend(v for v in state_data["results"] if isinstance(v, dict))
                if isinstance(state_data.get("realEstate"), dict):
                    found.append(state_data["realEstate"])
    return found


def parse_immobiliare_json(payload: Any, *, default_url: str | None = None) -> list[Listing]:
    """Parse Immobiliare.it Next.js JSON, search results, or Apify export into canonical Listings."""
    listings: list[Listing] = []
    if isinstance(payload, dict):
        if "props" in payload and isinstance(payload["props"], dict):
            candidates = _extract_next_data_results(payload)
            for item in candidates:
                parsed = _parse_real_estate_obj(item, default_url=default_url)
                if parsed is not None:
                    listings.append(parsed)
            return listings
        if "results" in payload and isinstance(payload["results"], list):
            for item in payload["results"]:
                if isinstance(item, dict):
                    parsed = _parse_real_estate_obj(item, default_url=default_url) or (
                        ApifyActorClient.normalize_item(item, "immobiliare")
                    )
                    if parsed is not None:
                        listings.append(parsed)
            return listings
        if "realEstate" in payload or "properties" in payload:
            parsed = _parse_real_estate_obj(payload, default_url=default_url)
            return [parsed] if parsed is not None else []
        parsed = ApifyActorClient.normalize_item(payload, "immobiliare")
        return [parsed] if parsed is not None else []

    if isinstance(payload, list):
        for item in payload:
            if not isinstance(item, dict):
                continue
            parsed = (
                _parse_real_estate_obj(item, default_url=default_url)
                if ("realEstate" in item or "properties" in item)
                else ApifyActorClient.normalize_item(item, "immobiliare")
            )
            if parsed is not None:
                listings.append(parsed)
    return listings


def _parse_json_ld_block(
    soup: BeautifulSoup,
    *,
    portal: str,
    default_url: str | None = None,
) -> list[Listing]:
    listings: list[Listing] = []
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw_text = script.string or script.get_text()
        if not raw_text or not raw_text.strip():
            continue
        try:
            data = json.loads(raw_text)
        except ValueError:
            continue
        items = data if isinstance(data, list) else [data]
        for obj in items:
            if not isinstance(obj, dict):
                continue
            graph = obj.get("@graph")
            candidates = graph if isinstance(graph, list) else [obj]
            for node in candidates:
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
                item_dict: dict[str, Any] = {
                    "url": node.get("url") or offers.get("url") or default_url or "",
                    "title": node.get("name") or "",
                    "description": node.get("description") or "",
                    "price": offers.get("price") or node.get("price"),
                    "sqm": floor_size.get("value") if floor_size else node.get("floorSize"),
                    "rooms": node.get("numberOfRooms"),
                    "bathrooms": node.get("numberOfBathroomsTotal") or node.get("numberOfFullBathrooms"),
                    "address": addr.get("streetAddress"),
                    "comune": addr.get("addressLocality"),
                    "provincia": addr.get("addressRegion"),
                    "lat": geo.get("latitude"),
                    "lon": geo.get("longitude"),
                    "photos": node.get("image") if isinstance(node.get("image"), list) else ([node["image"]] if isinstance(node.get("image"), str) else []),
                }
                parsed = ApifyActorClient.normalize_item(item_dict, portal)  # type: ignore[arg-type]
                if parsed is not None:
                    listings.append(parsed)
    return listings


def parse_immobiliare_html(html: str, *, default_url: str | None = None) -> list[Listing]:
    """Parse saved Immobiliare.it HTML (`__NEXT_DATA__` primary, JSON-LD fallback) into Listings."""
    soup = BeautifulSoup(html, "html.parser")
    script = soup.find("script", id="__NEXT_DATA__")
    if script is not None:
        raw_text = script.string or script.get_text()
        if raw_text and raw_text.strip():
            try:
                next_data = json.loads(raw_text)
                parsed = parse_immobiliare_json(next_data, default_url=default_url)
                if parsed:
                    return parsed
            except ValueError:
                pass
    return _parse_json_ld_block(soup, portal="immobiliare", default_url=default_url)


class ImmobiliareAdapter:
    """Immobiliare.it adapter: live geo autocomplete, deep-link builder, optional Apify."""

    portal_name = "immobiliare"

    def __init__(self, http_client: HttpClient) -> None:
        self.http_client = http_client
        self.apify = ApifyActorClient(http_client)

    def build_search_url(self, query: SearchQuery) -> str:
        return build_immobiliare_search_url(query)

    async def resolve_location(self, query_text: str) -> list[dict[str, Any]]:
        """Query live `/api-next/geography/autocomplete/?query=...` and filter Lombardia matches."""
        q = query_text.strip()
        if not q:
            return []
        try:
            raw = await self.http_client.get_json(
                IMMOBILIARE_GEO_URL,
                params={"query": q},
                cache_provider="immobiliare",
                cache_operation="geo_autocomplete",
                cache_ttl_seconds=GEO_CACHE_TTL_S,
            )
        except RedactedHttpError:
            # Static capoluogo fallback from lombardia.PROVINCES
            prov = resolve_province(q)
            if prov is not None:
                return [
                    {
                        "id": str(prov.immobiliare_capoluogo_id),
                        "label": prov.name,
                        "type": 2,
                        "fkRegione": "lom",
                        "idProvincia": prov.sigla,
                        "idComune": str(prov.immobiliare_capoluogo_id),
                        "keyurl": prov.immobiliare_keyurl,
                        "lat": prov.capoluogo_lat,
                        "lon": prov.capoluogo_lon,
                        "fallback": True,
                    }
                ]
            return []

        if not isinstance(raw, list):
            return []

        lombardia_matches: list[dict[str, Any]] = []
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            fk_reg = str(entry.get("fkRegione") or "").lower()
            id_prov = str(entry.get("idProvincia") or "").upper()
            if fk_reg and fk_reg != "lom" and id_prov not in LOMBARDIA_PROVINCE_CODES:
                continue
            center = entry.get("center") if isinstance(entry.get("center"), dict) else {}
            lombardia_matches.append(
                {
                    "id": str(entry.get("id") or ""),
                    "label": str(entry.get("label") or ""),
                    "type": entry.get("type"),
                    "fkRegione": fk_reg or "lom",
                    "idProvincia": id_prov or None,
                    "idComune": str(entry.get("idComune") or "") or None,
                    "keyurl": entry.get("keyurl"),
                    "lat": parse_coord(center.get("lat"), is_lat=True),
                    "lon": parse_coord(center.get("lng") or center.get("lon"), is_lat=False),
                }
            )
        return lombardia_matches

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
                    reason="DataDome WAF HTTP 403 — direct scraping disabled by policy",
                    search_url=search_url,
                    how_to_enable=(
                        "Set APIFY_TOKEN to enable live Immobiliare.it search, "
                        "or save page HTML/JSON and import via import_listings."
                    ),
                    fetched_count=0,
                ),
                fetched_count=0,
                matched_count=0,
            )

        actor_id = self.http_client.settings.immobiliare_apify_actor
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
                    reason=f"Apify Immobiliare actor error — degraded to deep-link ({exc})",
                    search_url=search_url,
                    how_to_enable="Check APIFY_TOKEN/actor settings or import HTML/JSON via import_listings.",
                    fetched_count=0,
                ),
                fetched_count=0,
                matched_count=0,
                warnings=[f"Immobiliare Apify degraded: {exc}"],
            )

        parsed = [
            item
            for row in raw_items
            if (
                item := (
                    _parse_real_estate_obj(row)
                    if ("realEstate" in row or "properties" in row)
                    else ApifyActorClient.normalize_item(
                        row,
                        "immobiliare",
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
        returned = matched[: query.limit]
        return PortalSearchOutput(
            portal=self.portal_name,
            listings=returned,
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
