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
    as_dict,
    dedup_listings_by_id,
    first_present,
    has_explicit_civic,
    is_unknown_bool_marker,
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


def _merge_feature_flag(current: bool | None, value: bool | None) -> bool | None:
    if value is False:
        return False
    if value is True and current is not False:
        return True
    return current


def _eval_feature_list_value(raw_label: Any, raw_compact: Any) -> bool | None:
    non_empty = [v for v in (raw_label, raw_compact) if v not in (None, "")]
    if not non_empty:
        return True
    parsed_flags = [parse_bool_flag(v) for v in non_empty]
    if any(flag is False for flag in parsed_flags):
        return False
    if any(flag is True for flag in parsed_flags):
        return True
    if all(is_unknown_bool_marker(v) for v in non_empty):
        return None
    return True


_BOX_PARKING_RE = re.compile(r"\bbox\b(?!\s+doccia)")


def _parse_real_estate_obj(
    re_obj: dict[str, Any],
    *,
    default_url: str | None = None,
) -> Listing | None:
    """Parse an Immobiliare.it Next.js `realEstate` object into a canonical Listing."""
    # Unwrap search-list wrapper `{ "realEstate": {...}, "seo": {"url": ...} }`
    seo_url: str | None = None
    if "realEstate" in re_obj and isinstance(re_obj["realEstate"], dict):
        seo = re_obj.get("seo")
        if isinstance(seo, dict) and isinstance(seo.get("url"), str):
            seo_url = seo["url"]
        re_obj = re_obj["realEstate"]

    raw_id = first_present(re_obj.get("id"), re_obj.get("uuid"))
    url = str(first_present(seo_url, re_obj.get("url"), default_url) or "")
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

    title = unescape_text(re_obj.get("title") or prop.get("caption"))
    description = unescape_text(prop.get("description") or re_obj.get("description"))

    price_raw = re_obj.get("price")
    if isinstance(price_raw, dict):
        price_eur = parse_positive_number(
            first_present(
                price_raw.get("value"),
                price_raw.get("formattedValue"),
                price_raw.get("amount"),
            )
        )
    else:
        price_eur = parse_positive_number(price_raw)

    costs = as_dict(prop.get("costs"))
    condo_fees = parse_monthly_condo_fees(
        first_present(costs.get("condominiumExpenses"), prop.get("condominiumExpenses"))
    )

    sqm = parse_positive_number(first_present(prop.get("surfaceValue"), prop.get("surface")))
    rooms = parse_italian_int(prop.get("rooms"))
    bathrooms = parse_italian_int(prop.get("bathrooms"))

    floor_obj = prop.get("floor")
    floor_raw: str | None = None
    if isinstance(floor_obj, dict):
        floor_val = first_present(floor_obj.get("value"), floor_obj.get("abbreviation"))
        floor_raw = unescape_opt_text(floor_val)
    elif floor_obj is not None:
        floor_raw = unescape_opt_text(floor_obj)
    floor_num, is_top_floor = parse_floor_info(floor_raw)

    has_elevator = parse_bool_flag(prop.get("elevator"))

    energy = as_dict(prop.get("energy"))
    energy_cls = energy.get("class")
    if isinstance(energy_cls, dict):
        energy_raw = first_present(energy_cls.get("name"), energy_cls.get("value"))
    else:
        energy_raw = first_present(energy_cls, prop.get("energyClass"))
    ape_class = normalize_energy_class(energy_raw)

    condition = unescape_opt_text(prop.get("ga4Condition") or prop.get("condition"))
    heating_type = unescape_opt_text(prop.get("ga4Heating") or prop.get("heating"))

    # Features / amenities
    has_balcony = parse_bool_flag(prop.get("balcony"))
    has_terrace = parse_bool_flag(prop.get("terrace"))
    has_garden = parse_bool_flag(prop.get("garden"))
    has_parking = parse_bool_flag(
        first_present(prop.get("ga4Garage"), prop.get("garage"), prop.get("parking"))
    )
    has_ac = parse_bool_flag(prop.get("airConditioning"))
    is_furnished = parse_bool_flag(first_present(prop.get("furniture"), prop.get("furnished")))

    feature_list = prop.get("featureList")
    if isinstance(feature_list, list):
        for f in feature_list:
            if not isinstance(f, dict):
                continue
            ftype = unescape_text(f.get("type")).lower()
            raw_label = unescape_opt_text(f.get("label"))
            raw_compact = unescape_opt_text(f.get("compactLabel"))
            flabel = f"{raw_label or ''} {raw_compact or ''}".lower()
            feat_val = _eval_feature_list_value(raw_label, raw_compact)
            if "elevat" in ftype or "ascensor" in ftype or "lift" in ftype or "ascensor" in flabel:
                has_elevator = _merge_feature_flag(has_elevator, feat_val)
            if "balcon" in ftype or "balcon" in flabel:
                has_balcony = _merge_feature_flag(has_balcony, feat_val)
            if "terrazz" in ftype or "terrace" in ftype or "terrazz" in flabel:
                has_terrace = _merge_feature_flag(has_terrace, feat_val)
            if "giardin" in ftype or "garden" in ftype or "giardin" in flabel:
                has_garden = _merge_feature_flag(has_garden, feat_val)
            if (
                "garage" in ftype
                or "parking" in ftype
                or _BOX_PARKING_RE.search(flabel)
                or "posto auto" in flabel
                or "garage" in flabel
            ):
                has_parking = _merge_feature_flag(has_parking, feat_val)
            if (
                "aircondition" in ftype
                or "climatizz" in ftype
                or "climatizz" in flabel
                or "aria condizion" in flabel
            ):
                has_ac = _merge_feature_flag(has_ac, feat_val)
            if "arredat" in flabel or "furnish" in ftype or "furnit" in ftype:
                is_furnished = _merge_feature_flag(is_furnished, feat_val)

    loc = as_dict(prop.get("location"))
    lat = parse_coord(loc.get("latitude"), is_lat=True)
    lon = parse_coord(loc.get("longitude"), is_lat=False)
    address_raw = unescape_opt_text(loc.get("address"))
    comune = unescape_opt_text(loc.get("city"))
    quartiere = unescape_opt_text(loc.get("macrozone") or loc.get("microzone"))
    provincia = (
        normalize_provincia(loc.get("province"))
        or normalize_provincia(loc.get("region"))
        or normalize_provincia(comune)
    )

    coord_precision: CoordPrecision = "none"
    if lat is not None and lon is not None:
        coord_precision = "exact" if has_explicit_civic(address_raw) else "approximate"

    adv = as_dict(re_obj.get("advertiser"))
    agency = as_dict(adv.get("agency"))
    agency_name = unescape_opt_text(agency.get("displayName") or agency.get("name"))
    is_private = agency_name is None

    photos: list[str] = []
    multimedia = as_dict(prop.get("multimedia"))
    raw_photos = multimedia.get("photos")
    if isinstance(raw_photos, list):
        for p in raw_photos:
            if isinstance(p, dict):
                urls = as_dict(p.get("urls"))
                u = urls.get("large") or urls.get("medium") or urls.get("small") or p.get("url")
                if isinstance(u, str) and u.startswith("http"):
                    photos.append(u)
            elif isinstance(p, str) and p.startswith("http"):
                photos.append(p)

    typology = re_obj.get("typology")
    typ_name = unescape_opt_text(typology.get("name") if isinstance(typology, dict) else typology)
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
    props = next_data.get("props")
    if not isinstance(props, dict):
        return []
    page_props = props.get("pageProps")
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
            state = q.get("state")
            state_data = state.get("data") if isinstance(state, dict) else None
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
            return dedup_listings_by_id(listings)
        if "results" in payload and isinstance(payload["results"], list):
            for item in payload["results"]:
                if isinstance(item, dict):
                    parsed = (
                        _parse_real_estate_obj(item, default_url=default_url)
                        if ("realEstate" in item or "properties" in item)
                        else ApifyActorClient.normalize_item(item, "immobiliare")
                    )
                    if parsed is not None:
                        listings.append(parsed)
            return dedup_listings_by_id(listings)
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
    return dedup_listings_by_id(listings)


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
    return parse_json_ld_listings(
        soup, portal="immobiliare", default_url=default_url, id_regex=_IMMOBILIARE_ID_RE
    )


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
            fk_reg = str(entry.get("fkRegione") or "").strip().lower()
            id_prov = str(entry.get("idProvincia") or "").strip().upper()
            if (fk_reg and fk_reg != "lom") or (id_prov and id_prov not in LOMBARDIA_PROVINCE_CODES):
                continue
            center = as_dict(entry.get("center"))
            lombardia_matches.append(
                {
                    "id": str(entry.get("id") or ""),
                    "label": str(entry.get("label") or ""),
                    "type": entry.get("type"),
                    "fkRegione": fk_reg or ("lom" if id_prov in LOMBARDIA_PROVINCE_CODES else None),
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
        matched = apply_post_filters(parsed, query, include_core_filters=True)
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
