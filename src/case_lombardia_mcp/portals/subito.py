"""Subito.it live Hades JSON API adapter with bounded over-fetch and deep-link degradation."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlencode

from case_lombardia_mcp.http_client import HttpClient, RedactedHttpError
from case_lombardia_mcp.lombardia import (
    ISTAT_PROV_PREFIX_TO_SIGLA,
    MILANO_SUBITO_ZONES,
    PROVINCES,
    lookup_lombardia_comune,
    resolve_province,
)
from case_lombardia_mcp.models import (
    CoordPrecision,
    Listing,
    PortalStatus,
    PropertyType,
    SearchQuery,
)
from case_lombardia_mcp.portals.base import (
    ApifyActorClient,
    PortalSearchOutput,
    apply_post_filters,
    as_dict,
    has_explicit_civic,
    has_post_filters,
    normalize_contract_type,
    normalize_energy_class,
    normalize_provincia,
    parse_bool_flag,
    parse_coord,
    parse_floor_info,
    parse_italian_int,
    parse_italian_number,
    parse_monthly_condo_fees,
    parse_positive_number,
    slugify_location,
)
from case_lombardia_mcp.shared_utils import fold_italian

HADES_BASE_URL = "https://hades.subito.it/v1"
LOMBARDIA_REGION_ID = "4"
SUBITO_PHOTO_RULE = "gallery-desktop-2x-auto"
SUBITO_MAX_OVERFETCH_PAGES = 3
SUBITO_OVERFETCH_PAGE_SIZE = 100
GEO_CACHE_TTL_S = 86_400

PROPERTY_TYPE_TO_SUBITO_CAT: dict[str, str] = {
    "all": "6",
    "apartment": "7",
    "villa": "29",
    "loft": "32",
    "room": "43",
    "garage": "31",
    "land": "30",
    "commercial": "8",
}

SUBITO_CAT_TO_PROPERTY_TYPE: dict[str, PropertyType] = {
    "6": "other",
    "7": "apartment",
    "29": "villa",
    "32": "loft",
    "43": "room",
    "31": "garage",
    "30": "land",
    "8": "commercial",
    "33": "apartment",
}

PROPERTY_TYPE_TO_WEB_SLUG: dict[str, str] = {
    "all": "immobili",
    "apartment": "appartamenti",
    "villa": "ville-singole-e-a-schiera",
    "loft": "loft-mansarde-e-altro",
    "room": "camere-posti-letto",
    "garage": "garage-e-box",
    "land": "terreni-e-rustici",
    "commercial": "uffici-locali-commerciali",
}

SORT_TO_SUBITO: dict[str, str] = {
    "date_desc": "datedesc",
    "price_asc": "priceasc",
    "price_desc": "pricedesc",
    "relevance": "relevance",
}

_TERRACE_NEG_RE = re.compile(r"\b(?:senza|no|non|assent\w*)\s+terrazz\w*")

# Expanded full names for abbreviated Milano Subito zone labels (MILANO_SUBITO_ZONES)
_MILANO_ZONE_ALIASES: dict[str, tuple[str, ...]] = {
    "015146-7": (
        "corso 22 marzo",
        "corso xxii marzo",
        "22 marzo",
        "xxii marzo",
        "corso ventidue marzo",
        "ventidue marzo",
        "viale umbria",
    ),
    "015146-11": ("porta genova", "p.ta genova", "pta genova", "via solari", "viale papiniano"),
    "015146-12": (
        "ludovico il moro",
        "lodovico il moro",
        "ludovico moro",
        "lodovico moro",
        "l. moro",
        "via lorenteggio",
    ),
    "015146-13": ("bande nere", "b. nere", "via forze armate"),
    "015146-16": ("quarto oggiaro", "q. oggiaro", "viale certosa"),
}


def _is_milano_municipality(
    istat_code: str | None, ci: int | None, comune: str | None
) -> bool:
    return istat_code == "015146" or (
        istat_code is None
        and ci == 8
        and (not comune or fold_italian(comune) == "milano")
    )


def build_subito_search_url(query: SearchQuery) -> str:
    """Build a canonical pre-filtered Subito.it web search URL for Lombardia."""
    op_slug = "vendita" if query.contract_type == "sale" else "affitto"
    cat_slug = PROPERTY_TYPE_TO_WEB_SLUG.get(query.property_type, "immobili")
    path_parts = ["annunci-lombardia", op_slug, cat_slug]

    prov_info = resolve_province(query.provincia) if query.provincia else None
    if prov_info is None and query.istat_code and len(query.istat_code) >= 3:
        sigla = ISTAT_PROV_PREFIX_TO_SIGLA.get(query.istat_code[:3])
        if sigla:
            prov_info = PROVINCES[sigla]
    if prov_info is None and query.comune:
        found = lookup_lombardia_comune(query.comune)
        prov_info = PROVINCES[found[0]] if found is not None else resolve_province(query.comune)

    if prov_info is not None:
        path_parts.append(slugify_location(prov_info.name))
    if query.comune:
        path_parts.append(slugify_location(query.comune))

    params: dict[str, Any] = {}
    if query.min_price is not None:
        params["ps"] = query.min_price
    if query.max_price is not None:
        params["pe"] = query.max_price
    if query.min_sqm is not None:
        params["szs"] = query.min_sqm
    if query.max_sqm is not None:
        params["sze"] = query.max_sqm
    if query.min_rooms is not None:
        params["rs"] = query.min_rooms
    if query.max_rooms is not None:
        params["re"] = query.max_rooms
    if query.keywords:
        params["q"] = query.keywords
    if query.seller_type == "private":
        params["advt"] = "0"
    elif query.seller_type == "agency":
        params["advt"] = "1"

    base = f"https://www.subito.it/{'/'.join(path_parts)}/"
    if params:
        return f"{base}?{urlencode(params)}"
    return base


def _resolve_milano_zone_key(zone: str | None) -> str | None:
    if not zone:
        return None
    z = zone.strip()
    if z in MILANO_SUBITO_ZONES:
        return z
    if z.isdigit() and f"015146-{z}" in MILANO_SUBITO_ZONES:
        return f"015146-{z}"
    z_folded = fold_italian(z)
    if not z_folded:
        return None
    for key, label in MILANO_SUBITO_ZONES.items():
        if z_folded in fold_italian(label):
            return key
    for key, aliases in _MILANO_ZONE_ALIASES.items():
        if any(z_folded in alias or alias in z_folded for alias in aliases):
            return key
    return None


def _feature_first(feature: dict[str, Any]) -> tuple[str | None, str | None]:
    values = feature.get("values")
    if not isinstance(values, list) or not values:
        return None, None
    first = values[0]
    if not isinstance(first, dict):
        return str(first), str(first)
    key = first.get("key")
    val = first.get("value")
    return (str(key) if key is not None else None), (str(val) if val is not None else None)


def _feature_bool(feature: dict[str, Any]) -> bool | None:
    key, val = _feature_first(feature)
    if val is not None:
        parsed = parse_bool_flag(val)
        if parsed is not None:
            return parsed
    if key is not None and key.strip().lower() in {"0", "1", "true", "false"}:
        return parse_bool_flag(key)
    return None


def _feature_number(
    key: str | None, val: str | None, *, positive_only: bool = False
) -> float | None:
    parser = parse_positive_number if positive_only else parse_italian_number
    parsed = parser(key)
    if parsed is not None:
        return parsed
    return parser(val)


def _feature_int(key: str | None, val: str | None) -> int | None:
    parsed = parse_italian_int(key)
    if parsed is not None:
        return parsed
    return parse_italian_int(val)


def parse_subito_ad(ad: dict[str, Any]) -> Listing | None:
    """Parse a single Subito Hades ad JSON object (including all 19 observed features[]) into Listing."""
    urn = str(ad.get("urn") or ad.get("id") or "").strip()
    if not urn:
        return None
    urls = as_dict(ad.get("urls"))
    url = str(urls.get("default") or urls.get("mobile") or ad.get("url") or "")

    type_obj = as_dict(ad.get("type"))
    contract_type = normalize_contract_type(type_obj.get("key") or type_obj.get("value"), default="sale")

    cat_obj = as_dict(ad.get("category"))
    cat_key = str(cat_obj.get("key") or "")
    property_type = SUBITO_CAT_TO_PROPERTY_TYPE.get(cat_key, "apartment")

    title = str(ad.get("subject") or "").strip()
    description = str(ad.get("body") or "").strip()

    dates = as_dict(ad.get("dates"))
    published_at = dates.get("display_iso8601") or dates.get("display")

    # Geo & coordinates
    geo = as_dict(ad.get("geo"))
    city = as_dict(geo.get("city"))
    town = as_dict(geo.get("town"))
    zone = as_dict(geo.get("zone"))
    geo_map = as_dict(geo.get("map"))

    provincia = normalize_provincia(city.get("short_name") or city.get("value"))
    comune = str(town.get("value") or "").strip() or None
    istat_code = str(town.get("istat") or town.get("key") or "").strip() or None
    quartiere = str(zone.get("value") or "").strip() or None

    address_raw_val = geo_map.get("address") or geo.get("address")
    address_raw = str(address_raw_val).strip() if address_raw_val else None

    lat = parse_coord(geo_map.get("latitude"), is_lat=True)
    lon = parse_coord(geo_map.get("longitude"), is_lat=False)
    coord_precision: CoordPrecision = "none"
    if lat is not None and lon is not None:
        coord_precision = "exact" if has_explicit_civic(address_raw) else "approximate"

    # Advertiser
    advertiser = as_dict(ad.get("advertiser"))
    is_company = bool(advertiser.get("company"))
    is_private_seller = not is_company
    agency_name: str | None = None
    if is_company:
        agency_name = str(advertiser.get("shop_name") or advertiser.get("name") or "").strip() or None

    # Photos
    photos: list[str] = []
    images = ad.get("images")
    if isinstance(images, list):
        for img in images:
            if not isinstance(img, dict):
                continue
            cdn = img.get("cdn_base_url")
            if isinstance(cdn, str) and cdn.startswith("http"):
                sep = "&" if "?" in cdn else "?"
                photos.append(f"{cdn}{sep}rule={SUBITO_PHOTO_RULE}")
            else:
                fallback = img.get("uri") or img.get("url")
                if isinstance(fallback, str) and fallback.startswith("http"):
                    photos.append(fallback)

    # All 19 structured features[] URIs
    price_eur: float | None = None
    condo_fees_monthly: float | None = None
    sqm: float | None = None
    rooms: int | None = None
    bathrooms: int | None = None
    floor_raw: str | None = None
    floor_num: float | None = None
    is_top_floor = False
    has_elevator: bool | None = None
    ape_class: str | None = None
    condition: str | None = None
    heating_type: str | None = None
    has_balcony: bool | None = None
    has_terrace: bool | None = None
    has_garden: bool | None = None
    has_parking: bool | None = None
    has_ac: bool | None = None
    is_furnished: bool | None = None
    extra_features: dict[str, Any] = {}

    features = ad.get("features")
    if isinstance(features, list):
        for feat in features:
            if not isinstance(feat, dict):
                continue
            uri = str(feat.get("uri") or "").strip().lower()
            key, val = _feature_first(feat)
            if uri == "/price":
                price_eur = _feature_number(key, val, positive_only=True)
            elif uri == "/condo_fees":
                condo_fees_monthly = (
                    parse_monthly_condo_fees({"value": key, "formattedValue": val})
                    if (key is not None and val is not None)
                    else parse_monthly_condo_fees(val if val is not None else key)
                )
            elif uri == "/size":
                sqm = _feature_number(key, val, positive_only=True)
            elif uri == "/room":
                rooms = _feature_int(key, val)
            elif uri == "/bathrooms":
                bathrooms = _feature_int(key, val)
            elif uri == "/floor":
                floor_raw = val or key
                floor_num, floor_top = parse_floor_info(val or key)
                if floor_top:
                    is_top_floor = True
            elif uri == "/energy_class":
                ape_class = normalize_energy_class(val or key)
            elif uri == "/building_condition":
                condition = (val or key or "").strip() or None
            elif uri == "/heating":
                heating_type = (val or key or "").strip() or None
            elif uri == "/elevator":
                has_elevator = _feature_bool(feat)
            elif uri == "/balcony":
                if val and "terrazz" in val.lower():
                    val_folded = fold_italian(val)
                    stripped_raw, neg_count = _TERRACE_NEG_RE.subn("", val_folded)
                    terrace_neg = neg_count > 0
                    stripped = stripped_raw.strip(" ,;-/")
                    if stripped:
                        balc_flag = parse_bool_flag(stripped)
                        has_balcony = balc_flag if balc_flag is not None else _feature_bool(feat)
                    else:
                        has_balcony = _feature_bool(feat)
                    if terrace_neg or has_balcony is False:
                        if has_terrace is None:
                            has_terrace = False
                    else:
                        has_terrace = True
                else:
                    has_balcony = _feature_bool(feat)
            elif uri == "/terrace":
                has_terrace = _feature_bool(feat)
            elif uri == "/garden":
                has_garden = _feature_bool(feat)
            elif uri == "/parking":
                has_parking = _feature_bool(feat)
                if val:
                    extra_features["parking_detail"] = val
            elif uri == "/air_conditioning":
                has_ac = _feature_bool(feat)
            elif uri == "/furnished":
                is_furnished = _feature_bool(feat)
            elif uri == "/last_floor":
                last_f = _feature_bool(feat)
                if last_f is True:
                    is_top_floor = True
                extra_features["last_floor"] = last_f
            elif uri == "/multi_level":
                extra_features["multi_level"] = _feature_bool(feat)
            elif uri == "/reception":
                extra_features["reception"] = _feature_bool(feat)
            elif uri == "/is_rental":
                extra_features["is_rental"] = _feature_bool(feat)
            elif uri == "/nosalesman":
                extra_features["nosalesman"] = _feature_bool(feat)

    raw_payload = dict(ad)
    raw_payload["parsed_features"] = extra_features

    return Listing(
        portal="subito",
        portal_listing_id=urn,
        url=url,
        contract_type=contract_type,
        property_type=property_type,
        status="active",
        title=title,
        description=description,
        price_eur=price_eur,
        condo_fees_monthly=condo_fees_monthly,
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
        istat_code=istat_code,
        quartiere=quartiere,
        address_raw=address_raw,
        lat=lat,
        lon=lon,
        coord_precision=coord_precision,
        is_private_seller=is_private_seller,
        agency_name=agency_name,
        portal_published_at=str(published_at) if published_at else None,
        photos=photos,
        raw_payload=raw_payload,
    )


def _parse_subito_item(ad: dict[str, Any], *, default_url: str | None = None) -> Listing | None:
    if "subject" in ad or "features" in ad:
        parsed = parse_subito_ad(ad)
    else:
        item = ad if (not default_url or ad.get("url")) else {**ad, "url": default_url}
        parsed = ApifyActorClient.normalize_item(item, "subito")
    if parsed is not None and not parsed.url and default_url:
        parsed = parsed.model_copy(update={"url": default_url})
    return parsed


def parse_subito_json(payload: Any, *, default_url: str | None = None) -> list[Listing]:
    """Parse a Subito Hades JSON response (or Apify/generic list/dict) into Listings."""
    if isinstance(payload, dict):
        ads = payload.get("ads")
        if isinstance(ads, list):
            return [
                parsed
                for ad in ads
                if isinstance(ad, dict)
                and (parsed := _parse_subito_item(ad, default_url=default_url)) is not None
            ]
        parsed = _parse_subito_item(payload, default_url=default_url)
        return [parsed] if parsed is not None else []
    if isinstance(payload, list):
        return [
            parsed
            for ad in payload
            if isinstance(ad, dict)
            and (parsed := _parse_subito_item(ad, default_url=default_url)) is not None
        ]
    return []


class SubitoAdapter:
    """Live Subito.it Hades JSON API adapter (zero API keys, honest User-Agent)."""

    portal_name = "subito"

    def __init__(self, http_client: HttpClient) -> None:
        self.http_client = http_client

    def build_search_url(self, query: SearchQuery) -> str:
        return build_subito_search_url(query)

    async def list_provinces(self) -> list[dict[str, Any]]:
        """Fetch Lombardia provinces (`ci=1..12`) from Hades `/v1/geo/regions/4/cities`."""
        data = await self.http_client.get_json(
            f"{HADES_BASE_URL}/geo/regions/{LOMBARDIA_REGION_ID}/cities",
            cache_provider="subito",
            cache_operation="geo_cities",
            cache_ttl_seconds=GEO_CACHE_TTL_S,
        )
        if isinstance(data, dict) and isinstance(data.get("cities"), list):
            return [c for c in data["cities"] if isinstance(c, dict)]
        if isinstance(data, list):
            return [c for c in data if isinstance(c, dict)]
        return []

    async def list_towns(self, ci: int) -> list[dict[str, Any]]:
        """Fetch Lombardia municipalities for province `ci` from Hades `/towns`."""
        data = await self.http_client.get_json(
            f"{HADES_BASE_URL}/geo/regions/{LOMBARDIA_REGION_ID}/cities/{ci}/towns",
            cache_provider="subito",
            cache_operation="geo_towns",
            cache_ttl_seconds=GEO_CACHE_TTL_S,
        )
        if isinstance(data, dict) and isinstance(data.get("towns"), list):
            return [t for t in data["towns"] if isinstance(t, dict)]
        if isinstance(data, list):
            return [t for t in data if isinstance(t, dict)]
        return []

    async def list_zones(self, ci: int = 8, istat_code: str = "015146") -> list[dict[str, Any]]:
        """Fetch municipality sub-zones (e.g. 18 Milano zones) from Hades `/zones`."""
        data = await self.http_client.get_json(
            f"{HADES_BASE_URL}/geo/regions/{LOMBARDIA_REGION_ID}/cities/{ci}/towns/{istat_code}/zones",
            cache_provider="subito",
            cache_operation="geo_zones",
            cache_ttl_seconds=GEO_CACHE_TTL_S,
        )
        if isinstance(data, dict) and isinstance(data.get("zones"), list):
            return [z for z in data["zones"] if isinstance(z, dict)]
        if isinstance(data, list):
            return [z for z in data if isinstance(z, dict)]
        return []

    async def resolve_location(
        self,
        *,
        provincia: str | None = None,
        comune: str | None = None,
        zone: str | None = None,
    ) -> dict[str, Any]:
        """Resolve province ci, municipality ISTAT code (`to`), and zone key (`z`)."""
        prov_info = resolve_province(provincia) if provincia else None
        fallback_istat: str | None = None
        if comune:
            found = lookup_lombardia_comune(
                comune, provincia=prov_info.sigla if prov_info is not None else None
            )
            if found is None and prov_info is None:
                found = lookup_lombardia_comune(comune)
            if found is not None:
                if prov_info is None:
                    prov_info = PROVINCES[found[0]]
                if prov_info.sigla == found[0]:
                    fallback_istat = found[1]
            if prov_info is None:
                prov_info = resolve_province(comune)
        ci = prov_info.subito_ci if prov_info is not None else None
        istat_code: str | None = None
        town_match: dict[str, Any] | None = None

        if comune and ci is not None:
            try:
                towns = await self.list_towns(ci)
            except RedactedHttpError:
                towns = []
            target = fold_italian(comune)
            for t in towns:
                val = fold_italian(str(t.get("value") or ""))
                if val == target:
                    town_match = t
                    break
            if town_match is None:
                for t in towns:
                    val = fold_italian(str(t.get("value") or ""))
                    if target and target in val:
                        town_match = t
                        break
            if town_match is not None:
                istat_code = str(town_match.get("istat") or town_match.get("key") or "") or None
            elif fallback_istat:
                istat_code = fallback_istat
        elif comune and fold_italian(comune) == "milano":
            ci = PROVINCES["MI"].subito_ci
            istat_code = "015146"

        zone_key: str | None = None
        if zone:
            if _is_milano_municipality(istat_code, ci, comune):
                zone_key = _resolve_milano_zone_key(zone)
            elif "-" in zone:
                zone_key = zone.strip()

        return {
            "region_id": LOMBARDIA_REGION_ID,
            "ci": ci,
            "provincia": prov_info.sigla if prov_info else None,
            "istat_code": istat_code,
            "town": town_match,
            "zone_key": zone_key,
            "zone_label": MILANO_SUBITO_ZONES.get(zone_key) if zone_key else None,
        }

    def _build_hades_params(
        self,
        query: SearchQuery,
        *,
        ci: int | None,
        istat_code: str | None,
        zone_key: str | None,
        lim: int,
        start: int,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "r": LOMBARDIA_REGION_ID,
            "c": PROPERTY_TYPE_TO_SUBITO_CAT.get(query.property_type, "7"),
            "t": "s" if query.contract_type == "sale" else "u",
            "sort": SORT_TO_SUBITO.get(query.sort, "datedesc"),
            "lim": min(max(lim, 1), SUBITO_OVERFETCH_PAGE_SIZE),
            "start": max(start, 0),
        }
        if ci is not None:
            params["ci"] = str(ci)
        if istat_code:
            params["to"] = istat_code
        if zone_key:
            params["z"] = zone_key
        if query.min_price is not None:
            params["ps"] = query.min_price
        if query.max_price is not None:
            params["pe"] = query.max_price
        if query.min_sqm is not None:
            params["szs"] = query.min_sqm
        if query.max_sqm is not None:
            params["sze"] = query.max_sqm
        if query.min_rooms is not None:
            params["rs"] = query.min_rooms
        if query.max_rooms is not None:
            params["re"] = query.max_rooms
        if query.seller_type == "private":
            params["advt"] = "0"
        elif query.seller_type == "agency":
            params["advt"] = "1"
        if query.keywords:
            params["q"] = query.keywords
        return params

    async def _resolve_query_geo(self, query: SearchQuery) -> tuple[int | None, str | None, str | None]:
        prov_info = resolve_province(query.provincia) if query.provincia else None
        istat_code = query.istat_code.strip() if query.istat_code else None
        if prov_info is None and istat_code and len(istat_code) >= 3:
            sigla = ISTAT_PROV_PREFIX_TO_SIGLA.get(istat_code[:3])
            if sigla:
                prov_info = PROVINCES[sigla]
        if prov_info is None and query.comune:
            found = lookup_lombardia_comune(query.comune)
            prov_info = PROVINCES[found[0]] if found is not None else resolve_province(query.comune)
        ci = prov_info.subito_ci if prov_info is not None else None

        if istat_code is None and query.comune:
            if fold_italian(query.comune) == "milano":
                ci = PROVINCES["MI"].subito_ci
                istat_code = "015146"
            elif ci is not None:
                resolved = await self.resolve_location(
                    provincia=prov_info.sigla if prov_info else None,
                    comune=query.comune,
                )
                ci = resolved["ci"] if resolved["ci"] is not None else ci
                istat_code = resolved["istat_code"]

        zone_key: str | None = None
        if query.zone:
            if _is_milano_municipality(istat_code, ci, query.comune):
                zone_key = _resolve_milano_zone_key(query.zone)
            elif "-" in query.zone:
                zone_key = query.zone.strip()

        return ci, istat_code, zone_key

    async def get_listing_by_urn(self, urn: str) -> Listing | None:
        """Fetch a single Subito listing via `GET /v1/search/items?urn=...`."""
        data = await self.http_client.get_json(
            f"{HADES_BASE_URL}/search/items",
            params={"urn": urn.strip()},
        )
        listings = parse_subito_json(data)
        return listings[0] if listings else None

    async def check_new_listings(self, query: SearchQuery, last_urn: str) -> dict[str, Any]:
        """Delta check via `GET /v1/search/items/check?...&last={urn}`."""
        ci, istat_code, zone_key = await self._resolve_query_geo(query)
        params = self._build_hades_params(
            query,
            ci=ci,
            istat_code=istat_code,
            zone_key=zone_key,
            lim=1,
            start=0,
        )
        params.pop("lim", None)
        params.pop("start", None)
        params["last"] = last_urn.strip()
        data = await self.http_client.get_json(
            f"{HADES_BASE_URL}/search/items/check",
            params=params,
        )
        if isinstance(data, dict):
            return {
                "newads": bool(data.get("newads", False)),
                "count": int(data.get("count", 0) or 0),
            }
        return {"newads": False, "count": 0}

    async def search(self, query: SearchQuery) -> PortalSearchOutput:
        """Search Subito Hades API with bounded over-fetch and honest deep-link fallback."""
        search_url = self.build_search_url(query)
        ci, istat_code, zone_key = await self._resolve_query_geo(query)
        post_filtered = has_post_filters(query)
        max_pages = SUBITO_MAX_OVERFETCH_PAGES if post_filtered else 1
        page_size = SUBITO_OVERFETCH_PAGE_SIZE if post_filtered else min(max(query.limit, 1), 100)

        fetched_count = 0
        total_available: int | None = None
        all_matched: list[Listing] = []
        warnings: list[str] = []

        try:
            for page_idx in range(max_pages):
                start = query.offset + page_idx * page_size
                params = self._build_hades_params(
                    query,
                    ci=ci,
                    istat_code=istat_code,
                    zone_key=zone_key,
                    lim=page_size,
                    start=start,
                )
                data = await self.http_client.get_json(
                    f"{HADES_BASE_URL}/search/items",
                    params=params,
                )
                if not isinstance(data, dict):
                    raise RedactedHttpError(
                        "Unexpected Subito Hades payload shape",
                        url=f"{HADES_BASE_URL}/search/items",
                    )
                if total_available is None and data.get("count_all") is not None:
                    total_available = parse_italian_int(data.get("count_all"))

                raw_ads = data.get("ads")
                if not isinstance(raw_ads, list) or not raw_ads:
                    break

                fetched_count += len(raw_ads)
                parsed_page = [
                    parsed
                    for ad in raw_ads
                    if isinstance(ad, dict) and (parsed := parse_subito_ad(ad)) is not None
                ]
                if post_filtered:
                    all_matched.extend(apply_post_filters(parsed_page, query))
                else:
                    all_matched.extend(parsed_page)

                if len(all_matched) >= query.limit:
                    break
                if len(raw_ads) < page_size:
                    break
                if total_available is not None and (start + len(raw_ads)) >= total_available:
                    break
        except RedactedHttpError as exc:
            status_label = f"HTTP {exc.status_code}" if exc.status_code else "network error"
            return PortalSearchOutput(
                portal=self.portal_name,
                listings=[],
                status=PortalStatus(
                    portal=self.portal_name,
                    status="deep_link_only",
                    backend="direct",
                    reason=(
                        f"Subito Hades API unavailable ({status_label}) — "
                        "degraded cleanly to canonical deep-link"
                    ),
                    search_url=search_url,
                    how_to_enable=(
                        "Retry later or open search_url in your browser and import via import_listings."
                    ),
                    fetched_count=0,
                    total_available=None,
                ),
                fetched_count=0,
                matched_count=0,
                warnings=[f"Subito degraded to deep_link_only: {status_label}"],
            )

        matched_count = len(all_matched)
        returned = all_matched[: query.limit]
        if post_filtered and fetched_count > matched_count:
            warnings.append(
                f"Subito client-side post-filtering matched {matched_count} of {fetched_count} fetched ads "
                f"(bounded to {SUBITO_MAX_OVERFETCH_PAGES} pages of {SUBITO_OVERFETCH_PAGE_SIZE})."
            )

        return PortalSearchOutput(
            portal=self.portal_name,
            listings=returned,
            status=PortalStatus(
                portal=self.portal_name,
                status="live",
                backend="subito_hades_direct",
                search_url=search_url,
                fetched_count=fetched_count,
                total_available=total_available,
            ),
            fetched_count=fetched_count,
            matched_count=matched_count,
            warnings=warnings,
        )
