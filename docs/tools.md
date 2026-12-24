# `case-lombardia-mcp` — Tool Contract Reference

Complete parameter, enum, return-schema, and error contract reference for all **18 MCP tools** exposed by `case-lombardia-mcp`.

## Shared Types & Conventions

- **`ContractType`**: `"sale" | "rent"`
- **`SearchPropertyType`**: `"apartment" | "villa" | "loft" | "room" | "garage" | "commercial" | "land" | "all"`
- **`PortalName`**: `"subito" | "immobiliare" | "idealista" | "casa" | "manual"`
- **`CommuteMode`**: `"drive" | "bike" | "walk"` — `"transit"` is strictly rejected everywhere with a `ToolError` pointing to `tpl-lombardia-mcp`.
- **`ShortlistStatus`**: `"shortlisted" | "contacted" | "visited" | "offer_made" | "rejected" | "archived"`
- **`HazardRiskTier`**: `"low" | "moderate" | "high" | "very_high" | "unknown"`
- **Lombardia Coordinate Guard**: Latitude/longitude inputs are validated against Lombardia bounds `(44.5..46.8, 8.3..11.6)` by default, or extended border bounds `(43.5..47.5, 7.0..13.0)` when `allow_border_override=True`. Invalid or out-of-bounds coordinates raise a clean `ToolError`.
- **Numeric Parameter Validation**: All integer (`NonBoolInt`) and floating-point (`NonBoolFloat`) MCP parameters reject JSON/Python booleans; all floating-point parameters additionally enforce finiteness (`NaN`, `+Inf`, `-Inf`, including JSON strings `"nan"`, `"inf"`, `"-inf"`) globally across all 18 tools with a clean `ToolError`.
- **Error Contract**: All anticipated validation, domain, security, coordinate, HTTP, type, and SQLite integrity errors are converted into clean, secret-redacted MCP `ToolError` responses (never leaking API keys, credentials, or raw database tracebacks).

---

## 1. `search_listings`

Search Lombardia real-estate listings across Subito, Immobiliare, Idealista, and Casa, optionally auto-ingesting into SQLite with cross-portal deduplication and Italian red-flag NLP.

### Parameters

| Parameter | Type / Allowed Values | Default | Description |
|---|---|---|---|
| `contract_type` | `ContractType` (`"sale" \| "rent"`) | `"sale"` | Listing contract type. |
| `property_type` | `SearchPropertyType` | `"apartment"` | Property category filter. |
| `provincia` | `str \| None` | `None` | Lombardia province sigla, name, or ISTAT code (`BG, BS, CO, CR, LC, LO, MB, MI, MN, PV, SO, VA`). |
| `comune` | `str \| None` | `None` | Municipality name (accent-insensitive). |
| `istat_code` | `str \| None` | `None` | 6-digit municipality ISTAT code. |
| `zone` | `str \| None` | `None` | Neighborhood / Milano zone name. |
| `keywords` | `str \| None` | `None` | Free-text keyword filter. |
| `min_price` | `int \| None` | `None` | Minimum asking price (EUR). |
| `max_price` | `int \| None` | `None` | Maximum asking price (EUR). |
| `min_sqm` | `int \| None` | `None` | Minimum floor area (m²). |
| `max_sqm` | `int \| None` | `None` | Maximum floor area (m²). |
| `min_rooms` | `int \| None` | `None` | Minimum room count (Italian *locali*). |
| `max_rooms` | `int \| None` | `None` | Maximum room count. |
| `min_bathrooms` | `int \| None` | `None` | Minimum bathroom count. |
| `energy_class` | `str \| None` | `None` | Minimum APE energy class (`A4..G`). |
| `is_furnished` | `bool \| None` | `None` | Furnished filter. |
| `seller_type` | `"all" \| "private" \| "agency"` | `"all"` | Seller type filter. |
| `lat` | `float \| None` | `None` | Center latitude for radius search (must be paired with `lon` and fall within Lombardia bounds `(44.5..46.8, 8.3..11.6)`). |
| `lon` | `float \| None` | `None` | Center longitude for radius search (must be paired with `lat` and fall within Lombardia bounds). |
| `radius_m` | `int \| None` | `None` | Radius in meters around `(lat, lon)` (finite positive integer `> 0`, non-bool when provided). |
| `portals` | `list[str] \| None` | `None` | Subset of portals to query (`None` or `[]` defaults to all 4 portals: `["subito", "immobiliare", "idealista", "casa"]`). |
| `sort` | `"date_desc" \| "price_asc" \| "price_desc" \| "relevance"` | `"date_desc"` | Result ordering. |
| `limit` | `int` (`1..500`) | `30` | Maximum listings per portal. |
| `offset` | `int` (`>= 0`) | `0` | Pagination offset. |
| `ingest` | `bool` | `True` | Persist listings into SQLite, deduplicate into clusters, and hydrate returned `listings` with DB `listing_id`/`cluster_id`/normalized fields. |

### Return Fields (`PortalSearchResult`)
- `query`: Echo of normalized `SearchQuery`.
- `listings`: List of `Listing` objects (hydrated from DB rows when `ingest=True` so `listing_id`, `cluster_id`, `ape_class`, and `floor_num` match `clusters[*].listings`).
- `portal_status`: Map of `portal -> PortalStatus` (`portal`, `status`, `backend`, `reason`, `search_url`, `how_to_enable`, `fetched_count`, `total_available`).
- `clusters`: List of deduplicated `PropertyCluster` objects (populated when `ingest=True`).
- `warnings`: List of non-fatal warnings.

### Errors
- `ToolError` if `limit < 1` or `limit > 500`, `offset < 0`, only one of `lat`/`lon` is provided, `(lat, lon)` is non-finite/swapped/outside Lombardia bounds, `radius_m <= 0` or non-finite/bool, or invalid enum/query parameters.

---

## 2. `inspect_tracked_properties`

Inspect a live Subito URN (auto-ingested) or a tracked cluster/listing in SQLite, list tracked clusters, query price drops, multi-agency price spreads, possible duplicates, or mark a listing removed/expired.

### Parameters

| Parameter | Type / Allowed Values | Default | Description |
|---|---|---|---|
| `action` | `"inspect" \| "list_clusters" \| "price_drops" \| "price_spreads" \| "possible_duplicates" \| "mark_removed"` | `"inspect"` | Operation to run. |
| `subito_urn` | `str \| None` | `None` | Live Subito URN (`id:ad:<item_id>:list:<list_id>`) for `action="inspect"`. |
| `cluster_id` | `str \| None` | `None` | Cluster ID for `action="inspect"`. |
| `listing_id` | `int \| None` | `None` | Listing DB ID for `action="inspect"` or `"mark_removed"` (must be a non-bool integer when provided). |
| `portal` | `str \| None` | `None` | Portal name paired with `portal_listing_id` (enforced as a non-blank pair — both provided or both omitted — across both `action="inspect"` and `action="mark_removed"`). |
| `portal_listing_id` | `str \| None` | `None` | Portal-specific listing ID paired with `portal` (must be provided together with `portal` and non-blank across both `inspect` and `mark_removed`). |
| `comune` | `str \| None` | `None` | Municipality filter (accent-insensitive, blank whitespace ignored; honored across `list_clusters`, `price_drops`, `price_spreads`, `possible_duplicates`). |
| `provincia` | `str \| None` | `None` | Province filter (accepts 2-letter sigla, full name like `"Milano"` / `"Monza e della Brianza"`, or ISTAT code via `normalize_province_code()`; honored across all list/report sub-actions). |
| `contract_type` | `ContractType \| None` | `None` | Contract type filter (`"sale" \| "rent"`). |
| `min_price` | `float \| None` | `None` | Minimum price filter (EUR; finite non-bool `>= 0` when provided, must be `<= max_price`). |
| `max_price` | `float \| None` | `None` | Maximum price filter (EUR; finite non-bool `>= 0` when provided, must be `>= min_price`). |
| `min_spread_pct` | `float` | `0.0` | Minimum percentage spread for `action="price_spreads"` (must be finite, non-bool). |
| `removed_status` | `"removed" \| "expired"` | `"removed"` | Target status for `action="mark_removed"` (validated against `"removed"` or `"expired"`). |
| `limit` | `int` (`1..500`) | `50` | Maximum items to return (bounded at `500`). |

### Return Fields
- `action="inspect"` resolves identifiers with strict precedence: **`subito_urn > cluster_id > listing_id > portal+portal_listing_id`** (when all IDs are omitted, falls back to `list_clusters`):
  - `subito_urn`:
    - `found=True`: `action`, `mode="subito_urn"`, `found=True`, `listing_id`, `listing` (DB-hydrated), `cluster`, `snapshots`, `red_flags`.
    - `found=False`: `action`, `mode="subito_urn"`, `found=False`, `subito_urn`.
  - `cluster_id`:
    - `found=True`: `action`, `mode="cluster"`, `found=True`, `cluster`, `snapshots_by_listing`, `matches`, `shortlist`.
    - `found=False`: `action`, `mode="cluster"`, `found=False`, `cluster_id`.
  - `listing_id` / `portal+portal_listing_id`:
    - `found=True`: `action`, `mode="listing"`, `found=True`, `listing`, `snapshots`, `cluster`, `red_flags`.
    - `found=False`: `action`, `mode="listing"`, `found=False`, `listing_id`, `portal`, `portal_listing_id`.
  - All IDs omitted (default fallback): returns `{"action": "list_clusters", "count": ..., "clusters": [...]}` honoring optional filter parameters.
- `action="list_clusters"`: `action`, `count`, `clusters`.
- `action="price_drops"`: `action`, `count`, `price_drops` (filtered directly in SQL with deterministic `observed_at DESC, snapshot_id DESC` ordering).
- `action="price_spreads"`: `action`, `count`, `clusters` (paginates all active matching clusters with `active_listing_cnt > 0`, sorts globally by spread descending, and returns top `limit`).
- `action="possible_duplicates"`: `action`, `count`, `clusters` (paginates across all matching clusters without silent 150-row truncation).
- `action="mark_removed"`: `action`, `updated`, `status`, `listing_id`, `portal` (normalized lower-stripped when `(portal, portal_listing_id)` are provided, else `None`), `portal_listing_id` (stripped when provided, else `None`).

### Errors
- `ToolError` if `action` is unknown, `limit < 1` or `limit > 500`, `min_spread_pct` is non-finite (`NaN`/`Inf`) or boolean, `min_price` or `max_price` is negative/non-finite/boolean or `min_price > max_price`, `listing_id` is non-int/boolean, `removed_status` is not `"removed"` or `"expired"` on `mark_removed`, `subito_urn` or `cluster_id` is explicitly passed as blank whitespace, only one of `portal` / `portal_listing_id` is provided (or either is blank) on `inspect` or `mark_removed`, invalid Subito URN format, or missing identifier on `mark_removed`.

---

## 3. `import_listings`

Import listings offline from saved HTML/JSON/manual dicts, local files confined to `CASE_LOMBARDIA_IMPORT_DIR`, offline URL parser, or allowlisted Subito URN. Never fetches arbitrary URLs.

### Parameters

| Parameter | Type / Allowed Values | Default | Description |
|---|---|---|---|
| `source_type` | `"html" \| "json" \| "file" \| "manual" \| "url" \| "subito_urn"` | *(required)* | Input source mode. |
| `content` | `str \| dict \| list \| None` | `None` | Raw HTML/JSON string, manual dict/list, or Subito URN. |
| `file_path` | `str \| None` | `None` | File path inside `CASE_LOMBARDIA_IMPORT_DIR` (`.html`, `.htm`, `.json`, `<= 15 MiB`, no symlinks). |
| `url` | `str \| None` | `None` | Portal URL (offline parsing only when `source_type="url"`; optional metadata / fallback default for `html`/`json`/`file`/`manual` when absent in `content`; URN when `source_type="subito_urn"`). |
| `portal` | `PortalName \| None` | `None` | Explicit portal hint (`"subito" \| "immobiliare" \| "idealista" \| "casa" \| "manual"`), also applied as fallback default into `source_type="manual"` item dicts when absent in `content`. |
| `ingest` | `bool` | `True` | Ingest and deduplicate into SQLite, returning DB-hydrated `listings`. When `ingest=False`, listings are still scanned for Italian red flags so `red_flags_summary` is populated for both `ingest=True` and `ingest=False`. |

### Return Fields
- `source_type="url"`: `source_type`, `imported_count` (`0`), `parsed_url`, `listings` (`[]`), `clusters` (`[]`), `note` (no `red_flags_summary`).
- All other `source_type` values (`"html"`, `"json"`, `"file"`, `"manual"`, `"subito_urn"`): `source_type`, `imported_count`, `parsed_url`, `listings` (DB-hydrated when `ingest=True`), `clusters`, `red_flags_summary` (cluster-level when `ingest=True`; listing-level with `cluster_id: None`, `portal`, `portal_listing_id` when `ingest=False`).

### Errors
- `ToolError` (`ImportSecurityError` / `ImportParseError`) on disallowed hosts/URLs, missing `CASE_LOMBARDIA_IMPORT_DIR`, path traversal, symlink escape, oversize file (`> 15 MiB`), invalid extension, or unparseable content.

---

## 4. `resolve_portal_location`

Resolve Lombardia provinces, Subito municipality/ISTAT IDs and Milano zones, Immobiliare geography autocomplete matches, and canonical pre-filtered search URLs for all 4 portals.

### Parameters

| Parameter | Type / Allowed Values | Default | Description |
|---|---|---|---|
| `provincia` | `str \| None` | `None` | Lombardia province sigla, name, or ISTAT code. |
| `comune` | `str \| None` | `None` | Municipality name. |
| `zone` | `str \| None` | `None` | Neighborhood / Milano zone name. |
| `contract_type` | `ContractType` | `"sale"` | Contract type for generated search URLs. |
| `property_type` | `SearchPropertyType` | `"apartment"` | Property type for generated search URLs. |

### Return Fields
- `provincia`, `comune`, `zone`, `subito`, `immobiliare_matches`, `milano_zones`, `all_provinces`, `search_urls` (`subito`, `immobiliare`, `idealista`, `casa`).

### Errors
- `ToolError` on invalid `contract_type` or `property_type` enum values, or unexpected redacted transport/validation errors. (Upstream Subito/Immobiliare lookup failures degrade gracefully into `subito["error"]` or empty `immobiliare_matches` while still returning canonical `search_urls`.)

---

## 5. `catasto_lookup_parcel`

Look up official Italian cadastral parcel identity via Agenzia delle Entrate INSPIRE WMS 1.3.0 (`EPSG:6706`) enriched with Regione Lombardia `CatastoRL` vector geometry, area, quality, and `GetMap` PNG URL.

### Parameters

| Parameter | Type / Allowed Values | Default | Description |
|---|---|---|---|
| `lat` | `float` | *(required)* | WGS84 latitude in Lombardia. |
| `lon` | `float` | *(required)* | WGS84 longitude in Lombardia. |
| `provincia` | `str \| None` | `None` | Optional province hint (used to select RL Layer 17 for `PV`/`SO`). |
| `allow_border_override` | `bool` | `False` | Allow extended border bounding box. |

### Return Fields (`CadastreInfo`)
- `lat`, `lon`, `codice_belfiore`, `sezione`, `foglio`, `particella`, `national_cadastral_ref`, `inspire_local_id`, `zoning_only`, `offset_retry_used`, `provincia`, `comune`, `desc_qualita`, `parcel_area_sqm`, `parcel_perimeter_m`, `parcel_geometry_geojson`, `geometry_updated_at`, `geometry_stale_or_split`, `rl_layer_used`, `getmap_url`, `degraded_features`, `attributions`.

### Errors
- `ToolError` on invalid or out-of-Lombardia coordinates.

---

## 6. `omi_get_valuation`

Retrieve Lombardia OMI 2026/1 EUR/m² sale & rent valuation bands, zone polygon match (with automatic `MB -> MI` OMI province mapping and Milano CKAN / AdE `geopoi_omi` fallbacks), and `fair_price_ratio`.

### Parameters

| Parameter | Type / Allowed Values | Default | Description |
|---|---|---|---|
| `lat` | `float \| None` | `None` | WGS84 latitude for OMI zone point-in-polygon matching. |
| `lon` | `float \| None` | `None` | WGS84 longitude for OMI zone point-in-polygon matching. |
| `comune` | `str \| None` | `None` | Municipality name (used when querying without coordinates). |
| `codice_catastale` | `str \| None` | `None` | Belfiore cadastral code (e.g. `"F205"`). |
| `provincia` | `str \| None` | `None` | Lombardia province (`"MB"` automatically maps to OMI `"MI"`). |
| `zona` | `str \| None` | `None` | Specific OMI zone code (e.g. `"B12"`). |
| `contract_type` | `ContractType` (`"sale" \| "rent"`) | `"sale"` | Selects OMI sale bands (`compr_min`/`compr_max`) vs rental bands (`loc_min`/`loc_max`) for `fair_price_ratio` and `fairness_verdict`. |
| `destinazione` | `str` | `"Residenziale"` | OMI sector filter: canonical sectors `Residenziale`, `Commerciale`, `Terziaria`, `Produttiva` plus Italian aliases (e.g. `"Terziario"` -> `"Terziaria"`, `"Produttivo"` -> `"Produttiva"`). Unknown values raise `ToolError`. |
| `tipologia` | `str \| None` | `None` | OMI typology filter (e.g. `"Abitazioni civili"`). |
| `asking_price_eur` | `float \| None` | `None` | Asking total sale price (EUR) or monthly rent (EUR/month); must be a finite positive non-bool number when provided. |
| `sqm` | `float \| None` | `None` | Commercial surface area (m²); must be a finite positive non-bool number when provided. |
| `semestre` | `str \| None` | `None` | Specific OMI semester (`YYYY1` or `YYYY2`; slash/dash formats like `"2026/1"` or `"2026-1"` are normalized to `"20261"`). Malformed or out-of-range semesters raise `ToolError`. Defaults to latest available. |
| `allow_border_override` | `bool` | `False` | Allow extended border bounding box. |

### Return Fields (`OmiValuation`)
- `semestre`, `contract_type`, `codice_catastale`, `codice_istat`, `comune`, `provincia`, `prov_omi`, `zona`, `fascia`, `descrizione_zona`, `link_zona`, `match_method`, `bands` (`list[OmiBand]`), `asking_price_eur`, `sqm`, `asking_price_per_sqm`, `omi_mid_eur_sqm`, `fair_price_ratio`, `fairness_verdict`, `degraded_features`, `attributions`.

### Errors
- `ToolError` on providing only one of `lat`/`lon`, invalid or out-of-Lombardia `(lat, lon)`, missing location identifiers, invalid `contract_type`, invalid `codice_catastale` format, invalid `semestre` format/year, unknown `destinazione`, or non-finite/`<= 0`/boolean `asking_price_eur` or `sqm`. (An unrecognized or non-Lombardia `provincia` does not raise; it is normalized to uppercase with `prov_omi=None`.)

---

## 7. `hazard_assessment`

Run Lombardia hydrogeological (ISPRA IdroGEO v3.3.1 + Regione Lombardia `attestato_territorio_master` PGRA/PAI/IFFI/geological feasibility class + ISPRA WMS fallback) and seismic (DPC May 2025 seed + RL `peric_sismica` point `ag`) hazard audit.

### Parameters

| Parameter | Type / Allowed Values | Default | Description |
|---|---|---|---|
| `lat` | `float` | *(required)* | WGS84 latitude in Lombardia. |
| `lon` | `float` | *(required)* | WGS84 longitude in Lombardia. |
| `scope` | `"all" \| "hydro" \| "seismic"` | `"all"` | Which hazard branches to run. |
| `radius_meter` | `int` | `50` | Buffer radius in meters for point hydro queries (silently clamped to `[30, 500]` m). |
| `cod_istat` | `str \| None` | `None` | Optional 6-digit ISTAT code. |
| `comune` | `str \| None` | `None` | Optional municipality name. |
| `provincia` | `str \| None` | `None` | Optional province sigla. |
| `allow_border_override` | `bool` | `False` | Allow extended border bounding box. |

### Return Fields (`HazardAssessment`)
- `scope`, `lat`, `lon`, `hydro` (`HydroHazard`, including `risk_tier` and `municipality_stats`), `seismic` (`SeismicHazard`, including `zona_sismica`, `ag_max_comune`, `ag_point`), `overall_risk_tier`, `degraded_features`, `attributions`.

### Errors
- `ToolError` on invalid or out-of-Lombardia coordinates, or invalid `scope`.

---

## 8. `maps_geocode`

Forward or reverse geocode an address or coordinate pair in Lombardia (Google Maps Geocoding when `GOOGLE_MAPS_API_KEY` is configured, falling back automatically to Nominatim).

### Parameters

| Parameter | Type / Allowed Values | Default | Description |
|---|---|---|---|
| `query` | `str \| None` | `None` | Free-text address for forward geocoding. Blank/whitespace `query` falls through to reverse geocoding if `(lat, lon)` are provided. |
| `lat` | `float \| None` | `None` | Latitude for reverse geocoding. |
| `lon` | `float \| None` | `None` | Longitude for reverse geocoding. |
| `structured` | `dict[str, str] \| None` | `None` | Structured Nominatim fields (`street`, `city`, `county`, `postalcode`, `state`, `country`). Always routes to Nominatim (even when `GOOGLE_MAPS_API_KEY` is configured). Empty `{}` falls through to reverse geocoding when `(lat, lon)` are provided. |
| `limit` | `int` (`1..50`, non-bool) | `3` | Maximum forward geocode candidates (`1..50`; Nominatim caps per-request candidates at `10`; booleans and fractional floats rejected). |
| `allow_border_override` | `bool` | `False` | Allow extended border bounding box `(43.5..47.5, 7.0..13.0)` for both coordinate validation and the Nominatim forward-geocode search `viewbox`. |

### Return Fields
- `mode` (`"forward" | "reverse"`), `count`, `results` (`list[GeoPoint]`).

### Errors
- `ToolError` if `limit < 1`, `limit > 50`, or `limit` is a boolean/non-integer, if `lat`/`lon` are non-finite/booleans or fall outside Lombardia, if neither forward input nor `(lat, lon)` is provided, or if `structured` contains no recognized Nominatim keys.

---

## 9. `maps_neighborhood_audit`

Audit nearby amenities, road/rail/industrial noise sources, static 5-airport corridors (`LIN`, `MXP`, `BGY`, `VBS`, `LIMB`), and deterministic 0–100 `quietness_score` and `walkability_score`.

### Parameters

| Parameter | Type / Allowed Values | Default | Description |
|---|---|---|---|
| `lat` | `float` | *(required)* | WGS84 latitude in Lombardia. |
| `lon` | `float` | *(required)* | WGS84 longitude in Lombardia. |
| `radius_m` | `int` | `700` | Audit search radius in meters (silently clamped to `[150, 1500]` m for both Overpass and Google Places). |
| `include_ratings` | `bool` | `False` | When `GOOGLE_MAPS_API_KEY` is configured, fetches Google Places ratings and populates `rated_places` (top 20 nearest rated venues). |
| `allow_border_override` | `bool` | `False` | Allow extended border bounding box. |

### Return Fields (`NeighborhoodAudit`)
- `lat`, `lon`, `radius_m`, `provider`, `quietness_score`, `walkability_score`, `amenity_counts`, `nearest_amenities_m`, `nuisance_counts`, `nearest_nuisances_m`, `quietness_penalties`, `airport_exposure`, `rated_places`, `degraded_features`, `attributions`.

### Errors
- `ToolError` on invalid or out-of-Lombardia coordinates.

---

## 10. `maps_commute_matrix`

Compute multi-POI travel times and distances for private road/path modes (`drive`, `bike`, `walk` ONLY) using Google Routes v2 (when configured) → Valhalla FOSSGIS → FOSSGIS OSRM.

### Parameters

| Parameter | Type / Allowed Values | Default | Description |
|---|---|---|---|
| `origin_lat` | `float` | *(required)* | Origin latitude in Lombardia. |
| `origin_lon` | `float` | *(required)* | Origin longitude in Lombardia. |
| `destinations` | `list[dict[str, Any]]` | *(required)* | List of destination dicts, each with non-empty string `name`, finite numeric `lat`/`lon` within Lombardia (or extended border bounds when `allow_border_override=True`), and optional finite positive `max_min` / `weight`. |
| `mode` | `str` (runtime-validated case-insensitively to `CommuteMode`: `"drive" \| "bike" \| "walk"`) | `"drive"` | Travel mode. Rejects `"transit"` and transit aliases (`public_transit`, `public_transport`, `tpl`, `train`, `bus`, `metro`, `subway`, `tram`, `rail`) with a `ToolError` pointing to `tpl-lombardia-mcp`. |
| `departure_time` | `str \| None` | `None` | Optional RFC-3339 future timestamp for traffic-aware Google Routes `drive`. |
| `allow_border_override` | `bool` | `False` | Allow extended border bounding box. |

### Return Fields (`CommuteMatrixResult`)
- `origin_lat`, `origin_lon`, `mode`, `departure_time`, `provider`, `legs` (`list[CommuteLeg]`), `degraded_features`, `attributions`.

### Errors
- `ToolError` if `mode` is `"transit"`, a transit alias, or an unsupported mode, if any destination lacks a non-empty string `name`, valid finite non-bool `lat`/`lon` within bounds, or has non-positive/non-finite/bool `max_min` or `weight`, or if coordinates fall outside Lombardia.

---

## 11. `maps_environment_check`

Check Air Quality (Google AQ → Open-Meteo CAMS + Po Valley winter inversion note), Solar irradiance/rooftop, Elevation DEM, Street View metadata (or deep-link without Google key), and Regione Lombardia `PRIM` Radon priority class.

### Parameters

| Parameter | Type / Allowed Values | Default | Description |
|---|---|---|---|
| `lat` | `float` | *(required)* | WGS84 latitude in Lombardia. |
| `lon` | `float` | *(required)* | WGS84 longitude in Lombardia. |
| `include_radon` | `bool` | `True` | Include Regione Lombardia PRIM radon lookup. |
| `allow_border_override` | `bool` | `False` | Allow extended border bounding box. |

### Return Fields (`EnvironmentCheck`)
- `lat`, `lon`, `provider_summary`, `air_quality`, `po_valley_caveat`, `solar`, `elevation_m`, `street_view`, `radon`, `degraded_features`, `attributions`.

### Errors
- `ToolError` on invalid or out-of-Lombardia coordinates.

---

## 12. `pro_analyze_listing_risks`

Run deterministic clause-bounded Italian red-flag NLP (15 rules) and APE / EU EPBD 2024/1275 Zone E/F audit. When `cluster_id` is passed, aggregates deduplicated red flags across **all active listings** in the cluster (matching `property_full_dossier`).

### Parameters

| Parameter | Type / Allowed Values | Default | Description |
|---|---|---|---|
| `title` | `str` | `""` | Listing title (also scanned alongside cluster listings if `cluster_id` is provided). |
| `description` | `str` | `""` | Listing description (also scanned alongside cluster listings if `cluster_id` is provided). |
| `cluster_id` | `str \| None` | `None` | Optional tracked cluster ID to analyze across all active listings. |
| `ape_class` | `str \| None` | `None` | APE energy class (`A4..G`); falls back to cluster value when `cluster_id` is set. |
| `provincia` | `str \| None` | `None` | Province sigla (`SO` -> Zone F; others -> Zone E). |
| `sqm` | `float \| None` | `None` | Surface area (m²) for annual energy/retrofit cost estimation (finite positive non-bool `> 0` when provided). |
| `floor_num` | `float \| None` | `None` | Numeric floor (e.g. `0.0`, `3.0`, `-1.0`; finite non-bool when provided). |
| `has_elevator` | `bool \| None` | `None` | Elevator presence flag. |
| `heating_type` | `str \| None` | `None` | Heating type description. |
| `contract_type` | `ContractType \| None` | `None` | Optional `"sale"` or `"rent"` context forwarded to red-flag NLP so standalone rental text suppresses `OCCUPATO_A_REDDITO` (falls back to cluster/listing `contract_type` when `cluster_id` is provided). |

### Return Fields (`RiskAnalysisResult`)
- `red_flags` (`list[RedFlag]`), `critical_count`, `high_count`, `medium_count`, `info_count`, `total_penalty`, `ape_assessment` (`ApeAssessment`).

### Errors
- `ToolError` if `cluster_id` is blank whitespace or does not exist in SQLite, if `contract_type` is not `"sale"` or `"rent"`, if `sqm` is non-positive/non-finite/bool, or if `floor_num` is non-finite/bool.

---

## 13. `pro_calculate_tco_mortgage`

Compute Italian closing costs (Imposta di Registro 2%/9% on 115.5x/126x rendita vs IVA 4%/10%/22%, notary, agency, imposta sostitutiva), French amortization schedule (overflow-safe and exact at `base_tan_pct=0`), stress tests (`+50..+300 bps`, DTI/LTV), statutory IMU (including L. 160/2019 luxury `prima_casa` `A/1`, `A/8`, `A/9` capped at `0.6%` minus `€200/yr` detrazione), DPR 131/1986 rental imposta di registro (when `contract_type="rent"` and `cedolare_secca=False`: tenant 50% share of 2% annual rent, `€33.50` Year 1 minimum + recurring annual renewals in Years 2–10 included in 5/10-year TCO), 1/5/10-year TCO with exact per-year IRPEF interest rebates, and apples-to-apples buy-vs-rent breakeven (comparing owner-exclusive ongoing costs `maintenance + IMU` + mortgage interest net of IRPEF + upfront sunk costs + equity opportunity cost against bare rent).

### Parameters

| Parameter | Type / Allowed Values | Default | Description |
|---|---|---|---|
| `price_eur` | `float` | *(required)* | Asking purchase price or monthly rent (EUR, finite `> 0`). |
| `contract_type` | `ContractType` | `"sale"` | `"sale"` or `"rent"`. |
| `prima_casa` | `bool` | `True` | First-home tax relief eligibility (uses fixed default `1.06%` statutory IMU rate for second homes; for `is_luxury=True`, purchase reliefs do not apply and `prima_casa` IMU follows L. 160/2019 capped at `0.6%` minus `€200/yr` detrazione). |
| `seller_type` | `"private" \| "builder"` | `"private"` | Private seller (Registro) vs builder/VAT (IVA). |
| `is_luxury` | `bool` | `False` | Luxury cadastral category (`A/1`, `A/8`, `A/9`). |
| `rendita_catastale` | `float \| None` | `None` | Official cadastral income (estimated if omitted). |
| `provincia` | `str \| None` | `None` | Lombardia province sigla (for climatic zone / energy cost estimate; inferred from `comune` via `lookup_lombardia_comune` when omitted, falling back to `"MI"` only when both `provincia` and `comune` are omitted). |
| `comune` | `str \| None` | `None` | Municipality name (used to infer `provincia` / climatic zone when `provincia` is omitted). |
| `sqm` | `float \| None` | `None` | Floor area (m²). |
| `ape_class` | `str \| None` | `None` | APE class (`A4..G`). |
| `condo_fees_monthly` | `float` | `0.0` | Monthly condominium fees (EUR). |
| `annual_energy_cost_eur` | `float \| None` | `None` | Explicit annual energy cost override (EUR). |
| `agency_fee_pct` | `float \| None` | `None` | Agency commission percentage (default `3.5%` of sale price + `22%` IVA for `sale`, `12.0%` of annual rent + `22%` IVA for `rent`). |
| `down_payment_eur` | `float \| None` | `None` | Explicit cash down payment (EUR). |
| `down_payment_pct` | `float` | `20.0` | Down payment percentage (`0..100`) when `down_payment_eur` is omitted. |
| `base_tan_pct` | `float` | `3.0` | Base annual nominal interest rate (%, supports `base_tan_pct=0`). |
| `term_years` | `int` (`1..100` when `loan_amount > 0`) | `25` | Mortgage term in years: non-bool `int` in `1..100` when `loan_amount > 0`; returned as `0` when cash purchase (`loan_amount == 0`) or `contract_type == "rent"`. |
| `net_monthly_income` | `float \| None` | `None` | Household net monthly income (EUR) for DTI calculation. |
| `renovation_capex_eur` | `float` | `0.0` | Upfront renovation capex (EUR). |
| `comparable_monthly_rent_eur` | `float \| None` | `None` | Comparable monthly bare rent (EUR) for apples-to-apples buy-vs-rent analysis (excludes tenant-shared condo/utility/TARI costs on both sides). |
| `equity_opportunity_rate_pct` | `float` (`0..30`) | `3.0` | Annual opportunity-cost rate (%) on cash equity used in buy-vs-rent breakeven (`0..30`, finite non-bool). |
| `deposit_months` | `int` (`0..24`) | `3` | Security deposit months for `contract_type="rent"` (non-bool `int` in `0..24`). |
| `cedolare_secca` | `bool` | `True` | Flat-tax rental regime flag (exempts registration/stamp duty; when `False` on `rent`, applies DPR 131/1986 tenant share of imposta di registro — Year 1 minimum `€33.50` + recurring annual renewals in Years 2–10). |

### Return Fields (`TcoMortgageResult`)
- `contract_type`, `price_eur`, `prima_casa`, `seller_type`, `valore_catastale`, `valore_catastale_estimated`, `upfront_breakdown`, `total_upfront_costs_eur`, `total_cash_required_eur`, `loan_amount_eur`, `ltv_pct`, `ltv_warning`, `base_tan_pct`, `term_years`, `monthly_mortgage_eur`, `total_interest_eur`, `stress_tests`, `monthly_all_in_eur`, `monthly_breakdown`, `tco_1yr_eur`, `tco_5yr_eur`, `tco_10yr_eur`, `buy_vs_rent`, `warnings`.

### Errors
- `ToolError` on invalid enum values (`contract_type` not in `"sale" | "rent"`, `seller_type` not in `"private" | "builder"`), boolean or non-finite (`NaN`/`Inf`) numeric inputs, non-positive `price_eur`, negative numeric inputs, `down_payment_eur > price_eur`, `down_payment_pct` outside `0..100`, `equity_opportunity_rate_pct` outside `0..30`, non-integer/boolean or out-of-range `term_years` (`1..100` when `loan_amount > 0`), or non-integer/boolean or out-of-range `deposit_months` (`0..24`).

---

## 14. `pro_buyer_profile`

Create, update, inspect, list, or delete named picky-buyer profiles stored in SQLite.

### Parameters

| Parameter | Type / Allowed Values | Default | Description |
|---|---|---|---|
| `action` | `"save" \| "get" \| "list" \| "delete" \| "create_default"` | `"list"` | CRUD operation (validated upfront before DB initialization). Note: `action="create_default"` applies only `profile_id`, `name`, and `contract_type` (`is_default` is always `True`; `hard_rules`, `soft_weights`, `commute_pois`, and `financial_ctx` are initialized from the built-in template — use `action="save"` to customize them). |
| `profile_id` | `str \| None` | `None` | Unique profile identifier (required non-empty for `save`/`delete`; optional for `get`/`create_default`). |
| `name` | `str \| None` | `None` | Human-readable profile name (stripped; whitespace-only values fall back cleanly to existing/default name or `profile_id`). |
| `contract_type` | `ContractType \| None` | `None` | `"sale"` or `"rent"`; selects which default profile to fetch or build ephemerally on `action="get"` when `profile_id=None` (defaults to `"sale"`), sets the template on `create_default`, and is preserved on partial `save` updates. |
| `is_default` | `bool \| None` | `None` | Default flag; preserved on partial `save` updates (always `True` on `create_default`). |
| `hard_rules` | `dict[str, Any] \| None` | `None` | Hard dealbreaker thresholds (validated via `validate_hard_rules()` and merged on `save`: rejects booleans/non-finite/negative caps, invalid `min_ape_class`/`max_hydro_risk`, non-bool flags, and malformed `forbid_red_flags`). |
| `soft_weights` | `dict[str, float] \| None` | `None` | Soft dimension weights (validated via `validate_soft_weights()` and merged on `save`; values must be finite non-negative non-bool numbers). |
| `commute_pois` | `list[dict[str, Any]] \| None` | `None` | Commute POI list (`name`, finite numeric non-bool `lat`, `lon`, optional finite positive `max_min`, `weight`); validated via `validate_commute_destinations(..., allow_border_override=True)` on `action="save"` before persisting to SQLite (permits border offices while rejecting swapped or out-of-region coords). |
| `financial_ctx` | `dict[str, Any] \| None` | `None` | Financial defaults (`prima_casa`, `seller_type`, `down_payment_pct`, `base_tan_pct`, `term_years`, `net_monthly_income`, `max_dti_pct`, `equity_opportunity_rate_pct`, etc.); validated via `validate_financial_ctx()` on `action="save"` before persisting. |

### Return Fields
- `action="list"`: `action`, `count`, `profiles`.
- `action="get"` (with `profile_id`): `action`, `found`, `profile`.
- `action="get"` (`profile_id=None`):
  - If a persisted default exists in SQLite: `{"action": "get", "found": true, "ephemeral_default": false, "profile": ...}`.
  - If no default is persisted yet: `{"action": "get", "found": false, "ephemeral_default": true, "profile": ...}` (call `action="save"` or `action="create_default"` before referencing `profile_id` in other tools, or omit `profile_id`).
- `action="save"` / `"create_default"`: `action`, `profile`.
- `action="delete"`: `action`, `profile_id`, `deleted`.

### Errors
- `ToolError` on unknown `action` (rejected before DB init), missing `profile_id` on `save`/`delete`, explicitly blank/whitespace `profile_id` on `get`/`create_default`/`save`/`delete`, invalid `hard_rules` or `financial_ctx` entries on `action="save"`, negative/non-finite/bool `soft_weights` values on `action="save"`, or malformed `commute_pois` entries (non-dict items, blank `name`, non-finite/bool/swapped/out-of-bounds `lat`/`lon`, or non-positive/non-finite/bool `max_min`/`weight`) on `action="save"`.

---

## 15. `pro_score_and_rank`

Evaluate and deterministically rank tracked active property clusters (0–100) on-demand against a saved or default buyer profile. Composite scores apply missing-dimension neutral-prior shrinkage (`0.35 * missing_weight` shrunk toward neutral `50.0`) so sparsely populated clusters cannot inflate to `100` from a single scored dimension.

### Parameters

| Parameter | Type / Allowed Values | Default | Description |
|---|---|---|---|
| `profile_id` | `str \| None` | `None` | Saved `BuyerProfile` ID (uses default profile when omitted). |
| `contract_type` | `ContractType \| None` | `None` | Optional contract type filter override; when omitted (`None`), defaults to `profile.contract_type` (or `"sale"` when no `profile_id` is passed and no default profile is saved). |
| `cluster_ids` | `list[str] \| None` | `None` | Explicit subset of cluster IDs to evaluate (deduplicated preserving order). Passing explicit `cluster_ids=[]` evaluates `0` clusters (`total_evaluated=0, ranked=[]`). When `None` (omitted), paginates all active matching clusters (`active_listing_cnt > 0`). |
| `comune` | `str \| None` | `None` | Municipality filter (when `cluster_ids` is omitted). |
| `provincia` | `str \| None` | `None` | Province filter (when `cluster_ids` is omitted; accepts sigla, full name like `"Milano"` / `"Monza e della Brianza"`, or ISTAT code via `normalize_province_code()`). |
| `include_failed` | `bool` | `True` | Include clusters that failed hard dealbreakers (`composite_score = 0.0`). |
| `enrich_live` | `bool` | `False` | Also fetch live OMI (using `cluster.contract_type`), hydro, seismic, neighborhood, and commute data per cluster (propagating per-result `degraded_features`; when coordinates are missing, records `"coordinates_unavailable"` and still runs municipality-based OMI and seismic checks when `cluster.comune` is available). Capped at `50` clusters per call to bound live API usage (sets `truncated=True` + warning if more clusters matched). |
| `commute_mode` | `str` (runtime-validated case-insensitively to `CommuteMode`: `"drive" \| "bike" \| "walk"`) | `"drive"` | Validated unconditionally even when `enrich_live=False`; rejects `"transit"` and transit aliases (`public_transit`, `public_transport`, `tpl`, `train`, `bus`, `metro`, `subway`, `tram`, `rail`) with a `ToolError` pointing to `tpl-lombardia-mcp`. |
| `limit` | `int` (`1..500`) | `50` | Maximum ranked results to return (bounded at `500`). |

### Return Fields
- `profile`, `total_evaluated`, `passed_count`, `returned_count`, `truncated` (`bool`, `True` only when `enrich_live=True` hits the `50`-cluster cap), `degraded` (`dict[cluster_id, list[str]]` recording timed-out or failed live enrichment branches per cluster), `warnings` (`list[str]` surfacing cap and live enrichment degradation notices), `ranked` (`list[ClusterScore]` dicts, each augmented with `degraded_features`).

### Errors
- `ToolError` if `limit < 1` or `limit > 500`, `commute_mode` is invalid/`"transit"`/a transit alias, or `profile_id` is blank or not found.

---

## 16. `pro_shortlist`

Manage saved property shortlist statuses, ratings, rejection reasons, notes, and the Italian due-diligence visit checklist.

### Parameters

| Parameter | Type / Allowed Values | Default | Description |
|---|---|---|---|
| `action` | `"save" \| "get" \| "list" \| "remove"` | `"list"` | Operation to run. |
| `cluster_id` | `str \| None` | `None` | Tracked cluster ID (required non-empty for `save`, `get`, `remove`). |
| `status` | `ShortlistStatus \| None` | `None` | Status filter (for `list`) or new status (for `save`; preserved on partial updates, defaults to `"shortlisted"` on insert). |
| `user_rating` | `int \| None` (`1..5`) | `None` | Personal star rating (booleans rejected). |
| `rejection_reason` | `str \| None` | `None` | Optional rejection reason. |
| `notes` | `str \| None` | `None` | Free-text visit notes. |
| `checklist_updates` | `dict[str, Any] \| None` | `None` | Partial updates to `visit_checklist` items (bool, string note preserving label, or `{checked, note, label}` dict). |

### Return Fields
- `action="list"`: `action`, `count`, `items`.
- `action="get"`: `action`, `found`, `item`.
- `action="save"`: `action`, `item`.
- `action="remove"`: `action`, `cluster_id`, `removed`.

### Errors
- `ToolError` if `action` is unknown, if `cluster_id` is blank or nonexistent on `save`, or if `user_rating` is outside `1..5` / boolean.

---

## 17. `property_full_dossier`

Execute the 3-stage concurrent property due-diligence DAG with per-branch timeouts and graceful partial-failure degradation:
1. **Stage 1**: Load cluster/profile metadata & resolve coordinates (when explicit `address` is supplied without `(lat, lon)` alongside `cluster_id`, geocodes `address` FIRST and falls back to `(cluster.lat, cluster.lon)` only if geocoding returns no result or fails).
2. **Stage 2**: Run up to 7 concurrent branches (`catasto` 12s, `omi` 12s using `contract_type`, `hydro` 12s, `seismic` 10s, `neighborhood` 16s, `environment` 12s, `commute` 12s).
3. **Stage 3**: Aggregate multi-listing red flags + APE/EPBD, compute TCO/mortgage (caller overrides → `profile.financial_ctx` → defaults), and score the effective property target against the buyer profile.

### Parameters

| Parameter | Type / Allowed Values | Default | Description |
|---|---|---|---|
| `cluster_id` | `str \| None` | `None` | Tracked cluster ID (at least one of `cluster_id`, `(lat, lon)`, or `address` is required; blank/whitespace `cluster_id` raises `ToolError`; a non-empty missing `cluster_id` degrades gracefully via `cluster_not_found:<id>` in `degraded_features` and skips scoring with `cluster_score=None` + `scoring_skipped_insufficient_data` if no other real property data was resolved). |
| `lat` | `float \| None` | `None` | Latitude (must be paired with `lon`). |
| `lon` | `float \| None` | `None` | Longitude (must be paired with `lat`). |
| `address` | `str \| None` | `None` | Street address to geocode when `(lat, lon)` are omitted (when provided alongside `cluster_id`, geocoded first before falling back to cluster coordinates). |
| `comune` | `str \| None` | `None` | Municipality override. |
| `provincia` | `str \| None` | `None` | Province sigla override. |
| `asking_price_eur` | `float \| None` | `None` | Asking price override (EUR; finite positive non-bool when provided; applied to OMI, TCO, and profile scoring). |
| `sqm` | `float \| None` | `None` | Surface area override (m²; finite positive non-bool when provided; applied to OMI, APE, TCO, and profile scoring). |
| `ape_class` | `str \| None` | `None` | APE class override (`A4..G`). |
| `title` | `str` | `""` | Listing title (also scanned alongside cluster listings). |
| `description` | `str` | `""` | Listing description (also scanned alongside cluster listings). |
| `contract_type` | `ContractType` | `"sale"` | Contract type (inherited from `cluster.contract_type` when `cluster_id` is loaded; forwarded to OMI & TCO). |
| `floor_num` | `float \| None` | `None` | Numeric floor override (finite non-bool when provided). |
| `has_elevator` | `bool \| None` | `None` | Elevator override. |
| `heating_type` | `str \| None` | `None` | Heating type override. |
| `condo_fees_monthly` | `float \| None` | `None` | Monthly condominium fees override (EUR; finite non-negative non-bool `>= 0` when provided). |
| `profile_id` | `str \| None` | `None` | Saved `BuyerProfile` ID for Stage 3 scoring and default `commute_pois`/`financial_ctx` (blank/whitespace raises `ToolError`; non-empty missing ID degrades gracefully via `profile_not_found:<id>` in `degraded_features`). |
| `commute_pois` | `list[dict[str, Any]] \| None` | `None` | Commute destinations override (non-empty `name`, finite `lat`/`lon` within Lombardia/border bounds, optional finite positive `max_min`/`weight`). When omitted (`None`), falls back to `profile.commute_pois`; passing explicit `[]` disables commute routing even if the profile defines POIs. |
| `commute_mode` | `str` (runtime-validated case-insensitively to `CommuteMode`: `"drive" \| "bike" \| "walk"`) | `"drive"` | Travel mode. Rejects `"transit"` and transit aliases (`public_transit`, `public_transport`, `tpl`, `train`, `bus`, `metro`, `subway`, `tram`, `rail`) with a `ToolError` pointing to `tpl-lombardia-mcp`. |
| `radius_m` | `int` | `700` | Neighborhood audit radius in meters (silently clamped to `[150, 1500]` m for both Overpass and Google Places). |
| `hydro_radius_m` | `int` | `50` | Hydro hazard query radius in meters (silently clamped to `[30, 500]` m). |
| `include_radon` | `bool` | `True` | Include RL PRIM radon check. |
| `prima_casa` | `bool \| None` | `None` | Override; falls back to `profile.financial_ctx["prima_casa"]`, then `True`. |
| `seller_type` | `"private" \| "builder" \| None` | `None` | Override; falls back to `profile.financial_ctx["seller_type"]`, then `"private"`. |
| `rendita_catastale` | `float \| None` | `None` | Optional official cadastral income for Registro tax calculation. |
| `down_payment_pct` | `float \| None` | `None` | Override; falls back to `profile.financial_ctx["down_payment_pct"]`, then `20.0`. |
| `base_tan_pct` | `float \| None` | `None` | Override; falls back to `profile.financial_ctx["base_tan_pct"]`, then `3.0`. |
| `term_years` | `int \| None` | `None` | Override; falls back to `profile.financial_ctx["term_years"]`, then `25`. |
| `net_monthly_income` | `float \| None` | `None` | Override; falls back to `profile.financial_ctx["net_monthly_income"]`, then `None`. |
| `allow_border_override` | `bool` | `False` | Allow extended border bounding box. |

### Return Fields (`PropertyDossier`)
- `cluster`, `geocode`, `cadastre`, `omi_valuation`, `hazard_assessment`, `neighborhood_audit`, `environment_check`, `commute_matrix`, `risk_analysis`, `tco_mortgage`, `cluster_score`, `degraded_features`, `attributions`.

### Errors
- `ToolError` if `cluster_id` is explicitly blank/whitespace, if `asking_price_eur` or `sqm` is non-finite/`<= 0`/bool, if `floor_num` is non-finite/bool, if `condo_fees_monthly` is negative/non-finite/bool, if none of `cluster_id`/`(lat, lon)`/`address` is non-blank, if only one of `lat`/`lon` is given, if `profile_id` is blank/whitespace, if `commute_mode` is `"transit"`, a transit alias, or unsupported, if `commute_pois` contain non-dict items, blank `name`, out-of-bounds/non-finite/bool `lat`/`lon`, or non-positive/non-finite/bool `max_min`/`weight`, or if property `(lat, lon)` fall outside Lombardia. (Non-empty missing `cluster_id` or `profile_id` do not raise — they degrade gracefully via `cluster_not_found:<id>` / `profile_not_found:<id>` and `scoring_skipped_insufficient_data` with `cluster_score=None` when no property data is available; and invalid TCO overrides degrade via `tco_invalid:<exc>` in `degraded_features`.)

---

## 18. `system_status_and_sync`

Report active providers, boolean-only configuration status for all 10 environment variables (never exposing secret values), capability flags, SQLite/`api_cache` table statistics, and optional manual dataset synchronization.

### Parameters

| Parameter | Type / Allowed Values | Default | Description |
|---|---|---|---|
| `sync_omi_all` | `bool` | `False` | Trigger OMI dataset sync across all Lombardia OMI provinces (also purges expired `api_cache` rows). |
| `refresh_seismic` | `bool` | `False` | Refresh seismic classification table from live sources (also purges expired `api_cache` rows). |
| `force_sync` | `bool` | `False` | Force dataset refresh even if within TTL (also triggers expired `api_cache` purge when set). |

### Return Fields
- `server` (`"case-lombardia-mcp"`), `version`.
- `configured_env_vars`: Booleans ONLY for all 10 env vars (`CASE_LOMBARDIA_DB_PATH`, `CASE_LOMBARDIA_IMPORT_DIR`, `GOOGLE_MAPS_API_KEY`, `IDEALISTA_API_KEY`, `IDEALISTA_API_SECRET`, `APIFY_TOKEN`, `APIFY_MAX_CHARGE_USD`, `IMMOBILIARE_APIFY_ACTOR`, `IDEALISTA_APIFY_ACTOR`, `CASA_APIFY_ACTOR`).
- `capabilities`, `active_providers` (`portals`, `territorial`, `maps`), `excluded_sibling_mcps`, `database`, `sync_results` (includes `"expired_cache_purged"` count whenever any sync flag — `sync_omi_all`, `refresh_seismic`, or `force_sync` — is `True`).

### Errors
- `ToolError` on invalid parameter types or secret-redacted upstream HTTP/transport failures (`RedactedHttpError`) or database integrity/validation errors during optional sync operations.
