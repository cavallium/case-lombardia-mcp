"""Unified Lombardia real-estate portals package (Subito, Immobiliare, Idealista, Casa, Importer)."""

from __future__ import annotations

import asyncio
from typing import Any

from case_lombardia_mcp.http_client import HttpClient
from case_lombardia_mcp.lombardia import (
    MILANO_SUBITO_ZONES,
    PROVINCES,
    lookup_lombardia_comune,
    resolve_province,
)
from case_lombardia_mcp.models import (
    ContractType,
    Listing,
    PortalSearchResult,
    PortalStatus,
    SearchPropertyType,
    SearchQuery,
)
from case_lombardia_mcp.portals.base import (
    ApifyActorClient,
    PortalAdapter,
    PortalSearchOutput,
    apply_post_filters,
    parse_coord,
    slugify_location,
)
from case_lombardia_mcp.portals.casa import (
    CasaAdapter,
    build_casa_search_url,
    parse_casa_html,
    parse_casa_json,
)
from case_lombardia_mcp.portals.idealista import (
    IdealistaAdapter,
    build_idealista_search_url,
    parse_idealista_element,
    parse_idealista_html,
    parse_idealista_json,
)
from case_lombardia_mcp.portals.immobiliare import (
    ImmobiliareAdapter,
    build_immobiliare_search_url,
    parse_immobiliare_html,
    parse_immobiliare_json,
)
from case_lombardia_mcp.portals.importer import (
    ImportParseError,
    ImportSecurityError,
    ParsedPortalUrl,
    fetch_allowlisted_subito_urn,
    import_from_file,
    import_from_html,
    import_from_json,
    import_manual_listing,
    parse_portal_url,
)
from case_lombardia_mcp.portals.subito import (
    SubitoAdapter,
    build_subito_search_url,
    parse_subito_ad,
    parse_subito_json,
)


class PortalRegistry:
    """Registry that fans out searches and resolves locations across all 4 Lombardia portals."""

    def __init__(self, http_client: HttpClient) -> None:
        self.http_client = http_client
        self.subito = SubitoAdapter(http_client)
        self.immobiliare = ImmobiliareAdapter(http_client)
        self.idealista = IdealistaAdapter(http_client)
        self.casa = CasaAdapter(http_client)
        self._adapters: dict[str, PortalAdapter] = {
            "subito": self.subito,
            "immobiliare": self.immobiliare,
            "idealista": self.idealista,
            "casa": self.casa,
        }

    def get_adapter(self, portal: str) -> PortalAdapter:
        key = portal.strip().lower()
        if key not in self._adapters:
            raise KeyError(f"Unknown portal: {portal!r}")
        return self._adapters[key]

    def build_all_search_urls(self, query: SearchQuery) -> dict[str, str]:
        """Build canonical pre-filtered web search deep-links for all 4 portals."""
        return {name: adapter.build_search_url(query) for name, adapter in self._adapters.items()}

    async def search(self, query: SearchQuery) -> PortalSearchResult:
        """Fan out search concurrently across requested portals without DB ingest/dedup."""
        requested = [p.strip().lower() for p in query.portals if p and p.strip()]
        if not requested:
            requested = list(self._adapters.keys())

        portal_status: dict[str, PortalStatus] = {}
        warnings: list[str] = []
        valid_names: list[str] = []
        tasks = []

        for name in dict.fromkeys(requested):
            adapter = self._adapters.get(name)
            if adapter is None:
                portal_status[name] = PortalStatus(
                    portal=name,
                    status="disabled",
                    reason=f"Unknown portal {name!r}",
                )
                warnings.append(f"Ignored unknown portal: {name}")
                continue
            valid_names.append(name)
            tasks.append(adapter.search(query))

        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException) and not isinstance(result, Exception):
                raise result

        combined_listings: list[Listing] = []

        for name, result in zip(valid_names, results, strict=True):
            if isinstance(result, Exception):
                adapter = self._adapters[name]
                portal_status[name] = PortalStatus(
                    portal=name,
                    status="error",
                    reason=f"Portal adapter error: {result}",
                    search_url=adapter.build_search_url(query),
                )
                warnings.append(f"{name}: {result}")
                continue
            assert not isinstance(result, BaseException)
            portal_status[name] = result.status
            combined_listings.extend(result.listings)
            warnings.extend(result.warnings)

        return PortalSearchResult(
            query=query,
            listings=combined_listings,
            portal_status=portal_status,
            clusters=[],
            warnings=warnings,
        )

    async def resolve_location(
        self,
        *,
        provincia: str | None = None,
        comune: str | None = None,
        zone: str | None = None,
        contract_type: ContractType = "sale",
        property_type: SearchPropertyType = "apartment",
    ) -> dict[str, Any]:
        """Resolve Lombardia province/comune/zone IDs across Subito & Immobiliare + all deep-links."""
        prov_info = resolve_province(provincia) if provincia else None
        if prov_info is None and comune:
            found = lookup_lombardia_comune(comune)
            prov_info = PROVINCES[found[0]] if found is not None else resolve_province(comune)

        subito_task = self.subito.resolve_location(
            provincia=prov_info.sigla if prov_info else provincia,
            comune=comune,
            zone=zone,
        )
        geo_query = comune or (prov_info.name if prov_info else (provincia or ""))
        immobiliare_task = (
            self.immobiliare.resolve_location(geo_query)
            if geo_query
            else asyncio.sleep(0, result=[])
        )

        subito_res, immobiliare_res = await asyncio.gather(
            subito_task, immobiliare_task, return_exceptions=True
        )
        for res in (subito_res, immobiliare_res):
            if isinstance(res, BaseException) and not isinstance(res, Exception):
                raise res

        subito_data: dict[str, Any] = (
            subito_res if isinstance(subito_res, dict) else {"error": str(subito_res)}
        )
        if prov_info is None:
            subito_prov = subito_data.get("provincia")
            if isinstance(subito_prov, str) and subito_prov in PROVINCES:
                prov_info = PROVINCES[subito_prov]
        immobiliare_matches: list[dict[str, Any]] = (
            immobiliare_res if isinstance(immobiliare_res, list) else []
        )

        # Build canonical query for deep-links (keep human-readable `zone`, never Subito numeric `zone_key`)
        link_query = SearchQuery(
            contract_type=contract_type,
            property_type=property_type,
            provincia=prov_info.sigla if prov_info else provincia,
            comune=comune,
            istat_code=subito_data.get("istat_code") if isinstance(subito_data, dict) else None,
            zone=zone,
        )

        prov_payload: dict[str, Any] | None = None
        if prov_info is not None:
            prov_payload = {
                "sigla": prov_info.sigla,
                "name": prov_info.name,
                "istat_prov": prov_info.istat_prov,
                "subito_ci": prov_info.subito_ci,
                "immobiliare_capoluogo_id": prov_info.immobiliare_capoluogo_id,
                "omi_prov": prov_info.omi_prov,
                "capoluogo_lat": prov_info.capoluogo_lat,
                "capoluogo_lon": prov_info.capoluogo_lon,
                "climatic_zone": prov_info.climatic_zone,
            }

        return {
            "provincia": prov_payload,
            "comune": comune,
            "zone": zone,
            "subito": subito_data,
            "immobiliare_matches": immobiliare_matches,
            "milano_zones": MILANO_SUBITO_ZONES
            if (
                (prov_info and prov_info.sigla == "MI")
                or (comune and comune.strip().lower() == "milano")
            )
            else {},
            "all_provinces": [
                {"sigla": p.sigla, "name": p.name, "subito_ci": p.subito_ci}
                for p in PROVINCES.values()
            ],
            "search_urls": self.build_all_search_urls(link_query),
        }


__all__ = [
    "ApifyActorClient",
    "CasaAdapter",
    "IdealistaAdapter",
    "ImmobiliareAdapter",
    "ImportParseError",
    "ImportSecurityError",
    "ParsedPortalUrl",
    "PortalAdapter",
    "PortalRegistry",
    "PortalSearchOutput",
    "SubitoAdapter",
    "apply_post_filters",
    "build_casa_search_url",
    "build_idealista_search_url",
    "build_immobiliare_search_url",
    "build_subito_search_url",
    "fetch_allowlisted_subito_urn",
    "import_from_file",
    "import_from_html",
    "import_from_json",
    "import_manual_listing",
    "parse_casa_html",
    "parse_casa_json",
    "parse_coord",
    "parse_idealista_element",
    "parse_idealista_html",
    "parse_idealista_json",
    "parse_immobiliare_html",
    "parse_immobiliare_json",
    "parse_portal_url",
    "parse_subito_ad",
    "parse_subito_json",
    "slugify_location",
]
