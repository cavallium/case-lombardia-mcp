"""Configuration, environment settings, and global constants for case-lombardia-mcp."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

USER_AGENT = "case-lombardia-mcp/0.1"

MAX_IMPORT_BYTES = 15 * 1024 * 1024  # 15 MiB hard ceiling for offline imports
ALLOWED_IMPORT_EXTENSIONS: frozenset[str] = frozenset({".html", ".htm", ".json"})

DEFAULT_HTTP_TIMEOUT_S = 15.0
IDROGEO_INNER_TIMEOUT_S = 9.0
OVERPASS_TOTAL_BUDGET_S = 14.0

DOSSIER_BRANCH_TIMEOUTS_S: dict[str, float] = {
    "catasto": 12.0,
    "omi": 12.0,
    "hydro": 12.0,
    "seismic": 10.0,
    "neighborhood": 16.0,
    "environment": 12.0,
    "commute": 12.0,
}

HOST_RATE_LIMITS_S: dict[str, float] = {
    "nominatim.openstreetmap.org": 1.1,
    "hades.subito.it": 0.5,
}

API_CACHE_MAX_ROWS = 50_000

# Strict scope exclusions: sibling MCP servers own these domains
EXCLUDED_FTTH_MCP = "fibra-italia-mcp"
EXCLUDED_TPL_MCP = "tpl-lombardia-mcp"
EXCLUDED_SCOPE_REPOS: dict[str, str] = {
    "ftth": EXCLUDED_FTTH_MCP,
    "broadband": EXCLUDED_FTTH_MCP,
    "fiber": EXCLUDED_FTTH_MCP,
    "tpl": EXCLUDED_TPL_MCP,
    "transit": EXCLUDED_TPL_MCP,
    "public_transport": EXCLUDED_TPL_MCP,
}

# Lombardia geographic bounds: (min_lat, min_lon, max_lat, max_lon)
LOMBARDIA_BOUNDS: tuple[float, float, float, float] = (44.5, 8.3, 46.8, 11.6)
LOMBARDIA_BORDER_BOUNDS: tuple[float, float, float, float] = (43.5, 7.0, 47.5, 13.0)
# Nominatim viewbox format: west,north,east,south
LOMBARDIA_NOMINATIM_VIEWBOX = "8.49,46.64,11.43,44.68"

DEFAULT_DB_PATH = Path.home() / ".local" / "share" / "case-lombardia-mcp" / "case_lombardia.db"
DEFAULT_IMMOBILIARE_APIFY_ACTOR = "datascrapers~immobiliare-it-scraper"
DEFAULT_IDEALISTA_APIFY_ACTOR = "igolaizola~idealista-scraper"
DEFAULT_CASA_APIFY_ACTOR = "memo23~casa-it-scraper"


def _clean_env(name: str) -> str | None:
    val = os.environ.get(name)
    if val is None:
        return None
    stripped = val.strip()
    return stripped if stripped else None


class Settings(BaseModel):
    """Runtime settings populated from optional environment variables."""

    db_path: Path = Field(default_factory=lambda: DEFAULT_DB_PATH)
    import_dir: Path | None = None
    google_maps_api_key: str | None = None
    idealista_api_key: str | None = None
    idealista_api_secret: str | None = None
    apify_token: str | None = None
    apify_max_charge_usd: float = 0.50
    immobiliare_apify_actor: str = DEFAULT_IMMOBILIARE_APIFY_ACTOR
    idealista_apify_actor: str = DEFAULT_IDEALISTA_APIFY_ACTOR
    casa_apify_actor: str = DEFAULT_CASA_APIFY_ACTOR
    http_timeout_s: float = DEFAULT_HTTP_TIMEOUT_S

    @field_validator("apify_max_charge_usd")
    @classmethod
    def _validate_apify_charge(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("apify_max_charge_usd must be positive")
        return v

    @classmethod
    def from_env(cls) -> Settings:
        db_raw = _clean_env("CASE_LOMBARDIA_DB_PATH")
        import_raw = _clean_env("CASE_LOMBARDIA_IMPORT_DIR")
        charge_raw = _clean_env("APIFY_MAX_CHARGE_USD")
        max_charge = float(charge_raw) if charge_raw is not None else 0.50
        return cls(
            db_path=Path(db_raw).expanduser() if db_raw else DEFAULT_DB_PATH,
            import_dir=Path(import_raw).expanduser() if import_raw else None,
            google_maps_api_key=_clean_env("GOOGLE_MAPS_API_KEY"),
            idealista_api_key=_clean_env("IDEALISTA_API_KEY"),
            idealista_api_secret=_clean_env("IDEALISTA_API_SECRET"),
            apify_token=_clean_env("APIFY_TOKEN"),
            apify_max_charge_usd=max_charge,
            immobiliare_apify_actor=_clean_env("IMMOBILIARE_APIFY_ACTOR")
            or DEFAULT_IMMOBILIARE_APIFY_ACTOR,
            idealista_apify_actor=_clean_env("IDEALISTA_APIFY_ACTOR")
            or DEFAULT_IDEALISTA_APIFY_ACTOR,
            casa_apify_actor=_clean_env("CASA_APIFY_ACTOR") or DEFAULT_CASA_APIFY_ACTOR,
        )

    def secret_values(self) -> tuple[str, ...]:
        """Return configured non-empty secret strings for centralized log/error redaction."""
        raw = (
            self.google_maps_api_key,
            self.idealista_api_key,
            self.idealista_api_secret,
            self.apify_token,
        )
        return tuple(v for v in raw if v)

    def configured_capabilities(self) -> dict[str, Any]:
        """Return safe non-secret capability flags for status reporting."""
        return {
            "google_maps": bool(self.google_maps_api_key),
            "idealista_official": bool(self.idealista_api_key and self.idealista_api_secret),
            "apify": bool(self.apify_token),
            "apify_max_charge_usd": self.apify_max_charge_usd,
            "offline_import_dir_enabled": self.import_dir is not None,
            "subito_direct": True,
            "immobiliare_geo_direct": True,
            "osm_open_meteo_default": True,
            "catasto_omi_hazards_official": True,
        }


def get_settings() -> Settings:
    """Load fresh Settings from the current process environment."""
    return Settings.from_env()
