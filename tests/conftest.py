from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from case_lombardia_mcp.config import Settings
from case_lombardia_mcp.db import Database
from case_lombardia_mcp.http_client import HttpClient


@pytest.fixture
def tmp_db_path(tmp_path: Path) -> Path:
    return tmp_path / "test_case_lombardia.db"


@pytest.fixture
def test_settings(tmp_db_path: Path, tmp_path: Path) -> Settings:
    import_dir = tmp_path / "imports"
    import_dir.mkdir(exist_ok=True)
    return Settings(
        db_path=tmp_db_path,
        import_dir=import_dir,
        google_maps_api_key=None,
        idealista_api_key=None,
        idealista_api_secret=None,
        apify_token=None,
        apify_max_charge_usd=0.50,
    )


@pytest.fixture
async def db(tmp_db_path: Path) -> AsyncIterator[Database]:
    database = Database(tmp_db_path)
    await database.init_db()
    yield database


@pytest.fixture
async def http_client(test_settings: Settings, db: Database) -> AsyncIterator[HttpClient]:
    client = HttpClient(
        settings=test_settings,
        db=db,
        host_rate_limits={},
    )
    async with client:
        yield client
