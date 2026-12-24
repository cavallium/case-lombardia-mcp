"""Async-safe SQLite WAL database layer (11 canonical tables, BEGIN IMMEDIATE, single-flight locks)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar

from case_lombardia_mcp.config import API_CACHE_MAX_ROWS, DEFAULT_DB_PATH
from case_lombardia_mcp.lombardia import normalize_province_code
from case_lombardia_mcp.models import (
    BuyerProfile,
    Listing,
    PropertyCluster,
    RedFlag,
    ShortlistItem,
    merge_red_flags,
)
from case_lombardia_mcp.shared_utils import fold_italian, normalize_istat_code

T = TypeVar("T")

EXPECTED_TABLES: tuple[str, ...] = (
    "property_clusters",
    "listings",
    "listing_snapshots",
    "cluster_matches",
    "buyer_profiles",
    "shortlist_items",
    "dataset_meta",
    "seismic_comuni",
    "omi_zones",
    "omi_quotations",
    "api_cache",
)

SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS property_clusters (
        cluster_id              TEXT PRIMARY KEY,
        contract_type           TEXT NOT NULL CHECK (contract_type IN ('sale', 'rent')),
        property_type           TEXT,
        canonical_title         TEXT NOT NULL DEFAULT '',
        comune                  TEXT NOT NULL DEFAULT '',
        provincia               TEXT,
        quartiere               TEXT,
        cap                     TEXT,
        canonical_address       TEXT,
        street_norm             TEXT,
        civic_norm              TEXT,
        lat                     REAL,
        lon                     REAL,
        coord_precision         TEXT NOT NULL DEFAULT 'none',
        sqm                     REAL,
        rooms                   INTEGER,
        bathrooms               INTEGER,
        floor_num               REAL,
        is_top_floor            INTEGER NOT NULL DEFAULT 0,
        has_elevator            INTEGER,
        ape_class               TEXT,
        heating_type            TEXT,
        condo_fees_monthly      REAL,
        min_price_eur           REAL,
        max_price_eur           REAL,
        initial_min_price       REAL,
        active_listing_cnt      INTEGER NOT NULL DEFAULT 1,
        agency_cnt              INTEGER NOT NULL DEFAULT 1,
        portal_cnt              INTEGER NOT NULL DEFAULT 1,
        relisting_cnt           INTEGER NOT NULL DEFAULT 0,
        relisting_history_json  TEXT NOT NULL DEFAULT '[]',
        possible_duplicates_json TEXT NOT NULL DEFAULT '[]',
        earliest_seen_at        TEXT NOT NULL,
        last_seen_at            TEXT NOT NULL,
        created_at              TEXT NOT NULL,
        updated_at              TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_clusters_comune_contract ON property_clusters(comune, contract_type)",
    "CREATE INDEX IF NOT EXISTS idx_clusters_geo ON property_clusters(lat, lon)",
    "CREATE INDEX IF NOT EXISTS idx_clusters_price ON property_clusters(min_price_eur)",
    """
    CREATE TABLE IF NOT EXISTS listings (
        listing_id              INTEGER PRIMARY KEY AUTOINCREMENT,
        portal                  TEXT NOT NULL,
        portal_listing_id       TEXT NOT NULL,
        url                     TEXT NOT NULL,
        cluster_id              TEXT REFERENCES property_clusters(cluster_id) ON DELETE SET NULL,
        contract_type           TEXT NOT NULL CHECK (contract_type IN ('sale', 'rent')),
        property_type           TEXT NOT NULL DEFAULT 'apartment',
        status                  TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'removed', 'relisted', 'expired')),
        title                   TEXT NOT NULL DEFAULT '',
        description             TEXT NOT NULL DEFAULT '',
        price_eur               REAL,
        initial_price_eur       REAL,
        condo_fees_monthly      REAL,
        sqm                     REAL,
        rooms                   INTEGER,
        bathrooms               INTEGER,
        floor_raw               TEXT,
        floor_num               REAL,
        is_top_floor            INTEGER NOT NULL DEFAULT 0,
        has_elevator            INTEGER,
        ape_class               TEXT,
        condition               TEXT,
        heating_type            TEXT,
        has_balcony             INTEGER,
        has_terrace             INTEGER,
        has_garden              INTEGER,
        has_parking             INTEGER,
        has_ac                  INTEGER,
        is_furnished            INTEGER,
        provincia               TEXT,
        comune                  TEXT,
        istat_code              TEXT,
        quartiere               TEXT,
        cap                     TEXT,
        address_raw             TEXT,
        street_norm             TEXT,
        civic_norm              TEXT,
        lat                     REAL,
        lon                     REAL,
        coord_precision         TEXT NOT NULL DEFAULT 'none',
        is_private_seller       INTEGER NOT NULL DEFAULT 0,
        agency_name             TEXT,
        portal_published_at     TEXT,
        photos_json             TEXT NOT NULL DEFAULT '[]',
        red_flags_json          TEXT NOT NULL DEFAULT '[]',
        raw_payload_json        TEXT NOT NULL DEFAULT '{}',
        first_seen_at           TEXT NOT NULL,
        last_seen_at            TEXT NOT NULL,
        removed_at              TEXT,
        UNIQUE(portal, portal_listing_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_listings_cluster ON listings(cluster_id)",
    "CREATE INDEX IF NOT EXISTS idx_listings_status ON listings(status, contract_type)",
    "CREATE INDEX IF NOT EXISTS idx_listings_geo ON listings(lat, lon)",
    """
    CREATE TABLE IF NOT EXISTS listing_snapshots (
        snapshot_id             INTEGER PRIMARY KEY AUTOINCREMENT,
        listing_id              INTEGER NOT NULL REFERENCES listings(listing_id) ON DELETE CASCADE,
        observed_at             TEXT NOT NULL,
        price_eur               REAL,
        prev_price_eur          REAL,
        price_delta_eur         REAL,
        price_delta_pct         REAL,
        condo_fees_monthly      REAL,
        status                  TEXT NOT NULL,
        content_hash            TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_snapshots_listing ON listing_snapshots(listing_id, observed_at)",
    """
    CREATE TABLE IF NOT EXISTS cluster_matches (
        match_id                INTEGER PRIMARY KEY AUTOINCREMENT,
        cluster_id              TEXT NOT NULL REFERENCES property_clusters(cluster_id) ON DELETE CASCADE,
        listing_id_a            INTEGER NOT NULL REFERENCES listings(listing_id) ON DELETE CASCADE,
        listing_id_b            INTEGER NOT NULL REFERENCES listings(listing_id) ON DELETE CASCADE,
        confidence              REAL NOT NULL,
        match_type              TEXT NOT NULL CHECK (match_type IN ('auto_merged', 'possible_duplicate', 'relisting', 'user_confirmed', 'user_split')),
        signals_json            TEXT NOT NULL DEFAULT '{}',
        created_at              TEXT NOT NULL,
        CHECK (listing_id_a < listing_id_b),
        UNIQUE(listing_id_a, listing_id_b)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_cluster_matches_cluster ON cluster_matches(cluster_id)",
    """
    CREATE TABLE IF NOT EXISTS buyer_profiles (
        profile_id              TEXT PRIMARY KEY,
        name                    TEXT NOT NULL,
        contract_type           TEXT NOT NULL CHECK (contract_type IN ('sale', 'rent')),
        is_default              INTEGER NOT NULL DEFAULT 0,
        hard_rules_json         TEXT NOT NULL DEFAULT '{}',
        soft_weights_json       TEXT NOT NULL DEFAULT '{}',
        commute_pois_json       TEXT NOT NULL DEFAULT '[]',
        financial_ctx_json      TEXT NOT NULL DEFAULT '{}',
        created_at              TEXT NOT NULL,
        updated_at              TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS shortlist_items (
        cluster_id              TEXT PRIMARY KEY REFERENCES property_clusters(cluster_id) ON DELETE CASCADE,
        status                  TEXT NOT NULL CHECK (status IN ('shortlisted', 'contacted', 'visited', 'offer_made', 'rejected', 'archived')),
        user_rating             INTEGER CHECK (user_rating IS NULL OR user_rating BETWEEN 1 AND 5),
        rejection_reason        TEXT,
        notes                   TEXT,
        visit_checklist_json    TEXT NOT NULL DEFAULT '{}',
        created_at              TEXT NOT NULL,
        updated_at              TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS dataset_meta (
        key                     TEXT PRIMARY KEY,
        value                   TEXT NOT NULL,
        updated_at              TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS seismic_comuni (
        cod_istat               TEXT PRIMARY KEY,
        comune                  TEXT NOT NULL,
        provincia               TEXT NOT NULL,
        zona_sismica            TEXT NOT NULL,
        ag_max                  REAL,
        source_version          TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_seismic_comune ON seismic_comuni(lower(comune))",
    "CREATE INDEX IF NOT EXISTS idx_seismic_prov ON seismic_comuni(provincia)",
    """
    CREATE TABLE IF NOT EXISTS omi_zones (
        codice_catastale        TEXT NOT NULL,
        zona                    TEXT NOT NULL,
        prov_omi                TEXT NOT NULL,
        comune                  TEXT,
        fascia                  TEXT,
        descrizione             TEXT,
        link_zona               TEXT,
        semestre                TEXT NOT NULL,
        min_lat                 REAL NOT NULL,
        max_lat                 REAL NOT NULL,
        min_lon                 REAL NOT NULL,
        max_lon                 REAL NOT NULL,
        geometry_json           TEXT NOT NULL,
        PRIMARY KEY (codice_catastale, zona, semestre)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_omi_zones_bbox ON omi_zones(min_lat, max_lat, min_lon, max_lon)",
    "CREATE INDEX IF NOT EXISTS idx_omi_zones_prov ON omi_zones(prov_omi)",
    """
    CREATE TABLE IF NOT EXISTS omi_quotations (
        semestre                TEXT NOT NULL,
        codice_catastale        TEXT NOT NULL,
        codice_istat            TEXT,
        comune                  TEXT NOT NULL,
        provincia               TEXT NOT NULL,
        zona                    TEXT NOT NULL,
        link_zona               TEXT,
        fascia                  TEXT,
        descrizione_zona        TEXT,
        destinazione            TEXT NOT NULL,
        tipologia               TEXT NOT NULL,
        stato_conservativo      TEXT NOT NULL,
        stato_prevalente        INTEGER NOT NULL DEFAULT 0,
        compr_min               REAL,
        compr_max               REAL,
        sup_compr               TEXT,
        loc_min                 REAL,
        loc_max                 REAL,
        sup_loc                 TEXT,
        PRIMARY KEY (semestre, codice_catastale, zona, destinazione, tipologia, stato_conservativo)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_omi_q_lookup ON omi_quotations(codice_catastale, zona, semestre)",
    "CREATE INDEX IF NOT EXISTS idx_omi_q_comune ON omi_quotations(lower(comune), semestre)",
    """
    CREATE TABLE IF NOT EXISTS api_cache (
        cache_key               TEXT PRIMARY KEY,
        provider                TEXT NOT NULL,
        operation               TEXT NOT NULL,
        response_json           TEXT NOT NULL,
        created_at              TEXT NOT NULL,
        expires_at              TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_api_cache_expiry ON api_cache(expires_at)",
    "CREATE INDEX IF NOT EXISTS idx_api_cache_created ON api_cache(created_at)",
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _normalize_utc_iso(ts: str | None) -> str | None:
    """Normalize an ISO-8601 timestamp to fixed-width UTC microseconds for SQLite lexicographic ordering."""
    if ts is None:
        return None
    cleaned = ts.strip()
    if not cleaned:
        return None
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return cleaned
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat(timespec="microseconds")


def _bool_to_int(value: bool | None) -> int | None:
    if value is None:
        return None
    return 1 if value else 0


def _int_to_bool(value: int | None) -> bool | None:
    if value is None:
        return None
    return bool(value)


_REMOVED_LISTING_STATUSES: frozenset[str] = frozenset({"removed", "expired", "relisted"})


def _validate_pagination(limit: int, offset: int = 0) -> None:
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError(f"limit must be an integer >= 1, got {limit!r}")
    if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
        raise ValueError(f"offset must be an integer >= 0, got {offset!r}")


def _parse_red_flags(raw_json: str | None) -> list[RedFlag]:
    if not raw_json:
        return []
    try:
        items = json.loads(raw_json)
    except ValueError:
        return []
    if not isinstance(items, list):
        return []
    out: list[RedFlag] = []
    for item in items:
        if isinstance(item, dict):
            out.append(RedFlag.model_validate(item))
    return out


def _row_to_listing(row: sqlite3.Row) -> Listing:
    return Listing(
        listing_id=row["listing_id"],
        cluster_id=row["cluster_id"],
        portal=row["portal"],
        portal_listing_id=row["portal_listing_id"],
        url=row["url"],
        contract_type=row["contract_type"],
        property_type=row["property_type"],
        status=row["status"],
        title=row["title"],
        description=row["description"],
        price_eur=row["price_eur"],
        initial_price_eur=row["initial_price_eur"],
        condo_fees_monthly=row["condo_fees_monthly"],
        sqm=row["sqm"],
        rooms=row["rooms"],
        bathrooms=row["bathrooms"],
        floor_raw=row["floor_raw"],
        floor_num=row["floor_num"],
        is_top_floor=bool(row["is_top_floor"]),
        has_elevator=_int_to_bool(row["has_elevator"]),
        ape_class=row["ape_class"],
        condition=row["condition"],
        heating_type=row["heating_type"],
        has_balcony=_int_to_bool(row["has_balcony"]),
        has_terrace=_int_to_bool(row["has_terrace"]),
        has_garden=_int_to_bool(row["has_garden"]),
        has_parking=_int_to_bool(row["has_parking"]),
        has_ac=_int_to_bool(row["has_ac"]),
        is_furnished=_int_to_bool(row["is_furnished"]),
        provincia=row["provincia"],
        comune=row["comune"],
        istat_code=row["istat_code"],
        quartiere=row["quartiere"],
        cap=row["cap"],
        address_raw=row["address_raw"],
        lat=row["lat"],
        lon=row["lon"],
        coord_precision=row["coord_precision"],
        is_private_seller=bool(row["is_private_seller"]),
        agency_name=row["agency_name"],
        portal_published_at=row["portal_published_at"],
        photos=json.loads(row["photos_json"] or "[]"),
        red_flags=_parse_red_flags(row["red_flags_json"]),
        raw_payload=json.loads(row["raw_payload_json"] or "{}"),
    )


def _hydrate_cluster_red_flags(listings: Sequence[Listing] | None) -> list[RedFlag]:
    if not listings:
        return []
    return merge_red_flags(
        rf
        for listing in listings
        if listing.status == "active"
        for rf in listing.red_flags
    )


def _row_to_cluster(row: sqlite3.Row, listings: list[Listing] | None = None) -> PropertyCluster:
    min_p = row["min_price_eur"]
    max_p = row["max_price_eur"]
    spread_eur = float(max_p - min_p) if (min_p is not None and max_p is not None and max_p >= min_p) else 0.0
    spread_pct = (spread_eur / min_p * 100.0) if (min_p is not None and min_p > 0 and spread_eur > 0) else 0.0
    dom_days = 0.0
    if row["earliest_seen_at"]:
        try:
            earliest_dt = datetime.fromisoformat(row["earliest_seen_at"])
            if earliest_dt.tzinfo is None:
                earliest_dt = earliest_dt.replace(tzinfo=UTC)
            dom_days = max(0.0, (datetime.now(UTC) - earliest_dt).total_seconds() / 86400.0)
        except ValueError:
            dom_days = 0.0
    return PropertyCluster(
        cluster_id=row["cluster_id"],
        contract_type=row["contract_type"],
        property_type=row["property_type"],
        canonical_title=row["canonical_title"],
        comune=row["comune"],
        provincia=row["provincia"],
        quartiere=row["quartiere"],
        cap=row["cap"],
        canonical_address=row["canonical_address"],
        street_norm=row["street_norm"],
        civic_norm=row["civic_norm"],
        lat=row["lat"],
        lon=row["lon"],
        coord_precision=row["coord_precision"],
        sqm=row["sqm"],
        rooms=row["rooms"],
        bathrooms=row["bathrooms"],
        floor_num=row["floor_num"],
        is_top_floor=bool(row["is_top_floor"]),
        has_elevator=_int_to_bool(row["has_elevator"]),
        ape_class=row["ape_class"],
        heating_type=row["heating_type"],
        condo_fees_monthly=row["condo_fees_monthly"],
        min_price_eur=min_p,
        max_price_eur=max_p,
        initial_min_price=row["initial_min_price"],
        price_spread_eur=round(spread_eur, 2),
        price_spread_pct=round(spread_pct, 2),
        active_listing_cnt=row["active_listing_cnt"],
        agency_cnt=row["agency_cnt"],
        portal_cnt=row["portal_cnt"],
        relisting_cnt=row["relisting_cnt"],
        earliest_seen_at=row["earliest_seen_at"],
        last_seen_at=row["last_seen_at"],
        cluster_dom_days=round(dom_days, 2),
        listings=listings if listings is not None else [],
        relisting_history=json.loads(row["relisting_history_json"] or "[]"),
        possible_duplicates=json.loads(row["possible_duplicates_json"] or "[]"),
        red_flags=_hydrate_cluster_red_flags(listings),
    )


class Database:
    """Async-safe SQLite WAL database using per-op connections and asyncio.Lock + BEGIN IMMEDIATE."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path).expanduser()
        self._write_lock = asyncio.Lock()
        self._thread_write_lock = threading.Lock()
        self._dataset_locks: dict[str, asyncio.Lock] = {}

    def dataset_lock(self, name: str) -> asyncio.Lock:
        """Return a per-dataset single-flight asyncio.Lock (e.g., 'omi_zones:MI', 'seismic_comuni')."""
        lock = self._dataset_locks.get(name)
        if lock is None:
            lock = asyncio.Lock()
            self._dataset_locks[name] = lock
        return lock

    def _connect_op(self) -> sqlite3.Connection:
        """Open a per-operation connection: busy_timeout FIRST, foreign_keys ON, Unicode py_fold."""
        conn = sqlite3.connect(self.db_path, timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.create_function(
            "py_fold",
            1,
            lambda s: fold_italian(str(s)) if s is not None else None,
            deterministic=True,
        )
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    async def init_db(self) -> None:
        """Initialize WAL mode ONCE and create all 11 canonical tables and indexes."""

        def _init_sync() -> None:
            with self._thread_write_lock:
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(self.db_path, timeout=5.0, isolation_level=None)
                try:
                    conn.execute("PRAGMA busy_timeout=5000;")
                    conn.execute("PRAGMA journal_mode=WAL;")
                    conn.execute("PRAGMA foreign_keys=ON;")
                    conn.execute("BEGIN IMMEDIATE;")
                    try:
                        for stmt in SCHEMA_STATEMENTS:
                            conn.execute(stmt)
                        listing_cols = {
                            row[1]
                            for row in conn.execute("PRAGMA table_info(listings)").fetchall()
                        }
                        if "cap" not in listing_cols:
                            conn.execute("ALTER TABLE listings ADD COLUMN cap TEXT")
                        conn.execute("COMMIT;")
                    except Exception:
                        if conn.in_transaction:
                            conn.execute("ROLLBACK;")
                        raise
                finally:
                    conn.close()

        async with self._write_lock:
            await asyncio.to_thread(_init_sync)

    async def _run_read(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        def _exec() -> T:
            conn = self._connect_op()
            try:
                conn.execute("BEGIN;")
                try:
                    return fn(conn)
                finally:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK;")
            finally:
                conn.close()

        return await asyncio.to_thread(_exec)

    async def _run_write(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        def _exec() -> T:
            with self._thread_write_lock:
                conn = self._connect_op()
                try:
                    conn.execute("BEGIN IMMEDIATE;")
                    try:
                        result = fn(conn)
                        conn.execute("COMMIT;")
                        return result
                    except Exception:
                        if conn.in_transaction:
                            conn.execute("ROLLBACK;")
                        raise
                finally:
                    conn.close()

        async with self._write_lock:
            return await asyncio.to_thread(_exec)

    # ------------------------------------------------------------------
    # Unified api_cache (lock-free read, write-locked FIFO + expiry cap)
    # ------------------------------------------------------------------

    async def get_cache(self, cache_key: str) -> Any | None:
        """Lock-free read-only cache lookup. Returns None on miss or expiry."""
        now_iso = _utc_now_iso()

        def _read(conn: sqlite3.Connection) -> Any | None:
            row = conn.execute(
                "SELECT response_json FROM api_cache WHERE cache_key = ? AND expires_at > ?",
                (cache_key, now_iso),
            ).fetchone()
            if row is None:
                return None
            return json.loads(row["response_json"])

        return await self._run_read(_read)

    async def set_cache(
        self,
        cache_key: str,
        provider: str,
        operation: str,
        response_data: Any,
        ttl_seconds: int,
        max_rows: int = API_CACHE_MAX_ROWS,
    ) -> None:
        """Store JSON payload in api_cache, pruning expired rows and enforcing FIFO row cap."""
        _validate_pagination(max_rows)
        now = datetime.now(UTC)
        created_at = now.isoformat(timespec="microseconds")
        expires_at = (now + timedelta(seconds=ttl_seconds)).isoformat(timespec="microseconds")
        payload = json.dumps(response_data, ensure_ascii=False, separators=(",", ":"))

        def _write(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT INTO api_cache (cache_key, provider, operation, response_json, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    provider = excluded.provider,
                    operation = excluded.operation,
                    response_json = excluded.response_json,
                    created_at = excluded.created_at,
                    expires_at = excluded.expires_at
                """,
                (cache_key, provider, operation, payload, created_at, expires_at),
            )
            conn.execute("DELETE FROM api_cache WHERE expires_at <= ?", (created_at,))
            count = conn.execute("SELECT COUNT(*) FROM api_cache").fetchone()[0]
            excess = count - max_rows
            if excess > 0:
                conn.execute(
                    """
                    DELETE FROM api_cache
                    WHERE cache_key IN (
                        SELECT cache_key FROM api_cache
                        ORDER BY created_at ASC, rowid ASC
                        LIMIT ?
                    )
                    """,
                    (excess,),
                )

        await self._run_write(_write)

    async def clear_expired_cache(self) -> int:
        now_iso = _utc_now_iso()

        def _write(conn: sqlite3.Connection) -> int:
            cur = conn.execute("DELETE FROM api_cache WHERE expires_at <= ?", (now_iso,))
            return cur.rowcount

        return await self._run_write(_write)

    # ------------------------------------------------------------------
    # dataset_meta
    # ------------------------------------------------------------------

    async def get_dataset_meta(self, key: str) -> dict[str, str] | None:
        def _read(conn: sqlite3.Connection) -> dict[str, str] | None:
            row = conn.execute(
                "SELECT key, value, updated_at FROM dataset_meta WHERE key = ?",
                (key,),
            ).fetchone()
            return dict(row) if row is not None else None

        return await self._run_read(_read)

    async def set_dataset_meta(self, key: str, value: str) -> None:
        now_iso = _utc_now_iso()

        def _write(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT INTO dataset_meta (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (key, value, now_iso),
            )

        await self._run_write(_write)

    # ------------------------------------------------------------------
    # property_clusters
    # ------------------------------------------------------------------

    async def upsert_cluster(self, cluster: PropertyCluster) -> str:
        now_iso = _utc_now_iso()
        earliest = _normalize_utc_iso(cluster.earliest_seen_at) or now_iso
        last_seen = _normalize_utc_iso(cluster.last_seen_at) or now_iso
        prov_norm = normalize_province_code(cluster.provincia)
        initial_min = (
            cluster.initial_min_price
            if cluster.initial_min_price is not None
            else cluster.min_price_eur
        )

        def _write(conn: sqlite3.Connection) -> str:
            conn.execute(
                """
                INSERT INTO property_clusters (
                    cluster_id, contract_type, property_type, canonical_title, comune, provincia,
                    quartiere, cap, canonical_address, street_norm, civic_norm, lat, lon,
                    coord_precision, sqm, rooms, bathrooms, floor_num, is_top_floor, has_elevator,
                    ape_class, heating_type, condo_fees_monthly, min_price_eur, max_price_eur,
                    initial_min_price, active_listing_cnt, agency_cnt, portal_cnt, relisting_cnt,
                    relisting_history_json, possible_duplicates_json, earliest_seen_at,
                    last_seen_at, created_at, updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                ON CONFLICT(cluster_id) DO UPDATE SET
                    contract_type = excluded.contract_type,
                    property_type = COALESCE(excluded.property_type, property_clusters.property_type),
                    canonical_title = CASE
                        WHEN excluded.canonical_title != '' THEN excluded.canonical_title
                        ELSE property_clusters.canonical_title
                    END,
                    comune = CASE WHEN excluded.comune != '' THEN excluded.comune ELSE property_clusters.comune END,
                    provincia = COALESCE(excluded.provincia, property_clusters.provincia),
                    quartiere = COALESCE(excluded.quartiere, property_clusters.quartiere),
                    cap = COALESCE(excluded.cap, property_clusters.cap),
                    canonical_address = COALESCE(excluded.canonical_address, property_clusters.canonical_address),
                    street_norm = COALESCE(excluded.street_norm, property_clusters.street_norm),
                    civic_norm = COALESCE(excluded.civic_norm, property_clusters.civic_norm),
                    lat = COALESCE(excluded.lat, property_clusters.lat),
                    lon = COALESCE(excluded.lon, property_clusters.lon),
                    coord_precision = CASE
                        WHEN excluded.lat IS NOT NULL AND excluded.lon IS NOT NULL
                        THEN excluded.coord_precision
                        ELSE property_clusters.coord_precision
                    END,
                    sqm = COALESCE(excluded.sqm, property_clusters.sqm),
                    rooms = COALESCE(excluded.rooms, property_clusters.rooms),
                    bathrooms = COALESCE(excluded.bathrooms, property_clusters.bathrooms),
                    floor_num = COALESCE(excluded.floor_num, property_clusters.floor_num),
                    is_top_floor = CASE
                        WHEN excluded.is_top_floor = 1 OR excluded.floor_num IS NOT NULL
                        THEN excluded.is_top_floor
                        ELSE property_clusters.is_top_floor
                    END,
                    has_elevator = COALESCE(excluded.has_elevator, property_clusters.has_elevator),
                    ape_class = COALESCE(excluded.ape_class, property_clusters.ape_class),
                    heating_type = COALESCE(excluded.heating_type, property_clusters.heating_type),
                    condo_fees_monthly = COALESCE(excluded.condo_fees_monthly, property_clusters.condo_fees_monthly),
                    min_price_eur = excluded.min_price_eur,
                    max_price_eur = excluded.max_price_eur,
                    initial_min_price = CASE
                        WHEN excluded.initial_min_price IS NOT NULL
                            AND excluded.earliest_seen_at < property_clusters.earliest_seen_at
                        THEN excluded.initial_min_price
                        ELSE COALESCE(property_clusters.initial_min_price, excluded.initial_min_price)
                    END,
                    active_listing_cnt = excluded.active_listing_cnt,
                    agency_cnt = excluded.agency_cnt,
                    portal_cnt = excluded.portal_cnt,
                    relisting_cnt = excluded.relisting_cnt,
                    relisting_history_json = excluded.relisting_history_json,
                    possible_duplicates_json = excluded.possible_duplicates_json,
                    earliest_seen_at = MIN(property_clusters.earliest_seen_at, excluded.earliest_seen_at),
                    last_seen_at = MAX(property_clusters.last_seen_at, excluded.last_seen_at),
                    updated_at = excluded.updated_at
                """,
                (
                    cluster.cluster_id,
                    cluster.contract_type,
                    cluster.property_type,
                    cluster.canonical_title,
                    cluster.comune,
                    prov_norm,
                    cluster.quartiere,
                    cluster.cap,
                    cluster.canonical_address,
                    cluster.street_norm,
                    cluster.civic_norm,
                    cluster.lat,
                    cluster.lon,
                    cluster.coord_precision,
                    cluster.sqm,
                    cluster.rooms,
                    cluster.bathrooms,
                    cluster.floor_num,
                    1 if cluster.is_top_floor else 0,
                    _bool_to_int(cluster.has_elevator),
                    cluster.ape_class,
                    cluster.heating_type,
                    cluster.condo_fees_monthly,
                    cluster.min_price_eur,
                    cluster.max_price_eur,
                    initial_min,
                    cluster.active_listing_cnt,
                    cluster.agency_cnt,
                    cluster.portal_cnt,
                    cluster.relisting_cnt,
                    json.dumps(cluster.relisting_history, ensure_ascii=False),
                    json.dumps(cluster.possible_duplicates, ensure_ascii=False),
                    earliest,
                    last_seen,
                    now_iso,
                    now_iso,
                ),
            )
            return cluster.cluster_id

        return await self._run_write(_write)

    async def get_cluster(
        self,
        cluster_id: str,
        include_listings: bool = True,
    ) -> PropertyCluster | None:
        def _read(conn: sqlite3.Connection) -> PropertyCluster | None:
            row = conn.execute(
                "SELECT * FROM property_clusters WHERE cluster_id = ?",
                (cluster_id,),
            ).fetchone()
            if row is None:
                return None
            listings: list[Listing] = []
            if include_listings:
                lrows = conn.execute(
                    "SELECT * FROM listings WHERE cluster_id = ? ORDER BY listing_id ASC",
                    (cluster_id,),
                ).fetchall()
                listings = [_row_to_listing(r) for r in lrows]
            return _row_to_cluster(row, listings=listings)

        return await self._run_read(_read)

    async def list_clusters(
        self,
        *,
        comune: str | None = None,
        provincia: str | None = None,
        contract_type: str | None = None,
        min_price: float | None = None,
        max_price: float | None = None,
        active_only: bool = False,
        include_listings: bool = True,
        limit: int = 100,
        offset: int = 0,
    ) -> list[PropertyCluster]:
        _validate_pagination(limit, offset)

        def _read(conn: sqlite3.Connection) -> list[PropertyCluster]:
            clauses: list[str] = []
            params: list[Any] = []
            if comune and comune.strip():
                clauses.append("py_fold(comune) = ?")
                params.append(fold_italian(comune))
            prov_norm = normalize_province_code(provincia)
            if prov_norm:
                clauses.append("upper(provincia) = ?")
                params.append(prov_norm)
            if contract_type and contract_type.strip():
                clauses.append("contract_type = ?")
                params.append(contract_type.strip())
            if min_price is not None:
                clauses.append("min_price_eur >= ?")
                params.append(min_price)
            if max_price is not None:
                clauses.append("min_price_eur <= ?")
                params.append(max_price)
            if active_only:
                clauses.append("active_listing_cnt > 0")

            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            params.extend((limit, offset))
            rows = conn.execute(
                f"SELECT * FROM property_clusters {where} ORDER BY updated_at DESC, cluster_id ASC LIMIT ? OFFSET ?",
                params,
            ).fetchall()

            result: list[PropertyCluster] = []
            for row in rows:
                listings: list[Listing] = []
                if include_listings:
                    lrows = conn.execute(
                        "SELECT * FROM listings WHERE cluster_id = ? ORDER BY listing_id ASC",
                        (row["cluster_id"],),
                    ).fetchall()
                    listings = [_row_to_listing(r) for r in lrows]
                result.append(_row_to_cluster(row, listings=listings))
            return result

        return await self._run_read(_read)

    async def delete_cluster(self, cluster_id: str) -> bool:
        def _write(conn: sqlite3.Connection) -> bool:
            cur = conn.execute("DELETE FROM property_clusters WHERE cluster_id = ?", (cluster_id,))
            return cur.rowcount > 0

        return await self._run_write(_write)

    # ------------------------------------------------------------------
    # listings & listing_snapshots
    # ------------------------------------------------------------------

    async def upsert_listing(
        self,
        listing: Listing,
        *,
        street_norm: str | None = None,
        civic_norm: str | None = None,
        red_flags: list[RedFlag] | None = None,
    ) -> int:
        now_iso = _utc_now_iso()
        prov_norm = normalize_province_code(listing.provincia)
        published_at = _normalize_utc_iso(listing.portal_published_at)
        photos_json = json.dumps(listing.photos, ensure_ascii=False)
        raw_json = json.dumps(listing.raw_payload, ensure_ascii=False)
        effective_rf = (
            red_flags
            if red_flags is not None
            else (listing.red_flags if listing.red_flags else None)
        )
        rf_json = (
            json.dumps([rf.model_dump() for rf in effective_rf], ensure_ascii=False)
            if effective_rf is not None
            else None
        )
        initial_price = (
            listing.initial_price_eur
            if listing.initial_price_eur is not None
            else listing.price_eur
        )
        initial_removed_at = now_iso if listing.status in ("removed", "expired") else None

        def _write(conn: sqlite3.Connection) -> int:
            existing = conn.execute(
                "SELECT listing_id, red_flags_json FROM listings WHERE portal = ? AND portal_listing_id = ?",
                (listing.portal, listing.portal_listing_id),
            ).fetchone()
            final_rf_json = (
                rf_json
                if rf_json is not None
                else (existing["red_flags_json"] if existing is not None else "[]")
            )
            conn.execute(
                """
                INSERT INTO listings (
                    portal, portal_listing_id, url, cluster_id, contract_type, property_type,
                    status, title, description, price_eur, initial_price_eur, condo_fees_monthly,
                    sqm, rooms, bathrooms, floor_raw, floor_num, is_top_floor, has_elevator,
                    ape_class, condition, heating_type, has_balcony, has_terrace, has_garden,
                    has_parking, has_ac, is_furnished, provincia, comune, istat_code, quartiere,
                    cap, address_raw, street_norm, civic_norm, lat, lon, coord_precision,
                    is_private_seller, agency_name, portal_published_at, photos_json,
                    red_flags_json, raw_payload_json, first_seen_at, last_seen_at, removed_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?
                )
                ON CONFLICT(portal, portal_listing_id) DO UPDATE SET
                    url = excluded.url,
                    cluster_id = COALESCE(excluded.cluster_id, listings.cluster_id),
                    contract_type = excluded.contract_type,
                    property_type = excluded.property_type,
                    status = excluded.status,
                    title = CASE WHEN excluded.title != '' THEN excluded.title ELSE listings.title END,
                    description = CASE WHEN excluded.description != '' THEN excluded.description ELSE listings.description END,
                    price_eur = COALESCE(excluded.price_eur, listings.price_eur),
                    initial_price_eur = COALESCE(listings.initial_price_eur, excluded.initial_price_eur),
                    condo_fees_monthly = COALESCE(excluded.condo_fees_monthly, listings.condo_fees_monthly),
                    sqm = COALESCE(excluded.sqm, listings.sqm),
                    rooms = COALESCE(excluded.rooms, listings.rooms),
                    bathrooms = COALESCE(excluded.bathrooms, listings.bathrooms),
                    floor_raw = COALESCE(excluded.floor_raw, listings.floor_raw),
                    floor_num = COALESCE(excluded.floor_num, listings.floor_num),
                    is_top_floor = CASE
                        WHEN excluded.is_top_floor = 1
                            OR excluded.floor_raw IS NOT NULL
                            OR excluded.floor_num IS NOT NULL
                        THEN excluded.is_top_floor
                        ELSE listings.is_top_floor
                    END,
                    has_elevator = COALESCE(excluded.has_elevator, listings.has_elevator),
                    ape_class = COALESCE(excluded.ape_class, listings.ape_class),
                    condition = COALESCE(excluded.condition, listings.condition),
                    heating_type = COALESCE(excluded.heating_type, listings.heating_type),
                    has_balcony = COALESCE(excluded.has_balcony, listings.has_balcony),
                    has_terrace = COALESCE(excluded.has_terrace, listings.has_terrace),
                    has_garden = COALESCE(excluded.has_garden, listings.has_garden),
                    has_parking = COALESCE(excluded.has_parking, listings.has_parking),
                    has_ac = COALESCE(excluded.has_ac, listings.has_ac),
                    is_furnished = COALESCE(excluded.is_furnished, listings.is_furnished),
                    provincia = COALESCE(excluded.provincia, listings.provincia),
                    comune = COALESCE(excluded.comune, listings.comune),
                    istat_code = COALESCE(excluded.istat_code, listings.istat_code),
                    quartiere = COALESCE(excluded.quartiere, listings.quartiere),
                    cap = COALESCE(excluded.cap, listings.cap),
                    address_raw = COALESCE(excluded.address_raw, listings.address_raw),
                    street_norm = COALESCE(excluded.street_norm, listings.street_norm),
                    civic_norm = COALESCE(excluded.civic_norm, listings.civic_norm),
                    lat = COALESCE(excluded.lat, listings.lat),
                    lon = COALESCE(excluded.lon, listings.lon),
                    coord_precision = CASE
                        WHEN excluded.lat IS NOT NULL AND excluded.lon IS NOT NULL
                        THEN excluded.coord_precision
                        ELSE listings.coord_precision
                    END,
                    is_private_seller = excluded.is_private_seller,
                    agency_name = COALESCE(excluded.agency_name, listings.agency_name),
                    portal_published_at = COALESCE(excluded.portal_published_at, listings.portal_published_at),
                    photos_json = CASE WHEN excluded.photos_json != '[]' THEN excluded.photos_json ELSE listings.photos_json END,
                    red_flags_json = excluded.red_flags_json,
                    raw_payload_json = CASE WHEN excluded.raw_payload_json != '{}' THEN excluded.raw_payload_json ELSE listings.raw_payload_json END,
                    last_seen_at = excluded.last_seen_at,
                    removed_at = CASE
                        WHEN excluded.status = 'active' THEN NULL
                        WHEN excluded.status IN ('removed', 'expired')
                        THEN COALESCE(listings.removed_at, excluded.last_seen_at)
                        ELSE listings.removed_at
                    END
                """,
                (
                    listing.portal,
                    listing.portal_listing_id,
                    listing.url,
                    listing.cluster_id,
                    listing.contract_type,
                    listing.property_type,
                    listing.status,
                    listing.title,
                    listing.description,
                    listing.price_eur,
                    initial_price,
                    listing.condo_fees_monthly,
                    listing.sqm,
                    listing.rooms,
                    listing.bathrooms,
                    listing.floor_raw,
                    listing.floor_num,
                    1 if listing.is_top_floor else 0,
                    _bool_to_int(listing.has_elevator),
                    listing.ape_class,
                    listing.condition,
                    listing.heating_type,
                    _bool_to_int(listing.has_balcony),
                    _bool_to_int(listing.has_terrace),
                    _bool_to_int(listing.has_garden),
                    _bool_to_int(listing.has_parking),
                    _bool_to_int(listing.has_ac),
                    _bool_to_int(listing.is_furnished),
                    prov_norm,
                    listing.comune,
                    listing.istat_code,
                    listing.quartiere,
                    listing.cap,
                    listing.address_raw,
                    street_norm,
                    civic_norm,
                    listing.lat,
                    listing.lon,
                    listing.coord_precision,
                    1 if listing.is_private_seller else 0,
                    listing.agency_name,
                    published_at,
                    photos_json,
                    final_rf_json,
                    raw_json,
                    now_iso,
                    now_iso,
                    initial_removed_at,
                ),
            )
            row = conn.execute(
                "SELECT listing_id FROM listings WHERE portal = ? AND portal_listing_id = ?",
                (listing.portal, listing.portal_listing_id),
            ).fetchone()
            return int(row["listing_id"])

        return await self._run_write(_write)

    async def get_listing(self, listing_id: int) -> Listing | None:
        def _read(conn: sqlite3.Connection) -> Listing | None:
            row = conn.execute(
                "SELECT * FROM listings WHERE listing_id = ?",
                (listing_id,),
            ).fetchone()
            return _row_to_listing(row) if row is not None else None

        return await self._run_read(_read)

    async def get_listing_by_portal_id(
        self,
        portal: str,
        portal_listing_id: str,
    ) -> dict[str, Any] | None:
        portal_norm = portal.strip().lower()
        pid_norm = portal_listing_id.strip()

        def _read(conn: sqlite3.Connection) -> dict[str, Any] | None:
            row = conn.execute(
                "SELECT * FROM listings WHERE portal = ? AND portal_listing_id = ?",
                (portal_norm, pid_norm),
            ).fetchone()
            return dict(row) if row is not None else None

        return await self._run_read(_read)

    async def list_listings(
        self,
        *,
        status: str | None = None,
        statuses: Sequence[str] | None = None,
        contract_type: str | None = None,
        cluster_id: str | None = None,
        portal: str | None = None,
        comune: str | None = None,
        limit: int = 500,
        offset: int = 0,
    ) -> list[Listing]:
        _validate_pagination(limit, offset)

        def _read(conn: sqlite3.Connection) -> list[Listing]:
            clauses: list[str] = []
            params: list[Any] = []
            if statuses:
                clean_statuses = [s.strip() for s in statuses if s and s.strip()]
                if clean_statuses:
                    placeholders = ", ".join("?" for _ in clean_statuses)
                    clauses.append(f"status IN ({placeholders})")
                    params.extend(clean_statuses)
            elif status and status.strip():
                clauses.append("status = ?")
                params.append(status.strip())
            if contract_type and contract_type.strip():
                clauses.append("contract_type = ?")
                params.append(contract_type.strip())
            if cluster_id and cluster_id.strip():
                clauses.append("cluster_id = ?")
                params.append(cluster_id.strip())
            if portal and portal.strip():
                clauses.append("portal = ?")
                params.append(portal.strip().lower())
            if comune and comune.strip():
                clauses.append("py_fold(comune) = ?")
                params.append(fold_italian(comune))
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            params.extend((limit, offset))
            rows = conn.execute(
                f"SELECT * FROM listings {where} ORDER BY last_seen_at DESC, listing_id ASC LIMIT ? OFFSET ?",
                params,
            ).fetchall()
            return [_row_to_listing(r) for r in rows]

        return await self._run_read(_read)

    async def update_listing_cluster(self, listing_id: int, cluster_id: str) -> None:
        def _write(conn: sqlite3.Connection) -> None:
            conn.execute(
                "UPDATE listings SET cluster_id = ? WHERE listing_id = ?",
                (cluster_id, listing_id),
            )

        await self._run_write(_write)

    async def mark_listing_removed(
        self,
        *,
        listing_id: int | None = None,
        portal: str | None = None,
        portal_listing_id: str | None = None,
        status: str = "removed",
    ) -> bool:
        if status not in _REMOVED_LISTING_STATUSES:
            raise ValueError(
                f"mark_listing_removed status must be one of ('removed', 'expired', 'relisted'), got {status!r}"
            )
        now_iso = _utc_now_iso()

        def _write(conn: sqlite3.Connection) -> bool:
            if listing_id is not None:
                cur = conn.execute(
                    "UPDATE listings SET status = ?, removed_at = COALESCE(removed_at, ?), last_seen_at = ? "
                    "WHERE listing_id = ?",
                    (status, now_iso, now_iso, listing_id),
                )
                return cur.rowcount > 0
            if portal and portal.strip() and portal_listing_id and portal_listing_id.strip():
                portal_norm = portal.strip().lower()
                pid_norm = portal_listing_id.strip()
                cur = conn.execute(
                    "UPDATE listings SET status = ?, removed_at = COALESCE(removed_at, ?), last_seen_at = ? "
                    "WHERE portal = ? AND portal_listing_id = ?",
                    (status, now_iso, now_iso, portal_norm, pid_norm),
                )
                return cur.rowcount > 0
            raise ValueError("Provide listing_id or (portal, portal_listing_id)")

        return await self._run_write(_write)

    async def add_listing_snapshot(
        self,
        *,
        listing_id: int,
        price_eur: float | None,
        prev_price_eur: float | None,
        condo_fees_monthly: float | None,
        status: str,
        content_hash: str | None = None,
    ) -> int:
        now_iso = _utc_now_iso()
        delta_eur: float | None = None
        delta_pct: float | None = None
        if price_eur is not None and prev_price_eur is not None:
            delta_eur = round(price_eur - prev_price_eur, 2)
            if prev_price_eur > 0:
                delta_pct = round((delta_eur / prev_price_eur) * 100.0, 2)

        def _write(conn: sqlite3.Connection) -> int:
            cur = conn.execute(
                """
                INSERT INTO listing_snapshots (
                    listing_id, observed_at, price_eur, prev_price_eur,
                    price_delta_eur, price_delta_pct, condo_fees_monthly, status, content_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    listing_id,
                    now_iso,
                    price_eur,
                    prev_price_eur,
                    delta_eur,
                    delta_pct,
                    condo_fees_monthly,
                    status,
                    content_hash,
                ),
            )
            lastrowid = cur.lastrowid
            if lastrowid is None:
                raise RuntimeError("Failed to retrieve snapshot_id after inserting listing_snapshot")
            return int(lastrowid)

        return await self._run_write(_write)

    async def get_listing_snapshots(self, listing_id: int) -> list[dict[str, Any]]:
        def _read(conn: sqlite3.Connection) -> list[dict[str, Any]]:
            rows = conn.execute(
                "SELECT * FROM listing_snapshots WHERE listing_id = ? ORDER BY observed_at ASC, snapshot_id ASC",
                (listing_id,),
            ).fetchall()
            return [dict(r) for r in rows]

        return await self._run_read(_read)

    async def list_price_drops(
        self,
        limit: int = 50,
        offset: int = 0,
        *,
        comune: str | None = None,
        provincia: str | None = None,
        contract_type: str | None = None,
        min_price: float | None = None,
        max_price: float | None = None,
    ) -> list[dict[str, Any]]:
        _validate_pagination(limit, offset)

        def _read(conn: sqlite3.Connection) -> list[dict[str, Any]]:
            clauses: list[str] = ["s.price_delta_eur IS NOT NULL", "s.price_delta_eur < 0"]
            params: list[Any] = []
            if comune and comune.strip():
                clauses.append("py_fold(l.comune) = ?")
                params.append(fold_italian(comune))
            prov_norm = normalize_province_code(provincia)
            if prov_norm:
                clauses.append("upper(l.provincia) = ?")
                params.append(prov_norm)
            if contract_type and contract_type.strip():
                clauses.append("l.contract_type = ?")
                params.append(contract_type.strip())
            if min_price is not None:
                clauses.append("COALESCE(s.price_eur, l.price_eur) >= ?")
                params.append(min_price)
            if max_price is not None:
                clauses.append("COALESCE(s.price_eur, l.price_eur) <= ?")
                params.append(max_price)

            where = " AND ".join(clauses)
            params.extend((limit, offset))
            rows = conn.execute(
                f"""
                SELECT s.*, l.portal, l.portal_listing_id, l.cluster_id, l.title, l.url,
                       l.comune, l.provincia, l.contract_type
                FROM listing_snapshots s
                JOIN listings l ON l.listing_id = s.listing_id
                WHERE {where}
                ORDER BY s.observed_at DESC, s.snapshot_id DESC
                LIMIT ? OFFSET ?
                """,
                params,
            ).fetchall()
            return [dict(r) for r in rows]

        return await self._run_read(_read)

    # ------------------------------------------------------------------
    # cluster_matches (idempotent canonical pair upsert, preserves user overrides)
    # ------------------------------------------------------------------

    async def upsert_cluster_match(
        self,
        cluster_id: str,
        listing_id_1: int,
        listing_id_2: int,
        confidence: float,
        match_type: str,
        signals: Mapping[str, Any],
        *,
        force_user_override: bool = False,
    ) -> None:
        if listing_id_1 == listing_id_2:
            raise ValueError("Cannot create a cluster match between a listing and itself")
        id_a, id_b = (listing_id_1, listing_id_2) if listing_id_1 < listing_id_2 else (listing_id_2, listing_id_1)
        now_iso = _utc_now_iso()
        signals_json = json.dumps(dict(signals), ensure_ascii=False)

        def _write(conn: sqlite3.Connection) -> None:
            if force_user_override:
                conn.execute(
                    """
                    INSERT INTO cluster_matches (
                        cluster_id, listing_id_a, listing_id_b, confidence,
                        match_type, signals_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(listing_id_a, listing_id_b) DO UPDATE SET
                        cluster_id = excluded.cluster_id,
                        confidence = excluded.confidence,
                        match_type = excluded.match_type,
                        signals_json = excluded.signals_json,
                        created_at = excluded.created_at
                    """,
                    (cluster_id, id_a, id_b, confidence, match_type, signals_json, now_iso),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO cluster_matches (
                        cluster_id, listing_id_a, listing_id_b, confidence,
                        match_type, signals_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(listing_id_a, listing_id_b) DO UPDATE SET
                        cluster_id = excluded.cluster_id,
                        confidence = excluded.confidence,
                        match_type = excluded.match_type,
                        signals_json = excluded.signals_json,
                        created_at = excluded.created_at
                    WHERE cluster_matches.match_type NOT IN ('user_confirmed', 'user_split')
                    """,
                    (cluster_id, id_a, id_b, confidence, match_type, signals_json, now_iso),
                )

        await self._run_write(_write)

    async def get_cluster_matches(self, cluster_id: str) -> list[dict[str, Any]]:
        def _read(conn: sqlite3.Connection) -> list[dict[str, Any]]:
            rows = conn.execute(
                """
                SELECT DISTINCT cm.*
                FROM cluster_matches cm
                LEFT JOIN listings la ON la.listing_id = cm.listing_id_a
                LEFT JOIN listings lb ON lb.listing_id = cm.listing_id_b
                WHERE cm.cluster_id = ?
                   OR la.cluster_id = ?
                   OR lb.cluster_id = ?
                ORDER BY cm.confidence DESC, cm.match_id ASC
                """,
                (cluster_id, cluster_id, cluster_id),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                item["signals"] = json.loads(item.pop("signals_json") or "{}")
                out.append(item)
            return out

        return await self._run_read(_read)

    async def list_user_match_overrides(self) -> list[dict[str, Any]]:
        """Return all user_split / user_confirmed cluster_matches pairs in a single query."""

        def _read(conn: sqlite3.Connection) -> list[dict[str, Any]]:
            rows = conn.execute(
                """
                SELECT listing_id_a, listing_id_b, match_type
                FROM cluster_matches
                WHERE match_type IN ('user_split', 'user_confirmed')
                """
            ).fetchall()
            return [dict(r) for r in rows]

        return await self._run_read(_read)

    # ------------------------------------------------------------------
    # buyer_profiles
    # ------------------------------------------------------------------

    async def upsert_buyer_profile(self, profile: BuyerProfile) -> BuyerProfile:
        now_iso = _utc_now_iso()

        def _write(conn: sqlite3.Connection) -> BuyerProfile:
            if profile.is_default:
                conn.execute(
                    "UPDATE buyer_profiles SET is_default = 0 WHERE contract_type = ? AND profile_id != ?",
                    (profile.contract_type, profile.profile_id),
                )
            conn.execute(
                """
                INSERT INTO buyer_profiles (
                    profile_id, name, contract_type, is_default, hard_rules_json,
                    soft_weights_json, commute_pois_json, financial_ctx_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(profile_id) DO UPDATE SET
                    name = excluded.name,
                    contract_type = excluded.contract_type,
                    is_default = excluded.is_default,
                    hard_rules_json = excluded.hard_rules_json,
                    soft_weights_json = excluded.soft_weights_json,
                    commute_pois_json = excluded.commute_pois_json,
                    financial_ctx_json = excluded.financial_ctx_json,
                    updated_at = excluded.updated_at
                """,
                (
                    profile.profile_id,
                    profile.name,
                    profile.contract_type,
                    1 if profile.is_default else 0,
                    json.dumps(profile.hard_rules, ensure_ascii=False),
                    json.dumps(profile.soft_weights, ensure_ascii=False),
                    json.dumps(profile.commute_pois, ensure_ascii=False),
                    json.dumps(profile.financial_ctx, ensure_ascii=False),
                    profile.created_at or now_iso,
                    now_iso,
                ),
            )
            row = conn.execute(
                "SELECT * FROM buyer_profiles WHERE profile_id = ?",
                (profile.profile_id,),
            ).fetchone()
            return self._row_to_profile(row)

        return await self._run_write(_write)

    @staticmethod
    def _row_to_profile(row: sqlite3.Row) -> BuyerProfile:
        return BuyerProfile(
            profile_id=row["profile_id"],
            name=row["name"],
            contract_type=row["contract_type"],
            is_default=bool(row["is_default"]),
            hard_rules=json.loads(row["hard_rules_json"] or "{}"),
            soft_weights=json.loads(row["soft_weights_json"] or "{}"),
            commute_pois=json.loads(row["commute_pois_json"] or "[]"),
            financial_ctx=json.loads(row["financial_ctx_json"] or "{}"),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    async def get_buyer_profile(self, profile_id: str) -> BuyerProfile | None:
        def _read(conn: sqlite3.Connection) -> BuyerProfile | None:
            row = conn.execute(
                "SELECT * FROM buyer_profiles WHERE profile_id = ?",
                (profile_id,),
            ).fetchone()
            return self._row_to_profile(row) if row is not None else None

        return await self._run_read(_read)

    async def get_default_buyer_profile(self, contract_type: str | None = None) -> BuyerProfile | None:
        def _read(conn: sqlite3.Connection) -> BuyerProfile | None:
            if contract_type and contract_type.strip():
                row = conn.execute(
                    "SELECT * FROM buyer_profiles WHERE is_default = 1 AND contract_type = ? LIMIT 1",
                    (contract_type.strip(),),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM buyer_profiles WHERE is_default = 1 ORDER BY updated_at DESC LIMIT 1"
                ).fetchone()
            return self._row_to_profile(row) if row is not None else None

        return await self._run_read(_read)

    async def list_buyer_profiles(self) -> list[BuyerProfile]:
        def _read(conn: sqlite3.Connection) -> list[BuyerProfile]:
            rows = conn.execute(
                "SELECT * FROM buyer_profiles ORDER BY is_default DESC, updated_at DESC"
            ).fetchall()
            return [self._row_to_profile(r) for r in rows]

        return await self._run_read(_read)

    async def delete_buyer_profile(self, profile_id: str) -> bool:
        def _write(conn: sqlite3.Connection) -> bool:
            cur = conn.execute("DELETE FROM buyer_profiles WHERE profile_id = ?", (profile_id,))
            return cur.rowcount > 0

        return await self._run_write(_write)

    # ------------------------------------------------------------------
    # shortlist_items
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_shortlist(row: sqlite3.Row) -> ShortlistItem:
        return ShortlistItem(
            cluster_id=row["cluster_id"],
            status=row["status"],
            user_rating=row["user_rating"],
            rejection_reason=row["rejection_reason"],
            notes=row["notes"],
            visit_checklist=json.loads(row["visit_checklist_json"] or "{}"),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    async def upsert_shortlist_item(self, item: ShortlistItem) -> ShortlistItem:
        now_iso = _utc_now_iso()

        def _write(conn: sqlite3.Connection) -> ShortlistItem:
            conn.execute(
                """
                INSERT INTO shortlist_items (
                    cluster_id, status, user_rating, rejection_reason,
                    notes, visit_checklist_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cluster_id) DO UPDATE SET
                    status = excluded.status,
                    user_rating = COALESCE(excluded.user_rating, shortlist_items.user_rating),
                    rejection_reason = COALESCE(excluded.rejection_reason, shortlist_items.rejection_reason),
                    notes = COALESCE(excluded.notes, shortlist_items.notes),
                    visit_checklist_json = excluded.visit_checklist_json,
                    updated_at = excluded.updated_at
                """,
                (
                    item.cluster_id,
                    item.status,
                    item.user_rating,
                    item.rejection_reason,
                    item.notes,
                    json.dumps(item.visit_checklist, ensure_ascii=False),
                    item.created_at or now_iso,
                    now_iso,
                ),
            )
            row = conn.execute(
                "SELECT * FROM shortlist_items WHERE cluster_id = ?",
                (item.cluster_id,),
            ).fetchone()
            return self._row_to_shortlist(row)

        return await self._run_write(_write)

    async def get_shortlist_item(self, cluster_id: str) -> ShortlistItem | None:
        def _read(conn: sqlite3.Connection) -> ShortlistItem | None:
            row = conn.execute(
                "SELECT * FROM shortlist_items WHERE cluster_id = ?",
                (cluster_id,),
            ).fetchone()
            return self._row_to_shortlist(row) if row is not None else None

        return await self._run_read(_read)

    async def list_shortlist_items(
        self,
        status: str | None = None,
        *,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[ShortlistItem]:
        if limit is not None:
            _validate_pagination(limit, offset)
        elif not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise ValueError(f"offset must be an integer >= 0, got {offset!r}")

        def _read(conn: sqlite3.Connection) -> list[ShortlistItem]:
            clauses: list[str] = []
            params: list[Any] = []
            if status and status.strip():
                clauses.append("status = ?")
                params.append(status.strip())
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            if limit is not None:
                sql = f"SELECT * FROM shortlist_items {where} ORDER BY updated_at DESC, cluster_id ASC LIMIT ? OFFSET ?"
                params.extend((limit, offset))
            elif offset > 0:
                sql = f"SELECT * FROM shortlist_items {where} ORDER BY updated_at DESC, cluster_id ASC LIMIT -1 OFFSET ?"
                params.append(offset)
            else:
                sql = f"SELECT * FROM shortlist_items {where} ORDER BY updated_at DESC, cluster_id ASC"
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_shortlist(r) for r in rows]

        return await self._run_read(_read)

    async def delete_shortlist_item(self, cluster_id: str) -> bool:
        def _write(conn: sqlite3.Connection) -> bool:
            cur = conn.execute("DELETE FROM shortlist_items WHERE cluster_id = ?", (cluster_id,))
            return cur.rowcount > 0

        return await self._run_write(_write)

    async def migrate_shortlist_item(self, old_cluster_id: str, new_cluster_id: str) -> bool:
        """Atomically migrate shortlist_items row from old_cluster_id to new_cluster_id.

        Preserves any existing shortlist entry on new_cluster_id.
        """
        if old_cluster_id == new_cluster_id:
            return False

        def _write(conn: sqlite3.Connection) -> bool:
            old_row = conn.execute(
                "SELECT 1 FROM shortlist_items WHERE cluster_id = ?",
                (old_cluster_id,),
            ).fetchone()
            if old_row is None:
                return False
            target_row = conn.execute(
                "SELECT 1 FROM shortlist_items WHERE cluster_id = ?",
                (new_cluster_id,),
            ).fetchone()
            if target_row is not None:
                conn.execute(
                    "DELETE FROM shortlist_items WHERE cluster_id = ?",
                    (old_cluster_id,),
                )
                return False
            cur = conn.execute(
                "UPDATE shortlist_items SET cluster_id = ? WHERE cluster_id = ?",
                (new_cluster_id, old_cluster_id),
            )
            return cur.rowcount > 0

        return await self._run_write(_write)

    # ------------------------------------------------------------------
    # seismic_comuni
    # ------------------------------------------------------------------

    async def replace_seismic_comuni(
        self,
        rows: Iterable[Mapping[str, Any]],
        source_version: str,
    ) -> int:
        now_iso = _utc_now_iso()
        batch: list[tuple[Any, ...]] = []
        for r in rows:
            cod = normalize_istat_code(r.get("cod_istat"))
            if not cod:
                continue
            batch.append(
                (
                    cod,
                    str(r["comune"]).strip(),
                    str(r["provincia"]).strip().upper(),
                    str(r["zona_sismica"]).strip(),
                    float(r["ag_max"]) if r.get("ag_max") not in (None, "") else None,
                    str(r.get("source_version") or source_version),
                )
            )
        if not batch:
            raise ValueError("Refusing to replace seismic_comuni dataset with empty row batch.")

        def _write(conn: sqlite3.Connection) -> int:
            conn.execute("DELETE FROM seismic_comuni")
            conn.executemany(
                """
                INSERT OR REPLACE INTO seismic_comuni (
                    cod_istat, comune, provincia, zona_sismica, ag_max, source_version
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                batch,
            )
            conn.execute(
                """
                INSERT INTO dataset_meta (key, value, updated_at)
                VALUES ('seismic_comuni', ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (source_version, now_iso),
            )
            return len(batch)

        return await self._run_write(_write)

    async def get_seismic_by_istat(self, cod_istat: str) -> dict[str, Any] | None:
        code = normalize_istat_code(cod_istat)
        if not code:
            return None

        def _read(conn: sqlite3.Connection) -> dict[str, Any] | None:
            row = conn.execute(
                "SELECT * FROM seismic_comuni WHERE cod_istat = ?",
                (code,),
            ).fetchone()
            return dict(row) if row is not None else None

        return await self._run_read(_read)

    async def find_seismic_by_comune(
        self,
        comune: str,
        provincia: str | None = None,
    ) -> dict[str, Any] | None:
        name = comune.strip()
        if not name:
            return None
        folded_name = fold_italian(name)
        prov_norm = normalize_province_code(provincia)

        def _read(conn: sqlite3.Connection) -> dict[str, Any] | None:
            if prov_norm:
                row = conn.execute(
                    "SELECT * FROM seismic_comuni WHERE py_fold(comune) = ? AND upper(provincia) = ? LIMIT 1",
                    (folded_name, prov_norm),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM seismic_comuni WHERE py_fold(comune) = ? LIMIT 1",
                    (folded_name,),
                ).fetchone()
            return dict(row) if row is not None else None

        return await self._run_read(_read)

    async def count_seismic_comuni(self) -> int:
        def _read(conn: sqlite3.Connection) -> int:
            return int(conn.execute("SELECT COUNT(*) FROM seismic_comuni").fetchone()[0])

        return await self._run_read(_read)

    # ------------------------------------------------------------------
    # omi_zones
    # ------------------------------------------------------------------

    async def replace_omi_zones_for_province(
        self,
        prov_omi: str,
        semestre: str,
        zones: Iterable[Mapping[str, Any]],
    ) -> int:
        now_iso = _utc_now_iso()
        prov = prov_omi.strip().upper()
        batch = [
            (
                str(z["codice_catastale"]).strip().upper(),
                str(z["zona"]).strip().upper(),
                prov,
                z.get("comune"),
                z.get("fascia"),
                z.get("descrizione"),
                z.get("link_zona"),
                semestre,
                float(z["min_lat"]),
                float(z["max_lat"]),
                float(z["min_lon"]),
                float(z["max_lon"]),
                z["geometry_json"]
                if isinstance(z["geometry_json"], str)
                else json.dumps(z["geometry_json"], separators=(",", ":")),
            )
            for z in zones
        ]
        if not batch:
            raise ValueError(
                f"Refusing to replace omi_zones dataset for province {prov!r} with empty row batch."
            )

        def _write(conn: sqlite3.Connection) -> int:
            conn.execute("DELETE FROM omi_zones WHERE prov_omi = ?", (prov,))
            conn.executemany(
                """
                INSERT OR REPLACE INTO omi_zones (
                    codice_catastale, zona, prov_omi, comune, fascia, descrizione,
                    link_zona, semestre, min_lat, max_lat, min_lon, max_lon, geometry_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                batch,
            )
            if prov == "MI":
                conn.execute("DELETE FROM dataset_meta WHERE key = 'omi_zones:F205_ckan'")
            conn.execute(
                """
                INSERT INTO dataset_meta (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (f"omi_zones:{prov}", semestre, now_iso),
            )
            return len(batch)

        return await self._run_write(_write)

    async def replace_omi_zones_for_comune(
        self,
        codice_catastale: str,
        prov_omi: str,
        semestre: str,
        zones: Iterable[Mapping[str, Any]],
        *,
        meta_key: str | None = None,
    ) -> int:
        """Replace OMI zone polygons for a single municipality without wiping other municipalities in prov_omi."""
        now_iso = _utc_now_iso()
        cod_cat = codice_catastale.strip().upper()
        prov = prov_omi.strip().upper()
        effective_meta_key = meta_key or f"omi_zones:{cod_cat}"
        batch = [
            (
                str(z.get("codice_catastale") or cod_cat).strip().upper(),
                str(z["zona"]).strip().upper(),
                prov,
                z.get("comune"),
                z.get("fascia"),
                z.get("descrizione"),
                z.get("link_zona"),
                semestre,
                float(z["min_lat"]),
                float(z["max_lat"]),
                float(z["min_lon"]),
                float(z["max_lon"]),
                z["geometry_json"]
                if isinstance(z["geometry_json"], str)
                else json.dumps(z["geometry_json"], separators=(",", ":")),
            )
            for z in zones
        ]
        if not batch:
            raise ValueError(
                f"Refusing to replace omi_zones dataset for comune {cod_cat!r} with empty row batch."
            )

        def _write(conn: sqlite3.Connection) -> int:
            conn.execute("DELETE FROM omi_zones WHERE codice_catastale = ?", (cod_cat,))
            conn.executemany(
                """
                INSERT OR REPLACE INTO omi_zones (
                    codice_catastale, zona, prov_omi, comune, fascia, descrizione,
                    link_zona, semestre, min_lat, max_lat, min_lon, max_lon, geometry_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                batch,
            )
            conn.execute(
                """
                INSERT INTO dataset_meta (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (effective_meta_key, semestre, now_iso),
            )
            return len(batch)

        return await self._run_write(_write)

    async def query_omi_zones_by_bbox(
        self,
        lat: float,
        lon: float,
        prov_omi: str | None = None,
    ) -> list[dict[str, Any]]:
        def _read(conn: sqlite3.Connection) -> list[dict[str, Any]]:
            if prov_omi and prov_omi.strip():
                rows = conn.execute(
                    """
                    SELECT * FROM omi_zones
                    WHERE prov_omi = ?
                      AND min_lat <= ? AND max_lat >= ?
                      AND min_lon <= ? AND max_lon >= ?
                    """,
                    (prov_omi.strip().upper(), lat, lat, lon, lon),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM omi_zones
                    WHERE min_lat <= ? AND max_lat >= ?
                      AND min_lon <= ? AND max_lon >= ?
                    """,
                    (lat, lat, lon, lon),
                ).fetchall()
            return [dict(r) for r in rows]

        return await self._run_read(_read)

    async def get_omi_zone(
        self,
        codice_catastale: str,
        zona: str,
        semestre: str | None = None,
    ) -> dict[str, Any] | None:
        cod_cat = codice_catastale.strip().upper()
        zona_norm = zona.strip().upper()
        sem_norm = semestre.strip() if semestre else None

        def _read(conn: sqlite3.Connection) -> dict[str, Any] | None:
            if sem_norm:
                row = conn.execute(
                    "SELECT * FROM omi_zones WHERE codice_catastale = ? AND zona = ? AND semestre = ?",
                    (cod_cat, zona_norm, sem_norm),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM omi_zones WHERE codice_catastale = ? AND zona = ? ORDER BY semestre DESC LIMIT 1",
                    (cod_cat, zona_norm),
                ).fetchone()
            return dict(row) if row is not None else None

        return await self._run_read(_read)

    async def has_omi_zones_for_province(self, prov_omi: str) -> bool:
        def _read(conn: sqlite3.Connection) -> bool:
            row = conn.execute(
                "SELECT 1 FROM omi_zones WHERE prov_omi = ? LIMIT 1",
                (prov_omi.strip().upper(),),
            ).fetchone()
            return row is not None

        return await self._run_read(_read)

    async def has_omi_zones_for_comune(self, codice_catastale: str) -> bool:
        cod_cat = codice_catastale.strip().upper()
        if not cod_cat:
            return False

        def _read(conn: sqlite3.Connection) -> bool:
            row = conn.execute(
                "SELECT 1 FROM omi_zones WHERE codice_catastale = ? LIMIT 1",
                (cod_cat,),
            ).fetchone()
            return row is not None

        return await self._run_read(_read)

    async def list_loaded_omi_provinces(self) -> list[str]:
        def _read(conn: sqlite3.Connection) -> list[str]:
            rows = conn.execute(
                "SELECT DISTINCT prov_omi FROM omi_zones ORDER BY prov_omi ASC"
            ).fetchall()
            return [str(r["prov_omi"]) for r in rows]

        return await self._run_read(_read)

    # ------------------------------------------------------------------
    # omi_quotations
    # ------------------------------------------------------------------

    async def replace_omi_quotations(
        self,
        semestre: str,
        rows: Iterable[Mapping[str, Any]],
    ) -> int:
        now_iso = _utc_now_iso()
        batch = [
            (
                str(r.get("semestre") or semestre),
                str(r["codice_catastale"]).strip().upper(),
                normalize_istat_code(r.get("codice_istat")),
                str(r["comune"]).strip(),
                str(r["provincia"]).strip().upper(),
                str(r["zona"]).strip().upper(),
                r.get("link_zona"),
                r.get("fascia"),
                r.get("descrizione_zona"),
                str(r["destinazione"]).strip(),
                str(r["tipologia"]).strip(),
                str(r["stato_conservativo"]).strip(),
                1 if r.get("stato_prevalente") else 0,
                r.get("compr_min"),
                r.get("compr_max"),
                r.get("sup_compr"),
                r.get("loc_min"),
                r.get("loc_max"),
                r.get("sup_loc"),
            )
            for r in rows
        ]
        if not batch:
            raise ValueError(
                f"Refusing to replace omi_quotations dataset for semestre {semestre!r} with empty row batch."
            )

        def _write(conn: sqlite3.Connection) -> int:
            conn.execute("DELETE FROM omi_quotations WHERE semestre = ?", (semestre,))
            conn.executemany(
                """
                INSERT OR REPLACE INTO omi_quotations (
                    semestre, codice_catastale, codice_istat, comune, provincia, zona,
                    link_zona, fascia, descrizione_zona, destinazione, tipologia,
                    stato_conservativo, stato_prevalente, compr_min, compr_max,
                    sup_compr, loc_min, loc_max, sup_loc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                batch,
            )
            conn.execute(
                """
                INSERT INTO dataset_meta (key, value, updated_at)
                VALUES ('omi_quotations', ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (semestre, now_iso),
            )
            return len(batch)

        return await self._run_write(_write)

    async def upsert_omi_quotations(self, rows: Iterable[Mapping[str, Any]]) -> int:
        batch = [
            (
                str(r["semestre"]).strip(),
                str(r["codice_catastale"]).strip().upper(),
                normalize_istat_code(r.get("codice_istat")),
                str(r.get("comune") or "").strip(),
                str(r.get("provincia") or "").strip().upper(),
                str(r["zona"]).strip().upper(),
                r.get("link_zona"),
                r.get("fascia"),
                r.get("descrizione_zona"),
                str(r["destinazione"]).strip(),
                str(r["tipologia"]).strip(),
                str(r["stato_conservativo"]).strip(),
                1 if r.get("stato_prevalente") else 0,
                r.get("compr_min"),
                r.get("compr_max"),
                r.get("sup_compr"),
                r.get("loc_min"),
                r.get("loc_max"),
                r.get("sup_loc"),
            )
            for r in rows
        ]
        if not batch:
            return 0

        def _write(conn: sqlite3.Connection) -> int:
            conn.executemany(
                """
                INSERT INTO omi_quotations (
                    semestre, codice_catastale, codice_istat, comune, provincia, zona,
                    link_zona, fascia, descrizione_zona, destinazione, tipologia,
                    stato_conservativo, stato_prevalente, compr_min, compr_max,
                    sup_compr, loc_min, loc_max, sup_loc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(semestre, codice_catastale, zona, destinazione, tipologia, stato_conservativo)
                DO UPDATE SET
                    codice_istat = COALESCE(NULLIF(excluded.codice_istat, ''), omi_quotations.codice_istat),
                    comune = CASE
                        WHEN omi_quotations.comune != ''
                             AND upper(omi_quotations.comune) != upper(omi_quotations.codice_catastale)
                             AND (
                                 excluded.comune = ''
                                 OR upper(excluded.comune) = upper(excluded.codice_catastale)
                             )
                        THEN omi_quotations.comune
                        WHEN excluded.comune != ''
                        THEN excluded.comune
                        ELSE omi_quotations.comune
                    END,
                    provincia = CASE
                        WHEN upper(omi_quotations.provincia) = 'MB'
                             AND upper(excluded.provincia) = 'MI'
                        THEN omi_quotations.provincia
                        WHEN excluded.provincia != '' THEN excluded.provincia
                        ELSE omi_quotations.provincia
                    END,
                    link_zona = COALESCE(NULLIF(excluded.link_zona, ''), omi_quotations.link_zona),
                    fascia = COALESCE(NULLIF(excluded.fascia, ''), omi_quotations.fascia),
                    descrizione_zona = COALESCE(NULLIF(excluded.descrizione_zona, ''), omi_quotations.descrizione_zona),
                    stato_prevalente = excluded.stato_prevalente,
                    compr_min = COALESCE(excluded.compr_min, omi_quotations.compr_min),
                    compr_max = COALESCE(excluded.compr_max, omi_quotations.compr_max),
                    sup_compr = COALESCE(NULLIF(excluded.sup_compr, ''), omi_quotations.sup_compr),
                    loc_min = COALESCE(excluded.loc_min, omi_quotations.loc_min),
                    loc_max = COALESCE(excluded.loc_max, omi_quotations.loc_max),
                    sup_loc = COALESCE(NULLIF(excluded.sup_loc, ''), omi_quotations.sup_loc)
                """,
                batch,
            )
            return len(batch)

        return await self._run_write(_write)

    async def query_omi_quotations(
        self,
        *,
        codice_catastale: str | None = None,
        comune: str | None = None,
        zona: str | None = None,
        semestre: str | None = None,
        destinazione: str | None = None,
    ) -> list[dict[str, Any]]:
        def _read(conn: sqlite3.Connection) -> list[dict[str, Any]]:
            clauses: list[str] = []
            params: list[Any] = []
            if codice_catastale and codice_catastale.strip():
                clauses.append("codice_catastale = ?")
                params.append(codice_catastale.strip().upper())
            if comune and comune.strip():
                clauses.append("py_fold(comune) = ?")
                params.append(fold_italian(comune))
            if zona and zona.strip():
                clauses.append("zona = ?")
                params.append(zona.strip().upper())
            if semestre and semestre.strip():
                clauses.append("semestre = ?")
                params.append(semestre.strip())
            if destinazione and destinazione.strip():
                clauses.append("py_fold(destinazione) = ?")
                params.append(fold_italian(destinazione))

            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = conn.execute(
                f"SELECT * FROM omi_quotations {where} ORDER BY semestre DESC, zona ASC, tipologia ASC",
                params,
            ).fetchall()
            return [dict(r) for r in rows]

        return await self._run_read(_read)

    async def count_omi_quotations(self) -> int:
        def _read(conn: sqlite3.Connection) -> int:
            return int(conn.execute("SELECT COUNT(*) FROM omi_quotations").fetchone()[0])

        return await self._run_read(_read)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    async def get_db_stats(self) -> dict[str, Any]:
        def _read(conn: sqlite3.Connection) -> dict[str, Any]:
            counts: dict[str, int] = {}
            for tbl in EXPECTED_TABLES:
                counts[tbl] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            provs = [
                str(r["prov_omi"])
                for r in conn.execute(
                    "SELECT DISTINCT prov_omi FROM omi_zones ORDER BY prov_omi ASC"
                ).fetchall()
            ]
            meta = {
                str(r["key"]): {"value": str(r["value"]), "updated_at": str(r["updated_at"])}
                for r in conn.execute("SELECT key, value, updated_at FROM dataset_meta").fetchall()
            }
            size_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
            return {
                "db_path": str(self.db_path),
                "size_bytes": size_bytes,
                "tables": counts,
                "loaded_omi_provinces": provs,
                "dataset_meta": meta,
            }

        return await self._run_read(_read)
