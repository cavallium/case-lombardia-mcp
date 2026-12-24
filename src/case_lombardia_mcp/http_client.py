"""Shared async HTTP client with honest UA, per-host rate limits, secret redaction, and api_cache."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
from collections.abc import Iterable, Mapping
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from case_lombardia_mcp.config import (
    DEFAULT_HTTP_TIMEOUT_S,
    HOST_RATE_LIMITS_S,
    USER_AGENT,
    Settings,
)
from case_lombardia_mcp.db import Database

logger = logging.getLogger(__name__)

SENSITIVE_QUERY_PARAMS: frozenset[str] = frozenset(
    {
        "key",
        "token",
        "api_key",
        "apikey",
        "access_token",
        "client_secret",
        "secret",
    }
)

SENSITIVE_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "x-goog-api-key",
        "x-api-key",
        "proxy-authorization",
    }
)

_QUERY_SECRET_RE = re.compile(
    r"(?i)([?&;\s]|^)(key|token|api_key|apikey|access_token|client_secret|secret)=([^&\s'\"\)\}\]]+)"
)
_HEADER_SECRET_RE = re.compile(
    r"(?i)((?:authorization|x-goog-api-key|x-api-key|proxy-authorization)\s*[:=]\s*)"
    r"(?:(?:bearer|basic)\s+)?([^\s,'\"\}\)\]]+)"
)


class RedactedHttpError(RuntimeError):
    """HTTP or transport error whose URL and message are guaranteed free of secrets."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        url: str = "",
        content_type: str | None = None,
        extra_secrets: Iterable[str] = (),
    ) -> None:
        self.status_code = status_code
        self.url = redact_url(url) if url else ""
        self.content_type = content_type
        self.message = redact_secrets(message, extra_secrets=extra_secrets)
        super().__init__(self.message)


def redact_url(url: str) -> str:
    """Replace sensitive query parameter values in a URL with [REDACTED]."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return redact_secrets(url)
    if not parts.query:
        return url
    pairs = parse_qsl(parts.query, keep_blank_values=True)
    redacted_pairs = [
        (k, "[REDACTED]" if k.lower() in SENSITIVE_QUERY_PARAMS else v)
        for k, v in pairs
    ]
    new_query = urlencode(redacted_pairs, safe="[]")
    return urlunsplit((parts.scheme, parts.netloc, parts.path, new_query, parts.fragment))


def redact_headers(headers: Mapping[str, str] | None) -> dict[str, str]:
    """Return a copy of headers with sensitive authorization/key values replaced by [REDACTED]."""
    if not headers:
        return {}
    return {
        k: ("[REDACTED]" if k.lower() in SENSITIVE_HEADERS else v)
        for k, v in headers.items()
    }


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Redact query params, auth headers, and any configured secret literals from arbitrary text."""
    out = _QUERY_SECRET_RE.sub(r"\1\2=[REDACTED]", text)
    out = _HEADER_SECRET_RE.sub(r"\1[REDACTED]", out)
    for secret in extra_secrets:
        if secret:
            out = out.replace(secret, "[REDACTED]")
    return out


def make_cache_key(
    provider: str,
    operation: str,
    url: str,
    params: Mapping[str, Any] | None = None,
    body: Any = None,
) -> str:
    """Build a deterministic SHA-256 api_cache key with all sensitive params stripped."""
    parts = urlsplit(url)
    clean_url_pairs = sorted(
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if k.lower() not in SENSITIVE_QUERY_PARAMS
    )
    clean_url = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(clean_url_pairs), ""))

    clean_params: dict[str, Any] = {}
    if params:
        for k, v in sorted(params.items(), key=lambda kv: str(kv[0])):
            if str(k).lower() not in SENSITIVE_QUERY_PARAMS:
                clean_params[str(k)] = v

    canonical = json.dumps(
        {
            "provider": provider,
            "operation": operation,
            "url": clean_url,
            "params": clean_params,
            "body": body,
        },
        sort_keys=True,
        ensure_ascii=False,
        default=str,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"v1:{provider}:{operation}:{digest}"


class HostRateLimiter:
    """Process-local async per-host minimum-interval rate limiter."""

    def __init__(self, host_intervals: Mapping[str, float] | None = None) -> None:
        self._intervals: dict[str, float] = {
            k.lower(): float(v) for k, v in (host_intervals or {}).items() if v > 0
        }
        self._locks: dict[str, asyncio.Lock] = {}
        self._last_call: dict[str, float] = {}

    async def acquire(self, host: str | None) -> None:
        if not host:
            return
        key = host.lower()
        interval = self._intervals.get(key)
        if not interval:
            return
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        async with lock:
            now = time.monotonic()
            prev = self._last_call.get(key)
            if prev is not None:
                wait = interval - (now - prev)
                if wait > 0:
                    await asyncio.sleep(wait)
            self._last_call[key] = time.monotonic()


def _is_json_content_type(content_type: str | None, *, allow_text_plain: bool = False) -> bool:
    if not content_type:
        return False
    media_type = content_type.split(";", 1)[0].strip().lower()
    if media_type in ("application/json", "text/json", "application/geo+json"):
        return True
    if media_type.endswith("+json"):
        return True
    if allow_text_plain and media_type == "text/plain":
        return True
    return False


class HttpClient:
    """Shared async HTTP client with honest User-Agent, rate limiting, redaction, and api_cache."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        db: Database | None = None,
        host_rate_limits: Mapping[str, float] | None = None,
        timeout_s: float | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.db = db
        self._timeout_s = timeout_s if timeout_s is not None else self.settings.http_timeout_s
        limits = HOST_RATE_LIMITS_S if host_rate_limits is None else host_rate_limits
        self._rate_limiter = HostRateLimiter(limits)
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                headers={"User-Agent": USER_AGENT},
                timeout=httpx.Timeout(self._timeout_s or DEFAULT_HTTP_TIMEOUT_S),
                follow_redirects=True,
                transport=self._transport,
            )
        return self._client

    async def __aenter__(self) -> HttpClient:
        self._ensure_client()
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    def _extra_secrets(self) -> tuple[str, ...]:
        return self.settings.secret_values()

    async def request(
        self,
        method: str,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        json_body: Any = None,
        data: Any = None,
        timeout: float | None = None,
        follow_redirects: bool = True,
    ) -> httpx.Response:
        """Execute an HTTP request with per-host rate limiting and secret-redacted logging/errors."""
        host = urlsplit(url).hostname
        await self._rate_limiter.acquire(host)

        req_headers = {"User-Agent": USER_AGENT}
        if headers:
            req_headers.update(headers)

        safe_url = redact_url(url)
        safe_headers = redact_headers(req_headers)
        logger.debug("HTTP %s %s headers=%s", method.upper(), safe_url, safe_headers)

        client = self._ensure_client()
        try:
            resp = await client.request(
                method=method.upper(),
                url=url,
                params=params,
                headers=req_headers,
                json=json_body,
                data=data,
                timeout=timeout if timeout is not None else self._timeout_s,
                follow_redirects=follow_redirects,
            )
            return resp
        except httpx.HTTPError as exc:
            raise RedactedHttpError(
                f"HTTP transport error on {method.upper()} {safe_url}: {exc}",
                status_code=None,
                url=safe_url,
                extra_secrets=self._extra_secrets(),
            ) from None

    async def get_json(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        cache_provider: str | None = None,
        cache_operation: str | None = None,
        cache_ttl_seconds: int = 0,
        allow_text_plain_json: bool = False,
        raise_for_status: bool = True,
    ) -> Any:
        """GET JSON with optional api_cache, secret redaction, and strict Content-Type validation."""
        cache_key: str | None = None
        if self.db is not None and cache_provider and cache_operation and cache_ttl_seconds > 0:
            cache_key = make_cache_key(cache_provider, cache_operation, url, params=params)
            cached = await self.db.get_cache(cache_key)
            if cached is not None:
                return cached

        req_headers = {"Accept": "application/json"}
        if headers:
            req_headers.update(headers)

        resp = await self.request(
            "GET",
            url,
            params=params,
            headers=req_headers,
            timeout=timeout,
        )
        data = self._parse_json_response(
            resp,
            url=url,
            allow_text_plain_json=allow_text_plain_json,
            raise_for_status=raise_for_status,
        )
        if cache_key is not None and self.db is not None and cache_provider and cache_operation:
            await self.db.set_cache(
                cache_key,
                cache_provider,
                cache_operation,
                data,
                ttl_seconds=cache_ttl_seconds,
            )
        return data

    async def post_json(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        json_body: Any = None,
        data: Any = None,
        timeout: float | None = None,
        cache_provider: str | None = None,
        cache_operation: str | None = None,
        cache_ttl_seconds: int = 0,
        allow_text_plain_json: bool = False,
        raise_for_status: bool = True,
    ) -> Any:
        """POST and parse JSON with optional api_cache, secret redaction, and Content-Type guard."""
        cache_key: str | None = None
        if self.db is not None and cache_provider and cache_operation and cache_ttl_seconds > 0:
            cache_key = make_cache_key(
                cache_provider,
                cache_operation,
                url,
                params=params,
                body=json_body if json_body is not None else data,
            )
            cached = await self.db.get_cache(cache_key)
            if cached is not None:
                return cached

        req_headers = {"Accept": "application/json"}
        if headers:
            req_headers.update(headers)

        resp = await self.request(
            "POST",
            url,
            params=params,
            headers=req_headers,
            json_body=json_body,
            data=data,
            timeout=timeout,
        )
        parsed = self._parse_json_response(
            resp,
            url=url,
            allow_text_plain_json=allow_text_plain_json,
            raise_for_status=raise_for_status,
        )
        if cache_key is not None and self.db is not None and cache_provider and cache_operation:
            await self.db.set_cache(
                cache_key,
                cache_provider,
                cache_operation,
                parsed,
                ttl_seconds=cache_ttl_seconds,
            )
        return parsed

    def _parse_json_response(
        self,
        resp: httpx.Response,
        *,
        url: str,
        allow_text_plain_json: bool,
        raise_for_status: bool,
    ) -> Any:
        safe_url = redact_url(str(resp.request.url) if resp.request else url)
        ctype = resp.headers.get("content-type")
        if raise_for_status and resp.status_code >= 400:
            snippet = resp.text[:300]
            raise RedactedHttpError(
                f"HTTP {resp.status_code} from {safe_url}: {snippet}",
                status_code=resp.status_code,
                url=safe_url,
                content_type=ctype,
                extra_secrets=self._extra_secrets(),
            )
        if not _is_json_content_type(ctype, allow_text_plain=allow_text_plain_json):
            raise RedactedHttpError(
                f"Unexpected Content-Type {ctype!r} (expected JSON) from {safe_url}",
                status_code=resp.status_code,
                url=safe_url,
                content_type=ctype,
                extra_secrets=self._extra_secrets(),
            )
        try:
            return resp.json()
        except ValueError as exc:
            raise RedactedHttpError(
                f"Invalid JSON payload from {safe_url}: {exc}",
                status_code=resp.status_code,
                url=safe_url,
                content_type=ctype,
                extra_secrets=self._extra_secrets(),
            ) from None

    async def get_text(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        cache_provider: str | None = None,
        cache_operation: str | None = None,
        cache_ttl_seconds: int = 0,
        raise_for_status: bool = True,
    ) -> str:
        """GET text (e.g., HTML WMS GetFeatureInfo or CSV) with optional api_cache."""
        cache_key: str | None = None
        if self.db is not None and cache_provider and cache_operation and cache_ttl_seconds > 0:
            cache_key = make_cache_key(cache_provider, cache_operation, url, params=params)
            cached = await self.db.get_cache(cache_key)
            if isinstance(cached, dict) and "text" in cached:
                return str(cached["text"])

        resp = await self.request("GET", url, params=params, headers=headers, timeout=timeout)
        safe_url = redact_url(str(resp.request.url) if resp.request else url)
        if raise_for_status and resp.status_code >= 400:
            raise RedactedHttpError(
                f"HTTP {resp.status_code} from {safe_url}: {resp.text[:300]}",
                status_code=resp.status_code,
                url=safe_url,
                content_type=resp.headers.get("content-type"),
                extra_secrets=self._extra_secrets(),
            )
        text = resp.text
        if cache_key is not None and self.db is not None and cache_provider and cache_operation:
            await self.db.set_cache(
                cache_key,
                cache_provider,
                cache_operation,
                {"text": text},
                ttl_seconds=cache_ttl_seconds,
            )
        return text

    async def get_bytes(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        raise_for_status: bool = True,
    ) -> bytes:
        """GET raw bytes (e.g., gzipped OMI CSV/GeoJSON or DPC CSV) with redacted errors."""
        resp = await self.request("GET", url, params=params, headers=headers, timeout=timeout)
        safe_url = redact_url(str(resp.request.url) if resp.request else url)
        if raise_for_status and resp.status_code >= 400:
            raise RedactedHttpError(
                f"HTTP {resp.status_code} from {safe_url}",
                status_code=resp.status_code,
                url=safe_url,
                content_type=resp.headers.get("content-type"),
                extra_secrets=self._extra_secrets(),
            )
        return resp.content
