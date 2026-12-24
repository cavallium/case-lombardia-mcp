"""Shared async HTTP client with honest UA, per-host rate limits, secret redaction, and api_cache."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
import time
from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import parse_qsl, quote, quote_plus, urlencode, urlsplit, urlunsplit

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
        "cookie",
    }
)

_URL_USERINFO_RE = re.compile(r"(https?://)([^/@?#\s]+)@")
_QUERY_SECRET_RE = re.compile(
    r"(?i)([?&#;\s]|^)(key|token|api_key|apikey|access_token|client_secret|secret)=([^&#\s'\"\)\}\]]+)"
)
_HEADER_SECRET_RE = re.compile(
    r"(?i)(['\"]?(?:authorization|x-goog-api-key|x-api-key|proxy-authorization|cookie)['\"]?\s*[:=]\s*['\"]?)"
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
        secret_tuple = tuple(extra_secrets)
        self.status_code = status_code
        self.url = redact_url(url, extra_secrets=secret_tuple) if url else ""
        self.content_type = content_type
        self.message = redact_secrets(message, extra_secrets=secret_tuple)
        super().__init__(self.message)


def _strip_netloc_userinfo(netloc: str) -> str:
    return netloc.rsplit("@", 1)[1] if "@" in netloc else netloc


def redact_url(url: str, extra_secrets: Iterable[str] = ()) -> str:
    """Strip URL userinfo, redact sensitive query params, and scrub extra secrets."""
    secret_tuple = tuple(extra_secrets)
    try:
        parts = urlsplit(url)
    except ValueError:
        return redact_secrets(url, extra_secrets=secret_tuple)
    clean_netloc = _strip_netloc_userinfo(parts.netloc)
    if parts.query:
        pairs = parse_qsl(parts.query, keep_blank_values=True)
        redacted_pairs = [
            (k, "[REDACTED]" if k.lower() in SENSITIVE_QUERY_PARAMS else v)
            for k, v in pairs
        ]
        new_query = urlencode(redacted_pairs, safe="[]")
    else:
        new_query = ""
    if parts.fragment:
        if "=" in parts.fragment:
            frag_pairs = parse_qsl(parts.fragment, keep_blank_values=True)
            if frag_pairs and any(k.lower() in SENSITIVE_QUERY_PARAMS for k, _ in frag_pairs):
                redacted_frag_pairs = [
                    (k, "[REDACTED]" if k.lower() in SENSITIVE_QUERY_PARAMS else v)
                    for k, v in frag_pairs
                ]
                new_fragment = urlencode(redacted_frag_pairs, safe="[]")
            else:
                new_fragment = _QUERY_SECRET_RE.sub(r"\1\2=[REDACTED]", parts.fragment)
        else:
            new_fragment = parts.fragment
    else:
        new_fragment = ""
    rebuilt = urlunsplit((parts.scheme, clean_netloc, parts.path, new_query, new_fragment))
    return redact_secrets(rebuilt, extra_secrets=secret_tuple)


def redact_headers(headers: Mapping[str, str] | None) -> dict[str, str]:
    """Return a copy of headers with sensitive authorization/key values replaced by [REDACTED]."""
    if not headers:
        return {}
    return {
        k: ("[REDACTED]" if k.lower() in SENSITIVE_HEADERS else v)
        for k, v in headers.items()
    }


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Redact userinfo, query params, auth headers, and raw/URL-encoded secret literals."""
    out = text
    variants: set[str] = set()
    for secret in extra_secrets:
        if not secret:
            continue
        variants.add(secret)
        encoded = quote(secret, safe="")
        if encoded:
            variants.add(encoded)
        encoded_plus = quote_plus(secret)
        if encoded_plus:
            variants.add(encoded_plus)
    for token in sorted(variants, key=len, reverse=True):
        out = out.replace(token, "[REDACTED]")
    out = _URL_USERINFO_RE.sub(r"\1", out)
    out = _QUERY_SECRET_RE.sub(r"\1\2=[REDACTED]", out)
    out = _HEADER_SECRET_RE.sub(r"\1[REDACTED]", out)
    return out


def make_cache_key(
    provider: str,
    operation: str,
    url: str,
    params: Mapping[str, Any] | None = None,
    body: Any = None,
    *,
    method: str | None = None,
    response_format: str | None = None,
    headers: Mapping[str, str] | None = None,
) -> str:
    """Build a deterministic SHA-256 api_cache key with all sensitive params and userinfo stripped."""
    parts = urlsplit(url)
    clean_netloc = _strip_netloc_userinfo(parts.netloc)
    clean_url_pairs = sorted(
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if k.lower() not in SENSITIVE_QUERY_PARAMS
    )
    clean_url = urlunsplit((parts.scheme, clean_netloc, parts.path, urlencode(clean_url_pairs), ""))

    clean_params: dict[str, Any] = {}
    if params:
        for k, v in sorted(params.items(), key=lambda kv: str(kv[0])):
            if str(k).lower() not in SENSITIVE_QUERY_PARAMS:
                clean_params[str(k)] = v

    payload: dict[str, Any] = {
        "provider": provider,
        "operation": operation,
        "url": clean_url,
        "params": clean_params,
        "body": body,
    }
    if method is not None:
        payload["method"] = method.strip().upper()
    if response_format is not None:
        payload["response_format"] = response_format.strip().lower()
    if headers:
        norm_headers: dict[str, str] = {}
        for k, v in headers.items():
            lk = str(k).strip().lower()
            if lk and lk not in SENSITIVE_HEADERS:
                norm_headers[lk] = str(v)
        if norm_headers:
            payload["headers"] = {k: norm_headers[k] for k in sorted(norm_headers)}

    canonical = json.dumps(
        payload,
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
    return (
        media_type in ("application/json", "text/json", "application/geo+json")
        or media_type.endswith("+json")
        or (allow_text_plain and media_type == "text/plain")
    )


def _response_url(resp: httpx.Response, fallback_url: str) -> str:
    req = getattr(resp, "_request", None)
    return str(req.url) if req is not None else fallback_url


def _with_default_header(
    headers: Mapping[str, str] | None,
    name: str,
    value: str,
) -> dict[str, str]:
    """Return a copy of headers with `name: value` added only if `name` is absent case-insensitively."""
    merged = dict(headers) if headers else {}
    target = name.lower()
    if not any(k.lower() == target for k in merged):
        merged[name] = value
    return merged


def _url_origin(url: httpx.URL) -> tuple[str, str, int]:
    """Return canonical `(scheme, host, port)` origin tuple for redirect security checks."""
    scheme = url.scheme.lower()
    host = (url.host or "").lower()
    port = url.port if url.port is not None else (443 if scheme == "https" else 80)
    return (scheme, host, port)


def _strip_headers_case_insensitive(
    headers: Mapping[str, str],
    names_lower: frozenset[str],
) -> dict[str, str]:
    """Return a copy of `headers` omitting any key whose lowercase name is in `names_lower`."""
    return {k: v for k, v in headers.items() if k.lower() not in names_lower}


_REDIRECT_BODY_HEADERS: frozenset[str] = frozenset(
    {"content-length", "content-type", "transfer-encoding"}
)
_CROSS_ORIGIN_STRIP_HEADERS: frozenset[str] = SENSITIVE_HEADERS | frozenset({"host"})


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
        if timeout_s is not None:
            if isinstance(timeout_s, bool):
                raise ValueError(f"timeout_s must be a finite positive number, got {timeout_s!r}")
            t_val = float(timeout_s)
            if not math.isfinite(t_val) or t_val <= 0:
                raise ValueError(f"timeout_s must be a finite positive number, got {timeout_s!r}")
            self._default_timeout = t_val
        else:
            self._default_timeout = self.settings.http_timeout_s
        limits = HOST_RATE_LIMITS_S if host_rate_limits is None else host_rate_limits
        self._rate_limiter = HostRateLimiter(limits)
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._inflight_locks: dict[str, tuple[asyncio.Lock, int]] = {}

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                headers={"User-Agent": USER_AGENT},
                timeout=httpx.Timeout(self._default_timeout or DEFAULT_HTTP_TIMEOUT_S),
                follow_redirects=False,
                transport=self._transport,
            )
        return self._client

    @asynccontextmanager
    async def _single_flight(self, cache_key: str) -> AsyncIterator[None]:
        """Coalesce concurrent cold cache misses for the same cache_key and clean up idle locks."""
        entry = self._inflight_locks.get(cache_key)
        if entry is None:
            lock = asyncio.Lock()
            self._inflight_locks[cache_key] = (lock, 1)
        else:
            lock, waiters = entry
            self._inflight_locks[cache_key] = (lock, waiters + 1)
        try:
            async with lock:
                yield
        finally:
            cur = self._inflight_locks.get(cache_key)
            if cur is not None:
                cur_lock, waiters = cur
                if waiters <= 1:
                    self._inflight_locks.pop(cache_key, None)
                else:
                    self._inflight_locks[cache_key] = (cur_lock, waiters - 1)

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

        req_headers = _with_default_header(headers, "User-Agent", USER_AGENT)

        extra_secrets = self._extra_secrets()
        safe_url = redact_url(url, extra_secrets=extra_secrets)
        safe_headers = redact_headers(req_headers)
        logger.debug("HTTP %s %s headers=%s", method.upper(), safe_url, safe_headers)

        client = self._ensure_client()
        req_timeout = timeout if timeout is not None else self._default_timeout
        cur_method = method.upper()
        cur_url = url
        cur_params: Mapping[str, Any] | None = params
        cur_headers = dict(req_headers)
        cur_json = json_body
        cur_data = data
        history: list[httpx.Response] = []
        max_redirects = client.max_redirects
        try:
            while True:
                resp = await client.request(
                    method=cur_method,
                    url=cur_url,
                    params=cur_params,
                    headers=cur_headers,
                    json=cur_json,
                    data=cur_data,
                    timeout=req_timeout,
                    follow_redirects=False,
                )
                if not follow_redirects or not resp.is_redirect:
                    resp.history = history
                    return resp
                if len(history) >= max_redirects:
                    raise httpx.TooManyRedirects(
                        "Exceeded maximum allowed redirects.",
                        request=resp.request,
                    )
                location = resp.headers.get("location")
                if not location:
                    resp.history = history
                    return resp
                prev_url = resp.request.url
                next_url = prev_url.join(location)
                history.append(resp)

                prev_origin = _url_origin(prev_url)
                next_origin = _url_origin(next_url)
                is_downgrade = prev_origin[0] == "https" and next_origin[0] == "http"
                if prev_origin != next_origin or is_downgrade:
                    cur_headers = _strip_headers_case_insensitive(
                        cur_headers,
                        _CROSS_ORIGIN_STRIP_HEADERS,
                    )

                if resp.status_code == 303 or (
                    resp.status_code in (301, 302) and cur_method not in ("GET", "HEAD")
                ):
                    if cur_method != "HEAD":
                        cur_method = "GET"
                    cur_json = None
                    cur_data = None
                    cur_headers = _strip_headers_case_insensitive(
                        cur_headers,
                        _REDIRECT_BODY_HEADERS,
                    )

                if (next_url.host or "").lower() != (prev_url.host or "").lower():
                    await self._rate_limiter.acquire(next_url.host)

                cur_url = str(next_url)
                cur_params = None
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            raise RedactedHttpError(
                f"HTTP transport error on {method.upper()} {safe_url}: {exc}",
                status_code=None,
                url=safe_url,
                extra_secrets=extra_secrets,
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
        cache_validator: Callable[[Any], bool] | None = None,
        allow_text_plain_json: bool = False,
        raise_for_status: bool = True,
    ) -> Any:
        """GET JSON with optional api_cache, secret redaction, and strict Content-Type validation."""
        req_headers = _with_default_header(headers, "Accept", "application/json")

        cache_key: str | None = None
        if self.db is not None and cache_provider and cache_operation and cache_ttl_seconds > 0:
            cache_key = make_cache_key(
                cache_provider,
                cache_operation,
                url,
                params=params,
                method="GET",
                response_format="json",
                headers=req_headers,
            )
            cached = await self.db.get_cache(cache_key)
            if cached is not None:
                return cached

        async def _fetch_and_cache() -> Any:
            if cache_key is not None and self.db is not None:
                rechecked = await self.db.get_cache(cache_key)
                if rechecked is not None:
                    return rechecked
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
            if (
                cache_key is not None
                and self.db is not None
                and cache_provider
                and cache_operation
                and resp.status_code < 400
                and (cache_validator is None or bool(cache_validator(data)))
            ):
                await self.db.set_cache(
                    cache_key,
                    cache_provider,
                    cache_operation,
                    data,
                    ttl_seconds=cache_ttl_seconds,
                )
            return data

        if cache_key is not None:
            async with self._single_flight(cache_key):
                return await _fetch_and_cache()
        return await _fetch_and_cache()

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
        cache_validator: Callable[[Any], bool] | None = None,
        allow_text_plain_json: bool = False,
        raise_for_status: bool = True,
    ) -> Any:
        """POST and parse JSON with optional api_cache, secret redaction, and Content-Type guard."""
        req_headers = _with_default_header(headers, "Accept", "application/json")

        cache_key: str | None = None
        if self.db is not None and cache_provider and cache_operation and cache_ttl_seconds > 0:
            cache_key = make_cache_key(
                cache_provider,
                cache_operation,
                url,
                params=params,
                body=json_body if json_body is not None else data,
                method="POST",
                response_format="json",
                headers=req_headers,
            )
            cached = await self.db.get_cache(cache_key)
            if cached is not None:
                return cached

        async def _fetch_and_cache() -> Any:
            if cache_key is not None and self.db is not None:
                rechecked = await self.db.get_cache(cache_key)
                if rechecked is not None:
                    return rechecked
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
            if (
                cache_key is not None
                and self.db is not None
                and cache_provider
                and cache_operation
                and resp.status_code < 400
                and (cache_validator is None or bool(cache_validator(parsed)))
            ):
                await self.db.set_cache(
                    cache_key,
                    cache_provider,
                    cache_operation,
                    parsed,
                    ttl_seconds=cache_ttl_seconds,
                )
            return parsed

        if cache_key is not None:
            async with self._single_flight(cache_key):
                return await _fetch_and_cache()
        return await _fetch_and_cache()

    def _parse_json_response(
        self,
        resp: httpx.Response,
        *,
        url: str,
        allow_text_plain_json: bool,
        raise_for_status: bool,
    ) -> Any:
        extra_secrets = self._extra_secrets()
        safe_url = redact_url(_response_url(resp, url), extra_secrets=extra_secrets)
        ctype = resp.headers.get("content-type")
        if raise_for_status and resp.status_code >= 400:
            snippet = resp.text[:300]
            raise RedactedHttpError(
                f"HTTP {resp.status_code} from {safe_url}: {snippet}",
                status_code=resp.status_code,
                url=safe_url,
                content_type=ctype,
                extra_secrets=extra_secrets,
            )
        if not _is_json_content_type(ctype, allow_text_plain=allow_text_plain_json):
            raise RedactedHttpError(
                f"Unexpected Content-Type {ctype!r} (expected JSON) from {safe_url}",
                status_code=resp.status_code,
                url=safe_url,
                content_type=ctype,
                extra_secrets=extra_secrets,
            )
        try:
            return resp.json()
        except ValueError as exc:
            raise RedactedHttpError(
                f"Invalid JSON payload from {safe_url}: {exc}",
                status_code=resp.status_code,
                url=safe_url,
                content_type=ctype,
                extra_secrets=extra_secrets,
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
        cache_validator: Callable[[str], bool] | None = None,
        raise_for_status: bool = True,
    ) -> str:
        """GET text (e.g., HTML WMS GetFeatureInfo or CSV) with optional api_cache."""
        req_headers = dict(headers) if headers else None
        cache_key: str | None = None
        if self.db is not None and cache_provider and cache_operation and cache_ttl_seconds > 0:
            cache_key = make_cache_key(
                cache_provider,
                cache_operation,
                url,
                params=params,
                method="GET",
                response_format="text",
                headers=req_headers,
            )
            cached = await self.db.get_cache(cache_key)
            if isinstance(cached, dict) and "text" in cached:
                return str(cached["text"])

        async def _fetch_and_cache() -> str:
            if cache_key is not None and self.db is not None:
                rechecked = await self.db.get_cache(cache_key)
                if isinstance(rechecked, dict) and "text" in rechecked:
                    return str(rechecked["text"])
            resp = await self.request(
                "GET",
                url,
                params=params,
                headers=req_headers,
                timeout=timeout,
            )
            extra_secrets = self._extra_secrets()
            safe_url = redact_url(_response_url(resp, url), extra_secrets=extra_secrets)
            if raise_for_status and resp.status_code >= 400:
                raise RedactedHttpError(
                    f"HTTP {resp.status_code} from {safe_url}: {resp.text[:300]}",
                    status_code=resp.status_code,
                    url=safe_url,
                    content_type=resp.headers.get("content-type"),
                    extra_secrets=extra_secrets,
                )
            text = resp.text
            if (
                cache_key is not None
                and self.db is not None
                and cache_provider
                and cache_operation
                and resp.status_code < 400
                and (cache_validator is None or bool(cache_validator(text)))
            ):
                await self.db.set_cache(
                    cache_key,
                    cache_provider,
                    cache_operation,
                    {"text": text},
                    ttl_seconds=cache_ttl_seconds,
                )
            return text

        if cache_key is not None:
            async with self._single_flight(cache_key):
                return await _fetch_and_cache()
        return await _fetch_and_cache()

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
        extra_secrets = self._extra_secrets()
        safe_url = redact_url(_response_url(resp, url), extra_secrets=extra_secrets)
        if raise_for_status and resp.status_code >= 400:
            raise RedactedHttpError(
                f"HTTP {resp.status_code} from {safe_url}",
                status_code=resp.status_code,
                url=safe_url,
                content_type=resp.headers.get("content-type"),
                extra_secrets=extra_secrets,
            )
        return resp.content
