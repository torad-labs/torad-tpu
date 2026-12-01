"""Process-local singleflight and bounded response replay for inference retries."""

from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from hashlib import blake2b
import json
from math import isfinite
from operator import index
from secrets import token_bytes
from threading import Event, Lock
import time
from typing import Any
from unicodedata import category


_PROCESS_KEY = token_bytes(32)
_HEADER_NAMES = ("idempotency-key", "x-idempotency-key")
_CachePayload = tuple[int, bytes, str]


@dataclass(frozen=True)
class IdempotencyAcquireResultV3:
    action: str
    scoped_key_hash: str
    cached_status_code: int | None = None
    cached_response_bytes: bytes | None = None
    cached_headers: dict[str, str] | None = None


@dataclass
class _Entry:
    owner: object
    fingerprint: bytes
    is_stream: bool
    ready: Event = field(default_factory=Event)
    response: _CachePayload | None = None


class _AcquiredKey(str):
    """A hexadecimal scope hash with a local reference to this execution."""

    def __new__(cls, value: str, entry: _Entry):
        key = str.__new__(cls, value)
        key._entry = entry
        return key

    def __reduce__(self):
        # Copies/serialization reveal only the digest; the local lease is
        # useful to callers holding the original acquisition, not on the wire.
        return str, (str(self),)


def _normalize_key(raw: str) -> str | None:
    if not isinstance(raw, str):
        raise ValueError("idempotency key must be text")
    if any(category(char) == "Cc" for char in raw):
        raise ValueError("idempotency key contains control characters")
    key = raw.strip()
    if len(key) > 256:
        raise ValueError("idempotency key exceeds 256 characters")
    return key or None


def _mapping_object(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError("request fingerprint requires JSON values")


def _keyed_digest(parts: tuple[Any, ...], purpose: bytes) -> bytes:
    canonical = json.dumps(
        parts, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False, default=_mapping_object,
    ).encode("ascii")
    return blake2b(canonical, key=_PROCESS_KEY, person=purpose, digest_size=32).digest()


def _replay(scope: str, payload: _CachePayload) -> IdempotencyAcquireResultV3:
    status, body, content_type = payload
    return IdempotencyAcquireResultV3(
        "replayed_cached", scope, status, body,
        {"Content-Type": content_type, "X-Torad-Idempotency-Replayed": "true"},
    )


class IdempotencySingleflightRegistryV3:
    """Coalesce non-streaming work within an authenticated tenant scope.

    Keep the returned scoped_key_hash object for local wait/complete/abort
    calls. Its string value is stable, while the original object also binds
    to the acquired generation even after a retry replaces it. A bare hash
    string looks up the current generation only.

    Limits and TTL apply to completed replays. Outstanding leaders remain
    registered until their owner completes or aborts; scheduler admission
    owns the bound on concurrent executions.
    """

    def __init__(
        self,
        *,
        max_entries: int = 512,
        max_total_bytes: int = 32 * 1024 * 1024,
        ttl_seconds: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_entries = index(max_entries)
        self._max_bytes = index(max_total_bytes)
        self._ttl = float(ttl_seconds)
        if min(self._max_entries, self._max_bytes) < 0 or not isfinite(self._ttl) or self._ttl < 0:
            raise ValueError("idempotency cache limits must be finite and non-negative")
        self._clock = clock
        self._lock = Lock()
        self._owner = object()
        self._inflight: dict[str, _Entry] = {}
        self._cache: OrderedDict[str, _Entry] = OrderedDict()
        # Fixed TTL gives completion order expiry order, independent of LRU
        # reads. Expiration need not scan the entire response cache.
        self._expires: dict[str, float] = {}
        self._cached_bytes = 0
        self._counts = dict.fromkeys((
            "leaders_started", "replayed_hits", "followers_coalesced", "payload_conflicts",
            "stream_conflicts", "evictions",
        ), 0)

    @staticmethod
    def extract_idempotency_key(headers: Mapping[str, str]) -> str | None:
        supplied = {}
        for name, value in headers.items():
            lower = name.lower()
            if lower in _HEADER_NAMES:
                supplied.setdefault(lower, value)
        for name in _HEADER_NAMES:
            if name in supplied:
                key = _normalize_key(supplied[name])
                if key is not None:
                    return key
        return None

    @staticmethod
    def compute_request_fingerprint(endpoint: str, body: Mapping[str, Any]) -> bytes:
        """Hash method-local canonical JSON without exposing any request values."""
        return _keyed_digest((endpoint, body), b"torad-idem-body")

    def _remove_cached(self, scope: str) -> None:
        entry = self._cache.pop(scope)
        del self._expires[scope]
        self._cached_bytes -= len(entry.response[1])

    def _expire(self, now: float) -> None:
        while self._expires:
            scope, deadline = next(iter(self._expires.items()))
            if deadline > now:
                break
            self._remove_cached(scope)

    def begin(
        self,
        tenant_id: str,
        idempotency_key: str | None,
        *,
        endpoint: str,
        body: Mapping[str, Any],
        is_stream: bool = False,
    ) -> IdempotencyAcquireResultV3:
        key = None if idempotency_key is None else _normalize_key(idempotency_key)
        if key is None:
            return IdempotencyAcquireResultV3("bypass_no_key", "")
        scope = _keyed_digest((tenant_id, key), b"torad-idem-key").hex()
        fingerprint = self.compute_request_fingerprint(endpoint, body)
        with self._lock:
            self._expire(self._clock())
            cached = self._cache.get(scope)
            entry = cached if cached is not None else self._inflight.get(scope)
            if entry is None:
                entry = self._inflight[scope] = _Entry(self._owner, fingerprint, is_stream)
                self._counts["leaders_started"] += 1
                return IdempotencyAcquireResultV3("leader_execute", _AcquiredKey(scope, entry))
            if entry.fingerprint != fingerprint:
                self._counts["payload_conflicts"] += 1
                return IdempotencyAcquireResultV3("conflict_payload_mismatch", scope)
            if cached is not None:
                self._cache.move_to_end(scope)
                self._counts["replayed_hits"] += 1
                return _replay(scope, cached.response)
            if is_stream or entry.is_stream:
                self._counts["stream_conflicts"] += 1
                return IdempotencyAcquireResultV3("conflict_stream_in_flight", scope)
            self._counts["followers_coalesced"] += 1
            return IdempotencyAcquireResultV3("follower_await", _AcquiredKey(scope, entry))

    def _take_leader(self, scoped_key_hash: str) -> _Entry | None:
        """Remove the active entry only if it is the named generation."""
        active = self._inflight.get(scoped_key_hash)
        if active is None or (
            isinstance(scoped_key_hash, _AcquiredKey) and scoped_key_hash._entry is not active
        ):
            return None
        del self._inflight[scoped_key_hash]
        return active

    def complete_success(
        self,
        scoped_key_hash: str,
        *,
        status_code: int,
        response_bytes: bytes,
        content_type: str = "application/json",
    ) -> None:
        """Deliver every finished HTTP result; cache only size-eligible 2xx."""
        status = index(status_code)
        if not isinstance(response_bytes, bytes):
            raise TypeError("response_bytes must be bytes")
        payload = (status, response_bytes, content_type)
        with self._lock:
            entry = self._take_leader(scoped_key_hash)
            if entry is None:
                return
            entry.response = payload
            size = len(response_bytes)
            if 200 <= status < 300 and size <= self._max_bytes and self._max_entries and self._ttl:
                now = self._clock()
                self._expire(now)
                while self._cache and (
                    len(self._cache) >= self._max_entries or size + self._cached_bytes > self._max_bytes
                ):
                    self._remove_cached(next(iter(self._cache)))
                    self._counts["evictions"] += 1
                scope = str(scoped_key_hash)  # Store the digest, not the lease.
                self._cache[scope] = entry
                self._expires[scope] = now + self._ttl
                self._cached_bytes += size
            entry.ready.set()

    def abort_inflight(self, scoped_key_hash: str, *, error_message: str = "leader_aborted") -> None:
        """Release the lease and wake waiters without retaining caller error text."""
        with self._lock:
            entry = self._take_leader(scoped_key_hash)
            if entry is not None:
                entry.ready.set()

    def wait_for_leader(
        self, scoped_key_hash: str, *, timeout_s: float = 60.0
    ) -> IdempotencyAcquireResultV3 | None:
        """Wait without the registry lock; timeout/abort return no replay."""
        timeout = float(timeout_s)
        if not isfinite(timeout) or timeout < 0:
            raise ValueError("timeout_s must be finite and non-negative")
        if isinstance(scoped_key_hash, _AcquiredKey):
            entry = scoped_key_hash._entry
            if entry.owner is not self._owner:
                return None
        else:
            with self._lock:
                self._expire(self._clock())
                entry = self._inflight.get(scoped_key_hash) or self._cache.get(scoped_key_hash)
        if entry is None or not entry.ready.wait(timeout) or entry.response is None:
            return None
        return _replay(str(scoped_key_hash), entry.response)

    def stats(self) -> dict[str, int]:
        with self._lock:
            self._expire(self._clock())
            return {
                "cached_entries": len(self._cache),
                "cached_bytes": self._cached_bytes,
                "inflight_entries": len(self._inflight),
                **self._counts,
            }
