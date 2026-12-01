# cython: annotation_typing=False
"""Bound hot-prefix replication with stable rendezvous placement."""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass
from hashlib import blake2b
from math import exp, isfinite, log
from operator import index
import re
from threading import Lock
import time
from typing import Any
from uuid import uuid4


_HEX_KEY = re.compile(r"[0-9a-fA-F]{1,64}")
_MAX_WARM_HINTS = 1024
_HOLD_HINT_SECONDS = 1.0


@dataclass(frozen=True)
class HotPrefixReplicationPlanV3:
    prefix_key: str
    target_replicas: tuple[str, ...]
    selected_replica: str
    replication_factor: int
    hot_key_active: bool
    effective_demand: float
    reason: str


@dataclass(frozen=True)
class PrefixWarmHintV3:
    prefix_key: str
    newly_added_replicas: tuple[str, ...]
    replication_factor: int


@dataclass
class _Prefix:
    last_arrival_at: float
    last_scale_change_at: float
    active: int = 0
    rate_per_s: float = 0.0
    factor: int = 1
    next_rank: int = 0


def _normalize_prefix(key: str) -> str:
    if not isinstance(key, str) or not key.strip():
        raise ValueError("prefix_key must be non-empty text")
    if _HEX_KEY.fullmatch(key):
        return key.lower()
    return blake2b(key.encode("utf-8", errors="surrogatepass"), person=b"torad-prefix-key", digest_size=32).hexdigest()


def _rendezvous_order(prefix: str, replica_ids: Sequence[str]) -> tuple[str, ...]:
    if not replica_ids or any(not isinstance(replica, str) or not replica for replica in replica_ids):
        raise ValueError("healthy_replicas must contain at least one non-empty replica ID")
    prefix_bytes = prefix.encode("ascii") + b"\0"

    def weight(replica: str) -> tuple[bytes, str]:
        digest = blake2b(
            prefix_bytes + replica.encode("utf-8", errors="surrogatepass"),
            person=b"torad-prefix-hrw", digest_size=16,
        ).digest()
        return digest, replica

    return tuple(sorted(set(replica_ids), key=weight, reverse=True))


class SelectivePrefixReplicationControllerV3:
    """Choose from a bounded top-K HRW set using process-local route leases.

    Active leases, not recent arrivals, control K. Effective demand reports
    those leases plus a one-second hold hint times the decayed arrival rate.
    Pass the gateway's current replica loads for balancing within the set.

    Shrinking is evaluated before the next acquire, against work already in
    flight. A health change can limit the available set without resetting the
    prefix's desired replication factor or cooldown. Capacity exhaustion
    raises RuntimeError instead of evicting leases that still own work.
    """

    def __init__(
        self,
        *,
        per_replica_hot_concurrency: int = 8,
        scale_down_ratio: float = 0.6,
        max_replication_factor: int = 4,
        rate_half_life_s: float = 15.0,
        scale_down_cooldown_s: float = 10.0,
        max_tracked_prefixes: int = 8192,
        max_active_leases: int = 32768,
        clock: Callable[[], float] = time.monotonic,
        lease_ttl_s: float = 300.0,
    ) -> None:
        self._per_replica = index(per_replica_hot_concurrency)
        self._max_factor = index(max_replication_factor)
        self._max_prefixes = index(max_tracked_prefixes)
        self._max_leases = index(max_active_leases)
        if min(self._per_replica, self._max_factor, self._max_prefixes, self._max_leases) <= 0:
            raise ValueError("concurrency and capacity limits must be positive")
        if not 0 <= scale_down_ratio < 1:
            raise ValueError("scale_down_ratio must be in [0, 1)")
        if not isfinite(rate_half_life_s) or rate_half_life_s <= 0:
            raise ValueError("rate_half_life_s must be finite and positive")
        if not isfinite(scale_down_cooldown_s) or scale_down_cooldown_s < 0:
            raise ValueError("scale_down_cooldown_s must be finite and non-negative")

        self._rate_decay = log(2.0) / rate_half_life_s
        if not isfinite(self._rate_decay):
            raise ValueError("rate_half_life_s is too small")
        self._down_ratio = scale_down_ratio
        self._cooldown = scale_down_cooldown_s
        if not isfinite(lease_ttl_s) or lease_ttl_s <= 0:
            raise ValueError("lease_ttl_s must be finite and positive")
        self._lease_ttl = lease_ttl_s
        self._clock = clock
        self._lock = Lock()
        self._prefixes: dict[str, _Prefix] = {}
        self._idle: OrderedDict[str, None] = OrderedDict()
        self._leases: dict[str, tuple[str, str, float]] = {}
        self._active_by_replica: dict[str, int] = {}
        self._expired_leases = 0
        self._warm_hints: deque[PrefixWarmHintV3] = deque(maxlen=min(self._max_prefixes, _MAX_WARM_HINTS))
        self._acquires = 0
        self._releases = 0
        self._scale_ups = 0
        self._scale_downs = 0
        self._prefix_evictions = 0
        self._hints_dropped = 0

    def acquire_route(
        self,
        prefix_key: str,
        healthy_replicas: Sequence[str],
        *,
        replica_inflight: Mapping[str, int] | None = None,
        warm_replicas: AbstractSet[str] | None = None,
    ) -> tuple[HotPrefixReplicationPlanV3, str]:
        """Acquire one lease and select an eligible replica within the HRW set."""
        key = _normalize_prefix(prefix_key)
        ranked = _rendezvous_order(key, healthy_replicas)[:self._max_factor]
        loads = tuple(
            max(0, index(replica_inflight.get(replica, 0))) if replica_inflight is not None else 0
            for replica in ranked
        )
        warm_eligible = tuple(
            warm_replicas is not None and replica in warm_replicas and load < self._per_replica
            for replica, load in zip(ranked, loads)
        )
        lease_id = uuid4().hex

        with self._lock:
            now = self._clock()
            self._reap_expired(now)
            if len(self._leases) >= self._max_leases:
                raise RuntimeError("active route lease capacity exhausted")
            state = self._prefixes.get(key)
            if state is None:
                if len(self._prefixes) >= self._max_prefixes:
                    if not self._idle:
                        raise RuntimeError("tracked prefix capacity exhausted by active routes")
                    evicted, _ = self._idle.popitem(last=False)
                    del self._prefixes[evicted]
                    self._prefix_evictions += 1
                state = self._prefixes[key] = _Prefix(now, now)
            elif not state.active:
                del self._idle[key]

            reason = None
            if (
                state.factor > 1
                and now - state.last_scale_change_at >= self._cooldown
                and state.active <= (state.factor - 1) * self._per_replica * self._down_ratio
            ):
                state.factor -= 1
                state.last_scale_change_at = now
                self._scale_downs += 1
                reason = "scaled_down"

            state.active += 1
            elapsed = max(0.0, now - state.last_arrival_at)
            state.rate_per_s = state.rate_per_s * exp(-self._rate_decay * elapsed) + self._rate_decay
            state.last_arrival_at = now
            required = (state.active + self._per_replica - 1) // self._per_replica
            grown = min(required, len(ranked))
            if grown > state.factor:
                added = ranked[state.factor:grown]
                state.factor = grown
                state.last_scale_change_at = now
                self._scale_ups += 1
                reason = "scaled_up"
                if len(self._warm_hints) == self._warm_hints.maxlen:
                    self._hints_dropped += 1
                self._warm_hints.append(PrefixWarmHintV3(key, added, grown))

            k = min(state.factor, len(ranked))
            selected = min(range(k), key=lambda i: (
                not warm_eligible[i], loads[i], self._active_by_replica.get(ranked[i], 0),
                (i - state.next_rank) % k,
            ))
            replica = ranked[selected]
            state.next_rank = (selected + 1) % k
            self._active_by_replica[replica] = self._active_by_replica.get(replica, 0) + 1
            self._leases[lease_id] = (key, replica, now + self._lease_ttl)
            self._acquires += 1
            return HotPrefixReplicationPlanV3(
                key, ranked[:k], ranked[selected], k, k > 1,
                state.active + _HOLD_HINT_SECONDS * state.rate_per_s,
                reason or ("replicated_prefix" if k > 1 else "single_replica"),
            ), lease_id

    def _remove_lease(self, lease_id: str) -> bool:
        lease = self._leases.pop(lease_id, None)
        if lease is None:
            return False
        key, replica, _ = lease
        state = self._prefixes[key]
        state.active -= 1
        if not state.active:
            self._idle[key] = None
        remaining = self._active_by_replica[replica] - 1
        if remaining:
            self._active_by_replica[replica] = remaining
        else:
            del self._active_by_replica[replica]
        return True

    def _reap_expired(self, now: float) -> None:
        # A fixed TTL and monotonic insertion times put expiries in order.
        while self._leases:
            lease_id = next(iter(self._leases))
            if self._leases[lease_id][2] > now:
                break
            self._remove_lease(lease_id)
            self._expired_leases += 1

    def release_route(self, lease_id: str) -> bool:
        """Release exactly one acquired lease; duplicate releases do nothing."""
        with self._lock:
            if not self._remove_lease(lease_id):
                return False
            self._releases += 1
            return True

    def drain_warm_hints(self) -> list[PrefixWarmHintV3]:
        """Return pending best-effort warming work in order of scale-up."""
        with self._lock:
            hints = list(self._warm_hints)
            self._warm_hints.clear()
            return hints

    def stats(self) -> dict[str, Any]:
        with self._lock:
            self._reap_expired(self._clock())
            return {
                "tracked_prefixes": len(self._prefixes),
                "active_leases": len(self._leases),
                "hot_prefixes": sum(state.factor > 1 for state in self._prefixes.values()),
                "acquires": self._acquires,
                "releases": self._releases,
                "expired_leases": self._expired_leases,
                "scale_ups": self._scale_ups,
                "scale_downs": self._scale_downs,
                "prefix_evictions": self._prefix_evictions,
                "warm_hints_pending": len(self._warm_hints),
                "warm_hints_dropped": self._hints_dropped,
            }
