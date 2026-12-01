"""Cache-aware bounded-load consistent-hash router for torad-tpu-serve fleets.

Routes inference requests to v5p-8 replicas while preserving multi-turn KV
prefix-cache affinity across GCP Spot slices and scale-to-zero pools.

Design notes:
- Sticky session affinity wins up to a load ceiling, so a replica holding
  ~200K tokens of warm KV is not abandoned over a tiny load imbalance.
- A bounded-load consistent hash (à la Google's "consistent hashing with
  bounded loads") spreads stateless/prefix traffic evenly by walking the ring
  clockwise to the first replica whose load is under the cap.
- Spot preemption arrives as a 30s notice; the replica then reports 503
  draining via /health and routes fail over to healthy replicas.
- Local in-flight deltas bridge the gap between 1s health polls so bursts
  don't stampede a single replica.
"""

from __future__ import annotations

import asyncio
import bisect
import hashlib
import json
import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Tuple

__all__ = [
    "ReplicaHealthSnapshot",
    "RouteDecision",
    "NoHealthyReplicaError",
    "BoundedLoadConsistentHashRingV3",
    "AsyncFleetHealthPollerV3",
    "extract_routing_prefix_key",
]


def _hash_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _hash_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)


# ---------------------------------------------------------------------------
# Health snapshot
# ---------------------------------------------------------------------------


@dataclass
class ReplicaHealthSnapshot:
    """Point-in-time view of one torad-tpu-serve replica's /health."""

    replica_id: str
    base_url: str
    healthy: bool = True
    draining: bool = False
    preempted: bool = False
    scheduler_alive: bool = True
    active_decode_sessions: int = 0
    prefilling_sessions: int = 0
    pending_requests: int = 0
    inflight_requests: int = 0
    idle_seconds: float = 0.0
    max_batch_size: int = 32
    max_context: int = 327_680
    chip0_hbm_gib: float = 0.0
    updated_at_monotonic: float = 0.0
    consecutive_failures: int = 0

    @property
    def effective_load(self) -> int:
        """Weighted load: prefills and pending requests cost 2 decodes."""
        return (
            self.active_decode_sessions
            + 2 * self.prefilling_sessions
            + 2 * self.pending_requests
        )

    @property
    def can_accept_new_turns(self) -> bool:
        return (
            self.healthy
            and self.scheduler_alive
            and not self.draining
            and not self.preempted
            and (self.active_decode_sessions + self.prefilling_sessions)
            < self.max_batch_size
        )

    @classmethod
    def from_health_payload(
        cls,
        replica_id: str,
        base_url: str,
        payload: Mapping[str, Any],
        *,
        status_code: int = 200,
        max_batch_size: int = 32,
        now: float = 0.0,
    ) -> "ReplicaHealthSnapshot":
        draining = bool(
            status_code == 503
            or str(payload.get("status", "")).lower() == "draining"
            or payload.get("draining") is True
        )
        scheduler_alive = bool(payload.get("scheduler_alive", True))
        # A 503 draining reply is still a valid, well-formed health signal;
        # it means "finish in-flight, accept nothing new", not "bricked".
        healthy = (status_code in (200, 503)) and scheduler_alive
        return cls(
            replica_id=replica_id,
            base_url=base_url,
            healthy=healthy,
            draining=draining,
            preempted=bool(payload.get("preempted", False)),
            scheduler_alive=scheduler_alive,
            active_decode_sessions=int(payload.get("active_decode_sessions", 0)),
            prefilling_sessions=int(payload.get("prefilling_sessions", 0)),
            pending_requests=int(payload.get("pending_requests", 0)),
            inflight_requests=int(payload.get("inflight_requests", 0)),
            idle_seconds=float(payload.get("idle_seconds", 0.0)),
            max_batch_size=max_batch_size,
            max_context=int(payload.get("max_context", 327_680)),
            chip0_hbm_gib=float(payload.get("chip0_hbm_gib", 0.0)),
            updated_at_monotonic=now,
            consecutive_failures=0,
        )


# ---------------------------------------------------------------------------
# Prefix-key extraction
# ---------------------------------------------------------------------------


def _flatten_content(content: Any) -> str:
    """Flatten Anthropic/OpenAI message content into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping):
                btype = str(block.get("type") or "text")
                if btype in ("text", "input_text", "output_text"):
                    text = block.get("text") or block.get("content") or ""
                    if text:
                        parts.append(str(text))
                elif isinstance(block.get("content"), str):
                    parts.append(str(block["content"]))
        return "\n".join(parts)
    return str(content)


def _system_text(body: Mapping[str, Any]) -> str:
    # Anthropic top-level `system`: string or block list.
    system = body.get("system")
    chunks: List[str] = []
    if isinstance(system, str):
        chunks.append(system)
    elif isinstance(system, list):
        chunks.append(_flatten_content(system))
    # OpenAI-style system/developer messages.
    for msg in body.get("messages") or []:
        if isinstance(msg, Mapping) and str(msg.get("role")) in ("system", "developer"):
            chunks.append(_flatten_content(msg.get("content")))
    return "\n".join(c for c in chunks if c)


def _tool_name(tool: Any) -> Optional[str]:
    if isinstance(tool, str):
        return tool
    if not isinstance(tool, Mapping):
        return None
    # Anthropic: {"name": ...}; OpenAI: {"type": "function", "function": {"name": ...}}
    fn = tool.get("function")
    if isinstance(fn, Mapping) and fn.get("name"):
        return str(fn["name"])
    name = tool.get("name")
    if name:
        return str(name)
    return None


def _tool_names(body: Mapping[str, Any]) -> List[str]:
    tools = body.get("tools")
    if not isinstance(tools, list):
        return []
    names = [n for n in (_tool_name(t) for t in tools) if n]
    return sorted(names)


def _first_user_text(body: Mapping[str, Any], limit: int) -> str:
    for msg in body.get("messages") or []:
        if isinstance(msg, Mapping) and str(msg.get("role")) == "user":
            return _flatten_content(msg.get("content"))[:limit]
    return ""


def extract_routing_prefix_key(
    body: Mapping[str, Any],
    headers: Optional[Mapping[str, str]] = None,
    *,
    prefix_chars: int = 4096,
) -> Tuple[str, str]:
    """Return (key_kind, key) for routing.

    key_kind is one of "session", "prefix", "stateless". For "stateless" the
    key is the empty string; the other kinds carry a sha256 hex digest.
    """
    if not isinstance(body, Mapping):
        body = {}

    lower_headers: Dict[str, str] = {}
    if headers:
        for k, v in headers.items():
            if v is not None:
                lower_headers[str(k).lower()] = str(v)

    session = (
        lower_headers.get("x-torad-session-id")
        or lower_headers.get("x-session-id")
    )
    if not session:
        metadata = body.get("metadata")
        if isinstance(metadata, Mapping):
            session = metadata.get("session_id") or metadata.get("user_id")
    if not session:
        user = body.get("user")
        if isinstance(user, str) and user:
            session = user
    if session:
        return "session", _hash_hex(str(session))

    system_text = _system_text(body)
    tools = _tool_names(body)
    user_text = _first_user_text(body, prefix_chars)
    if not system_text and not tools and not user_text:
        return "stateless", ""

    canonical = json.dumps(
        {"system": system_text, "tools": tools, "user": user_text},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return "prefix", _hash_hex(canonical)


# ---------------------------------------------------------------------------
# Routing decision
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RouteDecision:
    replica_id: str
    base_url: str
    reason: str  # sticky_session|consistent_hash|bounded_load_spillover|spot_failover|scale_to_zero_pack|least_loaded_fallback
    key_kind: str
    routing_key: str
    effective_load: int


class NoHealthyReplicaError(RuntimeError):
    """Raised when no replica can accept a new turn right now."""


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------


class BoundedLoadConsistentHashRingV3:
    """Cache-aware consistent-hash router with bounded loads and spot failover."""

    def __init__(
        self,
        vnodes_per_replica: int = 128,
        load_factor_c: float = 1.25,
        session_ttl_s: float = 1800.0,
        max_session_entries: int = 16384,
        sticky_overload_slack: int = 4,
        max_pending_per_replica: int = 8,
        pack_for_scale_to_zero: bool = False,
        pack_watermark_load: int = 16,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.vnodes_per_replica = int(vnodes_per_replica)
        self.load_factor_c = float(load_factor_c)
        self.session_ttl_s = float(session_ttl_s)
        self.max_session_entries = int(max_session_entries)
        self.sticky_overload_slack = int(sticky_overload_slack)
        self.max_pending_per_replica = int(max_pending_per_replica)
        self.pack_for_scale_to_zero = bool(pack_for_scale_to_zero)
        self.pack_watermark_load = int(pack_watermark_load)
        self._clock = clock

        self._lock = threading.Lock()
        self._replicas: Dict[str, ReplicaHealthSnapshot] = {}
        self._local_delta: Dict[str, int] = {}
        self._ring: List[Tuple[int, str]] = []
        self._ring_points: List[int] = []
        # affinity: "kind:key" -> (replica_id, expiry_monotonic)
        self._affinity: "OrderedDict[str, Tuple[str, float]]" = OrderedDict()

        self.total_routed = 0
        self.sticky_hits = 0
        self.consistent_hash_hits = 0
        self.bounded_spillovers = 0
        self.spot_failovers = 0
        self.unhealthy_failovers = 0
        self.scale_to_zero_packs = 0

    # -- replica management --------------------------------------------------

    def upsert_replica(self, snapshot: ReplicaHealthSnapshot) -> None:
        with self._lock:
            self._replicas[snapshot.replica_id] = snapshot
            self._rebuild_ring()

    def remove_replica(self, replica_id: str) -> None:
        with self._lock:
            self._replicas.pop(replica_id, None)
            self._local_delta.pop(replica_id, None)
            self._rebuild_ring()

    def mark_probe_failure(self, replica_id: str, *, unhealthy_after: int = 2) -> None:
        with self._lock:
            snap = self._replicas.get(replica_id)
            if snap is None:
                return
            snap.consecutive_failures += 1
            if snap.consecutive_failures >= unhealthy_after:
                snap.healthy = False

    # -- local in-flight accounting ------------------------------------------

    def record_local_dispatch(self, replica_id: str) -> None:
        with self._lock:
            self._local_delta[replica_id] = self._local_delta.get(replica_id, 0) + 1

    def record_local_complete(self, replica_id: str) -> None:
        with self._lock:
            cur = self._local_delta.get(replica_id, 0)
            self._local_delta[replica_id] = max(0, cur - 1)

    # -- routing -------------------------------------------------------------

    def route_request(
        self,
        body: Mapping[str, Any],
        headers: Optional[Mapping[str, str]] = None,
        *,
        prompt_tokens_estimate: int = 0,
    ) -> RouteDecision:
        key_kind, routing_key = extract_routing_prefix_key(body, headers)
        with self._lock:
            return self._route_locked(key_kind, routing_key, prompt_tokens_estimate)

    def _route_locked(
        self, key_kind: str, routing_key: str, prompt_tokens_estimate: int
    ) -> RouteDecision:
        now = self._clock()
        snapshots = list(self._replicas.values())

        def load_of(s: ReplicaHealthSnapshot) -> int:
            return s.effective_load + self._local_delta.get(s.replica_id, 0)

        def base_ok(s: ReplicaHealthSnapshot) -> bool:
            return s.can_accept_new_turns

        def ctx_ok(s: ReplicaHealthSnapshot) -> bool:
            return s.max_context >= prompt_tokens_estimate

        gated = [s for s in snapshots if base_ok(s) and ctx_ok(s)]
        if not gated:
            raise NoHealthyReplicaError(
                f"no replica available ({len(snapshots)} known, "
                f"prompt_tokens_estimate={prompt_tokens_estimate})"
            )

        low_pending = [s for s in gated if s.pending_requests <= self.max_pending_per_replica]
        candidates = low_pending if low_pending else gated

        total_load = sum(load_of(s) for s in candidates)
        bounded_cap = max(
            4,
            math.ceil(self.load_factor_c * max(1.0, total_load / len(candidates))),
        )

        affinity_key = f"{key_kind}:{routing_key}"

        # 1) Sticky session / prefix affinity.
        if key_kind in ("session", "prefix"):
            hit = self._affinity_lookup(affinity_key, now)
            if hit is not None:
                prev_id, _ = hit
                prev = self._replicas.get(prev_id)
                if prev is not None and can_accept(prev, prompt_tokens_estimate):
                    prev_load = load_of(prev)
                    if prev_load <= bounded_cap + self.sticky_overload_slack:
                        self._affinity_touch(affinity_key, prev_id, now)
                        self.sticky_hits += 1
                        self.total_routed += 1
                        return RouteDecision(
                            replica_id=prev.replica_id,
                            base_url=prev.base_url,
                            reason="sticky_session",
                            key_kind=key_kind,
                            routing_key=routing_key,
                            effective_load=prev_load,
                        )
                    # Overloaded beyond slack: fall through to hash routing.
                else:
                    draining = bool(prev is not None and (prev.draining or prev.preempted))
                    if draining:
                        self.spot_failovers += 1
                    elif prev is not None:
                        self.unhealthy_failovers += 1
                    self._affinity_remove(affinity_key)
                    if draining:
                        chosen = self._hash_walk(candidates, routing_key, bounded_cap, pack=self.pack_for_scale_to_zero)
                        chosen_reason = "spot_failover"
                        load = load_of(chosen)
                        self._affinity_store(affinity_key, chosen.replica_id, now)
                        self.total_routed += 1
                        return RouteDecision(
                            replica_id=chosen.replica_id,
                            base_url=chosen.base_url,
                            reason=chosen_reason,
                            key_kind=key_kind,
                            routing_key=routing_key,
                            effective_load=load,
                        )

        # 2) Scale-to-zero packing: restrict to warm replicas when possible.
        pack_reason = False
        if self.pack_for_scale_to_zero:
            warm = [
                s
                for s in candidates
                if (load_of(s) > 0 or s.idle_seconds < 60.0)
                and load_of(s) < self.pack_watermark_load
            ]
            cold_exists = any(s.idle_seconds >= 60.0 for s in candidates)
            if warm and cold_exists:
                candidates = warm
                pack_reason = True
                self.scale_to_zero_packs += 1

        # 3) Bounded-load consistent hash walk (or stateless fallback).
        if key_kind == "stateless":
            chosen = min(candidates, key=lambda s: (load_of(s), s.replica_id))
            reason = "least_loaded_fallback"
        else:
            chosen, reason = self._hash_walk_with_reason(
                candidates, routing_key, bounded_cap, pack=pack_reason
            )

        if key_kind in ("session", "prefix"):
            self._affinity_store(affinity_key, chosen.replica_id, now)

        if reason == "consistent_hash":
            self.consistent_hash_hits += 1
        elif reason == "bounded_load_spillover":
            self.bounded_spillovers += 1

        self.total_routed += 1
        return RouteDecision(
            replica_id=chosen.replica_id,
            base_url=chosen.base_url,
            reason=reason,
            key_kind=key_kind,
            routing_key=routing_key,
            effective_load=load_of(chosen),
        )

    # -- internals ------------------------------------------------------------

    def _rebuild_ring(self) -> None:
        pts: List[Tuple[int, str]] = []
        for rid in self._replicas:
            for v in range(self.vnodes_per_replica):
                pts.append((_hash_int(f"{rid}#{v}"), rid))
        pts.sort(key=lambda item: item[0])
        self._ring = pts
        self._ring_points = [p for p, _ in pts]

    def _hash_walk(
        self,
        candidates: List[ReplicaHealthSnapshot],
        key: str,
        bounded_cap: int,
        pack: bool,
    ) -> ReplicaHealthSnapshot:
        chosen, _reason = self._hash_walk_with_reason(candidates, key, bounded_cap, pack)
        return chosen

    def _hash_walk_with_reason(
        self,
        candidates: List[ReplicaHealthSnapshot],
        key: str,
        bounded_cap: int,
        pack: bool,
    ) -> Tuple[ReplicaHealthSnapshot, str]:
        by_id = {s.replica_id: s for s in candidates}
        if not self._ring or not by_id:
            chosen = min(candidates, key=lambda s: s.replica_id)
            return chosen, "consistent_hash"

        h = _hash_int(key)
        start = bisect.bisect_left(self._ring_points, h)
        if start >= len(self._ring):
            start = 0

        seen = set()
        first_candidate: Optional[ReplicaHealthSnapshot] = None
        n = len(self._ring)
        idx = start
        walked = 0
        while walked < n:
            _, rid = self._ring[idx]
            if rid not in seen and rid in by_id:
                seen.add(rid)
                snap = by_id[rid]
                if first_candidate is None:
                    first_candidate = snap
                if self._load_of(snap) <= bounded_cap:
                    if len(seen) == 1:
                        reason = "scale_to_zero_pack" if pack else "consistent_hash"
                    else:
                        reason = "bounded_load_spillover"
                    return snap, reason
            idx = (idx + 1) % n
            walked += 1

        # Everyone over cap: spill to the least-loaded candidate.
        fallback = min(candidates, key=lambda s: (self._load_of(s), s.replica_id))
        return fallback, "bounded_load_spillover"

    def _load_of(self, snap: ReplicaHealthSnapshot) -> int:
        return snap.effective_load + self._local_delta.get(snap.replica_id, 0)

    # affinity helpers (callers hold the lock)

    def _affinity_lookup(self, key: str, now: float):
        entry = self._affinity.get(key)
        if entry is None:
            return None
        rid, expiry = entry
        if now >= expiry:
            self._affinity_remove(key)
            return None
        return entry

    def _affinity_touch(self, key: str, replica_id: str, now: float) -> None:
        self._affinity[key] = (replica_id, now + self.session_ttl_s)
        self._affinity.move_to_end(key)

    def _affinity_store(self, key: str, replica_id: str, now: float) -> None:
        self._affinity[key] = (replica_id, now + self.session_ttl_s)
        self._affinity.move_to_end(key)
        while len(self._affinity) > self.max_session_entries:
            self._affinity.popitem(last=False)

    def _affinity_remove(self, key: str) -> None:
        self._affinity.pop(key, None)

    # -- telemetry ------------------------------------------------------------

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "total_routed": self.total_routed,
                "sticky_hits": self.sticky_hits,
                "consistent_hash_hits": self.consistent_hash_hits,
                "bounded_spillovers": self.bounded_spillovers,
                "spot_failovers": self.spot_failovers,
                "unhealthy_failovers": self.unhealthy_failovers,
                "scale_to_zero_packs": self.scale_to_zero_packs,
                "active_affinities": len(self._affinity),
                "replicas": {
                    rid: {
                        "healthy": s.healthy,
                        "draining": s.draining,
                        "preempted": s.preempted,
                        "scheduler_alive": s.scheduler_alive,
                        "effective_load": self._load_of(s),
                        "effective_load_raw": s.effective_load,
                        "local_inflight_delta": self._local_delta.get(rid, 0),
                        "active_decode_sessions": s.active_decode_sessions,
                        "prefilling_sessions": s.prefilling_sessions,
                        "pending_requests": s.pending_requests,
                        "idle_seconds": s.idle_seconds,
                        "consecutive_failures": s.consecutive_failures,
                    }
                    for rid, s in self._replicas.items()
                },
            }


def can_accept(snap: ReplicaHealthSnapshot, prompt_tokens_estimate: int) -> bool:
    return snap.can_accept_new_turns and snap.max_context >= prompt_tokens_estimate


# ---------------------------------------------------------------------------
# Async health poller
# ---------------------------------------------------------------------------


async def _default_fetch(url: str, timeout_s: float) -> Tuple[int, Dict[str, Any]]:
    import httpx  # lazy: third-party import only when actually polling

    async with httpx.AsyncClient(timeout=timeout_s) as client:
        resp = await client.get(url)
        try:
            payload = resp.json()
        except Exception:
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        return resp.status_code, payload


class AsyncFleetHealthPollerV3:
    """Polls replica /health endpoints and feeds the router."""

    def __init__(
        self,
        router: BoundedLoadConsistentHashRingV3,
        replicas: Mapping[str, str],
        poll_interval_s: float = 1.0,
        fetch_fn: Optional[Callable[[str], Awaitable[Tuple[int, Dict[str, Any]]]]] = None,
        timeout_s: float = 2.0,
        unhealthy_after: int = 2,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.router = router
        self.replicas = dict(replicas)
        self.poll_interval_s = float(poll_interval_s)
        self.timeout_s = float(timeout_s)
        self.unhealthy_after = int(unhealthy_after)
        self._clock = clock
        self._fetch_fn = fetch_fn
        self._task: Optional[asyncio.Task] = None
        self._stop_event: Optional[asyncio.Event] = None

    async def _fetch(self, url: str) -> Tuple[int, Dict[str, Any]]:
        if self._fetch_fn is not None:
            return await self._fetch_fn(url)
        return await _default_fetch(url, self.timeout_s)

    async def poll_once(self) -> Dict[str, ReplicaHealthSnapshot]:
        snapshots: Dict[str, ReplicaHealthSnapshot] = {}
        now = self._clock()
        for rid, base in self.replicas.items():
            url = base.rstrip("/") + "/health"
            try:
                status_code, payload = await self._fetch(url)
            except Exception:
                self.router.mark_probe_failure(rid, unhealthy_after=self.unhealthy_after)
                cur = self.router._replicas.get(rid)  # noqa: SLF001 - same module family
                if cur is not None:
                    snap = ReplicaHealthSnapshot(
                        replica_id=rid,
                        base_url=base,
                        healthy=cur.healthy,
                        draining=cur.draining,
                        preempted=cur.preempted,
                        scheduler_alive=cur.scheduler_alive,
                        active_decode_sessions=cur.active_decode_sessions,
                        prefilling_sessions=cur.prefilling_sessions,
                        pending_requests=cur.pending_requests,
                        inflight_requests=cur.inflight_requests,
                        idle_seconds=cur.idle_seconds,
                        max_batch_size=cur.max_batch_size,
                        max_context=cur.max_context,
                        chip0_hbm_gib=cur.chip0_hbm_gib,
                        updated_at_monotonic=now,
                        consecutive_failures=cur.consecutive_failures,
                    )
                    snapshots[rid] = snap
                continue
            snap = ReplicaHealthSnapshot.from_health_payload(
                rid, base, payload, status_code=status_code, now=now
            )
            self.router.upsert_replica(snap)
            snapshots[rid] = snap
        return snapshots

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event = asyncio.Event()

        async def loop() -> None:
            assert self._stop_event is not None
            while not self._stop_event.is_set():
                await self.poll_once()
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=self.poll_interval_s)
                except asyncio.TimeoutError:
                    pass

        self._task = asyncio.create_task(loop())

    async def stop(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        task = self._task
        self._task = None
        if task is not None:
            await task
