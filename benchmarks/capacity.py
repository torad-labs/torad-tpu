"""Deterministic, CPU-only what-if replay of a TPU serving fleet.

The defaults are planning coefficients, not a fit to every measured workload.
KV modes are represented by their page capacities; the model does not simulate
kernel-specific differences, Spot interruption, or CPU/network latency.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
from hashlib import blake2b
import math
from operator import index
from typing import Sequence


@dataclass(frozen=True)
class FleetTopologyConfigV3:
    name: str
    anchor_replicas: int = 1
    spot_replicas: int = 2
    max_batch_size: int = 16
    hbm_kv_pages_per_replica: int = 1280
    page_size: int = 1024
    draft_depth: int = 7
    mean_dspark_emitted_tokens: float = 3.2
    prefill_toks_per_ms: float = 38.0
    plain_step_ms_b1: float = 11.5
    plain_step_ms_slope_per_slot: float = 0.35
    dspark_cost_multiplier: float = 1.55
    anchor_hourly_usd: float = 16.80
    spot_hourly_usd: float = 5.04


@dataclass(frozen=True)
class SimulatedRequestSpec:
    arrival_ms: float
    tenant_id: str
    prefix_key: str
    prompt_tokens: int
    cached_prefix_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class SimulationReportV3:
    config_name: str
    completed_requests: int
    ttft_p50_ms: float
    ttft_p95_ms: float
    max_itl_p95_ms: float
    slo_attainment_ratio: float
    raw_output_tokens_per_sec: float
    goodput_tokens_per_sec: float
    hourly_fleet_cost_usd: float
    cost_per_million_goodput_tokens_usd: float
    prefix_affinity_hit_rate: float


@dataclass(slots=True)
class _Prefix:
    """Materialized prompt pages. Lookups can only skip tokens actually present."""

    tokens: int
    pages: int
    users: int = 0


@dataclass(slots=True)
class _Job:
    spec: SimulatedRequestSpec
    at: float
    prefill_left: int
    private_pages: int
    prefix: _Prefix | None
    cache_hit: bool
    steps_left: int = 0
    first_token_at: float | None = None
    last_token_at: float = 0.0
    max_itl: float = 0.0


@dataclass(slots=True)
class _Completion:
    ttft: float
    max_itl: float
    output_tokens: int
    cache_hit: bool


_Arrival = tuple[float, SimulatedRequestSpec, int]


def _integer(value: int, name: str, minimum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        value = index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _number(value: float, name: str, *, strictly_positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    if not math.isfinite(value) or value < 0 or (strictly_positive and value == 0):
        domain = "positive" if strictly_positive else "nonnegative"
        raise ValueError(f"{name} must be finite and {domain}")


def _validated_trace(trace: Sequence[SimulatedRequestSpec]) -> list[SimulatedRequestSpec]:
    for request in trace:
        _number(request.arrival_ms, "arrival_ms")
        _integer(request.prompt_tokens, "prompt_tokens", 0)
        cached = _integer(request.cached_prefix_tokens, "cached_prefix_tokens", 0)
        if cached > request.prompt_tokens:
            raise ValueError("cached_prefix_tokens cannot exceed prompt_tokens")
        _integer(request.output_tokens, "output_tokens", 1)
    return sorted(trace, key=lambda request: request.arrival_ms)


def _replica_count(config: FleetTopologyConfigV3) -> int:
    count = _integer(config.anchor_replicas, "anchor_replicas", 0)
    count += _integer(config.spot_replicas, "spot_replicas", 0)
    if not count:
        raise ValueError("the fleet must have at least one replica")
    for name in ("max_batch_size", "hbm_kv_pages_per_replica", "page_size", "mean_dspark_emitted_tokens"):
        if name == "mean_dspark_emitted_tokens":
            if not math.isfinite(config.mean_dspark_emitted_tokens) or config.mean_dspark_emitted_tokens < 1:
                raise ValueError("mean_dspark_emitted_tokens must be finite and >= 1")
        else:
            _integer(getattr(config, name), name, 1)
    _integer(config.draft_depth, "draft_depth", 0)
    for name in ("prefill_toks_per_ms", "plain_step_ms_b1", "dspark_cost_multiplier"):
        _number(getattr(config, name), name, strictly_positive=True)
    for name in ("plain_step_ms_slope_per_slot", "anchor_hourly_usd", "spot_hourly_usd"):
        _number(getattr(config, name), name)
    return count


def _pages(tokens: int, size: int) -> int:
    return (tokens + size - 1) // size


def _quantile(ordered: Sequence[float], percentile: float) -> float:
    if not ordered:
        return 0.0
    pos = (len(ordered) - 1) * percentile
    left = int(pos)
    right = min(left + 1, len(ordered) - 1)
    return ordered[left] + (ordered[right] - ordered[left]) * (pos - left)


class _Replica:
    """One serial device timeline with overlapping sequence lifetimes.

    Admission reserves each request's peak prompt plus output pages. Aligned
    prefix pages can be shared; a partial page still needs a private write
    slot. Warm entries and live sequences use the same physical page budget.
    """

    def __init__(self, config: FleetTopologyConfigV3, chunk: int, decode_interval: int):
        self.config = config
        self.chunk = chunk
        self.decode_interval = decode_interval
        self.emit_rate = min(config.mean_dspark_emitted_tokens, config.draft_depth + 1) if config.draft_depth else 1
        self.step_multiplier = config.dspark_cost_multiplier if config.draft_depth else 1
        self.cache: OrderedDict[str, _Prefix] = OrderedDict()
        self.cache_pages = self.pinned_pages = self.private_pages = 0
        self.prefill = deque()
        self.decode: list[_Job] = []
        self.completed: list[_Completion] = []
        self.now = 0.0
        self.decode_since_prefill = 0

    def _pin(self, prefix: _Prefix) -> None:
        if not prefix.users:
            self.pinned_pages += prefix.pages
        prefix.users += 1

    def _admit(self, at: float, spec: SimulatedRequestSpec, total_pages: int) -> bool:
        capacity = self.config.hbm_kv_pages_per_replica
        available = capacity - self.private_pages - self.pinned_pages
        prefix = self.cache.get(spec.prefix_key) if spec.prefix_key and spec.cached_prefix_tokens else None
        reuse = 0
        needed = total_pages
        if prefix is not None:
            reuse = min(prefix.tokens, spec.cached_prefix_tokens)
            needed = total_pages - reuse // self.config.page_size
            if needed + (prefix.pages if not prefix.users else 0) > available:
                prefix, reuse, needed = None, 0, total_pages
        if needed > available:
            return False

        while self.private_pages + self.cache_pages + needed > capacity:
            evicted = next(key for key, value in self.cache.items() if not value.users and value is not prefix)
            self.cache_pages -= self.cache.pop(evicted).pages
        if prefix is not None:
            self._pin(prefix)
            self.cache.move_to_end(spec.prefix_key)
        self.private_pages += needed
        job = _Job(spec, at, spec.prompt_tokens - reuse, needed, prefix, reuse > 0)
        if job.prefill_left:
            self.prefill.append(job)
        else:
            self._start_decode(job, spec.output_tokens)
        return True

    def _warm(self, job: _Job) -> None:
        key = job.spec.prefix_key
        if not key:
            return
        prefix = self.cache.get(key)
        if prefix is None:
            prefix = self.cache[key] = _Prefix(0, 0)
        if job.prefix is None:
            self._pin(prefix)
            job.prefix = prefix
        if job.spec.prompt_tokens > prefix.tokens:
            pages = _pages(job.spec.prompt_tokens, self.config.page_size)
            added = pages - prefix.pages
            # Transfer ownership from already reserved pages, never allocate
            # a second copy just to keep the prompt in the warm LRU.
            prefix.tokens = job.spec.prompt_tokens
            prefix.pages = pages
            job.private_pages -= added
            self.private_pages -= added
            self.cache_pages += added
            self.pinned_pages += added
        self.cache.move_to_end(key)

    def _finish(self, job: _Job) -> None:
        self.private_pages -= job.private_pages
        if job.prefix is not None:
            job.prefix.users -= 1
            if not job.prefix.users:
                self.pinned_pages -= job.prefix.pages
        self.completed.append(_Completion(
            job.first_token_at - job.at, job.max_itl, job.spec.output_tokens, job.cache_hit,
        ))

    def _start_decode(self, job: _Job, tokens_left: int) -> None:
        if not tokens_left:
            self._finish(job)
            return
        # If bursts emit floor(k * rate) tokens after k steps, this is the
        # first step whose cumulative budget covers the remaining tokens.
        job.steps_left = math.ceil(math.nextafter(tokens_left / self.emit_rate, 0.0))
        self.decode.append(job)

    def _prefill_event(self) -> None:
        job = self.prefill[0]
        spent = min(self.chunk, job.prefill_left)
        self.now += spent / self.config.prefill_toks_per_ms
        self.decode_since_prefill = 0
        job.prefill_left -= spent
        if not job.prefill_left:
            self.prefill.popleft()
            self._warm(job)
            job.first_token_at = job.last_token_at = self.now
            self._start_decode(job, job.spec.output_tokens - 1)

    def _decode_event(self, next_arrival: float | None) -> None:
        latency = (self.config.plain_step_ms_b1
                   + self.config.plain_step_ms_slope_per_slot * (len(self.decode) - 1)) * self.step_multiplier
        # Collapse steps only when the batch, slot pressure and pending
        # prefill decision cannot change. Idle periods also jump to arrivals.
        count = min(job.steps_left for job in self.decode)
        if next_arrival is not None:
            gap = next_arrival - self.now
            if gap <= 0:
                count = 1
            elif gap < count * latency:
                count = min(count, max(1, math.ceil(gap / latency)))
        if self.prefill:
            count = min(count, self.decode_interval - self.decode_since_prefill)
        first_step = self.now + latency
        self.now += latency * count
        self.decode_since_prefill += count
        ongoing = []
        for job in self.decode:
            if job.first_token_at is None:
                job.first_token_at = first_step
            else:
                job.max_itl = max(job.max_itl, first_step - job.last_token_at)
            if count > 1:
                job.max_itl = max(job.max_itl, latency)
            job.last_token_at = self.now
            job.steps_left -= count
            if job.steps_left:
                ongoing.append(job)
            else:
                self._finish(job)
        self.decode = ongoing

    def run(self, arrivals: Sequence[_Arrival]) -> None:
        pending = deque()
        cursor = 0
        while cursor < len(arrivals) or pending or self.prefill or self.decode:
            while cursor < len(arrivals) and arrivals[cursor][0] <= self.now:
                pending.append(arrivals[cursor])
                cursor += 1
            while pending and len(self.prefill) + len(self.decode) < self.config.max_batch_size:
                if not self._admit(*pending[0]):
                    break
                pending.popleft()
            next_arrival = arrivals[cursor][0] if cursor < len(arrivals) else None
            if self.prefill and (not self.decode or self.decode_since_prefill >= self.decode_interval):
                self._prefill_event()
            elif self.decode:
                self._decode_event(next_arrival)
            elif next_arrival is not None:
                self.now = next_arrival
                self.decode_since_prefill = 0
            else:
                break


class DiscreteEventFleetSimulatorV3:
    """Replay stable prefix placement and FCFS admission on independent replicas.

    A nonempty prefix key identifies the same reusable content on every turn;
    callers should namespace keys whenever cross-tenant reuse is disallowed.
    Fully cached prompts still need one decode step to emit. Requests whose peak
    cannot fit a replica are not completed and count against SLO attainment.
    Costs assume every configured replica is billed throughout the interval from
    first arrival through the last completion or last arrival, whichever is later.
    """

    def __init__(
        self,
        *,
        ttft_slo_ms: float = 1500.0,
        itl_slo_ms: float = 250.0,
        prefill_chunk_budget: int = 1024,
        decode_steps_per_prefill: int = 2,
    ):
        _number(ttft_slo_ms, "ttft_slo_ms")
        _number(itl_slo_ms, "itl_slo_ms")
        self._ttft_slo = ttft_slo_ms
        self._itl_slo = itl_slo_ms
        self._chunk = _integer(prefill_chunk_budget, "prefill_chunk_budget", 1)
        self._interval = _integer(decode_steps_per_prefill, "decode_steps_per_prefill", 1)

    def simulate(
        self, config: FleetTopologyConfigV3, trace: Sequence[SimulatedRequestSpec],
    ) -> SimulationReportV3:
        return self._simulate(config, _validated_trace(trace))

    def _simulate(self, config: FleetTopologyConfigV3, trace: Sequence[SimulatedRequestSpec]) -> SimulationReportV3:
        replicas = _replica_count(config)
        routed: dict[int, list[_Arrival]] = {}
        assignments = {}
        unkeyed = 0
        origin = trace[0].arrival_ms if trace else 0.0
        end = trace[-1].arrival_ms - origin if trace else 0.0
        for spec in trace:
            pages = _pages(spec.prompt_tokens + spec.output_tokens, config.page_size)
            if pages > config.hbm_kv_pages_per_replica:
                continue
            key = spec.prefix_key
            if key:
                replica = assignments.get(key)
                if replica is None:
                    digest = blake2b(key.encode("utf-8"), digest_size=8).digest()
                    replica = int.from_bytes(digest, "big") % replicas
                    assignments[key] = replica
            else:
                replica = unkeyed % replicas
                unkeyed += 1
            routed.setdefault(replica, []).append((spec.arrival_ms - origin, spec, pages))

        completed = []
        for arrivals in routed.values():
            device = _Replica(config, self._chunk, self._interval)
            device.run(arrivals)
            completed.extend(device.completed)
            end = max(end, device.now)
        total_tokens = slo_tokens = slo_count = hits = 0
        for item in completed:
            total_tokens += item.output_tokens
            hits += item.cache_hit
            if item.ttft <= self._ttft_slo and item.max_itl <= self._itl_slo:
                slo_tokens += item.output_tokens
                slo_count += 1
        duration_s = end / 1000
        ttfts = sorted(item.ttft for item in completed)
        gaps = sorted(item.max_itl for item in completed)
        hourly_cost = config.anchor_replicas * config.anchor_hourly_usd + config.spot_replicas * config.spot_hourly_usd
        raw = total_tokens / duration_s if duration_s else 0.0
        goodput = slo_tokens / duration_s if duration_s else 0.0
        return SimulationReportV3(
            config.name, len(completed), _quantile(ttfts, 0.50), _quantile(ttfts, 0.95),
            _quantile(gaps, 0.95), slo_count / len(trace) if trace else 0.0,
            raw, goodput, hourly_cost, hourly_cost * 1_000_000 / (3600 * goodput) if goodput else math.inf,
            hits / len(completed) if completed else 0.0,
        )

    def rank_configurations(
        self,
        configs: Sequence[FleetTopologyConfigV3],
        trace: Sequence[SimulatedRequestSpec],
        *,
        min_slo_attainment: float = 0.95,
    ) -> list[SimulationReportV3]:
        if not 0 <= min_slo_attainment <= 1:
            raise ValueError("min_slo_attainment must be between zero and one")
        ordered = _validated_trace(trace)

        def rank(report: SimulationReportV3):
            cost = report.cost_per_million_goodput_tokens_usd
            if report.slo_attainment_ratio >= min_slo_attainment:
                return 0, cost, -report.slo_attainment_ratio, report.config_name
            return 1, -report.slo_attainment_ratio, cost, report.config_name

        return sorted((self._simulate(config, ordered) for config in configs), key=rank)


def format_simulation_comparison_markdown(reports: Sequence[SimulationReportV3]) -> str:
    """Render the comparison in the supplied (typically ranked) order."""
    lines = [
        "# Fleet capacity replay", "",
        "| Configuration | Completed | TTFT p50 (ms) | TTFT p95 (ms) | Max ITL p95 (ms) |"
        " SLO | Raw tok/s | Goodput tok/s | USD/hour | USD/M goodput tokens | Prefix hits |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for report in reports:
        label = " ".join(report.config_name.splitlines()).replace("|", r"\|")
        cost = report.cost_per_million_goodput_tokens_usd
        price = f"{cost:.2f}" if math.isfinite(cost) else "—"
        lines.append(
            f"| {label} | {report.completed_requests} | {report.ttft_p50_ms:.2f} | {report.ttft_p95_ms:.2f} |"
            f" {report.max_itl_p95_ms:.2f} | {report.slo_attainment_ratio:.1%} |"
            f" {report.raw_output_tokens_per_sec:.2f} | {report.goodput_tokens_per_sec:.2f} |"
            f" {report.hourly_fleet_cost_usd:.2f} | {price} | {report.prefix_affinity_hit_rate:.1%} |"
        )
    return "\n".join(lines) + "\n"
