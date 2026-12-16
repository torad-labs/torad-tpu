"""Fleet metric exposition and per-replica alert transitions."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from math import isfinite
from numbers import Integral, Real
from operator import index
import re
from threading import Lock
from typing import Any


_METRIC = r"[A-Za-z_:][A-Za-z0-9_:]*"
_LABEL = r"[A-Za-z_][A-Za-z0-9_]*"
_QUOTED = r'"(?:[^"\\\n]|\\["\\n])*"'
_HEADER = re.compile(rf"#\s+(HELP|TYPE|UNIT)\s+({_METRIC})(?:[ \t]+(.*))?")
_SAMPLE = re.compile(rf'({_METRIC})(?:\{{((?:[^"}}]|{_QUOTED})*)\}})?[ \t]+(.+)')
_LABEL_PAIR = re.compile(rf"\s*({_LABEL})\s*=\s*({_QUOTED})\s*")
_FAMILY_SUFFIXES = {
    "counter": ("_total", "_created"),
    "histogram": ("_bucket", "_count", "_sum", "_created"),
    "gaugehistogram": ("_bucket", "_gcount", "_gsum"),
    "summary": ("_count", "_sum", "_created"),
    "info": ("_info",),
}


def quote_prometheus_label(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')
    return f'"{escaped}"'


def _replica_labels(raw: str, name: str, quoted_replica_id: str) -> str:
    labels: dict[str, str] = {}
    offset = 0
    while raw[offset:].strip():
        match = _LABEL_PAIR.match(raw, offset)
        if match is None:
            raise ValueError(f"invalid Prometheus labels: {raw!r}")
        key, value = match.groups()
        if key in labels:
            raise ValueError(f"duplicate Prometheus label: {key}")
        labels[key] = value
        offset = match.end()
        if offset < len(raw):
            if raw[offset] != ",":
                raise ValueError(f"expected comma in Prometheus labels: {raw!r}")
            offset += 1

    # Keep gateway-exported target identities without confusing them with
    # the identity of the replica whose block is being merged.
    renamed = name
    while renamed in labels:
        renamed = "exported_" + renamed
    return ",".join(
        [f"{renamed if key == name else key}={value}" for key, value in labels.items()]
        + [f"{name}={quoted_replica_id}"]
    )


def _classic_header(name: str, kind: str | None) -> tuple[str, str | None]:
    """Translate OpenMetrics family headers to Prometheus text conventions."""
    if kind == "counter":
        return name + "_total", "counter"
    if kind == "info":
        return name + "_info", "gauge"
    if kind == "stateset":
        return name, "gauge"
    if kind == "unknown":
        return name, "untyped"
    if kind == "gaugehistogram":
        # The classic format has no gauge histogram type.
        return name, None
    return name, kind


def _classic_sample_tail(tail: str) -> str:
    """Change seconds to milliseconds and omit OpenMetrics-only exemplars."""
    parts = tail.split(None, 2)
    if len(parts) == 1 or parts[1].startswith("#"):
        return parts[0]
    return f"{parts[0]} {int(Decimal(parts[1]) * 1000)}"


def merge_prometheus_text_blocks(
    blocks: Mapping[str, str], *, replica_label: str = "replica"
) -> str:
    """Merge families in stable name/replica order, retaining histogram members.

    OpenMetrics input is identified by its EOF marker. An all-OpenMetrics
    merge remains OpenMetrics; a mixed merge uses classic Prometheus text.
    The first HELP text in replica order wins; incompatible TYPEs are errors.
    """
    if re.fullmatch(_LABEL, replica_label) is None:
        raise ValueError("replica_label is not a valid Prometheus label name")

    sources = []
    for replica in sorted(blocks):
        lines = [line.strip() for line in blocks[replica].split("\n") if line.strip()]
        if lines:
            sources.append((replica, lines, "# EOF" in lines))
    openmetrics = bool(sources) and all(source[2] for source in sources)

    headers: dict[str, dict[str, str]] = defaultdict(dict)
    samples: list[tuple[str, str]] = []
    for replica, lines, source_is_openmetrics in sources:
        local: dict[str, dict[str, str]] = defaultdict(dict)
        quoted = quote_prometheus_label(replica)
        for line in lines:
            if line.startswith("#"):
                match = _HEADER.fullmatch(line)
                if match is not None:
                    directive, name, value = match.groups()
                    previous = local[name].setdefault(directive, value or "")
                    if directive == "TYPE" and previous != value:
                        raise ValueError(f"conflicting TYPE for metric {name}")
                continue
            match = _SAMPLE.fullmatch(line)
            if match is None:
                raise ValueError(f"invalid Prometheus sample from {replica!r}: {line!r}")
            name, raw_labels, tail = match.groups()
            labels = _replica_labels(raw_labels or "", replica_label, quoted)
            if source_is_openmetrics and not openmetrics:
                tail = _classic_sample_tail(tail)
            samples.append((name, f"{name}{{{labels}}} {tail}"))

        for name, fields in local.items():
            kind = fields.get("TYPE")
            if source_is_openmetrics and not openmetrics:
                name, kind = _classic_header(name, kind)
            merged = headers[name]
            if "HELP" in fields:
                merged.setdefault("HELP", fields["HELP"])
            if kind is not None and merged.setdefault("TYPE", kind) != kind:
                raise ValueError(f"conflicting TYPE for metric {name}")
            if openmetrics and "UNIT" in fields:
                merged.setdefault("UNIT", fields["UNIT"])

    members: dict[str, str] = {}
    for family, fields in sorted(headers.items()):
        kind = fields.get("TYPE", "")
        for suffix in _FAMILY_SUFFIXES.get(kind, ()):
            if suffix == "_created" and not openmetrics:
                continue
            if kind == "counter" and not openmetrics and family.endswith("_total"):
                continue
            members.setdefault(family + suffix, family)
    grouped: dict[str, list[str]] = defaultdict(list)
    for name, sample in samples:
        family = name if name in headers else members.get(name, name)
        grouped[family].append(sample)

    output = []
    for name in sorted(headers.keys() | grouped.keys()):
        fields = headers.get(name, {})
        for directive in ("HELP", "TYPE", "UNIT"):
            if directive in fields:
                output.append(f"# {directive} {name} {fields[directive]}".rstrip())
        output.extend(grouped.get(name, ()))
    if openmetrics:
        output.append("# EOF")
    return "\n".join(output) + "\n"


def render_engine_component_gauges(
    *,
    dspark_stats: Mapping[str, Any] | None = None,
    moe_stats: Mapping[str, Any] | None = None,
    governor_stats: Mapping[str, Any] | None = None,
    hedger_stats: Mapping[str, Any] | None = None,
) -> str:
    """Render the known, present metrics in the component stats snapshots."""
    lines: list[str] = []

    def metric(suffix: str, kind: str, description: str, value: Any) -> None:
        if isinstance(value, Integral):
            sample = str(int(value))
        elif isinstance(value, Real) and isfinite(value):
            sample = str(float(value))
        else:
            return
        name = f"torad_tpu_{suffix}"
        lines.extend((f"# HELP {name} {description}", f"# TYPE {name} {kind}", f"{name} {sample}"))

    if dspark_stats is not None:
        metric("dspark_drift_alert", "gauge", "Whether DSpark calibration is below breakeven.",
               dspark_stats.get("global_drift_alert"))
        metric("dspark_decisions_total", "counter", "DSpark routing decisions.",
               dspark_stats.get("decisions_total"))
        metric("dspark_steps_chosen_total", "counter", "Routing decisions that selected DSpark.",
               dspark_stats.get("dspark_steps_chosen"))
    if moe_stats is not None:
        metric("moe_observed_batches_total", "counter", "Observed MoE layer routing batches.",
               moe_stats.get("observed_batches"))
        metric("moe_active_tiles_total", "counter", "Active MoE tiles across all observed layers.",
               moe_stats.get("total_active_tiles"))
    if governor_stats is not None:
        metric("governor_ticks_total", "counter", "Closed-loop governor ticks.",
               governor_stats.get("ticks_total"))
        metric("governor_conflict_overrides_total", "counter", "Closed-loop governor conflict overrides.",
               governor_stats.get("conflict_overrides_total"))
    if hedger_stats is not None and isinstance(hedger_stats.get("replicas"), Mapping):
        ejections = [
            snapshot.get("ejections") for snapshot in hedger_stats["replicas"].values()
            if isinstance(snapshot, Mapping)
        ]
        # A missing count isn't evidence of zero trips.
        if len(ejections) == len(hedger_stats["replicas"]) and all(
            isinstance(value, Integral) and not isinstance(value, bool) for value in ejections
        ):
            metric(
                "hedger_circuit_breaker_trips_total",
                "counter",
                "Circuit breaker trips across hedge targets.",
                sum(int(value) for value in ejections if isinstance(value, Integral)),
            )
    return "\n".join(lines) + "\n" if lines else ""


@dataclass(frozen=True)
class AlertRuleSpecV3:
    name: str
    severity: str
    for_consecutive_evals: int = 2
    resolve_consecutive_evals: int = 2
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name or self.severity not in ("warning", "critical"):
            raise ValueError("alert requires a name and warning or critical severity")
        if min(index(self.for_consecutive_evals), index(self.resolve_consecutive_evals)) < 1:
            raise ValueError("alert streak lengths must be positive")


@dataclass(frozen=True)
class AlertFiringV3:
    name: str
    severity: str
    state: str
    replica_id: str
    observed_value: float
    threshold: float
    summary: str


_DEFAULT_RULES = {
    "itl_p95_ms": (250.0, AlertRuleSpecV3("HighInterTokenLatency", "warning", description="Decode latency above SLO")),
    "ttft_p95_ms": (1500.0, AlertRuleSpecV3("HighTimeToFirstToken", "warning", description="First-token latency above SLO")),
    "hbm_utilization": (0.85, AlertRuleSpecV3("HighHBMUtilization", "warning", description="HBM usage above the high watermark")),
    "dspark_drift_alert": (0.5, AlertRuleSpecV3("DSparkCalibrationDrift", "warning", description="DSpark net speedup below breakeven")),
    "canary_healthy": (0.5, AlertRuleSpecV3("CanaryUnhealthy", "critical", description="Numerical canary failed")),
    "open_circuits": (0.0, AlertRuleSpecV3("ReplicaCircuitOpen", "critical", description="Replica circuit breaker open")),
}


@dataclass
class _RuleState:
    streak: int = 0
    firing: AlertFiringV3 | None = None


class StatefulFleetAlertEvaluatorV3:
    """Return only state transitions, with a separate snapshot of firing alerts.

    Both override mappings are keyed by snapshot metric name. Missing or
    non-finite samples break a streak but never count as healthy recovery.
    """

    def __init__(
        self, *,
        thresholds: Mapping[str, float] | None = None,
        rules: Mapping[str, AlertRuleSpecV3] | None = None,
    ) -> None:
        thresholds = {} if thresholds is None else thresholds
        rules = {} if rules is None else rules
        unknown = (set(thresholds) | set(rules)) - _DEFAULT_RULES.keys()
        if unknown:
            raise ValueError(f"unknown alert metrics: {', '.join(sorted(unknown))}")
        self._rules = {}
        for metric, (default_threshold, default_rule) in sorted(_DEFAULT_RULES.items()):
            threshold = float(thresholds.get(metric, default_threshold))
            if not isfinite(threshold):
                raise ValueError(f"threshold for {metric} must be finite")
            self._rules[metric] = (threshold, rules.get(metric, default_rule))
        if len({spec.name for _, spec in self._rules.values()}) != len(self._rules):
            raise ValueError("alert names must be unique")
        self._states: dict[tuple[str, str], _RuleState] = {}
        self._lock = Lock()

    def evaluate_replica(
        self, replica_id: str, metrics: Mapping[str, Any]
    ) -> tuple[AlertFiringV3, ...]:
        transitions = []
        with self._lock:
            for metric, (threshold, rule) in self._rules.items():
                key = (replica_id, metric)
                state = self._states.get(key)
                raw = metrics.get(metric)
                if not isinstance(raw, Real) or not isfinite(raw):
                    if state is not None and state.firing is not None:
                        state.streak = 0
                    else:
                        self._states.pop(key, None)
                    continue
                value = float(raw)
                low_is_bad = metric == "canary_healthy"
                breached = value < threshold if low_is_bad else value > threshold
                if state is None:
                    if not breached:
                        continue
                    state = self._states[key] = _RuleState()

                if state.firing is not None:
                    state.streak = 0 if breached else state.streak + 1
                    phase = "resolved" if state.streak >= rule.resolve_consecutive_evals else "firing"
                    emit = phase == "resolved"
                elif breached:
                    state.streak += 1
                    phase = "firing" if state.streak >= rule.for_consecutive_evals else "pending"
                    emit = phase == "firing" or state.streak == 1
                else:
                    del self._states[key]
                    continue

                if emit or phase == "firing":
                    comparison = "<" if low_is_bad else ">"
                    summary = f"{rule.description or rule.name} ({metric}={value:g}; breach at {comparison} {threshold:g})"
                    alert = AlertFiringV3(rule.name, rule.severity, phase, replica_id, value, threshold, summary)
                    if emit:
                        transitions.append(alert)
                    if phase == "firing":
                        if state.firing is None:
                            state.streak = 0
                        state.firing = alert
                    elif phase == "resolved":
                        del self._states[key]
        return tuple(transitions)

    def active_alerts(self) -> tuple[AlertFiringV3, ...]:
        with self._lock:
            return tuple(
                state.firing for _, state in sorted(self._states.items())
                if state.firing is not None
            )
