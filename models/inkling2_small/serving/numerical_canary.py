"""Boot and idle numerical checks for Inkling 2 Small serving.

The probe owns accelerator access; the canary only compares host-side summaries.
An unhealthy canary stays unhealthy until the serving process is replaced.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import sys
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Mapping


DEFAULT_CANARY_ENABLED_ENV = "TORAD_TPU_NUMERICAL_CANARY"
DEFAULT_CANARY_INTERVAL_ENV = "TORAD_TPU_NUMERICAL_CANARY_INTERVAL_S"
DEFAULT_CANARY_MIN_IDLE_ENV = "TORAD_TPU_NUMERICAL_CANARY_MIN_IDLE_S"
DEFAULT_CANARY_GOLDEN_ENV = "TORAD_TPU_NUMERICAL_CANARY_GOLDEN"
DEFAULT_CANARY_LOGPROB_TOL_ENV = "TORAD_TPU_NUMERICAL_CANARY_LOGPROB_LINF_TOL"
DEFAULT_CANARY_L2_REL_TOL_ENV = "TORAD_TPU_NUMERICAL_CANARY_L2_REL_TOL"
DEFAULT_CANARY_TOP_K_ENV = "TORAD_TPU_NUMERICAL_CANARY_TOP_K"
DEFAULT_CANARY_CONSECUTIVE_FAILURES_ENV = "TORAD_TPU_NUMERICAL_CANARY_CONSECUTIVE_FAILURES"

DEFAULT_CANARY_TOP_K = 8
DEFAULT_GOLDEN_PROMPT_TEXT = "Verify numerical integrity: 2 + 2 = 4, 7 * 8 = 56, 12 * 12 ="
DEFAULT_FALLBACK_PROMPT_TOKENS: tuple[int, ...] = (1, 17, 42, 108, 256, 512, 777, 1024)


def is_numerical_canary_enabled(environ: Mapping[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    return env.get(DEFAULT_CANARY_ENABLED_ENV, "1").strip().lower() not in {
        "0", "false", "no", "off",
    }


@dataclass(frozen=True)
class NumericalCanaryProbeSpec:
    probe_id: str = "golden-arith-v1"
    prompt_text: str = DEFAULT_GOLDEN_PROMPT_TEXT
    fallback_tokens: tuple[int, ...] = DEFAULT_FALLBACK_PROMPT_TOKENS
    top_k: int = DEFAULT_CANARY_TOP_K


@dataclass(frozen=True)
class NumericalCanaryFingerprint:
    probe_id: str
    prompt_sha256: str
    top_k_ids: tuple[int, ...]
    top_k_logprobs: tuple[float, ...]
    logit_l2_norm: float
    entropy: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "prompt_sha256": self.prompt_sha256,
            "top_k_ids": list(self.top_k_ids),
            "top_k_logprobs": list(self.top_k_logprobs),
            "logit_l2_norm": self.logit_l2_norm,
            "entropy": self.entropy,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NumericalCanaryFingerprint:
        if not isinstance(data, Mapping):
            raise ValueError("golden fingerprint must be an object")
        try:
            probe_id = data["probe_id"]
            prompt_sha256 = data["prompt_sha256"]
            ids = data["top_k_ids"]
            logprobs = data["top_k_logprobs"]
            if not isinstance(probe_id, str) or not isinstance(prompt_sha256, str):
                raise ValueError("probe_id and prompt_sha256 must be strings")
            if not isinstance(ids, (list, tuple)) or not isinstance(logprobs, (list, tuple)):
                raise ValueError("top-k IDs and logprobs must be sequences")
            if not ids or len(ids) != len(logprobs):
                raise ValueError("top-k IDs and logprobs must have matching non-empty lengths")
            if any(type(token_id) is not int for token_id in ids):
                raise ValueError("top-k token IDs must be integers")
            logprobs = tuple(float(lp) for lp in logprobs)
            norm = float(data["logit_l2_norm"])
            entropy = float(data["entropy"])
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError(f"invalid golden fingerprint field: {exc}") from exc
        if not all(math.isfinite(x) for x in (*logprobs, norm, entropy)):
            raise ValueError("golden fingerprint contains non-finite values")
        return cls(probe_id, prompt_sha256, tuple(ids), logprobs, norm, entropy)


def _env_float(env: Mapping[str, str], name: str, default: float) -> float:
    try:
        value = float(env.get(name, default))
    except ValueError:
        return default
    return value if math.isfinite(value) else default


@dataclass(frozen=True)
class NumericalCanaryConfig:
    enabled: bool = True
    interval_s: float = 300.0
    min_idle_s: float = 10.0
    top_k: int = DEFAULT_CANARY_TOP_K
    logprob_linf_tol: float = 0.15
    tail_logprob_floor: float = -6.0
    logit_l2_rel_tol: float = 0.05
    min_logit_l2_norm: float = 1e-5
    max_logit_l2_norm: float = 1e6
    require_top1_match: bool = True
    consecutive_drift_failures: int = 2
    max_entropy: float | None = None
    golden_spec: str | None = None

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> NumericalCanaryConfig:
        env = os.environ if environ is None else environ
        defaults = cls()
        try:
            top_k = int(env.get(DEFAULT_CANARY_TOP_K_ENV, defaults.top_k))
        except ValueError:
            top_k = defaults.top_k
        try:
            consec = int(env.get(DEFAULT_CANARY_CONSECUTIVE_FAILURES_ENV, defaults.consecutive_drift_failures))
        except ValueError:
            consec = defaults.consecutive_drift_failures
        raw_golden = (env.get(DEFAULT_CANARY_GOLDEN_ENV) or "").strip()
        return cls(
            enabled=is_numerical_canary_enabled(env),
            interval_s=_env_float(env, DEFAULT_CANARY_INTERVAL_ENV, defaults.interval_s),
            min_idle_s=max(0.0, _env_float(env, DEFAULT_CANARY_MIN_IDLE_ENV, defaults.min_idle_s)),
            top_k=top_k if top_k > 0 else defaults.top_k,
            logprob_linf_tol=max(0.0, _env_float(
                env, DEFAULT_CANARY_LOGPROB_TOL_ENV, defaults.logprob_linf_tol,
            )),
            logit_l2_rel_tol=max(0.0, _env_float(
                env, DEFAULT_CANARY_L2_REL_TOL_ENV, defaults.logit_l2_rel_tol,
            )),
            consecutive_drift_failures=consec if consec > 0 else defaults.consecutive_drift_failures,
            golden_spec=raw_golden or None,
        )


@dataclass(frozen=True)
class NumericalCanaryCheckResult:
    ok: bool
    skipped: bool = False
    reason: str = "ok"
    detail: str = ""
    latency_ms: float = 0.0
    top_k_ids: tuple[int, ...] = ()
    top_k_logprobs: tuple[float, ...] = ()
    logit_l2_norm: float = math.nan
    entropy: float = math.nan
    logprob_linf: float | None = None
    l2_rel_diff: float | None = None
    has_nan_or_inf: bool = False
    recorded_baseline: bool = False


def resolve_golden_prompt_tokens(
    tokenizer: Any = None, spec: NumericalCanaryProbeSpec | None = None,
) -> tuple[int, ...]:
    spec = spec or NumericalCanaryProbeSpec()
    try:
        encode = getattr(tokenizer, "encode", None)
        if not callable(encode):
            return spec.fallback_tokens
        prompt = spec.prompt_text
        try:
            from models.inkling2_small.serving.chat_format import render_inkling2_prompt

            prompt = render_inkling2_prompt([{"role": "user", "content": prompt}])
        except Exception:
            pass  # Raw prompt is sufficient when chat rendering is unavailable.

        try:
            encoded = encode(prompt, add_special_tokens=False)
        except TypeError:
            encoded = encode(prompt)
        ids = getattr(encoded, "ids", encoded if isinstance(encoded, (list, tuple)) else ())
        tokens = tuple(int(token) for token in ids)
        if tokens and all(token >= 0 for token in tokens):
            return tokens
    except Exception:
        pass  # No compatible tokenizer; use the configured deterministic prompt.
    return spec.fallback_tokens


def load_pinned_fingerprint(raw_or_path: str) -> tuple[NumericalCanaryFingerprint, str]:
    raw = raw_or_path.strip()
    if raw.startswith("{"):
        return NumericalCanaryFingerprint.from_dict(json.loads(raw)), "pinned_env"
    data = json.loads(Path(raw).read_text(encoding="utf-8"))
    return NumericalCanaryFingerprint.from_dict(data), "pinned_file"


def _finite_or_none(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


class NumericalCanaryV3:
    """Own the golden fingerprint, health latch, and idle probe lifecycle."""

    def __init__(
        self,
        probe_fn=None,
        *,
        prompt_tokens=None,
        tokenizer=None,
        config=None,
        pinned_fingerprint=None,
        is_idle_fn=None,
        clock_fn=time.monotonic,
        wall_clock_fn=time.time,
        on_unhealthy_fn=None,
        probe_spec=None,
    ):
        self._config = config or NumericalCanaryConfig.from_env()
        self._spec = probe_spec or NumericalCanaryProbeSpec()
        self._prompt_tokens = (
            tuple(int(token) for token in prompt_tokens) if prompt_tokens is not None
            else resolve_golden_prompt_tokens(tokenizer, self._spec)
        )
        # Hash the exact input IDs (compact JSON), without retaining rendered text.
        prompt_json = json.dumps(self._prompt_tokens, separators=(",", ":"))
        self._prompt_sha256 = hashlib.sha256(prompt_json.encode("utf-8")).hexdigest()
        self._probe_fn = probe_fn
        self._probe_takes_keyword_top_k = False
        self._probe_takes_skip_if_busy = False
        if probe_fn is not None:
            try:
                signature = inspect.signature(probe_fn)
                try:
                    signature.bind(self._prompt_tokens, top_k=self._config.top_k, skip_if_busy=True)
                except TypeError:
                    signature.bind(self._prompt_tokens, top_k=self._config.top_k)
                    self._probe_takes_keyword_top_k = True
                else:
                    self._probe_takes_skip_if_busy = True
            except (TypeError, ValueError):
                pass  # Positional probes need no opt-in for non-atomic idle checks.

        self._baseline = None
        self._baseline_source = None
        self._startup_error = None
        try:
            if pinned_fingerprint is not None:
                self._baseline = NumericalCanaryFingerprint.from_dict(pinned_fingerprint.to_dict())
                self._baseline_source = "pinned_arg"
            elif self.enabled and self._config.golden_spec is not None:
                self._baseline, self._baseline_source = load_pinned_fingerprint(
                    self._config.golden_spec,
                )
            if self._baseline is not None:
                if self._baseline.probe_id != self._spec.probe_id:
                    raise ValueError("probe_id does not match the active probe")
                if self._baseline.prompt_sha256 != self._prompt_sha256:
                    raise ValueError("prompt_sha256 does not match the active probe tokens")
        except (OSError, ValueError) as exc:
            self._baseline = self._baseline_source = None
            self._startup_error = f"Invalid {DEFAULT_CANARY_GOLDEN_ENV} fingerprint: {exc}"

        self._clock = clock_fn
        self._wall_clock = wall_clock_fn
        self._is_idle_fn = is_idle_fn
        self._on_unhealthy_fn = on_unhealthy_fn
        self._lock = threading.Lock()
        self._stop_ev = threading.Event()
        self._thread = None
        self._probing = False
        self._boot_checked = False
        self._boot_passed = None
        self._passed_probes = 0
        self._failed_probes = 0
        self._consecutive_drift_failures = 0
        self._skipped_busy_probes = 0
        self._live_nan_events = 0
        self._last_probe = None
        self._last_probe_at = None
        self._failure_reason = None
        self._failure_detail = None
        self._failed_at = None

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    @property
    def healthy(self) -> bool:
        with self._lock:
            return self._failure_reason is None

    @property
    def min_idle_s(self) -> float:
        return self._config.min_idle_s

    @property
    def is_idle_fn(self) -> Callable[[], bool] | None:
        with self._lock:
            return self._is_idle_fn

    @property
    def config(self) -> NumericalCanaryConfig:
        return self._config

    @property
    def prompt_tokens(self) -> tuple[int, ...]:
        return self._prompt_tokens

    def set_idle_fn(self, is_idle_fn: Callable[[], bool] | None) -> None:
        with self._lock:
            self._is_idle_fn = is_idle_fn

    def set_on_unhealthy_fn(self, fn: Callable[[dict[str, Any]], None] | None) -> None:
        with self._lock:
            self._on_unhealthy_fn = fn

    def _latch_locked(self, reason: str, detail: str, now: float):
        if self._failure_reason is not None:
            return None
        self._failure_reason = reason
        self._failure_detail = detail
        self._failed_at = now
        self._stop_ev.set()
        return self._on_unhealthy_fn

    def _notify_unhealthy(self, callback) -> None:
        if callback is not None:
            try:
                callback(self.status())
            except Exception as exc:
                print(f"Numerical canary unhealthy callback failed: {type(exc).__name__}", file=sys.stderr)

    def record_live_nan(
        self, *, source: str = "live", detail: str = "", session_id: str | None = None,
    ) -> None:
        """Report a live fault. Supply diagnostic detail only, never request text."""
        now = self._wall_clock()
        with self._lock:
            self._live_nan_events += 1
            callback = self._latch_locked(
                "live_nan_inf", f"{source}: {detail}" if detail else source, now,
            )
        self._notify_unhealthy(callback)

    def run_boot_probe(self) -> NumericalCanaryCheckResult:
        return self._run_probe(boot=True, check_idle=False)

    def run_probe_once(self, *, check_idle: bool = False) -> NumericalCanaryCheckResult:
        return self._run_probe(boot=False, check_idle=check_idle)

    def _run_probe(self, *, boot: bool, check_idle: bool) -> NumericalCanaryCheckResult:
        with self._lock:
            if not self.enabled:
                result = NumericalCanaryCheckResult(ok=True, skipped=True, reason="disabled")
            elif self._failure_reason is not None:
                result = self._unhealthy_result_locked()
            elif self._probing:
                self._skipped_busy_probes += 1
                result = NumericalCanaryCheckResult(ok=not boot, skipped=True, reason="busy")
            else:
                result = None
                self._probing = True
                idle_fn = self._is_idle_fn
            if result is not None:
                if boot:
                    self._boot_checked, self._boot_passed = True, result.ok
                return result

        # Neither the device call nor the idle predicate may run with the state
        # lock held: live decode can report a fault while either is in progress.
        try:
            result = self._observe(boot=boot, check_idle=check_idle, idle_fn=idle_fn)
            now = self._wall_clock()
            with self._lock:
                callback = None
                if self._failure_reason is not None:
                    result = self._unhealthy_result_locked()
                elif result.skipped:
                    self._skipped_busy_probes += 1
                else:
                    if result.ok:
                        result = self._compare_locked(result)
                    if result.ok:
                        self._passed_probes += 1
                        self._consecutive_drift_failures = 0
                    else:
                        self._failed_probes += 1
                        is_soft_periodic_drift = (
                            not boot and result.reason in ("logprob_drift", "logit_norm_drift")
                        )
                        if is_soft_periodic_drift:
                            self._consecutive_drift_failures += 1
                            need = max(1, int(self._config.consecutive_drift_failures))
                            if self._consecutive_drift_failures >= need:
                                callback = self._latch_locked(result.reason, result.detail, now)
                            else:
                                print(
                                    f"Numerical canary transient {result.reason} "
                                    f"({self._consecutive_drift_failures}/{need}): {result.detail}",
                                    file=sys.stderr,
                                )
                        else:
                            callback = self._latch_locked(result.reason, result.detail, now)
                    self._last_probe = result
                    self._last_probe_at = now
                if boot:
                    self._boot_checked, self._boot_passed = True, result.ok
        finally:
            with self._lock:
                self._probing = False
        self._notify_unhealthy(callback)
        return result

    def _unhealthy_result_locked(self) -> NumericalCanaryCheckResult:
        return NumericalCanaryCheckResult(
            ok=False, skipped=True, reason=self._failure_reason, detail=self._failure_detail,
        )

    def _observe(self, *, boot: bool, check_idle: bool, idle_fn) -> NumericalCanaryCheckResult:
        if self._startup_error is not None:
            return NumericalCanaryCheckResult(
                ok=False, reason="invalid_pinned_fingerprint", detail=self._startup_error,
            )

        start = self._clock()
        try:
            if check_idle and (idle_fn is None or not idle_fn()):
                return NumericalCanaryCheckResult(ok=True, skipped=True, reason="busy")
            if self._probe_fn is None:
                return NumericalCanaryCheckResult(
                    ok=False, reason="probe_unavailable", detail="No numerical probe was supplied",
                )
            if self._probe_takes_skip_if_busy:
                observed = self._probe_fn(
                    self._prompt_tokens, top_k=self._config.top_k, skip_if_busy=check_idle,
                )
            elif self._probe_takes_keyword_top_k:
                observed = self._probe_fn(self._prompt_tokens, top_k=self._config.top_k)
            else:
                observed = self._probe_fn(self._prompt_tokens, self._config.top_k)
            if observed is None:
                if boot:
                    return NumericalCanaryCheckResult(
                        ok=False, reason="boot_probe_busy", detail="No boot observation was available",
                    )
                return NumericalCanaryCheckResult(ok=True, skipped=True, reason="busy")
            result = self._measure(observed)
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            print(f"Numerical canary probe failed: {detail}", file=sys.stderr)
            result = NumericalCanaryCheckResult(ok=False, reason="probe_exception", detail=detail)
        return replace(result, latency_ms=(self._clock() - start) * 1000.0)

    def _measure(self, observed) -> NumericalCanaryCheckResult:
        ids, logprobs, has_nan_or_inf, norm = observed
        ids = tuple(int(token) for token in ids)
        logprobs = tuple(float(lp) for lp in logprobs)
        norm = float(norm)
        non_finite = (
            bool(has_nan_or_inf) or not math.isfinite(norm)
            or any(not math.isfinite(lp) for lp in logprobs)
        )
        result = NumericalCanaryCheckResult(
            ok=True, top_k_ids=ids, top_k_logprobs=logprobs,
            logit_l2_norm=norm, has_nan_or_inf=non_finite,
        )
        if non_finite or norm < 0 or not ids or len(ids) != len(logprobs) or max(logprobs) > 1e-4:
            return replace(
                result, ok=False, reason="non_finite_logits",
                detail="Probe returned non-finite or invalid logit statistics",
            )
        if not self._config.min_logit_l2_norm <= norm <= self._config.max_logit_l2_norm:
            return replace(result, ok=False, reason="degenerate_logit_norm", detail=f"L2 norm {norm:g}")

        probabilities = [math.exp(lp) for lp in logprobs]
        mass = math.fsum(probabilities)
        if not mass > 0:
            return replace(
                result, ok=False, reason="entropy_out_of_bounds", detail="No top-k probability mass",
            )
        normalized = (p / mass for p in probabilities)
        entropy = math.fsum(-p * math.log(p) for p in normalized if p > 0)
        max_entropy = self._config.max_entropy
        result = replace(result, entropy=entropy)
        if not math.isfinite(entropy) or (max_entropy is not None and entropy > max_entropy):
            return replace(result, ok=False, reason="entropy_out_of_bounds", detail=f"Entropy {entropy:g}")
        return result

    def _compare_locked(self, result: NumericalCanaryCheckResult) -> NumericalCanaryCheckResult:
        baseline = self._baseline
        ids, logprobs, norm = result.top_k_ids, result.top_k_logprobs, result.logit_l2_norm
        if baseline is None:
            self._baseline = NumericalCanaryFingerprint(
                self._spec.probe_id, self._prompt_sha256, ids, logprobs, norm, result.entropy,
            )
            self._baseline_source = "boot_recorded"
            return replace(result, recorded_baseline=True)

        if self._config.require_top1_match and ids[0] != baseline.top_k_ids[0]:
            return replace(
                result, ok=False, reason="top1_mismatch",
                detail=f"Expected token {baseline.top_k_ids[0]}, observed {ids[0]}",
            )
        observations = dict(zip(ids, logprobs))
        floor = min(logprobs)
        tail_floor = self._config.tail_logprob_floor
        # Compare absolute logprob drift on top-1 and meaningful-mass tokens (`lp >= tail_floor`,
        # default -6.0 / p >= 0.25%), and relative logprob drift in the far tail (`lp < tail_floor`)
        # so BF16 ULP noise around lp=-18 never false-trips a healthy TPU while real tail spikes do.
        drifts = []
        for rank, (token, lp) in enumerate(zip(baseline.top_k_ids, baseline.top_k_logprobs)):
            delta = abs(observations.get(token, floor) - lp)
            if rank == 0 or lp >= tail_floor:
                drifts.append(delta)
            else:
                drifts.append(delta / max(1.0, abs(lp)))
        linf = max(drifts)
        result = replace(result, logprob_linf=linf)
        if linf > self._config.logprob_linf_tol:
            return replace(result, ok=False, reason="logprob_drift", detail=f"Logprob L-inf drift {linf:g}")

        rel = abs(norm - baseline.logit_l2_norm) / max(abs(baseline.logit_l2_norm), 1e-6)
        result = replace(result, l2_rel_diff=rel)
        if rel > self._config.logit_l2_rel_tol:
            return replace(result, ok=False, reason="logit_norm_drift", detail=f"Relative L2 drift {rel:g}")
        return result

    def start(self) -> None:
        with self._lock:
            if (
                not self.enabled or self._config.interval_s <= 0
                or self._stop_ev.is_set() or self._thread is not None
            ):
                return
            self._thread = threading.Thread(
                target=self._periodic, name="torad-tpu-numerical-canary", daemon=True,
            )
            self._thread.start()

    def _periodic(self) -> None:
        if sys.platform.startswith("linux"):
            try:
                os.nice(5)
            except OSError:
                pass
        interval = min(self._config.interval_s, threading.TIMEOUT_MAX)
        while not self._stop_ev.wait(interval) and self.healthy:
            self.run_probe_once(check_idle=True)

    def stop(self, timeout_s: float = 2.0) -> None:
        with self._lock:
            self._stop_ev.set()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout_s)

    def status(self) -> dict[str, Any]:
        with self._lock:
            last = self._last_probe
            return {
                "enabled": self.enabled,
                "healthy": self._failure_reason is None,
                "boot_checked": self._boot_checked,
                "boot_passed": self._boot_passed,
                "baseline_source": self._baseline_source,
                "probe_id": self._spec.probe_id,
                "prompt_token_count": len(self._prompt_tokens),
                "total_probes": self._passed_probes + self._failed_probes,
                "passed_probes": self._passed_probes,
                "failed_probes": self._failed_probes,
                "consecutive_drift_failures": self._consecutive_drift_failures,
                "skipped_busy_probes": self._skipped_busy_probes,
                "live_nan_events": self._live_nan_events,
                "last_probe_ok": last.ok if last is not None else None,
                "last_probe_latency_ms": _finite_or_none(last.latency_ms) if last is not None else None,
                "last_probe_at": _finite_or_none(self._last_probe_at),
                "last_logprob_linf": _finite_or_none(last.logprob_linf) if last is not None else None,
                "last_l2_rel_diff": _finite_or_none(last.l2_rel_diff) if last is not None else None,
                "last_logit_l2_norm": _finite_or_none(last.logit_l2_norm) if last is not None else None,
                "last_top1_token_id": last.top_k_ids[0] if last is not None and last.top_k_ids else None,
                "last_entropy": _finite_or_none(last.entropy) if last is not None else None,
                "failure_reason": self._failure_reason,
                "failure_detail": self._failure_detail,
                "failed_at": _finite_or_none(self._failed_at),
                "baseline_fingerprint": self._baseline.to_dict() if self._baseline is not None else None,
                "periodic_running": self._thread is not None and self._thread.is_alive(),
                "interval_s": _finite_or_none(self._config.interval_s),
                "min_idle_s": _finite_or_none(self._config.min_idle_s),
            }
