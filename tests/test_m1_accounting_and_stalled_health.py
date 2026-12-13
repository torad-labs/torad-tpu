"""Tests for M1 per-request accounting, client-tagged counters, split DSpark rolling window,
S3 /health oldest_stalled_request visibility, and S8 idle governor cleanup.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import queue
import threading
import time
from types import SimpleNamespace
from typing import Any, Optional

from fastapi.testclient import TestClient
import pytest

from tests.support.engines import NoPrefillReservations
from torad_tpu.api import app as http_app
from torad_tpu.models.inkling2_small.chat import END_SAMPLING
from torad_tpu.engine.watchdog import SchedulerHangWatchdogV3
from torad_tpu.scheduler.loop import (
    AsyncLiveTPUv3Scheduler,
    _AsyncOutQueue,
    _PendingRequest,
)
from torad_tpu.observability.slo import (
    ClientRequestCounterRegistry,
    RollingDeltaWindow,
    format_dspark_split_key,
    resolve_client_tag,
)


# ---------------------------------------------------------------------------
# Lightweight CPU-only tokenizer + scripted accounting-faithful engine
# ---------------------------------------------------------------------------
class _MiniTokenizer:
    EOS_ID = 999

    def get_vocab(self) -> dict[str, int]:
        return {END_SAMPLING: self.EOS_ID}

    def get_vocab_size(self) -> int:
        return 201_088

    def token_to_id(self, tok: str) -> Optional[int]:
        return self.EOS_ID if tok == END_SAMPLING else None

    def id_to_token(self, tid: int) -> str:
        if tid == self.EOS_ID:
            return END_SAMPLING
        return f"t{tid}"

    def encode(self, text: str, add_special_tokens: bool = False) -> Any:
        del add_special_tokens
        ids = [max(1, min(900, ord(c))) for c in text] or [65]
        return SimpleNamespace(ids=ids)

    def decode(self, tids: list[int], skip_special_tokens: bool = True) -> str:
        out = []
        for t in tids:
            if t == self.EOS_ID:
                if not skip_special_tokens:
                    out.append(END_SAMPLING)
                continue
            out.append("a")
        return "".join(out)


@dataclass
class _MiniSession:
    session_id: str
    prefill_tokens: list[int]
    prefill_pos: int = 0
    token_ids: list[int] = field(default_factory=list)
    resumed_from_park: bool = False


class _AccountingScriptedEngine(NoPrefillReservations):
    """CPU-only engine implementing sync DSpark + exact prefill/decode counters."""

    def __init__(
        self,
        *,
        max_slots: int = 16,
        warm_prefix_len: int = 0,
        dspark_burst: int = 3,
        decode_steps_per_req: int = 2,
        enable_adaptive_verify: bool = False,
        fail_on_token: Optional[int] = None,
        stall_on_token: Optional[int] = None,
        stall_entered: Optional[threading.Event] = None,
        stall_release: Optional[threading.Event] = None,
        park_sleep_s: float = 0.0,
    ) -> None:
        self.num_chips = 4
        self.devices: list[Any] = []
        self.max_slots = max_slots
        self.max_context = 16_384
        self.global_kv_pages = 256
        self.dspark_weights = object()
        self.draft_depth = 7
        self.supports_stochastic_dspark = True
        self.enable_adaptive_verify = enable_adaptive_verify
        self.warm_prefix_len = warm_prefix_len
        self.dspark_burst = max(1, int(dspark_burst))
        self.decode_steps_per_req = max(1, int(decode_steps_per_req))
        self.fail_on_token = fail_on_token
        self.stall_on_token = stall_on_token
        self.stall_entered = stall_entered
        self.stall_release = stall_release
        self.park_sleep_s = float(park_sleep_s)

        self.lock = threading.Lock()
        self.sessions: dict[str, _MiniSession] = {}
        self._steps_done: dict[str, int] = {}
        self.total_prefill_tokens = 0
        self.total_decode_tokens = 0
        self.dspark_steps = 0
        self.dspark_accepted_total = 0

    def uses_adaptive_verify(self) -> bool:
        return bool(self.enable_adaptive_verify)

    def cached_chip0_hbm_gib(self) -> float:
        return 42.0

    def begin_prefill(self, sid: str, prompt_tokens: list[int], **_kw: Any) -> _MiniSession:
        with self.lock:
            if self.fail_on_token is not None and self.fail_on_token in prompt_tokens:
                raise RuntimeError("injected_prefill_error")
            cached = min(self.warm_prefix_len, max(0, len(prompt_tokens) - 1))
            sess = _MiniSession(
                session_id=sid,
                prefill_tokens=list(prompt_tokens),
                prefill_pos=cached,
                resumed_from_park=(cached > 0),
            )
            self.sessions[sid] = sess
            self._steps_done[sid] = 0
            return sess

    def prefill_one_chunk(
        self,
        sid: str,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_chunk_tokens: Optional[int] = None,
    ) -> tuple[int, Optional[int]]:
        del temperature, top_p
        with self.lock:
            sess = self.sessions[sid]
            stalling = self.stall_on_token is not None and self.stall_on_token in sess.prefill_tokens
        if stalling:
            if self.stall_entered is not None:
                self.stall_entered.set()
            if self.stall_release is not None:
                self.stall_release.wait(timeout=5.0)
        with self.lock:
            sess = self.sessions[sid]
            rem = len(sess.prefill_tokens) - sess.prefill_pos
            cap = min(512, max_chunk_tokens) if max_chunk_tokens else 512
            chunk = min(cap, rem)
            sess.prefill_pos += chunk
            self.total_prefill_tokens += chunk
            if sess.prefill_pos < len(sess.prefill_tokens):
                return chunk, None
            sess.token_ids = list(sess.prefill_tokens)
            return chunk, 65  # first token ('A')

    def decode_step_dspark(
        self,
        sids: list[str],
        ancs: list[int],
        *,
        temperatures: Optional[list[float]] = None,
        top_ps: Optional[list[float]] = None,
    ) -> list[list[int]]:
        del ancs, temperatures, top_ps
        out: list[list[int]] = []
        with self.lock:
            for sid in sids:
                sess = self.sessions[sid]
                step_i = self._steps_done.get(sid, 0) + 1
                self._steps_done[sid] = step_i
                if step_i >= self.decode_steps_per_req:
                    emitted = [66] * max(0, self.dspark_burst - 1) + [_MiniTokenizer.EOS_ID]
                else:
                    emitted = [66] * self.dspark_burst
                sess.token_ids.extend(emitted)
                self.dspark_steps += 1
                self.dspark_accepted_total += len(emitted)
                self.total_decode_tokens += len(emitted)
                out.append(emitted)
        return out

    def decode_step_plain(
        self,
        sids: list[str],
        ancs: list[int],
        *,
        temperatures: Optional[list[float]] = None,
        top_ps: Optional[list[float]] = None,
    ) -> list[int]:
        del ancs, temperatures, top_ps
        out: list[int] = []
        with self.lock:
            for sid in sids:
                sess = self.sessions[sid]
                step_i = self._steps_done.get(sid, 0) + 1
                self._steps_done[sid] = step_i
                tok = _MiniTokenizer.EOS_ID if step_i >= self.decode_steps_per_req else 66
                sess.token_ids.append(tok)
                self.total_decode_tokens += 1
                out.append(tok)
        return out

    def close_session(self, sid: str, *, commit_turn: bool = True) -> None:
        if commit_turn and self.park_sleep_s > 0.0:
            time.sleep(self.park_sleep_s)
        with self.lock:
            self.sessions.pop(sid, None)
            self._steps_done.pop(sid, None)


def _parse_req_log_lines(stderr_text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for line in stderr_text.splitlines():
        if "[torad-tpu-req] " in line:
            _, raw = line.split("[torad-tpu-req] ", 1)
            out.append(json.loads(raw))
    return out


# ---------------------------------------------------------------------------
# 1. _PendingRequest per-state timing & terminal accounting
# ---------------------------------------------------------------------------
def test_pending_request_accumulates_all_state_durations_and_metadata(monkeypatch):
    t = [100.0]
    monkeypatch.setattr(time, "perf_counter", lambda: t[0])

    req = _PendingRequest(
        req_id="req-state-1",
        prompt_tokens=[1, 2, 3, 4, 5],
        max_tokens=16,
        temperature=0.0,
        top_p=1.0,
        stop_strings=(),
        out_queue=_AsyncOutQueue(loop=None),
        loop=None,
        tenant_id="tenant-alpha",
    )
    # 10ms queued
    t[0] += 0.010
    req.transition_state("prefilling")
    req.cached_tokens = 2
    req.device_prefilled_tokens = 3
    req.resumed = True
    # 25ms prefilling
    t[0] += 0.025
    req.transition_state("decoding", progressed=True)
    req.padded_batch_size = 8
    req.adaptive_verify = True
    req.decoded_tokens = 4
    # 15ms decoding
    t[0] += 0.015
    req.transition_state("paused")
    # 40ms paused
    t[0] += 0.040
    req.transition_state("decoding")
    # 20ms decoding
    t[0] += 0.020
    req.transition_state("parked")
    # 5ms parked
    t[0] += 0.005
    assert req.finish_once(
        {
            "done": True,
            "finish_reason": "stop",
            "prompt_tokens": 5,
            "cached_tokens": 2,
            "completion_tokens": 4,
        }
    )
    # Second finish_once is a strict no-op.
    assert not req.finish_once({"error": "duplicate"})

    payload = req.out_queue.get_nowait()
    assert req.out_queue.get_nowait() is None
    acct = payload["request_accounting"]
    assert acct["queued_ms"] == pytest.approx(10.0, abs=1e-3)
    assert acct["prefilling_ms"] == pytest.approx(25.0, abs=1e-3)
    assert acct["decoding_ms"] == pytest.approx(35.0, abs=1e-3)
    assert acct["paused_ms"] == pytest.approx(40.0, abs=1e-3)
    assert acct["parked_ms"] == pytest.approx(5.0, abs=1e-3)
    total_states = (
        acct["queued_ms"]
        + acct["prefilling_ms"]
        + acct["decoding_ms"]
        + acct["paused_ms"]
        + acct["parked_ms"]
    )
    assert total_states == pytest.approx(acct["e2e_ms"], abs=1e-2)
    assert acct["cached_tokens"] == 2
    assert acct["device_prefilled_tokens"] == 3
    assert acct["decoded_tokens"] == 4
    assert acct["resumed"] is True
    assert acct["adaptive_verify"] is True
    assert acct["padded_batch_size"] == 8
    assert acct["finish_reason"] == "stop"
    assert acct["error_code"] is None


def test_pending_request_error_and_cancel_emit_accounting(monkeypatch):
    t = [200.0]
    monkeypatch.setattr(time, "perf_counter", lambda: t[0])

    # Error finish
    stored: dict[str, dict[str, Any]] = {}
    req_err = _PendingRequest(
        req_id="req-err",
        prompt_tokens=[10, 20, 30],
        max_tokens=8,
        temperature=0.0,
        top_p=1.0,
        stop_strings=(),
        out_queue=_AsyncOutQueue(loop=None),
        loop=None,
        _on_finish_accounting=lambda rid, acct: stored.__setitem__(rid, acct),
    )
    t[0] += 0.030
    req_err.transition_state("prefilling")
    req_err.device_prefilled_tokens = 2
    t[0] += 0.050
    req_err.finish_once(
        {"error": "Request deadline exceeded.", "error_code": "deadline_already_expired", "http_status": 504}
    )
    err_item = req_err.out_queue.get_nowait()
    assert req_err.out_queue.get_nowait() is None
    assert err_item["queued_ms"] == pytest.approx(30.0, abs=1e-3)
    assert err_item["prefilling_ms"] == pytest.approx(50.0, abs=1e-3)
    assert err_item["device_prefilled_tokens"] == 2
    assert err_item["request_accounting"]["error_code"] == "deadline_already_expired"
    assert stored["req-err"]["e2e_ms"] == pytest.approx(80.0, abs=1e-3)

    # Cancel finish (payload=None still stores accounting without emitting a dict to out_queue)
    req_can = _PendingRequest(
        req_id="req-can",
        prompt_tokens=[10, 20],
        max_tokens=8,
        temperature=0.0,
        top_p=1.0,
        stop_strings=(),
        out_queue=_AsyncOutQueue(loop=None),
        loop=None,
        _on_finish_accounting=lambda rid, acct: stored.__setitem__(rid, acct),
    )
    req_can.cancelled.set()
    t[0] += 0.012
    req_can.finish_once()
    assert req_can.out_queue.get_nowait() is None
    with pytest.raises(queue.Empty):
        req_can.out_queue.get_nowait()
    assert stored["req-can"]["queued_ms"] == pytest.approx(12.0, abs=1e-3)
    assert stored["req-can"]["error_code"] == "cancelled"


# ---------------------------------------------------------------------------
# 2. Client tag resolution, bounded LRU registry, and split RollingDeltaWindow
# ---------------------------------------------------------------------------
def test_resolve_client_tag_precedence_and_lru_bound():
    assert resolve_client_tag({"X-Torad-Client": "lane-1", "X-Client-Name": "other"}, "t1") == "lane-1"
    assert resolve_client_tag({"x-client-name": "worker-a"}, "t1") == "worker-a"
    assert resolve_client_tag({}, "tenant-xyz") == "tenant-xyz"
    assert resolve_client_tag({}, None) == "default"
    assert resolve_client_tag({"x-torad-client": "   "}, "") == "default"

    reg = ClientRequestCounterRegistry(max_clients=256)
    # Seed client-0 first, then touch it again right before overflow so LRU keeps it.
    reg.record("client-0", prompt_tokens=10, device_prefilled_tokens=10, decoded_tokens=2)
    for i in range(1, 256):
        reg.record(f"client-{i}", prompt_tokens=5, device_prefilled_tokens=5, decoded_tokens=1)
    reg.record("client-0", prompt_tokens=10, device_prefilled_tokens=10, decoded_tokens=2)
    for i in range(256, 350):
        reg.record(f"client-{i}", prompt_tokens=3, device_prefilled_tokens=3, decoded_tokens=1, is_error=(i % 2 == 0))

    snap = reg.snapshot()
    totals = reg.totals()
    assert len(snap) == 256
    assert "client-0" in snap
    assert snap["client-0"]["requests"] == 2
    assert "client-1" not in snap  # oldest untouched evicted
    assert totals["requests"] == 351
    assert totals["evicted_clients"] == 94
    assert totals["tracked_clients"] == 256


def test_rolling_delta_window_splits_and_eviction():
    assert format_dspark_split_key(1, False, True) == "b1_adapt0_warm"
    assert format_dspark_split_key(1, False, False) == "b1_adapt0_cold"
    assert format_dspark_split_key(8, False, True) == "b8_adapt0_warm"
    assert format_dspark_split_key(8, True, False) == "b8_adapt1_cold"

    win = RollingDeltaWindow(window=2)
    win.observe_split_delta(
        padded_batch_size=1, adaptive_verify=False, resumed=True, steps_delta=10, accepted_delta=50
    )
    win.observe_split_delta(
        padded_batch_size=1, adaptive_verify=False, resumed=True, steps_delta=10, accepted_delta=30
    )
    # Third observation rolls off the first (50/10) so window retains (30/10) + (60/10) = 90/20 = 4.5.
    win.observe_split_delta(
        padded_batch_size=1, adaptive_verify=False, resumed=True, steps_delta=10, accepted_delta=60
    )
    win.observe_split_delta(
        padded_batch_size=8, adaptive_verify=False, resumed=False, steps_delta=4, accepted_delta=12
    )
    splits = win.split_stats()
    assert splits["b1_adapt0_warm"] == {
        "observations": 2,
        "steps_delta": 20,
        "accepted_delta": 90,
        "mean_accepted_per_step": 4.5,
    }
    assert splits["b8_adapt0_cold"] == {
        "observations": 1,
        "steps_delta": 4,
        "accepted_delta": 12,
        "mean_accepted_per_step": 3.0,
    }


# ---------------------------------------------------------------------------
# 3. End-to-end M1 reconciliation: stream + non-stream + error within <= 5%
# ---------------------------------------------------------------------------
def test_m1_multi_request_accounting_matches_metrics_deltas_and_splits(capsys, monkeypatch):
    monkeypatch.delenv("TORAD_TPU_REQUEST_LOG", raising=False)
    tok = _MiniTokenizer()
    # Token 33 ('!') triggers injected prefill failure so we test real scheduler errors too.
    engine = _AccountingScriptedEngine(
        warm_prefix_len=0,
        dspark_burst=4,
        decode_steps_per_req=2,
        fail_on_token=ord("!"),
        park_sleep_s=0.002,
    )
    scheduler = AsyncLiveTPUv3Scheduler(engine, tok, max_batch_size=8, use_dspark=True)
    app = http_app.build_v3_app(
        scheduler, tok, model_id="m1-fixture", max_context=8192, enable_preemption_watcher=False
    )
    try:
        with TestClient(app) as client:
            before = client.get("/metrics").json()
            capsys.readouterr()  # discard startup stderr

            # 1) Cold non-stream chat (client: lane-a)
            r1 = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hello world"}], "max_tokens": 16},
                headers={"x-torad-client": "lane-a"},
            )
            assert r1.status_code == 200, r1.text

            # 2) Cold stream chat (client: lane-a)
            r2 = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "stream prompt"}], "max_tokens": 16, "stream": True},
                headers={"x-torad-client": "lane-a"},
            )
            assert r2.status_code == 200, r2.text

            # Switch engine to warm prefix hits so resumed=True split is exercised!
            engine.warm_prefix_len = 8

            # 3) Warm non-stream Anthropic (client via x-client-name: lane-b)
            r3 = client.post(
                "/v1/messages",
                json={"messages": [{"role": "user", "content": "warm anthropic turn"}], "max_tokens": 16},
                headers={"x-client-name": "lane-b"},
            )
            assert r3.status_code == 200, r3.text

            # 4) Warm stream Anthropic (client via x-tenant-id: tenant-c)
            r4 = client.post(
                "/v1/messages",
                json={"messages": [{"role": "user", "content": "warm stream turn"}], "max_tokens": 16, "stream": True},
                headers={"x-tenant-id": "tenant-c"},
            )
            assert r4.status_code == 200, r4.text

            # 5) Scheduler error request (injected '!' token fails in begin_prefill)
            r5 = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "fail!"}], "max_tokens": 16},
                headers={"x-torad-client": "lane-err"},
            )
            assert r5.status_code == 500, r5.text

            # 6) Ingress deadline error (504 before scheduler submit)
            r6 = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "expired"}], "max_tokens": 16},
                headers={"x-torad-client": "lane-err", "X-Torad-Remaining-Budget-Ms": "0"},
            )
            assert r6.status_code == 504, r6.text

            after = client.get("/metrics").json()
            stderr_out = capsys.readouterr().err
            req_lines = _parse_req_log_lines(stderr_out)

            # Logging is an app setting. A second app can disable it independently.
            monkeypatch.setenv("TORAD_TPU_REQUEST_LOG", "0")
            quiet = http_app.build_v3_app(
                scheduler, tok, model_id="quiet", max_context=8192,
                enable_preemption_watcher=False, owns_runtime=False,
            )
            with TestClient(quiet) as silent_client:
                r_silent = silent_client.post(
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "quiet"}], "max_tokens": 16},
                    headers={"x-torad-client": "lane-quiet"},
                )
                assert r_silent.status_code == 200
                assert _parse_req_log_lines(capsys.readouterr().err) == []

        assert len(req_lines) == 6
        required_keys = {
            "client",
            "tenant_id",
            "prompt_tokens",
            "cached_tokens",
            "device_prefilled_tokens",
            "decoded_tokens",
            "queued_ms",
            "prefilling_ms",
            "decoding_ms",
            "paused_ms",
            "parked_ms",
            "finish_reason",
            "error_code",
        }
        for rec in req_lines:
            assert required_keys.issubset(rec.keys()), rec
            assert rec["e2e_ms"] >= 0.0
            assert rec["queued_ms"] >= 0.0
            assert rec["prefilling_ms"] >= 0.0
            assert rec["decoding_ms"] >= 0.0
            assert rec["paused_ms"] >= 0.0
            assert rec["parked_ms"] >= 0.0

        # Check parked_ms > 0 on successful EOS requests (park_sleep_s=2ms)
        ok_lines = [r for r in req_lines if r["error_code"] is None]
        err_lines = [r for r in req_lines if r["error_code"] is not None]
        assert len(ok_lines) == 4
        assert len(err_lines) == 2
        assert all(r["parked_ms"] >= 1.0 for r in ok_lines)
        assert any(r["resumed"] is False for r in ok_lines)
        assert any(r["resumed"] is True and r["cached_tokens"] == 8 for r in ok_lines)

        # S3: Scheduler-submitted error request IS recorded in SLO latency (sample_count == 5: 4 ok + 1 scheduler err)
        assert after["slo"]["sample_count"] == 5
        assert after["slo"]["goodput"]["total_requests"] == 5
        assert after["slo"]["goodput"]["good_requests"] == 4

        # Reconcile summed per-request log counters against /metrics deltas (< 1% / <= 5%)
        delta_requests = after["total_requests"] - before["total_requests"]
        delta_prefill = after["total_prefill_tokens"] - before["total_prefill_tokens"]
        by_client = after["by_client"]

        sum_log_reqs = len(req_lines)
        sum_log_errs = len(err_lines)
        sum_log_prompt = sum(r["prompt_tokens"] for r in req_lines)
        sum_log_cached = sum(r["cached_tokens"] for r in req_lines)
        sum_log_dev_pf = sum(r["device_prefilled_tokens"] for r in req_lines)
        sum_log_decoded = sum(r["decoded_tokens"] for r in req_lines)

        assert sum_log_reqs == delta_requests == sum(v["requests"] for v in by_client.values())
        assert sum_log_errs == sum(v["errors"] for v in by_client.values()) == 2
        assert sum_log_prompt == sum(v["prompt_tokens"] for v in by_client.values())
        assert sum_log_cached == sum(v["cached_tokens"] for v in by_client.values())
        assert sum_log_dev_pf == sum(v["device_prefilled_tokens"] for v in by_client.values()) == delta_prefill
        assert sum_log_decoded == sum(v["decoded_tokens"] for v in by_client.values())
        assert set(by_client.keys()) == {"lane-a", "lane-b", "tenant-c", "lane-err"}
        assert by_client["lane-a"]["requests"] == 2 and by_client["lane-a"]["errors"] == 0
        assert by_client["lane-b"]["cached_tokens"] == 8
        assert by_client["lane-err"]["requests"] == 2 and by_client["lane-err"]["errors"] == 2

        # Verify split rolling DSpark window deltas in /metrics
        dspark_win = after["dspark_window"]
        splits = dspark_win["by_split"]
        assert "b1_adapt0_cold" in splits
        assert "b1_adapt0_warm" in splits
        for split_key in ("b1_adapt0_cold", "b1_adapt0_warm"):
            s = splits[split_key]
            assert s["steps_delta"] == 4  # 2 requests * 2 decode steps each
            assert s["accepted_delta"] == 16  # 4 steps * 4 tokens each
            assert s["mean_accepted_per_step"] == pytest.approx(4.0, abs=1e-4)
        # Reconcile sum of split accepted_delta against engine total_decode_tokens delta (exact 0% diff!)
        delta_decode = after["total_decode_tokens"] - before["total_decode_tokens"]
        sum_split_accepted = sum(s["accepted_delta"] for s in splits.values())
        assert abs(sum_split_accepted - delta_decode) / max(1, delta_decode) < 0.01
    finally:
        scheduler.stop()


# ---------------------------------------------------------------------------
# 4. S3: /health surfaces oldest_stalled_request
# ---------------------------------------------------------------------------
def test_health_surfaces_oldest_stalled_request():
    entered = threading.Event()
    release = threading.Event()
    tok = _MiniTokenizer()
    engine = _AccountingScriptedEngine(
        stall_on_token=ord("Z"),
        stall_entered=entered,
        stall_release=release,
    )
    watchdog = SchedulerHangWatchdogV3(enabled=True, poll_interval_s=0.05)
    scheduler = AsyncLiveTPUv3Scheduler(
        engine, tok, max_batch_size=4, use_dspark=True, hang_watchdog=watchdog
    )
    app = http_app.build_v3_app(
        scheduler,
        tok,
        model_id="s3-health-fixture",
        max_context=8192,
        enable_preemption_watcher=False,
        hang_watchdog=watchdog,
    )
    try:
        with TestClient(app) as client:
            idle_h = client.get("/health").json()
            assert "oldest_stalled_request" in idle_h
            assert idle_h["oldest_stalled_request"] is None

            # Submit a request that blocks in prefill
            req_id, out_q = scheduler.submit(
                [ord("Z"), 65, 66], max_tokens=8, temperature=0.0, top_p=1.0
            )
            assert entered.wait(timeout=3.0)
            time.sleep(0.02)

            stalled_h = client.get("/health").json()
            oldest = stalled_h["oldest_stalled_request"]
            assert isinstance(oldest, dict)
            assert oldest["request_id"] == req_id
            assert oldest["state"] == "prefilling"
            assert oldest["stall_seconds"] >= 0.0
            assert oldest["last_progress_at"] > 0.0

            release.set()
            # Drain until completion
            while out_q.get(timeout=3.0) is not None:
                pass
            # Let scheduler return to idle loop tick
            time.sleep(0.05)
            after_h = client.get("/health").json()
            assert after_h["oldest_stalled_request"] is None
    finally:
        release.set()
        scheduler.stop()


# ---------------------------------------------------------------------------
# 5. S8: Idle scheduler loop no longer makes discarded governor.step() calls
# ---------------------------------------------------------------------------
def test_s8_idle_scheduler_does_not_call_discarded_governor_step(monkeypatch):
    tok = _MiniTokenizer()
    engine = _AccountingScriptedEngine()
    scheduler = AsyncLiveTPUv3Scheduler(engine, tok, max_batch_size=4, use_dspark=True)
    step_calls = [0]
    orig_step = scheduler._closed_loop_governor.step

    def spy_step(inputs):
        step_calls[0] += 1
        return orig_step(inputs)

    monkeypatch.setattr(scheduler._closed_loop_governor, "step", spy_step)
    try:
        # Run one request so loop transitions active -> idle
        _, out_q = scheduler.submit([65, 66, 67], max_tokens=8, temperature=0.0, top_p=1.0)
        while out_q.get(timeout=3.0) is not None:
            pass
        # Let scheduler idle for several 50ms wait ticks
        time.sleep(0.2)
        assert step_calls[0] == 0
        # Governor stats still work via its attached inputs provider
        gov_stats = scheduler.closed_loop_governor_stats()
        assert isinstance(gov_stats, dict)
        assert "current_regime" in gov_stats
    finally:
        scheduler.stop()


def test_dspark_adaptive_verify_and_batched_split_keys_in_metrics():
    tok = _MiniTokenizer()
    engine = _AccountingScriptedEngine(
        warm_prefix_len=4,
        dspark_burst=5,
        decode_steps_per_req=2,
        enable_adaptive_verify=True,
    )
    scheduler = AsyncLiveTPUv3Scheduler(engine, tok, max_batch_size=8, use_dspark=True)
    app = http_app.build_v3_app(
        scheduler, tok, model_id="m1-adapt-fixture", max_context=8192, enable_preemption_watcher=False
    )
    try:
        with TestClient(app) as client:
            r = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "adaptive test"}], "max_tokens": 20},
                headers={"x-torad-client": "adapt-client"},
            )
            assert r.status_code == 200, r.text
            metrics = client.get("/metrics").json()
        splits = metrics["dspark_window"]["by_split"]
        assert "b1_adapt1_warm" in splits
        assert splits["b1_adapt1_warm"]["steps_delta"] == 2
        assert splits["b1_adapt1_warm"]["accepted_delta"] == 10
        assert splits["b1_adapt1_warm"]["mean_accepted_per_step"] == pytest.approx(5.0, abs=1e-4)
    finally:
        scheduler.stop()
