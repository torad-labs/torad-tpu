"""Regression tests for H3 Host-RAM compaction, `array('I')` turn cache, and immediate SSE keepalives.

Covers:
1. `cli.DEFAULT_COMPACT_SNAPSHOTS is True` with `--no-compact-snapshots` and
   `TORAD_TPU_COMPACT_SNAPSHOTS=0` escape hatches + `clamp_host_kv_gb_to_available_ram`.
2. `http_app._UntrackedTurnTokenCache` `array.array('I')` (`4 B/token`, `gc.is_tracked == False`)
   storage, exact `list[int]` slice round-trips, `CrossUpgradeWarmStateBundleV3` compatibility,
   and `max_total_tokens` (`16_777_216` = `64 MiB` default) LRU eviction.
3. Concurrent 250K-token cold streaming requests carrying `x-stainless-timeout` immediately flush
   `200 OK` + initial SSE event + `: keepalive\\n\\n` heartbeats while queued in `scheduler._pending`,
   never fail with speculative `504` refusals, and complete cleanly once admitted; meanwhile truly
   expired deadlines (`x-stainless-timeout: 0`) and explicit strict budgets
   (`x-torad-remaining-budget-ms: 1` on a 200K cold prompt) still return `504`.
"""

from __future__ import annotations

import array
import asyncio
import gc
import json
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from typing import Any

import pytest

from models.inkling2_small.serving import cli as cli_mod
from models.inkling2_small.serving import http_app as http_mod
from models.inkling2_small.serving.chat_format import END_SAMPLING
from models.inkling2_small.serving.scheduler import AsyncLiveTPUv3Scheduler
from models.inkling2_small.serving.session_checkpoint_bundle import CrossUpgradeWarmStateBundleV3


# ---------------------------------------------------------------------------
# 1. CLI `DEFAULT_COMPACT_SNAPSHOTS = True` & Host KV Memory Clamping
# ---------------------------------------------------------------------------
def test_cli_compact_snapshots_default_true_and_escape_hatches(monkeypatch):
    assert cli_mod.DEFAULT_COMPACT_SNAPSHOTS is True

    default_cfg = cli_mod.parse_server_args(["--model", "gs://bucket/inkling2.gguf"], environ={})
    assert default_cfg.compact_snapshots is True

    # CLI escape hatch: --no-compact-snapshots overrides default and env=1.
    cfg_cli_off = cli_mod.parse_server_args(
        ["--model", "gs://bucket/inkling2.gguf", "--no-compact-snapshots"],
        environ={"TORAD_TPU_COMPACT_SNAPSHOTS": "1"},
    )
    assert cfg_cli_off.compact_snapshots is False

    # Env escape hatches: TORAD_TPU_COMPACT_SNAPSHOTS=0/false/off/no disable compaction.
    for falsy in ("0", "false", "FALSE", "off", "no"):
        cfg_env_off = cli_mod.parse_server_args(
            ["--model", "gs://bucket/inkling2.gguf"],
            environ={"TORAD_TPU_COMPACT_SNAPSHOTS": falsy},
        )
        assert cfg_env_off.compact_snapshots is False

    # Explicit --compact-snapshots overrides TORAD_TPU_COMPACT_SNAPSHOTS=0.
    cfg_cli_on = cli_mod.parse_server_args(
        ["--model", "gs://bucket/inkling2.gguf", "--compact-snapshots"],
        environ={"TORAD_TPU_COMPACT_SNAPSHOTS": "0"},
    )
    assert cfg_cli_on.compact_snapshots is True

    # cli.main() syncs TORAD_TPU_COMPACT_SNAPSHOTS=1 by default and clamps host_kv_gb.
    captured: dict[str, Any] = {}

    def _fake_run_v3(*, compact_snapshots: bool = False, **kwargs: Any) -> int:
        captured.update(kwargs)
        captured["compact_snapshots"] = compact_snapshots
        captured["env_compact"] = os.environ.get("TORAD_TPU_COMPACT_SNAPSHOTS")
        return 0

    monkeypatch.setattr(http_mod, "run_v3_gguf_server", _fake_run_v3)
    monkeypatch.setattr(
        cli_mod,
        "clamp_host_kv_gb_to_available_ram",
        lambda gb: 88.5 if gb == cli_mod.DEFAULT_HOST_KV_GB else gb,
    )
    monkeypatch.delenv("TORAD_TPU_COMPACT_SNAPSHOTS", raising=False)
    assert cli_mod.main(["--model", "gs://bucket/inkling2.gguf"]) == 0
    assert captured["compact_snapshots"] is True
    assert captured["env_compact"] == "1"
    assert captured["host_kv_gb"] == pytest.approx(88.5)


def test_clamp_host_kv_gb_to_available_ram_bounds_and_proc_meminfo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    clamp = cli_mod.clamp_host_kv_gb_to_available_ram
    gib = 1024**3

    # Disabled (0 GiB) stays 0 GiB.
    assert clamp(0.0, mem_available_bytes=120 * gib) == 0.0

    # Small 16-32 GiB dev laptops / CI (< 64 GiB) are never altered unexpectedly.
    for small_gib in (16, 32, 63):
        assert clamp(128.0, mem_available_bytes=small_gib * gib) == 128.0
    assert capsys.readouterr().err == ""

    # High-RAM TPU VM with ample headroom (380 GiB available, 48 GiB reserve -> 332 GiB cap) stays unchanged.
    assert clamp(128.0, mem_available_bytes=380 * gib, reserve_gib=48.0) == 128.0
    assert capsys.readouterr().err == ""

    # Pressured TPU VM (140 GiB available, 48 GiB reserve -> 92.0 GiB cap) clamps and logs [torad-tpu-serve].
    clamped = clamp(128.0, mem_available_bytes=140 * gib, reserve_gib=48.0)
    assert clamped == pytest.approx(92.0)
    err_out = capsys.readouterr().err
    assert "[torad-tpu-serve]" in err_out
    assert "92.00 GiB" in err_out

    # Floor of 8.0 GiB holds when avail_gib >= 64.0 but avail_gib - reserve_gib < 8.0.
    assert clamp(64.0, mem_available_bytes=68 * gib, reserve_gib=64.0) == pytest.approx(8.0)
    _ = capsys.readouterr()

    # Non-positive or unavailable /proc/meminfo leaves requested_gb untouched.
    assert clamp(128.0, mem_available_bytes=0) == 128.0
    missing_path = str(tmp_path / "no_such_meminfo")
    assert cli_mod._read_linux_mem_available_bytes(missing_path) is None

    # /proc/meminfo parsing on Linux (`146800640 kB` = `140.0 GiB`).
    fake_meminfo = tmp_path / "meminfo"
    fake_meminfo.write_text(
        "MemTotal:       470000000 kB\n"
        "MemFree:         20000000 kB\n"
        "MemAvailable:   146800640 kB\n",
        encoding="utf-8",
    )
    parsed_bytes = cli_mod._read_linux_mem_available_bytes(str(fake_meminfo))
    assert parsed_bytes == 140 * gib
    monkeypatch.setattr(cli_mod.sys, "platform", "linux")
    monkeypatch.setattr(cli_mod, "_read_linux_mem_available_bytes", lambda: parsed_bytes)
    assert clamp(128.0, reserve_gib=48.0) == pytest.approx(92.0)


# ---------------------------------------------------------------------------
# 2. `_UntrackedTurnTokenCache` `array('I')` (`4 B/token`) & `64 MiB` LRU Cap
# ---------------------------------------------------------------------------
def test_untracked_turn_token_cache_array_storage_slices_and_lru_cap():
    assert http_mod.DEFAULT_TURN_TOKEN_CACHE_MAX_TOKENS == 16_777_216
    assert http_mod.DEFAULT_TURN_TOKEN_CACHE_MAX_TOKENS * 4 == 64 * 1024 * 1024

    default_cache = http_mod._UntrackedTurnTokenCache()
    assert default_cache.max_total_tokens == 16_777_216

    # 300K-token sequence stored as `array('I')` (4 B/token, untracked by cyclic GC).
    n_large = 300_000
    seq_large = [(i * 7 + 13) % 201_088 for i in range(n_large)]
    k1 = b"\xaa" * 16
    default_cache.record_prefix_tokens(k1, seq_large)

    entry = default_cache._entries[k1]
    assert isinstance(entry.tokens, array.array)
    assert entry.tokens.typecode == "I"
    assert entry.tokens.itemsize == 4
    # Zero PyLong referents walked by cyclic GC (`array('I')` holds raw 4 B/token C words, not Python ints).
    assert not any(isinstance(r, int) for r in gc.get_referents(entry.tokens))
    assert memoryview(entry.tokens).nbytes == n_large * 4
    assert sys.getsizeof(entry.tokens) < int(n_large * 4.1)
    assert default_cache.total_tokens == n_large
    assert default_cache.token_bytes == n_large * 4

    # Exact list[int] round-trip & sub-slice extraction.
    full_out = default_cache.get_prefix_tokens(k1)
    assert type(full_out) is list
    assert full_out == seq_large
    slice_out = default_cache.get_prefix_tokens(k1, 12_345, 98_765)
    assert type(slice_out) is list
    assert slice_out == seq_large[12_345:98_765]

    # Strict LRU eviction under max_total_tokens ceiling.
    capped = http_mod._UntrackedTurnTokenCache(max_total_tokens=650_000)
    d1, d2, d3 = b"\x01" * 16, b"\x02" * 16, b"\x03" * 16
    t1 = [100 + (i % 1000) for i in range(300_000)]
    t2 = [200 + (i % 1000) for i in range(300_000)]
    t3 = [300 + (i % 1000) for i in range(300_000)]

    capped.record_prefix_tokens(d1, t1)
    capped.record_prefix_tokens(d2, t2)
    assert capped.total_tokens == 600_000
    assert capped.token_bytes == 600_000 * 4

    # Touch d1 so d1 becomes MRU and d2 becomes LRU.
    assert capped.get_prefix_tokens(d1, 0, 5) == t1[:5]

    # Inserting d3 (300K) pushes total to 900K > 650K -> evicts d2 (LRU), keeping d1 + d3 (600K).
    capped.record_prefix_tokens(d3, t3)
    assert capped.total_tokens == 600_000
    assert capped.token_bytes == 600_000 * 4
    assert capped.get_prefix_tokens(d2) is None
    assert capped.get_prefix_tokens(d1, 0, 8) == t1[:8]
    assert capped.get_prefix_tokens(d3, 0, 8) == t3[:8]
    assert capped.stats()["evictions"] >= 1

    # Single oversized entry (> max_total_tokens) is ignored without evicting existing entries.
    capped.record_prefix_tokens(b"\xff" * 16, [1] * 700_000)
    assert capped.total_tokens == 600_000
    assert b"\xff" * 16 not in capped._entries

    # Warm-state export/import round-trip compatibility with CrossUpgradeWarmStateBundleV3.
    small_src = http_mod._UntrackedTurnTokenCache()
    small_src.record_prefix_tokens(b"\x10" * 16, [11, 22, 33, 44, 200_050])
    bundle = CrossUpgradeWarmStateBundleV3.export_bytes(turn_token_cache=small_src)
    small_dst = http_mod._UntrackedTurnTokenCache()
    summary = CrossUpgradeWarmStateBundleV3.import_bytes(bundle, turn_token_cache=small_dst)
    assert summary.turn_entries_restored == 1
    assert small_dst.get_prefix_tokens(b"\x10" * 16) == [11, 22, 33, 44, 200_050]
    assert isinstance(small_dst._entries[b"\x10" * 16].tokens, array.array)
    assert small_dst._entries[b"\x10" * 16].tokens.typecode == "I"


# ---------------------------------------------------------------------------
# 3. Immediate `200 OK` SSE Headers + Keepalives & Zero Speculative `504`s
# ---------------------------------------------------------------------------
class _BurstColdTokenizer:
    """Fast deterministic tokenizer expanding `COLD_<N>` markers into `N`-token cold prompts."""

    end_sampling_id = 200_001

    def get_vocab(self) -> dict[str, int]:
        return {END_SAMPLING: self.end_sampling_id}

    def encode(self, text: str, add_special_tokens: bool = False) -> Any:
        for marker, count in (("COLD_250K", 250_000), ("COLD_200K", 200_000)):
            idx = text.find(marker)
            if idx >= 0:
                seed = sum(ord(c) for c in text[: idx + len(marker) + 8]) % 997
                return SimpleNamespace(
                    ids=[1000 + ((i + seed) % 60_000) for i in range(count)],
                    offsets=[],
                )
        ids = [ord(ch) for ch in text] or [97]
        return SimpleNamespace(ids=ids, offsets=[(i, i + 1) for i in range(len(text))])

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        chars = [chr(t) for t in ids if 32 <= int(t) < 127]
        return "".join(chars)


class _SingleSlotColdBurstEngine:
    """1-slot engine forcing concurrent cold requests to queue in `scheduler._pending`."""

    devices: list[Any] = []
    max_slots = 1
    global_kv_pages = 2048
    free_page_count = 2048
    dspark_weights = None
    num_chips = 4
    prefix_cache = None

    def __init__(self) -> None:
        self.sessions: dict[str, Any] = {}
        self.first_prefill_entered = threading.Event()
        self.release_first_prefill = threading.Event()
        self.prefill_starts: list[tuple[str, int]] = []
        self._lock = threading.Lock()

    def begin_prefill(self, session_id: str, prompt_tokens: list[int], tenant_id: str = "default") -> Any:
        with self._lock:
            idx = len(self.prefill_starts)
            self.prefill_starts.append((session_id, len(prompt_tokens)))
            sess = SimpleNamespace(
                slot_id=0,
                prefill_pos=0,
                prefill_tokens=list(prompt_tokens),
                token_ids=list(prompt_tokens),
            )
            self.sessions[session_id] = sess
        if idx == 0:
            self.first_prefill_entered.set()
        return sess

    def prefill_one_chunk(self, session_id: str, max_chunk_tokens: Any = None, **_kw: Any) -> tuple[bool, int]:
        if self.prefill_starts and self.prefill_starts[0][0] == session_id:
            self.release_first_prefill.wait(timeout=5.0)
        sess = self.sessions[session_id]
        sess.prefill_pos = len(sess.prefill_tokens)
        return True, ord("O")

    def decode_step_plain(
        self,
        active_sessions: list[str],
        input_tokens: Any = None,
        **_kw: Any,
    ) -> list[int]:
        return [ord("K") for _ in active_sessions]

    def decode_step_batch(self, active_sessions: list[str], **_kw: Any) -> dict[str, int]:
        return {sid: ord("K") for sid in active_sessions}

    def close_session(self, session_id: str, commit_turn: bool = False) -> None:
        with self._lock:
            self.sessions.pop(session_id, None)


async def _drive_asgi_stream(
    app: Any,
    path: str,
    payload: dict[str, Any],
    headers: dict[str, str],
) -> tuple[asyncio.Task[None], list[dict[str, Any]], asyncio.Event, asyncio.Event]:
    raw_body = json.dumps(payload).encode("utf-8")
    raw_headers = [(b"content-type", b"application/json")] + [
        (k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers.items()
    ]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": raw_headers,
    }
    messages: list[dict[str, Any]] = []
    started_ev = asyncio.Event()
    keepalive_ev = asyncio.Event()
    done_ev = asyncio.Event()
    body_sent = False

    async def receive() -> dict[str, Any]:
        nonlocal body_sent
        if not body_sent:
            body_sent = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        await done_ev.wait()
        return {"type": "http.disconnect"}

    async def send(msg: dict[str, Any]) -> None:
        messages.append(msg)
        if msg["type"] == "http.response.start":
            started_ev.set()
        elif msg["type"] == "http.response.body":
            chunk = msg.get("body", b"")
            if b": keepalive\n\n" in chunk:
                keepalive_ev.set()
            if not msg.get("more_body", False):
                done_ev.set()

    task = asyncio.create_task(app(scope, receive, send))
    return task, messages, started_ev, keepalive_ev


@pytest.mark.anyio
async def test_concurrent_250k_cold_streams_with_stainless_timeout_yield_immediate_200_and_keepalives():
    tok = _BurstColdTokenizer()
    eng = _SingleSlotColdBurstEngine()
    sched = AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=False, max_batch_size=1)
    app = http_mod.build_v3_app(
        sched,
        tok,
        model_id="inkling-2-small",
        max_context=327_680,
        enable_preemption_watcher=False,
        sse_heartbeat_s=0.02,
    )
    assert http_mod.DEFAULT_SSE_HEARTBEAT_S == pytest.approx(5.0)
    assert isinstance(app.state.turn_token_cache, http_mod._UntrackedTurnTokenCache)

    try:
        # Request 1 occupies the single batch/prefill slot.
        t1, msgs1, start1, _ = await _drive_asgi_stream(
            app,
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "COLD_250K_leader"}],
                "max_tokens": 2,
                "stream": True,
            },
            {"x-stainless-timeout": "120"},
        )
        await asyncio.wait_for(start1.wait(), timeout=2.0)
        assert await asyncio.to_thread(eng.first_prefill_entered.wait, 2.0)
        assert msgs1[0]["status"] == 200

        # Queue concurrent 250K-token cold requests behind Request 1 across BOTH OpenAI & Anthropic SSE!
        # Include both `x-stainless-timeout: 120` AND a tight `x-stainless-timeout: 2` (which old
        # heuristic `250_000 / 32_000 * 0.8 = 6.25s > 2.0s` used to kill with 504!).
        t2, msgs2, start2, ka2 = await _drive_asgi_stream(
            app,
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "COLD_250K_chat_waiter"}],
                "max_tokens": 2,
                "stream": True,
            },
            {"x-stainless-timeout": "120"},
        )
        t3, msgs3, start3, ka3 = await _drive_asgi_stream(
            app,
            "/v1/messages",
            {
                "messages": [{"role": "user", "content": "COLD_250K_anth_waiter"}],
                "max_tokens": 2,
                "stream": True,
            },
            {"x-stainless-timeout": "2"},
        )

        # WHILE Request 1 still holds the ONLY slot (so t2 and t3 sit in `sched._pending`):
        # BOTH t2 and t3 MUST immediately flush HTTP 200 + initial SSE chunk + `: keepalive\n\n`!
        await asyncio.wait_for(asyncio.gather(start2.wait(), start3.wait()), timeout=1.0)
        await asyncio.wait_for(asyncio.gather(ka2.wait(), ka3.wait()), timeout=1.0)
        assert len(eng.prefill_starts) == 1, "Waiters must still be queued in _pending while slot 0 is busy"

        assert msgs2[0]["status"] == 200
        body_so_far_2 = b"".join(m.get("body", b"") for m in msgs2 if m["type"] == "http.response.body")
        assert b'"role": "assistant"' in body_so_far_2 or b'"role":"assistant"' in body_so_far_2
        assert b": keepalive\n\n" in body_so_far_2

        assert msgs3[0]["status"] == 200
        body_so_far_3 = b"".join(m.get("body", b"") for m in msgs3 if m["type"] == "http.response.body")
        assert b"event: message_start" in body_so_far_3
        assert b": keepalive\n\n" in body_so_far_3

        # Release slot 0: all three 250K cold streams finish cleanly with generated "OK" tokens!
        eng.release_first_prefill.set()
        await asyncio.wait_for(asyncio.gather(t1, t2, t3), timeout=5.0)

        full_chat = b"".join(m.get("body", b"") for m in msgs2 if m["type"] == "http.response.body").decode("utf-8")
        assert "data: [DONE]" in full_chat
        assert '"error"' not in full_chat
        chat_deltas = [
            json.loads(line[6:])["choices"][0]["delta"].get("content", "")
            for line in full_chat.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        assert "".join(chat_deltas) == "OK"

        full_anth = b"".join(m.get("body", b"") for m in msgs3 if m["type"] == "http.response.body").decode("utf-8")
        assert "event: message_stop" in full_anth
        assert "event: error" not in full_anth
        assert '"text": "O"' in full_anth or '"text":"O"' in full_anth
        assert len(eng.prefill_starts) == 3
        assert all(tok_len == 250_000 for _, tok_len in eng.prefill_starts)
    finally:
        eng.release_first_prefill.set()
        sched.stop()


def test_expired_stainless_timeout_and_strict_torad_budget_ms_still_return_504():
    from fastapi.testclient import TestClient

    tok = _BurstColdTokenizer()
    eng = _SingleSlotColdBurstEngine()
    eng.release_first_prefill.set()
    sched = AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=False, max_batch_size=2)
    app = http_mod.build_v3_app(
        sched,
        tok,
        model_id="inkling-2-small",
        max_context=327_680,
        enable_preemption_watcher=False,
    )
    try:
        with TestClient(app) as client:
            for stream in (False, True):
                # 1) Already-expired `x-stainless-timeout: 0` still rejects with 504 at ingress.
                r_exp_chat = client.post(
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2, "stream": stream},
                    headers={"x-stainless-timeout": "0"},
                )
                assert r_exp_chat.status_code == 504
                assert r_exp_chat.json()["error"]["code"] == "deadline_already_expired"

                r_exp_anth = client.post(
                    "/v1/messages",
                    json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2, "stream": stream},
                    headers={"x-stainless-timeout": "0"},
                )
                assert r_exp_anth.status_code == 504
                assert r_exp_anth.json()["error"]["code"] == "deadline_already_expired"

                # 2) Explicit strict `x-torad-remaining-budget-ms: 1` (and `500` ms) +
                #    `x-torad-budget-ms` for a 200K cold prompt still reject with 504!
                for hdr_name in ("x-torad-remaining-budget-ms", "x-torad-budget-ms"):
                    r_strict_1ms = client.post(
                        "/v1/chat/completions",
                        json={
                            "messages": [{"role": "user", "content": "COLD_200K_strict_1ms"}],
                            "max_tokens": 2,
                            "stream": stream,
                        },
                        headers={hdr_name: "0.001"},
                    )
                    assert r_strict_1ms.status_code == 504
                    assert r_strict_1ms.json()["error"]["code"] in (
                        "deadline_already_expired",
                        "insufficient_budget_for_prefill",
                    )

                    # Non-expired 500ms budget is NOT speculatively rejected by heuristic viability kills.
                    r_live_500ms = client.post(
                        "/v1/chat/completions",
                        json={
                            "messages": [{"role": "user", "content": "COLD_200K_strict_500ms"}],
                            "max_tokens": 2,
                            "stream": stream,
                        },
                        headers={hdr_name: "500"},
                    )
                    assert r_live_500ms.status_code == 200
    finally:
        sched.stop()


def test_llama_compat_ignore_eos_timings_props_and_tokenize():
    from fastapi.testclient import TestClient

    class _EarlyEosEngine(_SingleSlotColdBurstEngine):
        def decode_step_plain(self, active_sessions: list[str], input_tokens: Any = None, **_kw: Any) -> list[int]:
            # Emit END_SAMPLING (200_001) on decode step 1, then 'Z' thereafter.
            out: list[int] = []
            for sid in active_sessions:
                sess = self.sessions[sid]
                step_n = int(getattr(sess, "decode_steps", 0))
                sess.decode_steps = step_n + 1
                out.append(200_001 if step_n == 0 else ord("Z"))
            return out

    tok = _BurstColdTokenizer()
    eng = _EarlyEosEngine()
    eng.release_first_prefill.set()
    sched = AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=False, max_batch_size=2)
    app = http_mod.build_v3_app(
        sched,
        tok,
        model_id="Inkling-2-Small-abliterated-W4A8-TPU",
        max_context=327_680,
        enable_preemption_watcher=False,
    )
    try:
        with TestClient(app) as client:
            r_props = client.get("/props")
            assert r_props.status_code == 200
            assert r_props.json()["default_generation_settings"]["n_ctx"] == 327_680
            assert r_props.json()["model_alias"] == "Inkling-2-Small-abliterated-W4A8-TPU"

            r_tok = client.post("/tokenize", json={"content": "hello"})
            assert r_tok.status_code == 200
            assert r_tok.json()["tokens"] == [ord(c) for c in "hello"]

            # Normal turn stops at END_SAMPLING on step 1 -> 2 tokens ("O" + EOS), finish_reason == "stop".
            r_stop = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5, "stream": False},
            )
            assert r_stop.status_code == 200
            j_stop = r_stop.json()
            assert j_stop["choices"][0]["finish_reason"] == "stop"
            assert j_stop["usage"]["completion_tokens"] == 2
            assert j_stop["timings"]["predicted_n"] == 2
            assert j_stop["timings"]["prompt_n"] >= 1

            # Streaming turn with ignore_eos=True continues past END_SAMPLING to max_tokens=5 -> finish_reason == "length".
            r_ign = client.post(
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 5,
                    "ignore_eos": True,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            )
            assert r_ign.status_code == 200
            events = [
                json.loads(line[6:])
                for line in r_ign.text.splitlines()
                if line.startswith("data: ") and line != "data: [DONE]"
            ]
            term = events[-1]
            assert term["choices"][0]["finish_reason"] == "length"
            assert term["usage"]["completion_tokens"] == 5
            assert term["timings"]["predicted_n"] == 5
            assert term["timings"]["prompt_ms"] >= 0.0
            assert term["timings"]["predicted_ms"] >= 0.0
    finally:
        sched.stop()
