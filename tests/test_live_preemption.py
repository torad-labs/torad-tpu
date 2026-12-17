"""Tests for `live_preemption.py` — zero-token-drop live decode preemption.

Covers:
  1. Token-exact suspend/resume: a stream preempted after 10 of 25 tokens resumes and
     emits the byte-identical stream (tokens, decoder pieces, parser deltas, out_queue
     dicts, tool calls) as an uninterrupted run.
  2. Anti-thrash guards: cooldown, V advantage margin, background-tenant bypass,
     `max_preempts_per_request`, `min_decode_tokens_before_preempt`, `max_paused_sessions`.
  3. Tiered KV integration: full pages land in Tier-2 via `swap_out_session`, are
     restored via `swap_in_session`, and HBM slots are freed.
  4. Prefix-cache fallback path when no tiered manager is present.
  5. Resume ordering: lowest-V paused tenant resumes first (oldest on V tie).
"""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from torad_tpu.scheduler.admission import KVPagePoolExhausted
from torad_tpu.models.inkling2_small.chat import (
    CONTENT_TEXT,
    CONTENT_TOOL_JSON,
    CONTENT_THINKING,
    END_MESSAGE,
    Inkling2StreamParser,
)
from torad_tpu.scheduler.fairness import (
    VirtualTokenCounterSchedulerV3,
)
from torad_tpu.scheduler.preemption import (
    LivePreemptionCoordinatorV3,
    PausedDecodeSession,
)
from torad_tpu.cache.prefix.pages import BoundarySnapshot
from torad_tpu.scheduler.loop import (
    IncrementalTokenizerDecoder,
    _ActiveDecode,
    _AsyncOutQueue,
    _PendingRequest,
)
from torad_tpu.cache.prefix.entries import SubPageTailSnapshot
from torad_tpu.cache.offload.tiers import (
    KVPage,
    TieredKVManagerV3,
)

PAGE = 8
TEST_HEADS = 2
TEST_DIM = 4
TEST_LAYERS = 2
TEST_CHIPS = 2


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


def make_tiered_kv(**kw) -> TieredKVManagerV3:
    args = dict(
        num_chips=TEST_CHIPS,
        page_size=PAGE,
        num_layers=TEST_LAYERS,
        num_kv_heads=TEST_HEADS,
        head_dim=TEST_DIM,
        max_hbm_pages=16,
        max_host_pages=64,
        kv_dtype="int8",
    )
    args.update(kw)
    return TieredKVManagerV3(**args)


def make_kv_page(seed: int) -> KVPage:
    rng = np.random.default_rng(seed)
    shape = (TEST_CHIPS, TEST_LAYERS, TEST_HEADS, PAGE, TEST_DIM)
    return KVPage(
        k=rng.integers(-128, 127, size=shape, dtype=np.int8),
        v=rng.integers(-128, 127, size=shape, dtype=np.int8),
        k_scales=np.ones((TEST_CHIPS, TEST_LAYERS, TEST_HEADS, PAGE), dtype=np.float32),
        v_scales=np.ones((TEST_CHIPS, TEST_LAYERS, TEST_HEADS, PAGE), dtype=np.float32),
    )


class FakeTokenizer:
    """Deterministic tokenizer: id -> ASCII piece; any id >= 1000 is `t<id> `."""

    def __init__(self) -> None:
        self._special = {
            100: CONTENT_THINKING,
            101: CONTENT_TEXT,
            102: CONTENT_TOOL_JSON,
            103: END_MESSAGE,
            301: "answer ",
            302: '{"name": "get_weather", "args": {"city": "SF"}}',
            999: "<|eos|>",
        }

    def get_vocab(self):
        return {f"t{i}": i for i in range(1000, 1100)} | {"<|eos|>": 999}

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return "".join(self._special.get(int(i), f"t{int(i)} ") for i in ids)


class FakePrefixCache:
    """Minimal prefix-cache stand-in: content-hashed pages kept in a dict."""

    def __init__(self, page_size: int) -> None:
        self.page_size = page_size
        self.entries: dict[bytes, SimpleNamespace] = {}

    def compute_page_hashes(self, tokens):
        out = []
        for i in range(0, len(tokens) - self.page_size + 1, self.page_size):
            h = hashlib.sha256()
            for t in tokens[i : i + self.page_size]:
                h.update(int(t).to_bytes(4, "little"))
            out.append(h.digest())
        return out

    def insert_or_pin_page(self, parent, page_hash, phys, snapshot=None):
        self.entries[page_hash] = SimpleNamespace(phys_page=phys, snapshot=snapshot)
        return page_hash, False

    def release_pages(self, hashes):
        pass

    def get_entry(self, page_hash):
        return self.entries.get(page_hash)


class FakeSession:
    def __init__(self, session_id: str, slot_id: int) -> None:
        self.session_id = session_id
        self.slot_id = slot_id
        self.token_ids: list[int] = []
        self.page_table: list[int] = []
        self.cached_page_hashes: list[bytes] = []
        self.dspark_pos = 0


class FakeEngine:
    def __init__(self, *, use_tiered: bool = True, use_cache: bool = True,
                 page_size: int = PAGE, max_slots: int = 4) -> None:
        self.page_size = page_size
        self.max_slots = max_slots
        self.max_context = 100_000
        self.sessions: dict[str, FakeSession] = {}
        self._slots = list(range(max_slots))
        self._next_page = 10_000
        self.tiered_kv = make_tiered_kv(page_size=page_size) if use_tiered else None
        self.prefix_cache = FakePrefixCache(page_size) if use_cache else None
        self.boundary_restores: list[tuple[int, int]] = []
        self.tail_restores: list[tuple[int, tuple[int, ...]]] = []
        self.flush_count = 0
        self.closed: list[tuple[str, bool]] = []

    # page allocation helpers
    def _alloc_page(self) -> int:
        p = self._next_page
        self._next_page += 1
        return p

    def open_session(self, session_id: str) -> FakeSession:
        if not self._slots:
            raise RuntimeError("no slots")
        sess = FakeSession(session_id, self._slots.pop(0))
        self.sessions[session_id] = sess
        return sess

    def close_session(self, session_id: str, *, commit_turn: bool = True) -> None:
        sess = self.sessions.pop(session_id, None)
        if sess is None:
            return
        n_cached = len(sess.cached_page_hashes)
        for p in sess.page_table[n_cached:]:
            self._next_page += 0  # phys pages are just ints; pool reuse not needed for tests
        self._slots.append(sess.slot_id)
        self.closed.append((session_id, commit_turn))

    def flush_prefix_snapshots(self, timeout=None):
        self.flush_count += 1

    def capture_slot_boundary(self, slot_id, *, boundary_tokens):
        return BoundarySnapshot(
            swa_state=(np.full((2, 2), boundary_tokens % 251, dtype=np.int8),),
            conv_state=(np.full((2, 3), 5, dtype=np.int16),),
            dspark_state=(),
            boundary_tokens=boundary_tokens,
        )

    def capture_subpage_tail(self, tail_phys, token_ids, boundary_snapshot):
        total = len(token_ids)
        tail_len = total % self.page_size
        return SubPageTailSnapshot(
            k_tail=np.full((tail_len, TEST_DIM), 7, dtype=np.int8),
            v_tail=np.full((tail_len, TEST_DIM), 9, dtype=np.int8),
            k_sc_tail=np.full((tail_len,), 3, dtype=np.int16),
            v_sc_tail=np.full((tail_len,), 4, dtype=np.int16),
            tail_tokens=tuple(token_ids[-tail_len:]),
            total_tokens=total,
            boundary_snapshot=boundary_snapshot,
        )

    def restore_slot_boundary(self, slot_id, snapshot):
        self.boundary_restores.append((slot_id, snapshot.boundary_tokens))

    def restore_subpage_tail(self, tail_phys, snapshot):
        self.tail_restores.append((tail_phys, tuple(snapshot.tail_tokens)))

    def ensure_pages(self, sess, total):
        need = (total + self.page_size - 1) // self.page_size
        while len(sess.page_table) < need:
            sess.page_table.append(self._alloc_page())

    def materialize_handoff_pages(self, hashes, *, pin_for_session=False):
        out = []
        for h in hashes:
            existing = self.prefix_cache.get_entry(h)
            if existing is None:
                assert self.tiered_kv.get_page(h) is not None
                phys = self._alloc_page()
                self.prefix_cache.insert_or_pin_page(None, h, phys)
            else:
                phys = existing.phys_page
            out.append(phys)
        return out

    def mirror_page_to_host_tier(self, page_hash, phys, *, snapshot=None, boundary_tokens=0):
        self.tiered_kv.insert_page(
            page_hash,
            make_kv_page(int.from_bytes(page_hash[:8], "little") % 10_000),
            snapshot=snapshot,
            boundary_tokens=boundary_tokens,
        )




def make_tokenizer():
    return FakeTokenizer()


def make_req(tenant: str, *, req_id: str | None = None, background: bool = False):
    req = _PendingRequest(
        req_id=req_id or f"req-{tenant}",
        prompt_tokens=[11, 22],
        max_tokens=64,
        temperature=0.0,
        top_p=1.0,
        stop_strings=(),
        out_queue=_AsyncOutQueue(),
        loop=None,
        tenant_id=tenant,
    )
    req.tenant_class = "background" if background else "interactive"
    return req


def make_vtc():
    return VirtualTokenCounterSchedulerV3()


def drain(queue) -> list:
    items = []
    while True:
        try:
            items.append(queue.get_nowait())
        except Exception:
            break
    return items


# deterministic next-token rule for the synthetic decode loop
def next_token(history) -> int:
    h = hashlib.sha256(bytes(bytes([t % 256 for t in history]))).hexdigest()
    return 1000 + (int(h, 16) % 800)


def emit_token(act, token: int):
    parser_out = None
    piece, stopped = act.decoder.push(token)
    act.emitted_tokens += 1
    act.tpu_emitted_tokens += 1
    if piece:
        parser_out = act.parser.feed(piece)
    act.req.out_queue.put(
        {
            "reasoning": parser_out.reasoning_delta if parser_out else "",
            "content": parser_out.content_delta if parser_out else "",
            "tool_calls": parser_out.tool_calls if parser_out else [],
            "tool_call_deltas": parser_out.tool_call_deltas if parser_out else [],
        }
    )
    return stopped


def run_decode(engine, act, target_tokens):
    """Decode until act.tpu_emitted_tokens reaches target_tokens."""
    while act.tpu_emitted_tokens < target_tokens:
        sess = engine.sessions[act.session_id]
        token = next_token(tuple(sess.token_ids))
        sess.token_ids.append(token)
        engine.ensure_pages(sess, len(sess.token_ids))
        sess.dspark_pos = len(sess.token_ids)
        act.next_input_token = token
        emit_token(act, token)
    return act


def fresh_stream(engine, session_id, tenant, prompt=(11, 22)):
    req = make_req(tenant)
    sess = engine.open_session(session_id)
    sess.token_ids = list(prompt)
    engine.ensure_pages(sess, len(prompt) + 1)
    act = _ActiveDecode(
        req=req,
        session_id=session_id,
        next_input_token=prompt[-1],
        decoder=IncrementalTokenizerDecoder(make_tokenizer()),
        parser=Inkling2StreamParser(),
        cached_tokens=len(prompt),
        tpu_emitted_tokens=0,
    )
    return act


def default_vtc():
    return VirtualTokenCounterSchedulerV3()


def charge(vtc, tenant, **kw):
    return vtc.charge_tokens(tenant, **kw)


# ---------------------------------------------------------------------------
# Token-exact suspend/resume
# ---------------------------------------------------------------------------


def test_preempted_stream_matches_uninterrupted():
    # Uninterrupted reference run
    eng_ref = FakeEngine()
    act_ref = fresh_stream(eng_ref, "s-ref", "t1")
    run_decode(eng_ref, act_ref, 25)
    ref_msgs = drain(act_ref.req.out_queue)

    # Preempted run: pause after 10 emitted tokens (total = 2 prompt + 10 = 12)
    eng = FakeEngine()
    coord = LivePreemptionCoordinatorV3()
    act = fresh_stream(eng, "s-p", "t1")
    run_decode(eng, act, 10)
    paused = coord.suspend_active_decode(eng, act, now=1000.0)

    assert isinstance(paused, PausedDecodeSession)
    assert paused.act is act
    assert len(paused.committed_token_ids) == 12
    next_input = act.next_input_token

    act2 = coord.pop_and_resume_next(eng, now=1000.1)
    assert act2 is act
    assert act2.tpu_emitted_tokens == 10
    assert act2.next_input_token == next_input
    run_decode(eng, act2, 25)

    got_msgs = drain(act.req.out_queue)
    assert got_msgs == ref_msgs
    assert act2.parser.full_content == act_ref.parser.full_content
    assert act2.tpu_emitted_tokens == 25


def test_detokenizer_writes_after_pause_survive_resume():
    # The detokenizer thread may still process the stream's last step after the
    # scheduler pauses it: its held stop-string text and stop flag must not be
    # rolled back to what they were at pause time.
    eng = FakeEngine()
    coord = LivePreemptionCoordinatorV3()
    act = fresh_stream(eng, "s-late", "t1")
    run_decode(eng, act, 8)
    from torad_tpu.scheduler.tokens import StreamingStopSequenceHoldbackV3

    act._stop_matcher = StreamingStopSequenceHoldbackV3(("STOP",))
    assert act._stop_matcher.push("text S").safe_to_emit == "text "
    coord.suspend_active_decode(eng, act, now=50.0)

    assert act._stop_matcher.push("TO").safe_to_emit == ""
    act.emitted_tokens += 3
    act._matched_stop_sequence = "STOP"
    act._detok_stopped = True
    act.async_stopped = True

    resumed = coord.pop_and_resume_next(eng, now=50.1)
    assert resumed is act
    assert resumed._stop_matcher.push("P").matched_stop_sequence == "STOP"
    assert resumed._matched_stop_sequence == "STOP"
    assert resumed._detok_stopped and resumed.async_stopped


def test_resume_waits_for_kv_pages_and_a_shortage_keeps_the_stream_paused():
    eng = FakeEngine()
    coord = LivePreemptionCoordinatorV3()
    act = fresh_stream(eng, "s-pages", "t1")
    run_decode(eng, act, 3 * PAGE)
    coord.suspend_active_decode(eng, act, now=1.0)

    eng.free_page_count = 0
    assert not coord.can_resume_next(eng, active_count=0)
    eng.free_page_count = 10_000
    # Pages reserved for an admitted prefill are not room to resume into.
    eng.reserved_prefill_pages = lambda: 10_000
    assert not coord.can_resume_next(eng, active_count=0)
    eng.reserved_prefill_pages = lambda: 0
    assert coord.can_resume_next(eng, active_count=0)

    restore = eng.materialize_handoff_pages

    def pool_ran_short(*args, **kwargs):
        raise KVPagePoolExhausted(())

    eng.materialize_handoff_pages = pool_ran_short
    with pytest.raises(KVPagePoolExhausted):
        coord.pop_and_resume_next(eng, now=2.0)
    assert [p.act for p in coord.paused_sessions] == [act]
    assert not any("error" in item for item in drain(act.req.out_queue) if isinstance(item, dict))

    eng.materialize_handoff_pages = restore
    assert coord.pop_and_resume_next(eng, now=3.0) is act
    assert not coord.paused_sessions


def test_preemption_preserves_dspark_and_cached_state():
    eng = FakeEngine()
    coord = LivePreemptionCoordinatorV3()
    act = fresh_stream(eng, "s", "t1")
    run_decode(eng, act, 6)
    paused = coord.suspend_active_decode(eng, act, now=10.0)
    act2 = coord.pop_and_resume_next(eng, now=10.1)
    sess = eng.sessions[act2.session_id]
    assert sess.dspark_pos == len(sess.token_ids) == 8
    assert act2.cached_tokens == act.cached_tokens
    assert act2.preempt_count == 1


def test_suspend_captures_boundary_and_tail():
    eng = FakeEngine()
    coord = LivePreemptionCoordinatorV3()
    act = fresh_stream(eng, "s", "t1")
    run_decode(eng, act, 10)  # total = 12 -> full_pages=1, tail=4
    paused = coord.suspend_active_decode(eng, act, now=1.0)
    assert paused.tail_snapshot is not None
    assert paused.boundary_snapshot.boundary_tokens == 12
    assert tuple(paused.tail_snapshot.tail_tokens) == paused.committed_token_ids[-4:]
    assert len(paused.page_hashes) == 1


def test_aligned_boundary_has_no_tail():
    eng = FakeEngine()
    coord = LivePreemptionCoordinatorV3()
    act = fresh_stream(eng, "s", "t1")
    run_decode(eng, act, 6)  # total = 8 == page size
    paused = coord.suspend_active_decode(eng, act, now=1.0)
    assert paused.tail_snapshot is None
    assert paused.boundary_snapshot.boundary_tokens == 8


def test_resume_restores_boundary_and_tail():
    eng = FakeEngine()
    coord = LivePreemptionCoordinatorV3()
    act = fresh_stream(eng, "s", "t1")
    run_decode(eng, act, 10)
    coord.suspend_active_decode(eng, act, now=1.0)
    assert eng.boundary_restores == []
    eng.boundary_restores.clear()
    act2 = coord.pop_and_resume_next(eng, now=1.1)
    assert eng.boundary_restores[0][1] == 12
    assert len(eng.tail_restores) == 1


def test_resumed_tool_call_has_the_same_retention_deadline_as_uninterrupted():
    from torad_tpu.engine.sessions.affinity import AgentThinkTimePredictorV3

    tokenizer = SimpleNamespace(get_vocab=lambda: {CONTENT_TOOL_JSON: 102}, decode=lambda _: "Bash")

    def finish(preempt):
        engine = FakeEngine()
        act = fresh_stream(engine, "tool", "tenant")
        session = engine.sessions[act.session_id]
        session.prompt_token_count = len(session.token_ids)
        session.token_ids.extend([301, 102])
        engine.ensure_pages(session, len(session.token_ids))
        if preempt:
            coord = LivePreemptionCoordinatorV3()
            coord.suspend_active_decode(engine, act, now=1.0)
            coord.pop_and_resume_next(engine, now=1.1)
        predictor = AgentThinkTimePredictorV3(clock=lambda: 100.0)
        return predictor.observe_session_close(engine.sessions["tool"], tokenizer, page_hashes=())

    reason, deadline = finish(False)
    assert reason == "tool_calls" and deadline > 100.0
    assert finish(True) == (reason, deadline)


def test_tool_call_stream_survives_preemption():
    def run(preempt: bool):
        eng = FakeEngine()
        coord = LivePreemptionCoordinatorV3()
        act = fresh_stream(eng, "s", "t1")
        TOK_TEXT, TOK_TOOL, TOK_END = 101, 102, 103
        seq = [TOK_TEXT, 301, TOK_END, TOK_TOOL, 302, TOK_END]
        for tok in seq:
            sess = eng.sessions[act.session_id]
            sess.token_ids.append(tok)
            eng.ensure_pages(sess, len(sess.token_ids))
            emit_token(act, tok)
            if preempt and tok == TOK_TOOL:
                coord.suspend_active_decode(eng, act, now=5.0)
                act = coord.pop_and_resume_next(eng, now=5.1)
        return drain(act.req.out_queue), act.parser.all_tool_calls

    def _strip_ids(msgs):
        out = []
        for m in msgs:
            m2 = dict(m)
            m2["tool_calls"] = [{k: v for k, v in tc.items() if k != "id"} for tc in m.get("tool_calls", [])]
            m2["tool_call_deltas"] = [{k: v for k, v in td.items() if k != "id"} for td in m.get("tool_call_deltas", [])]
            out.append(m2)
        return out

    ref_msgs, ref_tools = run(False)
    got_msgs, got_tools = run(True)
    ref_norm = [{k: v for k, v in tc.items() if k != "id"} for tc in ref_tools]
    got_norm = [{k: v for k, v in tc.items() if k != "id"} for tc in got_tools]
    assert got_norm == ref_norm
    assert _strip_ids(got_msgs) == _strip_ids(ref_msgs)
    assert got_tools and got_tools[0]["function"]["name"] == "get_weather"


# ---------------------------------------------------------------------------
# Anti-thrash guards
# ---------------------------------------------------------------------------


def test_cooldown_blocks_rapid_preemption():
    eng = FakeEngine()
    coord = LivePreemptionCoordinatorV3(min_preempt_interval_s=0.5)
    act = fresh_stream(eng, "s", "bulk")
    run_decode(eng, act, 6)
    vtc = make_vtc()
    charge(vtc, "bulk", decode=1000)  # high V
    coord.suspend_active_decode(eng, act, now=100.0)
    inv = make_req("interactive", req_id="new")
    act2 = fresh_stream(eng, "s2", "bulk")
    run_decode(eng, act2, 6)
    victim = coord.select_preemption_victim(inv, [act2], vtc, now=100.2)
    assert victim is None
    assert coord.stats()["skipped_cooldown"] == 1
    victim = coord.select_preemption_victim(inv, [act2], vtc, now=100.6)
    assert victim is not None
    assert victim.session_id == "s2"


def test_v_advantage_margin_enforced():
    coord = LivePreemptionCoordinatorV3()
    eng = FakeEngine()
    act = fresh_stream(eng, "s", "bulk")
    run_decode(eng, act, 6)
    inv = make_req("interactive", req_id="new")
    vtc = make_vtc()
    charge(vtc, "bulk", decode=100)  # V = 300 >= 0 + 256 margin
    assert coord.select_preemption_victim(inv, [act], vtc) is not None
    charge(vtc, "interactive", decode=50)  # incoming V = 150 -> 300 - 150 < 256
    assert coord.select_preemption_victim(inv, [act], vtc) is None
    assert coord.stats()["skipped_margin"] == 1


def test_background_tenant_bypasses_margin():
    coord = LivePreemptionCoordinatorV3(background_tenants=("batch",))
    eng = FakeEngine()
    act = fresh_stream(eng, "s", "batch")
    run_decode(eng, act, 6)
    inv = make_req("interactive", req_id="new")
    vtc = make_vtc()  # batch V = 0, would not pass margin
    victim = coord.select_preemption_victim(inv, [act], vtc)
    assert victim is not None and victim.tenant_id == "batch"


def test_max_preempts_per_request():
    coord = LivePreemptionCoordinatorV3(max_preempts_per_request=1, min_preempt_interval_s=0.0)
    eng = FakeEngine()
    act = fresh_stream(eng, "s", "bulk")
    run_decode(eng, act, 6)
    vtc = make_vtc()
    charge(vtc, "bulk", decode=1000)
    inv = make_req("interactive", req_id="new")
    coord.suspend_active_decode(eng, act, now=1.0)
    act = coord.pop_and_resume_next(eng, vtc=vtc, now=1.1)
    assert act.preempt_count == 1
    victim = coord.select_preemption_victim(inv, [act], vtc, now=2.0)
    assert victim is None


def test_min_decode_tokens_before_preempt():
    coord = LivePreemptionCoordinatorV3()
    eng = FakeEngine()
    act = fresh_stream(eng, "s", "bulk")
    run_decode(eng, act, 2)  # only 2 < 4
    vtc = make_vtc()
    charge(vtc, "bulk", decode=1000)
    inv = make_req("interactive", req_id="new")
    assert coord.select_preemption_victim(inv, [act], vtc) is None


def test_finished_and_cancelled_streams_not_candidates():
    coord = LivePreemptionCoordinatorV3()
    eng = FakeEngine()
    a = fresh_stream(eng, "a", "bulk")
    run_decode(eng, a, 6)
    a.finished = True
    b = fresh_stream(eng, "b", "bulk")
    run_decode(eng, b, 6)
    b.req.cancelled.set()
    vtc = make_vtc()
    charge(vtc, "bulk", decode=1000)
    inv = make_req("interactive", req_id="new")
    assert coord.select_preemption_victim(inv, [a, b], vtc) is None


def test_max_paused_sessions():
    coord = LivePreemptionCoordinatorV3(max_paused_sessions=1, min_preempt_interval_s=0.0)
    eng = FakeEngine()
    a1 = fresh_stream(eng, "s1", "t")
    run_decode(eng, a1, 6)
    a2 = fresh_stream(eng, "s2", "t")
    run_decode(eng, a2, 6)
    coord.suspend_active_decode(eng, a1, now=1.0)
    try:
        coord.suspend_active_decode(eng, a2, now=1.1)
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass


# ---------------------------------------------------------------------------
# Tiered KV + prefix cache integration
# ---------------------------------------------------------------------------


def test_tiered_swap_out_and_in():
    eng = FakeEngine()
    coord = LivePreemptionCoordinatorV3(min_preempt_interval_s=0.0)
    act = fresh_stream(eng, "s", "t1")
    run_decode(eng, act, 10)  # total 12 -> 1 full page
    paused = coord.suspend_active_decode(eng, act, now=1.0)
    assert paused.swap_record is not None
    assert eng.tiered_kv.stats()["swaps_outstanding"] == 1
    assert eng.tiered_kv.stats()["host_bytes_used"] > 0
    act2 = coord.pop_and_resume_next(eng, now=1.1)
    assert eng.tiered_kv.stats()["swaps_outstanding"] == 0
    sess = eng.sessions[act2.session_id]
    assert len(sess.page_table) >= 2  # full page + tail page


def test_a_new_request_reusing_a_session_id_inherits_no_preemption_count():
    engine = FakeEngine()
    coord = LivePreemptionCoordinatorV3(max_preempts_per_request=1, min_preempt_interval_s=0.0)
    vtc = make_vtc()
    charge(vtc, "bulk", decode=1000)
    first = fresh_stream(engine, "reusable", "bulk")
    run_decode(engine, first, 6)
    coord.suspend_active_decode(engine, first)
    resumed = coord.pop_and_resume_next(engine)
    assert resumed.preempt_count == 1
    engine.close_session(resumed.session_id)

    second = fresh_stream(engine, "reusable", "bulk")
    run_decode(engine, second, 6)
    assert coord.select_preemption_victim(make_req("interactive"), [second], vtc).session_id == second.session_id


def test_pruning_cancelled_paused_requests_releases_their_swap_and_capacity():
    engine = FakeEngine()
    coord = LivePreemptionCoordinatorV3(max_paused_sessions=2)
    acts = [fresh_stream(engine, sid, "bulk") for sid in ("cancelled", "ready")]
    for act in acts:
        run_decode(engine, act, 10)
        coord.suspend_active_decode(engine, act)
    acts[0].req.cancelled.set()
    assert coord.prune_cancelled(engine) == 1
    assert [item.session_id for item in coord.paused_sessions] == ["ready"]
    assert engine.tiered_kv.stats()["swaps_outstanding"] == 1
    assert coord.prune_cancelled(engine) == 0
    assert coord.pop_and_resume_next(engine).session_id == "ready"
    assert engine.tiered_kv.stats()["swaps_outstanding"] == 0


def test_preemption_does_not_repeat_a_failed_close_as_a_committed_turn():
    class FailedClose(FakeEngine):
        def close_session(self, session_id, *, commit_turn=True):
            super().close_session(session_id, commit_turn=commit_turn)
            if not commit_turn:
                raise TypeError("engine failed after releasing the slot")

    engine = FailedClose()
    coord = LivePreemptionCoordinatorV3()
    act = fresh_stream(engine, "failed", "bulk")
    run_decode(engine, act, 10)
    with pytest.raises(TypeError, match="after releasing"):
        coord.suspend_active_decode(engine, act)
    assert engine.closed == [("failed", False)]
    assert not coord.paused_sessions
    assert engine.tiered_kv.stats()["swaps_outstanding"] == 0


@pytest.mark.parametrize("use_cache", [False, True])
def test_failed_restore_never_exposes_a_partial_session_to_other_engine_users(use_cache):
    from contextlib import contextmanager

    engine = FakeEngine(max_slots=1, use_cache=use_cache)
    coord = LivePreemptionCoordinatorV3()
    act = fresh_stream(engine, "retry", "bulk")
    run_decode(engine, act, 10)
    coord.suspend_active_decode(engine, act)
    visible = []

    @contextmanager
    def transaction():
        try:
            yield
        finally:
            visible.extend(engine.sessions)

    def fail_boundary(slot, snapshot):
        raise OSError("boundary transfer failed")

    engine.session_transaction = transaction
    restore = engine.restore_slot_boundary
    engine.restore_slot_boundary = fail_boundary
    with pytest.raises(OSError, match="boundary transfer"):
        coord.pop_and_resume_next(engine)
    assert not visible and not engine.sessions
    assert engine.tiered_kv.stats()["swaps_outstanding"] == 1
    engine.restore_slot_boundary = restore
    assert coord.pop_and_resume_next(engine) is act
    assert engine.tiered_kv.stats()["swaps_outstanding"] == 0


def test_resume_with_missing_swap_terminates_stream_without_leaking_a_slot():
    engine = FakeEngine(max_slots=1)
    coord = LivePreemptionCoordinatorV3()
    act = fresh_stream(engine, "stale", "bulk")
    run_decode(engine, act, 10)
    paused = coord.suspend_active_decode(engine, act)
    drain(act.req.out_queue)
    engine.tiered_kv.swap_in_session(paused.session_id)
    assert engine.tiered_kv.stats()["swaps_outstanding"] == 0

    with pytest.raises(RuntimeError, match="swap"):
        coord.pop_and_resume_next(engine)
    assert not coord.paused_sessions and not engine.sessions
    assert engine.tiered_kv.stats()["swaps_outstanding"] == 0
    messages = drain(act.req.out_queue)
    assert len(messages) == 2 and "error" in messages[0] and messages[1] is None
    assert engine.open_session("replacement").session_id == "replacement"


def test_resume_order_lowest_v_first():
    eng = FakeEngine()
    coord = LivePreemptionCoordinatorV3(min_preempt_interval_s=0.0)
    vtc = make_vtc()
    charge(vtc, "tenant-a", decode=1000)  # V=3000
    charge(vtc, "tenant-b", decode=10)    # V=30
    a = fresh_stream(eng, "a", "tenant-a")
    run_decode(eng, a, 6)
    b = fresh_stream(eng, "b", "tenant-b")
    run_decode(eng, b, 6)
    coord.suspend_active_decode(eng, a, now=1.0)
    coord.suspend_active_decode(eng, b, now=1.1)
    first = coord.pop_and_resume_next(eng, vtc=vtc)
    assert first.req.tenant_id == "tenant-b"
    second = coord.pop_and_resume_next(eng, vtc=vtc)
    assert second.req.tenant_id == "tenant-a"


def test_resume_tie_break_oldest_paused_first():
    eng = FakeEngine()
    coord = LivePreemptionCoordinatorV3(min_preempt_interval_s=0.0)
    vtc = make_vtc()
    a = fresh_stream(eng, "a", "tenant")
    run_decode(eng, a, 6)
    b = fresh_stream(eng, "b", "tenant")
    run_decode(eng, b, 6)
    coord.suspend_active_decode(eng, a, now=1.0)
    coord.suspend_active_decode(eng, b, now=2.0)
    first = coord.pop_and_resume_next(eng, vtc=vtc)
    assert first.session_id == "a"


def test_prefix_cache_fallback_path():
    eng = FakeEngine(use_tiered=False, use_cache=True)
    coord = LivePreemptionCoordinatorV3(min_preempt_interval_s=0.0)
    act = fresh_stream(eng, "s", "t1")
    run_decode(eng, act, 10)
    paused = coord.suspend_active_decode(eng, act, now=1.0)
    assert paused.swap_record is None  # no tiered manager
    assert paused.page_hashes  # pages registered in cache
    act2 = coord.pop_and_resume_next(eng, now=1.1)
    assert act2.tpu_emitted_tokens == 10


def test_stats_counters():
    eng = FakeEngine()
    coord = LivePreemptionCoordinatorV3(min_preempt_interval_s=0.0)
    act = fresh_stream(eng, "s", "t1")
    run_decode(eng, act, 6)
    coord.suspend_active_decode(eng, act, now=1.0)
    s = coord.stats()
    assert s["preemptions_total"] == 1
    assert s["currently_paused"] == 1
    assert s["resumes_total"] == 0
    coord.pop_and_resume_next(eng, now=1.1)
    s = coord.stats()
    assert s["currently_paused"] == 0
    assert s["resumes_total"] == 1


def test_can_resume_next():
    eng = FakeEngine(max_slots=1)
    coord = LivePreemptionCoordinatorV3()
    assert coord.can_resume_next(eng, active_count=0) is False
    act = fresh_stream(eng, "s", "t1")
    run_decode(eng, act, 6)
    coord.suspend_active_decode(eng, act, now=1.0)
    assert coord.can_resume_next(eng, active_count=0) is True
    assert coord.can_resume_next(eng, active_count=1) is False


def test_vtc_active_count_released_and_restored():
    eng = FakeEngine()
    coord = LivePreemptionCoordinatorV3(min_preempt_interval_s=0.0)
    vtc = make_vtc()
    vtc._active["t1"] = 1
    act = fresh_stream(eng, "s", "t1")
    run_decode(eng, act, 6)
    coord.suspend_active_decode(eng, act, vtc=vtc, now=1.0)
    assert vtc._active.get("t1", 0) == 0
    coord.pop_and_resume_next(eng, vtc=vtc, now=1.1)
    assert vtc._active.get("t1") == 1
