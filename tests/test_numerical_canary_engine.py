"""CPU regressions for the live engine's numerical canary and abort paths."""

import math
from threading import RLock
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from torad_tpu.cache.prefix.turns import TurnAwarePrefixCacheV3
from torad_tpu.engine import executor as runtime
from torad_tpu.kernels.attention.common import NEG_INF
from torad_tpu.models.inkling2_small import decode as decode_mod, forward as forward_mod, sampling as sampling_mod


@pytest.fixture
def engine():
    """Keep the real allocator, dispatch, and commit logic without model weights."""
    engine = runtime.LiveTPUv3Engine.__new__(runtime.LiveTPUv3Engine)
    engine._exec_lock = RLock()
    engine._numerical_canary_nan_hook = None
    engine._numerical_canary_probe_sid = None
    engine.live_nan_events = 0
    engine.max_slots = 4
    engine.max_context = 4096
    engine.max_pages_per_seq = 4
    engine.sessions = {}
    engine.peak_resident = 0
    engine.weights = SimpleNamespace(unpadded_vocab_size=8)
    engine._free_slots = [4, 3, 2, 1]
    engine._free_pages = [4, 3, 2, 1]
    engine._async_turn_parker = None
    engine._reset_slot_fn = lambda state, slot: state
    engine._reset_gkv_near_slot_fn = None
    engine._reset_dkv_slot_fn = None
    engine._reset_quest_page_fn = None
    engine.enable_turn_parking = False
    engine.prefix_cache = None
    engine.repo_span_corpus = object()
    engine.dspark_ctx_len = 0
    engine.dspark_weights = engine.dkv = None
    engine._w_common = ()
    engine.gkv = engine.slots = object()
    engine._prefill_compiled = {}
    engine._compiler = runtime.CompileCoordinator()
    engine._put_replicated = lambda *metadata: metadata
    engine.total_prefill_tokens = engine.total_decode_tokens = 0
    return engine


def _forward_outputs(batch, *, bad_row=None):
    greedy = np.full((batch, 1), 2, dtype=np.int32)
    vals = np.broadcast_to([[[3.0, 1.0]]], (batch, 1, 2)).copy()
    if bad_row is not None:
        vals[bad_row, 0, 1] = np.nan
    ids = np.broadcast_to([[[2, 4]]], vals.shape)
    return greedy, vals, ids, None


@pytest.mark.parametrize("fail", [False, True])
def test_probe_reuses_smallest_warmed_bucket_and_reclaims_slot_and_pages(engine, fail):
    def unexpected(*args, **kwargs):
        pytest.fail("the isolated probe touched user cache state")

    engine.dkv = object()
    engine._reset_dkv_slot_fn = unexpected
    engine.prefix_cache = TurnAwarePrefixCacheV3(page_size=runtime.BLOCKSPEC_PAGE_SIZE)
    engine.prefix_cache.drain_reclaimed_pages = unexpected
    engine.prefix_cache.evict_pages = unexpected
    def warmed(gkv, slots, tokens, positions, slot_ids, valid, table, seq, phys, offs, mask, count):
        assert tokens.shape == (1, 256)
        assert list(tokens[0, mask[0]]) == [1, 3, 5]
        assert list(positions[0, mask[0]]) == [0, 1, 2]
        assert list(phys[0, mask[0]]) == [table[0, 0]] * 3
        assert list(seq) == [3] and list(count) == [3]
        assert slot_ids[0] in {row.slot_id for row in engine.sessions.values()}
        if fail:
            raise RuntimeError("forward failed")
        return gkv, slots, *_forward_outputs(1)

    engine._prefill_compiled[(True, 1, 256, 4, "last", True)] = warmed
    engine._prefill_compiled[(True, 1, 512, 4, "last", True)] = lambda *a: pytest.fail("larger bucket")
    before = (set(engine._free_slots), set(engine._free_pages), engine.peak_resident)
    if fail:
        with pytest.raises(RuntimeError, match="forward failed"):
            engine.run_numerical_canary_probe([1, 3, 5])
    else:
        ids, logprobs, bad, norm = engine.run_numerical_canary_probe([1, 3, 5])
        assert ids == (2, 4) and not bad
        assert logprobs == pytest.approx((-math.log1p(math.exp(-2)), -2 - math.log1p(math.exp(-2))))
        assert norm == pytest.approx(math.sqrt(10))
    assert not engine.sessions and engine.total_prefill_tokens == 0
    assert (set(engine._free_slots), set(engine._free_pages), engine.peak_resident) == before


def test_probe_pins_boot_chunk_bucket_after_smaller_background_bucket_compiles(engine):
    seen_q = []

    def make_exec(q):
        def _exec(gkv, slots, tokens, *rest):
            seen_q.append(tokens.shape[1])
            return gkv, slots, *_forward_outputs(1)
        return _exec

    engine._prefill_compiled[(True, 1, 256, 4, "last", True)] = make_exec(256)
    assert engine.run_numerical_canary_probe([1] * 43)[0] == (2, 4)
    # Background warmup later compiles Q=64; periodic probe MUST stay pinned on Q=256.
    engine._prefill_compiled[(True, 1, 64, 4, "last", True)] = make_exec(64)
    assert engine.run_numerical_canary_probe([1] * 43)[0] == (2, 4)
    assert seen_q == [256, 256]


def test_probe_runs_uncached_chunks_and_uses_only_final_logits(engine, monkeypatch):
    calls = []

    def forward(**kw):
        calls.append((kw["tok_ids"].shape[1], int(kw["n_valid_tokens"][0]), kw["logits_mode"]))
        if kw["logits_mode"] == "none":
            return None, None, None, None, None
        return *_forward_outputs(1), None

    engine.max_context = 8192
    engine.max_pages_per_seq = 8
    engine._free_pages = list(range(8, 0, -1))
    monkeypatch.setattr(engine, "_run_forward_raw", forward)
    assert engine.run_numerical_canary_probe([1] * 4099)[0] == (2, 4)
    # Every chunk runs the one prefill program per width; only the final logits are used.
    assert calls == [(4096, 4096, "last"), (16, 3, "last")]
    assert len(engine._free_pages) == 8


def test_idle_probe_skips_active_session(engine):
    live = engine.open_session("live")
    assert engine.run_numerical_canary_probe([1], skip_if_busy=True) is None
    assert engine.sessions == {"live": live}


@pytest.mark.parametrize("prompt", [[], [1] * 4097])
def test_probe_rejects_invalid_lengths_before_reserving_resources(engine, prompt):
    with pytest.raises(ValueError):
        engine.run_numerical_canary_probe(prompt)
    assert len(engine._free_slots) == len(engine._free_pages) == 4
    assert not engine.sessions


def test_metrics_break_ties_by_token_and_normalize_over_all_unique_candidates():
    metrics = runtime.LiveTPUv3Engine._extract_canary_probe_metrics
    vals = np.asarray([4.0, 3.0, 4.0, 1.0, NEG_INF, 100.0, 2.0])
    ids = np.asarray([5, 2, 1, 2, 0, 8, -1])
    top_ids, logprobs, bad, norm = metrics(vals, ids, 5, unpadded_vocab_size=8, top_k=2)
    assert top_ids == (1, 5) and not bad
    assert logprobs == pytest.approx((-math.log(2 + math.exp(-1)),) * 2)
    assert norm == pytest.approx(math.sqrt(41))


@pytest.mark.parametrize(("vals", "greedy"), [
    ([1.0, np.nan], 1), ([1.0, np.inf], 1), ([1.0, -np.inf], 1),
    ([NEG_INF] * 2, 1), ([1.0, 2.0], -1), ([1.0, 2.0], 8),
])
def test_metrics_never_filter_away_corruption(vals, greedy):
    ids, logprobs, bad, norm = runtime.LiveTPUv3Engine._extract_canary_probe_metrics(
        np.asarray(vals), np.asarray([1, 2]), greedy, unpadded_vocab_size=8,
    )
    assert ids == logprobs == () and bad and math.isnan(norm)


@pytest.mark.parametrize("batched", [False, True])
def test_live_prefill_trips_hook_without_sampling_corrupt_logits(engine, monkeypatch, batched):
    events = []
    engine.set_numerical_canary_hook(lambda **event: events.append(event))
    for sid in ("bad", "good") if batched else ("bad",):
        sess = engine.open_session(sid)
        sess.prefill_tokens = [3, 4]
        engine.ensure_pages(sess, 2)

    def bad_forward(**kw):
        return *_forward_outputs(len(kw["valid_batch"]), bad_row=0), None

    monkeypatch.setattr(engine, "_run_forward_raw", bad_forward)
    monkeypatch.setattr(engine, "_sample_from_topk", lambda *a, **kw: pytest.fail("sampled corrupt logits"))
    with pytest.raises(RuntimeError, match="non-finite"):
        if batched:
            engine.prefill_batched_chunks(["bad", "good"])
        else:
            engine.prefill_one_chunk("bad", temperature=0.0, top_p=1.0)
    assert not engine.sessions["bad"].token_ids
    assert engine.live_nan_events == 1
    assert len(events) == 1 and events[0]["session_id"] == "bad" and "prefill" in events[0]["source"]


@pytest.mark.parametrize(("method", "emitted"), [
    ("commit_plain_materialized", (-1,)),
    ("commit_dspark_materialized", (4, -1, 3)),
    ("commit_dspark_materialized", (4, 8)),
])
def test_live_decode_aborts_before_committing_tokens_even_when_hook_raises(engine, method, emitted):
    sess = engine.open_session("live")
    sess.token_ids = [3]
    events = []

    def hook(**event):
        events.append(event)
        raise LookupError("reporter failed")

    engine.set_numerical_canary_hook(hook)
    with pytest.raises(RuntimeError, match="invalid token"):
        getattr(engine, method)(["live"], [2], [emitted])
    assert sess.token_ids == [3] and engine.total_decode_tokens == 0
    assert engine.live_nan_events == 1
    assert len(events) == 1 and events[0]["session_id"] == "live"


def test_full_vocab_sampler_flags_corruption_on_non_winning_shard():
    # vmap binds a two-shard axis on CPU and exercises the real packed gather.
    def sample(values):
        rank = jax.lax.axis_index("tp")
        return sampling_mod._sharded_zero_z_gumbel_argmax(
            values, jnp.ones(3), jnp.asarray([False, True, False]), None, rank, 3,
            gumbel_noise=jnp.zeros_like(values),
        )[0]

    values = jnp.asarray([
        [[4, 3, 2], [4, 3, 2], [4, 3, 2]],
        [[1, np.nan, NEG_INF], [1, -np.inf, NEG_INF], [1, 0, NEG_INF]],
    ], dtype=jnp.float32)
    out = jax.jit(jax.vmap(sample, axis_name="tp"))(values)
    np.testing.assert_array_equal(out, [[-1, -1, 0], [-1, -1, 0]])


@pytest.mark.parametrize("mode", ["candidates", "full_vocab"])
def test_target_forward_preserves_pre_softcap_nan_and_inf(monkeypatch, mode):
    # Supply projected logits directly, replacing the model layers and their KV writes.
    # Leave softcapping, shard ranking, and the packed collectives real.
    def layers(fn, carry, blocks, *, unroll):
        def z(*shape):
            return jnp.zeros(shape)

        kv = z(2, 5, 4, 2, 1, runtime.HEAD_DIM)
        scale = z(2, 5, 4, 2, 1)
        conv = z(2, 5, 4, 3, 256)
        post = z(2, 5, 4, 3, 1)
        swa = (kv, kv, scale, scale, conv, conv, post, post, None)
        return carry, (swa, *(None,) * 9, conv[:, 0], conv[:, 0], post[:, 0], post[:, 0], None)

    monkeypatch.setattr(forward_mod, "choose_v3_scan_unroll", lambda *a: SimpleNamespace(outer_unroll=1))
    monkeypatch.setattr(jax.lax, "scan", layers)
    monkeypatch.setattr(forward_mod, "_w8a8_dense_linear_f32", lambda h, projection, scale: projection)
    monkeypatch.setattr(forward_mod, "attn_res_mix_norm_v3", lambda blocks, n, cur, *a, **k: cur)
    def write_global(k, v, ks, vs, k_delta, v_delta, pages, offsets, mask, **kw):
        return mask, v, ks, vs

    monkeypatch.setattr(forward_mod, "update_global_kv_pages_v3", write_global)
    dummy = jnp.zeros((1,), dtype=jnp.float32)
    gkv = runtime.GlobalKVPoolV3(dummy, dummy, dummy, dummy)
    swa_kv = jnp.zeros((12, 1, 2, 1, runtime.HEAD_DIM), dtype=jnp.float32)
    swa_sc = jnp.zeros((12, 1, 2, 1), dtype=jnp.float32)
    conv = jnp.zeros((12, 1, 3, 1))
    slots = runtime.SessionSlotStatesV3(swa_kv, swa_kv, swa_sc, swa_sc, jnp.zeros((1, 1)), conv, conv, conv, conv)
    swa_w = SimpleNamespace(
        w_qkvgr_i8=dummy, rel_bias=dummy, k_conv=dummy, v_conv=dummy,
        attn_post_conv=dummy, ffn_post_conv=dummy,
    )
    rows = jnp.zeros((4,), dtype=jnp.int32)
    enabled = jnp.ones((4,), dtype=jnp.bool_)

    def forward(projection):
        result = forward_mod._target_forward_core(
            jnp.zeros((3, runtime.HIDDEN_SIZE), jnp.bfloat16), jnp.ones((runtime.HIDDEN_SIZE,)),
            None, None, projection, None, swa_w, None, None, gkv, slots,
            rows[:, None], rows[:, None], rows, enabled, rows[:, None], rows + 1,
            rows[:, None], rows[:, None],
            num_blocks=2, num_layers=12, v_loc=3, group_size=96, log_scale_floor=128000,
            log_scale_alpha=0.1, situ_beta=1.0, situ_linear_beta=1.0, qk_clip=1.0,
            rel_clip_thr=1.0, route_scale=1.0, final_logit_softcapping=30.0,
            unpadded_vocab_size=5, moe_max_tiles=1, is_prefill=True,
            compute_greedy=mode != "full_vocab", compute_topk=mode != "full_vocab",
            return_logits_loc=mode == "full_vocab", compute_taps=False,
            update_conv_slots=False, update_swa_slots=False,
        )
        if mode == "candidates":
            return result[2][:, 0], jnp.any(~jnp.isfinite(result[3][:, 0]), axis=-1), result[0].k_pages[:, 0]
        logits = result[-1][:, 0]
        sampled, _ = sampling_mod._sharded_zero_z_gumbel_argmax(
            logits, jnp.ones(4), enabled, None, jax.lax.axis_index("tp"), 3,
            gumbel_noise=jnp.zeros_like(logits),
        )
        return sampled, sampled < 0, result[0].k_pages[:, 0]

    projection = jnp.asarray([
        [[4, 3, 2]] * 4,
        [[1, np.inf, 9], [1, -np.inf, 9], [1, np.nan, 9], [1, 0, np.nan]],
    ], dtype=jnp.float32)[:, :, None, :]
    ids, bad, writes = jax.jit(jax.vmap(forward, axis_name="tp"))(projection)
    np.testing.assert_array_equal(ids, [[-1, -1, -1, 0]] * 2)
    np.testing.assert_array_equal(bad, [[True, True, True, False]] * 2)
    if mode == "candidates":
        np.testing.assert_array_equal(writes, [[False, False, False, True]] * 2)


def test_top_p_sampler_flags_corruption_even_in_greedy_rows():
    out = jax.jit(sampling_mod._sample_from_gathered_topk_on_device)(
        jnp.asarray([[4, np.nan], [4, np.inf], [4, 2], [4, NEG_INF]]),
        jnp.asarray([[3, 4]] * 4), jnp.asarray([3, 3, -1, 3]),
        jnp.asarray([0.0, 1.0, 1.0, 1.0]), jnp.asarray([0.1] * 4), jax.random.key(0),
    )
    np.testing.assert_array_equal(out, [-1, -1, -1, 3])


@pytest.mark.parametrize("dspark", [False, True])
def test_corrupt_decode_row_cannot_chain_or_commit_speculative_state(monkeypatch, dspark):
    """Run the real compiled step around a tiny synthetic target and draft."""
    slots = runtime.SessionSlotStatesV3(*(jnp.zeros((1, 3, 2), jnp.int32) for _ in range(9)))
    q_len = 2 if dspark else 1

    def target(*args, **kw):
        gkv, slots = args[9:11]
        greedy = jnp.asarray([[3, -1], [3, 4], [-1, -1]], jnp.int32)[:, :q_len]
        if not dspark:
            greedy = greedy.at[0, 0].set(-1)
        delta = (None,) * 4
        return gkv, slots, greedy, None, None, None, None, None, None, None, delta, None

    monkeypatch.setattr(decode_mod, "_target_forward_core", target)

    def commit(dw, dkv, taps, qpos, slot_ids, accepted, *extra, **kw):
        return dkv.at[slot_ids, :accepted.shape[1]].set(accepted)

    monkeypatch.setattr(decode_mod, "_dspark_commit_core", commit)
    mesh = jax.sharding.Mesh(np.asarray(jax.local_devices(backend="cpu")[:1]), ("tp",))
    common = dict(
        num_layers=6, group_size=96, log_scale_floor=128000, log_scale_alpha=0.1,
        situ_beta=1.0, situ_linear_beta=1.0, qk_clip=1.0, rel_clip_thr=1.0, route_scale=1.0,
        final_logit_softcapping=30.0, unpadded_vocab_size=8, moe_max_tiles=1,
    )
    if dspark:
        monkeypatch.setattr(decode_mod, "_dspark_draft7_core", lambda *a, **kw: (
            jnp.full((3, 1), 3, jnp.int32), None, None, None, None,
        ))

        def update_swa(k, v, ks, vs, *a, swa_ring_pos):
            slot_ids, positions, accepted = a[-3:]
            return k.at[slot_ids].set(accepted), v, ks, vs, swa_ring_pos

        monkeypatch.setattr(decode_mod, "update_swa_ring_v3", update_swa)
        monkeypatch.setattr(decode_mod, "select_accepted_conv_window_v3", lambda state, _, ids, n, valid:
                            state.at[ids, 0].set(jnp.where(valid, n, state[ids, 0])))
        step = decode_mod._make_fused_dspark_step_fn(
            mesh, **common, draft_depth=1, dspark_rope_freq_base=1e6,
            dspark_final_logit_softcapping=30.0, dspark_unpadded_vocab_size=8,
        )
    else:
        step = decode_mod._make_plain_decode_step_fn(mesh, **common, has_dspark=True)

    weights = (jnp.zeros((1, 1)),) * 9
    from torad_tpu.models.inkling2_small.metadata import PLAIN_META_HDR, dspark_meta_layout

    hdr = dspark_meta_layout(q_len)[1] if dspark else PLAIN_META_HDR
    meta = np.zeros((3, hdr + 1), np.int32)
    meta[:, 2] = [0, 1, 2]
    meta[:, 3] = [1, 1, 0]
    gkv = jnp.zeros((1, 1), jnp.int32)
    draft_weights = jnp.zeros((1, 1), jnp.int32)
    dkv = jnp.zeros((1, 3, 2), jnp.int32)
    result = step(*weights, gkv, slots, draft_weights, dkv, jnp.asarray(meta))
    np.testing.assert_array_equal(np.asarray(result[-1])[:, 3], [0, 1, 0])
    if dspark:
        _, slots_out, dkv_out, emitted, accepts, _ = result
        np.testing.assert_array_equal(emitted, [[-1, -1], [3, 4], [0, 0]])
        np.testing.assert_array_equal(accepts, [1, 2, 1])
        np.testing.assert_array_equal(slots_out.swa_k_ring[0], [[0, 0], [1, 1], [0, 0]])
        np.testing.assert_array_equal(slots_out.conv_k[0, :, 0], [0, 2, 0])
        np.testing.assert_array_equal(dkv_out[0], [[0, 0], [1, 1], [0, 0]])
    else:
        _, _, dkv_out, emitted, _ = result
        np.testing.assert_array_equal(emitted, [-1, 3, 0])
        np.testing.assert_array_equal(dkv_out[0], [[0, 0], [1, 0], [0, 0]])


@pytest.mark.parametrize("size", [1, 2])
def test_prefill_progress_tracks_only_committed_state(engine, monkeypatch, size):
    """An allocated drafter buffer alone doesn't mean the draft state was advanced."""
    engine.dkv = object()
    engine._dspark_commit_fn = None
    engine._dspark_arrs = None
    prompts = {"first": [3, 4], "second": [2, 5, 1]}
    ids = list(prompts)[:size]
    for sid in ids:
        engine.open_session(sid).prefill_tokens = prompts[sid].copy()
    calls = []

    def forward(**kw):
        calls.append(sum(kw["valid_batch"]))
        return *_forward_outputs(len(kw["valid_batch"])), None

    monkeypatch.setattr(engine, "_run_forward_raw", forward)
    results = engine.prefill_batched_chunks(ids)

    assert calls == [size]
    assert results == [(len(prompts[sid]), 2) for sid in ids]
    assert engine.total_prefill_tokens == sum(len(prompts[sid]) for sid in ids)
    for sid in ids:
        sess = engine.sessions[sid]
        assert sess.prefill_pos == len(prompts[sid])
        assert sess.dspark_pos == 0
        assert sess.token_ids == prompts[sid] and not sess.prefill_tokens
