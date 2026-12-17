"""End-to-end tests for Inkling 2 Mini fused 3-layer DSpark MTP, HTTP serving, prefix reuse, and virtual v5p-8 AOT."""

from __future__ import annotations

import functools
import json
import struct
from pathlib import Path

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from fastapi.testclient import TestClient
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from torad_tpu.models.inkling2_mini.dspark_mtp import (
    MiniDSparkKVCache,
    MiniDSparkWeights,
    load_mini_dspark_tp4,
    mini_dspark_kv_specs,
    mini_dspark_weight_specs,
    pack_mini_dspark_weights_tp4,
)
from torad_tpu.models.inkling2_mini.serving import (
    MINI_DEFAULT_MODEL_ID,
    MiniLiveTPUEngine,
    is_mini_model_source,
)
from torad_tpu.models.inkling2_mini.sharding import (
    mini_tp4_kv_specs,
    mini_tp4_weight_specs,
    pack_weights_tp4,
)
from torad_tpu.models.inkling2_mini.spec import (
    CONTROLLER_GATE_RANK,
    D_REL,
    EXPERTS_PER_CHIP,
    HEAD_DIM,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    MINI_GLOBAL_KV_DYN_COLS,
    MINI_GLOBAL_QRGS_COLS,
    MINI_LOCAL_QKVGRS_COLS,
    MTP_INTERMEDIATE_SIZE,
    MTP_MARKOV_RANK,
    MTP_NUM_LAYERS,
    MXFP8_W2_GROUPS_PAD8,
    MXFP8_W13_GROUPS,
    NUM_GLOBAL_VISITS,
    NUM_LOCAL_VISITS,
    NUM_MXFP8_LAYERS,
    NUM_NVFP4_LAYERS,
    NUM_PHYSICAL_LAYERS,
    NUM_VISITS,
    NVFP4_W2_GROUPS,
    NVFP4_W13_GROUPS,
    PAGE_SIZE,
    SLIDING_WINDOW_SIZE,
    VOCAB_SIZE,
    MiniControllerWeights,
    MiniGlobalAttentionWeights,
    MiniLocalAttentionWeights,
    MiniMXFP8Bank,
    MiniNVFP4Bank,
    MiniTP4KVCache,
    MiniTP4Weights,
)
from tests.inkling2_mini.test_tp4_engine import (
    _make_synthetic_48visit_checkpoint,
    _require_4_devices,
    _require_v5p8_topology,
)
from torad_tpu.models.inkling2_mini.tp4_engine import (
    MiniTP4Engine,
    _mini_tp4_dspark_step_body,
    _mini_tp4_prefill_body,
)
from torad_tpu.cli import parse_server_args
from torad_tpu.config.server import DEFAULT_MODEL_ID
from torad_tpu.scheduler.loop import AsyncLiveTPUv3Scheduler as LiveTPUv3Scheduler
from torad_tpu.api.app import build_v3_app


# ---------------------------------------------------------------------------
# Helpers: Official 54-Tensor `mtp.safetensors` Fixture & Synthetic Tokenizer
# ---------------------------------------------------------------------------
def _make_raw_mtp_tensors(seed: int = 707, *, vocab: int = 128) -> dict[str, np.ndarray]:
    """Generate all 54 tensors matching official `thinkingmachines/Inkling-2-Mini` `mtp.safetensors`."""
    rng = np.random.default_rng(seed)

    def bf(*shape, scale: float = 0.04) -> np.ndarray:
        return (rng.standard_normal(shape, dtype=np.float32) * scale).astype(ml_dtypes.bfloat16)

    tensors: dict[str, np.ndarray] = {
        "fuse_weight": bf(MTP_NUM_LAYERS + 1, 4, scale=0.3),
        "mask_embed": bf(HIDDEN_SIZE),
        "norm.weight": bf(HIDDEN_SIZE, scale=0.5),
        "markov_head.dflare_norm.weight": bf(HIDDEN_SIZE, scale=0.5),
        "markov_head.markov_w1.weight": bf(vocab, MTP_MARKOV_RANK),
        "markov_head.rnn_proj.weight": bf(3 * MTP_MARKOV_RANK, 2 * MTP_MARKOV_RANK + 2 * HIDDEN_SIZE),
        "markov_head.rnn_proj.bias": bf(3 * MTP_MARKOV_RANK, scale=0.05),
        "markov_head.hidden_out.weight": bf(HIDDEN_SIZE, MTP_MARKOV_RANK),
        "markov_head.hidden_out.bias": bf(HIDDEN_SIZE, scale=0.02),
    }
    for il in range(MTP_NUM_LAYERS):
        p = f"layers.{il}."
        tensors[p + "dflare_norm.weight"] = bf(HIDDEN_SIZE, scale=0.5)
        tensors[p + "input_layernorm.weight"] = bf(HIDDEN_SIZE, scale=0.5)
        tensors[p + "post_attention_layernorm.weight"] = bf(HIDDEN_SIZE, scale=0.5)
        tensors[p + "self_attn.q_norm.weight"] = bf(HEAD_DIM, scale=0.5)
        tensors[p + "self_attn.k_norm.weight"] = bf(HEAD_DIM, scale=0.5)
        tensors[p + "self_attn.k_norm_ctx.weight"] = bf(HEAD_DIM, scale=0.5)
        tensors[p + "self_attn.q_proj.weight"] = bf(3072, HIDDEN_SIZE)
        tensors[p + "self_attn.k_proj.weight"] = bf(1024, HIDDEN_SIZE)
        tensors[p + "self_attn.v_proj.weight"] = bf(1024, HIDDEN_SIZE)
        tensors[p + "self_attn.k_proj_ctx.weight"] = bf(1024, HIDDEN_SIZE)
        tensors[p + "self_attn.v_proj_ctx.weight"] = bf(1024, HIDDEN_SIZE)
        tensors[p + "self_attn.o_proj.weight"] = bf(HIDDEN_SIZE, 3072)
        tensors[p + "mlp.gate_proj.weight"] = bf(MTP_INTERMEDIATE_SIZE, HIDDEN_SIZE)
        tensors[p + "mlp.up_proj.weight"] = bf(MTP_INTERMEDIATE_SIZE, HIDDEN_SIZE)
        tensors[p + "mlp.down_proj.weight"] = bf(HIDDEN_SIZE, MTP_INTERMEDIATE_SIZE)
    assert len(tensors) == 54
    return tensors


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header: dict[str, dict[str, object]] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        if arr.dtype == ml_dtypes.bfloat16:
            dt_str = "BF16"
        elif arr.dtype == np.float32:
            dt_str = "F32"
        else:
            raise ValueError(f"Unsupported test dtype {arr.dtype}")
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dt_str,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for c in chunks:
            fh.write(c)


def _make_mini_test_tokenizer(vocab_size: int = 128) -> Tokenizer:
    vocab: dict[str, int] = {
        "<unk>": 0,
        "<|end_of_text|>": 1,
        "<|end_of_turn|>": 2,
        "<|end_sampling|>": 3,
        "<|im_start|>": 4,
        "<|im_end|>": 5,
        "<|start_of_turn|>": 6,
        "<|thinking|>": 7,
        "<|/thinking|>": 8,
    }
    words = [
        "hello", "world", "user", "assistant", "system", "code", "python", "return",
        "def", "fix", "test", "mini", "tpu", "dspark", "cache", "prefix",
    ]
    idx = len(vocab)
    for w in words:
        vocab[w] = idx
        idx += 1
    while idx < vocab_size:
        vocab[f"tok{idx}"] = idx
        idx += 1
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    return tok


@pytest.fixture(scope="module")
def shared_int8_bundle():
    """Shared 4-chip synthetic 48-visit + 3-layer DSpark engine (`int8` KV) to reuse compiled CPU graphs."""
    mesh = _require_4_devices()
    vocab = 128
    _, raw_w = _make_synthetic_48visit_checkpoint(seed=802, n_experts=8, vocab=vocab)
    weights = pack_weights_tp4(raw_w, mesh)
    raw_mtp = _make_raw_mtp_tensors(seed=803, vocab=vocab)
    dspark_w = pack_mini_dspark_weights_tp4(raw_mtp, raw_w["model.llm.unembed.weight"], mesh)
    engine = MiniTP4Engine(
        mesh,
        weights,
        dspark_weights=dspark_w,
        draft_depth=4,
        max_slots=8,
        num_phys_pages=24,
        max_pages_per_seq=4,
        kv_mode="int8",
        use_pallas=False,
    )
    return mesh, raw_w, weights, dspark_w, engine


# ---------------------------------------------------------------------------
# 1. Official 54-Tensor `mtp.safetensors` Loader & FP64 Head Folding
# ---------------------------------------------------------------------------
def test_mtp_safetensors_loader_and_fp64_folding(tmp_path: Path):
    mesh = _require_4_devices()
    vocab = 128
    raw_mtp = _make_raw_mtp_tensors(seed=701, vocab=vocab)
    mtp_path = tmp_path / "mtp.safetensors"
    _write_safetensors(mtp_path, raw_mtp)

    rng = np.random.default_rng(702)
    unembed = (rng.standard_normal((vocab, HIDDEN_SIZE), dtype=np.float32) * 0.05).astype(ml_dtypes.bfloat16)

    loaded = load_mini_dspark_tp4(mtp_path, unembed, mesh)
    assert loaded.qkv_proj.shape == (MTP_NUM_LAYERS, 4, HIDDEN_SIZE, 1280)
    assert loaded.kv_ctx_proj.shape == (MTP_NUM_LAYERS, 4, HIDDEN_SIZE, 512)
    assert loaded.gate_up_proj.shape == (MTP_NUM_LAYERS, 4, HIDDEN_SIZE, 4608)
    assert loaded.fold_weight.shape == (MTP_MARKOV_RANK, vocab)
    assert loaded.fold_bias.shape == (vocab,)
    assert loaded.fuse_alpha.shape == (4, 4)

    # Verify softmax(fuse_weight) in FP32.
    fw = raw_mtp["fuse_weight"].astype(np.float32)
    fw_exp = np.exp(fw - np.max(fw, axis=-1, keepdims=True))
    expected_alpha = fw_exp / np.sum(fw_exp, axis=-1, keepdims=True)
    np.testing.assert_allclose(np.asarray(loaded.fuse_alpha), expected_alpha, rtol=1e-6, atol=1e-6)

    # Verify FP64-folded Markov head matches explicit `unembed @ (hidden_out_w @ latent + hidden_out_b)`.
    latent = (rng.standard_normal((3, MTP_MARKOV_RANK), dtype=np.float32) * 0.3).astype(ml_dtypes.bfloat16)
    ho_w = raw_mtp["markov_head.hidden_out.weight"].astype(np.float64)
    ho_b = raw_mtp["markov_head.hidden_out.bias"].astype(np.float64)
    ref_delta = (latent.astype(np.float64) @ ho_w.T + ho_b[None, :]) @ unembed.astype(np.float64).T
    got_delta = (
        latent.astype(np.float32) @ np.asarray(loaded.fold_weight, np.float32)
        + np.asarray(loaded.fold_bias, np.float32)[None, :]
    )
    np.testing.assert_allclose(got_delta, ref_delta, rtol=1.5e-2, atol=2e-3)


# ---------------------------------------------------------------------------
# 2. Exact Greedy Parity: Multi-Token Fused DSpark (`Q=K+1`) vs `anchor_only` & Plain `Q=1`
# ---------------------------------------------------------------------------
def test_fused_dspark_exact_greedy_parity_vs_plain(shared_int8_bundle):
    mesh, _, _, dspark_w, engine = shared_int8_bundle
    vocab = 128

    prompt_a = [4, 11, 23, 5, 19, 31, 7, 42, 13]
    prompt_b = [6, 15, 29, 8, 51, 3, 22]

    # Step-by-step anchor_only=True (same Q=5 shape) reference for B=2 -> guarantees 0-ULP shape invariance.
    sa_ao = engine.allocate_slot()
    sb_ao = engine.allocate_slot()
    tok_a0 = int(jnp.argmax(engine.prefill(sa_ao, prompt_a, return_logits=True)))
    tok_b0 = int(jnp.argmax(engine.prefill(sb_ao, prompt_b, return_logits=True)))
    ao_a = [tok_a0]
    ao_b = [tok_b0]
    for _ in range(8):
        em_ao, na_ao = engine.dspark_decode_step(
            [sa_ao, sb_ao], [ao_a[-1], ao_b[-1]], draft_depth=4, anchor_only=True,
        )
        assert na_ao == [1, 1]
        ao_a.append(em_ao[0][0])
        ao_b.append(em_ao[1][0])

    # Bias DSpark fold_bias toward `ao_a[1]` so the drafter achieves REAL multi-token acceptance (n_accept >= 2)
    # on step 0, exercising multi-token SWA/Global/ShortConv/DSpark scatter!
    orig_fb = dspark_w.fold_bias
    biased_fb = np.zeros((vocab,), dtype=np.float32)
    biased_fb[ao_a[1]] = 25.0
    engine.dspark_weights = dspark_w._replace(
        fold_bias=jax.device_put(biased_fb.astype(ml_dtypes.bfloat16), NamedSharding(mesh, P("tp")))
    )
    try:
        sa_d = engine.allocate_slot()
        sb_d = engine.allocate_slot()
        assert int(jnp.argmax(engine.prefill(sa_d, prompt_a, return_logits=True))) == tok_a0
        assert int(jnp.argmax(engine.prefill(sb_d, prompt_b, return_logits=True))) == tok_b0

        dspark_a = [tok_a0]
        dspark_b = [tok_b0]
        max_accept_seen = 1
        while len(dspark_a) < len(ao_a) or len(dspark_b) < len(ao_b):
            em_lists, na_lists = engine.dspark_decode_step(
                [sa_d, sb_d],
                [dspark_a[-1], dspark_b[-1]],
                draft_depth=4,
                temperatures=[0.0, 0.0],
            )
            max_accept_seen = max(max_accept_seen, na_lists[0], na_lists[1])
            dspark_a.extend(em_lists[0])
            dspark_b.extend(em_lists[1])

        assert max_accept_seen >= 2, "Expected at least one multi-token accepted burst (n_accept >= 2)"
        assert dspark_a[: len(ao_a)] == ao_a
        assert dspark_b[: len(ao_b)] == ao_b

        # Bit-exact ShortConv & SWA ring state parity after a multi-token burst vs sequential anchor_only steps!
        sa_burst = engine.allocate_slot()
        engine.prefill(sa_burst, prompt_a, return_logits=True)
        em_b, na_b = engine.dspark_decode_step([sa_burst], [tok_a0], draft_depth=4)
        assert na_b[0] >= 2

        sa_seq = engine.allocate_slot()
        engine.prefill(sa_seq, prompt_a, return_logits=True)
        cur = tok_a0
        seq_em: list[int] = []
        for _ in range(na_b[0]):
            em_1, _ = engine.dspark_decode_step([sa_seq], [cur], draft_depth=4, anchor_only=True)
            cur = em_1[0][0]
            seq_em.append(cur)
        assert em_b[0] == seq_em
        assert engine.slot_position(sa_burst) == engine.slot_position(sa_seq)
        np.testing.assert_array_equal(
            np.asarray(engine.kv.swa_ring_pos[sa_burst]),
            np.asarray(engine.kv.swa_ring_pos[sa_seq]),
        )
        for field_name in ("k_conv", "v_conv", "attn_conv", "mlp_conv"):
            # Both burst and sequential now attend to quantized INT8 KV, matching within 48-layer BF16 GEMM rounding.
            np.testing.assert_allclose(
                np.asarray(getattr(engine.kv, field_name)[:, sa_burst, :3], np.float32),
                np.asarray(getattr(engine.kv, field_name)[:, sa_seq, :3], np.float32),
                rtol=2e-2,
                atol=2e-2,
            )
        assert engine.dkv is not None
        np.testing.assert_array_equal(
            np.asarray(engine.dkv.ctx_pos_swa[sa_burst]),
            np.asarray(engine.dkv.ctx_pos_swa[sa_seq]),
        )
        np.testing.assert_allclose(
            np.asarray(engine.dkv.last_f_rnn[sa_burst], np.float32),
            np.asarray(engine.dkv.last_f_rnn[sa_seq], np.float32),
            rtol=2e-2,
            atol=2e-2,
        )

        # Also verify Q=1 plain decode agrees tightly with Q=5 fused DSpark (within 1-ULP CPU GEMM tolerance).
        sa_p = engine.allocate_slot()
        engine.prefill(sa_p, prompt_a, return_logits=True)
        tok_p1 = engine.decode_step_sampled([sa_p], [tok_a0], temperatures=[0.0])[0]
        assert tok_p1 == ao_a[1]
        for sid in (sa_burst, sa_seq, sa_p):
            engine.free_slot(sid)
    finally:
        engine.dspark_weights = dspark_w._replace(fold_bias=orig_fb)
        for sid in (sa_ao, sb_ao, sa_d, sb_d):
            engine.free_slot(sid)


# ---------------------------------------------------------------------------
# 3. Stop-Token Clamping BEFORE KV / ShortConv / DSpark Scatter
# ---------------------------------------------------------------------------
def test_dspark_stop_token_clamping_before_scatter(shared_int8_bundle):
    mesh, _, _, dspark_w, engine = shared_int8_bundle
    vocab = 128

    prompt = [4, 10, 11, 12]
    # Discover the real deterministic greedy token `stop_tok` predicted after `prompt + [anchor]`.
    s_probe = engine.allocate_slot()
    anchor = int(jnp.argmax(engine.prefill(s_probe, prompt, return_logits=True)))
    em_probe, _ = engine.dspark_decode_step([s_probe], [anchor], draft_depth=4, anchor_only=True)
    stop_tok = em_probe[0][0]
    engine.free_slot(s_probe)

    # Bias DSpark fold_bias toward `stop_tok` so d_0 == stop_tok matches target_greedy[0] -> n_raw_emit >= 2!
    orig_fb = dspark_w.fold_bias
    orig_stops = engine.stop_token_ids
    fb = np.zeros((vocab,), dtype=np.float32)
    fb[stop_tok] = 25.0
    engine.dspark_weights = dspark_w._replace(
        fold_bias=jax.device_put(fb.astype(ml_dtypes.bfloat16), NamedSharding(mesh, P("tp")))
    )
    engine.stop_token_ids = (stop_tok,)
    engine._dspark_fns.clear()
    engine._compiled_dspark.clear()
    try:
        # With ignore_eos=True: d_0 == stop_tok matches -> accepts >= 2 tokens and writes start_pos + 1!
        s_ign = engine.allocate_slot()
        engine.prefill(s_ign, prompt, return_logits=True)
        start_pos = engine.slot_position(s_ign)
        em_ign, na_ign = engine.dspark_decode_step([s_ign], [anchor], draft_depth=4, ignore_eos=[True])
        assert na_ign[0] >= 2 and em_ign[0][0] == stop_tok
        assert engine.slot_position(s_ign) == start_pos + na_ign[0]

        # With ignore_eos=False: stop clamping MUST cut n_accepts from >=2 down to 1 BEFORE KV/DSpark scatter!
        s_clamp = engine.allocate_slot()
        engine.prefill(s_clamp, prompt, return_logits=True)
        em_clamp, na_clamp = engine.dspark_decode_step([s_clamp], [anchor], draft_depth=4, ignore_eos=[False])
        assert na_clamp == [1]
        assert em_clamp == [[stop_tok]]
        assert engine.slot_position(s_clamp) == start_pos + 1
        assert int(np.max(np.asarray(engine.kv.swa_ring_pos[s_clamp]))) == start_pos
        assert engine.dkv is not None
        assert int(np.max(np.asarray(engine.dkv.ctx_pos_swa[s_clamp]))) == start_pos

        engine.free_slot(s_ign)
        engine.free_slot(s_clamp)
    finally:
        engine.dspark_weights = dspark_w._replace(fold_bias=orig_fb)
        engine.stop_token_ids = orig_stops
        engine._dspark_fns.clear()
        engine._compiled_dspark.clear()


# ---------------------------------------------------------------------------
# 4. Stochastic Leviathan Verification & Mixed Greedy/Stochastic Batch
# ---------------------------------------------------------------------------
def test_dspark_stochastic_leviathan_and_mixed_batch(shared_int8_bundle):
    _, _, _, _, engine = shared_int8_bundle
    vocab = 128
    prompt = [4, 12, 18, 25, 33]

    s_ref = engine.allocate_slot()
    t_ref = int(jnp.argmax(engine.prefill(s_ref, prompt, return_logits=True)))
    ref_seq = [t_ref]
    for _ in range(6):
        em_r, _ = engine.dspark_decode_step([s_ref], [ref_seq[-1]], draft_depth=4, anchor_only=True)
        ref_seq.append(em_r[0][0])

    s_g = engine.allocate_slot()
    s_s = engine.allocate_slot()
    tg = int(jnp.argmax(engine.prefill(s_g, prompt, return_logits=True)))
    ts = int(jnp.argmax(engine.prefill(s_s, prompt, return_logits=True)))

    # Row 0: greedy (temp=0.0); Row 1: stochastic top-p=0.9 then full-vocab top-p=1.0!
    g_seq = [tg]
    s_seq = [ts]
    for step_idx, top_p_s in enumerate((0.9, 1.0, 0.85)):
        em, na = engine.dspark_decode_step(
            [s_g, s_s],
            [g_seq[-1], s_seq[-1]],
            draft_depth=4,
            temperatures=[0.0, 0.8],
            top_ps=[1.0, top_p_s],
        )
        assert 1 <= na[0] <= 5 and 1 <= na[1] <= 5
        g_seq.extend(em[0])
        s_seq.extend(em[1])
        assert all(0 <= t < vocab for t in em[1]), f"step {step_idx} emitted out-of-vocab token"

    n_cmp = min(len(ref_seq), len(g_seq))
    assert g_seq[:n_cmp] == ref_seq[:n_cmp]

    for sid in (s_ref, s_g, s_s):
        engine.free_slot(sid)


# ---------------------------------------------------------------------------
# 5. Full HTTP Serving Integration (`MiniLiveTPUEngine` + `build_v3_app`) & Prefix Cache Reuse
# ---------------------------------------------------------------------------
def test_mini_live_tpu_engine_http_serving_and_prefix_cache(shared_int8_bundle):
    _, _, _, _, tp4 = shared_int8_bundle
    vocab = 128
    tokenizer = _make_mini_test_tokenizer(vocab)
    live_engine = MiniLiveTPUEngine(tp4, max_context=4096, draft_depth=4, stop_token_ids=(1, 2, 3))

    # 5a. Numerical canary probe returns finite logprobs and L2 norm.
    probe = live_engine.run_numerical_canary_probe([4, 9, 10, 11], top_k=5)
    assert probe is not None
    top_ids, top_lps, has_nan, l2 = probe
    assert len(top_ids) == 5 and len(top_lps) == 5
    assert not has_nan and l2 > 0.0

    # 5b. Prefix cache reuse across a 1024-token aligned boundary produces bit-exact parity vs live fork
    #     (single 1024-token prefill on CPU; proves snapshot extract/restore + shared global pages + DSpark KV).
    shared_prefix = [9 + (i % 50) for i in range(PAGE_SIZE)]
    suffix_1 = [12, 13, 14, 15, 16]
    suffix_2 = [21, 22, 23, 24, 25]

    sess1 = live_engine.begin_prefill("turn-1", shared_prefix + suffix_1)
    n_c1, tok_c1 = live_engine.prefill_one_chunk("turn-1", temperature=0.0)
    assert n_c1 == PAGE_SIZE and tok_c1 is None
    pc_after_boundary = live_engine.prefix_cache_stats()
    assert pc_after_boundary["entries"] == 1 and pc_after_boundary["cached_pages"] == 1

    # `/metrics` reads these stats while a prefill or decode step holds the device lock; it must not wait.
    import threading

    held, release = threading.Event(), threading.Event()

    def _hold_exec_lock() -> None:
        with live_engine._exec_lock:
            held.set()
            release.wait(30.0)

    holder = threading.Thread(target=_hold_exec_lock, daemon=True)
    holder.start()
    assert held.wait(10.0)
    stats_under_lock: dict = {}
    reader = threading.Thread(target=lambda: stats_under_lock.update(live_engine.prefix_cache_stats()), daemon=True)
    reader.start()
    reader.join(5.0)
    release.set()
    holder.join(10.0)
    assert stats_under_lock.get("entries") == 1, "prefix_cache_stats waited on _exec_lock"

    # The scheduler charges a prefill slice by how long `wait_until_idle` blocks, so it must be a device barrier.
    barrier_targets: list = []
    orig_block = jax.block_until_ready
    jax.block_until_ready = lambda x: (barrier_targets.append(x), orig_block(x))[1]
    try:
        live_engine.wait_until_idle()
    finally:
        jax.block_until_ready = orig_block
    assert barrier_targets and barrier_targets[0][0] is live_engine.tp4.kv

    # Fork the live TPU slot right at pos=1024 (before suffix_1) as an in-HBM exact reference for suffix_2!
    fork_ref = tp4.fork_slot(sess1.slot_id)
    try:
        # Finish turn-1 suffix_1 and close turn-1.
        n_c2, tok_c2 = live_engine.prefill_one_chunk("turn-1", temperature=0.0)
        assert n_c2 == len(suffix_1) and tok_c2 is not None
        live_engine.close_session("turn-1", commit_turn=True)

        # Reference continuation from in-HBM fork at pos=1024.
        ref_t2_first = int(jnp.argmax(tp4.prefill(fork_ref, suffix_2, return_logits=True)))
        ref_t2_next = tp4.dspark_decode_step([fork_ref], [ref_t2_first], draft_depth=4)[0][0]
    finally:
        tp4.free_slot(fork_ref)

    # Cached Turn 2 restores the 1024-token prefix snapshot from host RAM + shared pages (skips all 1024 tokens!).
    sess2 = live_engine.begin_prefill("turn-2", shared_prefix + suffix_2)
    assert sess2.prefix_cached_tokens == PAGE_SIZE
    assert sess2.prefill_pos == PAGE_SIZE
    n_s2, first_t2 = live_engine.prefill_one_chunk("turn-2", temperature=0.0)
    assert n_s2 == len(suffix_2) and first_t2 is not None
    next_t2 = live_engine.decode_step_dspark(["turn-2"], [first_t2], temperatures=[0.0])[0]
    live_engine.close_session("turn-2", commit_turn=True)

    assert first_t2 == ref_t2_first
    assert next_t2 == ref_t2_next
    pc_after_t2 = live_engine.prefix_cache_stats()
    assert pc_after_t2["hits"] == 1 and pc_after_t2["saved_prefill_tokens"] == PAGE_SIZE
    live_engine.clear_idle_prefix_cache()

    # 5c. Full FastAPI serving over Small's `LiveTPUv3Scheduler` + `build_v3_app`!
    scheduler = LiveTPUv3Scheduler(live_engine, tokenizer, use_dspark=True, max_batch_size=4)
    try:
        app = build_v3_app(
            scheduler,
            tokenizer,
            model_id=MINI_DEFAULT_MODEL_ID,
            max_context=4096,
            advertised_context=4096,
            enable_preemption_watcher=False,
            owns_runtime=False,
        )
        with TestClient(app) as client:
            r_health = client.get("/health")
            assert r_health.status_code == 200
            h_doc = r_health.json()
            assert h_doc["status"] == "ok"
            assert h_doc["model_id"] == MINI_DEFAULT_MODEL_ID
            assert h_doc["dspark_enabled"] is True
            assert h_doc["stochastic_dspark"] is True
            assert h_doc["num_chips"] == 4

            r_models = client.get("/v1/models")
            assert r_models.status_code == 200
            assert r_models.json()["data"][0]["id"] == MINI_DEFAULT_MODEL_ID

            # OpenAI non-streaming + SSE streaming
            r_oai = client.post(
                "/v1/chat/completions",
                json={
                    "model": MINI_DEFAULT_MODEL_ID,
                    "messages": [{"role": "user", "content": "hello mini tpu"}],
                    "max_tokens": 5,
                    "temperature": 0.0,
                },
            )
            assert r_oai.status_code == 200
            oai_doc = r_oai.json()
            assert oai_doc["model"] == MINI_DEFAULT_MODEL_ID
            assert oai_doc["usage"]["completion_tokens"] >= 1

            r_oai_sse = client.post(
                "/v1/chat/completions",
                json={
                    "model": MINI_DEFAULT_MODEL_ID,
                    "messages": [{"role": "user", "content": "hello python code"}],
                    "max_tokens": 4,
                    "temperature": 0.0,
                    "stream": True,
                },
            )
            assert r_oai_sse.status_code == 200
            assert "data: [DONE]" in r_oai_sse.text

            # Anthropic Messages JSON
            r_anth = client.post(
                "/v1/messages",
                json={
                    "model": MINI_DEFAULT_MODEL_ID,
                    "messages": [{"role": "user", "content": "test dspark cache"}],
                    "max_tokens": 4,
                    "temperature": 0.0,
                },
            )
            assert r_anth.status_code == 200
            anth_doc = r_anth.json()
            assert anth_doc["model"] == MINI_DEFAULT_MODEL_ID
            assert anth_doc["usage"]["output_tokens"] >= 1

            r_metrics = client.get("/metrics")
            assert r_metrics.status_code == 200
            m_doc = r_metrics.json()
            assert m_doc["dspark_steps"] > 0
            assert m_doc["total_prefill_tokens"] > 0
            assert m_doc["total_decode_tokens"] > 0
            assert m_doc["prefix_cache"]["enabled"] is True
            dbb = m_doc["dspark_by_batch"]
            assert dbb
            for b_key, snap in dbb.items():
                occ_rows = snap["occupied_rows"]
                assert sum(occ_rows.values()) == snap["steps"]
                live_rows = sum(int(k) * int(v) for k, v in occ_rows.items())
                assert live_rows == snap["emitted_tokens"] - snap["accepted_tokens"]
                assert snap["accepted_tokens"] <= live_rows * int(snap["draft_k"])
                assert int(b_key) >= max(int(k) for k in occ_rows)
    finally:
        scheduler.stop()


def test_mini_isolated_claude_code_deployment_telemetry():
    """Verify `min_message_input_tokens`, `deployment`, `message_window`, and `stream_timings` in <0.1s."""
    from types import SimpleNamespace
    from typing import Any

    vocab = 128
    tokenizer = _make_mini_test_tokenizer(vocab)

    class _FastFakeMiniEngine:
        BATCH_BUCKETS = (1, 2, 4, 8, 16, 32)
        num_chips = 4
        max_slots = 4
        max_context = 4096
        global_kv_pages = 64
        kv_mode = "int8"
        global_kv_mode = "int8"
        draft_depth = 7
        supports_stochastic_dspark = True
        manifest_sha256 = "a" * 64
        tokenizer_sha256 = "b" * 64
        devices = tuple(SimpleNamespace(platform="tpu", device_kind="TPU v5") for _ in range(4))
        dspark_weights = object()
        prefix_cache = None

        def __init__(self) -> None:
            self.sessions: dict[str, Any] = {}
            self.dspark_steps = 0
            self.dspark_accepted_total = 0
            self.total_prefill_tokens = 0
            self.total_decode_tokens = 0
            self._free_pages = list(range(64))

        def draft_k_for_batch(self, b: int) -> int:
            return 4 if int(b) >= 32 else 7

        def verify_q_for_batch(self, b: int) -> int:
            return self.draft_k_for_batch(b) + 1

        def resolve_warm_decode_bucket(self, active_sess: Any, stochastic_mode: str, *, plain: bool) -> int:
            n = max(1, len(active_sess))
            for b in self.BATCH_BUCKETS:
                if b >= n:
                    return b
            return self.BATCH_BUCKETS[-1]

        def uses_adaptive_verify(self) -> bool:
            return False

        def reserved_prefill_pages(self, *, exclude_session_id: str | None = None) -> int:
            return 0

        def can_coalesce_prefill_sessions(self, session_ids: Any) -> bool:
            return False

        def prefill_batched_chunks(self, session_ids: Any, **kwargs: Any) -> list[tuple[int, int]]:
            return [self.prefill_one_chunk(sid) for sid in session_ids]

        def drain_async_reclaims(self) -> int:
            return 0

        def cache_progress(self) -> tuple[int, int]:
            return (0, 0)

        def snapshot_pending(self, page_hash: bytes) -> bool:
            return False

        def close(self) -> None:
            return None

        @property
        def compiling(self) -> bool:
            return False

        @property
        def async_snapshots(self) -> bool:
            return False

        @property
        def has_pending_snapshots(self) -> bool:
            return False

        @property
        def free_slot_count(self) -> int:
            return max(0, self.max_slots - len(self.sessions))

        @property
        def free_page_count(self) -> int:
            return len(self._free_pages)

        @property
        def free_unpinned_page_count(self) -> int:
            return len(self._free_pages)

        def cached_chip0_hbm_gib(self) -> float:
            return 24.0

        def prefix_cache_stats(self, *, flush: bool = False) -> dict[str, Any]:
            return {"enabled": True, "hits": 0, "misses": 0, "matched_tokens": 0}

        def dspark_bucket_stats(self) -> dict[str, Any]:
            return {
                "1": {
                    "draft_k": 7,
                    "occupied_rows": {"1": self.dspark_steps},
                    "steps": self.dspark_steps,
                    "accepted_tokens": max(0, self.total_decode_tokens - self.dspark_steps),
                    "emitted_tokens": self.total_decode_tokens,
                }
            } if self.dspark_steps else {}

        def begin_prefill(self, sid: str, tokens: list[int], **kwargs: Any) -> Any:
            sess = SimpleNamespace(
                session_id=sid,
                prefill_tokens=list(tokens),
                prefill_pos=0,
                prefix_cached_tokens=0,
                prefix_cache_hit=False,
                page_table=[0],
                token_ids=[],
            )
            self.sessions[sid] = sess
            return sess

        def prefill_one_chunk(self, sid: str, **kwargs: Any) -> tuple[int, int]:
            sess = self.sessions[sid]
            n = len(sess.prefill_tokens) - sess.prefill_pos
            sess.prefill_pos = len(sess.prefill_tokens)
            sess.token_ids = list(sess.prefill_tokens)
            self.total_prefill_tokens += n
            return n, 10

        def decode_step_dspark(self, sids: list[str], anchors: list[int], **kwargs: Any) -> list[list[int]]:
            out = []
            for sid, anc in zip(sids, anchors):
                self.sessions[sid].token_ids.extend([anc, 11])
                self.dspark_steps += 1
                self.dspark_accepted_total += 2
                self.total_decode_tokens += 2
                out.append([11, 12])
            return out

        def close_session(self, sid: str, **kwargs: Any) -> None:
            self.sessions.pop(sid, None)

    fake_eng = _FastFakeMiniEngine()
    scheduler = LiveTPUv3Scheduler(fake_eng, tokenizer, use_dspark=True, max_batch_size=4)
    try:
        from torad_tpu.config.http import resolve_http_settings

        iso_http = resolve_http_settings(
            {"TORAD_TPU_MIN_MESSAGE_INPUT_TOKENS": "30"},
            model_id=MINI_DEFAULT_MODEL_ID,
            api_key="test-secret-key",
        )
        iso_app = build_v3_app(
            scheduler,
            tokenizer,
            model_id=MINI_DEFAULT_MODEL_ID,
            max_context=4096,
            advertised_context=4096,
            manifest_sha256=fake_eng.manifest_sha256,
            tokenizer_sha256=fake_eng.tokenizer_sha256,
            http_settings=iso_http,
            enable_preemption_watcher=False,
            owns_runtime=False,
        )
        headers = {"Authorization": "Bearer test-secret-key"}
        with TestClient(iso_app) as iso_client:
            m0 = iso_client.get("/metrics", headers=headers).json()
            assert m0["deployment"]["model_id"] == MINI_DEFAULT_MODEL_ID
            assert m0["deployment"]["manifest_sha256"] == "a" * 64
            assert m0["deployment"]["tokenizer_sha256"] == "b" * 64
            assert m0["deployment"]["kv_mode"] == "int8"
            assert m0["deployment"]["min_message_input_tokens"] == 30
            assert m0["deployment"]["num_chips"] == 4
            assert m0["deployment"]["device_kinds"] == ["TPU v5"] * 4
            assert m0["message_window"]["count"] == 0
            assert m0["message_window"]["short_rejections"] == 0

            # Reject short /v1/messages (< 30 rendered tokens) before scheduler submission.
            r_short = iso_client.post(
                "/v1/messages",
                headers=headers,
                json={
                    "model": MINI_DEFAULT_MODEL_ID,
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 2,
                },
            )
            assert r_short.status_code == 400
            m_after_short = iso_client.get("/metrics", headers=headers).json()
            assert m_after_short["message_window"]["short_rejections"] == 1
            assert m_after_short["message_window"]["count"] == 0

            # Admitted streaming /v1/messages (>= 30 rendered tokens) records message_window + stream_timings.
            seq0 = m_after_short["flight_recorder"]["total_recorded"]
            slo_t0 = m_after_short["slo"]["now"]
            r_ok = iso_client.post(
                "/v1/messages",
                headers=headers,
                json={
                    "model": MINI_DEFAULT_MODEL_ID,
                    "messages": [
                        {
                            "role": "user",
                            "content": " ".join(["token"] * 32),
                        }
                    ],
                    "max_tokens": 4,
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "stream": True,
                },
            )
            assert r_ok.status_code == 200
            assert "event: message_start" in r_ok.text
            m1 = iso_client.get(
                f"/metrics?slo_since={slo_t0}&timings_after={seq0}",
                headers=headers,
            ).json()
            assert m1["message_window"]["count"] == 1
            assert m1["message_window"]["digest"] != m_after_short["message_window"]["digest"]
            assert len(m1["stream_timings"]) == 1
            st_row = m1["stream_timings"][0]
            assert st_row["completion_tokens"] >= 1
            assert "decoding_ms" in st_row
            assert st_row["temperature"] == 1.0 and st_row["top_p"] == 1.0
    finally:
        scheduler.stop()


# ---------------------------------------------------------------------------
# 6. CLI / Startup Mini Auto-Detection (Zero Regression on Small Defaults)
# ---------------------------------------------------------------------------
def test_cli_and_startup_mini_detection_preserves_small_defaults(tmp_path: Path):
    mini_dir = tmp_path / "custom_local_ckpt"
    mini_dir.mkdir()
    (mini_dir / "config.json").write_text(
        json.dumps({"text_config": {"model_type": "inkling2_loop_text"}}),
        encoding="utf-8",
    )
    small_dir = tmp_path / "small_local_ckpt"
    small_dir.mkdir()
    (small_dir / "config.json").write_text(
        json.dumps({"text_config": {"model_type": "inkling2_small"}}),
        encoding="utf-8",
    )

    assert is_mini_model_source(str(mini_dir)) is True
    assert is_mini_model_source("thinkingmachines/Inkling-2-Mini") is True
    assert is_mini_model_source(str(small_dir)) is False
    assert is_mini_model_source("gs://bucket/inkling2-small-v5p-w4a8") is False
    assert is_mini_model_source("/tmp/inkling2-small.gguf") is False

    # Mini CLI defaults: int8 KV + model_id='inkling-2-mini', explicit bf16 allowed.
    cfg_mini_def = parse_server_args(["--model", str(mini_dir)], environ={})
    assert cfg_mini_def.kv_mode == "int8"
    assert cfg_mini_def.model_id == MINI_DEFAULT_MODEL_ID
    assert cfg_mini_def.draft_depth == 7

    cfg_mini_bf16 = parse_server_args(
        ["--model", "thinkingmachines/Inkling-2-Mini", "--kv-mode", "bf16"],
        environ={},
    )
    assert cfg_mini_bf16.kv_mode == "bf16"
    assert cfg_mini_bf16.model_id == MINI_DEFAULT_MODEL_ID

    cfg_mini_custom_id = parse_server_args(
        ["--model", "thinkingmachines/Inkling-2-Mini", "--model-id", "my-mini"],
        environ={},
    )
    assert cfg_mini_custom_id.model_id == "my-mini"

    # Small CLI invariants: exact Small defaults preserved, bf16 rejected for Small!
    cfg_small = parse_server_args(["--model", "gs://bucket/inkling2-small-v5p-w4a8"], environ={})
    assert cfg_small.kv_mode == "int8"
    assert cfg_small.model_id == DEFAULT_MODEL_ID

    with pytest.raises(ValueError, match="Unsupported --kv-mode"):
        parse_server_args(["--model", "gs://bucket/inkling2-small-v5p-w4a8", "--kv-mode", "bf16"], environ={})


# ---------------------------------------------------------------------------
# 7. $0 Virtual 4-Chip Cloud TPU v5p-8 Mosaic AOT Compile (Fused 48-Visit + 3-Layer DSpark)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("stochastic_mode", ["greedy", "stochastic"])
def test_virtual_v5p8_fused_48visit_dspark_aot(stochastic_mode: str):
    """Compile full production 48-visit target + 3-layer DSpark fused step on virtual v5p-8 ($0)."""
    topo = _require_v5p8_topology()
    mesh = Mesh(np.asarray(topo.devices[:4]), ("tp",))

    def sds(shape, dtype):
        return jax.ShapeDtypeStruct(shape, dtype)

    num_pages = 1280
    max_pages = 432
    max_slots = 32
    e_total = EXPERTS_PER_CHIP * 4

    w_abs = MiniTP4Weights(
        embed=sds((VOCAB_SIZE, HIDDEN_SIZE), jnp.bfloat16),
        embed_norm=sds((HIDDEN_SIZE,), jnp.bfloat16),
        final_norm=sds((HIDDEN_SIZE,), jnp.bfloat16),
        unembed=sds((VOCAB_SIZE, HIDDEN_SIZE), jnp.bfloat16),
        output_query=sds((HIDDEN_SIZE,), jnp.float32),
        local_attn_queries=sds((20, HIDDEN_SIZE), jnp.float32),
        global_attn_queries=sds((4, 3, HIDDEN_SIZE), jnp.float32),
        mlp_queries=sds((NUM_PHYSICAL_LAYERS, HIDDEN_SIZE), jnp.float32),
        attn_sconv=sds((NUM_PHYSICAL_LAYERS, HIDDEN_SIZE, 4), jnp.bfloat16),
        mlp_sconv=sds((NUM_PHYSICAL_LAYERS, HIDDEN_SIZE, 4), jnp.bfloat16),
        attn_sconv_8=sds((NUM_PHYSICAL_LAYERS, 8, HIDDEN_SIZE), jnp.float32),
        mlp_sconv_8=sds((NUM_PHYSICAL_LAYERS, 8, HIDDEN_SIZE), jnp.float32),
        mlp_norm=sds((NUM_PHYSICAL_LAYERS, HIDDEN_SIZE), jnp.bfloat16),
        router_w=sds((NUM_PHYSICAL_LAYERS, HIDDEN_SIZE, e_total), jnp.bfloat16),
        router_b=sds((NUM_PHYSICAL_LAYERS, e_total), jnp.float32),
        local_attn=MiniLocalAttentionWeights(
            attn_norm=sds((20, HIDDEN_SIZE), jnp.bfloat16),
            qkvgr_gs=sds((20, 4, HIDDEN_SIZE, MINI_LOCAL_QKVGRS_COLS), jnp.bfloat16),
            wo=sds((20, 3072, HIDDEN_SIZE), jnp.bfloat16),
            q_clip_scale=sds((20, 24, 128), jnp.bfloat16),
            r_clip_scale=sds((20, 24, D_REL), jnp.bfloat16),
            q_clip_8=sds((20, 8, 8, 128), jnp.float32),
            r_clip_8=sds((20, 8, 8, 128), jnp.float32),
            rel_proj_t=sds((20, 1024, D_REL), jnp.bfloat16),
            rel_bias_rev_t=sds((20, D_REL, 1024), jnp.bfloat16),
            k_sconv=sds((20, 1024, 4), jnp.bfloat16),
            v_sconv=sds((20, 1024, 4), jnp.bfloat16),
            k_sconv_8=sds((20, 8, 1024), jnp.float32),
            v_sconv_8=sds((20, 8, 1024), jnp.float32),
        ),
        global_attn=MiniGlobalAttentionWeights(
            q_norm=sds((4, HIDDEN_SIZE), jnp.bfloat16),
            k_norm=sds((4, HIDDEN_SIZE), jnp.bfloat16),
            v_norm=sds((4, HIDDEN_SIZE), jnp.bfloat16),
            qrg_s=sds((4, 4, HIDDEN_SIZE, MINI_GLOBAL_QRGS_COLS), jnp.bfloat16),
            k_wd=sds((4, 4, HIDDEN_SIZE, MINI_GLOBAL_KV_DYN_COLS), jnp.bfloat16),
            v_wd=sds((4, 4, HIDDEN_SIZE, MINI_GLOBAL_KV_DYN_COLS), jnp.bfloat16),
            wo=sds((4, 3072, HIDDEN_SIZE), jnp.bfloat16),
            q_clip_scale=sds((4, 24, 128), jnp.bfloat16),
            r_clip_scale=sds((4, 24, D_REL), jnp.bfloat16),
            rel_proj_t=sds((4, 1024, D_REL), jnp.bfloat16),
            k_static_w=sds((4, 4, 1024), jnp.bfloat16),
            v_static_w=sds((4, 4, 1024), jnp.bfloat16),
        ),
        controllers=MiniControllerWeights(
            msg_queries=sds((12, 4, HIDDEN_SIZE), jnp.float32),
            down_pairs=sds((12, 2, 2 * HIDDEN_SIZE, 128), jnp.bfloat16),
            gain_forget=sds((12, 4, CONTROLLER_GATE_RANK, 2 * HIDDEN_SIZE), jnp.bfloat16),
        ),
        nvfp4=MiniNVFP4Bank(
            w13_i4=sds((NUM_NVFP4_LAYERS, e_total, HIDDEN_SIZE, 2 * INTERMEDIATE_SIZE), jnp.int4),
            w13_sc=sds((NUM_NVFP4_LAYERS, e_total, NVFP4_W13_GROUPS, 2 * INTERMEDIATE_SIZE), jnp.bfloat16),
            w13_amax=sds((NUM_NVFP4_LAYERS, e_total), jnp.float32),
            w13_denom=sds((NUM_NVFP4_LAYERS,), jnp.float32),
            w2_i4=sds((NUM_NVFP4_LAYERS, e_total, INTERMEDIATE_SIZE, HIDDEN_SIZE), jnp.int4),
            w2_sc=sds((NUM_NVFP4_LAYERS, e_total, NVFP4_W2_GROUPS, HIDDEN_SIZE), jnp.bfloat16),
            w2_amax=sds((NUM_NVFP4_LAYERS, e_total), jnp.float32),
            w2_denom=sds((NUM_NVFP4_LAYERS,), jnp.float32),
        ),
        mxfp8=MiniMXFP8Bank(
            w13_fp8=sds((NUM_MXFP8_LAYERS, e_total, HIDDEN_SIZE, 2 * INTERMEDIATE_SIZE), jnp.float8_e4m3fn),
            w13_sc=sds((NUM_MXFP8_LAYERS, e_total, MXFP8_W13_GROUPS, 2 * INTERMEDIATE_SIZE), jnp.bfloat16),
            w2_fp8=sds((NUM_MXFP8_LAYERS, e_total, INTERMEDIATE_SIZE, HIDDEN_SIZE), jnp.float8_e4m3fn),
            w2_sc=sds((NUM_MXFP8_LAYERS, e_total, MXFP8_W2_GROUPS_PAD8, HIDDEN_SIZE), jnp.bfloat16),
        ),
    )
    kv_abs = MiniTP4KVCache(
        k_pages=sds((NUM_GLOBAL_VISITS, num_pages, 8, PAGE_SIZE, HEAD_DIM), jnp.int8),
        v_pages=sds((NUM_GLOBAL_VISITS, num_pages, 8, PAGE_SIZE, HEAD_DIM), jnp.int8),
        k_scales=sds((NUM_GLOBAL_VISITS, num_pages, 8, 8, 128), jnp.bfloat16),
        v_scales=sds((NUM_GLOBAL_VISITS, num_pages, 8, 8, 128), jnp.bfloat16),
        swa_k_ring=sds((NUM_LOCAL_VISITS, max_slots, 8, SLIDING_WINDOW_SIZE, HEAD_DIM), jnp.int8),
        swa_v_ring=sds((NUM_LOCAL_VISITS, max_slots, 8, SLIDING_WINDOW_SIZE, HEAD_DIM), jnp.int8),
        swa_k_sc=sds((NUM_LOCAL_VISITS, max_slots, 8, SLIDING_WINDOW_SIZE), jnp.bfloat16),
        swa_v_sc=sds((NUM_LOCAL_VISITS, max_slots, 8, SLIDING_WINDOW_SIZE), jnp.bfloat16),
        swa_ring_pos=sds((max_slots, SLIDING_WINDOW_SIZE), jnp.int32),
        k_conv=sds((NUM_VISITS, max_slots, 4, 1024), jnp.bfloat16),
        v_conv=sds((NUM_VISITS, max_slots, 4, 1024), jnp.bfloat16),
        attn_conv=sds((NUM_VISITS, max_slots, 4, HIDDEN_SIZE), jnp.bfloat16),
        mlp_conv=sds((NUM_VISITS, max_slots, 4, HIDDEN_SIZE), jnp.bfloat16),
    )
    dw_abs = MiniDSparkWeights(
        input_norm=sds((MTP_NUM_LAYERS, HIDDEN_SIZE), jnp.bfloat16),
        post_attn_norm=sds((MTP_NUM_LAYERS, HIDDEN_SIZE), jnp.bfloat16),
        dflare_norm=sds((MTP_NUM_LAYERS, HIDDEN_SIZE), jnp.bfloat16),
        qkv_proj=sds((MTP_NUM_LAYERS, 4, HIDDEN_SIZE, 1280), jnp.bfloat16),
        kv_ctx_proj=sds((MTP_NUM_LAYERS, 4, HIDDEN_SIZE, 512), jnp.bfloat16),
        o_proj=sds((MTP_NUM_LAYERS, 3072, HIDDEN_SIZE), jnp.bfloat16),
        q_norm=sds((MTP_NUM_LAYERS, HEAD_DIM), jnp.bfloat16),
        k_norm=sds((MTP_NUM_LAYERS, HEAD_DIM), jnp.bfloat16),
        k_norm_ctx=sds((MTP_NUM_LAYERS, HEAD_DIM), jnp.bfloat16),
        gate_up_proj=sds((MTP_NUM_LAYERS, 4, HIDDEN_SIZE, 4608), jnp.bfloat16),
        down_proj=sds((MTP_NUM_LAYERS, 9216, HIDDEN_SIZE), jnp.bfloat16),
        final_norm=sds((HIDDEN_SIZE,), jnp.bfloat16),
        fuse_alpha=sds((4, 4), jnp.float32),
        mask_embed=sds((HIDDEN_SIZE,), jnp.bfloat16),
        markov_dflare_norm=sds((HIDDEN_SIZE,), jnp.bfloat16),
        markov_w1=sds((VOCAB_SIZE, MTP_MARKOV_RANK), jnp.bfloat16),
        rnn_proj_w=sds((2 * MTP_MARKOV_RANK + 2 * HIDDEN_SIZE, 3 * MTP_MARKOV_RANK), jnp.bfloat16),
        rnn_proj_b=sds((3 * MTP_MARKOV_RANK,), jnp.float32),
        fold_weight=sds((MTP_MARKOV_RANK, VOCAB_SIZE), jnp.bfloat16),
        fold_bias=sds((VOCAB_SIZE,), jnp.bfloat16),
    )
    dkv_abs = MiniDSparkKVCache(
        k_ctx_swa=sds((2, max_slots, 8, SLIDING_WINDOW_SIZE, HEAD_DIM), jnp.bfloat16),
        v_ctx_swa=sds((2, max_slots, 8, SLIDING_WINDOW_SIZE, HEAD_DIM), jnp.bfloat16),
        ctx_pos_swa=sds((max_slots, SLIDING_WINDOW_SIZE), jnp.int32),
        k_pages_glob=sds((1, num_pages, 8, PAGE_SIZE, HEAD_DIM), jnp.int8),
        v_pages_glob=sds((1, num_pages, 8, PAGE_SIZE, HEAD_DIM), jnp.int8),
        k_scales_glob=sds((1, num_pages, 8, 8, 128), jnp.bfloat16),
        v_scales_glob=sds((1, num_pages, 8, 8, 128), jnp.bfloat16),
        last_f_rnn=sds((max_slots, HIDDEN_SIZE), jnp.bfloat16),
    )

    w_sp = mini_tp4_weight_specs()
    kv_sp = mini_tp4_kv_specs()
    dw_sp = mini_dspark_weight_specs()
    dkv_sp = mini_dspark_kv_specs()
    w_sh = jax.tree_util.tree_map(lambda sp: NamedSharding(mesh, sp), w_sp)
    kv_sh = jax.tree_util.tree_map(lambda sp: NamedSharding(mesh, sp), kv_sp)
    dw_sh = jax.tree_util.tree_map(lambda sp: NamedSharding(mesh, sp), dw_sp)
    dkv_sh = jax.tree_util.tree_map(lambda sp: NamedSharding(mesh, sp), dkv_sp)
    rep = NamedSharding(mesh, P())

    bsz = 1
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        fn = jax.jit(
            jax.shard_map(
                functools.partial(
                    _mini_tp4_dspark_step_body,
                    draft_depth=7,
                    stochastic_mode=stochastic_mode,
                    stop_token_ids=(1, 2, 3),
                    use_pallas=True,
                ),
                mesh=mesh,
                in_specs=(w_sp, kv_sp, dw_sp, dkv_sp, P(), P(), P(), P(), P(), P(), P(), P(), P(), P(), P()),
                out_specs=(P(), P(), kv_sp, dkv_sp),
                check_vma=False,
            ),
            in_shardings=(w_sh, kv_sh, dw_sh, dkv_sh, rep, rep, rep, rep, rep, rep, rep, rep, rep, rep, rep),
            out_shardings=(rep, rep, kv_sh, dkv_sh),
        )
        compiled = fn.trace(
            w_abs, kv_abs, dw_abs, dkv_abs,
            sds((bsz,), jnp.int32),
            sds((bsz,), jnp.int32),
            sds((bsz,), jnp.int32),
            sds((bsz, max_pages), jnp.int32),
            sds((bsz,), jnp.bool_),
            sds((), jnp.int32),
            sds((bsz,), jnp.float32),
            sds((bsz,), jnp.float32),
            sds((bsz,), jnp.bool_),
            sds((), jnp.int32),
            sds((), jnp.bool_),
        ).lower(lowering_platforms=("tpu",)).compile()
        assert int(compiled.memory_analysis().generated_code_size_in_bytes) > 0

        if stochastic_mode == "greedy":
            # Also compile production 2048-token prefill WITH on-device DSpark split-KV commit!
            fn_pf = jax.jit(
                jax.shard_map(
                    functools.partial(_mini_tp4_prefill_body, use_pallas=True, return_logits=True),
                    mesh=mesh,
                    in_specs=(w_sp, kv_sp, P(), P(), P(), P(), P(), dw_sp, dkv_sp),
                    out_specs=(P(), kv_sp, dkv_sp),
                    check_vma=False,
                ),
                in_shardings=(w_sh, kv_sh, rep, rep, rep, rep, rep, dw_sh, dkv_sh),
                out_shardings=(rep, kv_sh, dkv_sh),
            )
            compiled_pf = fn_pf.trace(
                w_abs, kv_abs,
                sds((2048,), jnp.int32),
                sds((), jnp.int32),
                sds((), jnp.int32),
                sds((), jnp.int32),
                sds((max_pages,), jnp.int32),
                dw_abs, dkv_abs,
            ).lower(lowering_platforms=("tpu",)).compile()
            assert int(compiled_pf.memory_analysis().generated_code_size_in_bytes) > 0


# ---------------------------------------------------------------------------
# Compact CPU regressions: cache writes for wide (T > ring) prefill, partial tails, wrapped positions,
# accepted-prefix masks, masked duplicate-slot rows and plain Q=1 -> DSpark Q=8 transitions.
# Each case is checked bit-exactly against an independent per-token numpy writer. No model weights.
# ---------------------------------------------------------------------------
_RING = SLIDING_WINDOW_SIZE
_SLOTS, _PAGES = 3, 7
_BLOCK_TABLE = np.array([5, 3, 1, 4, 0, 2, 6], dtype=np.int32)  # scrambled physical pages, 7 logical pages


def _np_state(tree) -> dict[str, np.ndarray]:
    return {k: np.asarray(v.astype(jnp.float32) if v.dtype == jnp.bfloat16 else v).copy() for k, v in tree._asdict().items()}


def _assert_state(tree, ref: dict[str, np.ndarray], what: str) -> None:
    for name, got in _np_state(tree).items():
        if name in ref:
            assert np.array_equal(got, ref[name]), f"{what}: {name} differs"


def _rand_target_kv(rng) -> MiniTP4KVCache:
    i8 = lambda sh: jnp.asarray(rng.integers(-100, 100, sh), jnp.int8)
    sc = lambda sh: jnp.asarray(rng.uniform(0.5, 1.5, sh), jnp.bfloat16)
    return MiniTP4KVCache(
        k_pages=i8((8, _PAGES, 2, PAGE_SIZE, HEAD_DIM)), v_pages=i8((8, _PAGES, 2, PAGE_SIZE, HEAD_DIM)),
        k_scales=sc((8, _PAGES, 2, 8, 128)), v_scales=sc((8, _PAGES, 2, 8, 128)),
        swa_k_ring=i8((40, _SLOTS, 2, _RING, HEAD_DIM)), swa_v_ring=i8((40, _SLOTS, 2, _RING, HEAD_DIM)),
        swa_k_sc=sc((40, _SLOTS, 2, _RING)), swa_v_sc=sc((40, _SLOTS, 2, _RING)),
        swa_ring_pos=jnp.asarray(rng.integers(-5, 3000, (_SLOTS, _RING)), jnp.int32),
        k_conv=sc((48, _SLOTS, 4, 256)), v_conv=sc((48, _SLOTS, 4, 256)),
        attn_conv=sc((48, _SLOTS, 4, HIDDEN_SIZE)), mlp_conv=sc((48, _SLOTS, 4, HIDDEN_SIZE)),
    )


def _ref_write_target(ref, slot, pos, swa, glob):
    """Write one token (`swa=(k, v, ksc, vsc)` per 40 layers, `glob=(...)` per 8 layers) like sequential Q=1 steps."""
    r, page, off = pos % _RING, _BLOCK_TABLE[pos // PAGE_SIZE], pos % PAGE_SIZE
    ref["swa_k_ring"][:, slot, :, r], ref["swa_v_ring"][:, slot, :, r] = swa[0], swa[1]
    ref["swa_k_sc"][:, slot, :, r], ref["swa_v_sc"][:, slot, :, r] = swa[2], swa[3]
    ref["swa_ring_pos"][slot, r] = pos
    ref["k_pages"][:, page, :, off], ref["v_pages"][:, page, :, off] = glob[0], glob[1]
    ref["k_scales"][:, page, :, off >> 7, off & 127], ref["v_scales"][:, page, :, off >> 7, off & 127] = glob[2], glob[3]


@pytest.mark.parametrize(
    ("t_len", "start", "n_valid"),
    [(2048, 1000, 1500), (2048, 3000, 700), (2048, 100, 1025), (2048, 4096, 2048), (32, 1010, 30)],
)
def test_target_cache_prefill_then_masked_decode_writes(t_len: int, start: int, n_valid: int):
    from torad_tpu.models.inkling2_mini.tp4_engine import (
        _apply_prefill_kv_updates,
        _scatter_decode_state,
    )

    rng = np.random.default_rng(t_len + start + n_valid)
    i8 = lambda sh: jnp.asarray(rng.integers(-120, 120, sh), jnp.int8)
    bf = lambda sh: jnp.asarray(rng.uniform(0.1, 2, sh), jnp.bfloat16)
    kv = _rand_target_kv(rng)
    ref, slot = _np_state(kv), 1

    swa = (i8((40, t_len, 2, 128)), i8((40, t_len, 2, 128)), bf((40, t_len, 2)), bf((40, t_len, 2)))
    glob = (i8((8, t_len, 2, 128)), i8((8, t_len, 2, 128)), bf((8, t_len, 2)), bf((8, t_len, 2)))
    conv = (bf((48, 3, 256)), bf((48, 3, 256)), bf((48, 3, HIDDEN_SIZE)), bf((48, 3, HIDDEN_SIZE)))
    kv = _apply_prefill_kv_updates(
        kv, jnp.int32(slot), start + jnp.arange(t_len, dtype=jnp.int32), jnp.int32(n_valid),
        jnp.asarray(_BLOCK_TABLE), *swa, *glob, *conv, use_pallas=False,
    )
    np_swa, np_glob = [np.asarray(a.astype(jnp.float32)) for a in swa], [np.asarray(a.astype(jnp.float32)) for a in glob]
    for j in range(n_valid):
        _ref_write_target(ref, slot, start + j, [a[:, j] for a in np_swa], [a[:, j] for a in np_glob])
    for name, c in zip(("k_conv", "v_conv", "attn_conv", "mlp_conv"), conv):
        ref[name][:, slot, :3], ref[name][:, slot, 3] = np.asarray(c.astype(jnp.float32)), 0
    _assert_state(kv, ref, f"prefill T={t_len} start={start} n_valid={n_valid}")

    # Plain-style Q=8 verify burst: rows 0/1 share slot 2 (row 1 fully rejected), row 2 wraps the ring at slot 1.
    slots, starts, accepted = [2, 2, 1], [1020, 1020, start + n_valid], [5, 0, 8]
    bsz, q_len = 3, 8
    swa_d = (i8((40, bsz, 2, q_len, 128)), i8((40, bsz, 2, q_len, 128)), bf((40, bsz, 2, q_len)), bf((40, bsz, 2, q_len)))
    glob_d = (i8((8, bsz * q_len, 2, 128)), i8((8, bsz * q_len, 2, 128)), bf((8, bsz * q_len, 2)), bf((8, bsz * q_len, 2)))
    conv_d = tuple(bf((48, bsz, 3, c)) for c in (256, 256, HIDDEN_SIZE, HIDDEN_SIZE))
    qpos = jnp.asarray(np.asarray(starts)[:, None] + np.arange(q_len)[None], jnp.int32)
    accept = jnp.asarray(np.arange(q_len)[None] < np.asarray(accepted)[:, None])
    kv, _, _ = _scatter_decode_state(
        kv, swa_d, glob_d, conv_d, jnp.asarray(slots, jnp.int32), qpos,
        jnp.asarray(np.tile(_BLOCK_TABLE[None], (bsz, 1))), accept, use_pallas=False,
    )
    for b in range(bsz):
        for q in range(accepted[b]):
            _ref_write_target(
                ref, slots[b], starts[b] + q,
                [np.asarray(a.astype(jnp.float32))[:, b, :, q] for a in swa_d],
                [np.asarray(a.astype(jnp.float32))[:, b * q_len + q] for a in glob_d],
            )
        if accepted[b]:
            for name, c in zip(("k_conv", "v_conv", "attn_conv", "mlp_conv"), conv_d):
                ref[name][:, slots[b], :3], ref[name][:, slots[b], 3] = np.asarray(c.astype(jnp.float32))[:, b], 0
    _assert_state(kv, ref, "masked duplicate-slot decode after prefill")


def _rand_dspark(rng):
    from torad_tpu.models.inkling2_mini.dspark_mtp import MiniDSparkKVCache, MiniDSparkWeights

    bf = lambda sh, s=1.0: jnp.asarray(rng.normal(0, s, sh), jnp.bfloat16)
    unused = dict.fromkeys(
        ("input_norm", "post_attn_norm", "qkv_proj", "o_proj", "q_norm", "k_norm", "gate_up_proj", "down_proj",
         "final_norm", "mask_embed", "markov_w1", "rnn_proj_w", "rnn_proj_b", "fold_weight", "fold_bias"),
    )
    dw = MiniDSparkWeights(
        dflare_norm=jnp.asarray(rng.uniform(0.5, 1.5, (3, HIDDEN_SIZE)), jnp.bfloat16),
        kv_ctx_proj=bf((3, 1, HIDDEN_SIZE, 512), 0.05),
        k_norm_ctx=jnp.asarray(rng.uniform(0.5, 1.5, (3, 128)), jnp.bfloat16),
        fuse_alpha=jnp.asarray(rng.dirichlet(np.ones(4), 4), jnp.float32),
        markov_dflare_norm=jnp.asarray(rng.uniform(0.5, 1.5, (HIDDEN_SIZE,)), jnp.bfloat16),
        **unused,
    )
    dkv = MiniDSparkKVCache(
        k_ctx_swa=bf((2, _SLOTS, 2, _RING, 128)), v_ctx_swa=bf((2, _SLOTS, 2, _RING, 128)),
        ctx_pos_swa=jnp.asarray(rng.integers(-5, 3000, (_SLOTS, _RING)), jnp.int32),
        k_pages_glob=jnp.asarray(rng.integers(-100, 100, (1, _PAGES, 2, PAGE_SIZE, 128)), jnp.int8),
        v_pages_glob=jnp.asarray(rng.integers(-100, 100, (1, _PAGES, 2, PAGE_SIZE, 128)), jnp.int8),
        k_scales_glob=jnp.asarray(rng.uniform(0.5, 1.5, (1, _PAGES, 2, 8, 128)), jnp.bfloat16),
        v_scales_glob=jnp.asarray(rng.uniform(0.5, 1.5, (1, _PAGES, 2, 8, 128)), jnp.bfloat16),
        last_f_rnn=bf((_SLOTS, HIDDEN_SIZE)),
    )
    return dw, dkv


def _commit_and_reference(dw, dkv, ref, taps, positions, slots, valid):
    """Run `dspark_commit_tp4` and replay the same accepted tokens one by one into `ref`."""
    from torad_tpu.models.inkling2_mini.dspark_mtp import (
        _mix_rmsnorm,
        dspark_commit_tp4,
        dspark_project_context_kv_tp4,
    )
    from torad_tpu.kernels.quantization.kv_tokens import quantize_kv_tokens

    bsz = taps.shape[0]
    log_pages = np.clip(np.asarray(positions) // PAGE_SIZE, 0, _PAGES - 1)
    new = dspark_commit_tp4(
        dw, dkv, taps, positions, jnp.asarray(slots, jnp.int32), valid,
        jnp.asarray(_BLOCK_TABLE[log_pages]), positions % PAGE_SIZE, use_pallas=False,
    )
    k_all, v_all = dspark_project_context_kv_tp4(dw, taps, positions, use_pallas=False)
    gk, gks, gv, gvs = quantize_kv_tokens(k_all[1], v_all[1], dtype=jnp.int8)
    f32 = lambda a: np.asarray(a.astype(jnp.float32))
    gk, gv = np.asarray(gk), np.asarray(gv)
    gks, gvs = f32(jnp.where(jnp.isfinite(gks), gks, 0)), f32(jnp.where(jnp.isfinite(gvs), gvs, 0))
    k_all, v_all, pos_np, valid_np = f32(k_all), f32(v_all), np.asarray(positions), np.asarray(valid)
    for b in range(bsz):
        for t in range(pos_np.shape[1]):
            if not valid_np[b, t]:
                continue
            p, s = int(pos_np[b, t]), slots[b]
            for idx, layer in ((0, 0), (1, 2)):
                ref["k_ctx_swa"][idx, s, :, p % _RING], ref["v_ctx_swa"][idx, s, :, p % _RING] = k_all[layer, b, t], v_all[layer, b, t]
            ref["ctx_pos_swa"][s, p % _RING] = p
            pg, off = _BLOCK_TABLE[p // PAGE_SIZE], p % PAGE_SIZE
            ref["k_pages_glob"][0, pg, :, off], ref["v_pages_glob"][0, pg, :, off] = gk[b, t], gv[b, t]
            ref["k_scales_glob"][0, pg, :, off >> 7, off & 127], ref["v_scales_glob"][0, pg, :, off >> 7, off & 127] = gks[b, t], gvs[b, t]
        if valid_np[b].any():
            last = int(np.max(np.where(valid_np[b])[0]))
            ref["last_f_rnn"][slots[b]] = f32(_mix_rmsnorm(taps[b, last][None], dw.fuse_alpha[3], dw.markov_dflare_norm)[0])
    return new


@pytest.mark.parametrize(("start", "n_valid"), [(1000, 1500), (3000, 700), (100, 1025)])
def test_dspark_commit_wide_prefill_then_plain_q1_then_masked_q8(start: int, n_valid: int):
    """T=2048 > ring prefill (windowed masked path) -> plain Q=1 (in-place kernel path) -> Q=8 with masked duplicate rows."""
    rng = np.random.default_rng(start * 7 + n_valid)
    dw, dkv = _rand_dspark(rng)
    ref = _np_state(dkv)
    taps = lambda b, t: jnp.asarray(rng.normal(0, 1, (b, t, 4, HIDDEN_SIZE)), jnp.bfloat16)
    arange = lambda starts, t: jnp.asarray(np.asarray(starts)[:, None] + np.arange(t)[None], jnp.int32)
    mask = lambda n, t: jnp.asarray(np.arange(t)[None] < np.asarray(n)[:, None])

    dkv = _commit_and_reference(dw, dkv, ref, taps(1, 2048), arange([start], 2048), [1], mask([n_valid], 2048))
    _assert_state(dkv, ref, f"wide prefill start={start} n_valid={n_valid}")

    end = start + n_valid
    dkv = _commit_and_reference(dw, dkv, ref, taps(1, 1), arange([end], 1), [1], mask([1], 1))
    _assert_state(dkv, ref, "plain Q=1 after wide prefill")

    # Slot 2 appears twice (second row fully rejected); slot 0 starts just before a ring/page wrap.
    dkv = _commit_and_reference(
        dw, dkv, ref, taps(3, 8), arange([1020, 1020, 2044], 8), [2, 2, 0], mask([5, 0, 8], 8),
    )
    _assert_state(dkv, ref, "masked duplicate-slot Q=8")
    dkv = _commit_and_reference(dw, dkv, ref, taps(1, 8), arange([end + 1], 8), [1], mask([3], 8))
    _assert_state(dkv, ref, "DSpark Q=8 after plain Q=1 in the same slot")


def test_dspark_swa_ring_inplace_kernel_matches_xla_scatter():
    """Small's aliased SWA kernel (interpret) == pure-JAX path for the unscaled BF16 DSpark ring, incl. `ctx_pos_swa`."""
    from torad_tpu.models.inkling2_mini.dspark_mtp import _dspark_swa_ring_inplace_update

    rng = np.random.default_rng(11)
    _, dkv = _rand_dspark(rng)
    bsz, t_len = 4, 4
    k_new = jnp.asarray(rng.normal(0, 1, (2, bsz, t_len, 2, 128)), jnp.bfloat16)
    v_new = jnp.asarray(rng.normal(0, 1, (2, bsz, t_len, 2, 128)), jnp.bfloat16)
    slots = jnp.asarray([2, 2, 1, 0], jnp.int32)
    positions = jnp.asarray(np.asarray([1022, 1022, 2047, 5])[:, None] + np.arange(t_len)[None], jnp.int32)
    valid = jnp.asarray(np.arange(t_len)[None] < np.asarray([4, 0, 3, 1])[:, None])  # row 1 masked duplicate of slot 2
    args = (dkv.k_ctx_swa, dkv.v_ctx_swa, dkv.ctx_pos_swa, k_new, v_new, slots, positions, valid)
    want = _dspark_swa_ring_inplace_update(*args, use_pallas=False)
    got = _dspark_swa_ring_inplace_update(*args, use_pallas=None, interpret=True)
    for w, g, name in zip(want, got, ("k_ctx_swa", "v_ctx_swa", "ctx_pos_swa")):
        assert np.array_equal(np.asarray(w.astype(jnp.float32)), np.asarray(g.astype(jnp.float32))), name


# ---------------------------------------------------------------------------
# 8. Pre-Rental Serving Admission, Multi-Wave Prefix Eviction, Canary & Binary Packaging Gates
# ---------------------------------------------------------------------------
def test_mini_prefix_cache_view_scheduler_multi_wave_and_warm_followup(shared_int8_bundle):
    """Verify `MiniLiveTPUEngine.prefix_cache` drives exact warm classification & multi-wave eviction."""
    from torad_tpu.scheduler.admission import (
        decompose_engine_page_pool_v3,
        estimate_cold_prefill_tokens_v3,
        estimate_required_new_pages_v3,
    )

    _, _, _, _, tp4 = shared_int8_bundle
    assert len(tp4._slots) == 0 and len(tp4._page_refcount) == 0
    # Cap `tp4` to 7 usable free pages (`max_pages_per_seq=4`) and `PREFILL_CHUNKS <= 1024` so CPU tests
    # reuse `shared_int8_bundle`'s `(1024, False)` and `(16, True)` graphs without compiling a multi-GB
    # 48-visit `2048`-token CPU graph, while a 3-page + 5-token `wave1` leaves page 1 without a snapshot
    # (exercising sibling branch promotion of page 1) and Wave 2 evicts all `wave1` unpinned entries!
    orig_free_pages = list(tp4._free_pages)
    tp4._free_pages[:] = orig_free_pages[:7]
    live = MiniLiveTPUEngine(tp4, max_context=4096, draft_depth=4, stop_token_ids=(1, 2, 3))
    live.PREFILL_CHUNKS = (16, 64, 256, 512, 1024)
    scheduler: LiveTPUv3Scheduler | None = None
    try:
        assert live.prefix_cache is not None
        assert live.prefix_cache.page_size == PAGE_SIZE

        # Pin a 1-page system prompt (1 non-evictable page; 6 usable free pages remain).
        sys_prompt = [10 + (i % 40) for i in range(PAGE_SIZE)]
        pin_h = live.pin_system_prompt_tokens(sys_prompt, name="sys")
        assert pin_h != b""
        free_u0, evict_0 = decompose_engine_page_pool_v3(live)
        assert (free_u0, evict_0) == (6, 0)

        # Wave 1: Run a 3-page + 5-token turn (`3077` tokens -> pages 2 & 3 snapshotted, page 1 unsnapshotted;
        # 3 full pages cached on close, 3 free unpinned).
        p_page1 = [20 + (i % 50) for i in range(PAGE_SIZE)]
        p_page2 = [30 + (i % 50) for i in range(PAGE_SIZE)]
        p_page3 = [40 + (i % 50) for i in range(PAGE_SIZE)]
        w1_prompt = p_page1 + p_page2 + p_page3 + [11, 12, 13, 14, 15]
        sess_w1 = live.begin_prefill("wave1", w1_prompt)
        assert 3 in sess_w1.snapshot_target_pages
        first_w1 = None
        while first_w1 is None:
            _, first_w1 = live.prefill_one_chunk("wave1", temperature=0.0)
            # While `wave1` is active, its pages MUST NOT be double-counted as evictable!
            fu_mid, ev_mid = decompose_engine_page_pool_v3(live)
            assert fu_mid + ev_mid <= 6
            assert ev_mid == 0
        live.close_session("wave1", commit_turn=True)

        # After `wave1` closes: 1 pinned sys page + 3 unpinned wave1 prefix pages + 3 free unpinned = 7 total!
        free_u1, evict_1 = decompose_engine_page_pool_v3(live)
        assert (free_u1, evict_1) == (3, 3)
        assert live.free_page_count == 6  # 3 free + 3 evictable (pinned page excluded)

        # Warm follow-up turn sharing `p_page1 + p_page2 + p_page3`: classified as 7 cold tokens & 1 required new page!
        followup_prompt = p_page1 + p_page2 + p_page3 + [41, 42, 43, 44, 45, 46, 47]
        assert estimate_cold_prefill_tokens_v3(live.prefix_cache, followup_prompt) == 7
        assert estimate_required_new_pages_v3(followup_prompt, prefix_cache=live.prefix_cache) == 1

        # Sibling branching after `p_page1`: `plan_prefix_replay_and_snapshot_targets` promotes unsnapshotted page 1!
        branch_prompt = p_page1 + [50 + (i % 40) for i in range(PAGE_SIZE)] + [61, 62, 63]
        sess_br = live.begin_prefill("branch", branch_prompt)
        assert 1 in sess_br.snapshot_target_pages
        live.close_session("branch", commit_turn=False)

        # End-to-end `LiveTPUv3Scheduler` multi-wave test:
        # If this test is invoked standalone via `-k`, ensure `(1, 4, "greedy")` DSpark decode is already
        # compiled before starting the scheduler's request-queue timeout window.
        if (1, 4, "greedy", tp4.stop_token_ids) not in tp4._dspark_fns:
            s_warm_ds = tp4.allocate_slot()
            try:
                tp4.prefill_chunk(s_warm_ds, [10] * 16, return_logits=True, bucket_width=16)
                tp4.dspark_decode_step([s_warm_ds], [10], draft_depth=4)
            finally:
                tp4.free_slot(s_warm_ds)

        # Wave 2a (warm follow-up) hits 3072 cached tokens; Wave 2b + 2c (two 3-page unrelated cold turns = 6 pages
        # needed while only 3 unpinned free pages exist!) succeed by evicting all `wave1` unpinned entries without
        # disturbing the pinned system prompt!
        # One 1,024-token 48-visit chunk takes about 95 s on a 10-core CPU box, and the two cold turns
        # need four of them before the first finishes. The wait only has to end a genuine hang.
        _QUEUE_WAIT_S = 1800.0
        tokenizer = _make_mini_test_tokenizer(128)
        scheduler = LiveTPUv3Scheduler(
            live,
            tokenizer,
            use_dspark=True,
            max_batch_size=4,
            prefill_token_budget=PAGE_SIZE,
            idle_prefill_token_budget=PAGE_SIZE,
        )
        _, q_warm = scheduler.submit(followup_prompt, max_tokens=2, temperature=0.0, top_p=1.0)
        done_warm = None
        while True:
            item = q_warm.get(timeout=_QUEUE_WAIT_S)
            if item.get("done") or item.get("error"):
                done_warm = item
                break
        assert done_warm is not None and "error" not in done_warm
        assert done_warm["cached_tokens"] == 3 * PAGE_SIZE

        w1_hashes = set(live._prefix_entries.keys()) - {pin_h}
        assert len(w1_hashes) == 2

        cold_a = (
            [70 + (i % 40) for i in range(PAGE_SIZE)]
            + [75 + (i % 40) for i in range(PAGE_SIZE)]
            + [81, 82, 83, 84]
        )
        cold_b = (
            [80 + (i % 40) for i in range(PAGE_SIZE)]
            + [85 + (i % 40) for i in range(PAGE_SIZE)]
            + [91, 92, 93, 94]
        )
        live.peak_resident = 0
        # Enqueue two 3-page cold turns (`3 + 3 = 6` unpinned pages, plus 1 pinned = 7 of 7 pages)
        # atomically before the next scheduler tick so both admit concurrently (`peak_resident >= 2`)
        # and MUST evict both `wave1` unpinned snapshots while reusing `shared_int8_bundle`'s warm 1024/16 graphs.
        with live._exec_lock:
            _, qa = scheduler.submit(cold_a, max_tokens=1, temperature=0.0, top_p=1.0)
            _, qb = scheduler.submit(cold_b, max_tokens=1, temperature=0.0, top_p=1.0)
        for q in (qa, qb):
            while True:
                item = q.get(timeout=_QUEUE_WAIT_S)
                if item.get("done") or item.get("error"):
                    assert "error" not in item, f"Unexpected scheduler error: {item}"
                    break
        assert live.peak_resident >= 2
        assert not (w1_hashes & set(live._prefix_entries.keys()))
        # Pinned system prompt entry survived capacity eviction!
        assert pin_h in live._prefix_entries and live._prefix_entries[pin_h].pinned is True
    finally:
        if scheduler is not None:
            scheduler.stop()
        for sid in list(live.sessions):
            live.close_session(sid, commit_turn=False)
        for entry in list(live._prefix_entries.values()):
            tp4.unpin_pages(entry.phys_pages)
        live._prefix_entries.clear()
        live._sync_prefix_cache_view()
        assert len(tp4._slots) == 0 and len(tp4._page_refcount) == 0
        tp4._free_pages[:] = orig_free_pages


def test_mini_zero_live_compile_on_1token_canary_when_prefill_warm(shared_int8_bundle, monkeypatch):
    """When serving prefill buckets are warm, 1-token canary probes MUST reuse warm prefill (0 `_get_decode_fn`)."""
    _, _, _, _, tp4 = shared_int8_bundle
    live = MiniLiveTPUEngine(tp4, max_context=4096, draft_depth=4, stop_token_ids=(1, 2, 3))

    # Populate `_compiled_prefill` with the already-traced 1024 prefill fn while ensuring `_decode_fns` is empty.
    pf_fn = tp4._get_prefill_fn(PAGE_SIZE, True)
    orig_compiled = dict(tp4._compiled_prefill)
    orig_decode = dict(tp4._decode_fns)
    tp4._compiled_prefill[(PAGE_SIZE, True, tp4.has_dspark)] = pf_fn
    tp4._decode_fns.clear()
    try:
        def _forbid_live_compile(*args, **kwargs):
            raise AssertionError(f"Unexpected live compile triggered: {args} {kwargs}")

        monkeypatch.setattr(tp4, "_get_decode_fn", _forbid_live_compile)
        monkeypatch.setattr(tp4, "_get_prefill_fn", _forbid_live_compile)
        probe = live.run_numerical_canary_probe([7], top_k=4)
        assert probe is not None and not probe[2] and probe[3] > 0.0
    finally:
        tp4._compiled_prefill.clear()
        tp4._compiled_prefill.update(orig_compiled)
        tp4._decode_fns.clear()
        tp4._decode_fns.update(orig_decode)


def test_mini_all_greedy_batch_uses_warm_stochastic_program_instead_of_live_compile():
    """With stochastic-only warmup, an all-temperature-0 batch must land on a warm program."""
    import types

    eng = MiniLiveTPUEngine.__new__(MiniLiveTPUEngine)
    eng.max_slots = 4
    eng.draft_depth = 7
    eng.batch_draft_depths = {1: 7, 2: 7, 4: 7}
    warm = {(1, 7, "stochastic"), (2, 7, "stochastic"), (4, 7, "stochastic")}
    eng.tp4 = types.SimpleNamespace(
        has_dspark=True,
        is_dspark_warm=lambda b, k, mode="greedy": (int(b), int(k), str(mode)) in warm,
    )
    assert eng._resolve_decode_bucket(2, dspark=True, stochastic_mode="greedy") == 2
    warm.clear()
    warm.add((4, 7, "stochastic"))
    assert eng._resolve_decode_bucket(2, dspark=True, stochastic_mode="greedy") == 4
    warm.add((2, 7, "greedy"))
    assert eng._resolve_decode_bucket(2, dspark=True, stochastic_mode="greedy") == 2


def test_mini_build_binary_inventory_covers_every_runtime_module():
    """Every non-test module under `src/torad_tpu/models/inkling2_mini/` must be compiled into `torad-tpu-serve`."""
    from tools.build_binary import _collect_module_targets

    repo_root = Path(__file__).resolve().parents[2]
    listed = {
        t.source_path.relative_to(repo_root).as_posix()
        for t in _collect_module_targets(repo_root)
        if t.source_path is not None
    }
    mini_runtime_py = {
        p.relative_to(repo_root).as_posix()
        for p in (repo_root / "src" / "torad_tpu" / "models" / "inkling2_mini").rglob("*.py")
        if "/tests/" not in p.as_posix()
    }
    assert mini_runtime_py
    assert mini_runtime_py - listed == set()


def test_mini_async_lookahead_pipeline_and_stop_guard(shared_int8_bundle):
    """Verify MiniLiveTPUEngine's 6 async lookahead hooks, on-device EOS guard, and LiveTPUv3Scheduler pipelining."""
    _, _, _, _, tp4 = shared_int8_bundle
    orig_stops = tp4.stop_token_ids
    prompt = [5, 11, 17, 23, 29]

    try:
        # 1. Synchronous reference sequence (greedy tokens after first token).
        live_ref = MiniLiveTPUEngine(tp4, max_context=4096, draft_depth=4, stop_token_ids=(), use_prefix_cache=False)
        try:
            tok0 = live_ref.prefill("ref-plain", prompt, temperature=0.0)
            ref_plain = [tok0]
            for _ in range(3):
                ref_plain.append(live_ref.decode_step_plain(["ref-plain"], [ref_plain[-1]], force_true_plain=True)[0])
            live_ref.close_session("ref-plain", commit_turn=False)

            tok0_ds = live_ref.prefill("ref-ds", prompt, temperature=0.0)
            ref_ds = [tok0_ds]
            for _ in range(2):
                em = live_ref.decode_step_dspark(["ref-ds"], [ref_ds[-1]])[0]
                ref_ds.extend(em)
            live_ref.close_session("ref-ds", commit_turn=False)
        finally:
            for sid in list(live_ref.sessions):
                live_ref.close_session(sid, commit_turn=False)

        # 2. Chained async plain (`submit_plain_step` -> `submit_plain_step_from_meta` -> `commit_plain_materialized`).
        live_async = MiniLiveTPUEngine(
            tp4,
            max_context=4096,
            draft_depth=4,
            stop_token_ids=(ref_plain[1],),
            use_prefix_cache=False,
        )
        try:
            # 2a. Plain chaining without hitting stop (ignore_eos=True) matches sync ref token-for-token.
            t0 = live_async.prefill("async-plain", prompt, temperature=0.0)
            sig_p, tok1_dev, meta1_dev = live_async.submit_plain_step(
                ["async-plain"], [t0], ignore_eos=[True], force_true_plain=True,
            )
            tok2_dev, meta2_dev = live_async.submit_plain_step_from_meta(sig_p, meta1_dev)
            tok3_dev, _ = live_async.submit_plain_step_from_meta(sig_p, meta2_dev)
            p1, p2, p3 = int(np.asarray(tok1_dev)[0]), int(np.asarray(tok2_dev)[0]), int(np.asarray(tok3_dev)[0])
            live_async.commit_plain_materialized(["async-plain"], [t0], [(p1,)])
            live_async.commit_plain_materialized(["async-plain"], [p1], [(p2,)])
            live_async.commit_plain_materialized(["async-plain"], [p2], [(p3,)])
            assert [t0, p1, p2, p3] == ref_plain
            assert len(live_async.sessions["async-plain"].token_ids) == len(prompt) + 3
            assert tp4.slot_position(live_async.sessions["async-plain"].slot_id) == len(prompt) + 3
            live_async.close_session("async-plain", commit_turn=False)

            # 2b. On-device stop guard: when `ref_plain[1]` is in `stop_token_ids` and `ignore_eos=False`,
            # `next_meta_dev[:, _VALID]` MUST be cleared to 0 on BOTH plain and DSpark steps!
            t0_stop = live_async.prefill("async-stop", prompt, temperature=0.0)
            _, tok1_s, meta1_s = live_async.submit_plain_step(
                ["async-stop"], [t0_stop], ignore_eos=[False], force_true_plain=True,
            )
            assert int(np.asarray(tok1_s)[0]) == ref_plain[1]
            assert int(np.asarray(meta1_s)[0, 3]) == 0
            live_async.close_session("async-stop", commit_turn=False)

            t0_dstop = live_async.prefill("async-dstop", prompt, temperature=0.0)
            _, _, _, dmeta1_s = live_async.submit_dspark_step(
                ["async-dstop"], [t0_dstop], ignore_eos=[False],
            )
            assert int(np.asarray(dmeta1_s)[0, 3]) == 0
            live_async.close_session("async-dstop", commit_turn=False)
        finally:
            for sid in list(live_async.sessions):
                live_async.close_session(sid, commit_turn=False)

        # 2c. Chained async DSpark (`submit_dspark_step` -> `submit_dspark_step_from_meta`) with stop tokens cleared.
        live_ds = MiniLiveTPUEngine(tp4, max_context=4096, draft_depth=4, stop_token_ids=(), use_prefix_cache=False)
        try:
            t0_d = live_ds.prefill("async-ds", prompt, temperature=0.0)
            sig_d, em1_dev, cnt1_dev, md1_dev = live_ds.submit_dspark_step(["async-ds"], [t0_d])
            em2_dev, cnt2_dev, _ = live_ds.submit_dspark_step_from_meta(sig_d, md1_dev)
            em1_np, cnt1_np = np.asarray(em1_dev, np.int32), np.asarray(cnt1_dev, np.int32)
            em2_np, cnt2_np = np.asarray(em2_dev, np.int32), np.asarray(cnt2_dev, np.int32)
            row1 = tuple(int(x) for x in em1_np[0, : int(cnt1_np[0])])
            row2 = tuple(int(x) for x in em2_np[0, : int(cnt2_np[0])])
            live_ds.commit_dspark_materialized(["async-ds"], [t0_d], [row1], b_pad=sig_d.b_pad)
            live_ds.commit_dspark_materialized(["async-ds"], [row1[-1]], [row2], b_pad=sig_d.b_pad)
            assert [t0_d, *row1, *row2] == ref_ds
            assert tp4.slot_position(live_ds.sessions["async-ds"].slot_id) == len(prompt) + len(row1) + len(row2)
            live_ds.close_session("async-ds", commit_turn=False)

            # 2d. Real LiveTPUv3Scheduler enables async pipelining (`_supports_async_pipeline is True`)
            # and dispatches chained lookahead steps across a multi-step generation!
            tokenizer = _make_mini_test_tokenizer(128)
            scheduler = LiveTPUv3Scheduler(
                live_ds,
                tokenizer,
                use_dspark=True,
                max_batch_size=4,
            )
            try:
                assert scheduler._supports_async_pipeline is True
                # With draft_depth=4 (verify_q=5), lookahead requires rem >= 2*verify_q = 10 after first_tok.
                _, out_q = scheduler.submit(prompt, max_tokens=16, temperature=0.0, top_p=1.0)
                while True:
                    item = out_q.get(timeout=300.0)
                    if item.get("done") or item.get("error"):
                        assert "error" not in item, f"Scheduler error: {item}"
                        break
                pstats = scheduler._pipeline.stats()
                assert pstats["lookahead_dispatches"] >= 1, f"Expected async lookahead dispatches, got {pstats}"
                assert pstats["steps_pipelined"] >= 2, f"Expected pipelined steps, got {pstats}"
            finally:
                scheduler.stop()
        finally:
            for sid in list(live_ds.sessions):
                live_ds.close_session(sid, commit_turn=False)
    finally:
        tp4.stop_token_ids = orig_stops


def test_mini_parallel_warmup_waves_and_quiesce(monkeypatch):
    """Parallel warmup runs wave tasks concurrently, defaults to lean stochastic-only, and honors cache quiesce."""
    import threading
    import time
    import types

    monkeypatch.delenv("TORAD_MINI_WARMUP_BOTH_MODES", raising=False)
    monkeypatch.delenv("TORAD_MINI_WARMUP_GREEDY_ONLY", raising=False)

    compiled: list[tuple[object, ...]] = []
    lock = threading.Lock()
    in_flight = 0
    max_concurrent = 0
    wave_entered = threading.Event()
    release_wave = threading.Event()
    gate_first_wave = True

    def _record_compile(tag: tuple[object, ...]) -> None:
        nonlocal in_flight, max_concurrent
        with lock:
            in_flight += 1
            max_concurrent = max(max_concurrent, in_flight)
            compiled.append(tag)
            if in_flight >= 2:
                wave_entered.set()
        if gate_first_wave:
            release_wave.wait(timeout=2.0)
        with lock:
            in_flight -= 1

    eng = MiniLiveTPUEngine.__new__(MiniLiveTPUEngine)
    eng.devices = []
    eng.max_slots = 4
    eng.draft_depth = 7
    eng.batch_draft_depths = {1: 7, 2: 7, 4: 7}
    eng._exec_lock = threading.RLock()
    eng._compile_lock = threading.RLock()
    eng._compile_cond = threading.Condition(eng._compile_lock)
    eng._warmup_waves = 0
    eng._compiles_in_flight = 0
    eng._compile_quiesce_waiters = 0
    eng._cached_hbm_gib = 0.0
    eng._last_hbm_refresh = 0.0
    eng.tp4 = types.SimpleNamespace(
        has_dspark=True,
        compile_prefill=lambda w, return_logits=True: _record_compile(("prefill", int(w), bool(return_logits))),
        compile_dspark=lambda b, k, mode="greedy": _record_compile(("dspark", int(b), int(k), str(mode))),
        compile_plain_sampled=lambda b: _record_compile(("plain", int(b))),
    )

    waves_done = 0

    def _on_wave() -> None:
        nonlocal waves_done
        waves_done += 1

    quiesce_events: list[str] = []

    def _run_warmup() -> None:
        eng.warmup_shapes(tier="essential", max_compile_workers=4, run_dummy_exec=False, on_wave_done=_on_wave)

    t_warm = threading.Thread(target=_run_warmup)
    t_warm.start()
    assert wave_entered.wait(timeout=2.0), "Expected >= 2 concurrent compile workers in essential wave"

    # A cache snapshot caller arriving mid-wave must wait for the wave to drain before entering!
    def _run_quiesce() -> None:
        with eng.quiesce_compiles_for_cache_snapshot(timeout_s=None) as ok:
            assert ok is True
            assert eng._warmup_waves == 0 and eng._compiles_in_flight == 0
            quiesce_events.append("quiesced")

    t_q = threading.Thread(target=_run_quiesce)
    t_q.start()
    time.sleep(0.05)
    assert quiesce_events == []  # Still blocked until in-flight wave completes.
    release_wave.set()
    t_warm.join(timeout=5.0)
    t_q.join(timeout=5.0)
    assert not t_warm.is_alive() and not t_q.is_alive()
    assert quiesce_events == ["quiesced"]
    assert max_concurrent >= 2
    assert waves_done == 1

    # Lean default compiles ONLY `stochastic` DSpark (zero redundant `greedy` shapes).
    dspark_compiled = [c for c in compiled if c[0] == "dspark"]
    assert dspark_compiled and all(c[3] == "stochastic" for c in dspark_compiled)
    assert set(dspark_compiled) == {("dspark", 1, 7, "stochastic"), ("dspark", 4, 7, "stochastic")}

    # Verify env overrides (`TORAD_MINI_WARMUP_GREEDY_ONLY` and `TORAD_MINI_WARMUP_BOTH_MODES`).
    gate_first_wave = False
    compiled.clear()
    monkeypatch.setenv("TORAD_MINI_WARMUP_GREEDY_ONLY", "1")
    eng.warmup_shapes(tier="essential", max_compile_workers=2, run_dummy_exec=False)
    assert {c[3] for c in compiled if c[0] == "dspark"} == {"greedy"}

    compiled.clear()
    monkeypatch.delenv("TORAD_MINI_WARMUP_GREEDY_ONLY")
    monkeypatch.setenv("TORAD_MINI_WARMUP_BOTH_MODES", "1")
    eng.warmup_shapes(tier="essential", max_compile_workers=2, run_dummy_exec=False)
    assert {c[3] for c in compiled if c[0] == "dspark"} == {"greedy", "stochastic"}
