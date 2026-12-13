"""Unit tests for the real-silicon v3 W4A8 MoE, BlockSpec attention, R2 GGML dequant, & Inkling2 chat format."""

from __future__ import annotations

import json
import math
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.support.engines import NoPrefillReservations
from torad_tpu.kernels.attention.dispatch import (
    BLOCKSPEC_PAGE_SIZE,
    chunked_prefill_attention_v3,
    global_paged_attention_v3,
    quantize_kv_tokens,
    scatter_global_kv_pages,
    swa_ring_attention_v3,
)
from torad_tpu.kernels.moe.w4a8 import (
    W4A8ExpertWeights,
    moe_ep4_w4a8_forward,
    quantize_w4a8_jax,
    quantize_w8a8_dense_jax,
    situ_activation,
    w4a8_moe_down_rw_pallas,
    w4a8_moe_down_rw_ref,
    w4a8_moe_gate_up_situ_pallas,
    w4a8_moe_gate_up_situ_ref,
    w8a8_dense_linear,
)
from torad_tpu.models.inkling2_small.loader.ggml_dequant import (
    GGMLType,
    dequantize_q3_k,
    dequantize_q4_k,
    dequantize_q5_k,
    dequantize_q6_k,
)
from torad_tpu.models.inkling2_small.loader.gguf_stream_loader import (
    _dequant_q3_k_jax,
    _dequant_q4_k_jax,
    _dequant_q5_k_jax,
    _dequant_q6_k_jax,
    _split_ggml_blocks_np,
)
from torad_tpu.models.inkling2_small.chat import (
    Inkling2StreamParser,
    render_inkling2_prompt,
)


def test_w8a8_dense_linear_accuracy():
    rng = np.random.default_rng(0)
    w = jnp.asarray(rng.normal(0, 0.05, (384, 256)), dtype=jnp.float32)
    x = jnp.asarray(rng.normal(0, 0.5, (4, 384)), dtype=jnp.bfloat16)
    qw = quantize_w8a8_dense_jax(w)
    got = w8a8_dense_linear(x, qw).astype(jnp.float32)
    ref = jnp.dot(x.astype(jnp.float32), w)
    cos = float(jnp.sum(got * ref) / (jnp.linalg.norm(got) * jnp.linalg.norm(ref)))
    assert cos > 0.9995, f"W8A8 dense cosine too low: {cos}"


def test_w4a8_moe_ep4_forward_parity():
    rng = np.random.default_rng(1)
    e_total, k_dim, i_dim, d_dim = 16, 192, 192, 192
    e_loc = e_total // 4
    wg = jnp.asarray(rng.normal(0, 0.05, (e_total, k_dim, i_dim)), dtype=jnp.float32)
    wu = jnp.asarray(rng.normal(0, 0.05, (e_total, k_dim, i_dim)), dtype=jnp.float32)
    wd = jnp.asarray(rng.normal(0, 0.05, (e_total, i_dim, d_dim)), dtype=jnp.float32)

    wg_i4, wg_sc = quantize_w4a8_jax(wg, group_size=96)
    wu_i4, wu_sc = quantize_w4a8_jax(wu, group_size=96)
    wd_i4, wd_sc = quantize_w4a8_jax(wd, group_size=96)

    n_tok = 6
    x = jnp.asarray(rng.normal(0, 0.4, (n_tok, k_dim)), dtype=jnp.bfloat16)
    topk_ids = jnp.asarray(rng.integers(0, e_total, (n_tok, 4)), dtype=jnp.int32)
    topk_w = jnp.asarray(rng.uniform(0.1, 1.0, (n_tok, 4)), dtype=jnp.float32)

    # Sum across 4 EP shards (simulating lax.psum)
    total_out = jnp.zeros((n_tok, d_dim), dtype=jnp.float32)
    for rank in range(4):
        lo, hi = rank * e_loc, (rank + 1) * e_loc
        shard_w = W4A8ExpertWeights(
            w_gate_i4=wg_i4[lo:hi], w_gate_sc=wg_sc[lo:hi],
            w_up_i4=wu_i4[lo:hi], w_up_sc=wu_sc[lo:hi],
            w_down_i4=wd_i4[lo:hi], w_down_sc=wd_sc[lo:hi],
        )
        part = moe_ep4_w4a8_forward(
            x, topk_ids, topk_w, shard_w,
            chip_rank=rank, group_size=96, max_tiles=8, axis_name=None, use_pallas=False,
        )
        total_out = total_out + part.astype(jnp.float32)

    # Compare against exact FP32 MoE reference
    ref_out = jnp.zeros((n_tok, d_dim), dtype=jnp.float32)
    for t in range(n_tok):
        for k in range(4):
            e = int(topk_ids[t, k])
            g = jnp.dot(x[t].astype(jnp.float32), wg[e])
            u = jnp.dot(x[t].astype(jnp.float32), wu[e])
            h = situ_activation(g, u)
            ref_out = ref_out.at[t].add(jnp.dot(h, wd[e]) * float(topk_w[t, k]))

    cos = float(jnp.sum(total_out * ref_out) / (jnp.linalg.norm(total_out) * jnp.linalg.norm(ref_out)))
    # 3 chained W4A8 int4 matmuls (gate, up, down) have ~0.994^3 ≈ 0.982 theoretical cosine vs FP32
    assert cos > 0.980, f"EP=4 W4A8 MoE cosine vs FP32 ref too low: {cos}"


def test_global_paged_attention_v3_exact_vs_dense_with_relbias_and_sink():
    """Verify Far BlockSpec + Near RelBias + Attention Sink matches dense attention to <2e-2."""
    rng = np.random.default_rng(2)
    bsz, q_len, h_q, h_kv, hd = 2, 4, 12, 2, 128
    seq_len = 2500  # spans 3 pages of 1024 -> 1 far page + 2 near pages!
    num_pages = 8

    k_dense = jnp.asarray(rng.normal(0, 0.3, (bsz, seq_len, h_kv, hd)), dtype=jnp.bfloat16)
    v_dense = jnp.asarray(rng.normal(0, 0.3, (bsz, seq_len, h_kv, hd)), dtype=jnp.bfloat16)
    q = jnp.asarray(rng.normal(0, 0.3, (bsz, q_len, h_q, hd)), dtype=jnp.bfloat16)
    r = jnp.asarray(rng.normal(0, 0.2, (bsz, q_len, h_q, 16)), dtype=jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(0, 0.5, (bsz, q_len, h_q)), dtype=jnp.bfloat16)
    rel_w = jnp.asarray(rng.normal(0, 0.1, (1024, 16)), dtype=jnp.bfloat16)

    k_pages = jnp.zeros((num_pages, h_kv, BLOCKSPEC_PAGE_SIZE, hd), dtype=jnp.int8)
    v_pages = jnp.zeros((num_pages, h_kv, BLOCKSPEC_PAGE_SIZE, hd), dtype=jnp.int8)
    k_scales = jnp.zeros((num_pages, h_kv, 8, BLOCKSPEC_PAGE_SIZE), dtype=jnp.bfloat16)
    v_scales = jnp.zeros((num_pages, h_kv, 8, BLOCKSPEC_PAGE_SIZE), dtype=jnp.bfloat16)

    bt = np.zeros((bsz, 4), dtype=np.int32)
    for b in range(bsz):
        bt[b, :3] = [b * 3 + 1, b * 3 + 2, b * 3 + 3]
        phys = jnp.asarray([bt[b, p // BLOCKSPEC_PAGE_SIZE] for p in range(seq_len)], dtype=jnp.int32)
        offs = jnp.asarray([p % BLOCKSPEC_PAGE_SIZE for p in range(seq_len)], dtype=jnp.int32)
        k_pages, v_pages, k_scales, v_scales = scatter_global_kv_pages(
            k_pages, v_pages, k_scales, v_scales, k_dense[b], v_dense[b], phys, offs
        )

    q_pos = jnp.broadcast_to(jnp.arange(seq_len - q_len, seq_len, dtype=jnp.int32)[None, :], (bsz, q_len))
    seq_lens = jnp.full((bsz,), seq_len, dtype=jnp.int32)

    got = global_paged_attention_v3(
        q, r, sinks, rel_w, k_pages, v_pages, k_scales, v_scales,
        jnp.asarray(bt), q_pos, seq_lens, num_splits=4, use_pallas=False,
    ).astype(jnp.float32)

    # Exact dense reference with bounded relative bias + sink
    g_ratio = h_q // h_kv
    k_rep = jnp.repeat(k_dense.astype(jnp.float32), g_ratio, axis=2)
    v_rep = jnp.repeat(v_dense.astype(jnp.float32), g_ratio, axis=2)
    rel_tab = jnp.pad(
        jnp.einsum("bqhr,dr->bqhd", r.astype(jnp.float32), rel_w.astype(jnp.float32)),
        ((0, 0), (0, 0), (0, 0), (0, 1)),
    )
    k_idx = jnp.arange(seq_len, dtype=jnp.int32)
    dist = q_pos[:, :, None] - k_idx[None, None, :]  # (B, Q, S)
    rel_i = jnp.where((dist >= 0) & (dist < 1024), dist, 1024)
    rb = jnp.take_along_axis(rel_tab, rel_i[:, :, None, :], axis=-1)  # (B, Q, H_q, S)
    logits = jnp.einsum("bqhd,bkhd->bqhk", q.astype(jnp.float32), k_rep) / math.sqrt(hd) + rb
    logits = jnp.where((dist >= 0)[:, :, None, :], logits, -1e30)
    m = jnp.maximum(jnp.max(logits, axis=-1), sinks.astype(jnp.float32))
    p = jnp.where((dist >= 0)[:, :, None, :], jnp.exp(logits - m[..., None]), 0.0)
    l_sum = jnp.sum(p, axis=-1) + jnp.exp(sinks.astype(jnp.float32) - m)
    ref = jnp.einsum("bqhk,bkhd->bqhd", p, v_rep) / l_sum[..., None]

    max_diff = float(jnp.max(jnp.abs(got - ref)))
    assert max_diff < 0.02, f"Global paged attention v3 max_diff={max_diff}"


def test_tpu_ggml_dequant_bit_exact():
    rng = np.random.default_rng(11)
    for t, sz, cpu_fn, jax_fn in [
        (GGMLType.Q3_K, 110, dequantize_q3_k, _dequant_q3_k_jax),
        (GGMLType.Q4_K, 144, dequantize_q4_k, _dequant_q4_k_jax),
        (GGMLType.Q5_K, 176, dequantize_q5_k, _dequant_q5_k_jax),
        (GGMLType.Q6_K, 210, dequantize_q6_k, _dequant_q6_k_jax),
    ]:
        raw = bytearray(rng.integers(0, 256, size=(16 * sz,), dtype=np.uint8).tobytes())
        if t in (GGMLType.Q3_K, GGMLType.Q6_K):
            for i in range(16):
                raw[i * sz + sz - 2 : i * sz + sz] = np.float16(0.05).tobytes()
        else:
            for i in range(16):
                raw[i * sz : i * sz + 2] = np.float16(0.05).tobytes()
                raw[i * sz + 2 : i * sz + 4] = np.float16(0.02).tobytes()
        ref = cpu_fn(raw)
        got = np.asarray(jax_fn(*_split_ggml_blocks_np(raw, int(t))))
        assert float(np.max(np.abs(ref - got))) < 1e-6


def test_inkling2_chat_format_and_stream_parser():
    msgs = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Check files."},
    ]
    prompt = render_inkling2_prompt(msgs, reasoning_effort="max")
    assert "<|message_system|><|content_text|>Be brief.<|end_message|>" in prompt
    assert "<|message_system|><|content_text|>Thinking effort level: 0.99<|end_message|>" in prompt
    assert prompt.endswith("<|message_user|><|content_text|>Check files.<|end_message|>")

    raw_out = (
        "<|message_model|><|content_thinking|>Thinking...<|end_message|>"
        "<|message_model|><|content_text|>Done.<|end_message|>"
        '<|message_model|>Read<|content_invoke_tool_json|>{"name":"Read","args":{"path":"a.py"}}<|end_message|>'
        "<|content_model_end_sampling|>"
    )
    for chunk in (1, 2, 3, 7, len(raw_out)):
        p = Inkling2StreamParser()
        r_s, c_s, tcs = "", "", []
        for i in range(0, len(raw_out), chunk):
            d = p.feed(raw_out[i : i + chunk])
            r_s += d.reasoning_delta
            c_s += d.content_delta
            tcs.extend(d.tool_calls)
        assert r_s == "Thinking..."
        assert c_s == "Done."
        assert len(tcs) == 1 and tcs[0]["function"]["name"] == "Read"
        assert json.loads(tcs[0]["function"]["arguments"]) == {"path": "a.py"}
        assert p.stopped


def test_swa_ring_attention_v3_visible_window_matches_full_ring():
    """Verify visible-window SWA slicing (`1024`/`1032` from `2048` ring) matches full-ring reference."""
    rng = np.random.default_rng(21)
    bsz, h_q, h_kv, hd = 2, 12, 2, 128
    w_full = 2048
    s_win = 1024

    for q_len, start_positions in [(1, [2500, 5]), (8, [2500, 0])]:
        q = jnp.asarray(rng.normal(0, 0.3, (bsz, q_len, h_q, hd)), dtype=jnp.bfloat16)
        r = jnp.asarray(rng.normal(0, 0.2, (bsz, q_len, h_q, 16)), dtype=jnp.bfloat16)
        sinks = jnp.asarray(rng.normal(0, 0.4, (bsz, q_len, h_q)), dtype=jnp.bfloat16)
        rel_w = jnp.asarray(rng.normal(0, 0.1, (1024, 16)), dtype=jnp.bfloat16)

        k_ring = np.zeros((bsz, h_kv, w_full, hd), dtype=np.int8)
        v_ring = np.zeros((bsz, h_kv, w_full, hd), dtype=np.int8)
        k_sc = np.ones((bsz, h_kv, w_full), dtype=np.float32) * 0.01
        v_sc = np.ones((bsz, h_kv, w_full), dtype=np.float32) * 0.01
        ring_pos = np.full((bsz, w_full), -1, dtype=np.int32)
        q_pos = np.zeros((bsz, q_len), dtype=np.int32)

        for b, p0 in enumerate(start_positions):
            q_pos[b] = np.arange(p0, p0 + q_len, dtype=np.int32)
            lo = max(0, p0 - 1500)
            for p in range(lo, p0 + q_len):
                slot = p & (w_full - 1)
                ring_pos[b, slot] = p
                k_ring[b, :, slot, :] = rng.integers(-60, 60, size=(h_kv, hd), dtype=np.int8)
                v_ring[b, :, slot, :] = rng.integers(-60, 60, size=(h_kv, hd), dtype=np.int8)

        got = swa_ring_attention_v3(
            q, r, sinks, rel_w,
            jnp.asarray(k_ring), jnp.asarray(v_ring),
            jnp.asarray(k_sc, dtype=jnp.bfloat16), jnp.asarray(v_sc, dtype=jnp.bfloat16),
            jnp.asarray(ring_pos), jnp.asarray(q_pos),
            sliding_window=s_win,
        ).astype(jnp.float32)

        g_ratio = h_q // h_kv
        k_f = (jnp.asarray(k_ring, dtype=jnp.bfloat16) * jnp.asarray(k_sc, dtype=jnp.bfloat16)[..., None]).astype(jnp.float32)
        v_f = (jnp.asarray(v_ring, dtype=jnp.bfloat16) * jnp.asarray(v_sc, dtype=jnp.bfloat16)[..., None]).astype(jnp.float32)
        k_rep = jnp.repeat(k_f, g_ratio, axis=1)
        v_rep = jnp.repeat(v_f, g_ratio, axis=1)
        rel_tab = jnp.pad(
            jnp.einsum("bqhr,dr->bqhd", r.astype(jnp.float32), rel_w.astype(jnp.float32)),
            ((0, 0), (0, 0), (0, 0), (0, 1)),
        )
        rp = jnp.asarray(ring_pos)
        qp = jnp.asarray(q_pos)
        dist = qp[:, :, None] - rp[:, None, :]
        valid = (rp[:, None, :] >= 0) & (dist >= 0) & (dist < s_win)
        rel_i = jnp.where(valid, dist, 1024)
        rb = jnp.take_along_axis(rel_tab, rel_i[:, :, None, :], axis=-1)
        logits = jnp.einsum("bqhd,bhwd->bqhw", q.astype(jnp.float32), k_rep) / math.sqrt(hd) + rb
        logits = jnp.where(valid[:, :, None, :], logits, -1e30)
        m = jnp.maximum(jnp.max(logits, axis=-1), sinks.astype(jnp.float32))
        p = jnp.where(valid[:, :, None, :], jnp.exp(logits - m[..., None]), 0.0)
        l_sum = jnp.sum(p, axis=-1) + jnp.exp(sinks.astype(jnp.float32) - m)
        ref = jnp.einsum("bqhw,bhwd->bqhd", p, v_rep) / l_sum[..., None]

        max_diff = float(jnp.max(jnp.abs(got - ref)))
        assert max_diff < 1e-2, f"SWA visible-window mismatch for q_len={q_len}: {max_diff}"


def test_pack_ep_ragged_tiles_skips_padded_tokens_and_never_drops_8tok_experts():
    """Verify zero-weight padded batch tokens produce zero tiles & 8-tok all-on-one-chip drops 0 experts."""
    from torad_tpu.kernels.moe.w4a8 import (
        choose_moe_max_tiles,
        dynamic_quantize_activations_i8,
        pack_ep_ragged_tiles,
    )

    rng = np.random.default_rng(31)
    x = jnp.asarray(rng.normal(0, 0.5, (4, 192)), dtype=jnp.bfloat16)
    x_i8, x_sc = dynamic_quantize_activations_i8(x)
    topk_ids = jnp.asarray([[0, 1, 2, 3], [0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], dtype=jnp.int32)
    topk_w = jnp.asarray([[1.0] * 4, [1.0] * 4, [1.0] * 4, [0.0] * 4], dtype=jnp.float32)
    _, _, _, _, tile_tok_idx, tile_valid = pack_ep_ragged_tiles(
        x_i8, x_sc, topk_ids, topk_w, chip_rank=0, experts_per_chip=16, max_tiles=16,
    )
    num_active = int(jnp.sum(jnp.any(tile_valid, axis=1)))
    assert num_active == 8, f"Expected 8 active tiles (padded token excluded), got {num_active}"
    assert not bool(jnp.any(tile_valid & (tile_tok_idx == 3)))

    x8 = jnp.asarray(rng.normal(0, 0.5, (8, 192)), dtype=jnp.bfloat16)
    x8_i8, x8_sc = dynamic_quantize_activations_i8(x8)
    ids64 = jnp.arange(64, dtype=jnp.int32).reshape(8, 8)
    w64 = jnp.ones((8, 8), dtype=jnp.float32)
    max_t = choose_moe_max_tiles(8, 8, 96)
    assert max_t >= 64
    _, _, _, _, _, tv64 = pack_ep_ragged_tiles(
        x8_i8, x8_sc, ids64, w64, chip_rank=0, experts_per_chip=96, max_tiles=max_t,
    )
    assert int(jnp.sum(tv64)) == 64, "8-token forward dropped selected experts!"


def test_incremental_tokenizer_decoder_o1_exact_parity():
    """Verify bounded-window O(1) IncrementalTokenizerDecoder matches full-prefix decode exactly."""
    from tokenizers import Tokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.trainers import BpeTrainer

    from torad_tpu.scheduler.tokens import IncrementalTokenizerDecoder

    tok = Tokenizer(BPE(unk_token="<unk>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()
    specials = [
        "<unk>",
        "<|message_model|>",
        "<|content_thinking|>",
        "<|content_text|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
    ]
    trainer = BpeTrainer(vocab_size=512, special_tokens=specials)
    corpus = [
        "def quicksort(arr):\n    return [x for x in arr if x < arr[0]]\n",
        "Hello world! 🚀🔥🎉 café naïve 你好世界 — streaming UTF-8 check!\n",
        " ".join(f"tok_{i}" for i in range(120)),
    ]
    tok.train_from_iterator(corpus, trainer=trainer)

    sample = (
        "<|message_model|><|content_thinking|>Step 1: 🚀 café 你好\n<|end_message|>"
        "<|message_model|><|content_text|>"
        + " ".join(f"item_{i} 🔥你好" for i in range(45))
        + "<|end_message|><|content_model_end_sampling|>"
    )
    ids = tok.encode(sample, add_special_tokens=False).ids
    stop_id = tok.get_vocab()["<|content_model_end_sampling|>"]
    assert ids[-1] == stop_id

    dec = IncrementalTokenizerDecoder(tok)
    pieces: list[str] = []
    hit_stop = False
    for tid in ids:
        p, stopped = dec.push(tid)
        if stopped:
            hit_stop = True
            break
        pieces.append(p)
    pieces.append(dec.flush())

    assert hit_stop
    expected = tok.decode(ids[:-1], skip_special_tokens=False)
    assert "".join(pieces) == expected


def test_v3_scheduler_interleaving_error_recovery_and_sampling_policy():
    """Verify interleaved chunked prefill, scheduler survival after decode errors, and exact sampling policy."""
    import asyncio
    import threading

    from torad_tpu.scheduler.loop import AsyncLiveTPUv3Scheduler

    class _FakeTok:
        def get_vocab(self):
            return {"<|content_model_end_sampling|>": 99}

        def decode(self, ids, skip_special_tokens=False):
            return "".join(f"t{i} " for i in ids)

    class _FakeSess:
        def __init__(self, sid):
            self.session_id = sid
            self.token_ids = []
            self.prefill_tokens = []
            self.prefill_pos = 0

    class _FakeEngine(NoPrefillReservations):
        def __init__(self):
            self.dspark_weights = object()
            self.draft_depth = 7
            self.max_slots = 8
            self.max_context = 4096
            self.sessions = {}
            self.events: list[str] = []
            self.plain_calls: list[tuple[list[float], list[float]]] = []
            self.dspark_temps: list[tuple[list[float], list[float]]] = []
            self.dspark_calls: int = 0
            self.supports_stochastic_dspark: bool = False
            self.fail_next_plain = False
            self.slow_decode_ev: threading.Event | None = None
            self.lock = threading.Lock()

        def begin_prefill(self, sid, prompt_tokens, **_options):
            s = _FakeSess(sid)
            s.prefill_tokens = list(prompt_tokens)
            self.sessions[sid] = s
            return s

        def prefill_one_chunk(self, sid, *, temperature=0.0, top_p=0.95, max_chunk_tokens=None):
            s = self.sessions[sid]
            rem = len(s.prefill_tokens) - s.prefill_pos
            chunk = min(512, rem)
            s.prefill_pos += chunk
            with self.lock:
                self.events.append(f"prefill:{sid}:{chunk}")
            if s.prefill_pos < len(s.prefill_tokens):
                return chunk, None
            s.token_ids = list(s.prefill_tokens)
            return chunk, 1

        def decode_step_dspark(self, sids, ancs, *, temperatures=None, top_ps=None):
            with self.lock:
                self.dspark_calls += 1
                self.dspark_temps.append((list(temperatures or []), list(top_ps or [])))
                self.events.append(f"dspark:{len(sids)}")
            if self.slow_decode_ev is not None:
                self.slow_decode_ev.wait(timeout=1.0)
            out = []
            for sid, a in zip(sids, ancs):
                self.sessions[sid].token_ids.append(a)
                out.append([2, 3])
                self.sessions[sid].token_ids.append(2)
            return out

        def decode_step_plain(self, sids, inps, *, temperatures=None, top_ps=None, top_p=0.95):
            with self.lock:
                self.plain_calls.append((list(temperatures or []), list(top_ps or [])))
                self.events.append(f"plain:{len(sids)}")
                if self.fail_next_plain:
                    self.fail_next_plain = False
                    raise RuntimeError("injected decode failure")
            for sid, a in zip(sids, inps):
                self.sessions[sid].token_ids.append(a)
            return [4 for _ in sids]

        def close_session(self, sid, *, commit_turn=True):
            self.sessions.pop(sid, None)

    eng = _FakeEngine()
    sched = AsyncLiveTPUv3Scheduler(eng, _FakeTok(), use_dspark=True, max_batch_size=8, prefill_token_budget=512)
    loop = asyncio.new_event_loop()
    try:
        # 1. Non-zero temp <= 0.25 MUST route to plain decode with exact (temperature, top_p), NOT greedy DSpark!
        _, q_samp = sched.submit([10, 11], max_tokens=4, temperature=0.2, top_p=0.55, loop=loop)
        items = []
        while True:
            it = q_samp.get(timeout=2.0)
            if it is None:
                break
            items.append(it)
        assert any(it.get("done") for it in items)
        assert eng.dspark_calls == 0, "temperature=0.2 should NOT route to greedy DSpark"
        assert eng.plain_calls and eng.plain_calls[0] == ([0.2], [0.55])

        # 2. Decode failure must NOT kill scheduler thread; next request must succeed!
        eng.fail_next_plain = True
        _, q_fail = sched.submit([10, 11], max_tokens=4, temperature=0.7, top_p=0.9, loop=loop)
        fail_items = []
        while True:
            it = q_fail.get(timeout=2.0)
            if it is None:
                break
            fail_items.append(it)
        assert any("error" in it for it in fail_items)
        assert sched._thread.is_alive(), "Scheduler thread died after decode exception!"

        _, q_ok = sched.submit([10, 11], max_tokens=4, temperature=0.0, top_p=0.95, loop=loop)
        ok_items = []
        while True:
            it = q_ok.get(timeout=2.0)
            if it is None:
                break
            ok_items.append(it)
        assert any(it.get("done") for it in ok_items)
        assert eng.dspark_calls >= 1

        # 3. Interleaved chunked prefill: decode steps must run BETWEEN 512-token chunks of a 2048-tok prompt!
        eng.events.clear()
        gate = threading.Event()
        eng.slow_decode_ev = gate
        _, q_short = sched.submit([1, 2, 3], max_tokens=20, temperature=0.0, top_p=0.95, loop=loop)
        first_chunk = q_short.get(timeout=2.0)
        assert first_chunk is not None
        _, q_long = sched.submit([7] * 2048, max_tokens=2, temperature=0.0, top_p=0.95, loop=loop)
        gate.set()
        eng.slow_decode_ev = None
        for q_cur in (q_short, q_long):
            while q_cur.get(timeout=3.0) is not None:
                pass
        prefill_512_idxs = [i for i, e in enumerate(eng.events) if e.endswith(":512")]
        decode_idxs = [i for i, e in enumerate(eng.events) if e.startswith("dspark:")]
        assert len(prefill_512_idxs) == 4
        assert any(prefill_512_idxs[0] < d < prefill_512_idxs[-1] for d in decode_idxs), (
            f"Expected decode steps interleaved between 512-tok prefill chunks, got {eng.events}"
        )
        # 4. Stochastic-capable engine routes temperature=1.0 directly to Leviathan DSpark!
        eng.supports_stochastic_dspark = True
        eng.dspark_temps.clear()
        plain_before = len(eng.plain_calls)
        _, q_stoch = sched.submit([10, 11], max_tokens=4, temperature=1.0, top_p=1.0, loop=loop)
        stoch_items = []
        while True:
            it = q_stoch.get(timeout=2.0)
            if it is None:
                break
            stoch_items.append(it)
        assert any(it.get("done") for it in stoch_items)
        assert len(eng.plain_calls) == plain_before, "Stochastic-capable engine should route T=1.0 to DSpark"
        assert eng.dspark_temps and eng.dspark_temps[0] == ([1.0], [1.0])

        # 5. Round-robin prefill: short 32-tok chat admitted behind 2048-tok doc finishes prefill BEFORE doc!
        eng.events.clear()
        _, q_doc = sched.submit([9] * 2048, max_tokens=2, temperature=1.0, top_p=1.0, loop=loop)
        _, q_chat = sched.submit([5] * 32, max_tokens=2, temperature=1.0, top_p=1.0, loop=loop)
        for q_cur in (q_doc, q_chat):
            while q_cur.get(timeout=3.0) is not None:
                pass
        prefill_evs = [e for e in eng.events if e.startswith("prefill:")]
        doc_chunks = [i for i, e in enumerate(prefill_evs) if e.endswith(":512")]
        chat_chunks = [i for i, e in enumerate(prefill_evs) if e.endswith(":32")]
        assert len(doc_chunks) == 4 and len(chat_chunks) == 1
        assert chat_chunks[0] < doc_chunks[-1], (
            f"Short chat starved behind long doc prefill: {prefill_evs}"
        )
    finally:
        sched.stop()
        loop.close()


def test_direct_gguf_kv_mode_validation():
    """Verify CLI and direct-GGUF server accept int8/int4/hybrid_int4 and reject unsupported kv_mode."""
    from torad_tpu.cli import parse_server_args
    from torad_tpu.api.app import run_v3_gguf_server

    cfg_gguf = parse_server_args(["--model", "https://example.com/model.gguf"])
    assert cfg_gguf.model == "https://example.com/model.gguf" and cfg_gguf.kv_mode == "int8"

    cfg_i4 = parse_server_args(["--model", "model.gguf", "--kv-mode", "int4"])
    assert cfg_i4.kv_mode == "int4"

    with pytest.raises(ValueError, match="Unsupported --kv-mode"):
        parse_server_args(["--model", "model.gguf", "--kv-mode", "adaptive_fwht_int4"])

    with pytest.raises(ValueError, match="Unsupported --kv-mode"):
        run_v3_gguf_server(
            model_source="model.gguf",
            tokenizer_source=None,
            dspark_source=None,
            host="127.0.0.1",
            port=8090,
            model_id="test",
            max_context=1024,
            max_batch_size=4,
            global_kv_pages=8,
            kv_mode="adaptive_fwht_int4",
            api_key=None,
            log_level="info",
        )


def test_live_tpu_v3_engine_capacity_sampling_parity_and_context_guard():
    """End-to-end LiveTPUv3Engine test: full max_slots, temp>0 sampling, Q=1 vs DSpark Q=8 parity, & max_context."""
    from torad_tpu.models.inkling2_small.loader.gguf_stream_loader import (
        Inkling2WeightsV3,
        StackedGlobalDenseV3,
        StackedSWADenseV3,
        TunedDSparkWeightsV3,
    )
    from torad_tpu.engine.executor import LiveTPUv3Engine

    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    rng = np.random.default_rng(77)
    devs = list(jax.devices())
    n_chips = len(devs)
    mesh = Mesh(np.array(devs), axis_names=("tp",))
    sh_tp = NamedSharding(mesh, P("tp"))
    num_layers = 6
    n_swa, n_glob = 5, 1
    d_model = 4608
    v_loc = 128
    vocab = v_loc * n_chips
    e_loc = 8
    e_total = e_loc * n_chips
    inter = 768
    g_sz = 96

    def _sh(arr, dtype):
        return jax.device_put(jnp.asarray(arr, dtype=dtype), sh_tp)

    w_qkvgr_swa = _sh(rng.integers(-40, 40, (n_chips, n_swa, d_model, 3776)), jnp.int8)
    w_qkvgr_sc = _sh(np.full((n_chips, n_swa, 3776), 1e-3), jnp.float32)
    w_qgr_glob = _sh(rng.integers(-40, 40, (n_chips, n_glob, d_model, 3264)), jnp.int8)
    w_qgr_sc = _sh(np.full((n_chips, n_glob, 3264), 1e-3), jnp.float32)
    w_kv_glob = _sh(rng.integers(-40, 40, (n_chips, n_glob, d_model, 256)), jnp.int8)
    w_kv_sc = _sh(np.full((n_chips, n_glob, 256), 1e-3), jnp.bfloat16)
    w_o_swa = _sh(rng.integers(-40, 40, (n_chips, n_swa, 1536, d_model)), jnp.int8)
    w_o_sc = _sh(np.full((n_chips, n_swa, d_model), 1e-3), jnp.bfloat16)
    rw_swa_rep = np.broadcast_to(
        rng.normal(0, 0.02, (1, n_swa, d_model, e_total)), (n_chips, n_swa, d_model, e_total)
    )
    rw_glob_rep = np.broadcast_to(
        rng.normal(0, 0.02, (1, n_glob, d_model, e_total)), (n_chips, n_glob, d_model, e_total)
    )

    swa_w = StackedSWADenseV3(
        has_attn_res=_sh(np.tile(np.array([False, True, True, True, True]), (n_chips, 1)), jnp.bool_),
        attn_res_query=_sh(rng.normal(0, 0.02, (n_chips, n_swa, 1, d_model)), jnp.float32),
        attn_norm=_sh(np.ones((n_chips, n_swa, d_model)), jnp.float32),
        ffn_res_query=_sh(rng.normal(0, 0.02, (n_chips, n_swa, d_model)), jnp.float32),
        ffn_norm=_sh(np.ones((n_chips, n_swa, d_model)), jnp.float32),
        w_qkvgr_i8=w_qkvgr_swa, w_qkvgr_sc=w_qkvgr_sc,
        w_o_i8=w_o_swa, w_o_sc=w_o_sc,
        w_sink=_sh(rng.normal(0, 0.01, (n_chips, n_swa, d_model, 12)), jnp.bfloat16),
        q_clip=_sh(np.ones((n_chips, n_swa, 12, 128)), jnp.float32),
        rel_clip=_sh(np.ones((n_chips, n_swa, 12, 16)), jnp.float32),
        rel_bias=_sh(rng.normal(0, 0.01, (n_chips, n_swa, 1024, 16)), jnp.bfloat16),
        k_conv=_sh(rng.normal(0, 0.05, (n_chips, n_swa, 256, 4)), jnp.float32),
        v_conv=_sh(rng.normal(0, 0.05, (n_chips, n_swa, 256, 4)), jnp.float32),
        attn_post_conv=_sh(rng.normal(0, 0.05, (n_chips, n_swa, d_model, 4)), jnp.float32),
        ffn_post_conv=_sh(rng.normal(0, 0.05, (n_chips, n_swa, d_model, 4)), jnp.float32),
        router_w=_sh(rw_swa_rep, jnp.bfloat16),
        router_bias=_sh(np.zeros((n_chips, n_swa, e_total)), jnp.float32),
    )

    glob_w = StackedGlobalDenseV3(
        attn_res_query=_sh(rng.normal(0, 0.02, (n_chips, n_glob, 3, d_model)), jnp.float32),
        attn_q_norm=_sh(np.ones((n_chips, n_glob, d_model)), jnp.float32),
        attn_k_norm=_sh(np.ones((n_chips, n_glob, d_model)), jnp.float32),
        attn_v_norm=_sh(np.ones((n_chips, n_glob, d_model)), jnp.float32),
        ffn_res_query=_sh(rng.normal(0, 0.02, (n_chips, n_glob, d_model)), jnp.float32),
        ffn_norm=_sh(np.ones((n_chips, n_glob, d_model)), jnp.float32),
        w_qgr_i8=w_qgr_glob, w_qgr_sc=w_qgr_sc,
        w_k_i8=w_kv_glob, w_k_sc=w_kv_sc,
        w_v_i8=w_kv_glob, w_v_sc=w_kv_sc,
        w_o_i8=w_o_swa[:, :1], w_o_sc=w_o_sc[:, :1],
        w_sink=_sh(rng.normal(0, 0.01, (n_chips, n_glob, d_model, 12)), jnp.bfloat16),
        q_clip=_sh(np.ones((n_chips, n_glob, 12, 128)), jnp.float32),
        rel_clip=_sh(np.ones((n_chips, n_glob, 12, 16)), jnp.float32),
        rel_bias=_sh(rng.normal(0, 0.01, (n_chips, n_glob, 1024, 16)), jnp.bfloat16),
        k_conv=_sh(rng.normal(0, 0.05, (n_chips, n_glob, 256, 4)), jnp.float32),
        v_conv=_sh(rng.normal(0, 0.05, (n_chips, n_glob, 256, 4)), jnp.float32),
        k_conv_proj=_sh(rng.normal(0, 0.02, (n_chips, n_glob, d_model, 8)), jnp.bfloat16),
        v_conv_proj=_sh(rng.normal(0, 0.02, (n_chips, n_glob, d_model, 8)), jnp.bfloat16),
        attn_post_conv=_sh(rng.normal(0, 0.05, (n_chips, n_glob, d_model, 4)), jnp.float32),
        ffn_post_conv=_sh(rng.normal(0, 0.05, (n_chips, n_glob, d_model, 4)), jnp.float32),
        router_w=_sh(rw_glob_rep, jnp.bfloat16),
        router_bias=_sh(np.zeros((n_chips, n_glob, e_total)), jnp.float32),
    )

    moe_w = W4A8ExpertWeights(
        w_gate_i4=_sh(rng.integers(-5, 5, (n_chips, num_layers, e_loc, d_model, inter)), jnp.int4),
        w_gate_sc=_sh(np.full((n_chips, num_layers, e_loc, d_model // g_sz, inter), 2e-3), jnp.bfloat16),
        w_up_i4=_sh(rng.integers(-5, 5, (n_chips, num_layers, e_loc, d_model, inter)), jnp.int4),
        w_up_sc=_sh(np.full((n_chips, num_layers, e_loc, d_model // g_sz, inter), 2e-3), jnp.bfloat16),
        w_down_i4=_sh(rng.integers(-5, 5, (n_chips, num_layers, e_loc, inter, d_model)), jnp.int4),
        w_down_sc=_sh(np.full((n_chips, num_layers, e_loc, inter // g_sz, d_model), 2e-3), jnp.bfloat16),
    )

    weights = Inkling2WeightsV3(
        token_embd=_sh(rng.normal(0, 0.2, (n_chips, v_loc, d_model)), jnp.bfloat16),
        token_embd_norm=_sh(np.ones((n_chips, d_model)), jnp.float32),
        output_res_query=_sh(rng.normal(0, 0.02, (n_chips, d_model)), jnp.float32),
        output_norm=_sh(np.ones((n_chips, d_model)), jnp.float32),
        lm_head_i8=_sh(rng.integers(-40, 40, (n_chips, d_model, v_loc)), jnp.int8),
        lm_head_sc=_sh(np.full((n_chips, v_loc), 2e-3), jnp.bfloat16),
        swa=swa_w,
        glob=glob_w,
        moe=moe_w,
        group_size=g_sz,
        log_scale_floor=128000,
        log_scale_alpha=0.1,
        situ_beta=2.0,
        situ_linear_beta=4.0,
        qk_clip=22.6274,
        rel_clip=8.0,
        route_scale=8.0,
        final_logit_softcapping=30.0,
        unpadded_vocab_size=vocab,
    )

    dspark_w = TunedDSparkWeightsV3(
        fuse_alpha=_sh(np.full((n_chips, 6, 8), 0.125), jnp.float32),
        dflare_norm=_sh(np.ones((n_chips, 5, d_model)), jnp.float32),
        attn_norm=_sh(np.ones((n_chips, 5, d_model)), jnp.float32),
        ffn_norm=_sh(np.ones((n_chips, 5, d_model)), jnp.float32),
        q_norm=_sh(np.ones((n_chips, 5, 128)), jnp.float32),
        k_norm=_sh(np.ones((n_chips, 5, 128)), jnp.float32),
        k_ctx_norm=_sh(np.ones((n_chips, 5, 128)), jnp.float32),
        w_qkv_i8=_sh(rng.integers(-40, 40, (n_chips, 5, d_model, 2048)), jnp.int8),
        w_qkv_sc=_sh(np.full((n_chips, 5, 2048), 1e-3), jnp.bfloat16),
        w_kv_ctx_i8=_sh(rng.integers(-40, 40, (n_chips, 5, d_model, 512)), jnp.int8),
        w_kv_ctx_sc=_sh(np.full((n_chips, 5, 512), 1e-3), jnp.bfloat16),
        w_o_i8=_sh(rng.integers(-40, 40, (n_chips, 5, 1536, d_model)), jnp.int8),
        w_o_sc=_sh(np.full((n_chips, 5, d_model), 1e-3), jnp.bfloat16),
        w_gate_up_i8=_sh(rng.integers(-40, 40, (n_chips, 5, d_model, 512)), jnp.int8),
        w_gate_up_sc=_sh(np.full((n_chips, 5, 512), 1e-3), jnp.bfloat16),
        w_down_i8=_sh(rng.integers(-40, 40, (n_chips, 5, 256, d_model)), jnp.int8),
        w_down_sc=_sh(np.full((n_chips, 5, d_model), 1e-3), jnp.bfloat16),
        dspark_norm=_sh(np.ones((n_chips, d_model)), jnp.float32),
        output_norm=_sh(np.ones((n_chips, d_model)), jnp.float32),
        mask_embd=_sh(rng.normal(0, 0.1, (n_chips, d_model)), jnp.bfloat16),
        markov_w1=_sh(rng.normal(0, 0.05, (n_chips, vocab, 256)), jnp.bfloat16),
        joint_proj_step_w=_sh(rng.normal(0, 0.02, (n_chips, 512, 768)), jnp.bfloat16),
        joint_proj_ctx_w=_sh(rng.normal(0, 0.02, (n_chips, d_model * 2, 768)), jnp.bfloat16),
        joint_proj_b=_sh(np.zeros((n_chips, 768)), jnp.float32),
        fold_w=_sh(rng.normal(0, 0.02, (n_chips, 256, v_loc)), jnp.bfloat16),
        fold_b=_sh(np.zeros((n_chips, v_loc)), jnp.float32),
        rope_freq_base=1_000_000.0,
        final_logit_softcapping=30.0,
        unpadded_vocab_size=vocab,
    )

    eng = LiveTPUv3Engine(
        weights,
        dspark_weights=dspark_w,
        max_context=14,
        max_slots=4,
        global_kv_pages=8,
        dspark_ctx_len=64,
    )

    # 1. Full advertised batch capacity: all 4 slots usable without evicting slot 1! (Issue #3)
    opened = [eng.open_session(f"cap-{i}") for i in range(4)]
    assert len(eng.sessions) == 4
    assert eng.free_slot_count == 0
    assert {s.slot_id for s in opened} == {1, 2, 3, 4}
    with pytest.raises(RuntimeError, match="occupied"):
        eng.open_session("cap-overflow")
    for i in range(4):
        eng.close_session(f"cap-{i}")
    assert eng.free_slot_count == 4

    # 2. Sampled (temperature > 0) prefill, folded plain decode (`anchor_only=True` in `_fused_dspark_compiled`),
    #    & Leviathan DSpark (`anchor_only=False`) across both `full_vocab` and `top_p` — ZERO `_plain_decode_compiled`!
    t_samp = eng.prefill("samp-1", [1, 2, 3], temperature=1.0, top_p=1.0)
    assert 0 <= t_samp < vocab
    t_samp_fv = eng.decode_step_plain(["samp-1"], [t_samp], temperatures=[1.0], top_ps=[1.0])[0]
    assert 0 <= t_samp_fv < vocab
    assert eng._plain_decode_compiled == {}
    assert (1, 1, "full_vocab", False, False, 7) in eng._fused_dspark_compiled
    t_samp_tp = eng.decode_step_plain(["samp-1"], [t_samp_fv], temperatures=[0.8], top_ps=[0.9])[0]
    assert 0 <= t_samp_tp < vocab
    assert eng._plain_decode_compiled == {}
    assert (1, 1, "top_p", False, False, 7) in eng._fused_dspark_compiled
    em_stoch_fv = eng.decode_step_dspark(["samp-1"], [t_samp_tp], temperatures=[1.0], top_ps=[1.0])[0]
    assert 1 <= len(em_stoch_fv) <= 8 and all(0 <= t < vocab for t in em_stoch_fv)
    assert (1, 1, "full_vocab", False, False, 7) in eng._fused_dspark_compiled
    eng.close_session("samp-1")

    t_topp = eng.prefill("samp-topp", [1, 2, 3], temperature=0.8, top_p=0.9)
    assert 0 <= t_topp < vocab
    em_stoch_tp = eng.decode_step_dspark(["samp-topp"], [t_topp], temperatures=[0.8], top_ps=[0.9])[0]
    assert 1 <= len(em_stoch_tp) <= 8 and all(0 <= t < vocab for t in em_stoch_tp)
    assert (1, 1, "top_p", False, False, 7) in eng._fused_dspark_compiled
    eng.close_session("samp-topp")

    # 3. Exact greedy continuation parity: folded plain (`anchor_only=True`) vs fused DSpark (`anchor_only=False`)!
    prompt = [3, 7, 11, 15]
    tp = eng.prefill("par-plain", prompt, temperature=0.0)
    plain_seq = [tp]
    for _ in range(9):
        tp = eng.decode_step_plain(["par-plain"], [tp])[0]
        plain_seq.append(tp)
    assert eng._plain_decode_compiled == {}
    assert (1, 1, "full_vocab", False, False, 7) in eng._fused_dspark_compiled
    eng.close_session("par-plain")

    td = eng.prefill("par-dspark", prompt, temperature=0.0)
    dspark_seq = [td]
    while len(dspark_seq) < len(plain_seq):
        em = eng.decode_step_dspark(["par-dspark"], [td])[0]
        dspark_seq.extend(em)
        td = em[-1]
    assert (1, 1, "full_vocab", False, False, 7) in eng._fused_dspark_compiled
    eng.close_session("par-dspark")
    assert dspark_seq[: len(plain_seq)] == plain_seq, (
        f"Plain vs fused DSpark greedy mismatch!\nplain ={plain_seq}\ndspark={dspark_seq[:len(plain_seq)]}"
    )

    # 3b. Mixed batch [greedy, stochastic] in ONE Leviathan DSpark step (both full_vocab & top_p) preserves greedy row!
    for label, temp_s, tp_s, expect_mode in [
        ("fv", 1.0, 1.0, "full_vocab"),
        ("tp", 0.8, 0.9, "top_p"),
    ]:
        tg = eng.prefill(f"mix-g-{label}", prompt, temperature=0.0)
        ts = eng.prefill(f"mix-s-{label}", prompt, temperature=temp_s, top_p=tp_s)
        em_mix = eng.decode_step_dspark(
            [f"mix-g-{label}", f"mix-s-{label}"],
            [tg, ts],
            temperatures=[0.0, temp_s],
            top_ps=[1.0, tp_s],
        )
        assert (2, 1, expect_mode, False, True, 7) in eng._fused_dspark_compiled
        assert em_mix[0] == plain_seq[1 : 1 + len(em_mix[0])], (
            f"Greedy row in mixed {expect_mode} batch diverged!"
        )
        assert 1 <= len(em_mix[1]) <= 8 and all(0 <= t < vocab for t in em_mix[1])
        eng.close_session(f"mix-g-{label}")
        eng.close_session(f"mix-s-{label}")

    # 4. Context limit guard: DSpark cleanly falls back via folded `anchor_only=True` when < 8 tokens remain!
    tc = eng.prefill("ctx-guard", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], temperature=0.0)
    em_tail = eng.decode_step_dspark(["ctx-guard"], [tc])[0]
    assert len(em_tail) == 1  # fell back to anchor-only plain step since 10 + 8 > 14!
    assert eng._plain_decode_compiled == {}
    with pytest.raises(ValueError, match="exceeds max_context"):
        eng.ensure_pages(eng.sessions["ctx-guard"], 15)
    eng.close_session("ctx-guard")

    # 5. End-to-end V3PagePrefixCache multi-turn hit (also tests has_dspark=True vs has_dspark=False plain decode parity!)
    prefix_1024 = [int(x) for x in rng.integers(0, vocab, size=(BLOCKSPEC_PAGE_SIZE,))]
    turn1_prompt = prefix_1024 + [5, 9, 13]
    turn2_prompt = prefix_1024 + [17, 21, 25]

    eng_pc = LiveTPUv3Engine(
        weights,
        dspark_weights=dspark_w,
        max_context=2048,
        max_slots=2,
        global_kv_pages=4,
        dspark_ctx_len=64,
        enable_prefix_cache=True,
    )
    eng_cold = LiveTPUv3Engine(
        weights,
        dspark_weights=None,
        max_context=2048,
        max_slots=2,
        global_kv_pages=4,
        dspark_ctx_len=64,
        enable_prefix_cache=False,
    )

    _ = eng_pc.prefill("pc-turn1", turn1_prompt, temperature=0.0)
    eng_pc.close_session("pc-turn1")
    eng_pc.flush_prefix_snapshots()
    assert (True, 1, 1024, 2, "last", True) in eng_pc._prefill_compiled
    # Before background warmup completes, short suffix chunks pad up into the warm 1024 program (S2/P1-A)
    assert (True, 1, 16, 2, "last", True) not in eng_pc._prefill_compiled
    assert all(k[4] != "all" for k in eng_pc._prefill_compiled), f"Unexpected 'all' logits_mode in prefill: {eng_pc._prefill_compiled.keys()}"
    st1 = eng_pc.prefix_cache_stats()
    assert st1["enabled"] and st1["cached_pages"] == 1 and st1["cached_snapshots"] == 1
    assert st1["parked_turns"] == 1 and eng_pc.free_page_count == 4

    prefill_before = eng_pc.total_prefill_tokens
    t2_hit = eng_pc.prefill("pc-turn2", turn2_prompt, temperature=0.0)
    assert eng_pc.total_prefill_tokens - prefill_before == 3, "Prefix cache should only prefill 3 suffix tokens!"
    st2 = eng_pc.prefix_cache_stats()
    assert st2["hits"] == 1 and st2["matched_tokens"] == BLOCKSPEC_PAGE_SIZE

    hit_seq = [t2_hit]
    t_cur = t2_hit
    for _ in range(3):
        t_cur = eng_pc.decode_step_plain(["pc-turn2"], [t_cur])[0]
        hit_seq.append(t_cur)
    assert eng_pc._plain_decode_compiled == {}
    assert (1, 2, "full_vocab", False, False, 7) in eng_pc._fused_dspark_compiled
    eng_pc.close_session("pc-turn2")

    t2_cold = eng_cold.prefill("cold-turn2", turn2_prompt, temperature=0.0)
    cold_seq = [t2_cold]
    t_cur = t2_cold
    for _ in range(3):
        t_cur = eng_cold.decode_step_plain(["cold-turn2"], [t_cur])[0]
        cold_seq.append(t_cur)
    assert eng_cold._fused_dspark_compiled == {}
    assert (1, 2, "full_vocab", False, False) in eng_cold._plain_decode_compiled
    eng_cold.close_session("cold-turn2")

    assert hit_seq == cold_seq, f"Prefix-cached Turn 2 diverged from cold prefill: {hit_seq} vs {cold_seq}"

    # 6. Multi-session `prefill_batched_chunks`, in-graph `stop_token_ids` clamp, `AsyncTurnParker`, & Quest sparse KV!
    stop_tok_test = int(plain_seq[1])
    eng_wave2 = LiveTPUv3Engine(
        weights,
        dspark_weights=dspark_w,
        max_context=2048,
        max_slots=4,
        global_kv_pages=8,
        dspark_ctx_len=64,
        enable_prefix_cache=True,
        stop_token_ids=(stop_tok_test,),
        quest_top_k_pages=2,
    )
    p_a, p_b, p_c = [2, 4, 6, 8, 10], [1, 3, 5, 7, 9, 11, 13], list(prompt)
    for sid_i, p_i in [("bp-a", p_a), ("bp-b", p_b), ("bp-c", p_c)]:
        eng_wave2.begin_prefill(sid_i, p_i)
    bp_out = eng_wave2.prefill_batched_chunks(["bp-a", "bp-b", "bp-c"], temperatures=[0.0, 0.0, 0.0])
    assert bp_out[2] == (len(p_c), plain_seq[0]), f"Batched prefill row c mismatch: {bp_out[2]} vs {(len(p_c), plain_seq[0])}"
    # Verify in-graph DSpark stop_token_ids clamp stops right at `plain_seq[1]` with zero post-EOS overshoot!
    em_clamped = eng_wave2.decode_step_dspark(["bp-c"], [int(bp_out[2][1])])[0]
    assert em_clamped == [stop_tok_test], f"In-graph EOS clamp failed: got {em_clamped}, expected {[stop_tok_test]}"
    assert eng_wave2.sessions["bp-c"].token_ids == p_c + [plain_seq[0]]
    for sid_i in ("bp-a", "bp-b", "bp-c"):
        eng_wave2.close_session(sid_i, commit_turn=True)
    # Immediate Turn 2 hit after AsyncTurnParker!
    s_t2 = eng_wave2.begin_prefill("bp-c-turn2", p_c + [plain_seq[0], stop_tok_test, 19, 23])
    assert s_t2.prefill_pos == len(p_c) + 1
    eng_wave2.close_session("bp-c-turn2", commit_turn=False)



def test_sharded_gumbel_softmax_and_topk_sampler_4chip():
    """Verify 4-chip distributed softmax + Gumbel-max & on-device top-p samplers match exact full-vocab math."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from torad_tpu.kernels.attention.dispatch import NEG_INF
    from torad_tpu.models.inkling2_small.sampling import (
        _sample_from_gathered_topk_on_device,
        _sharded_softmax_and_gumbel_sample,
    )

    devs = list(jax.devices())
    n_chips = len(devs)
    mesh = Mesh(np.array(devs), axis_names=("tp",))
    sh_tp = NamedSharding(mesh, P("tp"))

    rng = np.random.default_rng(123)
    bsz, v_loc = 3, 64
    vocab = v_loc * n_chips
    unpadded = vocab - 7
    logits_full = rng.normal(0.0, 2.0, (bsz, vocab)).astype(np.float32)
    logits_full[:, unpadded:] = NEG_INF
    logits_sharded = jax.device_put(
        jnp.asarray(logits_full.reshape(bsz, n_chips, v_loc).transpose(1, 0, 2)),
        sh_tp,
    )
    temps = jnp.asarray([0.0, 1.0, 0.7], dtype=jnp.float32)
    is_greedy = temps <= 1e-5

    @jax.jit
    def _run_gumbel(l_sh, t, g, seed):
        def _body(l_c, t_c, g_c, s_c):
            rank = jax.lax.axis_index("tp")
            tok, prob, probs_loc = _sharded_softmax_and_gumbel_sample(
                l_c[0], t_c, g_c, jax.random.PRNGKey(s_c), rank, v_loc
            )
            return tok, prob, probs_loc[None, ...]

        return jax.shard_map(
            _body,
            mesh=mesh,
            in_specs=(P("tp"), P(), P(), P()),
            out_specs=(P(), P(), P("tp")),
            check_vma=False,
        )(l_sh, t, g, seed)

    tok, prob, probs_sh = _run_gumbel(logits_sharded, temps, is_greedy, jnp.uint32(42))
    probs_full = np.asarray(probs_sh).transpose(1, 0, 2).reshape(bsz, vocab)
    tok_np = np.asarray(tok)
    prob_np = np.asarray(prob)

    # 1. Exact softmax parity across all chips + zero mass on padded vocab
    for b, t_val in enumerate([1.0, 1.0, 0.7]):
        row = logits_full[b, :unpadded] / t_val
        row -= np.max(row)
        ref_p = np.exp(row)
        ref_p /= np.sum(ref_p)
        assert np.max(np.abs(probs_full[b, :unpadded] - ref_p)) < 1e-5
        assert np.all(probs_full[b, unpadded:] == 0.0)

    # 2. Greedy row (b=0) is bit-exact argmax with prob==1.0; stochastic rows have exact matching prob!
    assert int(tok_np[0]) == int(np.argmax(logits_full[0]))
    assert float(prob_np[0]) == 1.0
    for b in (1, 2):
        assert 0 <= int(tok_np[b]) < unpadded
        assert abs(float(prob_np[b]) - float(probs_full[b, int(tok_np[b])])) < 1e-6

    # 3. On-device gathered top-p sampler preserves greedy row and stays within valid nucleus!
    top_vals = jnp.asarray(logits_full[:, :32], dtype=jnp.float32)
    top_ids = jnp.broadcast_to(jnp.arange(32, dtype=jnp.int32)[None, :], (bsz, 32))
    greedy_ids = jnp.argmax(top_vals, axis=-1).astype(jnp.int32)
    top_ps = jnp.asarray([1.0, 0.9, 0.5], dtype=jnp.float32)
    out_tp = np.asarray(
        _sample_from_gathered_topk_on_device(top_vals, top_ids, greedy_ids, temps, top_ps, jax.random.PRNGKey(99))
    )
    assert int(out_tp[0]) == int(np.asarray(greedy_ids)[0])
    assert all(0 <= int(x) < 32 for x in out_tp)
