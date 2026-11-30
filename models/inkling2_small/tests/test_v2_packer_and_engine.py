"""Comprehensive $0 verification suite for:
  1. v2 Compressed Streaming GGUF -> TPU v5p Packer (`packer/v2_compressed_packer.py`):
     - Synthetic 2-layer Inkling 2 GGUF (`Q3_K` gate/up, `Q5_K`/`Q4_K` down, `BF16` attention/vocab,
       `F32` router/norms/attn_res/convs) -> `pack_gguf_to_v5p_v2_shards` -> `verify_v2_shard_quality`.
     - Exact cosine-similarity quality gates (`cos > 0.9999` INT8 dense/lm_head/embed,
       `cos > 0.994` 4.5-bpw G=32 down, `cos > 0.98` 3.5-bpw gate/up) + fail-fast corruption test.
     - Direct Pallas TPU interpret parity (`check_interpret(..., detect_races=True)`) loading
       `chip_0` v2 shards straight into `moe_3bit_gate_up_situ_pallas`, `moe_4bit_down_g32_pallas`,
       and `dense_int8_linear_pallas` vs dequantized FP32 GGUF matmuls.
     - Exact byte size comparison vs v1 packer (`moe.down.scales_u32` == 50% of `moe.down.scales`,
       INT8 dense/vocab ~50% of BF16, full-precision router/norms/convs preserved).
     - Pre-fused `attn.qkv_mega.{w_i8,scales}`, CLI `--verify`, and `TPUv5pRunner` bindings.

  2. 291K Claude Code Continuous-Batching Serving Engine & Anthropic/OpenAI API Adapter
     (`serving/engine.py`):
     - 12 concurrent sessions across 3 shared repos: Radix dedup `> 3x` global page savings,
       zero re-prefill on cached prefixes, shared-prefix INT8 batching + Split-K / FWHT-INT4 fallback.
     - Chunked prefill (`chunk_size=128` splitting a 600-token prompt into 5 chunks) with zero
       decode starvation of concurrently decoding sessions.
     - HBM-pressure auto-swap (`swap_watermark`) of paused turns to host RAM, HBM page poisoning,
       transparent `swap_in` on follow-up `tool_result` turn with bit-exact (`max_abs = 0.0`)
       KV + `ConvStateBundle` restoration, and zero page leaks on session close.
     - Anthropic `/v1/messages` (streaming SSE + non-streaming JSON + `tool_use`/`tool_result` +
       `cache_control: {"type": "ephemeral"}`), OpenAI `/v1/chat/completions`, `/health`,
       `/metrics`, and live stdlib HTTP server round-trip.
"""

from __future__ import annotations

import functools
import json
import threading
import urllib.request
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from safetensors import safe_open
from safetensors.flax import load_file as flax_load_file
from safetensors.numpy import load_file as np_load_file
from safetensors.numpy import save_file as np_save_file

from harness import check_interpret
from models.inkling2_small.kernels.compressed_weights import (
    dense_int8_linear_pallas,
    moe_4bit_down_g32_pallas,
)
from models.inkling2_small.kernels.kv_fwht_int4_attention import (
    adaptive_near_int8_far_fwht_int4_decode_pallas,
)
from models.inkling2_small.kernels.moe_3bit_gate_up_situ import (
    moe_3bit_gate_up_situ_pallas,
)
from models.inkling2_small.kernels.shared_prefix_int8_attention import (
    shared_prefix_paged_decode_int8_pallas,
)
from models.inkling2_small.kernels.splitk_int8_attention import (
    global_splitk_paged_decode_int8_pallas,
)
from models.inkling2_small.packer.ggml_dequant import GGMLType, dequantize_tensor
from models.inkling2_small.packer.gguf_to_tpu_v5p import (
    pack_gguf_to_v5p_shards,
    write_minimal_gguf,
)
from models.inkling2_small.packer.v2_compressed_packer import (
    ShardQualityError,
    V2_MANIFEST_FORMAT,
    main as v2_packer_cli_main,
    pack_gguf_to_v5p_v2_shards,
    verify_v2_shard_quality,
)
from models.inkling2_small.ref.compressed_weights import (
    dense_int8_linear_ref,
    dequantize_dense_int8,
    moe_4bit_down_g32_ref,
)
from models.inkling2_small.ref.moe_3bit_gate_up_situ import (
    moe_3bit_gate_up_situ_ref,
    softcapped_situ,
)
from models.inkling2_small.serving.engine import (
    DecodeDispatchMode,
    EngineConfig,
    GenerationRequest,
    Inkling2ServingEngine,
    LocalMockRunner,
    ServingAPIHandler,
    SimpleByteTokenizer,
    TPUv5pRunner,
    TPUv5pRunnerConfig,
    create_http_server,
)
from models.inkling2_small.serving.kv_session_manager import (
    KVSessionManager,
    PagedKVPool,
    SessionStatus,
)


# ---------------------------------------------------------------------------
# Helpers: synthetic Inkling 2 GGUF builder & math metrics
# ---------------------------------------------------------------------------
def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / max(denom, 1e-12))


def _encode_bf16(arr: np.ndarray) -> bytes:
    bf = np.ascontiguousarray(arr, dtype=ml_dtypes.bfloat16)
    return bf.view(np.uint16).astype("<u2").tobytes()


def _encode_q3_k(arr: np.ndarray) -> bytes:
    x = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 16, 16)
    nb = x.shape[0]
    out = bytearray(nb * 110)

    sub_amax = np.max(np.abs(x), axis=-1)
    sub_scale = sub_amax / 3.0
    blk_max_sc = np.max(sub_scale, axis=-1)
    d_f16 = np.where(blk_max_sc > 0.0, blk_max_sc / 31.0, 1.0).astype("<f2")
    d_f32 = d_f16.astype(np.float32)

    ls_signed = np.clip(
        np.round(sub_scale / np.maximum(d_f32[:, None], 1e-8)), -32, 31
    ).astype(np.int32)
    ls_u6 = (ls_signed + 32).astype(np.uint8)
    dl = d_f32[:, None] * ls_signed.astype(np.float32)

    q_s = np.where(
        np.abs(dl[:, :, None]) > 1e-12,
        np.clip(
            np.round(x / np.where(np.abs(dl[:, :, None]) > 1e-12, dl[:, :, None], 1.0)), -4, 3
        ),
        0,
    ).astype(np.int32)
    q_u3 = (q_s + 4).astype(np.uint8)

    q_2_4_32 = q_u3.reshape(nb, 2, 4, 32)
    hmask = np.zeros((nb, 32), dtype=np.uint8)
    qs = np.zeros((nb, 2, 32), dtype=np.uint8)
    for h in range(2):
        for j in range(4):
            qs[:, h, :] |= (q_2_4_32[:, h, j, :] & np.uint8(3)) << np.uint8(2 * j)
            hmask |= ((q_2_4_32[:, h, j, :] >> np.uint8(2)) & np.uint8(1)) << np.uint8(4 * h + j)

    scales = np.zeros((nb, 12), dtype=np.uint8)
    for j in range(16):
        lv = ls_u6[:, j]
        if j < 8:
            scales[:, j] |= lv & np.uint8(0x0F)
        else:
            scales[:, j - 8] |= (lv & np.uint8(0x0F)) << np.uint8(4)
        scales[:, 8 + (j % 4)] |= (lv >> np.uint8(4)) << np.uint8(2 * (j // 4))

    qs_flat = qs.reshape(nb, 64)
    for i in range(nb):
        off = i * 110
        out[off : off + 32] = hmask[i].tobytes()
        out[off + 32 : off + 96] = qs_flat[i].tobytes()
        out[off + 96 : off + 108] = scales[i].tobytes()
        out[off + 108 : off + 110] = d_f16[i].tobytes()
    return bytes(out)


def _pack_k4_scales_mins(ls: np.ndarray, lm: np.ndarray) -> np.ndarray:
    nb = ls.shape[0]
    scales = np.zeros((nb, 12), dtype=np.uint8)
    for j in range(8):
        if j < 4:
            scales[:, j] = ls[:, j]
            scales[:, j + 4] = lm[:, j]
        else:
            scales[:, j + 4] = (ls[:, j] & np.uint8(0x0F)) | (
                (lm[:, j] & np.uint8(0x0F)) << np.uint8(4)
            )
            scales[:, j - 4] |= (ls[:, j] >> np.uint8(4)) << np.uint8(6)
            scales[:, j] |= (lm[:, j] >> np.uint8(4)) << np.uint8(6)
    return scales


def _encode_q4_k(arr: np.ndarray) -> bytes:
    x = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 8, 32)
    nb = x.shape[0]
    xmin = np.minimum(np.min(x, axis=-1), 0.0)
    xmax = np.max(x, axis=-1)
    mins = -xmin
    sub_scale = (xmax - xmin) / 15.0

    d_f16 = np.where(np.max(sub_scale, axis=-1) > 0, np.max(sub_scale, axis=-1) / 63.0, 1.0).astype("<f2")
    dmin_f16 = np.where(np.max(mins, axis=-1) > 0, np.max(mins, axis=-1) / 63.0, 1.0).astype("<f2")
    d_f32 = d_f16.astype(np.float32)
    dmin_f32 = dmin_f16.astype(np.float32)

    ls = np.clip(np.round(sub_scale / np.maximum(d_f32[:, None], 1e-8)), 0, 63).astype(np.uint8)
    lm = np.clip(np.round(mins / np.maximum(dmin_f32[:, None], 1e-8)), 0, 63).astype(np.uint8)
    d_eff = d_f32[:, None] * ls.astype(np.float32)
    m_eff = dmin_f32[:, None] * lm.astype(np.float32)

    q = np.where(
        d_eff[:, :, None] > 1e-12,
        np.clip(
            np.round((x + m_eff[:, :, None]) / np.where(d_eff[:, :, None] > 1e-12, d_eff[:, :, None], 1.0)),
            0,
            15,
        ),
        0,
    ).astype(np.uint8)
    scales = _pack_k4_scales_mins(ls, lm)
    q_pairs = q.reshape(nb, 4, 2, 32)
    qs = (q_pairs[:, :, 0, :] | (q_pairs[:, :, 1, :] << np.uint8(4))).reshape(nb, 128)

    out = bytearray(nb * 144)
    for i in range(nb):
        off = i * 144
        out[off : off + 2] = d_f16[i].tobytes()
        out[off + 2 : off + 4] = dmin_f16[i].tobytes()
        out[off + 4 : off + 16] = scales[i].tobytes()
        out[off + 16 : off + 144] = qs[i].tobytes()
    return bytes(out)


def _encode_q5_k(arr: np.ndarray) -> bytes:
    x = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 8, 32)
    nb = x.shape[0]
    xmin = np.minimum(np.min(x, axis=-1), 0.0)
    xmax = np.max(x, axis=-1)
    mins = -xmin
    sub_scale = (xmax - xmin) / 31.0

    d_f16 = np.where(np.max(sub_scale, axis=-1) > 0, np.max(sub_scale, axis=-1) / 63.0, 1.0).astype("<f2")
    dmin_f16 = np.where(np.max(mins, axis=-1) > 0, np.max(mins, axis=-1) / 63.0, 1.0).astype("<f2")
    d_f32 = d_f16.astype(np.float32)
    dmin_f32 = dmin_f16.astype(np.float32)

    ls = np.clip(np.round(sub_scale / np.maximum(d_f32[:, None], 1e-8)), 0, 63).astype(np.uint8)
    lm = np.clip(np.round(mins / np.maximum(dmin_f32[:, None], 1e-8)), 0, 63).astype(np.uint8)
    d_eff = d_f32[:, None] * ls.astype(np.float32)
    m_eff = dmin_f32[:, None] * lm.astype(np.float32)

    q = np.where(
        d_eff[:, :, None] > 1e-12,
        np.clip(
            np.round((x + m_eff[:, :, None]) / np.where(d_eff[:, :, None] > 1e-12, d_eff[:, :, None], 1.0)),
            0,
            31,
        ),
        0,
    ).astype(np.uint8)
    scales = _pack_k4_scales_mins(ls, lm)
    q_lo4 = q & np.uint8(0x0F)
    q_hi1 = (q >> np.uint8(4)) & np.uint8(1)
    q_pairs = q_lo4.reshape(nb, 4, 2, 32)
    qs = (q_pairs[:, :, 0, :] | (q_pairs[:, :, 1, :] << np.uint8(4))).reshape(nb, 128)
    qh = np.zeros((nb, 32), dtype=np.uint8)
    for j in range(8):
        qh |= q_hi1[:, j, :] << np.uint8(j)

    out = bytearray(nb * 176)
    for i in range(nb):
        off = i * 176
        out[off : off + 2] = d_f16[i].tobytes()
        out[off + 2 : off + 4] = dmin_f16[i].tobytes()
        out[off + 4 : off + 16] = scales[i].tobytes()
        out[off + 16 : off + 48] = qh[i].tobytes()
        out[off + 48 : off + 176] = qs[i].tobytes()
    return bytes(out)


def _build_synthetic_inkling2_gguf(
    path: Path,
    *,
    d: int = 512,
    inter: int = 256,
    num_experts: int = 8,
    h_q: int = 8,
    h_kv: int = 4,
    head_dim: int = 128,
    d_rel: int = 16,
    rel_extent: int = 1024,
    sconv_w: int = 4,
    vocab_size: int = 512,  # 512 / 4 chips = 128 cols/chip -> directly testable on dense_int8_linear_pallas!
    seed: int = 2026,
) -> dict[str, np.ndarray]:
    """Synthesize a 2-layer Inkling 2 GGUF (L0=SWA w/ Q5_K down, L1=Global w/ Q4_K down)."""
    rng = np.random.default_rng(seed)
    tensors: list[tuple[str, tuple[int, ...], GGMLType, bytes]] = []
    deq_truth: dict[str, np.ndarray] = {}

    def add_f32(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        tensors.append((name, a.shape, GGMLType.F32, a.astype("<f4").tobytes()))
        deq_truth[name] = a

    def add_bf16(name: str, arr: np.ndarray) -> None:
        raw = _encode_bf16(arr)
        tensors.append((name, arr.shape, GGMLType.BF16, raw))
        deq_truth[name] = dequantize_tensor(raw, GGMLType.BF16, arr.shape)

    def add_quant(name: str, arr: np.ndarray, gtype: GGMLType) -> None:
        if gtype == GGMLType.Q3_K:
            raw = _encode_q3_k(arr)
        elif gtype == GGMLType.Q4_K:
            raw = _encode_q4_k(arr)
        elif gtype == GGMLType.Q5_K:
            raw = _encode_q5_k(arr)
        else:
            raise ValueError(gtype)
        tensors.append((name, arr.shape, gtype, raw))
        deq_truth[name] = dequantize_tensor(raw, gtype, arr.shape)

    add_bf16("token_embd.weight", rng.normal(0, 0.05, size=(vocab_size, d)))
    add_f32("token_embd_norm.weight", 1.0 + 0.05 * rng.normal(size=(d,)))
    add_bf16("output.weight", rng.normal(0, 0.05, size=(vocab_size, d)))
    add_f32("output_norm.weight", 1.0 + 0.05 * rng.normal(size=(d,)))
    add_f32("output_res_query.weight", rng.normal(0, 0.2, size=(d,)))

    for layer_id, is_swa in ((0, True), (1, False)):
        p = f"blk.{layer_id}."
        add_bf16(p + "attn_q.weight", rng.normal(0, 0.05, size=(h_q * head_dim, d)))
        add_bf16(p + "attn_k.weight", rng.normal(0, 0.05, size=(h_kv * head_dim, d)))
        add_bf16(p + "attn_v.weight", rng.normal(0, 0.05, size=(h_kv * head_dim, d)))
        add_bf16(p + "attn_output.weight", rng.normal(0, 0.05, size=(d, h_q * head_dim)))
        add_bf16(p + "attn_gate.weight", rng.normal(0, 0.05, size=(h_q * head_dim, d)))
        add_bf16(p + "attn_rel.weight", rng.normal(0, 0.05, size=(h_q * d_rel, d)))
        add_bf16(p + "attn_sink_proj.weight", rng.normal(0, 0.05, size=(h_q, d)))

        add_f32(p + "attn_q_clip.weight", 1.0 + 0.1 * rng.normal(size=(h_q, head_dim)))
        add_f32(p + "attn_rel_clip.weight", 1.0 + 0.1 * rng.normal(size=(h_q, d_rel)))
        add_f32(p + "attn_rel_bias.weight", rng.normal(0, 0.2, size=(rel_extent, d_rel)))

        add_f32(p + "attn_k_conv.weight", rng.normal(0, 0.3, size=(h_kv * head_dim, sconv_w)))
        add_f32(p + "attn_v_conv.weight", rng.normal(0, 0.3, size=(h_kv * head_dim, sconv_w)))
        add_f32(p + "attn_post_conv.weight", rng.normal(0, 0.3, size=(d, sconv_w)))
        add_f32(p + "ffn_post_conv.weight", rng.normal(0, 0.3, size=(d, sconv_w)))

        if is_swa:
            add_f32(p + "attn_norm.weight", 1.0 + 0.05 * rng.normal(size=(d,)))
        else:
            add_f32(p + "attn_q_inp_norm.weight", 1.0 + 0.05 * rng.normal(size=(d,)))
            add_f32(p + "attn_k_inp_norm.weight", 1.0 + 0.05 * rng.normal(size=(d,)))
            add_f32(p + "attn_v_inp_norm.weight", 1.0 + 0.05 * rng.normal(size=(d,)))
            add_bf16(p + "attn_k_conv_proj.weight", rng.normal(0, 0.05, size=(h_kv * sconv_w, d)))
            add_bf16(p + "attn_v_conv_proj.weight", rng.normal(0, 0.05, size=(h_kv * sconv_w, d)))

        if layer_id > 0:
            add_f32(p + "attn_res_query.weight", rng.normal(0, 0.2, size=(1 if is_swa else 3, d)))
        add_f32(p + "ffn_res_query.weight", rng.normal(0, 0.2, size=(d,)))

        add_f32(p + "ffn_norm.weight", 1.0 + 0.05 * rng.normal(size=(d,)))
        add_f32(p + "ffn_gate_inp.weight", rng.normal(0, 0.05, size=(num_experts, d)))
        add_f32(p + "exp_probs_b.bias", rng.normal(0, 0.01, size=(num_experts,)))

        add_quant(
            p + "ffn_gate_up_exps.weight",
            rng.normal(0, 0.05, size=(num_experts, 2 * inter, d)),
            GGMLType.Q3_K,
        )
        add_quant(
            p + "ffn_down_exps.weight",
            rng.normal(0, 0.05, size=(num_experts, d, inter)),
            GGMLType.Q5_K if layer_id == 0 else GGMLType.Q4_K,
        )

    metadata = {
        "general.architecture": "inkling2",
        "inkling2.block_count": 2,
        "inkling2.embedding_length": d,
        "inkling2.expert_feed_forward_length": inter,
        "inkling2.expert_count": num_experts,
        "inkling2.attention.head_count": h_q,
        "inkling2.attention.head_count_kv": h_kv,
        "inkling2.attention.sliding_window_pattern": [True, False],
    }
    write_minimal_gguf(path, metadata, tensors, alignment=32, version=3)
    return deq_truth


def _parse_anthropic_sse_events(raw_chunks: list[str]) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for chunk in raw_chunks:
        ev_name = ""
        ev_data = ""
        for line in chunk.strip().splitlines():
            if line.startswith("event:"):
                ev_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                ev_data = line[len("data:") :].strip()
        events.append((ev_name, json.loads(ev_data)))
    return events


# ===========================================================================
# PART 1: v2 Compressed Streaming GGUF -> TPU v5p Packer Tests
# ===========================================================================
def test_v2_packer_e2e_quality_gate_size_and_pallas_interpret(tmp_path: Path):
    """Verify v2 compressed packing, exact byte savings vs v1, quality gate, and Pallas parity."""
    d, inter, num_experts, num_chips = 512, 256, 8, 4
    h_q, h_kv, head_dim, d_rel, vocab_size = 8, 4, 128, 16, 512
    gguf_path = tmp_path / "synthetic_inkling2_v2.gguf"
    v1_dir = tmp_path / "shards_v1"
    v2_dir = tmp_path / "shards_v2"

    deq_truth = _build_synthetic_inkling2_gguf(
        gguf_path,
        d=d,
        inter=inter,
        num_experts=num_experts,
        h_q=h_q,
        h_kv=h_kv,
        head_dim=head_dim,
        d_rel=d_rel,
        vocab_size=vocab_size,
        seed=2026,
    )

    m_v1 = pack_gguf_to_v5p_shards(gguf_path, v1_dir, num_chips=num_chips)
    m_v2 = pack_gguf_to_v5p_v2_shards(gguf_path, v2_dir, num_chips=num_chips)

    # ---- 1. Manifest & exact byte size reduction vs v1 ----
    assert m_v2["format"] == V2_MANIFEST_FORMAT
    assert json.loads((v2_dir / "manifest.json").read_text(encoding="utf-8")) == m_v2
    v1_bytes = m_v1["total_packed_bytes"]
    v2_bytes = m_v2["total_packed_bytes"]
    saved_bytes = v1_bytes - v2_bytes
    assert saved_bytes > 0
    assert m_v2["compression"]["estimated_v1_tensor_bytes"] == v1_bytes
    assert m_v2["compression"]["bytes_saved_vs_v1"] == saved_bytes

    print(
        f"\n[v2 Packer Size vs v1] v1={v1_bytes:,} B -> v2={v2_bytes:,} B "
        f"(saved {saved_bytes:,} B = {100.0 * saved_bytes / v1_bytes:.2f}%)"
    )

    # Confirm exact tensor dtypes & half-size properties on chip_0
    v1_l0 = np_load_file(str(v1_dir / "chip_0" / "layer_00.safetensors"))
    v2_l0 = np_load_file(str(v2_dir / "chip_0" / "layer_00.safetensors"))
    v1_g0 = np_load_file(str(v1_dir / "chip_0" / "globals.safetensors"))
    v2_g0 = np_load_file(str(v2_dir / "chip_0" / "globals.safetensors"))

    # Exact 50% scale bytes on moe.down: (E_loc, 1, 8, D//2) u32 == half of (E_loc, 1, 16, D) bf16
    assert "moe.down.scales_u32" in v2_l0
    assert "moe.down.scales" not in v2_l0
    assert v2_l0["moe.down.scales_u32"].shape == (2, inter // 256, 8, d // 2)
    assert v2_l0["moe.down.scales_u32"].dtype == np.uint32
    assert v2_l0["moe.down.scales_u32"].nbytes * 2 == v1_l0["moe.down.scales"].nbytes

    # INT8 dense attention & vocab tensors are ~half the bytes of v1 BF16
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "rel_proj"):
        v1_w = v1_l0[f"attn.{proj}.weight"]
        v2_w = v2_l0[f"attn.{proj}.w_i8"]
        v2_s = v2_l0[f"attn.{proj}.scales"]
        assert v2_w.dtype == np.int8
        assert v2_s.dtype == np.float32
        assert v2_w.shape == v1_w.shape
        assert v2_s.shape == (v1_w.shape[1],)
        ratio = (v2_w.nbytes + v2_s.nbytes) / v1_w.nbytes
        assert 0.50 < ratio < 0.52, f"{proj} byte ratio {ratio:.4f} not ~0.5x"

    assert (v2_g0["lm_head.w_i8"].nbytes + v2_g0["lm_head.scales"].nbytes) / v1_g0["output.weight"].nbytes < 0.52
    assert (v2_g0["token_embd.w_i8"].nbytes + v2_g0["token_embd.scales"].nbytes) / v1_g0["token_embd.weight"].nbytes < 0.52

    # Router, norms, attn_res, and short convs stay full precision (F32)
    with safe_open(str(v2_dir / "chip_0" / "layer_00.safetensors"), framework="flax") as sf:
        assert sf.get_slice("moe.router.weight").get_dtype() == "F32"
        assert sf.get_slice("moe.router.bias").get_dtype() == "F32"
        assert sf.get_slice("attn_norm.weight").get_dtype() == "F32"
        assert sf.get_slice("ffn_res_query.weight").get_dtype() == "F32"
        assert sf.get_slice("attn.k_conv.weight").get_dtype() == "F32"
        assert sf.get_slice("moe.down.scales_u32").get_dtype() == "U32"
        assert sf.get_slice("attn.q_proj.w_i8").get_dtype() == "I8"
        assert sf.get_slice("attn.q_proj.scales").get_dtype() == "F32"
    np.testing.assert_array_equal(v2_l0["moe.router.weight"], deq_truth["blk.0.ffn_gate_inp.weight"].T)

    # ---- 2. Automated post-pack quality gate (`verify_v2_shard_quality`) ----
    q_report = verify_v2_shard_quality(gguf_path, v2_dir, chip=0)
    print("\n" + q_report.summary())
    assert q_report.passed, q_report.summary()
    assert q_report.min_cosine_by_category["dense_int8"] > 0.9999
    assert q_report.min_cosine_by_category["lm_head_int8"] > 0.9999
    assert q_report.min_cosine_by_category["embed_int8"] > 0.9999
    assert q_report.min_cosine_by_category["moe_4bit_g32"] > 0.994
    assert q_report.min_cosine_by_category["moe_3bit"] > 0.98

    # ---- 3. Load chip_0 v2 shard directly into Pallas TPU kernels (`detect_races=True`) ----
    rng = np.random.default_rng(777)
    m = 16
    expert_ids = jnp.asarray([0, 1], dtype=jnp.int32)
    x_moe = jnp.asarray(rng.normal(0, 0.5, size=(2, m, d)), dtype=jnp.bfloat16)
    x_dense = jnp.asarray(rng.normal(0, 0.5, size=(m, d)), dtype=jnp.bfloat16)
    x_o = jnp.asarray(rng.normal(0, 0.5, size=(m, (h_q // num_chips) * head_dim)), dtype=jnp.bfloat16)
    router_w = jnp.asarray(rng.uniform(0.2, 1.5, size=(2, m)), dtype=jnp.float32)

    g0_flax = flax_load_file(str(v2_dir / "chip_0" / "globals.safetensors"))

    # LM head INT8 Pallas parity & FP32 reference cosine
    lm_res = check_interpret(
        functools.partial(dense_int8_linear_pallas, bm=16, bn=128, bk=256, out_dtype=jnp.float32),
        functools.partial(dense_int8_linear_ref, out_dtype=jnp.float32),
        (x_dense, g0_flax["lm_head.w_i8"], g0_flax["lm_head.scales"]),
        atol=1e-2,
        rtol=1e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert lm_res.passed, lm_res.summary()

    for layer_id in (0, 1):
        p = f"blk.{layer_id}."
        c0 = flax_load_file(str(v2_dir / "chip_0" / f"layer_{layer_id:02d}.safetensors"))

        # (a) 3-bit MoE Gate+Up+SiTU Pallas interpret
        gu_inputs = (
            x_moe,
            c0["moe.gate.lo2"],
            c0["moe.gate.hi1"],
            c0["moe.gate.scales"],
            c0["moe.up.lo2"],
            c0["moe.up.hi1"],
            c0["moe.up.scales"],
            expert_ids,
        )
        gu_res = check_interpret(
            functools.partial(moe_3bit_gate_up_situ_pallas, bn=128),
            moe_3bit_gate_up_situ_ref,
            gu_inputs,
            atol=1e-2,
            rtol=1e-2,
            detect_races=True,
            out_of_bounds_reads="raise",
        )
        assert gu_res.passed, gu_res.summary()

        # Run Pallas interpret chain: gate+up -> 4.5-bpw G=32 down + INT8 dense Q/K/V/O/Gate
        params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
        try:
            with pltpu.force_tpu_interpret_mode(params):
                h_pallas = moe_3bit_gate_up_situ_pallas(*gu_inputs, bn=128)
                dn_pallas = moe_4bit_down_g32_pallas(
                    h_pallas,
                    c0["moe.down.q4"],
                    c0["moe.down.scales_u32"],
                    expert_ids,
                    router_w,
                    bn=256,
                )
                q_pallas = dense_int8_linear_pallas(
                    x_dense, c0["attn.q_proj.w_i8"], c0["attn.q_proj.scales"], bm=16, bn=256, bk=256
                )
                k_pallas = dense_int8_linear_pallas(
                    x_dense, c0["attn.k_proj.w_i8"], c0["attn.k_proj.scales"], bm=16, bn=128, bk=256
                )
                o_pallas = dense_int8_linear_pallas(
                    x_o, c0["attn.o_proj.w_i8"], c0["attn.o_proj.scales"], bm=16, bn=256, bk=256
                )
        finally:
            pltpu.reset_tpu_interpret_mode_state()

        # (b) 4.5-bpw G=32 MoE Down Pallas vs ref parity (`detect_races=True`)
        dn_res = check_interpret(
            functools.partial(moe_4bit_down_g32_pallas, bn=256),
            moe_4bit_down_g32_ref,
            (h_pallas, c0["moe.down.q4"], c0["moe.down.scales_u32"], expert_ids, router_w),
            atol=1e-2,
            rtol=1e-2,
            detect_races=True,
            out_of_bounds_reads="raise",
        )
        assert dn_res.passed, dn_res.summary()

        # (c) Dense INT8 Q & O Pallas vs ref parity (`detect_races=True`)
        q_res = check_interpret(
            functools.partial(dense_int8_linear_pallas, bm=16, bn=256, bk=256),
            dense_int8_linear_ref,
            (x_dense, c0["attn.q_proj.w_i8"], c0["attn.q_proj.scales"]),
            atol=1e-2,
            rtol=1e-2,
            detect_races=True,
            out_of_bounds_reads="raise",
        )
        assert q_res.passed, q_res.summary()

        # (d) Direct numerical parity against FP32 dequantized GGUF matmuls!
        x_moe_f32 = np.asarray(x_moe, dtype=np.float32)
        h_pallas_f32 = np.asarray(h_pallas, dtype=np.float32)
        dn_pallas_f32 = np.asarray(dn_pallas, dtype=np.float32)
        gu_deq = deq_truth[p + "ffn_gate_up_exps.weight"]
        dn_deq = deq_truth[p + "ffn_down_exps.weight"]

        h_fp32 = np.stack(
            [
                np.asarray(
                    softcapped_situ(
                        jnp.asarray(x_moe_f32[s] @ gu_deq[s, :inter, :].T),
                        jnp.asarray(x_moe_f32[s] @ gu_deq[s, inter:, :].T),
                    ),
                    dtype=np.float32,
                )
                for s in range(2)
            ],
            axis=0,
        )
        dn_fp32 = np.stack(
            [
                (h_pallas_f32[s] @ dn_deq[s].T) * np.asarray(router_w[s], dtype=np.float32)[:, None]
                for s in range(2)
            ],
            axis=0,
        )

        x_dense_f32 = np.asarray(x_dense, dtype=np.float32)
        x_o_f32 = np.asarray(x_o, dtype=np.float32)
        h_q_loc = h_q // num_chips
        h_kv_loc = h_kv // num_chips
        wq_c0 = deq_truth[p + "attn_q.weight"].reshape(h_q, head_dim, d)[:h_q_loc].reshape(-1, d).T
        wk_c0 = deq_truth[p + "attn_k.weight"].reshape(h_kv, head_dim, d)[:h_kv_loc].reshape(-1, d).T
        wo_c0 = deq_truth[p + "attn_output.weight"].reshape(d, h_q, head_dim)[:, :h_q_loc, :].reshape(d, -1).T

        cos_gu = _cosine(h_pallas_f32, h_fp32)
        cos_dn = _cosine(dn_pallas_f32, dn_fp32)
        cos_q = _cosine(np.asarray(q_pallas, np.float32), x_dense_f32 @ wq_c0)
        cos_k = _cosine(np.asarray(k_pallas, np.float32), x_dense_f32 @ wk_c0)
        cos_o = _cosine(np.asarray(o_pallas, np.float32), x_o_f32 @ wo_c0)
        print(
            f"[v2 Layer {layer_id} chip_0 Pallas vs FP32 GGUF] "
            f"3b_gu={cos_gu:.5f}, 4.5b_dn={cos_dn:.5f}, i8_Q={cos_q:.6f}, i8_K={cos_k:.6f}, i8_O={cos_o:.6f}"
        )
        assert cos_gu > 0.975
        assert cos_dn > 0.994
        assert cos_q > 0.9998
        assert cos_k > 0.9998
        assert cos_o > 0.9998


def test_v2_packer_fused_qkv_mega_fail_fast_cli_and_tpu_runner(tmp_path: Path):
    """Verify pre-fused `attn.qkv_mega`, fail-fast quality gate, CLI `--verify`, and `TPUv5pRunner`."""
    d, inter, num_experts, num_chips = 512, 256, 8, 4
    h_q, h_kv, head_dim = 8, 4, 128
    gguf_path = tmp_path / "inkling2_mega.gguf"
    mega_dir = tmp_path / "shards_mega"
    cli_dir = tmp_path / "shards_cli"

    deq_truth = _build_synthetic_inkling2_gguf(
        gguf_path,
        d=d,
        inter=inter,
        num_experts=num_experts,
        h_q=h_q,
        h_kv=h_kv,
        head_dim=head_dim,
        seed=3030,
    )

    # 1. Pre-fused SWA `attn.qkv_mega.{w_i8,scales}` + Pallas interpret check
    m_mega = pack_gguf_to_v5p_v2_shards(
        gguf_path, mega_dir, num_chips=num_chips, fuse_qkv_mega=True
    )
    assert m_mega["compression"]["fuse_qkv_mega"] is True
    c0_l0 = flax_load_file(str(mega_dir / "chip_0" / "layer_00.safetensors"))
    c0_l1 = flax_load_file(str(mega_dir / "chip_0" / "layer_01.safetensors"))
    # SWA layer 0 has fused qkv_mega (256 + 128 + 128 + 256 = 768 = 3 * 256 cols); global layer 1 stays split
    assert "attn.qkv_mega.w_i8" in c0_l0
    assert "attn.q_proj.w_i8" not in c0_l0
    assert c0_l0["attn.qkv_mega.w_i8"].shape == (d, 768)
    assert c0_l0["attn.qkv_mega.scales"].shape == (768,)
    assert "attn.q_proj.w_i8" in c0_l1 and "attn.qkv_mega.w_i8" not in c0_l1

    mega_q = verify_v2_shard_quality(gguf_path, mega_dir, chip=0)
    assert mega_q.passed, mega_q.summary()

    rng = np.random.default_rng(42)
    x = jnp.asarray(rng.normal(0, 0.5, size=(16, d)), dtype=jnp.bfloat16)
    res_mega = check_interpret(
        functools.partial(dense_int8_linear_pallas, bm=16, bn=256, bk=256),
        dense_int8_linear_ref,
        (x, c0_l0["attn.qkv_mega.w_i8"], c0_l0["attn.qkv_mega.scales"]),
        atol=1e-2,
        rtol=1e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_mega.passed, res_mega.summary()

    # Check concatenated FP32 reference matches dequantized qkv_mega
    w_mega_deq = np.asarray(
        dequantize_dense_int8(c0_l0["attn.qkv_mega.w_i8"], c0_l0["attn.qkv_mega.scales"]),
        dtype=np.float32,
    )
    ref_cat = np.concatenate(
        [
            deq_truth["blk.0.attn_q.weight"].reshape(h_q, head_dim, d)[:2].reshape(-1, d).T,
            deq_truth["blk.0.attn_k.weight"].reshape(h_kv, head_dim, d)[:1].reshape(-1, d).T,
            deq_truth["blk.0.attn_v.weight"].reshape(h_kv, head_dim, d)[:1].reshape(-1, d).T,
            deq_truth["blk.0.attn_gate.weight"].reshape(h_q, head_dim, d)[:2].reshape(-1, d).T,
        ],
        axis=1,
    )
    assert _cosine(w_mega_deq, ref_cat) > 0.9999

    # 2. Fail-fast quality gate catches corrupted shard tensor immediately
    l0_path = mega_dir / "chip_0" / "layer_00.safetensors"
    corrupted = dict(np_load_file(str(l0_path)))
    corrupted["moe.down.scales_u32"] = np.zeros_like(corrupted["moe.down.scales_u32"])
    np_save_file(corrupted, str(l0_path))
    with pytest.raises(ShardQualityError) as exc_info:
        verify_v2_shard_quality(gguf_path, mega_dir, chip=0, raise_on_failure=True)
    assert not exc_info.value.report.passed
    assert "L00.moe.down" in exc_info.value.report.failed_tensors

    # 3. Streaming CLI with positional `<gguf> <out_dir> --num-chips 4 --verify`
    rc = v2_packer_cli_main([str(gguf_path), str(cli_dir), "--num-chips", "4", "--verify"])
    assert rc == 0
    assert (cli_dir / "manifest.json").is_file()

    # 4. TPUv5pRunner loads v2 manifest & exposes exact Pallas TPU v5p kernel bindings
    tpu_runner = TPUv5pRunner(TPUv5pRunnerConfig(shard_dir=cli_dir, num_chips=4))
    loaded = tpu_runner.load_manifest()
    assert loaded["format"] == V2_MANIFEST_FORMAT
    assert tpu_runner.select_decode_kernel(DecodeDispatchMode.SHARED_PREFIX_INT8) is shared_prefix_paged_decode_int8_pallas
    assert tpu_runner.select_decode_kernel(DecodeDispatchMode.SPLITK_INT8) is global_splitk_paged_decode_int8_pallas
    assert tpu_runner.select_decode_kernel(DecodeDispatchMode.ADAPTIVE_FWHT_INT4) is adaptive_near_int8_far_fwht_int4_decode_pallas


# ===========================================================================
# PART 2: 291K Claude Code Continuous-Batching Serving Engine & API Tests
# ===========================================================================
def _make_test_engine(
    *,
    num_global_pages: int = 80,
    num_local_pages: int = 126,
    global_kv_dtype: str = "int8",
    chunk_size: int = 2048,
    swap_watermark: float = 0.85,
    num_global_layers: int = 2,
    num_local_layers: int = 4,
    h_kv: int = 2,
    head_dim: int = 16,
    hidden_size: int = 32,
) -> tuple[Inkling2ServingEngine, LocalMockRunner, KVSessionManager]:
    pool = PagedKVPool(
        num_global_pages=num_global_pages,
        num_local_pages=num_local_pages,
        num_global_layers=num_global_layers,
        num_local_layers=num_local_layers,
        h_kv=h_kv,
        page_size=128,
        head_dim=head_dim,
        global_kv_dtype=global_kv_dtype,  # type: ignore[arg-type]
        allocate_storage=True,
    )
    kv_mgr = KVSessionManager(pool, hidden_size=hidden_size)
    tok = SimpleByteTokenizer()
    runner = LocalMockRunner(tokenizer=tok)
    cfg = EngineConfig(
        chunk_size=chunk_size,
        swap_watermark=swap_watermark,
        eos_token_id=tok.eos_token_id,
    )
    engine = Inkling2ServingEngine(kv_mgr, runner, tokenizer=tok, config=cfg)
    return engine, runner, kv_mgr


def test_engine_12_concurrent_sessions_3_repos_radix_dedup_and_shared_prefix_batching():
    """12 concurrent Claude Code sessions across 3 repos -> >3x Radix dedup + shared-prefix decode."""
    engine, runner, kv_mgr = _make_test_engine(
        num_global_pages=80,
        num_local_pages=13 * 9,  # 13 resident sessions' SWA rings
        chunk_size=2048,
        swap_watermark=0.98,
    )
    rng = np.random.default_rng(123)

    # Shared system prompt + tools (4 full 128-tok pages = 512 tokens)
    sys_prefix = rng.integers(20, 120, size=(4 * 128,), dtype=np.int32).tolist()
    # 3 distinct repo prefixes (each 6 full 128-tok pages = 768 tokens -> 10 shared pages/repo!)
    repo_prefixes = [
        sys_prefix + rng.integers(20, 120, size=(6 * 128,), dtype=np.int32).tolist()
        for _ in range(3)
    ]

    # Step 1: Warm the first session per repo so repo prefixes populate RadixPrefixCache
    reqs = []
    for repo_idx in range(3):
        sid = f"repo{repo_idx}_s0"
        runner.queue_response_text(sid, "fixed-step-0123")
        suffix = rng.integers(120, 200, size=(80,), dtype=np.int32).tolist()
        r = engine.submit_turn(
            GenerationRequest(
                session_id=sid,
                token_ids=repo_prefixes[repo_idx] + suffix,
                max_tokens=32,
                cache_prefix_hint=10 * 128,
            )
        )
        reqs.append(r)

    # Complete 1 prefill step per warm session so all 3 repo prefixes are in RadixPrefixCache
    for _ in range(3):
        engine.step()

    # Step 2: Admit the remaining 9 concurrent sessions (3 more per repo = 12 total!)
    for repo_idx in range(3):
        for s_idx in range(1, 4):
            sid = f"repo{repo_idx}_s{s_idx}"
            runner.queue_response_text(sid, f"reply-r{repo_idx}-s{s_idx}-ok")
            suffix = rng.integers(120, 200, size=(75 + s_idx,), dtype=np.int32).tolist()
            r = engine.submit_turn(
                GenerationRequest(
                    session_id=sid,
                    token_ids=repo_prefixes[repo_idx] + suffix,
                    max_tokens=32,
                    cache_prefix_hint=10 * 128,
                )
            )
            # Zero re-prefill on cached 10-page (1,280-token) system + repo prefix!
            assert r.cached_prefix_tokens == 10 * 128, (
                f"{sid}: expected 1280 cached prefix tokens, got {r.cached_prefix_tokens}"
            )
            assert r.uncached_input_tokens == len(suffix)
            reqs.append(r)

    # Run all 12 concurrent sessions to completion
    reports = engine.run_until_idle()
    assert all(r.finished for r in reqs)

    # Verify Radix dedup > 3x global page savings across all 12 sessions
    stats = kv_mgr.stats()
    m = engine.metrics()
    print(
        f"\n[12 Concurrent Sessions / 3 Repos] logical_global={stats.total_logical_global_pages}p, "
        f"physical_global={stats.global_pages_used}p, dedup={stats.physical_global_dedup_ratio:.2f}x | "
        f"shared_prefix_steps={m['scheduler']['shared_prefix_decode_steps']}, "
        f"splitk_steps={m['scheduler']['splitk_int8_decode_steps']}"
    )
    # 12 sessions * 11 logical pages = 132 logical vs 4(sys) + 3*6(repos) + 12*1(private) = 34 physical -> 3.88x!
    assert stats.total_logical_global_pages == 132
    assert stats.global_pages_used == 34
    assert stats.physical_global_dedup_ratio > 3.0

    # Verify adaptive shared-prefix decode batching grouped repo peers together with 10 shared pages
    sp_calls = [c for c in runner.decode_calls if c["dispatch_mode"] == DecodeDispatchMode.SHARED_PREFIX_INT8.value]
    assert len(sp_calls) > 0
    assert any(c["batch_size"] >= 3 and c["prefix_pages_shared"] == 10 for c in sp_calls)
    assert m["scheduler"]["shared_prefix_decode_steps"] > 0

    # Verify zero page leaks when all 12 sessions close
    for r in reqs:
        engine.close_session(r.session_id)
    engine.evict_unused_prefixes()
    end_stats = kv_mgr.stats()
    assert end_stats.global_pages_used == 0
    assert end_stats.local_pages_used == 0
    assert end_stats.host_ram_used_bytes_per_chip == 0
    assert end_stats.active_sessions == 0 and end_stats.paused_sessions == 0

    # Verify unshared fallback modes: Split-K INT8 (on INT8 pool) & Adaptive FWHT-INT4 (on INT4 pool)
    runner.queue_response_text("solo_i8", "abcdef")
    engine.submit_turn(
        GenerationRequest(session_id="solo_i8", token_ids=rng.integers(20, 120, size=(200,)).tolist(), max_tokens=16)
    )
    engine.run_until_idle()
    assert engine.metrics()["scheduler"]["splitk_int8_decode_steps"] > 0
    engine.close_session("solo_i8", evict_unreferenced_prefix=True)

    eng_i4, run_i4, mgr_i4 = _make_test_engine(global_kv_dtype="int4")
    run_i4.queue_response_text("solo_i4", "abcdef")
    eng_i4.submit_turn(
        GenerationRequest(session_id="solo_i4", token_ids=rng.integers(20, 120, size=(200,)).tolist(), max_tokens=16)
    )
    eng_i4.run_until_idle()
    assert eng_i4.metrics()["scheduler"]["adaptive_fwht_int4_decode_steps"] > 0
    eng_i4.close_session("solo_i4", evict_unreferenced_prefix=True)
    assert mgr_i4.stats().global_pages_used == 0


def test_engine_chunked_prefill_never_starves_decode():
    """`chunk_size=128` splits a 600-token prompt into 5 chunks while active decode runs every step."""
    engine, runner, kv_mgr = _make_test_engine(chunk_size=128)
    rng = np.random.default_rng(456)

    # 1. Start Session A and complete its 64-token prefill so it is actively decoding
    runner.queue_response_text("sess_decode", "ABCDEFGHIJKL")  # 12 decode tokens
    req_a = engine.submit_turn(
        GenerationRequest(
            session_id="sess_decode",
            token_ids=rng.integers(20, 120, size=(64,), dtype=np.int32).tolist(),
            max_tokens=32,
        )
    )
    step0 = engine.step()
    assert step0.prefill_chunks_executed == 1
    assert engine.decode_queue_depth == 1
    assert len(req_a.generated_tokens) == 1

    # 2. While Session A is actively decoding, submit Session B with a 600-token prompt!
    runner.queue_response_text("sess_long_prefill", "DONE!")
    req_b = engine.submit_turn(
        GenerationRequest(
            session_id="sess_long_prefill",
            token_ids=rng.integers(20, 120, size=(600,), dtype=np.int32).tolist(),
            max_tokens=16,
        )
    )

    chunk_sizes_observed: list[int] = []
    decode_during_prefill_steps: list[bool] = []

    while req_b.is_prefilling:
        rep = engine.step()
        chunk_sizes_observed.append(rep.prefill_tokens_processed)
        decode_during_prefill_steps.append("sess_decode" in rep.decode_sessions)

    print(
        f"\n[Chunked Prefill] 600-tok prompt split into {len(chunk_sizes_observed)} chunks: "
        f"{chunk_sizes_observed} | sess_decode advanced on EVERY chunk step: {decode_during_prefill_steps}"
    )
    assert req_b.prefill_chunks_executed == 5
    assert chunk_sizes_observed == [128, 128, 128, 128, 88]
    # Zero decode starvation: active decode session emitted a token on ALL 5 prefill chunk steps!
    assert all(decode_during_prefill_steps)

    engine.run_until_idle()
    assert req_a.finished and req_b.finished
    assert engine.tokenizer.decode(req_a.generated_tokens) == "ABCDEFGHIJKL"
    assert engine.tokenizer.decode(req_b.generated_tokens) == "DONE!"

    engine.close_session("sess_decode", evict_unreferenced_prefix=True)
    engine.close_session("sess_long_prefill", evict_unreferenced_prefix=True)
    assert kv_mgr.stats().global_pages_used == 0
    assert kv_mgr.stats().local_pages_used == 0


def test_engine_hbm_pressure_auto_swap_and_bit_exact_tool_result_restore():
    """Auto-swap paused session to host RAM under HBM pressure -> poison HBM -> bit-exact restore on tool_result."""
    # Tight pool: 20 global pages, 3 * 9 = 27 local SWA pages, swap_watermark = 0.70
    engine, runner, kv_mgr = _make_test_engine(
        num_global_pages=20,
        num_local_pages=27,
        chunk_size=512,
        swap_watermark=0.70,
    )
    rng = np.random.default_rng(789)
    shared_prefix = rng.integers(20, 120, size=(2 * 128,), dtype=np.int32).tolist()  # 2 shared pages

    # ---- Turn 1 on target session `sess_target` (2 shared pages + 2.5 private pages = 5 logical pages) ----
    target_t1_prompt = shared_prefix + rng.integers(120, 220, size=(310,), dtype=np.int32).tolist()
    runner.queue_response_text("sess_target", "run_tool")
    req_t1 = engine.submit_turn(
        GenerationRequest(
            session_id="sess_target",
            token_ids=target_t1_prompt,
            max_tokens=16,
            cache_prefix_hint=2 * 128,
        )
    )
    engine.run_until_idle()
    assert req_t1.finished
    sess_target = kv_mgr.sessions["sess_target"]
    assert sess_target.status == SessionStatus.PAUSED

    # Snapshot EVERY bit of `sess_target`'s resident KV pages + SWA ring + ConvStateBundle
    pre_seq_len = sess_target.seq_len
    pre_tokens = sess_target.token_ids.copy()
    pre_global_pages = kv_mgr.get_session_global_pages("sess_target")
    pre_global_snaps = [kv_mgr.pool.read_global_page(pid) for pid in pre_global_pages]
    pre_swa_snap = kv_mgr.pool.read_local_ring(sess_target.swa_pages)
    assert sess_target.conv_state is not None
    pre_conv = sess_target.conv_state.copy()

    # ---- Admit 2 more concurrent sessions to push utilization past `swap_watermark = 0.70` ----
    for idx in (1, 2):
        sid = f"sess_pressure_{idx}"
        runner.queue_response_text(sid, f"busy-{idx}")
        prompt = shared_prefix + rng.integers(120, 220, size=(420,), dtype=np.int32).tolist()
        engine.submit_turn(GenerationRequest(session_id=sid, token_ids=prompt, max_tokens=16))
    engine.run_until_idle()

    # `sess_target` (oldest LRU PAUSED session) must have been auto-swapped to host RAM!
    assert kv_mgr.sessions["sess_target"].status == SessionStatus.SWAPPED_OUT
    mid_metrics = engine.metrics()
    assert mid_metrics["sessions"]["swapped"] >= 1
    assert mid_metrics["memory"]["host_ram_used_mib_per_chip"] > 0.0
    assert mid_metrics["scheduler"]["total_swap_outs"] >= 1

    # Poison every free global & local page in HBM3 to prove swap_in restores genuinely from host RAM
    for free_g in list(kv_mgr.pool._free_global):
        kv_mgr.pool.poison_global_page(free_g)
    for free_l in list(kv_mgr.pool._free_local):
        kv_mgr.pool.poison_local_page(free_l)

    # ---- Turn 2 (`tool_result` follow-up) on `sess_target` -> transparent swap_in + bit-exact check ----
    tool_result_delta = rng.integers(50, 110, size=(90,), dtype=np.int32).tolist()
    target_t2_prompt = pre_tokens.tolist() + tool_result_delta
    runner.queue_response_text("sess_target", "all_tests_pass")
    req_t2 = engine.submit_turn(
        GenerationRequest(
            session_id="sess_target",
            token_ids=target_t2_prompt,
            max_tokens=32,
        )
    )
    assert req_t2.swap_in_metrics is not None
    assert req_t2.cached_prefix_tokens == pre_seq_len
    assert req_t2.uncached_input_tokens == len(tool_result_delta)
    assert kv_mgr.sessions["sess_target"].status == SessionStatus.ACTIVE

    # Verify 100% BIT-EXACT (max_abs = 0.0) restoration of ALL prior global pages, SWA ring, & conv state!
    restored_global_pages = kv_mgr.get_session_global_pages("sess_target")
    assert len(restored_global_pages) == len(pre_global_snaps)
    for idx_p, (pid, expected_snap) in enumerate(zip(restored_global_pages, pre_global_snaps)):
        got_snap = kv_mgr.pool.read_global_page(pid)
        assert np.array_equal(got_snap.k_data, expected_snap.k_data), f"Global K mismatch at page {idx_p}"
        assert np.array_equal(got_snap.v_data, expected_snap.v_data), f"Global V mismatch at page {idx_p}"
        assert np.array_equal(got_snap.k_scales, expected_snap.k_scales)
        assert np.array_equal(got_snap.v_scales, expected_snap.v_scales)

    got_swa = kv_mgr.pool.read_local_ring(kv_mgr.sessions["sess_target"].swa_pages)
    assert np.array_equal(got_swa.k_data, pre_swa_snap.k_data)
    assert np.array_equal(got_swa.v_data, pre_swa_snap.v_data)
    assert np.array_equal(got_swa.k_scales, pre_swa_snap.k_scales)
    assert np.array_equal(got_swa.v_scales, pre_swa_snap.v_scales)
    assert kv_mgr.sessions["sess_target"].conv_state is not None
    assert kv_mgr.sessions["sess_target"].conv_state.bit_equal(pre_conv)

    print(
        f"\n[Auto-Swap & Bit-Exact Restore] {req_t2.swap_in_metrics.summary()} | "
        f"zero re-prefill on {pre_seq_len} Turn-1 tokens, max_abs=0.0 across global KV + SWA ring + conv_state!"
    )

    # Finish Turn 2, then close ALL sessions and verify ZERO leaks
    engine.run_until_idle()
    assert req_t2.finished
    assert engine.tokenizer.decode(req_t2.generated_tokens) == "all_tests_pass"
    assert engine.metrics()["scheduler"]["total_swap_ins"] >= 1

    for sid in ("sess_target", "sess_pressure_1", "sess_pressure_2"):
        engine.close_session(sid)
    engine.evict_unused_prefixes()
    end = kv_mgr.stats()
    assert end.global_pages_used == 0
    assert end.local_pages_used == 0
    assert end.host_ram_used_bytes_per_chip == 0


def test_anthropic_messages_sse_json_tool_use_cache_control_and_openai_http_metrics():
    """Round-trip Anthropic `/v1/messages` (JSON + SSE + tool_use/tool_result + cache_control),
    OpenAI `/v1/chat/completions` (JSON + SSE), `/health`, `/metrics`, and live HTTP server."""
    engine, runner, kv_mgr = _make_test_engine(num_global_pages=64, num_local_pages=90, chunk_size=256)
    api = ServingAPIHandler(engine)

    # Long system prompt (> 256 bytes -> >= 2 pinned 128-token blocks via cache_control)
    system_blocks = [
        {
            "type": "text",
            "text": (
                "You are Claude Code running on Inkling 2 Small (4-chip TPU v5p-8, 291K context). "
                "Follow Torad Labs engineering standards rigorously. "
                + ("Repo context: models/inkling2_small/spec.py HIDDEN_SIZE=4608. " * 6)
            ),
            "cache_control": {"type": "ephemeral"},
        }
    ]
    tools_schema = [
        {
            "name": "read_file",
            "description": "Read a file from the workspace",
            "input_schema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            "cache_control": {"type": "ephemeral"},
        }
    ]

    # ---- 1. Anthropic `/v1/messages` Turn 1 (non-streaming JSON + tool_use + cache_control) ----
    sid = "claude_code_sess_1"
    runner.queue_response_text(
        sid,
        'Checking spec.py. <tool_use>{"id":"toolu_01","name":"read_file","input":{"path":"spec.py"}}</tool_use>',
    )
    t1_payload = {
        "model": "inkling-2-small",
        "max_tokens": 256,
        "system": system_blocks,
        "tools": tools_schema,
        "metadata": {"session_id": sid},
        "messages": [{"role": "user", "content": "What is HIDDEN_SIZE in spec.py?"}],
    }
    resp_t1 = api.handle_anthropic_messages(t1_payload)
    assert resp_t1["type"] == "message"
    assert resp_t1["role"] == "assistant"
    assert resp_t1["stop_reason"] == "tool_use"
    assert len(resp_t1["content"]) == 2
    assert resp_t1["content"][0] == {"type": "text", "text": "Checking spec.py. "}
    assert resp_t1["content"][1] == {
        "type": "tool_use",
        "id": "toolu_01",
        "name": "read_file",
        "input": {"path": "spec.py"},
    }
    assert resp_t1["usage"]["cache_creation_input_tokens"] > 256
    assert resp_t1["usage"]["output_tokens"] > 0
    assert len(kv_mgr._pinned_prefixes) >= 2  # ephemeral cache_control pinned prefix blocks!

    # ---- 2. Anthropic `/v1/messages` Turn 2 (`tool_result` + streaming SSE + Radix cache hit) ----
    runner.queue_response_text(sid, "HIDDEN_SIZE is 4608 (36 x 128 MXU aligned).")
    t2_payload = {
        "model": "inkling-2-small",
        "max_tokens": 256,
        "stream": True,
        "system": system_blocks,
        "tools": tools_schema,
        "metadata": {"session_id": sid},
        "messages": [
            {"role": "user", "content": "What is HIDDEN_SIZE in spec.py?"},
            {"role": "assistant", "content": resp_t1["content"]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_01",
                        "content": "HIDDEN_SIZE = 4608",
                    }
                ],
            },
        ],
    }
    raw_sse = list(api.stream_anthropic_messages(t2_payload))
    events = _parse_anthropic_sse_events(raw_sse)
    event_names = [name for name, _ in events]
    assert event_names[0] == "message_start"
    assert "content_block_start" in event_names
    assert "content_block_delta" in event_names
    assert "content_block_stop" in event_names
    assert event_names[-2] == "message_delta"
    assert event_names[-1] == "message_stop"

    streamed_text = "".join(
        data["delta"]["text"]
        for name, data in events
        if name == "content_block_delta" and data["delta"]["type"] == "text_delta"
    )
    assert streamed_text == "HIDDEN_SIZE is 4608 (36 x 128 MXU aligned)."
    # Radix cache hit across Turn 1's pinned system + tools + user message!
    assert events[0][1]["message"]["usage"]["cache_read_input_tokens"] >= 512
    assert events[-2][1]["delta"]["stop_reason"] == "end_turn"

    # ---- 3. Anthropic streaming SSE with `tool_use` block (verifies lookahead buffer) ----
    sid_tool_sse = "claude_code_sess_tool_sse"
    runner.queue_response_text(
        sid_tool_sse,
        'Let me run pytest. <tool_use>{"id":"toolu_02","name":"read_file","input":{"path":"a.py"}}</tool_use>',
    )
    tool_sse_events = _parse_anthropic_sse_events(
        list(
            api.stream_anthropic_messages(
                {
                    "model": "inkling-2-small",
                    "max_tokens": 256,
                    "stream": True,
                    "system": system_blocks,
                    "tools": tools_schema,
                    "metadata": {"session_id": sid_tool_sse},
                    "messages": [{"role": "user", "content": "Check a.py"}],
                }
            )
        )
    )
    # Text block must NOT contain any leaked `<tool_use>` fragment, and tool_use block must stream JSON!
    text_deltas = "".join(
        d["delta"]["text"]
        for n, d in tool_sse_events
        if n == "content_block_delta" and d["delta"]["type"] == "text_delta"
    )
    json_deltas = "".join(
        d["delta"]["partial_json"]
        for n, d in tool_sse_events
        if n == "content_block_delta" and d["delta"]["type"] == "input_json_delta"
    )
    assert text_deltas == "Let me run pytest. "
    assert json.loads(json_deltas) == {"path": "a.py"}
    assert tool_sse_events[-2][1]["delta"]["stop_reason"] == "tool_use"
    # Second session sharing `system_blocks + tools_schema` gets instant Radix prefix hit!
    assert tool_sse_events[0][1]["message"]["usage"]["cache_read_input_tokens"] >= 512

    # ---- 4. OpenAI `/v1/chat/completions` (non-streaming JSON + streaming SSE) ----
    oai_sid = "oai_sess_1"
    runner.queue_response_text(oai_sid, "OpenAI adapter ready.")
    oai_resp = api.handle_openai_chat_completions(
        {
            "model": "inkling-2-small",
            "user": oai_sid,
            "max_tokens": 128,
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Status?"},
            ],
        }
    )
    assert oai_resp["object"] == "chat.completion"
    assert oai_resp["choices"][0]["message"]["content"] == "OpenAI adapter ready."
    assert oai_resp["choices"][0]["finish_reason"] == "stop"
    assert oai_resp["usage"]["total_tokens"] == (
        oai_resp["usage"]["prompt_tokens"] + oai_resp["usage"]["completion_tokens"]
    )

    runner.queue_response_text(oai_sid, "Streaming works!")
    oai_sse = list(
        api.stream_openai_chat_completions(
            {
                "model": "inkling-2-small",
                "user": oai_sid,
                "stream": True,
                "max_tokens": 128,
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Status?"},
                    {"role": "assistant", "content": "OpenAI adapter ready."},
                    {"role": "user", "content": "Confirm streaming."},
                ],
            }
        )
    )
    assert oai_sse[-1].strip() == "data: [DONE]"
    oai_text = "".join(
        json.loads(line[len("data:") :].strip())["choices"][0]["delta"].get("content", "")
        for line in oai_sse[:-1]
    )
    assert oai_text == "Streaming works!"

    # ---- 5. Live stdlib HTTP server round-trip: `/health`, `/metrics`, `/v1/messages` ----
    server = create_http_server(api, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r_health:
            health = json.loads(r_health.read().decode("utf-8"))
        assert health["status"] == "ok" and health["ready"] is True

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as r_metrics:
            metrics = json.loads(r_metrics.read().decode("utf-8"))
        assert set(metrics.keys()) >= {"sessions", "prefix_cache", "memory", "scheduler"}
        assert metrics["sessions"]["paused"] == 3
        assert metrics["prefix_cache"]["dedup_ratio"] >= 1.0
        assert "hbm_used_gib_per_chip" in metrics["memory"]
        assert "host_ram_used_mib_per_chip" in metrics["memory"]
        assert "chunked_prefill_queue_depth" in metrics["scheduler"]

        # Live POST /v1/messages over HTTP
        runner.queue_response_text("http_sess", "HTTP OK")
        req_http = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/messages",
            data=json.dumps(
                {
                    "model": "inkling-2-small",
                    "max_tokens": 64,
                    "metadata": {"session_id": "http_sess"},
                    "messages": [{"role": "user", "content": "Ping"}],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_http, timeout=5) as r_msg:
            msg_json = json.loads(r_msg.read().decode("utf-8"))
        assert msg_json["content"] == [{"type": "text", "text": "HTTP OK"}]

        print(
            f"\n[API + HTTP Metrics] sessions={metrics['sessions']} | "
            f"prefix_cache={metrics['prefix_cache']} | "
            f"hbm_gib={metrics['memory']['hbm_used_gib_per_chip']:.6f}, "
            f"host_mib={metrics['memory']['host_ram_used_mib_per_chip']:.4f}"
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    # Clean teardown with zero page leaks
    for s in (sid, sid_tool_sse, oai_sid, "http_sess"):
        engine.close_session(s)
    engine.evict_unused_prefixes()
    assert kv_mgr.stats().global_pages_used == 0
    assert kv_mgr.stats().local_pages_used == 0
