"""Tests for K5 per-layer chip-balanced expert permutation at export & snapshot invalidation.

Covers:
  1. Greedy 4-chip solver (`fit_chip_balanced_expert_permutation`) on skewed 48L x 384E
     histograms, deterministic tie-breaking, all-zero identity preservation, live tracker
     methods, JSON serialization/tamper checks, and env fallback resolution.
  2. Mathematical equivalence of permuted `(router_w, router_bias, MoE weights)` under both
     TP=4 (`moe_tp4_w4a8_forward`, `moe_tp4_w4a8_ref`) and EP=4 (`moe_ep4_w4a8_forward`).
  3. End-to-end `gguf_stream_loader.stream_load_inkling2_v3` (TP=4 & EP=4) and
     `safetensors_stream_loader.stream_convert_safetensors_to_sharded_checkpoint` (NVFP4 + MXFP8
     + resume invalidation across permutations).
  4. `sharded_checkpoint` manifest metadata, `compute_weights_digest` invalidation, and
     `V3PagePrefixCache` / `CompactBoundarySnapshotV3` stale-snapshot rejection.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import ml_dtypes
import numpy as np
import pytest

from models.inkling2_small.kernels.inplace_kv_router import (
    router_matmul_sigmoid_topk_pallas_v3,
    router_sigmoid_topk_v3,
)
from models.inkling2_small.kernels.moe_w4a8 import (
    W4A8ExpertWeights,
    W4A8TP4ExpertWeights,
    moe_ep4_w4a8_forward,
    moe_tp4_w4a8_forward,
    moe_tp4_w4a8_ref,
    pack_tp4_gu_weights_jax,
    quantize_w4a8_jax,
)
from models.inkling2_small.loader.ggml_dequant import GGMLType, _Q4_K_DTYPE
from models.inkling2_small.loader.gguf_stream_loader import (
    gather_gguf_permuted_expert_bytes,
    permute_gguf_router_weights,
    stream_load_inkling2_v3,
)
from models.inkling2_small.loader.safetensors_stream_loader import (
    _f32_to_bf16_u16_np,
    permute_safetensors_router_weights,
    select_safetensors_permuted_experts,
    stream_convert_safetensors_to_sharded_checkpoint,
)
from models.inkling2_small.loader.sharded_checkpoint import (
    IDENTITY_EXPERT_PERMUTATION_SHA256,
    LAYOUT_VERSION,
    MANIFEST_FILENAME,
    QUANTIZER_REVISION,
    build_snapshot_checkpoint_metadata,
    compute_prefix_snapshot_root_hash,
    compute_weights_digest,
    is_snapshot_compatible_with_checkpoint,
    load_sharded_checkpoint,
    save_sharded_checkpoint,
    validate_snapshot_checkpoint_compatibility,
    verify_weights_exact_parity,
)
from models.inkling2_small.serving.compact_snapshot_and_autopin import (
    CompactBoundarySnapshotV3,
    compress_boundary_snapshot,
)
from models.inkling2_small.serving.moe_expert_load_tracker import (
    EP4ExpertLoadAnalyzerV3,
    EXPERT_PERMUTATION_ENV_VAR,
    MoEExpertLoadTracker,
    compute_chip_load_imbalance,
    compute_expert_permutation_sha256,
    fit_chip_balanced_expert_permutation,
    is_identity_expert_permutation,
    load_expert_permutation_json,
    resolve_expert_permutation,
    save_expert_permutation_json,
    validate_expert_permutation,
)
from models.inkling2_small.serving.prefix_cache import (
    BoundarySnapshot,
    V3PagePrefixCache,
    hash_page,
)
from models.inkling2_small.tests.test_safetensors_stream_loader import _write_safetensors_file
from models.inkling2_small.tests.test_sharded_checkpoint import _make_synthetic_weights


# ---------------------------------------------------------------------------
# Helpers for building tiny valid local GGUF & Safetensors fixtures
# ---------------------------------------------------------------------------
def _encode_q4_k_blocks(rng: np.random.Generator, num_blocks: int) -> bytes:
    """Create valid finite Q4_K blocks (144 bytes per 256 floats) with distinct per-block payloads."""
    blocks = np.zeros((num_blocks,), dtype=_Q4_K_DTYPE)
    blocks["d"] = rng.uniform(0.02, 0.08, size=(num_blocks,)).astype(np.float16)
    blocks["dmin"] = rng.uniform(0.0, 0.02, size=(num_blocks,)).astype(np.float16)
    blocks["scales"] = rng.integers(1, 32, size=(num_blocks, 12), dtype=np.uint8)
    blocks["qs"] = rng.integers(0, 256, size=(num_blocks, 128), dtype=np.uint8)
    return blocks.tobytes()


def _write_mini_gguf(
    path: Path,
    *,
    num_layers: int = 2,
    hidden: int = 256,
    inter: int = 256,
    n_experts: int = 8,
    vocab: int = 64,
    seed: int = 17,
) -> Path:
    """Write a minimal valid GGUF v3 file accepted end-to-end by `stream_load_inkling2_v3`."""
    rng = np.random.default_rng(seed)
    swa_pattern = [((i + 1) % 2 != 0) for i in range(num_layers)]  # L0 SWA, L1 Global

    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs: list[tuple[str, int, bytes]] = [
        ("general.alignment", 4, struct.pack("<I", 32)),
        ("inkling2.block_count", 4, struct.pack("<I", num_layers)),
        ("inkling2.embedding_length", 4, struct.pack("<I", hidden)),
        ("inkling2.expert_feed_forward_length", 4, struct.pack("<I", inter)),
        ("inkling2.expert_count", 4, struct.pack("<I", n_experts)),
        ("inkling2.vocab_size", 4, struct.pack("<I", vocab)),
        ("inkling2.vocab_size_unpadded", 4, struct.pack("<I", vocab - 4)),
        (
            "inkling2.attention.sliding_window_pattern",
            9,
            struct.pack("<IQ", 7, num_layers) + struct.pack(f"<{num_layers}?", *swa_pattern),
        ),
        ("inkling2.attention.log_scale_floor", 4, struct.pack("<I", 128000)),
        ("inkling2.attention.log_scale_alpha", 6, struct.pack("<f", 0.1)),
        ("inkling2.activation.situ_beta", 6, struct.pack("<f", 4.0)),
        ("inkling2.activation.situ_linear_beta", 6, struct.pack("<f", 25.0)),
        ("inkling2.attention.qk_clip", 6, struct.pack("<f", 22.627417)),
        ("inkling2.attention.relative_clip", 6, struct.pack("<f", 8.0)),
        ("inkling2.expert_weights_scale", 6, struct.pack("<f", 8.0)),
        ("inkling2.final_logit_softcapping", 6, struct.pack("<f", 30.0)),
    ]

    def _f32_tensor(shape_np: tuple[int, ...], scale: float = 0.05) -> tuple[tuple[int, ...], int, bytes]:
        arr = (rng.standard_normal(shape_np).astype(np.float32) * scale)
        return tuple(reversed(shape_np)), int(GGMLType.F32), np.ascontiguousarray(arr, dtype="<f4").tobytes()

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = [
        ("token_embd.weight", *_f32_tensor((vocab, hidden))),
        ("output.weight", *_f32_tensor((vocab, hidden))),
        ("token_embd_norm.weight", *_f32_tensor((hidden,), scale=0.2)),
        ("output_res_query.weight", *_f32_tensor((hidden,), scale=0.2)),
        ("output_norm.weight", *_f32_tensor((hidden,), scale=0.2)),
    ]

    for l_idx in range(num_layers):
        p = f"blk.{l_idx}."
        is_swa = swa_pattern[l_idx]
        tensors.extend(
            [
                (p + "attn_q.weight", *_f32_tensor((6144, hidden))),
                (p + "attn_gate.weight", *_f32_tensor((6144, hidden))),
                (p + "attn_k.weight", *_f32_tensor((1024, hidden))),
                (p + "attn_v.weight", *_f32_tensor((1024, hidden))),
                (p + "attn_rel.weight", *_f32_tensor((768, hidden))),
                (p + "attn_sink_proj.weight", *_f32_tensor((48, hidden))),
                (p + "attn_output.weight", *_f32_tensor((hidden, 6144))),
                (p + "attn_q_clip.weight", *_f32_tensor((48, 128))),
                (p + "attn_rel_clip.weight", *_f32_tensor((48, 16))),
                (p + "attn_rel_bias.weight", *_f32_tensor((1024, 16))),
                (p + "attn_k_conv.weight", *_f32_tensor((1024, 4))),
                (p + "attn_v_conv.weight", *_f32_tensor((1024, 4))),
                (p + "attn_post_conv.weight", *_f32_tensor((hidden, 4))),
                (p + "ffn_post_conv.weight", *_f32_tensor((hidden, 4))),
                (p + "ffn_norm.weight", *_f32_tensor((hidden,))),
                (p + "ffn_res_query.weight", *_f32_tensor((hidden,))),
                # Distinct well-separated router rows & biases so top-k routing has zero ties
                (p + "ffn_gate_inp.weight", *_f32_tensor((n_experts, hidden), scale=0.35)),
                (
                    p + "exp_probs_b.bias",
                    (n_experts,),
                    int(GGMLType.F32),
                    np.linspace(-0.25, 0.25, n_experts, dtype="<f4").tobytes(),
                ),
            ]
        )
        if is_swa:
            tensors.append((p + "attn_norm.weight", *_f32_tensor((hidden,))))
        else:
            tensors.extend(
                [
                    (p + "attn_q_inp_norm.weight", *_f32_tensor((hidden,))),
                    (p + "attn_k_inp_norm.weight", *_f32_tensor((hidden,))),
                    (p + "attn_v_inp_norm.weight", *_f32_tensor((hidden,))),
                    (p + "attn_res_query.weight", *_f32_tensor((3, hidden))),
                    (p + "attn_k_conv_proj.weight", *_f32_tensor((32, hidden))),
                    (p + "attn_v_conv_proj.weight", *_f32_tensor((32, hidden))),
                ]
            )

        # Q4_K MoE experts: gate_up shape_np=(E, 2*inter, hidden), down shape_np=(E, hidden, inter)
        gu_blocks = (n_experts * (2 * inter) * hidden) // 256
        dn_blocks = (n_experts * hidden * inter) // 256
        tensors.append(
            (
                p + "ffn_gate_up_exps.weight",
                (hidden, 2 * inter, n_experts),
                int(GGMLType.Q4_K),
                _encode_q4_k_blocks(rng, gu_blocks),
            )
        )
        tensors.append(
            (
                p + "ffn_down_exps.weight",
                (inter, hidden, n_experts),
                int(GGMLType.Q4_K),
                _encode_q4_k_blocks(rng, dn_blocks),
            )
        )

    align = 32
    hdr = bytearray()
    hdr.extend(b"GGUF")
    hdr.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for k, vt, raw_v in kvs:
        hdr.extend(_pack_str(k))
        hdr.extend(struct.pack("<I", vt))
        hdr.extend(raw_v)

    data_buf = bytearray()
    for name, dims, ttype, raw_bytes in tensors:
        pad = (-len(data_buf)) % align
        if pad:
            data_buf.extend(b"\x00" * pad)
        rel_off = len(data_buf)
        data_buf.extend(raw_bytes)
        hdr.extend(_pack_str(name))
        hdr.extend(struct.pack("<I", len(dims)))
        hdr.extend(struct.pack(f"<{len(dims)}Q", *dims))
        hdr.extend(struct.pack("<IQ", ttype, rel_off))

    hdr_pad = (-len(hdr)) % align
    if hdr_pad:
        hdr.extend(b"\x00" * hdr_pad)

    path.write_bytes(bytes(hdr) + bytes(data_buf))
    return path


def _write_mini_safetensors_repo(st_dir: Path, *, seed: int = 23) -> Path:
    """Create a minimal 2-layer (1 SWA NVFP4 + 1 Global MXFP8) local Safetensors directory."""
    rng = np.random.default_rng(seed)
    hidden = 192
    inter = 2304
    n_experts = 8
    vocab = 256
    num_layers = 2

    st_dir.mkdir(parents=True, exist_ok=True)
    (st_dir / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
    cfg = {
        "model_type": "inkling2",
        "text_config": {
            "hidden_size": hidden,
            "num_hidden_layers": num_layers,
            "moe_intermediate_size": inter,
            "n_routed_experts": n_experts,
            "vocab_size": vocab,
            "unpadded_vocab_size": 250,
            "local_layer_ids": [0],
            "log_scaling_n_floor": 128000,
            "log_scaling_alpha": 0.1,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "qk_l2_clip_threshold": 22.627416997969522,
            "rel_l2_clip_threshold": 8.0,
            "route_scale": 8.0,
            "final_logit_softcapping": 30.0,
        },
    }
    (st_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    qcfg = {
        "model": {
            "parameter_groups": [
                {
                    "weight_transform": "nvfp4_nearest",
                    "tensors": [
                        "model.llm.layers.0.mlp.experts.w13_weight",
                        "model.llm.layers.0.mlp.experts.w2_weight",
                    ],
                },
                {
                    "weight_transform": "mxfp8_nearest",
                    "tensors": [
                        "model.llm.layers.1.mlp.experts.w13_weight",
                        "model.llm.layers.1.mlp.experts.w2_weight",
                    ],
                },
            ]
        }
    }
    (st_dir / "hf_quant_config.json").write_text(json.dumps(qcfg), encoding="utf-8")

    def _bf16_entry(shape: tuple[int, ...], scale: float = 0.05) -> tuple[str, tuple[int, ...], bytes]:
        f32 = rng.standard_normal(shape, dtype=np.float32) * scale
        return ("BF16", shape, _f32_to_bf16_u16_np(f32).tobytes())

    def _f32_entry(shape: tuple[int, ...], scale: float = 0.05) -> tuple[str, tuple[int, ...], bytes]:
        f32 = rng.standard_normal(shape, dtype=np.float32) * scale
        return ("F32", shape, f32.tobytes())

    valid_e4m3 = np.array([i for i in range(256) if (i & 0x7F) != 0x7F], dtype=np.uint8)
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {
        "model.llm.embed.weight": _bf16_entry((vocab, hidden)),
        "model.llm.embed_norm.weight": _bf16_entry((hidden,)),
        "model.llm.attn_res.output_query": _f32_entry((hidden,)),
        "model.llm.norm.weight": _bf16_entry((hidden,)),
        "model.llm.unembed.weight": _bf16_entry((vocab, hidden)),
        "model.llm.attn_res.mlp_queries.0": _f32_entry((hidden,)),
        "model.llm.attn_res.mlp_queries.1": _f32_entry((hidden,)),
        "model.llm.attn_res.attn_queries.0": _f32_entry((3, hidden)),
    }
    for l_idx in range(num_layers):
        p = f"model.llm.layers.{l_idx}."
        tensors[p + "attn.wq_du.weight"] = _bf16_entry((6144, hidden))
        tensors[p + "attn.gate_attn.weight"] = _bf16_entry((6144, hidden))
        tensors[p + "attn.wk_dv.weight"] = _bf16_entry((1024, hidden))
        tensors[p + "attn.wv_dv.weight"] = _bf16_entry((1024, hidden))
        tensors[p + "attn.wr_du.weight"] = _bf16_entry((768, hidden))
        tensors[p + "attn.attn_sink_proj.weight"] = _bf16_entry((48, hidden))
        tensors[p + "attn.wo_ud.weight"] = _bf16_entry((hidden, 6144))
        tensors[p + "attn.q_l2_clip.scale"] = _bf16_entry((48, 128))
        tensors[p + "attn.rel_l2_clip.scale"] = _bf16_entry((48, 16))
        tensors[p + "attn.rel_logits_proj.proj"] = _bf16_entry((16, 1024))
        tensors[p + "attn_sconv.weight"] = _bf16_entry((hidden, 1, 4))
        tensors[p + "mlp_sconv.weight"] = _bf16_entry((hidden, 1, 4))
        tensors[p + "mlp_norm.weight"] = _bf16_entry((hidden,))
        tensors[p + "mlp.gate.weight"] = _bf16_entry((n_experts, hidden), scale=0.35)
        tensors[p + "mlp.gate.bias"] = (
            "F32",
            (n_experts,),
            np.linspace(-0.2, 0.2, n_experts, dtype=np.float32).tobytes(),
        )
        if l_idx == 0:
            tensors[p + "attn_norm.weight"] = _bf16_entry((hidden,))
            tensors[p + "attn.k_sconv.weight"] = _bf16_entry((1024, 1, 4))
            tensors[p + "attn.v_sconv.weight"] = _bf16_entry((1024, 1, 4))
            w13_u8 = rng.integers(0, 256, size=(n_experts, 2 * inter, hidden // 2), dtype=np.uint8)
            w13_sc = rng.choice(valid_e4m3, size=(n_experts, 2 * inter, hidden // 16))
            w2_u8 = rng.integers(0, 256, size=(n_experts, hidden, inter // 2), dtype=np.uint8)
            w2_sc = rng.choice(valid_e4m3, size=(n_experts, hidden, inter // 16))
            tensors[p + "mlp.experts.w13_weight"] = ("U8", w13_u8.shape, w13_u8.tobytes())
            tensors[p + "mlp.experts.w13_weight_scale"] = ("F8_E4M3", w13_sc.shape, w13_sc.tobytes())
            tensors[p + "mlp.experts.w13_weight_amax"] = (
                "F32",
                (n_experts,),
                rng.uniform(0.5, 2.0, size=(n_experts,)).astype(np.float32).tobytes(),
            )
            tensors[p + "mlp.experts.w13_weight_outer_scale_denominator"] = (
                "F32",
                (1,),
                np.array([2688.0], dtype=np.float32).tobytes(),
            )
            tensors[p + "mlp.experts.w2_weight"] = ("U8", w2_u8.shape, w2_u8.tobytes())
            tensors[p + "mlp.experts.w2_weight_scale"] = ("F8_E4M3", w2_sc.shape, w2_sc.tobytes())
            tensors[p + "mlp.experts.w2_weight_amax"] = (
                "F32",
                (n_experts,),
                rng.uniform(0.5, 2.0, size=(n_experts,)).astype(np.float32).tobytes(),
            )
            tensors[p + "mlp.experts.w2_weight_outer_scale_denominator"] = (
                "F32",
                (1,),
                np.array([2688.0], dtype=np.float32).tobytes(),
            )
        else:
            tensors[p + "q_input_norm.weight"] = _bf16_entry((hidden,))
            tensors[p + "k_input_norm.weight"] = _bf16_entry((hidden,))
            tensors[p + "v_input_norm.weight"] = _bf16_entry((hidden,))
            tensors[p + "attn.k_sconv.static_w"] = _bf16_entry((4, 1024))
            tensors[p + "attn.v_sconv.static_w"] = _bf16_entry((4, 1024))
            tensors[p + "attn.k_sconv.weight_proj"] = _bf16_entry((32, hidden))
            tensors[p + "attn.v_sconv.weight_proj"] = _bf16_entry((32, hidden))
            m13_u8 = rng.choice(valid_e4m3, size=(n_experts, 2 * inter, hidden))
            m13_sc = rng.integers(122, 128, size=(n_experts, 2 * inter, hidden // 32), dtype=np.uint8)
            m2_u8 = rng.choice(valid_e4m3, size=(n_experts, hidden, inter))
            m2_sc = rng.integers(122, 128, size=(n_experts, hidden, inter // 32), dtype=np.uint8)
            tensors[p + "mlp.experts.w13_weight"] = ("F8_E4M3", m13_u8.shape, m13_u8.tobytes())
            tensors[p + "mlp.experts.w13_weight_scale"] = ("U8", m13_sc.shape, m13_sc.tobytes())
            tensors[p + "mlp.experts.w2_weight"] = ("F8_E4M3", m2_u8.shape, m2_u8.tobytes())
            tensors[p + "mlp.experts.w2_weight_scale"] = ("U8", m2_sc.shape, m2_sc.tobytes())

    sha_map = _write_safetensors_file(st_dir / "model-00001-of-00001.safetensors", tensors)
    (st_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}}),
        encoding="utf-8",
    )
    (st_dir / "MANIFEST.json").write_text(
        json.dumps({"tensors": {k: {"sha256_merged": v} for k, v in sha_map.items()}}),
        encoding="utf-8",
    )
    return st_dir


# ---------------------------------------------------------------------------
# 1. Greedy 4-Chip Expert Permutation Solver & Serialization Tests
# ---------------------------------------------------------------------------
def test_greedy_solver_reduces_48_layer_skew_and_preserves_zero_layers():
    rng = np.random.default_rng(2026)
    num_layers, num_experts, num_chips = 48, 384, 4
    slots = num_experts // num_chips  # 96

    # Build a Zipf + clustered routing histogram matching the K5 measurement:
    # worst contiguous chip skew >= 1.21x, many layers > 1.10x, plus two all-zero layers.
    counts = np.zeros((num_layers, num_experts), dtype=np.int64)
    ranks = np.arange(1, num_experts + 1, dtype=np.float64)
    zipf_base = 1.0 / np.power(ranks, 0.72)
    for l_idx in range(num_layers):
        if l_idx in (0, 47):
            continue  # all-zero layers must remain exact identity
        shuffled = rng.permutation(zipf_base)
        # Cluster hot routing mass onto one contiguous chip block to produce realistic skew
        hot_chip = l_idx % num_chips
        boost = 1.45 if l_idx == 7 else (1.28 if l_idx % 3 == 0 else 1.14)
        shuffled[hot_chip * slots : (hot_chip + 1) * slots] *= boost
        counts[l_idx] = np.maximum(1, np.rint(shuffled * 50_000.0)).astype(np.int64)

    before = compute_chip_load_imbalance(counts, perm=None, num_chips=num_chips)
    assert before["max"] >= 1.21, f"expected worst-layer skew >= 1.21x, got {before['max']:.4f}"
    assert before["layers_above_1_10"] >= 11

    perm = fit_chip_balanced_expert_permutation(counts, num_chips=num_chips)
    assert perm.shape == (num_layers, num_experts)
    assert perm.dtype == np.int32

    # All-zero layers preserve exact identity
    ident = np.arange(num_experts, dtype=np.int32)
    np.testing.assert_array_equal(perm[0], ident)
    np.testing.assert_array_equal(perm[47], ident)

    # Every layer is an exact bijection and sorted ascending within each 96-expert chip block
    for l_idx in range(num_layers):
        np.testing.assert_array_equal(np.sort(perm[l_idx]), ident)
        for c in range(num_chips):
            block = perm[l_idx, c * slots : (c + 1) * slots]
            assert np.all(block[:-1] < block[1:]), f"layer {l_idx} chip {c} block not sorted"

    after = compute_chip_load_imbalance(counts, perm=perm, num_chips=num_chips)
    assert after["max"] <= 1.02, f"expected balanced worst-layer skew <= 1.02x, got {after['max']:.4f}"
    assert after["mean"] <= 1.01
    assert after["layers_above_1_10"] == 0

    # Deterministic repeatability
    perm_repeat = fit_chip_balanced_expert_permutation(counts, num_chips=num_chips)
    np.testing.assert_array_equal(perm, perm_repeat)


def test_solver_tie_breaking_tracker_export_and_json_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    assert MoEExpertLoadTracker is EP4ExpertLoadAnalyzerV3

    # Deterministic tie-breaking: equal counts sorted by original ID, chip load ties by chip index,
    # and final chip blocks sorted ascending by original expert ID.
    tied_counts = np.array([[0, 8, 0, 8, 5, 5, 0, 0]], dtype=np.int64)
    perm_tied = fit_chip_balanced_expert_permutation(tied_counts, num_chips=4)
    np.testing.assert_array_equal(perm_tied[0], np.array([1, 6, 3, 7, 0, 4, 2, 5], dtype=np.int32))

    # Live tracker -> export_routing_counts -> fit_balanced_permutation -> JSON save/load
    tracker = MoEExpertLoadTracker(num_layers=3, num_experts=16, num_chips=4, tile_m=8)
    tracker.observe_routing_batch(0, np.array([0] * 40 + [1] * 30 + [2] * 20 + [3] * 10 + [-1, -1]))
    tracker.observe_routing_batch(1, np.array([12] * 25 + [13] * 15 + [14] * 10 + [15] * 5))
    # Layer 2 remains unobserved (all-zero -> identity)

    exported = tracker.export_routing_counts()
    assert exported.shape == (3, 16)
    assert int(exported[0, 0]) == 40
    assert int(exported[2].sum()) == 0

    perm = tracker.fit_balanced_permutation()
    np.testing.assert_array_equal(perm[2], np.arange(16, dtype=np.int32))
    before = compute_chip_load_imbalance(exported, num_chips=4)
    after = compute_chip_load_imbalance(exported, perm=perm, num_chips=4)
    assert before["max"] == pytest.approx(4.0)
    # Layer 0 has [40, 30, 20, 10] -> optimal max/mean = 40 / 25 = 1.6
    # Layer 1 has [25, 15, 10, 5] -> optimal max/mean = 25 / 13.75 = 20 / 11
    assert after["per_layer"][0] == pytest.approx(40.0 / 25.0)
    assert after["per_layer"][1] == pytest.approx(25.0 / 13.75)
    assert after["per_layer"][2] == pytest.approx(1.0)
    assert after["max"] == pytest.approx(25.0 / 13.75)

    json_path = tmp_path / "expert_perm.json"
    saved_sha = tracker.save_balanced_permutation_json(json_path)
    assert len(saved_sha) == 64
    assert saved_sha == compute_expert_permutation_sha256(perm)
    assert not is_identity_expert_permutation(perm)

    loaded_perm, loaded_sha = load_expert_permutation_json(json_path, num_layers=3, num_experts=16)
    np.testing.assert_array_equal(loaded_perm, perm)
    assert loaded_sha == saved_sha

    # Identity permutation always hashes to canonical "identity"
    ident = np.tile(np.arange(16, dtype=np.int32), (3, 1))
    assert is_identity_expert_permutation(ident)
    assert compute_expert_permutation_sha256(ident) == IDENTITY_EXPERT_PERMUTATION_SHA256
    assert compute_expert_permutation_sha256(None) == IDENTITY_EXPERT_PERMUTATION_SHA256

    # Env fallback resolution (`TORAD_TPU_EXPERT_PERM_JSON`)
    monkeypatch.setenv(EXPERT_PERMUTATION_ENV_VAR, str(json_path))
    env_perm, env_sha = resolve_expert_permutation(None, num_layers=3, num_experts=16)
    assert env_perm is not None
    np.testing.assert_array_equal(env_perm, perm)
    assert env_sha == saved_sha

    # Explicit permutation overrides env var
    expl_perm, expl_sha = resolve_expert_permutation(ident, num_layers=3, num_experts=16)
    assert expl_perm is not None
    assert expl_sha == IDENTITY_EXPERT_PERMUTATION_SHA256

    # Tampered SHA or non-bijective permutation JSON must raise ValueError
    bad_sha_path = tmp_path / "bad_sha.json"
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    doc["expert_permutation_sha256"] = "0" * 64
    bad_sha_path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_expert_permutation_json(bad_sha_path)

    with pytest.raises(ValueError, match="bijection"):
        validate_expert_permutation(np.array([[0, 0, 1, 2]], dtype=np.int32))
    with pytest.raises(ValueError, match="lie in"):
        validate_expert_permutation(np.array([[0, 1, 2, 4]], dtype=np.int32))
    with pytest.raises(ValueError, match="integer dtype"):
        validate_expert_permutation(np.array([[0.0, 1.0, 2.0, 3.0]]))


# ---------------------------------------------------------------------------
# 2. Mathematical Equivalence: Permuted Router + MoE Forward (TP=4 & EP=4)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_tok", [1, 8, 16])
def test_permuted_router_and_tp4_moe_match_unpermuted_output(n_tok: int):
    rng = np.random.default_rng(100 + n_tok)
    d_model = 192
    inter = 384
    num_chips = 4
    i_loc = inter // num_chips  # 96
    group_size = 96
    n_experts = 16
    k_top = 4

    # Construct 4-chip TP=4 expert weights from float32 experts
    w_gate_f = rng.normal(0.0, 0.15, size=(n_experts, d_model, inter)).astype(np.float32)
    w_up_f = rng.normal(0.0, 0.15, size=(n_experts, d_model, inter)).astype(np.float32)
    w_dn_f = rng.normal(0.0, 0.15, size=(n_experts, inter, d_model)).astype(np.float32)

    wg_i4, wg_sc = quantize_w4a8_jax(jnp.asarray(w_gate_f), group_size=group_size, pad_scales_to_8=True)
    wu_i4, wu_sc = quantize_w4a8_jax(jnp.asarray(w_up_f), group_size=group_size, pad_scales_to_8=True)
    wd_i4, wd_sc = quantize_w4a8_jax(jnp.asarray(w_dn_f), group_size=group_size, pad_scales_to_8=True)

    # Shard intermediate axis across 4 virtual chips as TP=4 packed weights
    wg_4 = wg_i4.reshape(n_experts, d_model, num_chips, i_loc).transpose(2, 0, 1, 3)
    wu_4 = wu_i4.reshape(n_experts, d_model, num_chips, i_loc).transpose(2, 0, 1, 3)
    wgs_4 = wg_sc.reshape(n_experts, wg_sc.shape[1], num_chips, i_loc).transpose(2, 0, 1, 3)
    wus_4 = wu_sc.reshape(n_experts, wu_sc.shape[1], num_chips, i_loc).transpose(2, 0, 1, 3)
    wd_4 = wd_i4.reshape(n_experts, num_chips, i_loc, d_model).transpose(1, 0, 2, 3)
    wds_4 = wd_sc[:, : (inter // group_size), :].reshape(
        n_experts, num_chips, i_loc // group_size, d_model
    ).transpose(1, 0, 2, 3)
    pad_g = (-wds_4.shape[2]) % 8
    if pad_g:
        wds_4 = jnp.pad(wds_4, ((0, 0), (0, 0), (0, pad_g), (0, 0)))

    w_gu_i4 = pack_tp4_gu_weights_jax(wg_4, wu_4)
    w_gu_sc = pack_tp4_gu_weights_jax(wgs_4, wus_4)
    w_dn_i4 = wd_4
    w_dn_sc = wds_4

    # Router weights `(D, E)` bf16 and distinct biases `(E,)` f32
    router_w_np = rng.normal(0.0, 0.35, size=(d_model, n_experts)).astype(np.float32)
    router_b_np = np.linspace(-0.3, 0.3, n_experts, dtype=np.float32)
    x_np = rng.normal(0.0, 0.8, size=(n_tok, d_model)).astype(np.float32)
    x_bf16 = jnp.asarray(x_np, dtype=jnp.bfloat16)

    # Fit a non-trivial balanced permutation from skewed counts
    skew_counts = np.array([500, 480, 460, 440] + [10] * (n_experts - 4), dtype=np.int64)
    perm_l = fit_chip_balanced_expert_permutation(skew_counts, num_chips=num_chips)
    assert not np.array_equal(perm_l, np.arange(n_experts, dtype=np.int32))
    perm_j = jnp.asarray(perm_l, dtype=jnp.int32)

    router_w_p_np, router_b_p_np = permute_gguf_router_weights(router_w_np, router_b_np, perm_l)

    orig_w = W4A8TP4ExpertWeights(w_gu_i4=w_gu_i4, w_gu_sc=w_gu_sc, w_dn_i4=w_dn_i4, w_dn_sc=w_dn_sc)
    perm_w = W4A8TP4ExpertWeights(
        w_gu_i4=w_gu_i4[:, perm_j],
        w_gu_sc=w_gu_sc[:, perm_j],
        w_dn_i4=w_dn_i4[:, perm_j],
        w_dn_sc=w_dn_sc[:, perm_j],
    )

    ids_orig, rw_orig = router_matmul_sigmoid_topk_pallas_v3(
        x_bf16,
        jnp.asarray(router_w_np, dtype=jnp.bfloat16),
        jnp.asarray(router_b_np, dtype=jnp.float32),
        topk=k_top,
        route_scale=8.0,
    )
    ids_perm, rw_perm = router_matmul_sigmoid_topk_pallas_v3(
        x_bf16,
        jnp.asarray(router_w_p_np, dtype=jnp.bfloat16),
        jnp.asarray(router_b_p_np, dtype=jnp.float32),
        topk=k_top,
        route_scale=8.0,
    )
    # Routed original expert IDs and normalized weights must match identically!
    np.testing.assert_array_equal(perm_l[np.asarray(ids_perm)], np.asarray(ids_orig))
    np.testing.assert_allclose(np.asarray(rw_perm), np.asarray(rw_orig), atol=1e-6, rtol=1e-6)

    devices = list(jax.devices())[:num_chips]
    mesh = Mesh(np.array(devices), axis_names=("tp",))
    sh_tp = NamedSharding(mesh, P("tp"))

    def _run_tp4(wts: W4A8TP4ExpertWeights, ids: jax.Array, rw: jax.Array, *, use_ref: bool):
        wts_sh = jax.tree.map(lambda a: jax.device_put(a, sh_tp), wts)

        def _shard(w_s):
            w_loc = jax.tree.map(lambda a: a[0], w_s)
            if use_ref:
                return moe_tp4_w4a8_ref(
                    x_bf16, ids, rw, w_loc, group_size=group_size, axis_name="tp", w4a16=True
                )
            return moe_tp4_w4a8_forward(
                x_bf16, ids, rw, w_loc, group_size=group_size, axis_name="tp"
            )

        return jax.shard_map(
            _shard, mesh=mesh, in_specs=(P("tp"),), out_specs=P(), check_vma=False
        )(wts_sh)

    out_fwd_orig = np.asarray(_run_tp4(orig_w, ids_orig, rw_orig, use_ref=False), dtype=np.float32)
    out_fwd_perm = np.asarray(_run_tp4(perm_w, ids_perm, rw_perm, use_ref=False), dtype=np.float32)
    np.testing.assert_allclose(out_fwd_perm, out_fwd_orig, atol=1e-3, rtol=1e-3)

    out_ref_orig = np.asarray(_run_tp4(orig_w, ids_orig, rw_orig, use_ref=True), dtype=np.float32)
    out_ref_perm = np.asarray(_run_tp4(perm_w, ids_perm, rw_perm, use_ref=True), dtype=np.float32)
    np.testing.assert_allclose(out_ref_perm, out_ref_orig, atol=1e-3, rtol=1e-3)


def test_permuted_router_and_ep4_moe_match_output_and_balance_chip_routes():
    rng = np.random.default_rng(77)
    d_model = 192
    inter = 192
    group_size = 96
    num_chips = 4
    n_experts = 16
    e_loc = n_experts // num_chips
    k_top = 4
    n_tok = 16

    w_gate_f = rng.normal(0.0, 0.12, size=(n_experts, d_model, inter)).astype(np.float32)
    w_up_f = rng.normal(0.0, 0.12, size=(n_experts, d_model, inter)).astype(np.float32)
    w_dn_f = rng.normal(0.0, 0.12, size=(n_experts, inter, d_model)).astype(np.float32)

    wg_i4, wg_sc = quantize_w4a8_jax(jnp.asarray(w_gate_f), group_size=group_size, pad_scales_to_8=True)
    wu_i4, wu_sc = quantize_w4a8_jax(jnp.asarray(w_up_f), group_size=group_size, pad_scales_to_8=True)
    wd_i4, wd_sc = quantize_w4a8_jax(jnp.asarray(w_dn_f), group_size=group_size, pad_scales_to_8=True)

    # Bias router so experts 0..3 (all on chip 0 before permutation!) capture heavy routing mass
    router_w_np = rng.normal(0.0, 0.25, size=(d_model, n_experts)).astype(np.float32)
    router_b_np = np.array([2.0, 1.9, 1.8, 1.7] + [-0.5] * (n_experts - 4), dtype=np.float32)
    x_bf16 = jnp.asarray(rng.normal(0.0, 0.7, size=(n_tok, d_model)).astype(np.float32), dtype=jnp.bfloat16)

    logits_orig = jnp.dot(x_bf16, jnp.asarray(router_w_np, dtype=jnp.bfloat16), preferred_element_type=jnp.float32)
    ids_orig, rw_orig = router_sigmoid_topk_v3(
        logits_orig, jnp.asarray(router_b_np), topk=k_top, route_scale=8.0
    )

    # Fit permutation from live topk_ids routing histogram via tracker
    tracker = MoEExpertLoadTracker(num_layers=1, num_experts=n_experts, num_chips=num_chips)
    tracker.observe_routing_batch(0, np.asarray(ids_orig))
    before_imb = compute_chip_load_imbalance(tracker.export_routing_counts(), num_chips=num_chips)
    assert before_imb["max"] >= 3.5

    perm = tracker.fit_balanced_permutation()
    perm_l = perm[0]
    perm_j = jnp.asarray(perm_l, dtype=jnp.int32)
    router_w_p, router_b_p = permute_gguf_router_weights(router_w_np, router_b_np, perm_l)

    logits_perm = jnp.dot(x_bf16, jnp.asarray(router_w_p, dtype=jnp.bfloat16), preferred_element_type=jnp.float32)
    ids_perm, rw_perm = router_sigmoid_topk_v3(
        logits_perm, jnp.asarray(router_b_p), topk=k_top, route_scale=8.0
    )

    # Verify balanced per-chip routes after permutation!
    perm_counts = np.bincount(np.asarray(ids_perm).ravel(), minlength=n_experts)[None, :]
    after_imb = compute_chip_load_imbalance(perm_counts, num_chips=num_chips)
    assert after_imb["max"] <= 1.05

    def _to_ep4(g_i4, g_sc, u_i4, u_sc, d_i4, d_sc) -> W4A8ExpertWeights:
        return W4A8ExpertWeights(
            w_gate_i4=g_i4.reshape(num_chips, e_loc, *g_i4.shape[1:]),
            w_gate_sc=g_sc.reshape(num_chips, e_loc, *g_sc.shape[1:]),
            w_up_i4=u_i4.reshape(num_chips, e_loc, *u_i4.shape[1:]),
            w_up_sc=u_sc.reshape(num_chips, e_loc, *u_sc.shape[1:]),
            w_down_i4=d_i4.reshape(num_chips, e_loc, *d_i4.shape[1:]),
            w_down_sc=d_sc.reshape(num_chips, e_loc, *d_sc.shape[1:]),
        )

    ep_orig = _to_ep4(wg_i4, wg_sc, wu_i4, wu_sc, wd_i4, wd_sc)
    ep_perm = _to_ep4(
        wg_i4[perm_j], wg_sc[perm_j], wu_i4[perm_j], wu_sc[perm_j], wd_i4[perm_j], wd_sc[perm_j]
    )

    devices = list(jax.devices())[:num_chips]
    mesh = Mesh(np.array(devices), axis_names=("tp",))
    sh_tp = NamedSharding(mesh, P("tp"))

    def _run_ep4(wts: W4A8ExpertWeights, ids: jax.Array, rw: jax.Array):
        wts_sh = jax.tree.map(lambda a: jax.device_put(a, sh_tp), wts)

        def _shard(w_s):
            rank = jax.lax.axis_index("tp")
            w_loc = jax.tree.map(lambda a: a[0], w_s)
            return moe_ep4_w4a8_forward(
                x_bf16, ids, rw, w_loc, chip_rank=rank, group_size=group_size, axis_name="tp"
            )

        return jax.shard_map(
            _shard, mesh=mesh, in_specs=(P("tp"),), out_specs=P(), check_vma=False
        )(wts_sh)

    out_orig = np.asarray(_run_ep4(ep_orig, ids_orig, rw_orig), dtype=np.float32)
    out_perm = np.asarray(_run_ep4(ep_perm, ids_perm, rw_perm), dtype=np.float32)
    # EP=4 changes chip psum order (hence bf16 rounding ULPs), but stays mathematically equivalent
    np.testing.assert_allclose(out_perm, out_orig, atol=2e-2, rtol=1e-2)
    assert float(np.mean(np.abs(out_perm - out_orig))) < 1e-3


# ---------------------------------------------------------------------------
# 3. End-to-End GGUF & Safetensors Stream Loader Permutation Tests
# ---------------------------------------------------------------------------
def test_gguf_stream_loader_applies_permutation_for_tp4_and_ep4_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Helper unit checks
    rw = np.arange(24, dtype=np.float32).reshape(3, 8)
    rb = np.arange(8, dtype=np.float32)
    lp = np.array([7, 5, 3, 1, 6, 4, 2, 0], dtype=np.int32)
    rw_p, rb_p = permute_gguf_router_weights(rw, rb, lp)
    np.testing.assert_array_equal(rw_p, rw[:, lp])
    np.testing.assert_array_equal(rb_p, rb[lp])

    raw_bytes = bytes(range(64))  # 8 experts * 8 bytes each
    gathered = gather_gguf_permuted_expert_bytes(memoryview(raw_bytes), 8, 2, 3, lp)
    expected_bytes = b"".join(raw_bytes[e * 8 : (e + 1) * 8] for e in lp[2:5])
    assert bytes(gathered) == expected_bytes

    gguf_path = _write_mini_gguf(
        tmp_path / "mini.gguf", num_layers=2, hidden=256, inter=256, n_experts=8, vocab=64
    )
    perm = np.array(
        [
            [0, 4, 1, 5, 2, 6, 3, 7],
            [7, 3, 6, 2, 5, 1, 4, 0],
        ],
        dtype=np.int32,
    )
    perm_json = tmp_path / "gguf_perm.json"
    expected_sha = save_expert_permutation_json(perm_json, perm, num_chips=4)

    devices = list(jax.devices())[:4]
    mesh = Mesh(np.array(devices), axis_names=("tp",))

    # TP=4 unpermuted vs explicit perm vs env fallback
    monkeypatch.delenv(EXPERT_PERMUTATION_ENV_VAR, raising=False)
    w_tp4_orig = stream_load_inkling2_v3(str(gguf_path), mesh=mesh, group_size=64, moe_sharding="tp4")
    assert w_tp4_orig.expert_permutation_sha256 == IDENTITY_EXPERT_PERMUTATION_SHA256

    w_tp4_perm = stream_load_inkling2_v3(
        str(gguf_path), mesh=mesh, group_size=64, moe_sharding="tp4", expert_permutation=perm
    )
    assert w_tp4_perm.expert_permutation_sha256 == expected_sha

    monkeypatch.setenv(EXPERT_PERMUTATION_ENV_VAR, str(perm_json))
    w_tp4_env = stream_load_inkling2_v3(str(gguf_path), mesh=mesh, group_size=64, moe_sharding="tp4")
    monkeypatch.delenv(EXPERT_PERMUTATION_ENV_VAR, raising=False)
    assert verify_weights_exact_parity(w_tp4_perm, w_tp4_env)["exact_match"] is True

    # Verify exact expert-axis permutation on SWA (layer 0), Global (layer 1), and TP=4 MoE
    np.testing.assert_array_equal(
        np.asarray(w_tp4_perm.swa.router_w[:, 0]),
        np.take(np.asarray(w_tp4_orig.swa.router_w[:, 0]), perm[0], axis=-1),
    )
    np.testing.assert_array_equal(
        np.asarray(w_tp4_perm.swa.router_bias[:, 0]),
        np.take(np.asarray(w_tp4_orig.swa.router_bias[:, 0]), perm[0], axis=-1),
    )
    np.testing.assert_array_equal(
        np.asarray(w_tp4_perm.glob.router_w[:, 0]),
        np.take(np.asarray(w_tp4_orig.glob.router_w[:, 0]), perm[1], axis=-1),
    )
    np.testing.assert_array_equal(
        np.asarray(w_tp4_perm.glob.router_bias[:, 0]),
        np.take(np.asarray(w_tp4_orig.glob.router_bias[:, 0]), perm[1], axis=-1),
    )
    for l_idx in range(2):
        np.testing.assert_array_equal(
            np.asarray(w_tp4_perm.moe.w_gu_i4[:, l_idx]),
            np.take(np.asarray(w_tp4_orig.moe.w_gu_i4[:, l_idx]), perm[l_idx], axis=1),
        )
        np.testing.assert_array_equal(
            np.asarray(w_tp4_perm.moe.w_gu_sc[:, l_idx]),
            np.take(np.asarray(w_tp4_orig.moe.w_gu_sc[:, l_idx]), perm[l_idx], axis=1),
        )
        np.testing.assert_array_equal(
            np.asarray(w_tp4_perm.moe.w_dn_i4[:, l_idx]),
            np.take(np.asarray(w_tp4_orig.moe.w_dn_i4[:, l_idx]), perm[l_idx], axis=1),
        )
        np.testing.assert_array_equal(
            np.asarray(w_tp4_perm.moe.w_dn_sc[:, l_idx]),
            np.take(np.asarray(w_tp4_orig.moe.w_dn_sc[:, l_idx]), perm[l_idx], axis=1),
        )

    # EP=4 end-to-end check: chip c slot s must hold original global expert perm[l, c*e_loc + s]
    w_ep4_orig = stream_load_inkling2_v3(str(gguf_path), mesh=mesh, group_size=64, moe_sharding="ep4")
    w_ep4_perm = stream_load_inkling2_v3(
        str(gguf_path), mesh=mesh, group_size=64, moe_sharding="ep4", expert_permutation=perm_json
    )
    assert w_ep4_perm.expert_permutation_sha256 == expected_sha
    for field in ("w_gate_i4", "w_gate_sc", "w_up_i4", "w_up_sc", "w_down_i4", "w_down_sc"):
        orig_arr = np.asarray(getattr(w_ep4_orig.moe, field))  # (4, 2, 2, ...)
        perm_arr = np.asarray(getattr(w_ep4_perm.moe, field))
        for l_idx in range(2):
            orig_flat = orig_arr[:, l_idx].reshape(8, *orig_arr.shape[3:])
            perm_flat = perm_arr[:, l_idx].reshape(8, *perm_arr.shape[3:])
            np.testing.assert_array_equal(perm_flat, orig_flat[perm[l_idx]])


def test_safetensors_stream_loader_applies_permutation_and_invalidates_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Direct helper checks
    rw = np.arange(24, dtype=np.float32).reshape(3, 8)
    rb = np.arange(8, dtype=np.float32)
    lp = np.array([3, 7, 1, 5, 0, 4, 2, 6], dtype=np.int32)
    rw_p, rb_p = permute_safetensors_router_weights(rw, rb, lp)
    np.testing.assert_array_equal(rw_p, rw[:, lp])
    np.testing.assert_array_equal(rb_p, rb[lp])
    ex = np.arange(32, dtype=np.int32).reshape(8, 4)
    np.testing.assert_array_equal(select_safetensors_permuted_experts(ex, 2, 6, lp), ex[lp[2:6]])

    st_dir = _write_mini_safetensors_repo(tmp_path / "hf_src")
    perm = np.array(
        [
            [0, 4, 1, 5, 2, 6, 3, 7],
            [6, 2, 7, 3, 4, 0, 5, 1],
        ],
        dtype=np.int32,
    )
    perm_json = tmp_path / "st_perm.json"
    perm_sha = save_expert_permutation_json(perm_json, perm, num_chips=4)

    devices = list(jax.devices())[:4]
    mesh = Mesh(np.array(devices), axis_names=("tp",))
    monkeypatch.delenv(EXPERT_PERMUTATION_ENV_VAR, raising=False)

    ckpt_orig = tmp_path / "ckpt_orig"
    rep_orig = stream_convert_safetensors_to_sharded_checkpoint(
        source=str(st_dir),
        dest_prefix=str(ckpt_orig),
        dspark_source=None,
        mmproj_source=None,
        num_chips=4,
        group_size=96,
        exp_batch=4,
        bundle_threshold_bytes=512 * 1024,
        max_chunk_bytes=2 * 1024 * 1024,
    )
    assert rep_orig.expert_permutation_sha256 == IDENTITY_EXPERT_PERMUTATION_SHA256
    man_orig = json.loads((ckpt_orig / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert man_orig["expert_permutation_sha256"] == IDENTITY_EXPERT_PERMUTATION_SHA256
    assert man_orig["layout_version"] == LAYOUT_VERSION
    assert man_orig["quantizer_revision"] == QUANTIZER_REVISION

    ckpt_perm = tmp_path / "ckpt_perm"
    rep_perm = stream_convert_safetensors_to_sharded_checkpoint(
        source=str(st_dir),
        dest_prefix=str(ckpt_perm),
        dspark_source=None,
        mmproj_source=None,
        num_chips=4,
        group_size=96,
        exp_batch=4,
        bundle_threshold_bytes=512 * 1024,
        max_chunk_bytes=2 * 1024 * 1024,
        expert_permutation=perm_json,
    )
    assert rep_perm.expert_permutation_sha256 == perm_sha
    man_perm = json.loads((ckpt_perm / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert man_perm["expert_permutation_sha256"] == perm_sha

    w_orig, _, _, lrep_orig = load_sharded_checkpoint(str(ckpt_orig), mesh=mesh, verify_sha256=True)
    w_perm, _, _, lrep_perm = load_sharded_checkpoint(str(ckpt_perm), mesh=mesh, verify_sha256=True)
    assert lrep_orig.expert_permutation_sha256 == IDENTITY_EXPERT_PERMUTATION_SHA256
    assert lrep_perm.expert_permutation_sha256 == perm_sha
    assert w_orig.expert_permutation_sha256 == IDENTITY_EXPERT_PERMUTATION_SHA256
    assert w_perm.expert_permutation_sha256 == perm_sha

    # Verify bit-exact expert-axis permutation across both NVFP4 (L0) and MXFP8 (L1) layers
    np.testing.assert_array_equal(
        np.asarray(w_perm.swa.router_w[:, 0]),
        np.take(np.asarray(w_orig.swa.router_w[:, 0]), perm[0], axis=-1),
    )
    np.testing.assert_array_equal(
        np.asarray(w_perm.swa.router_bias[:, 0]),
        np.take(np.asarray(w_orig.swa.router_bias[:, 0]), perm[0], axis=-1),
    )
    np.testing.assert_array_equal(
        np.asarray(w_perm.glob.router_w[:, 0]),
        np.take(np.asarray(w_orig.glob.router_w[:, 0]), perm[1], axis=-1),
    )
    np.testing.assert_array_equal(
        np.asarray(w_perm.glob.router_bias[:, 0]),
        np.take(np.asarray(w_orig.glob.router_bias[:, 0]), perm[1], axis=-1),
    )
    for l_idx in range(2):
        np.testing.assert_array_equal(
            np.asarray(w_perm.moe.w_gu_i4[:, l_idx]),
            np.take(np.asarray(w_orig.moe.w_gu_i4[:, l_idx]), perm[l_idx], axis=1),
        )
        np.testing.assert_array_equal(
            np.asarray(w_perm.moe.w_dn_i4[:, l_idx]),
            np.take(np.asarray(w_orig.moe.w_dn_i4[:, l_idx]), perm[l_idx], axis=1),
        )

    # Forward MoE equivalence on the converted checkpoints (layer 0 NVFP4 & layer 1 MXFP8)
    rng = np.random.default_rng(55)
    x_bf16 = jnp.asarray(rng.normal(0.0, 0.5, size=(4, 192)).astype(np.float32), dtype=jnp.bfloat16)
    for l_idx in range(2):
        rw_o = w_orig.swa.router_w[0, 0] if l_idx == 0 else w_orig.glob.router_w[0, 0]
        rb_o = w_orig.swa.router_bias[0, 0] if l_idx == 0 else w_orig.glob.router_bias[0, 0]
        rw_p = w_perm.swa.router_w[0, 0] if l_idx == 0 else w_perm.glob.router_w[0, 0]
        rb_p = w_perm.swa.router_bias[0, 0] if l_idx == 0 else w_perm.glob.router_bias[0, 0]
        ids_o, wt_o = router_matmul_sigmoid_topk_pallas_v3(x_bf16, rw_o, rb_o, topk=4, route_scale=8.0)
        ids_p, wt_p = router_matmul_sigmoid_topk_pallas_v3(x_bf16, rw_p, rb_p, topk=4, route_scale=8.0)
        np.testing.assert_array_equal(perm[l_idx][np.asarray(ids_p)], np.asarray(ids_o))

        def _eval_layer(w_tree, ids, rw_v):
            def _shard(m_s):
                m_loc = jax.tree.map(lambda a: a[0], m_s)
                return moe_tp4_w4a8_forward(
                    x_bf16, ids, rw_v, m_loc, layer_idx=l_idx, group_size=96, axis_name="tp"
                )

            return jax.shard_map(_shard, mesh=mesh, in_specs=(P("tp"),), out_specs=P(), check_vma=False)(
                w_tree.moe
            )

        y_o = np.asarray(_eval_layer(w_orig, ids_o, wt_o), dtype=np.float32)
        y_p = np.asarray(_eval_layer(w_perm, ids_p, wt_p), dtype=np.float32)
        np.testing.assert_allclose(y_p, y_o, atol=1e-3, rtol=1e-3)

    # Re-running resume=True into ckpt_orig WITH a new permutation via env var must NOT reuse stale chunks!
    monkeypatch.setenv(EXPERT_PERMUTATION_ENV_VAR, str(perm_json))
    stream_convert_safetensors_to_sharded_checkpoint(
        source=str(st_dir),
        dest_prefix=str(ckpt_orig),
        dspark_source=None,
        mmproj_source=None,
        num_chips=4,
        group_size=96,
        exp_batch=4,
        bundle_threshold_bytes=512 * 1024,
        max_chunk_bytes=2 * 1024 * 1024,
        resume=True,
    )
    monkeypatch.delenv(EXPERT_PERMUTATION_ENV_VAR, raising=False)
    w_rebuilt, _, _, _ = load_sharded_checkpoint(str(ckpt_orig), mesh=mesh, verify_sha256=True)
    assert verify_weights_exact_parity(w_perm, w_rebuilt)["exact_match"] is True


# ---------------------------------------------------------------------------
# 4. Sharded Checkpoint Manifest, Digest & Prefix-Cache Snapshot Invalidation
# ---------------------------------------------------------------------------
def test_sharded_checkpoint_digest_and_prefix_snapshot_invalidation(tmp_path: Path):
    w_orig, ds_orig = _make_synthetic_weights(num_chips=4, moe_sharding="tp4", include_dspark=False)
    perm_a = np.tile(np.array([7, 6, 5, 4, 3, 2, 1, 0], dtype=np.int32), (6, 1))
    perm_b = np.tile(np.array([1, 0, 3, 2, 5, 4, 7, 6], dtype=np.int32), (6, 1))
    sha_a = compute_expert_permutation_sha256(perm_a)
    sha_b = compute_expert_permutation_sha256(perm_b)
    assert sha_a != sha_b and sha_a != IDENTITY_EXPERT_PERMUTATION_SHA256

    # Permute expert axis on synthetic weights
    idx_a = jnp.asarray(perm_a[0], dtype=jnp.int32)
    w_perm_a = w_orig._replace(
        swa=w_orig.swa._replace(
            router_w=w_orig.swa.router_w[:, :, :, idx_a],
            router_bias=w_orig.swa.router_bias[:, :, idx_a],
        ),
        glob=w_orig.glob._replace(
            router_w=w_orig.glob.router_w[:, :, :, idx_a],
            router_bias=w_orig.glob.router_bias[:, :, idx_a],
        ),
        moe=W4A8TP4ExpertWeights(
            w_gu_i4=w_orig.moe.w_gu_i4[:, :, idx_a],
            w_gu_sc=w_orig.moe.w_gu_sc[:, :, idx_a],
            w_dn_i4=w_orig.moe.w_dn_i4[:, :, idx_a],
            w_dn_sc=w_orig.moe.w_dn_sc[:, :, idx_a],
        ),
        expert_permutation_sha256=sha_a,
    )

    # Save & reload both checkpoints and verify manifest metadata + digest invalidation
    dir_orig = tmp_path / "ckpt_identity"
    dir_perm_a = tmp_path / "ckpt_perm_a"
    save_sharded_checkpoint(w_orig, str(dir_orig), dspark_weights=ds_orig, bundle_threshold_bytes=4096)
    save_rep_a = save_sharded_checkpoint(
        w_perm_a, str(dir_perm_a), dspark_weights=ds_orig, bundle_threshold_bytes=4096
    )
    assert save_rep_a.expert_permutation_sha256 == sha_a

    man_orig = json.loads((dir_orig / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    man_a = json.loads((dir_perm_a / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert man_orig["expert_permutation_sha256"] == IDENTITY_EXPERT_PERMUTATION_SHA256
    assert man_a["expert_permutation_sha256"] == sha_a

    # load_sharded_checkpoint enforces expected_expert_permutation_sha256 when provided
    w_a_loaded, _, _, load_rep_a = load_sharded_checkpoint(
        str(dir_perm_a), load_dspark=False, expected_expert_permutation_sha256=sha_a
    )
    assert load_rep_a.expert_permutation_sha256 == sha_a
    assert w_a_loaded.expert_permutation_sha256 == sha_a
    assert verify_weights_exact_parity(w_perm_a, w_a_loaded)["exact_match"] is True

    with pytest.raises(ValueError, match="expert_permutation_sha256"):
        load_sharded_checkpoint(
            str(dir_perm_a),
            load_dspark=False,
            expected_expert_permutation_sha256=IDENTITY_EXPERT_PERMUTATION_SHA256,
        )

    # compute_weights_digest changes in expert_permutation_sha256, pos_digest, AND digest_sha256
    d_orig = compute_weights_digest(w_orig, None)
    d_perm_a = compute_weights_digest(w_a_loaded, None)
    d_override_b = compute_weights_digest(w_orig, None, expert_permutation_sha256=sha_b)

    assert d_orig["expert_permutation_sha256"] == IDENTITY_EXPERT_PERMUTATION_SHA256
    assert d_perm_a["expert_permutation_sha256"] == sha_a
    assert d_orig["digest_sha256"] != d_perm_a["digest_sha256"]
    assert d_orig["digest_sha256"] != d_override_b["digest_sha256"]
    assert d_orig["leaves"]["main.moe.w_gu_i4"]["pos_digest"] != d_perm_a["leaves"]["main.moe.w_gu_i4"]["pos_digest"]
    assert d_orig["leaves"]["main.swa.router_w"]["pos_digest"] != d_perm_a["leaves"]["main.swa.router_w"]["pos_digest"]

    # Prefix-cache & CompactBoundarySnapshotV3 invalidation via checkpoint-salted root hash
    root_orig = compute_prefix_snapshot_root_hash(weights_digest=d_orig)
    root_a = compute_prefix_snapshot_root_hash(weights_digest=d_perm_a)
    root_b = compute_prefix_snapshot_root_hash(expert_permutation_sha256=sha_b)
    assert len(root_orig) == 32 and len(root_a) == 32 and len(root_b) == 32
    assert root_orig != root_a
    assert root_a != root_b

    page_size = 8
    page_tokens = list(range(100, 100 + page_size))
    h_orig = hash_page(root_orig, page_tokens, page_size=page_size)
    h_perm_a = hash_page(root_a, page_tokens, page_size=page_size)
    assert h_orig != h_perm_a

    # Insert a CompactBoundarySnapshotV3 cached under the unpermuted checkpoint
    rng = np.random.default_rng(9)
    k_swa = np.zeros((2, 2, 2, 8, 4), dtype=ml_dtypes.bfloat16)
    v_swa = np.zeros_like(k_swa)
    pos_swa = np.full((2, 8), -1, dtype=np.int32)
    pos_swa[:, :4] = np.arange(4, dtype=np.int32)[None, :]
    k_swa[..., :4, :] = rng.standard_normal((2, 2, 2, 4, 4)).astype(ml_dtypes.bfloat16)
    v_swa[..., :4, :] = rng.standard_normal((2, 2, 2, 4, 4)).astype(ml_dtypes.bfloat16)
    compact_snap = compress_boundary_snapshot(
        BoundarySnapshot(
            swa_state=(k_swa, v_swa, np.ones((2, 2, 2, 8), dtype=ml_dtypes.bfloat16), np.ones((2, 2, 2, 8), dtype=ml_dtypes.bfloat16), pos_swa),
            conv_state=None,
            dspark_state=None,
            boundary_tokens=page_size,
        )
    )
    assert isinstance(compact_snap, CompactBoundarySnapshotV3)

    pc = V3PagePrefixCache(page_size=page_size)
    pc.insert_or_pin_page(None, h_orig, phys_page=1, snapshot=compact_snap)
    assert pc.get_entry(h_orig) is not None
    # Lookup using the permuted checkpoint's salted hash MUST miss (invalidating stale snapshot!)
    assert pc.get_entry(h_perm_a) is None

    # Metadata validation rejects legacy & cross-permutation snapshots
    meta_orig = build_snapshot_checkpoint_metadata(d_orig)
    meta_a = build_snapshot_checkpoint_metadata(d_perm_a)
    legacy_meta: dict[str, str] = {}  # pre-K5 snapshot without expert_permutation_sha256

    assert is_snapshot_compatible_with_checkpoint(meta_orig, d_orig) is True
    assert is_snapshot_compatible_with_checkpoint(meta_a, d_perm_a) is True
    assert is_snapshot_compatible_with_checkpoint(legacy_meta, d_orig) is True
    # Legacy (unpermuted) snapshot MUST be rejected against permuted checkpoint A
    assert is_snapshot_compatible_with_checkpoint(legacy_meta, d_perm_a) is False
    with pytest.raises(ValueError, match="expert_permutation_sha256"):
        validate_snapshot_checkpoint_compatibility(legacy_meta, d_perm_a)
    # Snapshot from unpermuted checkpoint MUST be rejected against permuted checkpoint A
    assert is_snapshot_compatible_with_checkpoint(meta_orig, d_perm_a) is False
    # Snapshot from perm A MUST be rejected against unpermuted or perm B checkpoint
    assert is_snapshot_compatible_with_checkpoint(meta_a, d_orig) is False
    assert is_snapshot_compatible_with_checkpoint(meta_a, d_override_b) is False
