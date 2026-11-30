"""v2 Compressed Streaming GGUF -> 4-chip TPU v5p (EP=4, TP=4) Weight Packer & Quality Gate.

Upgrades Inkling 2 Small's TPU v5p safetensors shard format from v1 (`5.00 bpw` G=16 down +
`bf16` dense attention/vocab) to **v2 compressed format**, reclaiming **`+4.37 GiB/chip` =
`+17.5 GiB` cluster HBM3** on 4-chip TPU `v5p-8` (enabling up to 42 unshared / 244+ shared-prefix
291K Claude Code sessions):

  - `moe.gate.{lo2,hi1,scales}` & `moe.up.{lo2,hi1,scales}`: **3.50 bpw** TPU 3-bit (`G=32`)
  - `moe.down.q4` `(E_loc, I//256, 32, D) u32` + `moe.down.scales_u32` `(E_loc, I//256, 8, D//2) u32`:
    **4.50 bpw** TPU 4-bit (`G=32`, block-256 paired bf16 scales packed in u32 -> 4096 B exact tiles,
    half the scale bytes of v1 `moe.down.scales`!)
  - Dense attention projections (`attn.{q,k,v,o,gate,rel}_proj.{w_i8,scales}`, or optionally
    pre-fused `attn.qkv_mega.{w_i8,scales}` on SWA layers) + vocab-sharded `token_embd.{w_i8,scales}`
    & `lm_head.{w_i8,scales}`: **per-channel symmetric INT8** (`int8` weights + `float32` scales).
  - MoE router (`moe.router.weight`, `moe.router.bias`), RMSNorms, Block Attention Residual queries,
    clip scales, sink/dynamic-conv projections, and static short-conv weights stay full precision
    (`f32` / `bf16`) for exact routing and numerical stability.

Reuses the verified zero-copy `mmap` `GGUFReader`, `write_minimal_gguf`, `dequantize_tensor`, and
`dequantize_expert_slice` primitives from `packer/{ggml_dequant,gguf_to_tpu_v5p}.py` and streams
ONE expert at a time so even a 283.5 GB Q3_K_M GGUF packs in bounded RAM.

Includes `verify_v2_shard_quality(...)`: automated post-pack cosine-similarity quality gate against
the GGUF's FP32 dequantized reference that fails fast if any quantized tensor drops below threshold.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import jax.numpy as jnp
import ml_dtypes
import numpy as np
from safetensors.numpy import load_file as safetensors_load_np
from safetensors.numpy import save_file as safetensors_save_file

from models.inkling2_small.packer.ggml_dequant import (
    GGMLType,
    GGML_TYPE_INFO,
    dequantize_expert_slice,
    dequantize_tensor,
)
from models.inkling2_small.packer.gguf_to_tpu_v5p import (
    GGUFReader,
    GGUFTensorInfo,
    GGUFValueType,
    _discover_layers,
    _infer_layer_dims,
    _parse_layers_arg,
    _prepare_rel_bias_rev_pad,
    _record_tensor_meta,
    _to_bf16_np,
    _to_f32_np,
    write_minimal_gguf,
)
from models.inkling2_small.ref.compressed_weights import (
    G32_GROUPS_PER_TILE as MOE4_G32_GROUPS_PER_TILE,
    K_TILE as MOE4_K_TILE,
    SCALE_PAIR_BLOCK_N as MOE4_SCALE_PAIR_BLOCK_N,
    dequantize_dense_int8,
    quantize_dense_int8,
    quantize_pack_4bit_g32_tpu,
    unpack_4bit_g32_tpu_ref,
)
from models.inkling2_small.ref.moe_3bit_gate_up_situ import (
    GROUPS_PER_SUPERTILE as MOE3_GROUPS_PER_SUPERTILE,
    K_SUPER_TILE as MOE3_K_SUPER_TILE,
    quantize_pack_3bit_tpu,
    unpack_3bit_tpu_ref,
)
from models.inkling2_small.spec import V5P_NUM_CHIPS

V2_MANIFEST_FORMAT = "inkling2_tpu_v5p_shards_v2"

# Default post-pack quality gate thresholds (cosine similarity vs FP32 GGUF dequant reference)
DEFAULT_MIN_COS_DENSE_INT8 = 0.9999
DEFAULT_MIN_COS_LM_HEAD = 0.9999
DEFAULT_MIN_COS_EMBED = 0.9999
DEFAULT_MIN_COS_MOE_DOWN = 0.994
DEFAULT_MIN_COS_MOE_GATE_UP = 0.980


# ---------------------------------------------------------------------------
# Quality gate dataclasses & error type
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TensorQualityResult:
    """Per-tensor post-pack quantization quality & compression measurement."""

    tensor_name: str
    category: str  # "moe_3bit" | "moe_4bit_g32" | "dense_int8" | "embed_int8" | "lm_head_int8"
    cosine_similarity: float
    rel_l2_error: float
    rmse: float
    threshold: float
    passed: bool
    packed_bytes: int
    reference_bf16_bytes: int

    @property
    def compression_ratio_vs_bf16(self) -> float:
        return (self.reference_bf16_bytes / self.packed_bytes) if self.packed_bytes > 0 else 1.0


@dataclass(frozen=True)
class V2QualityReport:
    """Aggregated quality gate report for a v2 packed TPU v5p shard directory."""

    gguf_path: str
    shard_dir: str
    chip: int
    layers_verified: tuple[int, ...]
    results: tuple[TensorQualityResult, ...]
    passed: bool
    min_cosine_by_category: dict[str, float]
    failed_tensors: tuple[str, ...]

    def summary(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        lines = [
            f"=== v2 Compressed Shard Quality Gate [{status}] "
            f"(chip={self.chip}, layers={list(self.layers_verified)}) ===",
        ]
        for cat, min_cos in sorted(self.min_cosine_by_category.items()):
            lines.append(f"  category={cat:<14s} min_cos={min_cos:.6f}")
        for r in self.results:
            flag = "OK  " if r.passed else "FAIL"
            lines.append(
                f"  [{flag}] {r.tensor_name:<34s} cos={r.cosine_similarity:.6f} "
                f"(>= {r.threshold:.4f}) rel_l2={r.rel_l2_error:.5f} "
                f"bytes={r.packed_bytes:,} ({r.compression_ratio_vs_bf16:.2f}x vs bf16)"
            )
        if self.failed_tensors:
            lines.append(f"  FAILED TENSORS: {list(self.failed_tensors)}")
        return "\n".join(lines)


class ShardQualityError(RuntimeError):
    """Raised when `verify_v2_shard_quality` detects a tensor below its cosine threshold."""

    def __init__(self, message: str, report: V2QualityReport) -> None:
        super().__init__(message)
        self.report = report


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _quantize_dense_int8_np(weights_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize `(K, N)` FP32 matrix to contiguous `(K, N) int8` + `(N,) float32` scales."""
    q = quantize_dense_int8(np.ascontiguousarray(weights_f32, dtype=np.float32))
    return (
        np.ascontiguousarray(np.asarray(q.w_i8, dtype=np.int8)),
        np.ascontiguousarray(np.asarray(q.scales, dtype=np.float32)),
    )


def _dequantize_full_tensor(reader: GGUFReader, name: str) -> np.ndarray:
    """Zero-copy `dequantize_tensor` wrapper over `reader.tensor_view(name)`."""
    info = reader.tensors[name]
    with reader.tensor_view(name) as mv:
        return dequantize_tensor(mv, info.ggml_type, info.shape)


def _dequantize_expert_zero_copy(
    reader: GGUFReader,
    name: str,
    expert_idx: int,
    row_start: int = 0,
    row_end: int | None = None,
) -> np.ndarray:
    """Zero-copy single-expert slice dequantization using `dequantize_expert_slice`."""
    info = reader.tensors[name]
    with reader.tensor_view(name) as mv:
        return dequantize_expert_slice(
            mv,
            info.ggml_type,
            info.shape,
            expert_idx,
            row_start=row_start,
            row_end=row_end,
        )


def _cosine_rel_l2_rmse(ref: np.ndarray, rec: np.ndarray) -> tuple[float, float, float]:
    """Compute `(cosine_similarity, rel_l2_error, rmse)` in FP64 with zero-vector safety."""
    a = np.asarray(ref, dtype=np.float64).ravel()
    b = np.asarray(rec, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch in quality metric: ref {ref.shape} vs rec {rec.shape}")
    diff = a - b
    rmse = float(np.sqrt(np.mean(diff * diff))) if a.size > 0 else 0.0
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 and norm_b == 0.0:
        return 1.0, 0.0, 0.0
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0, 1.0, rmse
    cos = float(np.dot(a, b) / (norm_a * norm_b))
    rel_l2 = float(np.linalg.norm(diff) / norm_a)
    return cos, rel_l2, rmse


# ---------------------------------------------------------------------------
# Global tensors: INT8 vocab-sharded token_embd & lm_head + FP32 norms/queries
# ---------------------------------------------------------------------------
def _pack_global_tensors_v2(
    reader: GGUFReader,
    out_dir: Path,
    num_chips: int,
) -> tuple[dict[str, dict[str, Any]], int]:
    """Stream-pack non-layer global tensors in v2 format (INT8 vocab shards + FP32 norms).

    Returns `(per_chip_manifest_entries, estimated_v1_bytes_across_chips)`.
    """
    global_names = (
        "token_embd.weight",
        "token_embd_norm.weight",
        "output_res_query.weight",
        "output_norm.weight",
        "output.weight",
    )
    present = [n for n in global_names if n in reader.tensors]
    if not present:
        return {}, 0

    replicated: dict[str, tuple[np.ndarray, str, int]] = {}
    for name in ("token_embd_norm.weight", "output_res_query.weight", "output_norm.weight"):
        if name in reader.tensors:
            info = reader.tensors[name]
            replicated[name] = (_to_f32_np(_dequantize_full_tensor(reader, name)), name, info.ggml_type)

    results: dict[str, dict[str, Any]] = {}
    v1_est_total = 0

    for chip in range(num_chips):
        tensors_out: dict[str, np.ndarray] = {}
        tensor_meta: dict[str, Any] = {}

        for key, (arr, src, gtype) in replicated.items():
            tensors_out[key] = arr
            _record_tensor_meta(tensor_meta, key, arr, src, gtype)
            v1_est_total += int(arr.nbytes)

        # Vocab-parallel TP sharded token_embd -> per-token (per-row) INT8:
        #   token_embd.w_i8:   (V_loc, D) int8
        #   token_embd.scales: (V_loc,)   float32
        if "token_embd.weight" in reader.tensors:
            info = reader.tensors["token_embd.weight"]
            v_total = info.shape[0]
            if v_total % num_chips == 0:
                v_loc = v_total // num_chips
                w_slice = reader.dequantize_rows("token_embd.weight", chip * v_loc, (chip + 1) * v_loc)
            else:
                w_slice = _dequantize_full_tensor(reader, "token_embd.weight")
            v1_est_total += int(w_slice.size * 2)  # v1 stored bf16
            # Quantize columns of w_slice.T (D, V_loc) -> 1 FP32 scale per vocab row
            w_t_i8, row_scales = _quantize_dense_int8_np(w_slice.T)
            emb_i8 = np.ascontiguousarray(w_t_i8.T)
            tensors_out["token_embd.w_i8"] = emb_i8
            tensors_out["token_embd.scales"] = row_scales
            _record_tensor_meta(tensor_meta, "token_embd.w_i8", emb_i8, info.name, info.ggml_type)
            _record_tensor_meta(tensor_meta, "token_embd.scales", row_scales, info.name, info.ggml_type)
            del w_slice, w_t_i8

        # Vocab-parallel TP sharded lm_head (GGML `output.weight` (V, D) -> TPU (D, V_loc)) ->
        # per-output-channel INT8 ready for `dense_int8_linear_pallas`:
        #   lm_head.w_i8:   (D, V_loc) int8
        #   lm_head.scales: (V_loc,)   float32
        if "output.weight" in reader.tensors:
            info = reader.tensors["output.weight"]
            v_total = info.shape[0]
            if v_total % num_chips == 0:
                v_loc = v_total // num_chips
                w_slice = reader.dequantize_rows("output.weight", chip * v_loc, (chip + 1) * v_loc)
            else:
                w_slice = _dequantize_full_tensor(reader, "output.weight")
            v1_est_total += int(w_slice.size * 2)  # v1 stored bf16
            lm_i8, lm_scales = _quantize_dense_int8_np(w_slice.T)
            tensors_out["lm_head.w_i8"] = lm_i8
            tensors_out["lm_head.scales"] = lm_scales
            _record_tensor_meta(tensor_meta, "lm_head.w_i8", lm_i8, info.name, info.ggml_type)
            _record_tensor_meta(tensor_meta, "lm_head.scales", lm_scales, info.name, info.ggml_type)
            del w_slice

        chip_dir = out_dir / f"chip_{chip}"
        chip_dir.mkdir(parents=True, exist_ok=True)
        shard_path = chip_dir / "globals.safetensors"
        safetensors_save_file(tensors_out, str(shard_path))
        file_bytes = shard_path.stat().st_size
        results[f"chip_{chip}"] = {
            "path": f"chip_{chip}/globals.safetensors",
            "file_bytes": file_bytes,
            "total_tensor_bytes": sum(int(a.nbytes) for a in tensors_out.values()),
            "tensors": tensor_meta,
        }

    return results, v1_est_total


# ---------------------------------------------------------------------------
# Per-layer non-expert tensors: INT8 dense attention + FP32/BF16 routing/norms/convs
# ---------------------------------------------------------------------------
def _collect_layer_non_expert_shards_v2(
    reader: GGUFReader,
    layer_id: int,
    dims: dict[str, Any],
    num_chips: int,
    *,
    fuse_qkv_mega: bool = False,
) -> tuple[
    list[dict[str, np.ndarray]],
    list[dict[str, Any]],
    list[dict[str, Any]] | None,
    int,
]:
    """Dequantize, TP-shard, and INT8-compress dense attention weights for one layer.

    Keeps MoE router, norms, AttnRes queries, static short convs, and small projections
    (`sink_proj`, `k/v_conv_proj`, `rel_bias_rev_pad`, `q/rel_clip`) at full precision (`f32`/`bf16`).

    When `fuse_qkv_mega=True` on an SWA layer (`is_swa=True`, where `x_q == x_k == x_v`),
    pre-fuses `[W_q, W_k, W_v, W_gate]` into a single 256-column-aligned
    `attn.qkv_mega.{w_i8,scales}` tensor and returns the exact `qkv_mega_layout` slice map.
    """
    p = f"blk.{layer_id}."
    hidden = dims["hidden_size"]
    e_total = dims["n_routed_experts"]
    h_q = dims["num_q_heads"]
    h_kv = dims["num_kv_heads"]
    head_dim = dims["head_dim"]
    d_rel = dims["d_rel"]
    sconv_w = dims["sconv_kernel_size"]

    per_chip_tensors: list[dict[str, np.ndarray]] = [{} for _ in range(num_chips)]
    per_chip_meta: list[dict[str, Any]] = [{} for _ in range(num_chips)]
    v1_est_bytes = 0

    def put_replicated(dst_key: str, arr: np.ndarray, src_name: str, src_type: int) -> None:
        nonlocal v1_est_bytes
        arr_c = np.ascontiguousarray(arr)
        for c in range(num_chips):
            per_chip_tensors[c][dst_key] = arr_c
            _record_tensor_meta(per_chip_meta[c], dst_key, arr_c, src_name, src_type)
            v1_est_bytes += int(arr_c.nbytes)

    def put_sharded(dst_key: str, shards: list[np.ndarray], src_name: str, src_type: int) -> None:
        nonlocal v1_est_bytes
        for c, arr in enumerate(shards):
            arr_c = np.ascontiguousarray(arr)
            per_chip_tensors[c][dst_key] = arr_c
            _record_tensor_meta(per_chip_meta[c], dst_key, arr_c, src_name, src_type)
            v1_est_bytes += int(arr_c.nbytes)

    def put_sharded_int8(
        dst_prefix: str,
        fp32_shards: list[np.ndarray],
        src_name: str,
        src_type: int,
    ) -> None:
        nonlocal v1_est_bytes
        for c, w_f32 in enumerate(fp32_shards):
            v1_est_bytes += int(w_f32.size * 2)  # v1 stored bf16
            w_i8, sc = _quantize_dense_int8_np(w_f32)
            per_chip_tensors[c][f"{dst_prefix}.w_i8"] = w_i8
            per_chip_tensors[c][f"{dst_prefix}.scales"] = sc
            _record_tensor_meta(per_chip_meta[c], f"{dst_prefix}.w_i8", w_i8, src_name, src_type)
            _record_tensor_meta(per_chip_meta[c], f"{dst_prefix}.scales", sc, src_name, src_type)

    # ---- Norms (replicated f32) ----
    for src_suffix, dst_key in (
        ("attn_norm.weight", "attn_norm.weight"),
        ("attn_q_inp_norm.weight", "attn.q_inp_norm.weight"),
        ("attn_k_inp_norm.weight", "attn.k_inp_norm.weight"),
        ("attn_v_inp_norm.weight", "attn.v_inp_norm.weight"),
        ("ffn_norm.weight", "ffn_norm.weight"),
    ):
        src = p + src_suffix
        if src in reader.tensors:
            info = reader.tensors[src]
            put_replicated(dst_key, _to_f32_np(_dequantize_full_tensor(reader, src)), src, info.ggml_type)

    # ---- Block Attention Residual queries (replicated f32) ----
    for src_suffix, dst_key in (
        ("attn_res_query.weight", "attn_res_query.weight"),
        ("ffn_res_query.weight", "ffn_res_query.weight"),
    ):
        src = p + src_suffix
        if src in reader.tensors:
            info = reader.tensors[src]
            put_replicated(dst_key, _to_f32_np(_dequantize_full_tensor(reader, src)), src, info.ggml_type)

    # ---- MoE router (replicated f32; GGML (E, D) -> TPU (D, E) — NEVER quantized!) ----
    router_src = p + "ffn_gate_inp.weight"
    if router_src in reader.tensors:
        info = reader.tensors[router_src]
        w_router = _dequantize_full_tensor(reader, router_src)
        if w_router.shape != (e_total, hidden):
            raise ValueError(
                f"Layer {layer_id}: router shape {w_router.shape} != {(e_total, hidden)}"
            )
        put_replicated("moe.router.weight", _to_f32_np(w_router.T), router_src, info.ggml_type)

    for bias_suffix in ("exp_probs_b.bias", "ffn_exp_probs_b.bias"):
        bias_src = p + bias_suffix
        if bias_src in reader.tensors:
            info = reader.tensors[bias_src]
            put_replicated(
                "moe.router.bias", _to_f32_np(_dequantize_full_tensor(reader, bias_src)), bias_src, info.ggml_type
            )
            break

    # ---- Post-attention & post-FFN short convolutions (replicated f32, lag-0 first) ----
    for src_suffix, dst_key in (
        ("attn_post_conv.weight", "attn.post_conv.weight"),
        ("ffn_post_conv.weight", "ffn_post_conv.weight"),
    ):
        src = p + src_suffix
        if src in reader.tensors:
            info = reader.tensors[src]
            w_conv = _dequantize_full_tensor(reader, src)  # (D, W), oldest tap first
            put_replicated(dst_key, _to_f32_np(w_conv.T[::-1]), src, info.ggml_type)

    if not dims["has_attn"]:
        return per_chip_tensors, per_chip_meta, None, v1_est_bytes

    if h_q % num_chips != 0 or h_kv % num_chips != 0:
        raise ValueError(
            f"Layer {layer_id}: H_q={h_q}, H_kv={h_kv} must both be divisible by num_chips={num_chips}"
        )
    h_q_loc = h_q // num_chips
    h_kv_loc = h_kv // num_chips

    # Helper to load TP-sharded column-parallel attention matrices as FP32 `(D, N_loc)`
    def _load_col_shards(src_suffix: str, n_heads: int, n_heads_loc: int, dim_per_head: int) -> tuple[list[np.ndarray], GGUFTensorInfo] | None:
        src = p + src_suffix
        if src not in reader.tensors:
            return None
        info = reader.tensors[src]
        w = _dequantize_full_tensor(reader, src).reshape(n_heads, dim_per_head, hidden)
        shards = [
            np.ascontiguousarray(
                w[c * n_heads_loc : (c + 1) * n_heads_loc].reshape(n_heads_loc * dim_per_head, hidden).T,
                dtype=np.float32,
            )
            for c in range(num_chips)
        ]
        return shards, info

    q_res = _load_col_shards("attn_q.weight", h_q, h_q_loc, head_dim)
    k_res = _load_col_shards("attn_k.weight", h_kv, h_kv_loc, head_dim)
    v_res = _load_col_shards("attn_v.weight", h_kv, h_kv_loc, head_dim)
    gate_res = _load_col_shards("attn_gate.weight", h_q, h_q_loc, head_dim)
    rel_res = _load_col_shards("attn_rel.weight", h_q, h_q_loc, d_rel)

    qkv_mega_layout: list[dict[str, Any]] | None = None
    can_fuse_mega = (
        fuse_qkv_mega
        and dims["is_swa"]
        and q_res is not None
        and k_res is not None
        and v_res is not None
        and gate_res is not None
    )

    if can_fuse_mega:
        # On SWA layers, x_q == x_k == x_v -> fuse [W_q, W_k, W_v, W_gate] into a single
        # 256-col TPU-aligned INT8 mega projection (zero extra bytes, 1 kernel launch instead of 4!)
        assert q_res is not None and k_res is not None and v_res is not None and gate_res is not None
        parts_info = [
            ("q_proj", p + "attn_q.weight", q_res[0], q_res[1]),
            ("k_proj", p + "attn_k.weight", k_res[0], k_res[1]),
            ("v_proj", p + "attn_v.weight", v_res[0], v_res[1]),
            ("gate_proj", p + "attn_gate.weight", gate_res[0], gate_res[1]),
        ]
        qkv_mega_layout = []
        col_off = 0
        for short_name, src_name, shards, _ in parts_info:
            ncols = int(shards[0].shape[1])
            qkv_mega_layout.append(
                {"name": short_name, "source": src_name, "col_start": col_off, "col_end": col_off + ncols}
            )
            col_off += ncols

        mega_shards = [
            np.ascontiguousarray(np.concatenate([shards[c] for _, _, shards, _ in parts_info], axis=1))
            for c in range(num_chips)
        ]
        put_sharded_int8(
            "attn.qkv_mega",
            mega_shards,
            ",".join(src_name for _, src_name, _, _ in parts_info),
            q_res[1].ggml_type,
        )
    else:
        for dst_prefix, res in (
            ("attn.q_proj", q_res),
            ("attn.k_proj", k_res),
            ("attn.v_proj", v_res),
            ("attn.gate_proj", gate_res),
        ):
            if res is not None:
                shards, info = res
                put_sharded_int8(dst_prefix, shards, info.name, info.ggml_type)

    if rel_res is not None:
        shards, info = rel_res
        put_sharded_int8("attn.rel_proj", shards, info.name, info.ggml_type)

    # ---- Attention row-parallel O projection: GGML (D, H_q * D_h) -> TPU (H_q_loc * D_h, D) INT8 ----
    o_src = p + "attn_output.weight"
    if o_src in reader.tensors:
        info = reader.tensors[o_src]
        w_o = _dequantize_full_tensor(reader, o_src).reshape(hidden, h_q, head_dim)
        o_shards = [
            np.ascontiguousarray(
                w_o[:, c * h_q_loc : (c + 1) * h_q_loc, :].reshape(hidden, h_q_loc * head_dim).T,
                dtype=np.float32,
            )
            for c in range(num_chips)
        ]
        put_sharded_int8("attn.o_proj", o_shards, o_src, info.ggml_type)

    # ---- Sink projection (tiny, kept bf16): GGML (H_q, D) -> TPU (D, H_q_loc) bf16 ----
    sink_src = p + "attn_sink_proj.weight"
    if sink_src in reader.tensors:
        info = reader.tensors[sink_src]
        w_sink = _dequantize_full_tensor(reader, sink_src)
        shards = [_to_bf16_np(w_sink[c * h_q_loc : (c + 1) * h_q_loc].T) for c in range(num_chips)]
        put_sharded("attn.sink_proj.weight", shards, sink_src, info.ggml_type)

    # ---- Q & R L2-clip scales (f32) ----
    for src_suffix, dst_key in (
        ("attn_q_clip.weight", "attn.q_clip.weight"),
        ("attn_rel_clip.weight", "attn.rel_clip.weight"),
    ):
        src = p + src_suffix
        if src in reader.tensors:
            info = reader.tensors[src]
            w = _dequantize_full_tensor(reader, src)
            shards = [_to_f32_np(w[c * h_q_loc : (c + 1) * h_q_loc]) for c in range(num_chips)]
            put_sharded(dst_key, shards, src, info.ggml_type)

    # ---- Relative-position bias table -> `prepare_rel_proj_rev_padded` (replicated bf16) ----
    rel_bias_src = p + "attn_rel_bias.weight"
    if rel_bias_src in reader.tensors:
        info = reader.tensors[rel_bias_src]
        w_bias = _dequantize_full_tensor(reader, rel_bias_src)
        put_replicated("attn.rel_bias_rev_pad", _prepare_rel_bias_rev_pad(w_bias), rel_bias_src, info.ggml_type)

    # ---- K & V static short convs (f32, lag-0 first) ----
    for src_suffix, dst_key in (
        ("attn_k_conv.weight", "attn.k_conv.weight"),
        ("attn_v_conv.weight", "attn.v_conv.weight"),
    ):
        src = p + src_suffix
        if src in reader.tensors:
            info = reader.tensors[src]
            w_conv = _dequantize_full_tensor(reader, src)
            w_lag0 = w_conv.T[::-1].reshape(sconv_w, h_kv, head_dim)
            shards = [
                _to_f32_np(w_lag0[:, c * h_kv_loc : (c + 1) * h_kv_loc, :])
                for c in range(num_chips)
            ]
            put_sharded(dst_key, shards, src, info.ggml_type)

    # ---- Global-layer dynamic K/V conv tap projections (tiny, kept bf16) ----
    for src_suffix, dst_key in (
        ("attn_k_conv_proj.weight", "attn.k_conv_proj.weight"),
        ("attn_v_conv_proj.weight", "attn.v_conv_proj.weight"),
    ):
        src = p + src_suffix
        if src in reader.tensors:
            info = reader.tensors[src]
            w = _dequantize_full_tensor(reader, src).reshape(h_kv, sconv_w, hidden)
            shards = [
                _to_bf16_np(
                    w[c * h_kv_loc : (c + 1) * h_kv_loc].reshape(h_kv_loc * sconv_w, hidden).T
                )
                for c in range(num_chips)
            ]
            put_sharded(dst_key, shards, src, info.ggml_type)

    return per_chip_tensors, per_chip_meta, qkv_mega_layout, v1_est_bytes


# ---------------------------------------------------------------------------
# Per-layer MoE experts: 3.50-bpw 3-bit gate/up + 4.50-bpw G=32 4-bit down
# ---------------------------------------------------------------------------
def _stream_pack_chip_experts_v2(
    reader: GGUFReader,
    layer_id: int,
    chip: int,
    dims: dict[str, Any],
    num_chips: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any], int]:
    """Stream ONE expert at a time for `(layer_id, chip)` into v2 TPU packed tiles.

    - `moe.gate` & `moe.up`: 3.50 bpw (`lo2`, `hi1`, `scales`) via `quantize_pack_3bit_tpu`
    - `moe.down`: **4.50 bpw `G=32`** (`q4`, `scales_u32`) via `quantize_pack_4bit_g32_tpu`
    """
    p = f"blk.{layer_id}."
    hidden = dims["hidden_size"]
    inter = dims["intermediate_size"]
    e_total = dims["n_routed_experts"]
    e_local = e_total // num_chips
    e_start = chip * e_local

    if hidden % MOE3_K_SUPER_TILE != 0 or inter % 128 != 0:
        raise ValueError(
            f"Layer {layer_id}: gate/up (K={hidden}, N={inter}) must satisfy K%512==0 and N%128==0"
        )
    if inter % MOE4_K_TILE != 0 or hidden % MOE4_SCALE_PAIR_BLOCK_N != 0:
        raise ValueError(
            f"Layer {layer_id}: down (K={inter}, N={hidden}) must satisfy "
            f"K%{MOE4_K_TILE}==0 and N%{MOE4_SCALE_PAIR_BLOCK_N}==0 for 4.50-bpw G=32 packing"
        )

    kp_gu = hidden // MOE3_K_SUPER_TILE
    kp_dn = inter // MOE4_K_TILE

    gate_lo2 = np.empty((e_local, kp_gu, 32, inter), dtype=np.uint32)
    gate_hi1 = np.empty((e_local, kp_gu, 16, inter), dtype=np.uint32)
    gate_scales = np.empty((e_local, kp_gu, MOE3_GROUPS_PER_SUPERTILE, inter), dtype=ml_dtypes.bfloat16)

    up_lo2 = np.empty((e_local, kp_gu, 32, inter), dtype=np.uint32)
    up_hi1 = np.empty((e_local, kp_gu, 16, inter), dtype=np.uint32)
    up_scales = np.empty((e_local, kp_gu, MOE3_GROUPS_PER_SUPERTILE, inter), dtype=ml_dtypes.bfloat16)

    down_q4 = np.empty((e_local, kp_dn, 32, hidden), dtype=np.uint32)
    down_scales_u32 = np.empty((e_local, kp_dn, MOE4_G32_GROUPS_PER_TILE, hidden // 2), dtype=np.uint32)

    has_fused_gu = dims["has_fused_gate_up"]
    gu_name = p + "ffn_gate_up_exps.weight"
    gate_name = gu_name if has_fused_gu else (p + "ffn_gate_exps.weight")
    up_name = gu_name if has_fused_gu else (p + "ffn_up_exps.weight")
    down_name = p + "ffn_down_exps.weight"

    gate_info = reader.tensors[gate_name]
    up_info = reader.tensors[up_name]
    down_info = reader.tensors[down_name]

    for local_e in range(e_local):
        global_e = e_start + local_e

        # Gate: GGUF rows [0 : inter] -> transpose to (hidden, inter) -> 3.50-bpw 3-bit
        w_gate_nk = (
            _dequantize_expert_zero_copy(reader, gu_name, global_e, row_start=0, row_end=inter)
            if has_fused_gu
            else _dequantize_expert_zero_copy(reader, gate_name, global_e)
        )
        p_gate = quantize_pack_3bit_tpu(np.ascontiguousarray(w_gate_nk.T))
        gate_lo2[local_e] = np.asarray(p_gate.lo2, dtype=np.uint32)
        gate_hi1[local_e] = np.asarray(p_gate.hi1, dtype=np.uint32)
        gate_scales[local_e] = np.asarray(p_gate.scales, dtype=ml_dtypes.bfloat16)
        del w_gate_nk, p_gate

        # Up: GGUF rows [inter : 2*inter] -> transpose to (hidden, inter) -> 3.50-bpw 3-bit
        w_up_nk = (
            _dequantize_expert_zero_copy(reader, gu_name, global_e, row_start=inter, row_end=2 * inter)
            if has_fused_gu
            else _dequantize_expert_zero_copy(reader, up_name, global_e)
        )
        p_up = quantize_pack_3bit_tpu(np.ascontiguousarray(w_up_nk.T))
        up_lo2[local_e] = np.asarray(p_up.lo2, dtype=np.uint32)
        up_hi1[local_e] = np.asarray(p_up.hi1, dtype=np.uint32)
        up_scales[local_e] = np.asarray(p_up.scales, dtype=ml_dtypes.bfloat16)
        del w_up_nk, p_up

        # Down: GGUF (hidden, inter) -> transpose to (inter, hidden) -> 4.50-bpw G=32 4-bit
        w_down_nk = _dequantize_expert_zero_copy(reader, down_name, global_e)
        p_down = quantize_pack_4bit_g32_tpu(np.ascontiguousarray(w_down_nk.T))
        down_q4[local_e] = np.asarray(p_down.q4, dtype=np.uint32)
        down_scales_u32[local_e] = np.asarray(p_down.scales_u32, dtype=np.uint32)
        del w_down_nk, p_down

    tensors_out = {
        "moe.gate.lo2": gate_lo2,
        "moe.gate.hi1": gate_hi1,
        "moe.gate.scales": gate_scales,
        "moe.up.lo2": up_lo2,
        "moe.up.hi1": up_hi1,
        "moe.up.scales": up_scales,
        "moe.down.q4": down_q4,
        "moe.down.scales_u32": down_scales_u32,
    }
    meta: dict[str, Any] = {}
    for k, src_name, src_type in (
        ("moe.gate.lo2", gate_name, gate_info.ggml_type),
        ("moe.gate.hi1", gate_name, gate_info.ggml_type),
        ("moe.gate.scales", gate_name, gate_info.ggml_type),
        ("moe.up.lo2", up_name, up_info.ggml_type),
        ("moe.up.hi1", up_name, up_info.ggml_type),
        ("moe.up.scales", up_name, up_info.ggml_type),
        ("moe.down.q4", down_name, down_info.ggml_type),
        ("moe.down.scales_u32", down_name, down_info.ggml_type),
    ):
        _record_tensor_meta(meta, k, tensors_out[k], src_name, src_type)

    # v1 had G=16 (16 bf16 rows = 2x the bytes of G=32 scales_u32)
    v1_down_scales_bytes = e_local * kp_dn * 16 * hidden * 2
    v1_exp_bytes = (
        gate_lo2.nbytes
        + gate_hi1.nbytes
        + gate_scales.nbytes
        + up_lo2.nbytes
        + up_hi1.nbytes
        + up_scales.nbytes
        + down_q4.nbytes
        + v1_down_scales_bytes
    )
    return tensors_out, meta, int(v1_exp_bytes)


# ---------------------------------------------------------------------------
# Public v2 streaming packer entry point
# ---------------------------------------------------------------------------
def pack_gguf_to_v5p_v2_shards(
    gguf_path: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    *,
    num_chips: int = V5P_NUM_CHIPS,
    layers: Sequence[int] | None = None,
    include_globals: bool = True,
    fuse_qkv_mega: bool = False,
) -> dict[str, Any]:
    """Stream-pack an Inkling 2 GGUF checkpoint into v2 compressed TPU v5p safetensors shards.

    Writes:
      - `<out_dir>/chip_{c}/layer_{L:02d}.safetensors` for each chip `c` and layer `L`
      - `<out_dir>/chip_{c}/globals.safetensors` (when global embed/output tensors exist)
      - `<out_dir>/manifest.json` (`format = "inkling2_tpu_v5p_shards_v2"`)
    """
    if num_chips <= 0:
        raise ValueError(f"num_chips must be positive, got {num_chips}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    for c in range(num_chips):
        (out_path / f"chip_{c}").mkdir(parents=True, exist_ok=True)

    with GGUFReader(gguf_path) as reader:
        available_layers = _discover_layers(reader)
        if not available_layers:
            raise ValueError(f"No `blk.<L>.*` layers found in {gguf_path}")

        if layers is None:
            target_layers = available_layers
        else:
            missing = sorted(set(int(x) for x in layers) - set(available_layers))
            if missing:
                raise ValueError(f"Requested layers {missing} not present in {gguf_path}")
            target_layers = sorted(set(int(x) for x in layers))

        first_dims = _infer_layer_dims(reader, target_layers[0])
        if first_dims["n_routed_experts"] % num_chips != 0:
            raise ValueError(
                f"n_routed_experts={first_dims['n_routed_experts']} not divisible by num_chips={num_chips}"
            )

        manifest_shards: dict[str, dict[str, Any]] = {
            f"chip_{c}": {"layers": {}} for c in range(num_chips)
        }
        total_tensor_bytes = 0
        total_file_bytes = 0
        estimated_v1_tensor_bytes = 0
        swa_layers: list[int] = []
        global_layers: list[int] = []

        if include_globals:
            global_shards, v1_global_bytes = _pack_global_tensors_v2(reader, out_path, num_chips)
            estimated_v1_tensor_bytes += v1_global_bytes
            for chip_key, g_info in global_shards.items():
                manifest_shards[chip_key]["globals"] = g_info
                total_tensor_bytes += g_info["total_tensor_bytes"]
                total_file_bytes += g_info["file_bytes"]

        for layer_id in target_layers:
            dims = _infer_layer_dims(reader, layer_id)
            if dims["is_swa"]:
                swa_layers.append(layer_id)
            else:
                global_layers.append(layer_id)

            non_exp_tensors, non_exp_meta, qkv_mega_layout, v1_non_exp_bytes = (
                _collect_layer_non_expert_shards_v2(
                    reader,
                    layer_id,
                    dims,
                    num_chips,
                    fuse_qkv_mega=fuse_qkv_mega,
                )
            )
            estimated_v1_tensor_bytes += v1_non_exp_bytes

            for chip in range(num_chips):
                exp_tensors, exp_meta, v1_exp_bytes = _stream_pack_chip_experts_v2(
                    reader, layer_id, chip, dims, num_chips
                )
                estimated_v1_tensor_bytes += v1_exp_bytes
                combined_tensors = {**non_exp_tensors[chip], **exp_tensors}
                combined_meta = {**non_exp_meta[chip], **exp_meta}

                shard_rel = f"chip_{chip}/layer_{layer_id:02d}.safetensors"
                shard_path = out_path / shard_rel
                safetensors_save_file(combined_tensors, str(shard_path))

                file_bytes = shard_path.stat().st_size
                layer_tensor_bytes = sum(int(a.nbytes) for a in combined_tensors.values())
                total_file_bytes += file_bytes
                total_tensor_bytes += layer_tensor_bytes

                layer_entry: dict[str, Any] = {
                    "path": shard_rel,
                    "is_swa": bool(dims["is_swa"]),
                    "file_bytes": file_bytes,
                    "total_tensor_bytes": layer_tensor_bytes,
                    "tensors": combined_meta,
                }
                if qkv_mega_layout is not None:
                    layer_entry["qkv_mega_layout"] = qkv_mega_layout

                manifest_shards[f"chip_{chip}"]["layers"][str(layer_id)] = layer_entry
                del exp_tensors, combined_tensors

            del non_exp_tensors

        bytes_saved_vs_v1 = estimated_v1_tensor_bytes - total_tensor_bytes
        manifest: dict[str, Any] = {
            "format": V2_MANIFEST_FORMAT,
            "source_gguf": str(Path(gguf_path).name),
            "source_size_bytes": reader.file_size,
            "gguf_version": reader.version,
            "num_chips": num_chips,
            "ep": num_chips,
            "tp": num_chips,
            "layers_packed": target_layers,
            "compression": {
                "moe_gate_up_bpw": 3.5,
                "moe_down_bpw": 4.5,
                "moe_down_group_size": 32,
                "moe_down_scales_packing": "block256_bf16_pair_u32",
                "dense_attn_precision": "int8_per_channel",
                "vocab_precision": "int8_per_channel",
                "router_precision": "f32",
                "fuse_qkv_mega": bool(fuse_qkv_mega),
                "estimated_v1_tensor_bytes": estimated_v1_tensor_bytes,
                "bytes_saved_vs_v1": bytes_saved_vs_v1,
                "savings_pct_vs_v1": (
                    (100.0 * bytes_saved_vs_v1 / estimated_v1_tensor_bytes)
                    if estimated_v1_tensor_bytes > 0
                    else 0.0
                ),
            },
            "model_config": {
                "hidden_size": first_dims["hidden_size"],
                "intermediate_size": first_dims["intermediate_size"],
                "n_routed_experts": first_dims["n_routed_experts"],
                "experts_per_chip": first_dims["n_routed_experts"] // num_chips,
                "num_q_heads": first_dims["num_q_heads"],
                "q_heads_per_chip": (
                    first_dims["num_q_heads"] // num_chips if first_dims["num_q_heads"] else 0
                ),
                "num_kv_heads": first_dims["num_kv_heads"],
                "kv_heads_per_chip": (
                    first_dims["num_kv_heads"] // num_chips if first_dims["num_kv_heads"] else 0
                ),
                "head_dim": first_dims["head_dim"],
                "d_rel": first_dims["d_rel"],
                "rel_extent": first_dims["rel_extent"],
                "sconv_kernel_size": first_dims["sconv_kernel_size"],
                "swa_layers": swa_layers,
                "global_layers": global_layers,
            },
            "total_packed_bytes": total_tensor_bytes,
            "total_shard_file_bytes": total_file_bytes,
            "shards": manifest_shards,
        }

    manifest_path = out_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Automated Post-Pack Quality Gate (`verify_v2_shard_quality`)
# ---------------------------------------------------------------------------
def verify_v2_shard_quality(
    gguf_path: str | os.PathLike[str],
    shard_dir: str | os.PathLike[str],
    *,
    chip: int = 0,
    layers: Sequence[int] | None = None,
    min_cos_dense_int8: float = DEFAULT_MIN_COS_DENSE_INT8,
    min_cos_lm_head: float = DEFAULT_MIN_COS_LM_HEAD,
    min_cos_embed: float = DEFAULT_MIN_COS_EMBED,
    min_cos_moe_down: float = DEFAULT_MIN_COS_MOE_DOWN,
    min_cos_moe_gate_up: float = DEFAULT_MIN_COS_MOE_GATE_UP,
    raise_on_failure: bool = True,
) -> V2QualityReport:
    """Verify cosine similarity of every quantized tensor in a v2 shard against the FP32 GGUF ref.

    Checks `token_embd`, `lm_head`, every INT8 `attn.*` matrix (including pre-fused `attn.qkv_mega`),
    `moe.gate` (3.5-bpw), `moe.up` (3.5-bpw), and `moe.down` (4.5-bpw `G=32`).

    Fails fast by raising `ShardQualityError` if any tensor drops below its quality threshold
    (unless `raise_on_failure=False`).
    """
    shard_root = Path(shard_dir)
    manifest_path = shard_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {shard_root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != V2_MANIFEST_FORMAT:
        raise ValueError(
            f"Expected manifest format {V2_MANIFEST_FORMAT!r}, got {manifest.get('format')!r}"
        )

    num_chips = int(manifest["num_chips"])
    if not (0 <= chip < num_chips):
        raise ValueError(f"chip={chip} out of range [0, {num_chips})")

    packed_layers = [int(x) for x in manifest["layers_packed"]]
    if layers is None:
        target_layers = packed_layers
    else:
        missing = sorted(set(int(x) for x in layers) - set(packed_layers))
        if missing:
            raise ValueError(f"Layers {missing} were not packed in {shard_root}")
        target_layers = sorted(set(int(x) for x in layers))

    results: list[TensorQualityResult] = []
    chip_manifest = manifest["shards"][f"chip_{chip}"]

    def _record_and_check(
        tensor_name: str,
        category: str,
        ref: np.ndarray,
        rec: np.ndarray,
        threshold: float,
        packed_bytes: int,
    ) -> None:
        cos, rel_l2, rmse = _cosine_rel_l2_rmse(ref, rec)
        passed = bool(np.isfinite(cos) and cos >= threshold)
        res = TensorQualityResult(
            tensor_name=tensor_name,
            category=category,
            cosine_similarity=cos,
            rel_l2_error=rel_l2,
            rmse=rmse,
            threshold=threshold,
            passed=passed,
            packed_bytes=int(packed_bytes),
            reference_bf16_bytes=int(ref.size * 2),
        )
        results.append(res)
        if not passed and raise_on_failure:
            report = _build_report(gguf_path, shard_root, chip, target_layers, results)
            raise ShardQualityError(
                f"v2 shard quality gate FAILED on {tensor_name!r} ({category}): "
                f"cos={cos:.6f} < threshold={threshold:.6f} (rel_l2={rel_l2:.5f})",
                report=report,
            )

    with GGUFReader(gguf_path) as reader:
        # ---- 1. Verify globals (token_embd & lm_head) ----
        globals_info = chip_manifest.get("globals")
        if globals_info is not None:
            g_path = shard_root / globals_info["path"]
            g_tensors = safetensors_load_np(str(g_path))

            if "token_embd.w_i8" in g_tensors and "token_embd.weight" in reader.tensors:
                info = reader.tensors["token_embd.weight"]
                v_total = info.shape[0]
                if v_total % num_chips == 0:
                    v_loc = v_total // num_chips
                    ref_emb = reader.dequantize_rows("token_embd.weight", chip * v_loc, (chip + 1) * v_loc)
                else:
                    ref_emb = _dequantize_full_tensor(reader, "token_embd.weight")
                w_i8 = g_tensors["token_embd.w_i8"]
                sc = g_tensors["token_embd.scales"]
                rec_emb = w_i8.astype(np.float32) * sc.astype(np.float32)[:, None]
                _record_and_check(
                    "globals.token_embd",
                    "embed_int8",
                    ref_emb,
                    rec_emb,
                    min_cos_embed,
                    w_i8.nbytes + sc.nbytes,
                )

            if "lm_head.w_i8" in g_tensors and "output.weight" in reader.tensors:
                info = reader.tensors["output.weight"]
                v_total = info.shape[0]
                if v_total % num_chips == 0:
                    v_loc = v_total // num_chips
                    ref_out = reader.dequantize_rows("output.weight", chip * v_loc, (chip + 1) * v_loc).T
                else:
                    ref_out = _dequantize_full_tensor(reader, "output.weight").T
                w_i8 = g_tensors["lm_head.w_i8"]
                sc = g_tensors["lm_head.scales"]
                rec_out = np.asarray(
                    dequantize_dense_int8(jnp.asarray(w_i8), jnp.asarray(sc)), dtype=np.float32
                )
                _record_and_check(
                    "globals.lm_head",
                    "lm_head_int8",
                    ref_out,
                    rec_out,
                    min_cos_lm_head,
                    w_i8.nbytes + sc.nbytes,
                )

        # ---- 2. Verify each target layer ----
        for layer_id in target_layers:
            p = f"blk.{layer_id}."
            dims = _infer_layer_dims(reader, layer_id)
            layer_meta = chip_manifest["layers"][str(layer_id)]
            l_path = shard_root / layer_meta["path"]
            l_tensors = safetensors_load_np(str(l_path))

            hidden = dims["hidden_size"]
            inter = dims["intermediate_size"]
            e_total = dims["n_routed_experts"]
            e_local = e_total // num_chips
            e_start = chip * e_local

            # -- 2a. Dense attention INT8 tensors --
            if dims["has_attn"]:
                h_q = dims["num_q_heads"]
                h_kv = dims["num_kv_heads"]
                head_dim = dims["head_dim"]
                d_rel = dims["d_rel"]
                h_q_loc = h_q // num_chips
                h_kv_loc = h_kv // num_chips

                def _ref_col_shard(src_suffix: str, n_heads: int, n_loc: int, d_head: int) -> np.ndarray:
                    w = _dequantize_full_tensor(reader, p + src_suffix).reshape(n_heads, d_head, hidden)
                    return np.ascontiguousarray(
                        w[chip * n_loc : (chip + 1) * n_loc].reshape(n_loc * d_head, hidden).T,
                        dtype=np.float32,
                    )

                ref_map: dict[str, np.ndarray] = {}
                if (p + "attn_q.weight") in reader.tensors:
                    ref_map["q_proj"] = _ref_col_shard("attn_q.weight", h_q, h_q_loc, head_dim)
                if (p + "attn_k.weight") in reader.tensors:
                    ref_map["k_proj"] = _ref_col_shard("attn_k.weight", h_kv, h_kv_loc, head_dim)
                if (p + "attn_v.weight") in reader.tensors:
                    ref_map["v_proj"] = _ref_col_shard("attn_v.weight", h_kv, h_kv_loc, head_dim)
                if (p + "attn_gate.weight") in reader.tensors:
                    ref_map["gate_proj"] = _ref_col_shard("attn_gate.weight", h_q, h_q_loc, head_dim)
                if (p + "attn_rel.weight") in reader.tensors:
                    ref_map["rel_proj"] = _ref_col_shard("attn_rel.weight", h_q, h_q_loc, d_rel)
                if (p + "attn_output.weight") in reader.tensors:
                    w_o = _dequantize_full_tensor(reader, p + "attn_output.weight").reshape(
                        hidden, h_q, head_dim
                    )
                    ref_map["o_proj"] = np.ascontiguousarray(
                        w_o[:, chip * h_q_loc : (chip + 1) * h_q_loc, :]
                        .reshape(hidden, h_q_loc * head_dim)
                        .T,
                        dtype=np.float32,
                    )

                if "attn.qkv_mega.w_i8" in l_tensors:
                    w_i8 = l_tensors["attn.qkv_mega.w_i8"]
                    sc = l_tensors["attn.qkv_mega.scales"]
                    rec_mega = np.asarray(
                        dequantize_dense_int8(jnp.asarray(w_i8), jnp.asarray(sc)), dtype=np.float32
                    )
                    mega_layout = layer_meta.get("qkv_mega_layout", [])
                    ref_parts = [ref_map[entry["name"]] for entry in mega_layout]
                    ref_mega = np.concatenate(ref_parts, axis=1)
                    _record_and_check(
                        f"L{layer_id:02d}.attn.qkv_mega",
                        "dense_int8",
                        ref_mega,
                        rec_mega,
                        min_cos_dense_int8,
                        w_i8.nbytes + sc.nbytes,
                    )
                    for entry in mega_layout:
                        c0, c1 = int(entry["col_start"]), int(entry["col_end"])
                        sub_name = entry["name"]
                        _record_and_check(
                            f"L{layer_id:02d}.attn.{sub_name}",
                            "dense_int8",
                            ref_map[sub_name],
                            rec_mega[:, c0:c1],
                            min_cos_dense_int8,
                            w_i8[:, c0:c1].nbytes + sc[c0:c1].nbytes,
                        )

                for proj_key in ("q_proj", "k_proj", "v_proj", "gate_proj", "rel_proj", "o_proj"):
                    w_key = f"attn.{proj_key}.w_i8"
                    s_key = f"attn.{proj_key}.scales"
                    if w_key in l_tensors and proj_key in ref_map:
                        w_i8 = l_tensors[w_key]
                        sc = l_tensors[s_key]
                        rec = np.asarray(
                            dequantize_dense_int8(jnp.asarray(w_i8), jnp.asarray(sc)),
                            dtype=np.float32,
                        )
                        _record_and_check(
                            f"L{layer_id:02d}.attn.{proj_key}",
                            "dense_int8",
                            ref_map[proj_key],
                            rec,
                            min_cos_dense_int8,
                            w_i8.nbytes + sc.nbytes,
                        )

            # -- 2b. MoE 3.5-bpw gate/up & 4.5-bpw G=32 down (streamed expert-by-expert) --
            has_fused_gu = dims["has_fused_gate_up"]
            gu_name = p + "ffn_gate_up_exps.weight"
            gate_name = gu_name if has_fused_gu else (p + "ffn_gate_exps.weight")
            up_name = gu_name if has_fused_gu else (p + "ffn_up_exps.weight")
            down_name = p + "ffn_down_exps.weight"

            def _accumulate_expert_quality(
                kind: str,
                category: str,
                threshold: float,
                packed_bytes: int,
                ref_bf16_bytes: int,
            ) -> None:
                dot = 0.0
                norm_a2 = 0.0
                norm_b2 = 0.0
                diff2 = 0.0
                total_elems = 0
                for local_e in range(e_local):
                    global_e = e_start + local_e
                    if kind == "gate":
                        ref_e = (
                            _dequantize_expert_zero_copy(reader, gu_name, global_e, 0, inter)
                            if has_fused_gu
                            else _dequantize_expert_zero_copy(reader, gate_name, global_e)
                        ).T
                        rec_e = np.asarray(
                            unpack_3bit_tpu_ref(
                                jnp.asarray(l_tensors["moe.gate.lo2"][local_e]),
                                jnp.asarray(l_tensors["moe.gate.hi1"][local_e]),
                                jnp.asarray(l_tensors["moe.gate.scales"][local_e]),
                            ),
                            dtype=np.float32,
                        )
                    elif kind == "up":
                        ref_e = (
                            _dequantize_expert_zero_copy(reader, gu_name, global_e, inter, 2 * inter)
                            if has_fused_gu
                            else _dequantize_expert_zero_copy(reader, up_name, global_e)
                        ).T
                        rec_e = np.asarray(
                            unpack_3bit_tpu_ref(
                                jnp.asarray(l_tensors["moe.up.lo2"][local_e]),
                                jnp.asarray(l_tensors["moe.up.hi1"][local_e]),
                                jnp.asarray(l_tensors["moe.up.scales"][local_e]),
                            ),
                            dtype=np.float32,
                        )
                    else:  # "down"
                        ref_e = _dequantize_expert_zero_copy(reader, down_name, global_e).T
                        rec_e = np.asarray(
                            unpack_4bit_g32_tpu_ref(
                                jnp.asarray(l_tensors["moe.down.q4"][local_e]),
                                jnp.asarray(l_tensors["moe.down.scales_u32"][local_e]),
                            ),
                            dtype=np.float32,
                        )

                    a64 = ref_e.astype(np.float64).ravel()
                    b64 = rec_e.astype(np.float64).ravel()
                    d64 = a64 - b64
                    dot += float(np.dot(a64, b64))
                    norm_a2 += float(np.dot(a64, a64))
                    norm_b2 += float(np.dot(b64, b64))
                    diff2 += float(np.dot(d64, d64))
                    total_elems += a64.size

                if norm_a2 == 0.0 and norm_b2 == 0.0:
                    cos, rel_l2, rmse = 1.0, 0.0, 0.0
                elif norm_a2 == 0.0 or norm_b2 == 0.0:
                    cos, rel_l2, rmse = 0.0, 1.0, float(np.sqrt(diff2 / max(total_elems, 1)))
                else:
                    cos = float(dot / (np.sqrt(norm_a2) * np.sqrt(norm_b2)))
                    rel_l2 = float(np.sqrt(diff2) / np.sqrt(norm_a2))
                    rmse = float(np.sqrt(diff2 / max(total_elems, 1)))

                t_name = f"L{layer_id:02d}.moe.{kind}"
                passed = bool(np.isfinite(cos) and cos >= threshold)
                results.append(
                    TensorQualityResult(
                        tensor_name=t_name,
                        category=category,
                        cosine_similarity=cos,
                        rel_l2_error=rel_l2,
                        rmse=rmse,
                        threshold=threshold,
                        passed=passed,
                        packed_bytes=int(packed_bytes),
                        reference_bf16_bytes=int(ref_bf16_bytes),
                    )
                )
                if not passed and raise_on_failure:
                    report = _build_report(gguf_path, shard_root, chip, target_layers, results)
                    raise ShardQualityError(
                        f"v2 shard quality gate FAILED on {t_name!r} ({category}): "
                        f"cos={cos:.6f} < threshold={threshold:.6f} (rel_l2={rel_l2:.5f})",
                        report=report,
                    )

            gu_ref_bf16 = e_local * hidden * inter * 2
            dn_ref_bf16 = e_local * inter * hidden * 2

            _accumulate_expert_quality(
                "gate",
                "moe_3bit",
                min_cos_moe_gate_up,
                l_tensors["moe.gate.lo2"].nbytes
                + l_tensors["moe.gate.hi1"].nbytes
                + l_tensors["moe.gate.scales"].nbytes,
                gu_ref_bf16,
            )
            _accumulate_expert_quality(
                "up",
                "moe_3bit",
                min_cos_moe_gate_up,
                l_tensors["moe.up.lo2"].nbytes
                + l_tensors["moe.up.hi1"].nbytes
                + l_tensors["moe.up.scales"].nbytes,
                gu_ref_bf16,
            )
            _accumulate_expert_quality(
                "down",
                "moe_4bit_g32",
                min_cos_moe_down,
                l_tensors["moe.down.q4"].nbytes + l_tensors["moe.down.scales_u32"].nbytes,
                dn_ref_bf16,
            )

    return _build_report(gguf_path, shard_root, chip, target_layers, results)


def _build_report(
    gguf_path: str | os.PathLike[str],
    shard_root: Path,
    chip: int,
    target_layers: Sequence[int],
    results: Sequence[TensorQualityResult],
) -> V2QualityReport:
    min_by_cat: dict[str, float] = {}
    failed: list[str] = []
    for r in results:
        prev = min_by_cat.get(r.category)
        if prev is None or r.cosine_similarity < prev:
            min_by_cat[r.category] = r.cosine_similarity
        if not r.passed:
            failed.append(r.tensor_name)
    return V2QualityReport(
        gguf_path=str(gguf_path),
        shard_dir=str(shard_root),
        chip=chip,
        layers_verified=tuple(int(x) for x in target_layers),
        results=tuple(results),
        passed=len(failed) == 0,
        min_cosine_by_category=min_by_cat,
        failed_tensors=tuple(failed),
    )


# ---------------------------------------------------------------------------
# Streaming CLI
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Stream-pack an Inkling 2 Small GGUF checkpoint into v2 compressed 4-chip TPU v5p "
            "safetensors shards (3.5-bpw gate/up + 4.5-bpw G=32 down + INT8 dense/vocab)."
        )
    )
    parser.add_argument("gguf", nargs="?", help="Path to input Inkling 2 GGUF file")
    parser.add_argument("out_dir", nargs="?", help="Output directory for v2 shards + manifest.json")
    parser.add_argument("--gguf", dest="gguf_opt", default=None, help="Optional named GGUF path")
    parser.add_argument("--out-dir", dest="out_dir_opt", default=None, help="Optional named out_dir")
    parser.add_argument(
        "--num-chips",
        type=int,
        default=V5P_NUM_CHIPS,
        help=f"Number of TPU v5p chips (EP=TP, default {V5P_NUM_CHIPS})",
    )
    parser.add_argument(
        "--layers",
        default=None,
        help="Optional layer subset (e.g. '0,1,5' or '0-5'); defaults to all layers in GGUF",
    )
    parser.add_argument(
        "--no-globals",
        action="store_true",
        help="Skip packing token_embd/lm_head/global norm tensors",
    )
    parser.add_argument(
        "--fuse-qkv-mega",
        action="store_true",
        help="Pre-fuse SWA layer [W_q, W_k, W_v, W_gate] into a single INT8 attn.qkv_mega tensor",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run post-pack cosine-similarity quality gate after packing",
    )
    parser.add_argument(
        "--verify-chip",
        type=int,
        default=0,
        help="Chip shard index to verify when --verify is set (default 0)",
    )
    args = parser.parse_args(argv)

    gguf_path = args.gguf_opt or args.gguf
    out_dir = args.out_dir_opt or args.out_dir
    if not gguf_path or not out_dir:
        parser.error("Both <gguf> and <out_dir> (positional or --gguf/--out-dir) are required.")

    target_layers = _parse_layers_arg(args.layers)
    manifest = pack_gguf_to_v5p_v2_shards(
        gguf_path,
        out_dir,
        num_chips=args.num_chips,
        layers=target_layers,
        include_globals=not args.no_globals,
        fuse_qkv_mega=args.fuse_qkv_mega,
    )
    comp = manifest["compression"]
    print(
        f"[v2 Packer] Packed {len(manifest['layers_packed'])} layers across {manifest['num_chips']} chips -> "
        f"{out_dir} ({manifest['total_packed_bytes'] / 1e6:.2f} MB tensors, "
        f"saved {comp['bytes_saved_vs_v1'] / 1e6:.2f} MB / {comp['savings_pct_vs_v1']:.2f}% vs v1)"
    )

    if args.verify:
        report = verify_v2_shard_quality(
            gguf_path,
            out_dir,
            chip=args.verify_chip,
            layers=target_layers,
            raise_on_failure=True,
        )
        print(report.summary())
    return 0


__all__ = [
    "DEFAULT_MIN_COS_DENSE_INT8",
    "DEFAULT_MIN_COS_EMBED",
    "DEFAULT_MIN_COS_LM_HEAD",
    "DEFAULT_MIN_COS_MOE_DOWN",
    "DEFAULT_MIN_COS_MOE_GATE_UP",
    "GGMLType",
    "GGML_TYPE_INFO",
    "GGUFReader",
    "GGUFTensorInfo",
    "GGUFValueType",
    "ShardQualityError",
    "TensorQualityResult",
    "V2QualityReport",
    "V2_MANIFEST_FORMAT",
    "dequantize_expert_slice",
    "dequantize_tensor",
    "main",
    "pack_gguf_to_v5p_v2_shards",
    "verify_v2_shard_quality",
    "write_minimal_gguf",
]

if __name__ == "__main__":
    sys.exit(main())
