"""Pure-JAX references, quantizers, and 291K cluster planner for Lever #1 weight compression.

Implements two TPU v5p-native weight compression kernels for Inkling 2 Small on 4-chip
TPU `v5p-8` (380 GiB HBM3 total, 95 GiB/chip, 2,765 GB/s/chip, 128x128 MXU):

1. **Exact 4.50-bpw MoE Down Projection (`G=32` with packed `uint32` bf16 scales)**:
   - Replaces `moe_4bit_down`'s `G=16` (`5.00 bpw`, `(16, bn) bf16` scales) with `G=32`
     (`8` scale rows per 256-row K-tile) while maintaining exact 4096 B TPU hardware tiles.
   - Packs pairs of `bf16` column scales into `uint32` within every 256-column block:
       * `lo16` of `scales_u32[..., g, b*128 + c]` -> column `b*256 + c` (`0..127`)
       * `hi16` of `scales_u32[..., g, b*128 + c]` -> column `b*256 + 128 + c` (`128..255`)
   - For `bn = 256`: `scales_u32` tile is `(8, 128) uint32` = EXACT 4096 B hardware tile!
   - Unpacks in VMEM with pure 32-bit VPU ops (`u32 << 16`, `u32 & 0xFFFF0000` -> `f32`
     bitcast -> `bf16` -> `concatenate` along axis 1): zero interleave, zero `tpu.reshape`,
     zero half-tile padding.
   - Reclaims exact `2.848 GiB/chip` (`11.39 GiB` cluster) across 48 layers x 96 experts/chip
     and cuts MoE down HBM3 weight traffic by 10.0% (`1.111x` weight bandwidth speedup).

2. **Per-Output-Channel Symmetric INT8 Dense Linear (`W_i8: (K, N) int8`, `scales: (N,) f32`)**:
   - Compresses non-expert dense weights (`W_q, W_gate, W_o, W_k, W_v, W_r`, TP=4 `lm_head`,
     and `token_embd`) from BF16 to symmetric INT8 (`[-127, 127]` -> bit-exact in BF16!).
   - Deferred FP32 epilogue multiplies by `scales (bn,)` ONCE after K-reduction (zero
     `(K, N)` VPU dequant multiplies).
   - Cuts dense projection HBM3 traffic by nearly `2x` on decode and reclaims `+1.52 GiB/chip`
     (`+6.09 GiB` cluster) on exact TP=4 sharded dense weights (`+1.60 GiB/chip` if router
     is also quantized).

3. **291K Full-Cluster Capacity & Decode Latency Planner (`plan_v5p4_291k_capacity`)**:
   - Exact byte-for-byte HBM3 budget across 4x TPU `v5p-8` comparing baseline (`5.0 bpw`
     down + `bf16` dense) vs Lever #1 (`4.5 bpw` down + `int8` dense) across BF16, INT8,
     K8V4, and FWHT-INT4 KV modes at 291K Claude Code context (8 global + 40 O(1) SWA ring).

Exposes MaxKernel entry points for both kernels (`moe_4bit_down_g32_computation`,
`get_moe_4bit_down_g32_inputs`, `dense_int8_linear_computation`,
`get_dense_int8_linear_inputs`, plus default `computation` / `get_inputs` aliases).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from harness.roofline import roofline_report
from models.inkling2_small.spec import (
    D_REL,
    EXPERTS_PER_CHIP,
    GLOBAL_LAYER_IDS,
    HEAD_DIM,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    KV_HEADS_PER_CHIP,
    LOCAL_LAYER_IDS,
    N_ROUTED_EXPERTS,
    NUM_EXPERTS_PER_TOK,
    NUM_LAYERS,
    Q_HEADS_PER_CHIP,
    ROUTE_SCALE,
    SCONV_KERNEL_SIZE,
    V5P_HBM_GIB_PER_CHIP,
    V5P_NUM_CHIPS,
    VOCAB_SIZE,
)

# ---------------------------------------------------------------------------
# Layout & quantization constants
# ---------------------------------------------------------------------------
K_TILE = 256
G32_GROUP_SIZE = 32
G32_GROUPS_PER_TILE = K_TILE // G32_GROUP_SIZE        # 8 scale rows per 256-row K-tile
SUBLANES = 8
CHUNKS_PER_TILE = K_TILE // SUBLANES                  # 32
NIBBLES_PER_U32 = 8
BANDS_PER_TILE = CHUNKS_PER_TILE // NIBBLES_PER_U32   # 4
SCALE_PAIR_BLOCK_N = 256                              # 2 x 128 cols packed into 128 u32 lanes
INT8_QUANT_MAX = 127.0

# Paged KV cache bytes per token per KV head (K + V combined, D = 128)
KV_PAGE_SIZE = 128
KV_BYTES_PER_HEAD_TOKEN: dict[str, int] = {
    "bf16": 2 * HEAD_DIM * 2,           # 512 B (K bf16 + V bf16)
    "int8": 2 * (HEAD_DIM * 1 + 4),     # 264 B (K i8+f32 + V i8+f32)
    "k8v4": (HEAD_DIM * 1 + 4) + (HEAD_DIM // 2 + 4),  # 200 B (K i8+f32 + V i4+f32)
    "fwht_int4": 2 * (HEAD_DIM // 2 + 4),              # 136 B (FWHT K/V i4+f32)
}


# ---------------------------------------------------------------------------
# 1. Exact 4.50-bpw MoE Down Projection (G=32 with packed u32 bf16 scales)
# ---------------------------------------------------------------------------
class Packed4BitG32Weights(NamedTuple):
    """Exact 4.50-bpw TPU-native 4-bit packed weights (`G=32`) for E experts of (K, N)."""

    q4: jax.Array          # (E, K // 256, 32, N), uint32
    scales_u32: jax.Array  # (E, K // 256, 8, N // 2), uint32 (2 bf16 scales per u32)


def pack_scales_bf16_to_u32(scales_bf16: jax.Array | np.ndarray) -> jax.Array:
    """Pack `(..., 8, N)` bfloat16 scales into `(..., 8, N // 2)` uint32 (block-256 paired).

    Within every 256-column block `b` (`c in 0..127`):
      - low 16 bits  of `scales_u32[..., b * 128 + c]` hold `bf16` column `b * 256 + c`
      - high 16 bits of `scales_u32[..., b * 128 + c]` hold `bf16` column `b * 256 + 128 + c`
    """
    sc = jnp.asarray(scales_bf16, dtype=jnp.bfloat16)
    n = sc.shape[-1]
    if n % SCALE_PAIR_BLOCK_N != 0:
        raise ValueError(
            f"N={n} must be a multiple of {SCALE_PAIR_BLOCK_N} for block-256 u32 scale packing"
        )
    leading = sc.shape[:-1]
    num_b256 = n // SCALE_PAIR_BLOCK_N
    bits = jax.lax.bitcast_convert_type(sc, jnp.uint16).astype(jnp.uint32)
    bits = bits.reshape(*leading, num_b256, 2, 128)
    lo = bits[..., 0, :]
    hi = bits[..., 1, :]
    packed = lo | (hi << jnp.uint32(16))
    return packed.reshape(*leading, num_b256 * 128)


def unpack_scales_u32_to_bf16(scales_u32: jax.Array) -> jax.Array:
    """Unpack `(..., 8, N // 2)` uint32 -> `(..., 8, N)` bfloat16 via 32-bit float bitcasts.

    Uses only 32-bit `uint32 -> float32` bitcasts (`(u32 << 16)` for `lo16`,
    `(u32 & 0xFFFF0000)` for `hi16`), which is bit-for-bit lossless for every IEEE-754
    `bfloat16` bit pattern and mirrors the TPU VPU unpacking path exactly.
    """
    u32 = jnp.asarray(scales_u32, dtype=jnp.uint32)
    half_n = u32.shape[-1]
    if half_n % 128 != 0:
        raise ValueError(f"scales_u32 last dim {half_n} must be a multiple of 128")
    leading = u32.shape[:-1]
    num_b256 = half_n // 128
    u32_blk = u32.reshape(*leading, num_b256, 128)
    lo = jax.lax.bitcast_convert_type(
        u32_blk << jnp.uint32(16), jnp.float32
    ).astype(jnp.bfloat16)
    hi = jax.lax.bitcast_convert_type(
        u32_blk & jnp.uint32(0xFFFF0000), jnp.float32
    ).astype(jnp.bfloat16)
    stacked = jnp.stack([lo, hi], axis=-2)  # (..., num_b256, 2, 128)
    return stacked.reshape(*leading, num_b256 * SCALE_PAIR_BLOCK_N)


def quantize_pack_4bit_g32_tpu(weights_f32: np.ndarray) -> Packed4BitG32Weights:
    """Quantize and pack float32 weights `(..., K, N)` into exact 4.50-bpw TPU layout.

    Layout per 256-row K-tile (`K % 256 == 0`, `N % 256 == 0`):
      - `q4`        : `(..., K // 256, 32, N)` uint32 (4 bands x 8 sublanes; 8 nibbles/u32)
      - `scales_u32`: `(..., K // 256, 8, N // 2)` uint32 (`G=32`, 2 bf16 scales per u32)
    """
    w = np.asarray(weights_f32, dtype=np.float32)
    leading = w.shape[:-2]
    k, n = w.shape[-2], w.shape[-1]
    if k % K_TILE != 0:
        raise ValueError(f"K={k} must be a multiple of {K_TILE}")
    if n % SCALE_PAIR_BLOCK_N != 0:
        raise ValueError(f"N={n} must be a multiple of {SCALE_PAIR_BLOCK_N}")

    num_kp = k // K_TILE
    # (..., num_kp, 8 groups, 32 rows, N)
    w_grp = w.reshape(*leading, num_kp, G32_GROUPS_PER_TILE, G32_GROUP_SIZE, n)
    amax = np.max(np.abs(w_grp), axis=-2)
    scales_f32 = np.where(amax > 0.0, amax / 7.0, 1.0).astype(np.float32)
    scales_bf16 = jnp.asarray(scales_f32, dtype=jnp.bfloat16)
    scales_eff = np.asarray(scales_bf16, dtype=np.float32)

    q_signed = np.clip(
        np.round(w_grp / np.maximum(scales_eff[..., None, :], 1e-8)), -8, 7
    ).astype(np.int32)
    q_unsigned = (q_signed + 8).astype(np.uint32)  # [0, 15]

    # (..., num_kp, 4 bands, 8 nibbles, 8 sublanes, N)
    q_bands = q_unsigned.reshape(
        *leading, num_kp, BANDS_PER_TILE, NIBBLES_PER_U32, SUBLANES, n
    )
    q4 = np.zeros((*leading, num_kp, BANDS_PER_TILE, SUBLANES, n), dtype=np.uint32)
    for j in range(NIBBLES_PER_U32):
        q4 |= q_bands[..., j, :, :] << np.uint32(4 * j)

    scales_u32 = pack_scales_bf16_to_u32(
        scales_bf16.reshape(*leading, num_kp, G32_GROUPS_PER_TILE, n)
    )
    return Packed4BitG32Weights(
        q4=jnp.asarray(q4.reshape(*leading, num_kp, 32, n), dtype=jnp.uint32),
        scales_u32=scales_u32,
    )


def unpack_4bit_g32_tpu_ref(q4: jax.Array, scales_u32: jax.Array) -> jax.Array:
    """Pure-JAX unpack for one expert: `(num_kp, 32, N) u32` + `(num_kp, 8, N//2) u32` -> `(K, N) bf16`."""
    num_kp, _, n = q4.shape
    scales_bf16 = unpack_scales_u32_to_bf16(scales_u32)  # (num_kp, 8, N) bf16
    q4_bands = q4.reshape(num_kp, BANDS_PER_TILE, SUBLANES, n)
    shifts = (jnp.arange(NIBBLES_PER_U32, dtype=jnp.uint32) * 4)[None, None, :, None, None]
    # (num_kp, 4 bands, 8 nibbles, 8 sublanes, N) -> (num_kp, 8 groups, 32 rows, N)
    q_u = (q4_bands[:, :, None, :, :] >> shifts) & jnp.uint32(0xF)
    q_s = (
        (q_u.astype(jnp.int32) - jnp.int32(8))
        .reshape(num_kp, G32_GROUPS_PER_TILE, G32_GROUP_SIZE, n)
        .astype(jnp.bfloat16)
    )
    w = q_s * scales_bf16[:, :, None, :]
    return w.reshape(num_kp * K_TILE, n)


def moe_4bit_down_g32_ref(
    x: jax.Array,                             # (num_slots, M, K) bfloat16
    down_q4: jax.Array,                       # (E, K // 256, 32, N) uint32
    down_scales_u32: jax.Array,               # (E, K // 256, 8, N // 2) uint32
    expert_ids: jax.Array,                    # (num_slots,) int32
    router_weights: jax.Array | None = None,  # (num_slots, M) float32/bfloat16
) -> jax.Array:
    """Pure-JAX reference for exact 4.50-bpw MoE Down Projection + optional router scale."""
    num_slots = x.shape[0]
    outputs = []
    for s in range(num_slots):
        eid = expert_ids[s]
        w_down = unpack_4bit_g32_tpu_ref(down_q4[eid], down_scales_u32[eid])
        out = jnp.dot(x[s], w_down, preferred_element_type=jnp.float32)
        if router_weights is not None:
            out = out * router_weights[s].astype(jnp.float32)[:, None]
        outputs.append(out.astype(jnp.bfloat16))
    return jnp.stack(outputs, axis=0)


# ---------------------------------------------------------------------------
# 2. Per-Output-Channel Symmetric INT8 Dense Linear
# ---------------------------------------------------------------------------
class QuantizedDenseInt8(NamedTuple):
    """Symmetric per-output-channel INT8 dense weight matrix `(K, N)` + FP32 scales `(N,)`."""

    w_i8: jax.Array    # (K, N) int8
    scales: jax.Array  # (N,) float32


def quantize_dense_int8(weights_f32: np.ndarray | jax.Array) -> QuantizedDenseInt8:
    """Quantize dense weight matrix `(K, N)` to per-output-channel symmetric INT8.

    For each output column `j`:
      `scale[j] = max_k(|W[k, j]|) / 127.0` (clamped to `1.0` for all-zero columns),
      `w_i8[k, j] = clip(round(W[k, j] / scale[j]), -127, 127)`.
    Every integer in `[-127, 127]` converts bit-exactly to `bfloat16` (7-bit mantissa).
    """
    w = np.asarray(weights_f32, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix (K, N), got shape {w.shape}")
    amax = np.max(np.abs(w), axis=0)
    raw_scale = amax / INT8_QUANT_MAX
    scales = np.where(raw_scale > 0.0, raw_scale, 1.0).astype(np.float32)
    q = np.clip(np.round(w / scales[None, :]), -INT8_QUANT_MAX, INT8_QUANT_MAX).astype(np.int8)
    return QuantizedDenseInt8(
        w_i8=jnp.asarray(q, dtype=jnp.int8),
        scales=jnp.asarray(scales, dtype=jnp.float32),
    )


def dequantize_dense_int8(w_i8: jax.Array, scales: jax.Array) -> jax.Array:
    """Dequantize per-output-channel INT8 dense weights back to FP32 `(K, N)`."""
    return w_i8.astype(jnp.float32) * scales.astype(jnp.float32)[None, :]


def dense_int8_linear_ref(
    x: jax.Array,           # (M, K) bfloat16
    w_i8: jax.Array,        # (K, N) int8
    scales: jax.Array,      # (N,) float32
    *,
    out_dtype: jnp.dtype = jnp.bfloat16,
) -> jax.Array:
    """Pure-JAX reference for per-output-channel INT8 dense linear with deferred FP32 scaling."""
    x_bf16 = x.astype(jnp.bfloat16)
    w_bf16 = w_i8.astype(jnp.bfloat16)
    acc = jnp.dot(x_bf16, w_bf16, preferred_element_type=jnp.float32)
    scaled = acc * scales.astype(jnp.float32)[None, :]
    return scaled.astype(out_dtype)


# ---------------------------------------------------------------------------
# Standard MaxKernel entry points for both kernels
# ---------------------------------------------------------------------------
moe_4bit_down_g32_computation = moe_4bit_down_g32_ref
dense_int8_linear_computation = dense_int8_linear_ref

# Default module-level MaxKernel aliases (MoE 4.5-bpw Down)
computation = moe_4bit_down_g32_ref


def get_moe_4bit_down_g32_inputs(
    num_slots: int = NUM_EXPERTS_PER_TOK,
    m: int = 16,
    k: int = INTERMEDIATE_SIZE,
    n: int = HIDDEN_SIZE,
    num_experts: int = EXPERTS_PER_CHIP,
):
    """Generate realistic TPU v5p per-chip Inkling 2 Small inputs for 4.50-bpw MoE Down."""
    rng = np.random.default_rng(1)
    down = quantize_pack_4bit_g32_tpu(rng.normal(0, 0.04, size=(num_experts, k, n)))
    x = jnp.asarray(rng.normal(0, 0.5, size=(num_slots, m, k)), dtype=jnp.bfloat16)
    expert_ids = jnp.asarray(rng.integers(0, num_experts, size=(num_slots,)), dtype=jnp.int32)
    raw_w = rng.uniform(0.05, 0.25, size=(num_slots, m)).astype(np.float32)
    router_weights = jnp.asarray(raw_w * ROUTE_SCALE, dtype=jnp.float32)
    return x, down.q4, down.scales_u32, expert_ids, router_weights


def get_dense_int8_linear_inputs(
    m: int = 16,
    k: int = HIDDEN_SIZE,
    n: int = Q_HEADS_PER_CHIP * HEAD_DIM,
):
    """Generate realistic TPU v5p TP=4 Inkling 2 Small inputs for INT8 Dense Linear."""
    rng = np.random.default_rng(2)
    q_w = quantize_dense_int8(rng.normal(0, 0.02, size=(k, n)))
    x = jnp.asarray(rng.normal(0, 0.5, size=(m, k)), dtype=jnp.bfloat16)
    return x, q_w.w_i8, q_w.scales


get_inputs = get_moe_4bit_down_g32_inputs


# ---------------------------------------------------------------------------
# 3. 291K Full-Cluster Capacity & Decode Latency Planner (4x TPU v5p-8)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class V5P4WeightBreakdown:
    """Exact per-chip & 4-chip HBM3 breakdown for Inkling 2 Small on TPU v5p-8."""

    label: str
    down_bpw: float
    dense_precision: str
    moe_gate_up_gib_per_chip: float
    moe_down_gib_per_chip: float
    dense_attn_gib_per_chip: float
    vocab_lm_head_gib_per_chip: float
    vocab_embed_gib_per_chip: float
    router_gib_per_chip: float
    norms_misc_gib_per_chip: float
    runtime_reserve_gib_per_chip: float
    total_used_gib_per_chip: float
    free_kv_gib_per_chip: float
    free_kv_gib_cluster: float


@dataclass(frozen=True)
class KVModeCapacity:
    """291K concurrent session capacity on 4x TPU v5p-8 for one KV cache format."""

    mode: str
    bytes_per_head_tok: int
    session_gib_per_chip: float
    session_gib_cluster: float
    baseline_sessions: int
    compressed_sessions: int
    delta_sessions: int


@dataclass(frozen=True)
class V5P4DecodeFloorDelta:
    """Per-layer and 48-layer decode HBM3 roofline floor savings on TPU v5p."""

    batch_size: int
    active_experts_per_chip: float
    moe_down_baseline_us: float
    moe_down_compressed_us: float
    moe_down_speedup: float
    dense_attn_baseline_us: float
    dense_attn_compressed_us: float
    dense_attn_speedup: float
    lm_head_baseline_us: float
    lm_head_compressed_us: float
    lm_head_speedup: float
    layer_saved_us: float
    total_48l_saved_ms: float


@dataclass(frozen=True)
class V5P4Capacity291KPlan:
    """Full 4-chip TPU v5p-8 HBM3 capacity & decode latency comparison for Lever #1."""

    ctx_len: int
    global_pages: int
    swa_ring_pages: int
    baseline: V5P4WeightBreakdown
    compressed: V5P4WeightBreakdown
    down_saved_gib_per_chip: float
    dense_saved_gib_per_chip: float
    total_saved_gib_per_chip: float
    total_saved_gib_cluster: float
    kv_modes: tuple[KVModeCapacity, ...]
    decode_b1: V5P4DecodeFloorDelta
    decode_b16: V5P4DecodeFloorDelta

    def summary(self) -> str:
        lines = [
            f"=== 4x TPU v5p-8 (380 GiB HBM3) Lever #1 Capacity Plan @ {self.ctx_len:,} Context ===",
            f"  Layout: 8 global layers ({self.global_pages} pages = {self.global_pages * KV_PAGE_SIZE:,} tok) "
            f"+ 40 SWA layers (O(1) ring = {self.swa_ring_pages} pages = {self.swa_ring_pages * KV_PAGE_SIZE:,} tok)",
            "  Per-chip HBM3 Breakdown (GiB/chip):",
            f"    MoE Gate+Up (3.50 bpw):     {self.baseline.moe_gate_up_gib_per_chip:6.3f} -> {self.compressed.moe_gate_up_gib_per_chip:6.3f}",
            f"    MoE Down (5.00 -> 4.50):    {self.baseline.moe_down_gib_per_chip:6.3f} -> {self.compressed.moe_down_gib_per_chip:6.3f}  (saves +{self.down_saved_gib_per_chip:.3f} GiB/chip = +{self.down_saved_gib_per_chip * V5P_NUM_CHIPS:.2f} GiB cluster)",
            f"    Dense Attn (BF16 -> INT8):  {self.baseline.dense_attn_gib_per_chip:6.3f} -> {self.compressed.dense_attn_gib_per_chip:6.3f}",
            f"    LM Head + Embed (TP=4):     {self.baseline.vocab_lm_head_gib_per_chip + self.baseline.vocab_embed_gib_per_chip:6.3f} -> {self.compressed.vocab_lm_head_gib_per_chip + self.compressed.vocab_embed_gib_per_chip:6.3f}",
            f"    Router + Norms/Misc:        {self.baseline.router_gib_per_chip + self.baseline.norms_misc_gib_per_chip:6.3f} -> {self.compressed.router_gib_per_chip + self.compressed.norms_misc_gib_per_chip:6.3f}",
            f"    Runtime/Act Reserve:        {self.baseline.runtime_reserve_gib_per_chip:6.3f} -> {self.compressed.runtime_reserve_gib_per_chip:6.3f}",
            f"    TOTAL USED:                 {self.baseline.total_used_gib_per_chip:6.3f} -> {self.compressed.total_used_gib_per_chip:6.3f}  (saves +{self.total_saved_gib_per_chip:.3f} GiB/chip = +{self.total_saved_gib_cluster:.2f} GiB cluster)",
            f"    FREE KV HBM3:               {self.baseline.free_kv_gib_per_chip:6.3f} -> {self.compressed.free_kv_gib_per_chip:6.3f} GiB/chip ({self.baseline.free_kv_gib_cluster:.1f} -> {self.compressed.free_kv_gib_cluster:.1f} GiB cluster)",
            "",
            f"  Max Concurrent {self.ctx_len:,}-Token Claude Code Sessions (4-chip v5p-8):",
        ]
        for km in self.kv_modes:
            lines.append(
                f"    {km.mode:<10s} ({km.bytes_per_head_tok:3d} B/h-tok, {km.session_gib_per_chip:.3f} GiB/chip/sess): "
                f"{km.baseline_sessions:2d} -> {km.compressed_sessions:2d} sessions (+{km.delta_sessions})"
            )
        lines.append("")
        lines.append("  Decode Roofline Floor Savings (1x TPU v5p, 2,765 GB/s HBM3):")
        for dec in (self.decode_b1, self.decode_b16):
            lines.append(
                f"    B={dec.batch_size:<2d} ({dec.active_experts_per_chip:4.1f} active exp/chip): "
                f"MoE Down {dec.moe_down_baseline_us:6.2f} -> {dec.moe_down_compressed_us:6.2f} us ({dec.moe_down_speedup:.3f}x) | "
                f"Dense Attn {dec.dense_attn_baseline_us:5.2f} -> {dec.dense_attn_compressed_us:5.2f} us ({dec.dense_attn_speedup:.3f}x) | "
                f"LM Head {dec.lm_head_baseline_us:6.2f} -> {dec.lm_head_compressed_us:6.2f} us ({dec.lm_head_speedup:.3f}x) | "
                f"48L saved = {dec.total_48l_saved_ms:.2f} ms/step"
            )
        return "\n".join(lines)


def _compute_weight_breakdown(
    *,
    label: str,
    gate_up_bpw: float,
    down_bpw: float,
    dense_int8: bool,
    quantize_router: bool,
    quantize_embed: bool,
    replicated_vocab: bool,
    runtime_reserve_gib_per_chip: float,
) -> V5P4WeightBreakdown:
    gib = float(1024**3)
    d = HIDDEN_SIZE
    inter = INTERMEDIATE_SIZE
    hq = Q_HEADS_PER_CHIP
    hkv = KV_HEADS_PER_CHIP
    hd = HEAD_DIM
    w_sc = SCONV_KERNEL_SIZE
    n_local = len(LOCAL_LAYER_IDS)
    n_global = len(GLOBAL_LAYER_IDS)

    # MoE routed experts (96 local experts/chip x 48 layers)
    n_exp_total_chip = EXPERTS_PER_CHIP * NUM_LAYERS
    gate_up_bytes = int(n_exp_total_chip * (2 * d * inter) * gate_up_bpw / 8.0)
    down_bytes = int(n_exp_total_chip * (inter * d) * down_bpw / 8.0)

    # Per-layer TP=4 dense attention linear matrices: W_q, W_gate, W_o, W_k, W_v, W_r
    attn_dense_params_layer = (
        d * (hq * hd)       # W_q:    4608 x 1536
        + d * (hq * hd)     # W_gate: 4608 x 1536
        + (hq * hd) * d     # W_o:    1536 x 4608
        + d * (hkv * hd)    # W_k:    4608 x 256
        + d * (hkv * hd)    # W_v:    4608 x 256
        + d * (hq * D_REL)  # W_r:    4608 x 192
    )
    attn_dense_out_cols_layer = (hq * hd) + (hq * hd) + d + (hkv * hd) + (hkv * hd) + (hq * D_REL)
    if dense_int8:
        dense_attn_bytes = NUM_LAYERS * (attn_dense_params_layer * 1 + attn_dense_out_cols_layer * 4)
    else:
        dense_attn_bytes = NUM_LAYERS * attn_dense_params_layer * 2

    # Vocab-parallel TP=4 (or replicated) LM head + token embeddings
    v_chip = VOCAB_SIZE if replicated_vocab else (VOCAB_SIZE // V5P_NUM_CHIPS)
    lm_head_params = d * v_chip
    embed_params = v_chip * d
    if dense_int8:
        lm_head_bytes = lm_head_params * 1 + v_chip * 4
    else:
        lm_head_bytes = lm_head_params * 2
    if dense_int8 and quantize_embed:
        embed_bytes = embed_params * 1 + v_chip * 4
    else:
        embed_bytes = embed_params * 2

    # MoE router (replicated across EP=4; kept BF16 by default for routing precision)
    router_params = NUM_LAYERS * d * N_ROUTED_EXPERTS
    if dense_int8 and quantize_router:
        router_bytes = router_params * 1 + NUM_LAYERS * N_ROUTED_EXPERTS * 4
    else:
        router_bytes = router_params * 2

    # Small non-quantizable tensors across 48 layers:
    # w_sink, global w_dk/w_dv, attn_res_q, attn_norm_w, mlp_res_q, mlp_norm_w,
    # wk/wv sconv, q/r scale, rel_proj_rev_pad (16x1152), attn/mlp sconv_w, router_bias, globals
    small_bytes = (
        NUM_LAYERS * d * hq * 2                                    # w_sink
        + n_global * 2 * d * (hkv * w_sc) * 2                      # w_dk, w_dv
        + (n_local + 3 * n_global) * d * (4 + 2)                   # attn_res_q (f32) + attn_norm_w (bf16)
        + NUM_LAYERS * d * (4 + 2)                                 # mlp_res_q (f32) + mlp_norm_w (bf16)
        + NUM_LAYERS * 2 * w_sc * hkv * hd * 2                     # wk_sconv, wv_sconv
        + NUM_LAYERS * hq * (hd + D_REL) * 2                       # q_scale, r_scale
        + NUM_LAYERS * D_REL * 1152 * 2                            # rel_proj_rev_pad
        + NUM_LAYERS * 2 * w_sc * d * 2                            # attn_sconv_w, mlp_sconv_w
        + NUM_LAYERS * N_ROUTED_EXPERTS * 4                        # router_bias
        + 3 * d * 4                                                # global norms + output_res_query
    )

    gate_up_gib = gate_up_bytes / gib
    down_gib = down_bytes / gib
    dense_attn_gib = dense_attn_bytes / gib
    lm_head_gib = lm_head_bytes / gib
    embed_gib = embed_bytes / gib
    router_gib = router_bytes / gib
    norms_misc_gib = small_bytes / gib

    used_gib = (
        gate_up_gib
        + down_gib
        + dense_attn_gib
        + lm_head_gib
        + embed_gib
        + router_gib
        + norms_misc_gib
        + runtime_reserve_gib_per_chip
    )
    free_gib = V5P_HBM_GIB_PER_CHIP - used_gib

    return V5P4WeightBreakdown(
        label=label,
        down_bpw=down_bpw,
        dense_precision="int8" if dense_int8 else "bf16",
        moe_gate_up_gib_per_chip=gate_up_gib,
        moe_down_gib_per_chip=down_gib,
        dense_attn_gib_per_chip=dense_attn_gib,
        vocab_lm_head_gib_per_chip=lm_head_gib,
        vocab_embed_gib_per_chip=embed_gib,
        router_gib_per_chip=router_gib,
        norms_misc_gib_per_chip=norms_misc_gib,
        runtime_reserve_gib_per_chip=runtime_reserve_gib_per_chip,
        total_used_gib_per_chip=used_gib,
        free_kv_gib_per_chip=free_gib,
        free_kv_gib_cluster=free_gib * V5P_NUM_CHIPS,
    )


def _compute_decode_floor_delta(
    batch_size: int,
    *,
    replicated_vocab: bool = False,
) -> V5P4DecodeFloorDelta:
    d = HIDDEN_SIZE
    inter = INTERMEDIATE_SIZE
    hq = Q_HEADS_PER_CHIP
    hkv = KV_HEADS_PER_CHIP
    hd = HEAD_DIM

    # Expected distinct active local experts per chip (coupon collector)
    p_not = (N_ROUTED_EXPERTS - NUM_EXPERTS_PER_TOK) / float(N_ROUTED_EXPERTS)
    active_exp = float(EXPERTS_PER_CHIP * (1.0 - p_not**batch_size))
    slot_m = max(16, ((batch_size + 15) // 16) * 16)

    # MoE down: 5.00 bpw vs 4.50 bpw
    dn_flops = int(active_exp * 2 * slot_m * inter * d)
    dn_act_bytes = (slot_m * inter + slot_m * d) * 2 + slot_m * 4
    dn_base_bytes = int(active_exp * (int(inter * d * 5.0 / 8.0) + dn_act_bytes))
    dn_comp_bytes = int(active_exp * (int(inter * d * 4.5 / 8.0) + dn_act_bytes))
    r_dn_base = roofline_report(dn_flops, dn_base_bytes, target="v5p")
    r_dn_comp = roofline_report(dn_flops, dn_comp_bytes, target="v5p")

    # Dense attention projections per layer (W_q, W_gate, W_o, W_k, W_v, W_r)
    attn_cols = 2 * hq * hd + hq * hd + 2 * hkv * hd + hq * D_REL
    attn_params = d * attn_cols
    attn_out_cols = 2 * hq * hd + d + 2 * hkv * hd + hq * D_REL
    attn_act_bytes = batch_size * (d * 3 + attn_cols) * 2
    attn_flops = 2 * batch_size * attn_params
    r_attn_base = roofline_report(attn_flops, attn_params * 2 + attn_act_bytes, target="v5p")
    r_attn_comp = roofline_report(
        attn_flops, attn_params * 1 + attn_out_cols * 4 + attn_act_bytes, target="v5p"
    )

    # LM head (1x per decode step, TP=4 vocab-parallel or replicated)
    v_chip = VOCAB_SIZE if replicated_vocab else (VOCAB_SIZE // V5P_NUM_CHIPS)
    lm_flops = 2 * batch_size * d * v_chip
    lm_act_bytes = batch_size * (d * 2 + v_chip * 4)
    r_lm_base = roofline_report(lm_flops, d * v_chip * 2 + lm_act_bytes, target="v5p")
    r_lm_comp = roofline_report(lm_flops, d * v_chip * 1 + v_chip * 4 + lm_act_bytes, target="v5p")

    layer_saved_us = (r_dn_base.floor_us - r_dn_comp.floor_us) + (
        r_attn_base.floor_us - r_attn_comp.floor_us
    )
    total_48l_saved_ms = (
        NUM_LAYERS * layer_saved_us + (r_lm_base.floor_us - r_lm_comp.floor_us)
    ) / 1000.0

    return V5P4DecodeFloorDelta(
        batch_size=batch_size,
        active_experts_per_chip=active_exp,
        moe_down_baseline_us=r_dn_base.floor_us,
        moe_down_compressed_us=r_dn_comp.floor_us,
        moe_down_speedup=r_dn_base.floor_us / r_dn_comp.floor_us,
        dense_attn_baseline_us=r_attn_base.floor_us,
        dense_attn_compressed_us=r_attn_comp.floor_us,
        dense_attn_speedup=r_attn_base.floor_us / r_attn_comp.floor_us,
        lm_head_baseline_us=r_lm_base.floor_us,
        lm_head_compressed_us=r_lm_comp.floor_us,
        lm_head_speedup=r_lm_base.floor_us / r_lm_comp.floor_us,
        layer_saved_us=layer_saved_us,
        total_48l_saved_ms=total_48l_saved_ms,
    )


def plan_v5p4_291k_capacity(
    *,
    ctx_len: int = 291_000,
    swa_ring_pages: int = 32,
    runtime_reserve_gib_per_chip: float = 0.776,
    quantize_router: bool = False,
    quantize_embed: bool = True,
    replicated_vocab: bool = False,
) -> V5P4Capacity291KPlan:
    """Compute exact 4x TPU v5p-8 HBM3 capacity & decode floor savings for Lever #1.

    Compares:
      - Baseline: `3.50 bpw` gate+up, `5.00 bpw` (`G=16`) down, `BF16` dense weights
        (matching `spec.plan_v5p4_memory(gate_up_bpw=3.5, down_bpw=5.0, non_expert_gib_per_chip=4.0)`
        -> `22.66 GiB/chip` = `90.6 GiB` cluster free KV HBM3).
      - Lever #1: `3.50 bpw` gate+up, `4.50 bpw` (`G=32` packed u32) down, `INT8` dense weights.

    Accounts for 8 global attention layers (`ceil(ctx_len / 128)` pages) plus 40 O(1) SWA
    ring-buffer local layers (`swa_ring_pages` pages; 32 pages = 4,096 tok supports both
    decode and 2K chunked prefill) across BF16, INT8, K8V4, and FWHT-INT4 KV cache modes.
    """
    baseline = _compute_weight_breakdown(
        label="baseline (5.0b down + bf16 dense)",
        gate_up_bpw=3.5,
        down_bpw=5.0,
        dense_int8=False,
        quantize_router=False,
        quantize_embed=False,
        replicated_vocab=replicated_vocab,
        runtime_reserve_gib_per_chip=runtime_reserve_gib_per_chip,
    )
    compressed = _compute_weight_breakdown(
        label="lever1 (4.5b down + int8 dense)",
        gate_up_bpw=3.5,
        down_bpw=4.5,
        dense_int8=True,
        quantize_router=quantize_router,
        quantize_embed=quantize_embed,
        replicated_vocab=replicated_vocab,
        runtime_reserve_gib_per_chip=runtime_reserve_gib_per_chip,
    )

    down_saved = baseline.moe_down_gib_per_chip - compressed.moe_down_gib_per_chip
    total_saved = compressed.free_kv_gib_per_chip - baseline.free_kv_gib_per_chip
    dense_saved = total_saved - down_saved

    # Exact paged KV footprint per session on 1 chip (TP=4: 2 KV heads/chip)
    global_pages = math.ceil(ctx_len / KV_PAGE_SIZE)
    global_tokens = global_pages * KV_PAGE_SIZE
    swa_tokens = swa_ring_pages * KV_PAGE_SIZE
    head_tokens_per_session_chip = (
        len(GLOBAL_LAYER_IDS) * KV_HEADS_PER_CHIP * global_tokens
        + len(LOCAL_LAYER_IDS) * KV_HEADS_PER_CHIP * swa_tokens
    )

    gib = float(1024**3)
    kv_modes = []
    for mode, b_per_ht in KV_BYTES_PER_HEAD_TOKEN.items():
        sess_gib_chip = (head_tokens_per_session_chip * b_per_ht) / gib
        base_sess = int(baseline.free_kv_gib_per_chip // sess_gib_chip)
        comp_sess = int(compressed.free_kv_gib_per_chip // sess_gib_chip)
        kv_modes.append(
            KVModeCapacity(
                mode=mode,
                bytes_per_head_tok=b_per_ht,
                session_gib_per_chip=sess_gib_chip,
                session_gib_cluster=sess_gib_chip * V5P_NUM_CHIPS,
                baseline_sessions=base_sess,
                compressed_sessions=comp_sess,
                delta_sessions=comp_sess - base_sess,
            )
        )

    return V5P4Capacity291KPlan(
        ctx_len=ctx_len,
        global_pages=global_pages,
        swa_ring_pages=swa_ring_pages,
        baseline=baseline,
        compressed=compressed,
        down_saved_gib_per_chip=down_saved,
        dense_saved_gib_per_chip=dense_saved,
        total_saved_gib_per_chip=total_saved,
        total_saved_gib_cluster=total_saved * V5P_NUM_CHIPS,
        kv_modes=tuple(kv_modes),
        decode_b1=_compute_decode_floor_delta(1, replicated_vocab=replicated_vocab),
        decode_b16=_compute_decode_floor_delta(16, replicated_vocab=replicated_vocab),
    )
