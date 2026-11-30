"""Full 48-Layer Inkling 2 Small Compressed v2 Model for 4-Chip TPU `v5p-8` (TP=4 / EP=4).

Wires the complete Inkling 2 Small architecture (`thinkingmachines/Inkling-2-Small`,
`D=4608, I=2304, 48 layers = 40 SWA + 8 global [5,11,17,23,29,35,41,47], 6 layers/AttnRes
block, 384 routed experts top-8, route_scale=8.0, vocab=201024 -> 50256/chip at TP=4,
final_logit_softcapping=30.0`) onto the compressed v2 Pallas TPU `v5p` stack:

  - **Block Attention Residuals (`block_attn_res_pallas`)**:
      Single-pass VMEM AttnRes #1 (1 query local / 3 queries global), AttnRes #2 (MLP),
      exact 6-layer block commits (`layer_idx % 6 == 0` commits `last` onto `stack`
      between attention and MLP), and final `output_res_query` + `output_norm` over all
      8 completed blocks + final `last`.
  - **Fused INT8 Attention Mega-GEMM (`qkv_mega_int8_pallas`) + INT8 Dense (`dense_int8_linear_pallas`)**:
      Fuses 6->1 projections on 40 local layers (`4608 -> 3840`) and 4->1 + 2->1 + 2->1 on
      8 global layers (`4608 -> 3328`, `4608 -> 384` x2) -> **240 fewer kernel launches/step**,
      reading `x_q` ONCE per layer (`temp = 0 B`), plus INT8 `O-proj` (`1536 -> 4608`) and
      vocab-sharded INT8 `lm_head` (`4608 -> 50256` padded to `50304`, FP32 softcap `30.0`).
  - **Fused Attention Prologue (`attn_prologue_aligned_pallas` / `attn_prologue_decode_pallas`)**:
      K/V short conv (`W=4`, static local / dynamic global) + K/Q/R L2-clip + gamma-free V
      RMSNorm + global log-scaling `tau` (`n_floor=128000, alpha=0.1`).
  - **291K Paged KV Paths**:
      * Local layers (40/48): `scatter_swa_ring_kv_int8` + `rel_paged_near_ring_decode_int8_pallas`
        (strictly O(1) 9-page SWA ring -> `24.33 MB/chip` across 40 layers even at 291K+!).
      * Global layers (8/48): configurable `global_kv_mode` in:
          - `"int8_splitk"`: `global_splitk_paged_decode_int8_pallas` (SMEM-safe 291K-512K)
          - `"adaptive_fwht_int4"`: `adaptive_near_int8_far_fwht_int4_decode_pallas` (3.765x far KV)
          - `"adaptive_k8v4"`: `adaptive_near_int8_far_k8v4_decode_pallas` (zero K recall loss)
  - **Compressed MoE (`moe_3bit_gate_up_situ_pallas` + `moe_4bit_down_g32_pallas`)**:
      3.50-bpw 3-bit Gate+Up+SiTU + 4.50-bpw G=32 packed-u32 4-bit Down+RouterScale (`temp=0 B`).
  - **Static Hidden Short Conv (`layer_sconv_decode_pallas`, `temp = 0 B`)**:
      `attn_sconv` and `mlp_sconv` with fused residual add.
  - **DSpark Target Hidden-State Taps (`return_taps=True`)**:
      Captures `target_layer_ids = (5, 11, 17, 23, 29, 35, 41, 48)` (the 7 internal
      block-end `last` states + final-norm output -> `(B, 8, D)` bf16) ready for
      `dspark.mix_rmsnorm`.
  - **4-Chip TPU `v5p-8` TP=4/EP=4 Collective Hooks & `shard_map` Builder**:
      `collective_psum_fn`, `collective_all_gather_fn`, and `make_v5p4_sharded_decode_step`.
  - **48-Layer 291K Roofline (`full_model_291k_v5p8_roofline`)**:
      Full v1 vs v2 compressed latency, tok/s, launch reduction, and HBM3 session capacity
      comparison at `B = 1, 4, 16, 32` @ `ctx = 291,000` on 4x TPU `v5p-8`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, PartitionSpec as P

from harness.roofline import RooflineResult, roofline_report
from models.inkling2_small.decoder_layer import (
    _rms_norm,
    expected_active_experts_per_chip,
    inkling2_moe_route,
    pack_local_moe_slots,
)
from models.inkling2_small.dspark import (
    DSPARK_FINAL_LOGIT_SOFTCAPPING,
    DSPARK_TARGET_LAYER_IDS,
)
from models.inkling2_small.kernels.attn_prologue import attn_prologue_decode_pallas
from models.inkling2_small.kernels.block_attn_res import block_attn_res_pallas
from models.inkling2_small.kernels.compressed_weights import (
    dense_int8_linear_pallas,
    moe_4bit_down_g32_pallas,
)
from models.inkling2_small.kernels.fused_qkv_mega_gemm import (
    AlignedPrologueWeights,
    GLOBAL_KV_DYN_PADDED_COLS,
    GLOBAL_Q_MEGA_PADDED_COLS,
    LOCAL_QKV_MEGA_PADDED_COLS,
    MEGA_COL_ALIGN,
    PackedMegaQKVInt8,
    align_cols_up,
    attn_prologue_aligned_pallas,
    global_kv_dyn_mega_layout,
    global_q_mega_layout,
    local_qkv_mega_layout,
    pack_dense_int8_padded,
    pack_global_kv_dyn_mega_int8,
    pack_qkv_mega_int8,
    prepare_aligned_prologue_weights,
    qkv_mega_int8_pallas,
    qkv_mega_int8_ref,
    split_global_kv_dyn_mega,
    split_global_q_mega,
    split_local_qkv_mega,
)
from models.inkling2_small.kernels.kv_fwht_int4_attention import (
    adaptive_near_int8_far_fwht_int4_decode_pallas,
    adaptive_near_int8_far_k8v4_decode_pallas,
)
from models.inkling2_small.kernels.layer_sconv import layer_sconv_decode_pallas
from models.inkling2_small.kernels.moe_3bit_gate_up_situ import (
    moe_3bit_gate_up_situ_pallas,
)
from models.inkling2_small.kernels.splitk_int8_attention import (
    RING_PAGES,
    global_splitk_paged_decode_int8_pallas,
    rel_paged_near_ring_decode_int8_pallas,
    scatter_swa_ring_kv_int8,
)
from models.inkling2_small.ref.attn_prologue import attn_prologue_decode_ref
from models.inkling2_small.ref.block_attn_res import block_attn_res_ref
from models.inkling2_small.ref.compressed_weights import (
    G32_GROUPS_PER_TILE,
    K_TILE as DOWN_K_TILE,
    KV_BYTES_PER_HEAD_TOKEN,
    Packed4BitG32Weights,
    QuantizedDenseInt8,
    dense_int8_linear_ref,
    moe_4bit_down_g32_ref,
    plan_v5p4_291k_capacity,
    quantize_dense_int8,
    quantize_pack_4bit_g32_tpu,
)
from models.inkling2_small.ref.kv_fwht_int4_attention import (
    INT4_PACKED_ROWS,
    adaptive_near_int8_far_fwht_int4_decode_ref,
    adaptive_near_int8_far_k8v4_decode_ref,
    evict_int8_page_to_fwht_int4,
    evict_v_int8_page_to_fwht_int4,
)
from models.inkling2_small.ref.kv_int8_attention import (
    quantize_kv_int8,
    scatter_kv_pages_int8,
)
from models.inkling2_small.ref.layer_sconv import layer_sconv_decode_ref
from models.inkling2_small.ref.moe_3bit_gate_up_situ import (
    K_SUPER_TILE as GATE_UP_K_SUPER_TILE,
    Packed3BitWeights,
    moe_3bit_gate_up_situ_ref,
    quantize_pack_3bit_tpu,
)
from models.inkling2_small.ref.rel_paged_attention import (
    PAGE_SIZE,
    REL_PROJ_ALIGNED_COLS,
    prepare_rel_proj_rev_padded,
)
from models.inkling2_small.ref.splitk_int8_attention import (
    global_splitk_paged_decode_int8_ref,
    rel_paged_near_ring_decode_int8_ref,
)
from models.inkling2_small.spec import (
    D_REL,
    EXPERTS_PER_CHIP,
    GLOBAL_LAYER_IDS,
    HEAD_DIM,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    KV_HEADS_PER_CHIP,
    LOCAL_LAYER_IDS,
    N_LAYERS_PER_ATTN_RES_BLOCK,
    N_ROUTED_EXPERTS,
    NUM_EXPERTS_PER_TOK,
    NUM_KV_HEADS,
    NUM_LAYERS,
    NUM_Q_HEADS,
    Q_HEADS_PER_CHIP,
    REL_EXTENT,
    RMS_NORM_EPS,
    ROUTE_SCALE,
    SCONV_KERNEL_SIZE,
    SLIDING_WINDOW_SIZE,
    UNPADDED_VOCAB_SIZE,
    V5P_HBM_GB_S_PER_CHIP,
    V5P_HBM_GIB_PER_CHIP,
    V5P_NUM_CHIPS,
    VOCAB_SIZE,
)

# ---------------------------------------------------------------------------
# Constants & Configuration
# ---------------------------------------------------------------------------
FINAL_LOGIT_SOFTCAPPING = DSPARK_FINAL_LOGIT_SOFTCAPPING  # 30.0
GLOBAL_KV_MODES = ("int8_splitk", "adaptive_fwht_int4", "adaptive_k8v4")


def default_global_layer_ids(
    num_layers: int = NUM_LAYERS,
    block_size: int = N_LAYERS_PER_ATTN_RES_BLOCK,
) -> tuple[int, ...]:
    """Return global attention layer indices (last layer of each 6-layer AttnRes block).

    For `num_layers=48, block_size=6`, equals `GLOBAL_LAYER_IDS = (5, 11, 17, 23, 29, 35, 41, 47)`.
    For `num_layers=12`, returns `(5, 11)`. For `num_layers=6`, returns `(5,)`.
    """
    return tuple(i for i in range(num_layers) if (i + 1) % block_size == 0)


def default_target_layer_ids(
    num_layers: int = NUM_LAYERS,
    block_size: int = N_LAYERS_PER_ATTN_RES_BLOCK,
) -> tuple[int, ...]:
    """Return DSpark target hidden-state tap IDs (internal block-end `last` + final-norm output).

    For `num_layers=48, block_size=6`, equals `DSPARK_TARGET_LAYER_IDS = (5, 11, 17, 23, 29, 35, 41, 48)`.
    For `num_layers=12`, returns `(5, 12)`. For `num_layers=6`, returns `(6,)`.
    """
    internal = tuple(i for i in range(block_size - 1, num_layers - 1, block_size))
    return internal + (num_layers,)


def _validate_global_kv_mode(mode: str) -> str:
    if mode not in GLOBAL_KV_MODES:
        raise ValueError(f"global_kv_mode must be one of {GLOBAL_KV_MODES}, got {mode!r}")
    return mode


@dataclass(frozen=True)
class Inkling2ModelConfig:
    """Architecture configuration for Inkling 2 Small (supports 48L prod and 6L/12L tests)."""

    hidden_size: int = HIDDEN_SIZE
    intermediate_size: int = INTERMEDIATE_SIZE
    num_layers: int = NUM_LAYERS
    num_q_heads: int = NUM_Q_HEADS
    num_kv_heads: int = NUM_KV_HEADS
    head_dim: int = HEAD_DIM
    d_rel: int = D_REL
    rel_extent: int = REL_EXTENT
    sliding_window_size: int = SLIDING_WINDOW_SIZE
    sconv_kernel_size: int = SCONV_KERNEL_SIZE
    n_layers_per_attn_res_block: int = N_LAYERS_PER_ATTN_RES_BLOCK
    n_routed_experts: int = N_ROUTED_EXPERTS
    num_experts_per_tok: int = NUM_EXPERTS_PER_TOK
    route_scale: float = ROUTE_SCALE
    vocab_size: int = VOCAB_SIZE
    unpadded_vocab_size: int = UNPADDED_VOCAB_SIZE
    final_logit_softcapping: float = FINAL_LOGIT_SOFTCAPPING
    rms_norm_eps: float = RMS_NORM_EPS
    tp_size: int = V5P_NUM_CHIPS
    global_layer_ids: tuple[int, ...] | None = None
    target_layer_ids: tuple[int, ...] | None = None
    global_kv_mode: str = "int8_splitk"

    def __post_init__(self) -> None:
        _validate_global_kv_mode(self.global_kv_mode)
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {self.num_layers}")
        if self.tp_size <= 0:
            raise ValueError(f"tp_size must be positive, got {self.tp_size}")
        if self.num_q_heads % self.tp_size != 0:
            raise ValueError(
                f"num_q_heads={self.num_q_heads} not divisible by tp_size={self.tp_size}"
            )
        if self.num_kv_heads % self.tp_size != 0:
            raise ValueError(
                f"num_kv_heads={self.num_kv_heads} not divisible by tp_size={self.tp_size}"
            )
        if self.n_routed_experts % self.tp_size != 0:
            raise ValueError(
                f"n_routed_experts={self.n_routed_experts} not divisible by tp_size={self.tp_size}"
            )
        if self.vocab_size % self.tp_size != 0:
            raise ValueError(
                f"vocab_size={self.vocab_size} not divisible by tp_size={self.tp_size}"
            )

    @property
    def q_heads_per_chip(self) -> int:
        return self.num_q_heads // self.tp_size

    @property
    def kv_heads_per_chip(self) -> int:
        return self.num_kv_heads // self.tp_size

    @property
    def experts_per_chip(self) -> int:
        return self.n_routed_experts // self.tp_size

    @property
    def vocab_per_chip(self) -> int:
        return self.vocab_size // self.tp_size

    @property
    def vocab_pad_per_chip(self) -> int:
        return align_cols_up(self.vocab_per_chip, MEGA_COL_ALIGN)

    @property
    def resolved_global_layer_ids(self) -> tuple[int, ...]:
        if self.global_layer_ids is not None:
            return tuple(self.global_layer_ids)
        return default_global_layer_ids(self.num_layers, self.n_layers_per_attn_res_block)

    @property
    def resolved_target_layer_ids(self) -> tuple[int, ...]:
        if self.target_layer_ids is not None:
            return tuple(self.target_layer_ids)
        return default_target_layer_ids(self.num_layers, self.n_layers_per_attn_res_block)

    def is_local_layer(self, layer_idx: int) -> bool:
        return layer_idx not in self.resolved_global_layer_ids


# ---------------------------------------------------------------------------
# Pure-JAX PyTree containers (only jax.Array / None leaves -> AOT & shard_map safe)
# ---------------------------------------------------------------------------
class Inkling2V2LayerWeights(NamedTuple):
    """Per-chip (TP=4 / EP=4) compressed v2 weights for one Inkling 2 Small decoder layer."""

    # Block AttnRes #1 & Attention input RMSNorm(s)
    attn_res_q: jax.Array | None                   # (1, D) local or (3, D) global; None allowed on L0
    attn_norm_w: jax.Array                         # (1, D) local or (3, D) global, bf16

    # Fused INT8 Attention Mega-Projections (6->1 local; 4->1 + 2->1 + 2->1 global)
    qkv_mega_int8: PackedMegaQKVInt8               # Local: (D, 3840); Global Q: (D, 3328)
    k_dyn_mega_int8: PackedMegaQKVInt8 | None      # Global only: (D, 384) [W_k, W_dk]
    v_dyn_mega_int8: PackedMegaQKVInt8 | None      # Global only: (D, 384) [W_v, W_dv]

    # Attention prologue weights (raw for ref + optional pre-aligned f32 for Pallas)
    wk_sconv: jax.Array                            # (W, H_kv, HEAD_DIM) bf16
    wv_sconv: jax.Array                            # (W, H_kv, HEAD_DIM) bf16
    q_scale: jax.Array                             # (H_q, HEAD_DIM) bf16
    r_scale: jax.Array                             # (H_q, D_REL) bf16
    aligned_prologue: AlignedPrologueWeights | None

    # Relative position bias table
    rel_logits_proj: jax.Array | None              # (D_REL, 1024) bf16 (ref path)
    rel_proj_rev_pad: jax.Array | None             # (D_REL, 1152) bf16 (Pallas path)

    # Row-parallel INT8 O-projection + post-attention static short conv
    w_o_int8: QuantizedDenseInt8                   # (H_q * HEAD_DIM, D) int8 + (D,) f32
    attn_sconv_w: jax.Array                        # (W, D) bf16

    # Block AttnRes #2 & MLP input RMSNorm
    mlp_res_q: jax.Array                           # (D,) bf16/f32
    mlp_norm_w: jax.Array                          # (D,) bf16

    # MoE router (replicated BF16 for exact routing precision)
    router_w: jax.Array                            # (D, E_total) bf16
    router_bias: jax.Array                         # (E_total,) f32

    # MoE routed experts (EP=4 sharded): 3.5-bpw gate+up & 4.5-bpw G=32 down
    gate_3bit: Packed3BitWeights                   # 3.50 bpw
    up_3bit: Packed3BitWeights                     # 3.50 bpw
    down_4bit_g32: Packed4BitG32Weights            # 4.50 bpw (G=32 packed u32 scales)

    # Post-MLP static short conv
    mlp_sconv_w: jax.Array                         # (W, D) bf16


class Inkling2V2LayerState(NamedTuple):
    """Per-layer 291K compressed KV + rolling short-conv decode state on one TPU chip.

    - Local SWA layers: `k_cache_i8, v_cache_i8` hold the O(1) 9-page ring buffer
      (`block_tables: (B, ring_pages)`, `ring_pages >= 9`); all `*_far_*` fields are `None`.
    - Global `"int8_splitk"`: `k_cache_i8, v_cache_i8` hold full INT8 pages; `*_far_*` are `None`.
    - Global `"adaptive_fwht_int4"`: near INT8 in `k_cache_i8/v_cache_i8`, aged far pages in
      `k_far_i4, k_far_scales, v_far_i4, v_far_scales` (+ optional `block_tables_far`).
    - Global `"adaptive_k8v4"`: near INT8 in `k_cache_i8/v_cache_i8`, aged far K in `k_far_i8`
      (or reuses `k_cache_i8` when `None`) and far V in `v_far_i4, v_far_scales`.
    """

    k_cache_i8: jax.Array                          # (num_near_pages, H_kv, 128, 128) int8
    k_scales: jax.Array                            # (num_near_pages, H_kv, 128) f32
    v_cache_i8: jax.Array                          # (num_near_pages, H_kv, 128, 128) int8
    v_scales: jax.Array                            # (num_near_pages, H_kv, 128) f32
    conv_state_k: jax.Array                        # (W - 1, B, H_kv, 128) bf16
    conv_state_v: jax.Array                        # (W - 1, B, H_kv, 128) bf16
    attn_sconv_state: jax.Array                    # (W - 1, B, D) bf16
    mlp_sconv_state: jax.Array                     # (W - 1, B, D) bf16
    block_tables: jax.Array                        # (B, ring_pages) local OR (B, max_pages) global
    seq_lens: jax.Array                            # (B,) int32
    k_far_i4: jax.Array | None = None              # (num_far_pages, H_kv, 16, 128) u32
    k_far_scales: jax.Array | None = None          # (num_far_pages, H_kv, 128) f32
    v_far_i4: jax.Array | None = None              # (num_far_pages, H_kv, 16, 128) u32
    v_far_scales: jax.Array | None = None          # (num_far_pages, H_kv, 128) f32
    k_far_i8: jax.Array | None = None              # optional (num_far_pages, H_kv, 128, 128) int8
    block_tables_far: jax.Array | None = None      # optional (B, max_pages) int32


class Inkling2ModelWeights(NamedTuple):
    """Complete per-chip (TP=4 / EP=4) compressed v2 weights for Inkling 2 Small."""

    embed_tokens: jax.Array                        # (V_local, D) bf16
    embed_norm_w: jax.Array                        # (D,) bf16
    layers: tuple[Inkling2V2LayerWeights, ...]     # length num_layers (48 in production)
    output_res_query: jax.Array                    # (D,) bf16/f32 (pre-scaled by D**-0.5)
    output_norm_w: jax.Array                       # (D,) bf16
    lm_head_int8: QuantizedDenseInt8               # (D, V_local_pad) int8 + (V_local_pad,) f32


class Inkling2ModelState(NamedTuple):
    """Per-chip decode KV + short-conv state across all layers of Inkling 2 Small."""

    layers: tuple[Inkling2V2LayerState, ...]


class Inkling2DecodeOutput(NamedTuple):
    """Output bundle from one full Inkling 2 Small decode step."""

    logits: jax.Array                              # (B, V_out) f32 (after softcapping=30.0)
    state: Inkling2ModelState                      # updated per-layer KV + sconv states
    taps: jax.Array | None                         # (B, num_taps, D) bf16 if return_taps else None


# ---------------------------------------------------------------------------
# Single-layer v2 compressed decode (Ref & Pallas)
# ---------------------------------------------------------------------------
def _run_v2_decoder_layer(
    stack: jax.Array,
    last: jax.Array,
    weights: Inkling2V2LayerWeights,
    state: Inkling2V2LayerState,
    *,
    layer_idx: int,
    is_local: bool,
    global_kv_mode: str,
    block_size: int,
    ep_rank: int | jax.Array,
    top_k: int,
    route_scale: float,
    moe_num_slots: int | None,
    num_splits: int | None,
    collective_psum_fn: Callable[[jax.Array], jax.Array] | None,
    use_pallas: bool,
    eps: float = RMS_NORM_EPS,
) -> tuple[jax.Array, jax.Array, Inkling2V2LayerState]:
    _validate_global_kv_mode(global_kv_mode)
    is_block_start = (layer_idx % block_size) == 0
    collective_psum = (lambda t: t) if collective_psum_fn is None else collective_psum_fn

    b_sz, d = last.shape
    h_q, head_dim = weights.q_scale.shape
    d_rel = weights.r_scale.shape[1]
    sconv_w, h_kv, _ = weights.wk_sconv.shape
    e_local = weights.gate_3bit.scales.shape[0]
    inter_size = weights.gate_3bit.scales.shape[-1]

    attn_res_fn = block_attn_res_pallas if use_pallas else block_attn_res_ref
    qkv_mega_fn = qkv_mega_int8_pallas if use_pallas else qkv_mega_int8_ref
    dense_int8_fn = dense_int8_linear_pallas if use_pallas else dense_int8_linear_ref
    sconv_fn = layer_sconv_decode_pallas if use_pallas else layer_sconv_decode_ref

    # ------------------------------------------------------------------
    # 1. Block AttnRes #1 + Attention Input RMSNorm(s)
    # ------------------------------------------------------------------
    n_stack = stack.shape[0]
    if n_stack == 0:
        if is_local:
            x_q = _rms_norm(last, weights.attn_norm_w[0], eps=eps)
            x_k = x_v = x_q
        else:
            x_q = _rms_norm(last, weights.attn_norm_w[0], eps=eps)
            x_k = _rms_norm(last, weights.attn_norm_w[1], eps=eps)
            x_v = _rms_norm(last, weights.attn_norm_w[2], eps=eps)
    else:
        if weights.attn_res_q is None:
            raise ValueError("weights.attn_res_q must be provided when stack.shape[0] > 0")
        if is_local:
            x_q = attn_res_fn(
                stack,
                last,
                weights.attn_res_q[0],
                norm_w=weights.attn_norm_w[0],
                eps=eps,
                norm_eps=eps,
            )
            x_k = x_v = x_q
        else:
            x_q = attn_res_fn(
                stack, last, weights.attn_res_q[0], norm_w=weights.attn_norm_w[0], eps=eps, norm_eps=eps
            )
            x_k = attn_res_fn(
                stack, last, weights.attn_res_q[1], norm_w=weights.attn_norm_w[1], eps=eps, norm_eps=eps
            )
            x_v = attn_res_fn(
                stack, last, weights.attn_res_q[2], norm_w=weights.attn_norm_w[2], eps=eps, norm_eps=eps
            )

    # ------------------------------------------------------------------
    # 2. Fused INT8 Attention Mega-Projections (240 fewer launches/step!)
    # ------------------------------------------------------------------
    if is_local:
        mega_local = qkv_mega_fn(
            x_q,
            weights.qkv_mega_int8.w_i8,
            weights.qkv_mega_int8.scales,
            out_dtype=jnp.bfloat16,
        )
        q_raw, r_raw, gate, sinks, k_raw, v_raw = split_local_qkv_mega(
            mega_local, h_q=h_q, h_kv=h_kv, head_dim=head_dim, d_rel=d_rel
        )
        dk = None
        dv = None
    else:
        if weights.k_dyn_mega_int8 is None or weights.v_dyn_mega_int8 is None:
            raise ValueError("Global layer requires weights.k_dyn_mega_int8 and weights.v_dyn_mega_int8")
        mega_q = qkv_mega_fn(
            x_q,
            weights.qkv_mega_int8.w_i8,
            weights.qkv_mega_int8.scales,
            out_dtype=jnp.bfloat16,
        )
        q_raw, r_raw, gate, sinks = split_global_q_mega(
            mega_q, h_q=h_q, head_dim=head_dim, d_rel=d_rel
        )
        mega_k = qkv_mega_fn(
            x_k,
            weights.k_dyn_mega_int8.w_i8,
            weights.k_dyn_mega_int8.scales,
            out_dtype=jnp.bfloat16,
        )
        k_raw, dk = split_global_kv_dyn_mega(
            mega_k, h_kv=h_kv, head_dim=head_dim, sconv_w=sconv_w
        )
        mega_v = qkv_mega_fn(
            x_v,
            weights.v_dyn_mega_int8.w_i8,
            weights.v_dyn_mega_int8.scales,
            out_dtype=jnp.bfloat16,
        )
        v_raw, dv = split_global_kv_dyn_mega(
            mega_v, h_kv=h_kv, head_dim=head_dim, sconv_w=sconv_w
        )

    # ------------------------------------------------------------------
    # 3. Fused Attention Prologue (K/V sconv + K/Q/R clip + V norm + tau)
    # ------------------------------------------------------------------
    positions = state.seq_lens.astype(jnp.int32) - jnp.int32(1)
    if use_pallas:
        if weights.aligned_prologue is not None:
            q_out, r_out, k_out, v_out, new_csk, new_csv = attn_prologue_aligned_pallas(
                q_raw,
                r_raw,
                k_raw,
                v_raw,
                state.conv_state_k,
                state.conv_state_v,
                weights.aligned_prologue.wk_aligned,
                weights.aligned_prologue.wv_aligned,
                dk,
                dv,
                weights.aligned_prologue.q_scale_aligned,
                weights.aligned_prologue.r_scale_aligned,
                positions,
                has_tau=not is_local,
                eps=eps,
            )
        else:
            q_out, r_out, k_out, v_out, new_csk, new_csv = attn_prologue_decode_pallas(
                q_raw,
                r_raw,
                k_raw,
                v_raw,
                state.conv_state_k,
                state.conv_state_v,
                weights.wk_sconv,
                weights.wv_sconv,
                dk,
                dv,
                weights.q_scale,
                weights.r_scale,
                positions,
                has_tau=not is_local,
                eps=eps,
            )
    else:
        q_out, r_out, k_out, v_out, new_csk, new_csv = attn_prologue_decode_ref(
            q_raw,
            r_raw,
            k_raw,
            v_raw,
            state.conv_state_k,
            state.conv_state_v,
            weights.wk_sconv,
            weights.wv_sconv,
            dk,
            dv,
            weights.q_scale,
            weights.r_scale,
            positions,
            has_tau=not is_local,
            eps=eps,
        )

    # ------------------------------------------------------------------
    # 4 & 5. 291K Compressed KV Scatter + Relative-Bias Paged Attention
    # ------------------------------------------------------------------
    if is_local:
        new_k_i8, new_k_sc, new_v_i8, new_v_sc = scatter_swa_ring_kv_int8(
            state.k_cache_i8,
            state.k_scales,
            state.v_cache_i8,
            state.v_scales,
            k_out,
            v_out,
            state.block_tables,
            positions,
        )
        if use_pallas:
            if weights.rel_proj_rev_pad is None:
                raise ValueError("Pallas path requires weights.rel_proj_rev_pad")
            attn_heads = rel_paged_near_ring_decode_int8_pallas(
                q_out,
                r_out,
                weights.rel_proj_rev_pad,
                new_k_i8,
                new_k_sc,
                new_v_i8,
                new_v_sc,
                state.block_tables,
                state.seq_lens,
                gate,
                sinks,
                apply_sink=True,
            )
        else:
            if weights.rel_logits_proj is None:
                raise ValueError("Ref path requires weights.rel_logits_proj")
            attn_heads = rel_paged_near_ring_decode_int8_ref(
                q_out,
                r_out,
                weights.rel_logits_proj,
                new_k_i8,
                new_k_sc,
                new_v_i8,
                new_v_sc,
                state.block_tables,
                state.seq_lens,
                gate,
                sinks,
                apply_sink=True,
            )
    else:
        new_k_i8, new_k_sc, new_v_i8, new_v_sc = scatter_kv_pages_int8(
            state.k_cache_i8,
            state.k_scales,
            state.v_cache_i8,
            state.v_scales,
            k_out,
            v_out,
            state.block_tables,
            positions,
        )
        if global_kv_mode == "int8_splitk":
            if use_pallas:
                if weights.rel_proj_rev_pad is None:
                    raise ValueError("Pallas path requires weights.rel_proj_rev_pad")
                attn_heads = global_splitk_paged_decode_int8_pallas(
                    q_out,
                    r_out,
                    weights.rel_proj_rev_pad,
                    new_k_i8,
                    new_k_sc,
                    new_v_i8,
                    new_v_sc,
                    state.block_tables,
                    state.seq_lens,
                    gate,
                    sinks,
                    num_splits=num_splits,
                )
            else:
                if weights.rel_logits_proj is None:
                    raise ValueError("Ref path requires weights.rel_logits_proj")
                attn_heads = global_splitk_paged_decode_int8_ref(
                    q_out,
                    r_out,
                    weights.rel_logits_proj,
                    new_k_i8,
                    new_k_sc,
                    new_v_i8,
                    new_v_sc,
                    state.block_tables,
                    state.seq_lens,
                    gate,
                    sinks,
                    num_splits=num_splits,
                )
        elif global_kv_mode == "adaptive_fwht_int4":
            if (
                state.k_far_i4 is None
                or state.k_far_scales is None
                or state.v_far_i4 is None
                or state.v_far_scales is None
            ):
                raise ValueError(
                    "global_kv_mode='adaptive_fwht_int4' requires k_far_i4, k_far_scales, "
                    "v_far_i4, and v_far_scales in layer state"
                )
            if use_pallas:
                if weights.rel_proj_rev_pad is None:
                    raise ValueError("Pallas path requires weights.rel_proj_rev_pad")
                attn_heads = adaptive_near_int8_far_fwht_int4_decode_pallas(
                    q_out,
                    r_out,
                    weights.rel_proj_rev_pad,
                    new_k_i8,
                    new_k_sc,
                    new_v_i8,
                    new_v_sc,
                    state.k_far_i4,
                    state.k_far_scales,
                    state.v_far_i4,
                    state.v_far_scales,
                    state.block_tables,
                    state.seq_lens,
                    gate,
                    sinks,
                    block_tables_far=state.block_tables_far,
                    num_splits=num_splits,
                )
            else:
                if weights.rel_logits_proj is None:
                    raise ValueError("Ref path requires weights.rel_logits_proj")
                attn_heads = adaptive_near_int8_far_fwht_int4_decode_ref(
                    q_out,
                    r_out,
                    weights.rel_logits_proj,
                    new_k_i8,
                    new_k_sc,
                    new_v_i8,
                    new_v_sc,
                    state.k_far_i4,
                    state.k_far_scales,
                    state.v_far_i4,
                    state.v_far_scales,
                    state.block_tables,
                    state.seq_lens,
                    gate,
                    sinks,
                    block_tables_far=state.block_tables_far,
                    num_splits=num_splits,
                )
        else:  # "adaptive_k8v4"
            if state.v_far_i4 is None or state.v_far_scales is None:
                raise ValueError(
                    "global_kv_mode='adaptive_k8v4' requires v_far_i4 and v_far_scales in layer state"
                )
            k_far_i8_eff = new_k_i8 if state.k_far_i8 is None else state.k_far_i8
            k_far_sc_eff = new_k_sc if state.k_far_scales is None else state.k_far_scales
            if use_pallas:
                if weights.rel_proj_rev_pad is None:
                    raise ValueError("Pallas path requires weights.rel_proj_rev_pad")
                attn_heads = adaptive_near_int8_far_k8v4_decode_pallas(
                    q_out,
                    r_out,
                    weights.rel_proj_rev_pad,
                    new_k_i8,
                    new_k_sc,
                    new_v_i8,
                    new_v_sc,
                    k_far_i8_eff,
                    k_far_sc_eff,
                    state.v_far_i4,
                    state.v_far_scales,
                    state.block_tables,
                    state.seq_lens,
                    gate,
                    sinks,
                    block_tables_far=state.block_tables_far,
                    num_splits=num_splits,
                )
            else:
                if weights.rel_logits_proj is None:
                    raise ValueError("Ref path requires weights.rel_logits_proj")
                attn_heads = adaptive_near_int8_far_k8v4_decode_ref(
                    q_out,
                    r_out,
                    weights.rel_logits_proj,
                    new_k_i8,
                    new_k_sc,
                    new_v_i8,
                    new_v_sc,
                    k_far_i8_eff,
                    k_far_sc_eff,
                    state.v_far_i4,
                    state.v_far_scales,
                    state.block_tables,
                    state.seq_lens,
                    gate,
                    sinks,
                    block_tables_far=state.block_tables_far,
                    num_splits=num_splits,
                )

    # ------------------------------------------------------------------
    # 6. INT8 Row-Parallel O-Projection + TP AllReduce
    # ------------------------------------------------------------------
    attn_partial = dense_int8_fn(
        attn_heads.reshape(b_sz, h_q * head_dim),
        weights.w_o_int8.w_i8,
        weights.w_o_int8.scales,
        out_dtype=jnp.bfloat16,
    )
    attn_reduced = collective_psum(attn_partial)

    # ------------------------------------------------------------------
    # 7. Static attn_sconv + 6-Layer Block AttnRes Commit / Residual Add
    # ------------------------------------------------------------------
    if is_block_start:
        new_stack = jnp.concatenate([stack, last.astype(jnp.bfloat16)[None, :, :]], axis=0)
        mid_last, new_attn_sconv_state = sconv_fn(
            attn_reduced,
            state.attn_sconv_state,
            weights.attn_sconv_w,
            positions,
            residual=None,
        )
    else:
        new_stack = stack
        mid_last, new_attn_sconv_state = sconv_fn(
            attn_reduced,
            state.attn_sconv_state,
            weights.attn_sconv_w,
            positions,
            residual=last,
        )

    # ------------------------------------------------------------------
    # 8. Block AttnRes #2 + MLP Input RMSNorm
    # ------------------------------------------------------------------
    x_mlp = attn_res_fn(
        new_stack,
        mid_last,
        weights.mlp_res_q,
        norm_w=weights.mlp_norm_w,
        eps=eps,
        norm_eps=eps,
    )

    # ------------------------------------------------------------------
    # 9. MoE Router -> 3.5-bpw Gate+Up+SiTU -> 4.5-bpw Down+RouterScale -> EP AllReduce
    # ------------------------------------------------------------------
    top_ids, top_weights = inkling2_moe_route(
        x_mlp,
        weights.router_w,
        weights.router_bias,
        top_k=top_k,
        route_scale=route_scale,
    )
    num_slots = min(e_local, b_sz * top_k) if moe_num_slots is None else moe_num_slots
    slot_x, active_expert_ids, slot_weights = pack_local_moe_slots(
        x_mlp,
        top_ids,
        top_weights,
        e_local=e_local,
        ep_rank=ep_rank,
        num_slots=num_slots,
    )

    if use_pallas:
        bn_gate_up = 256 if (inter_size % 256 == 0) else 128
        bn_down = 256
        h_slots = moe_3bit_gate_up_situ_pallas(
            slot_x,
            weights.gate_3bit.lo2,
            weights.gate_3bit.hi1,
            weights.gate_3bit.scales,
            weights.up_3bit.lo2,
            weights.up_3bit.hi1,
            weights.up_3bit.scales,
            active_expert_ids,
            bn=bn_gate_up,
        )
        y_slots = moe_4bit_down_g32_pallas(
            h_slots,
            weights.down_4bit_g32.q4,
            weights.down_4bit_g32.scales_u32,
            active_expert_ids,
            slot_weights,
            bn=bn_down,
        )
    else:
        h_slots = moe_3bit_gate_up_situ_ref(
            slot_x,
            weights.gate_3bit.lo2,
            weights.gate_3bit.hi1,
            weights.gate_3bit.scales,
            weights.up_3bit.lo2,
            weights.up_3bit.hi1,
            weights.up_3bit.scales,
            active_expert_ids,
        )
        y_slots = moe_4bit_down_g32_ref(
            h_slots,
            weights.down_4bit_g32.q4,
            weights.down_4bit_g32.scales_u32,
            active_expert_ids,
            slot_weights,
        )

    moe_partial = jnp.sum(y_slots[:, :b_sz, :].astype(jnp.float32), axis=0).astype(jnp.bfloat16)
    moe_reduced = collective_psum(moe_partial)

    # ------------------------------------------------------------------
    # 10. Static mlp_sconv + Fused Residual Add into `last`
    # ------------------------------------------------------------------
    new_last, new_mlp_sconv_state = sconv_fn(
        moe_reduced,
        state.mlp_sconv_state,
        weights.mlp_sconv_w,
        positions,
        residual=mid_last,
    )

    new_state = Inkling2V2LayerState(
        k_cache_i8=new_k_i8,
        k_scales=new_k_sc,
        v_cache_i8=new_v_i8,
        v_scales=new_v_sc,
        conv_state_k=new_csk,
        conv_state_v=new_csv,
        attn_sconv_state=new_attn_sconv_state,
        mlp_sconv_state=new_mlp_sconv_state,
        block_tables=state.block_tables,
        seq_lens=state.seq_lens,
        k_far_i4=state.k_far_i4,
        k_far_scales=state.k_far_scales,
        v_far_i4=state.v_far_i4,
        v_far_scales=state.v_far_scales,
        k_far_i8=state.k_far_i8,
        block_tables_far=state.block_tables_far,
    )
    return new_stack, new_last, new_state


def inkling2_v2_decode_layer_ref(
    stack: jax.Array,
    last: jax.Array,
    weights: Inkling2V2LayerWeights,
    state: Inkling2V2LayerState,
    *,
    layer_idx: int = 1,
    is_local: bool | None = None,
    global_kv_mode: str = "int8_splitk",
    block_size: int = N_LAYERS_PER_ATTN_RES_BLOCK,
    ep_rank: int | jax.Array = 0,
    top_k: int = NUM_EXPERTS_PER_TOK,
    route_scale: float = ROUTE_SCALE,
    moe_num_slots: int | None = None,
    num_splits: int | None = None,
    collective_psum_fn: Callable[[jax.Array], jax.Array] | None = None,
    eps: float = RMS_NORM_EPS,
) -> tuple[jax.Array, jax.Array, Inkling2V2LayerState]:
    """Pure-JAX reference for one compressed v2 Inkling 2 Small decode layer."""
    resolved_local = (layer_idx not in GLOBAL_LAYER_IDS) if is_local is None else is_local
    return _run_v2_decoder_layer(
        stack,
        last,
        weights,
        state,
        layer_idx=layer_idx,
        is_local=resolved_local,
        global_kv_mode=global_kv_mode,
        block_size=block_size,
        ep_rank=ep_rank,
        top_k=top_k,
        route_scale=route_scale,
        moe_num_slots=moe_num_slots,
        num_splits=num_splits,
        collective_psum_fn=collective_psum_fn,
        use_pallas=False,
        eps=eps,
    )


def inkling2_v2_decode_layer_pallas(
    stack: jax.Array,
    last: jax.Array,
    weights: Inkling2V2LayerWeights,
    state: Inkling2V2LayerState,
    *,
    layer_idx: int = 1,
    is_local: bool | None = None,
    global_kv_mode: str = "int8_splitk",
    block_size: int = N_LAYERS_PER_ATTN_RES_BLOCK,
    ep_rank: int | jax.Array = 0,
    top_k: int = NUM_EXPERTS_PER_TOK,
    route_scale: float = ROUTE_SCALE,
    moe_num_slots: int | None = None,
    num_splits: int | None = None,
    collective_psum_fn: Callable[[jax.Array], jax.Array] | None = None,
    eps: float = RMS_NORM_EPS,
) -> tuple[jax.Array, jax.Array, Inkling2V2LayerState]:
    """Full Pallas TPU v5p compressed v2 decode layer (Mega-GEMM + 4.5b Down + 291K KV)."""
    resolved_local = (layer_idx not in GLOBAL_LAYER_IDS) if is_local is None else is_local
    return _run_v2_decoder_layer(
        stack,
        last,
        weights,
        state,
        layer_idx=layer_idx,
        is_local=resolved_local,
        global_kv_mode=global_kv_mode,
        block_size=block_size,
        ep_rank=ep_rank,
        top_k=top_k,
        route_scale=route_scale,
        moe_num_slots=moe_num_slots,
        num_splits=num_splits,
        collective_psum_fn=collective_psum_fn,
        use_pallas=True,
        eps=eps,
    )


# ---------------------------------------------------------------------------
# Full 48-layer (or arbitrary num_layers) Inkling 2 Small decode forward
# ---------------------------------------------------------------------------
def _embed_and_norm(
    token_ids: jax.Array,                       # (B,) int32
    embed_tokens: jax.Array,                    # (V_local, D) bf16
    embed_norm_w: jax.Array,                    # (D,) bf16
    *,
    vocab_offset: int | jax.Array = 0,
    collective_psum_fn: Callable[[jax.Array], jax.Array] | None = None,
    eps: float = RMS_NORM_EPS,
) -> jax.Array:
    """Vocab-parallel token embedding lookup + `token_embd_norm` RMSNorm -> `(B, D)` bf16."""
    ids = token_ids.astype(jnp.int32)
    v_local = embed_tokens.shape[0]
    if collective_psum_fn is not None:
        v_off = jnp.asarray(vocab_offset, dtype=jnp.int32)
        in_shard = (ids >= v_off) & (ids < v_off + jnp.int32(v_local))
        local_idx = jnp.where(in_shard, ids - v_off, jnp.int32(0))
        emb_partial = jnp.where(
            in_shard[:, None],
            embed_tokens[local_idx].astype(jnp.bfloat16),
            jnp.bfloat16(0.0),
        )
        raw_emb = collective_psum_fn(emb_partial).astype(jnp.bfloat16)
    else:
        raw_emb = embed_tokens[ids].astype(jnp.bfloat16)
    return _rms_norm(raw_emb, embed_norm_w, eps=eps)


def _run_inkling2_model_decode(
    token_ids: jax.Array,
    weights: Inkling2ModelWeights,
    state: Inkling2ModelState,
    *,
    config: Inkling2ModelConfig | None = None,
    global_kv_mode: str | None = None,
    ep_rank: int | jax.Array = 0,
    vocab_offset: int | jax.Array | None = None,
    moe_num_slots: int | None = None,
    num_splits: int | None = None,
    return_taps: bool = False,
    target_layer_ids: tuple[int, ...] | None = None,
    collective_psum_fn: Callable[[jax.Array], jax.Array] | None = None,
    collective_all_gather_fn: Callable[[jax.Array], jax.Array] | None = None,
    use_pallas: bool = True,
) -> Inkling2DecodeOutput:
    num_layers = len(weights.layers)
    if len(state.layers) != num_layers:
        raise ValueError(
            f"weights has {num_layers} layers but state has {len(state.layers)} layers"
        )
    if num_layers == 0:
        raise ValueError("Inkling2Model requires at least 1 decoder layer")

    if config is None:
        d = weights.embed_norm_w.shape[0]
        v_local = weights.embed_tokens.shape[0]
        config = Inkling2ModelConfig(
            hidden_size=d,
            intermediate_size=weights.layers[0].gate_3bit.scales.shape[-1],
            num_layers=num_layers,
            num_q_heads=weights.layers[0].q_scale.shape[0],
            num_kv_heads=weights.layers[0].wk_sconv.shape[1],
            n_routed_experts=weights.layers[0].router_bias.shape[0],
            vocab_size=v_local,
            tp_size=1,
            global_kv_mode="int8_splitk" if global_kv_mode is None else global_kv_mode,
        )

    kv_mode = _validate_global_kv_mode(
        config.global_kv_mode if global_kv_mode is None else global_kv_mode
    )
    block_size = config.n_layers_per_attn_res_block
    eps = config.rms_norm_eps
    global_ids = set(config.resolved_global_layer_ids)
    resolved_tap_ids = (
        tuple(target_layer_ids)
        if target_layer_ids is not None
        else config.resolved_target_layer_ids
    )
    tap_set = set(resolved_tap_ids)

    v_local = weights.embed_tokens.shape[0]
    v_off = (
        jnp.asarray(ep_rank, dtype=jnp.int32) * jnp.int32(v_local)
        if vocab_offset is None
        else vocab_offset
    )

    # 1. Token embedding + token_embd_norm -> initial `last`, empty AttnRes `stack`
    last = _embed_and_norm(
        token_ids,
        weights.embed_tokens,
        weights.embed_norm_w,
        vocab_offset=v_off,
        collective_psum_fn=collective_psum_fn,
        eps=eps,
    )
    b_sz, d = last.shape
    stack = jnp.empty((0, b_sz, d), dtype=jnp.bfloat16)

    # 2. Run all layers with exact 6-layer Block AttnRes progression & DSpark taps
    new_layer_states: list[Inkling2V2LayerState] = []
    captured_taps: dict[int, jax.Array] = {}
    for layer_idx in range(num_layers):
        if return_taps and layer_idx in tap_set:
            captured_taps[layer_idx] = last.astype(jnp.bfloat16)
        is_local = layer_idx not in global_ids
        stack, last, new_ls = _run_v2_decoder_layer(
            stack,
            last,
            weights.layers[layer_idx],
            state.layers[layer_idx],
            layer_idx=layer_idx,
            is_local=is_local,
            global_kv_mode=kv_mode,
            block_size=block_size,
            ep_rank=ep_rank,
            top_k=config.num_experts_per_tok,
            route_scale=config.route_scale,
            moe_num_slots=moe_num_slots,
            num_splits=num_splits,
            collective_psum_fn=collective_psum_fn,
            use_pallas=use_pallas,
            eps=eps,
        )
        new_layer_states.append(new_ls)

    # 3. Final Block AttnRes (`output_res_query` + `output_norm_w`) over all completed blocks + last
    attn_res_fn = block_attn_res_pallas if use_pallas else block_attn_res_ref
    if stack.shape[0] > 0:
        final_hidden = attn_res_fn(
            stack,
            last,
            weights.output_res_query,
            norm_w=weights.output_norm_w,
            eps=eps,
            norm_eps=eps,
        )
    else:
        final_hidden = _rms_norm(last, weights.output_norm_w, eps=eps)

    taps: jax.Array | None = None
    if return_taps:
        if num_layers in tap_set:
            captured_taps[num_layers] = final_hidden.astype(jnp.bfloat16)
        missing = [tid for tid in resolved_tap_ids if tid not in captured_taps]
        if missing:
            raise ValueError(
                f"Requested target_layer_ids={resolved_tap_ids} missing {missing} "
                f"for num_layers={num_layers}"
            )
        taps = jnp.stack([captured_taps[tid] for tid in resolved_tap_ids], axis=1)  # (B, K, D) bf16

    # 4. Vocab-sharded INT8 LM Head + final_logit_softcapping (30.0) + optional vocab all-gather
    dense_int8_fn = dense_int8_linear_pallas if use_pallas else dense_int8_linear_ref
    logits_pad = dense_int8_fn(
        final_hidden,
        weights.lm_head_int8.w_i8,
        weights.lm_head_int8.scales,
        out_dtype=jnp.float32,
    )
    logits_local = logits_pad[:, :v_local]

    if config.final_logit_softcapping is not None and config.final_logit_softcapping > 0.0:
        sc = jnp.float32(config.final_logit_softcapping)
        logits_local = sc * jnp.tanh(logits_local / sc)

    if collective_all_gather_fn is not None:
        logits = collective_all_gather_fn(logits_local)
    else:
        logits = logits_local

    return Inkling2DecodeOutput(
        logits=logits,
        state=Inkling2ModelState(layers=tuple(new_layer_states)),
        taps=taps,
    )


def inkling2_model_decode_ref(
    token_ids: jax.Array,
    weights: Inkling2ModelWeights,
    state: Inkling2ModelState,
    *,
    config: Inkling2ModelConfig | None = None,
    global_kv_mode: str | None = None,
    ep_rank: int | jax.Array = 0,
    vocab_offset: int | jax.Array | None = None,
    moe_num_slots: int | None = None,
    num_splits: int | None = None,
    return_taps: bool = False,
    target_layer_ids: tuple[int, ...] | None = None,
    collective_psum_fn: Callable[[jax.Array], jax.Array] | None = None,
    collective_all_gather_fn: Callable[[jax.Array], jax.Array] | None = None,
) -> Inkling2DecodeOutput:
    """Pure-JAX ground truth for full Inkling 2 Small v2 compressed decode (any `num_layers`)."""
    return _run_inkling2_model_decode(
        token_ids,
        weights,
        state,
        config=config,
        global_kv_mode=global_kv_mode,
        ep_rank=ep_rank,
        vocab_offset=vocab_offset,
        moe_num_slots=moe_num_slots,
        num_splits=num_splits,
        return_taps=return_taps,
        target_layer_ids=target_layer_ids,
        collective_psum_fn=collective_psum_fn,
        collective_all_gather_fn=collective_all_gather_fn,
        use_pallas=False,
    )


def inkling2_model_decode_pallas(
    token_ids: jax.Array,
    weights: Inkling2ModelWeights,
    state: Inkling2ModelState,
    *,
    config: Inkling2ModelConfig | None = None,
    global_kv_mode: str | None = None,
    ep_rank: int | jax.Array = 0,
    vocab_offset: int | jax.Array | None = None,
    moe_num_slots: int | None = None,
    num_splits: int | None = None,
    return_taps: bool = False,
    target_layer_ids: tuple[int, ...] | None = None,
    collective_psum_fn: Callable[[jax.Array], jax.Array] | None = None,
    collective_all_gather_fn: Callable[[jax.Array], jax.Array] | None = None,
) -> Inkling2DecodeOutput:
    """Full Pallas TPU v5p compressed v2 Inkling 2 Small decode (48L prod or 6L/12L tests)."""
    return _run_inkling2_model_decode(
        token_ids,
        weights,
        state,
        config=config,
        global_kv_mode=global_kv_mode,
        ep_rank=ep_rank,
        vocab_offset=vocab_offset,
        moe_num_slots=moe_num_slots,
        num_splits=num_splits,
        return_taps=return_taps,
        target_layer_ids=target_layer_ids,
        collective_psum_fn=collective_psum_fn,
        collective_all_gather_fn=collective_all_gather_fn,
        use_pallas=True,
    )


class Inkling2Model:
    """Ergonomic wrapper for the 48-layer Inkling 2 Small compressed v2 TPU model."""

    def __init__(self, config: Inkling2ModelConfig | None = None) -> None:
        self.config = Inkling2ModelConfig() if config is None else config

    def decode_ref(
        self,
        token_ids: jax.Array,
        weights: Inkling2ModelWeights,
        state: Inkling2ModelState,
        **kwargs: Any,
    ) -> Inkling2DecodeOutput:
        return inkling2_model_decode_ref(
            token_ids, weights, state, config=self.config, **kwargs
        )

    def decode_pallas(
        self,
        token_ids: jax.Array,
        weights: Inkling2ModelWeights,
        state: Inkling2ModelState,
        **kwargs: Any,
    ) -> Inkling2DecodeOutput:
        return inkling2_model_decode_pallas(
            token_ids, weights, state, config=self.config, **kwargs
        )

    def make_sharded_decode_step(
        self,
        mesh: Mesh,
        **kwargs: Any,
    ) -> Callable[[jax.Array, Inkling2ModelWeights, Inkling2ModelState], Inkling2DecodeOutput]:
        return make_v5p4_sharded_decode_step(mesh, self.config, **kwargs)


# ---------------------------------------------------------------------------
# 4-Chip TPU v5p-8 (TP=4 / EP=4) `shard_map` PartitionSpecs & Decode Step
# ---------------------------------------------------------------------------
def _shard_map_fn():
    fn = getattr(jax, "shard_map", None)
    if fn is not None:
        return fn
    from jax.experimental.shard_map import shard_map

    return shard_map


def make_v5p4_layer_weights_pspec(
    lw: Inkling2V2LayerWeights,
    *,
    axis_name: str = "tp",
) -> Inkling2V2LayerWeights:
    """Build exact TP=4 / EP=4 PartitionSpec PyTree matching `Inkling2V2LayerWeights`."""
    col_sharded_mega = PackedMegaQKVInt8(w_i8=P(None, axis_name), scales=P(axis_name))
    kv_mega_spec = None if lw.k_dyn_mega_int8 is None else col_sharded_mega
    vv_mega_spec = None if lw.v_dyn_mega_int8 is None else col_sharded_mega
    aligned_spec = (
        None
        if lw.aligned_prologue is None
        else AlignedPrologueWeights(
            wk_aligned=P(axis_name, None),
            wv_aligned=P(axis_name, None),
            q_scale_aligned=P(axis_name, None),
            r_scale_aligned=P(axis_name, None),
        )
    )
    ep_3bit = Packed3BitWeights(
        lo2=P(axis_name, None, None, None),
        hi1=P(axis_name, None, None, None),
        scales=P(axis_name, None, None, None),
    )
    ep_4bit_g32 = Packed4BitG32Weights(
        q4=P(axis_name, None, None, None),
        scales_u32=P(axis_name, None, None, None),
    )
    return Inkling2V2LayerWeights(
        attn_res_q=None if lw.attn_res_q is None else P(),
        attn_norm_w=P(),
        qkv_mega_int8=col_sharded_mega,
        k_dyn_mega_int8=kv_mega_spec,
        v_dyn_mega_int8=vv_mega_spec,
        wk_sconv=P(None, axis_name, None),
        wv_sconv=P(None, axis_name, None),
        q_scale=P(axis_name, None),
        r_scale=P(axis_name, None),
        aligned_prologue=aligned_spec,
        rel_logits_proj=None if lw.rel_logits_proj is None else P(),
        rel_proj_rev_pad=None if lw.rel_proj_rev_pad is None else P(),
        w_o_int8=QuantizedDenseInt8(w_i8=P(axis_name, None), scales=P(axis_name)),
        attn_sconv_w=P(),
        mlp_res_q=P(),
        mlp_norm_w=P(),
        router_w=P(),
        router_bias=P(),
        gate_3bit=ep_3bit,
        up_3bit=ep_3bit,
        down_4bit_g32=ep_4bit_g32,
        mlp_sconv_w=P(),
    )


def make_v5p4_weights_pspec(
    weights: Inkling2ModelWeights,
    *,
    axis_name: str = "tp",
) -> Inkling2ModelWeights:
    """Build TP=4 / EP=4 PartitionSpec PyTree for full `Inkling2ModelWeights`."""
    return Inkling2ModelWeights(
        embed_tokens=P(axis_name, None),
        embed_norm_w=P(),
        layers=tuple(
            make_v5p4_layer_weights_pspec(lw, axis_name=axis_name)
            for lw in weights.layers
        ),
        output_res_query=P(),
        output_norm_w=P(),
        lm_head_int8=QuantizedDenseInt8(w_i8=P(None, axis_name), scales=P(axis_name)),
    )


def make_v5p4_layer_state_pspec(
    ls: Inkling2V2LayerState,
    *,
    axis_name: str = "tp",
) -> Inkling2V2LayerState:
    """Build TP=4 PartitionSpec PyTree for one layer's KV + short-conv state."""
    kv4_spec = P(None, axis_name, None, None)
    kv3_spec = P(None, axis_name, None)
    cs_kv_spec = P(None, None, axis_name, None)
    return Inkling2V2LayerState(
        k_cache_i8=kv4_spec,
        k_scales=kv3_spec,
        v_cache_i8=kv4_spec,
        v_scales=kv3_spec,
        conv_state_k=cs_kv_spec,
        conv_state_v=cs_kv_spec,
        attn_sconv_state=P(),
        mlp_sconv_state=P(),
        block_tables=P(),
        seq_lens=P(),
        k_far_i4=None if ls.k_far_i4 is None else kv4_spec,
        k_far_scales=None if ls.k_far_scales is None else kv3_spec,
        v_far_i4=None if ls.v_far_i4 is None else kv4_spec,
        v_far_scales=None if ls.v_far_scales is None else kv3_spec,
        k_far_i8=None if ls.k_far_i8 is None else kv4_spec,
        block_tables_far=None if ls.block_tables_far is None else P(),
    )


def make_v5p4_state_pspec(
    state: Inkling2ModelState,
    *,
    axis_name: str = "tp",
) -> Inkling2ModelState:
    """Build TP=4 PartitionSpec PyTree for full `Inkling2ModelState`."""
    return Inkling2ModelState(
        layers=tuple(
            make_v5p4_layer_state_pspec(ls, axis_name=axis_name)
            for ls in state.layers
        )
    )


def make_v5p4_sharded_decode_step(
    mesh: Mesh,
    config: Inkling2ModelConfig,
    weights_template: Inkling2ModelWeights,
    state_template: Inkling2ModelState,
    *,
    axis_name: str = "tp",
    use_pallas: bool = True,
    return_taps: bool = False,
    target_layer_ids: tuple[int, ...] | None = None,
    moe_num_slots: int | None = None,
    num_splits: int | None = None,
    gather_logits: bool = True,
) -> Callable[[jax.Array, Inkling2ModelWeights, Inkling2ModelState], Inkling2DecodeOutput]:
    """Create a 4-chip TPU `v5p-8` TP=4 / EP=4 `shard_map` decode step.

    Wires:
      - `ep_rank = jax.lax.axis_index(axis_name)` (local expert shard & vocab shard offset)
      - `collective_psum_fn = lambda x: jax.lax.psum(x, axis_name)` (embed, O-proj, MoE)
      - `collective_all_gather_fn = lambda x: jax.lax.all_gather(x, axis_name, axis=-1, tiled=True)`
        (full vocab logits when `gather_logits=True`)
    """
    w_pspec = make_v5p4_weights_pspec(weights_template, axis_name=axis_name)
    s_pspec = make_v5p4_state_pspec(state_template, axis_name=axis_name)
    out_pspec = Inkling2DecodeOutput(
        logits=P() if gather_logits else P(None, axis_name),
        state=s_pspec,
        taps=P() if return_taps else None,
    )

    def _per_chip_step(
        token_ids: jax.Array,
        w_chip: Inkling2ModelWeights,
        s_chip: Inkling2ModelState,
    ) -> Inkling2DecodeOutput:
        rank = jax.lax.axis_index(axis_name)
        v_off = rank * jnp.int32(config.vocab_per_chip)
        psum_fn = lambda x: jax.lax.psum(x, axis_name)
        ag_fn = (
            (lambda x: jax.lax.all_gather(x, axis_name, axis=-1, tiled=True))
            if gather_logits
            else None
        )
        return _run_inkling2_model_decode(
            token_ids,
            w_chip,
            s_chip,
            config=config,
            ep_rank=rank,
            vocab_offset=v_off,
            moe_num_slots=moe_num_slots,
            num_splits=num_splits,
            return_taps=return_taps,
            target_layer_ids=target_layer_ids,
            collective_psum_fn=psum_fn,
            collective_all_gather_fn=ag_fn,
            use_pallas=use_pallas,
        )

    smap = _shard_map_fn()
    return smap(
        _per_chip_step,
        mesh=mesh,
        in_specs=(P(), w_pspec, s_pspec),
        out_specs=out_pspec,
        check_vma=False,
    )


# ---------------------------------------------------------------------------
# Concrete & abstract builders for tests, AOT, and 4-chip v5p-8 sharding
# ---------------------------------------------------------------------------
def make_random_v2_layer_weights(
    *,
    hidden_size: int = HIDDEN_SIZE,
    intermediate_size: int = INTERMEDIATE_SIZE,
    h_q: int = Q_HEADS_PER_CHIP,
    h_kv: int = KV_HEADS_PER_CHIP,
    e_total: int = N_ROUTED_EXPERTS,
    e_local: int = EXPERTS_PER_CHIP,
    is_local: bool = True,
    use_aligned_prologue: bool = True,
    seed: int = 0,
) -> Inkling2V2LayerWeights:
    """Create concrete compressed v2 weights for one Inkling 2 Small TP/EP shard."""
    rng = np.random.default_rng(seed)
    n_attn_in = 1 if is_local else 3
    q_scale_inv = hidden_size**-0.5

    def _f32(shape, std=0.05):
        return rng.normal(0.0, std, size=shape).astype(np.float32)

    def _bf16(shape, std=0.05):
        return jnp.asarray(_f32(shape, std=std), dtype=jnp.bfloat16)

    w_q = _f32((hidden_size, h_q * HEAD_DIM))
    w_r = _f32((hidden_size, h_q * D_REL))
    w_gate = _f32((hidden_size, h_q * HEAD_DIM))
    w_sink = _f32((hidden_size, h_q), std=0.1)
    w_k = _f32((hidden_size, h_kv * HEAD_DIM))
    w_v = _f32((hidden_size, h_kv * HEAD_DIM))

    if is_local:
        qkv_mega = pack_qkv_mega_int8(w_q, w_r, w_gate, w_sink, w_k, w_v)
        k_dyn_mega = None
        v_dyn_mega = None
    else:
        w_dk = _f32((hidden_size, h_kv * SCONV_KERNEL_SIZE), std=0.05)
        w_dv = _f32((hidden_size, h_kv * SCONV_KERNEL_SIZE), std=0.05)
        qkv_mega = pack_qkv_mega_int8(w_q, w_r, w_gate, w_sink)
        k_dyn_mega = pack_global_kv_dyn_mega_int8(w_k, w_dk)
        v_dyn_mega = pack_global_kv_dyn_mega_int8(w_v, w_dv)

    wk_sconv = _bf16((SCONV_KERNEL_SIZE, h_kv, HEAD_DIM), std=0.2)
    wv_sconv = _bf16((SCONV_KERNEL_SIZE, h_kv, HEAD_DIM), std=0.2)
    q_scale = jnp.asarray(1.0 + 0.1 * rng.normal(size=(h_q, HEAD_DIM)), dtype=jnp.bfloat16)
    r_scale = jnp.asarray(1.0 + 0.1 * rng.normal(size=(h_q, D_REL)), dtype=jnp.bfloat16)
    aligned_prol = (
        prepare_aligned_prologue_weights(wk_sconv, wv_sconv, q_scale, r_scale)
        if use_aligned_prologue
        else None
    )

    rel_proj = _bf16((D_REL, REL_EXTENT), std=0.15)
    rel_proj_rev_pad = prepare_rel_proj_rev_padded(rel_proj)

    w_o_int8 = quantize_dense_int8(_f32((h_q * HEAD_DIM, hidden_size)))
    gate_3bit = quantize_pack_3bit_tpu(
        rng.normal(0.0, 0.04, size=(e_local, hidden_size, intermediate_size))
    )
    up_3bit = quantize_pack_3bit_tpu(
        rng.normal(0.0, 0.04, size=(e_local, hidden_size, intermediate_size))
    )
    down_4bit_g32 = quantize_pack_4bit_g32_tpu(
        rng.normal(0.0, 0.04, size=(e_local, intermediate_size, hidden_size))
    )

    return Inkling2V2LayerWeights(
        attn_res_q=jnp.asarray(
            rng.normal(0.0, 0.2 * q_scale_inv, size=(n_attn_in, hidden_size)),
            dtype=jnp.bfloat16,
        ),
        attn_norm_w=jnp.asarray(
            1.0 + 0.1 * rng.normal(size=(n_attn_in, hidden_size)), dtype=jnp.bfloat16
        ),
        qkv_mega_int8=qkv_mega,
        k_dyn_mega_int8=k_dyn_mega,
        v_dyn_mega_int8=v_dyn_mega,
        wk_sconv=wk_sconv,
        wv_sconv=wv_sconv,
        q_scale=q_scale,
        r_scale=r_scale,
        aligned_prologue=aligned_prol,
        rel_logits_proj=rel_proj,
        rel_proj_rev_pad=rel_proj_rev_pad,
        w_o_int8=w_o_int8,
        attn_sconv_w=_bf16((SCONV_KERNEL_SIZE, hidden_size), std=0.2),
        mlp_res_q=jnp.asarray(
            rng.normal(0.0, 0.2 * q_scale_inv, size=(hidden_size,)), dtype=jnp.bfloat16
        ),
        mlp_norm_w=jnp.asarray(
            1.0 + 0.1 * rng.normal(size=(hidden_size,)), dtype=jnp.bfloat16
        ),
        router_w=_bf16((hidden_size, e_total), std=0.25),
        router_bias=jnp.asarray(rng.normal(0.0, 0.5, size=(e_total,)), dtype=jnp.float32),
        gate_3bit=gate_3bit,
        up_3bit=up_3bit,
        down_4bit_g32=down_4bit_g32,
        mlp_sconv_w=_bf16((SCONV_KERNEL_SIZE, hidden_size), std=0.2),
    )


def make_abstract_v2_layer_weights(
    *,
    hidden_size: int = HIDDEN_SIZE,
    intermediate_size: int = INTERMEDIATE_SIZE,
    h_q: int = Q_HEADS_PER_CHIP,
    h_kv: int = KV_HEADS_PER_CHIP,
    e_total: int = N_ROUTED_EXPERTS,
    e_local: int = EXPERTS_PER_CHIP,
    is_local: bool = True,
    use_aligned_prologue: bool = True,
    tp_scale_sharded: int = 1,
) -> Inkling2V2LayerWeights:
    """Create abstract ShapeDtypeStruct v2 weights for $0 TPU `v5p` AOT compilation.

    Pass `tp_scale_sharded = 4` to build full 4-chip global shapes for `make_v5p4_sharded_decode_step`.
    """
    n_attn_in = 1 if is_local else 3
    num_kp_gu = hidden_size // GATE_UP_K_SUPER_TILE
    num_kp_dn = intermediate_size // DOWN_K_TILE
    s = jax.ShapeDtypeStruct
    tp = int(tp_scale_sharded)

    if is_local:
        n_mega = local_qkv_mega_layout(h_q=h_q, h_kv=h_kv).padded_cols
        k_dyn_mega = None
        v_dyn_mega = None
    else:
        n_mega = global_q_mega_layout(h_q=h_q).padded_cols
        n_kvd = global_kv_dyn_mega_layout(h_kv=h_kv).padded_cols
        k_dyn_mega = PackedMegaQKVInt8(
            w_i8=s((hidden_size, tp * n_kvd), jnp.int8),
            scales=s((tp * n_kvd,), jnp.float32),
        )
        v_dyn_mega = PackedMegaQKVInt8(
            w_i8=s((hidden_size, tp * n_kvd), jnp.int8),
            scales=s((tp * n_kvd,), jnp.float32),
        )

    wk_rows_pad = ((SCONV_KERNEL_SIZE * h_kv + 7) // 8) * 8
    h_q_pad = ((h_q + 7) // 8) * 8
    aligned_prol = (
        AlignedPrologueWeights(
            wk_aligned=s((tp * wk_rows_pad, HEAD_DIM), jnp.float32),
            wv_aligned=s((tp * wk_rows_pad, HEAD_DIM), jnp.float32),
            q_scale_aligned=s((tp * h_q_pad, HEAD_DIM), jnp.float32),
            r_scale_aligned=s((tp * h_q_pad, D_REL), jnp.float32),
        )
        if use_aligned_prologue
        else None
    )

    e_shape = tp * e_local
    return Inkling2V2LayerWeights(
        attn_res_q=s((n_attn_in, hidden_size), jnp.bfloat16),
        attn_norm_w=s((n_attn_in, hidden_size), jnp.bfloat16),
        qkv_mega_int8=PackedMegaQKVInt8(
            w_i8=s((hidden_size, tp * n_mega), jnp.int8),
            scales=s((tp * n_mega,), jnp.float32),
        ),
        k_dyn_mega_int8=k_dyn_mega,
        v_dyn_mega_int8=v_dyn_mega,
        wk_sconv=s((SCONV_KERNEL_SIZE, tp * h_kv, HEAD_DIM), jnp.bfloat16),
        wv_sconv=s((SCONV_KERNEL_SIZE, tp * h_kv, HEAD_DIM), jnp.bfloat16),
        q_scale=s((tp * h_q, HEAD_DIM), jnp.bfloat16),
        r_scale=s((tp * h_q, D_REL), jnp.bfloat16),
        aligned_prologue=aligned_prol,
        rel_logits_proj=None,
        rel_proj_rev_pad=s((D_REL, REL_PROJ_ALIGNED_COLS), jnp.bfloat16),
        w_o_int8=QuantizedDenseInt8(
            w_i8=s((tp * h_q * HEAD_DIM, hidden_size), jnp.int8),
            scales=s((tp * hidden_size,), jnp.float32),
        ),
        attn_sconv_w=s((SCONV_KERNEL_SIZE, hidden_size), jnp.bfloat16),
        mlp_res_q=s((hidden_size,), jnp.bfloat16),
        mlp_norm_w=s((hidden_size,), jnp.bfloat16),
        router_w=s((hidden_size, e_total), jnp.bfloat16),
        router_bias=s((e_total,), jnp.float32),
        gate_3bit=Packed3BitWeights(
            lo2=s((e_shape, num_kp_gu, 32, intermediate_size), jnp.uint32),
            hi1=s((e_shape, num_kp_gu, 16, intermediate_size), jnp.uint32),
            scales=s((e_shape, num_kp_gu, 16, intermediate_size), jnp.bfloat16),
        ),
        up_3bit=Packed3BitWeights(
            lo2=s((e_shape, num_kp_gu, 32, intermediate_size), jnp.uint32),
            hi1=s((e_shape, num_kp_gu, 16, intermediate_size), jnp.uint32),
            scales=s((e_shape, num_kp_gu, 16, intermediate_size), jnp.bfloat16),
        ),
        down_4bit_g32=Packed4BitG32Weights(
            q4=s((e_shape, num_kp_dn, 32, hidden_size), jnp.uint32),
            scales_u32=s((e_shape, num_kp_dn, G32_GROUPS_PER_TILE, hidden_size // 2), jnp.uint32),
        ),
        mlp_sconv_w=s((SCONV_KERNEL_SIZE, hidden_size), jnp.bfloat16),
    )


def make_random_v2_layer_state(
    seq_lens_list: list[int],
    *,
    hidden_size: int = HIDDEN_SIZE,
    h_kv: int = KV_HEADS_PER_CHIP,
    is_local: bool = True,
    global_kv_mode: str = "int8_splitk",
    ring_pages: int = RING_PAGES,
    max_pages: int | None = None,
    seed: int = 1,
) -> Inkling2V2LayerState:
    """Create concrete v2 compressed decode state (O(1) SWA ring or global INT8/FWHT-INT4/K8V4)."""
    _validate_global_kv_mode(global_kv_mode)
    rng = np.random.default_rng(seed)
    b_sz = len(seq_lens_list)

    if is_local:
        if ring_pages < RING_PAGES:
            raise ValueError(f"ring_pages must be >= {RING_PAGES}, got {ring_pages}")
        table_pages = ring_pages
    else:
        min_pages = max(1, (max(seq_lens_list) + PAGE_SIZE - 1) // PAGE_SIZE)
        table_pages = min_pages if max_pages is None else max(max_pages, min_pages)

    num_pages = b_sz * table_pages
    k_bf16 = jnp.asarray(
        rng.normal(0.0, 0.4, size=(num_pages, h_kv, PAGE_SIZE, HEAD_DIM)),
        dtype=jnp.bfloat16,
    )
    v_bf16 = jnp.asarray(
        rng.normal(0.0, 0.4, size=(num_pages, h_kv, PAGE_SIZE, HEAD_DIM)),
        dtype=jnp.bfloat16,
    )
    k_i8, k_sc, v_i8, v_sc = quantize_kv_int8(k_bf16, v_bf16)
    block_tables = jnp.asarray(
        rng.permutation(num_pages).astype(np.int32).reshape(b_sz, table_pages),
        dtype=jnp.int32,
    )

    k_far_i4 = k_far_sc = v_far_i4 = v_far_sc = k_far_i8 = block_tables_far = None
    if not is_local and global_kv_mode == "adaptive_fwht_int4":
        k_far_i4, k_far_sc, v_far_i4, v_far_sc = evict_int8_page_to_fwht_int4(
            k_i8, k_sc, v_i8, v_sc, rotate_k=True, rotate_v=True
        )
    elif not is_local and global_kv_mode == "adaptive_k8v4":
        v_far_i4, v_far_sc = evict_v_int8_page_to_fwht_int4(v_i8, v_sc, rotate_v=True)

    return Inkling2V2LayerState(
        k_cache_i8=k_i8,
        k_scales=k_sc,
        v_cache_i8=v_i8,
        v_scales=v_sc,
        conv_state_k=jnp.asarray(
            rng.normal(0.0, 0.4, size=(SCONV_KERNEL_SIZE - 1, b_sz, h_kv, HEAD_DIM)),
            dtype=jnp.bfloat16,
        ),
        conv_state_v=jnp.asarray(
            rng.normal(0.0, 0.4, size=(SCONV_KERNEL_SIZE - 1, b_sz, h_kv, HEAD_DIM)),
            dtype=jnp.bfloat16,
        ),
        attn_sconv_state=jnp.asarray(
            rng.normal(0.0, 0.4, size=(SCONV_KERNEL_SIZE - 1, b_sz, hidden_size)),
            dtype=jnp.bfloat16,
        ),
        mlp_sconv_state=jnp.asarray(
            rng.normal(0.0, 0.4, size=(SCONV_KERNEL_SIZE - 1, b_sz, hidden_size)),
            dtype=jnp.bfloat16,
        ),
        block_tables=block_tables,
        seq_lens=jnp.asarray(seq_lens_list, dtype=jnp.int32),
        k_far_i4=k_far_i4,
        k_far_scales=k_far_sc,
        v_far_i4=v_far_i4,
        v_far_scales=v_far_sc,
        k_far_i8=k_far_i8,
        block_tables_far=block_tables_far,
    )


def make_abstract_v2_layer_state(
    *,
    batch_size: int = 16,
    hidden_size: int = HIDDEN_SIZE,
    h_kv: int = KV_HEADS_PER_CHIP,
    is_local: bool = True,
    global_kv_mode: str = "int8_splitk",
    ring_pages: int = RING_PAGES,
    max_pages: int = 2560,
    num_near_pages: int | None = None,
    num_far_pages: int | None = None,
    tp_scale_sharded: int = 1,
) -> Inkling2V2LayerState:
    """Create abstract ShapeDtypeStruct v2 layer state for $0 TPU `v5p` AOT (incl. 291K!)."""
    _validate_global_kv_mode(global_kv_mode)
    s = jax.ShapeDtypeStruct
    tp = int(tp_scale_sharded)
    h_kv_tot = tp * h_kv

    if is_local:
        table_pages = ring_pages
        n_near = batch_size * ring_pages if num_near_pages is None else num_near_pages
        k_far_i4 = k_far_sc = v_far_i4 = v_far_sc = k_far_i8 = block_tables_far = None
    else:
        table_pages = max_pages
        n_far = batch_size * max_pages if num_far_pages is None else num_far_pages
        if global_kv_mode == "int8_splitk":
            n_near = n_far if num_near_pages is None else num_near_pages
            k_far_i4 = k_far_sc = v_far_i4 = v_far_sc = k_far_i8 = block_tables_far = None
        elif global_kv_mode == "adaptive_fwht_int4":
            # Only active near window (<= 9 pages/seq + eviction headroom) sits in INT8 pool!
            n_near = (
                min(n_far, batch_size * 16) if num_near_pages is None else num_near_pages
            )
            k_far_i4 = s((n_far, h_kv_tot, INT4_PACKED_ROWS, HEAD_DIM), jnp.uint32)
            k_far_sc = s((n_far, h_kv_tot, PAGE_SIZE), jnp.float32)
            v_far_i4 = s((n_far, h_kv_tot, INT4_PACKED_ROWS, HEAD_DIM), jnp.uint32)
            v_far_sc = s((n_far, h_kv_tot, PAGE_SIZE), jnp.float32)
            k_far_i8 = None
            block_tables_far = None
        else:  # "adaptive_k8v4"
            n_near = n_far if num_near_pages is None else num_near_pages
            k_far_i4 = None
            k_far_sc = None
            v_far_i4 = s((n_far, h_kv_tot, INT4_PACKED_ROWS, HEAD_DIM), jnp.uint32)
            v_far_sc = s((n_far, h_kv_tot, PAGE_SIZE), jnp.float32)
            k_far_i8 = None
            block_tables_far = None

    return Inkling2V2LayerState(
        k_cache_i8=s((n_near, h_kv_tot, PAGE_SIZE, HEAD_DIM), jnp.int8),
        k_scales=s((n_near, h_kv_tot, PAGE_SIZE), jnp.float32),
        v_cache_i8=s((n_near, h_kv_tot, PAGE_SIZE, HEAD_DIM), jnp.int8),
        v_scales=s((n_near, h_kv_tot, PAGE_SIZE), jnp.float32),
        conv_state_k=s((SCONV_KERNEL_SIZE - 1, batch_size, h_kv_tot, HEAD_DIM), jnp.bfloat16),
        conv_state_v=s((SCONV_KERNEL_SIZE - 1, batch_size, h_kv_tot, HEAD_DIM), jnp.bfloat16),
        attn_sconv_state=s((SCONV_KERNEL_SIZE - 1, batch_size, hidden_size), jnp.bfloat16),
        mlp_sconv_state=s((SCONV_KERNEL_SIZE - 1, batch_size, hidden_size), jnp.bfloat16),
        block_tables=s((batch_size, table_pages), jnp.int32),
        seq_lens=s((batch_size,), jnp.int32),
        k_far_i4=k_far_i4,
        k_far_scales=k_far_sc,
        v_far_i4=v_far_i4,
        v_far_scales=v_far_sc,
        k_far_i8=k_far_i8,
        block_tables_far=block_tables_far,
    )


def make_random_model_weights(
    config: Inkling2ModelConfig,
    *,
    use_aligned_prologue: bool = True,
    seed: int = 0,
) -> Inkling2ModelWeights:
    """Build concrete compressed v2 model weights for one chip (supports 6L, 12L, or 48L)."""
    rng = np.random.default_rng(seed)
    d = config.hidden_size
    v_local = config.vocab_per_chip
    q_scale_inv = d**-0.5

    layers = tuple(
        make_random_v2_layer_weights(
            hidden_size=d,
            intermediate_size=config.intermediate_size,
            h_q=config.q_heads_per_chip,
            h_kv=config.kv_heads_per_chip,
            e_total=config.n_routed_experts,
            e_local=config.experts_per_chip,
            is_local=config.is_local_layer(i),
            use_aligned_prologue=use_aligned_prologue,
            seed=seed + 1000 + i * 17,
        )
        for i in range(config.num_layers)
    )
    return Inkling2ModelWeights(
        embed_tokens=jnp.asarray(rng.normal(0.0, 0.3, size=(v_local, d)), dtype=jnp.bfloat16),
        embed_norm_w=jnp.asarray(1.0 + 0.1 * rng.normal(size=(d,)), dtype=jnp.bfloat16),
        layers=layers,
        output_res_query=jnp.asarray(
            rng.normal(0.0, 0.2 * q_scale_inv, size=(d,)), dtype=jnp.bfloat16
        ),
        output_norm_w=jnp.asarray(1.0 + 0.1 * rng.normal(size=(d,)), dtype=jnp.bfloat16),
        lm_head_int8=pack_dense_int8_padded(
            rng.normal(0.0, 0.05, size=(d, v_local)).astype(np.float32)
        ),
    )


def make_random_model_state(
    config: Inkling2ModelConfig,
    seq_lens_list: list[int],
    *,
    ring_pages: int = RING_PAGES,
    max_pages: int | None = None,
    seed: int = 100,
) -> Inkling2ModelState:
    """Build concrete compressed v2 per-layer KV + short-conv state across all model layers."""
    layers = tuple(
        make_random_v2_layer_state(
            seq_lens_list,
            hidden_size=config.hidden_size,
            h_kv=config.kv_heads_per_chip,
            is_local=config.is_local_layer(i),
            global_kv_mode=config.global_kv_mode,
            ring_pages=ring_pages,
            max_pages=max_pages,
            seed=seed + i * 31,
        )
        for i in range(config.num_layers)
    )
    return Inkling2ModelState(layers=layers)


def make_abstract_model_weights(
    config: Inkling2ModelConfig,
    *,
    use_aligned_prologue: bool = True,
    tp_scale_sharded: int = 1,
) -> Inkling2ModelWeights:
    """Build abstract ShapeDtypeStruct model weights for single-chip or 4-chip v5p AOT."""
    s = jax.ShapeDtypeStruct
    tp = int(tp_scale_sharded)
    d = config.hidden_size
    v_local = config.vocab_per_chip
    v_pad = config.vocab_pad_per_chip
    layers = tuple(
        make_abstract_v2_layer_weights(
            hidden_size=d,
            intermediate_size=config.intermediate_size,
            h_q=config.q_heads_per_chip,
            h_kv=config.kv_heads_per_chip,
            e_total=config.n_routed_experts,
            e_local=config.experts_per_chip,
            is_local=config.is_local_layer(i),
            use_aligned_prologue=use_aligned_prologue,
            tp_scale_sharded=tp,
        )
        for i in range(config.num_layers)
    )
    return Inkling2ModelWeights(
        embed_tokens=s((tp * v_local, d), jnp.bfloat16),
        embed_norm_w=s((d,), jnp.bfloat16),
        layers=layers,
        output_res_query=s((d,), jnp.bfloat16),
        output_norm_w=s((d,), jnp.bfloat16),
        lm_head_int8=QuantizedDenseInt8(
            w_i8=s((d, tp * v_pad), jnp.int8),
            scales=s((tp * v_pad,), jnp.float32),
        ),
    )


def make_abstract_model_state(
    config: Inkling2ModelConfig,
    *,
    batch_size: int = 16,
    ring_pages: int = RING_PAGES,
    max_pages: int = 2560,
    tp_scale_sharded: int = 1,
) -> Inkling2ModelState:
    """Build abstract ShapeDtypeStruct model state for single-chip or 4-chip v5p AOT."""
    layers = tuple(
        make_abstract_v2_layer_state(
            batch_size=batch_size,
            hidden_size=config.hidden_size,
            h_kv=config.kv_heads_per_chip,
            is_local=config.is_local_layer(i),
            global_kv_mode=config.global_kv_mode,
            ring_pages=ring_pages,
            max_pages=max_pages,
            tp_scale_sharded=tp_scale_sharded,
        )
        for i in range(config.num_layers)
    )
    return Inkling2ModelState(layers=layers)


# ---------------------------------------------------------------------------
# Full 48-Layer + LM-Head + ICI 291K Roofline on 4x TPU v5p-8 (v1 vs v2)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FullModelVariantRoofline:
    """48-layer + LM-head + ICI decode budget for one stack configuration on 4x TPU v5p-8."""

    variant: str
    batch_size: int
    ctx_len: int
    active_experts_per_chip: float
    matmul_launches_per_step: int
    launches_saved_vs_v1: int
    local_layer_us: float
    global_layer_us: float
    global_kv_attn_us_per_layer: float
    dense_attn_us_per_local_layer: float
    moe_down_us_per_layer: float
    lm_head_us: float
    final_attn_res_us: float
    total_hbm_mxu_ms: float
    ici_ms: float
    total_step_ms: float
    tok_s_per_user: float
    tok_s_aggregate: float
    speedup_vs_v1: float
    kv_session_gib_per_chip: float
    free_kv_gib_per_chip: float
    max_concurrent_sessions: int
    fits_batch_in_hbm3: bool


@dataclass(frozen=True)
class FullModel291KBatchRow:
    """Side-by-side v1 vs v2 (INT8 / K8V4 / Adaptive FWHT-INT4) roofline at one batch size."""

    batch_size: int
    active_experts_per_chip: float
    v1_bf16: FullModelVariantRoofline
    v2_int8: FullModelVariantRoofline
    v2_k8v4: FullModelVariantRoofline
    v2_fwht_int4: FullModelVariantRoofline


@dataclass(frozen=True)
class FullModel291KRooflineReport:
    """Complete 48-layer + LM-head + ICI 291K decode comparison on 4-chip TPU `v5p-8`."""

    ctx_len: int
    swa_ring_pages: int
    rows: tuple[FullModel291KBatchRow, ...]

    def summary(self) -> str:
        b0 = self.rows[0]
        lines = [
            f"=== Inkling 2 Small Full 48-Layer + LM-Head + ICI Decode Roofline on 4x TPU v5p-8 @ ctx={self.ctx_len:,} ===",
            f"  Hardware: 4x TPU v5p (380 GiB HBM3, {V5P_HBM_GB_S_PER_CHIP:.0f} GB/s/chip = 11.06 TB/s agg, 459 BF16 TFLOPS/chip)",
            f"  Fused INT8 Mega-GEMM launch reduction: {b0.v1_bf16.matmul_launches_per_step} -> "
            f"{b0.v2_int8.matmul_launches_per_step} attn proj launches/step "
            f"(-{b0.v2_int8.launches_saved_vs_v1} launches/step across 48 layers!)",
            f"  291K Session Capacity (4x v5p-8 HBM3, O(1) {self.swa_ring_pages}-page SWA ring):",
            f"    v1 BF16 (5.0b down + BF16 dense/KV):        "
            f"{b0.v1_bf16.kv_session_gib_per_chip:.2f} GiB/chip/sess -> "
            f"{b0.v1_bf16.max_concurrent_sessions:2d} max sessions ({b0.v1_bf16.free_kv_gib_per_chip:.2f} GiB/chip free)",
            f"    v2 INT8 (4.5b down + INT8 Mega + INT8 KV):  "
            f"{b0.v2_int8.kv_session_gib_per_chip:.2f} GiB/chip/sess -> "
            f"{b0.v2_int8.max_concurrent_sessions:2d} max sessions ({b0.v2_int8.free_kv_gib_per_chip:.2f} GiB/chip free)",
            f"    v2 K8V4 (4.5b down + INT8 Mega + K8V4 KV):  "
            f"{b0.v2_k8v4.kv_session_gib_per_chip:.2f} GiB/chip/sess -> "
            f"{b0.v2_k8v4.max_concurrent_sessions:2d} max sessions ({b0.v2_k8v4.free_kv_gib_per_chip:.2f} GiB/chip free)",
            f"    v2 FWHT-INT4 (4.5b + INT8 Mega + INT4 far): "
            f"{b0.v2_fwht_int4.kv_session_gib_per_chip:.2f} GiB/chip/sess -> "
            f"{b0.v2_fwht_int4.max_concurrent_sessions:2d} max sessions ({b0.v2_fwht_int4.free_kv_gib_per_chip:.2f} GiB/chip free)",
            "",
            f"  {'Batch':>5s} | {'Variant':<16s} | {'Step ms':>8s} | {'tok/s/u':>8s} | {'Agg tok/s':>10s} | "
            f"{'Speedup':>7s} | {'8xGlob KV':>9s} | {'LM Head':>8s} | {'Fits?':>5s}",
            "  " + "-" * 98,
        ]
        for row in self.rows:
            for v in (row.v1_bf16, row.v2_int8, row.v2_k8v4, row.v2_fwht_int4):
                glob_kv_ms = (8 * v.global_kv_attn_us_per_layer) / 1000.0
                fit_str = "YES" if v.fits_batch_in_hbm3 else f"NO({v.max_concurrent_sessions})"
                lines.append(
                    f"  B={row.batch_size:<3d} | {v.variant:<16s} | {v.total_step_ms:8.2f} | "
                    f"{v.tok_s_per_user:8.1f} | {v.tok_s_aggregate:10.1f} | "
                    f"{v.speedup_vs_v1:6.2f}x | {glob_kv_ms:6.2f} ms | {v.lm_head_us:5.1f} us | {fit_str:>5s}"
                )
            lines.append("  " + "-" * 98)
        return "\n".join(lines)


def _eval_full_model_variant(
    *,
    variant: str,
    batch_size: int,
    ctx_len: int,
    active_experts_per_chip: float,
    down_bpw: float,
    use_v2_int8_mega: bool,
    local_kv_bytes_per_ht: int,
    far_kv_bytes_per_ht: int,
    near_kv_bytes_per_ht: int,
    free_kv_gib_per_chip: float,
    swa_ring_pages: int,
    ici_allreduce_us: float,
    v1_ref_step_ms: float | None = None,
) -> FullModelVariantRoofline:
    b = batch_size
    d = HIDDEN_SIZE
    inter = INTERMEDIATE_SIZE
    hq = Q_HEADS_PER_CHIP
    hkv = KV_HEADS_PER_CHIP
    hd = HEAD_DIM
    d_rel = D_REL
    w = SCONV_KERNEL_SIZE
    n_global = len(GLOBAL_LAYER_IDS)
    n_local = len(LOCAL_LAYER_IDS)
    v_local = VOCAB_SIZE // V5P_NUM_CHIPS
    v_local_pad = align_cols_up(v_local, MEGA_COL_ALIGN)

    def _stage(flops: int, nbytes: int) -> RooflineResult:
        return roofline_report(int(flops), int(nbytes), target="v5p")

    # 1. Block AttnRes (#1 + #2) — 2 calls local, 4 calls global (avg_n_stack = 4.5)
    avg_n_stack = 4.5
    ar_bytes_1 = int(((avg_n_stack + 2.0) * b * d + 2 * d) * 2)
    ar_flops_1 = int(b * ((avg_n_stack + 1.0) * 6 * d + 4 * d))
    ar_local = _stage(2 * ar_flops_1, 2 * ar_bytes_1)
    ar_global = _stage(4 * ar_flops_1, 4 * ar_bytes_1)

    # 2. Dense Attention Projections (Q, R, Gate, Sink, K, V, [+dk/dv], O)
    o_cols = hq * hd
    if use_v2_int8_mega:
        # Local: ONE INT8 Mega-GEMM (4608->3840, x_q read ONCE!) + ONE INT8 O-proj (1536->4608)
        loc_n = LOCAL_QKV_MEGA_PADDED_COLS
        loc_w_bytes = (d * loc_n * 1 + loc_n * 4) + (o_cols * d * 1 + d * 4)
        loc_act_bytes = b * (d + loc_n + o_cols + d) * 2
        loc_flops = 2 * b * (d * loc_n + o_cols * d)
        dense_local = _stage(loc_flops, loc_w_bytes + loc_act_bytes)

        # Global: Q Mega (4608->3328) + K+dk Mega (4608->384) + V+dv Mega (4608->384) + O-proj
        gq_n = GLOBAL_Q_MEGA_PADDED_COLS
        gkv_n = GLOBAL_KV_DYN_PADDED_COLS
        glob_w_bytes = (
            (d * gq_n * 1 + gq_n * 4)
            + 2 * (d * gkv_n * 1 + gkv_n * 4)
            + (o_cols * d * 1 + d * 4)
        )
        glob_act_bytes = b * (3 * d + gq_n + 2 * gkv_n + o_cols + d) * 2
        glob_flops = 2 * b * (d * (gq_n + 2 * gkv_n) + o_cols * d)
        dense_global = _stage(glob_flops, glob_w_bytes + glob_act_bytes)

        # 40 local (1) + 8 global (3) = 64 attention input projection launches vs 304 in v1 (-240!)
        attn_proj_launches = n_local * 1 + n_global * 3
    else:
        # v1 BF16: 6 separate matmuls on local (x_q read 6x), 8 separate matmuls on global
        loc_in_cols = hq * hd + hq * d_rel + hq * hd + 2 * hkv * hd + hq
        loc_w_bytes = d * (loc_in_cols + o_cols) * 2
        loc_act_bytes = b * (6 * d + loc_in_cols + o_cols + d) * 2
        loc_flops = 2 * b * d * (loc_in_cols + o_cols)
        dense_local = _stage(loc_flops, loc_w_bytes + loc_act_bytes)

        glob_in_cols = loc_in_cols + 2 * hkv * w
        glob_w_bytes = d * (glob_in_cols + o_cols) * 2
        glob_act_bytes = b * (8 * d + glob_in_cols + o_cols + d) * 2
        glob_flops = 2 * b * d * (glob_in_cols + o_cols)
        dense_global = _stage(glob_flops, glob_w_bytes + glob_act_bytes)

        attn_proj_launches = n_local * 6 + n_global * 8

    # 3. Fused Attention Prologue
    prol_bytes = (
        2 * b * hq * (hd + d_rel) * 2
        + 4 * b * hkv * hd * 2
        + 4 * (w - 1) * b * hkv * hd * 2
        + 2 * w * hkv * hd * 2
        + hq * (hd + d_rel) * 2
        + b * 4
    )
    prol_flops = b * (hq * (4 * hd + 4 * d_rel) + hkv * hd * (2 * (3 * w + 5)))
    prol = _stage(prol_flops, prol_bytes)

    # 4. Paged Attention (local SWA window=1024; global ctx_len split into near 1024 + far)
    near_len = min(ctx_len, REL_EXTENT)
    far_len = max(0, ctx_len - near_len)
    attn_local_bytes = b * hkv * near_len * local_kv_bytes_per_ht + b * hq * hd * 4
    attn_local_flops = b * hq * (4 * near_len * hd + 2 * d_rel * near_len)
    attn_local = _stage(attn_local_flops, attn_local_bytes)

    attn_global_bytes = (
        b * hkv * (near_len * near_kv_bytes_per_ht + far_len * far_kv_bytes_per_ht)
        + b * hq * hd * 4
    )
    attn_global_flops = b * hq * (4 * ctx_len * hd + 2 * d_rel * near_len)
    attn_global = _stage(attn_global_flops, attn_global_bytes)

    # 5. Static layer_sconv (attn_sconv + mlp_sconv)
    sconv_bytes_1 = (9 * b * d + w * d) * 2 + b * 4
    sconv_flops_1 = b * d * (2 * w + 4)
    sconv_pair = _stage(2 * sconv_flops_1, 2 * sconv_bytes_1)

    # 6. MoE Router (4608 -> 384, BF16)
    router_bytes = d * N_ROUTED_EXPERTS * 2 + b * (d * 2 + N_ROUTED_EXPERTS * 4)
    router_flops = 2 * b * d * N_ROUTED_EXPERTS
    router = _stage(router_flops, router_bytes)

    # 7. MoE Experts (3.5-bpw gate+up + 5.0 or 4.5-bpw down)
    slot_m = max(16, ((b + 15) // 16) * 16)
    gu_w_bytes = int(2 * d * inter * 3.5 / 8.0)
    dn_w_bytes = int(inter * d * down_bpw / 8.0)
    moe_gu = _stage(
        int(active_experts_per_chip * 2 * (2 * slot_m * d * inter)),
        int(active_experts_per_chip * (gu_w_bytes + (slot_m * d + slot_m * inter) * 2)),
    )
    moe_dn = _stage(
        int(active_experts_per_chip * 2 * slot_m * inter * d),
        int(active_experts_per_chip * (dn_w_bytes + (slot_m * inter + slot_m * d) * 2 + slot_m * 4)),
    )

    local_us = (
        ar_local.floor_us
        + dense_local.floor_us
        + prol.floor_us
        + attn_local.floor_us
        + sconv_pair.floor_us
        + router.floor_us
        + moe_gu.floor_us
        + moe_dn.floor_us
    )
    global_us = (
        ar_global.floor_us
        + dense_global.floor_us
        + prol.floor_us
        + attn_global.floor_us
        + sconv_pair.floor_us
        + router.floor_us
        + moe_gu.floor_us
        + moe_dn.floor_us
    )

    # 8. Embedding + Final Block AttnRes (N_STACK=8) + Vocab-Sharded LM Head
    emb_us = _stage(b * 4 * d, b * 3 * d * 2 + d * 2).floor_us
    final_ar_us = _stage(
        b * (9 * 6 * d + 4 * d), int(((8 + 2) * b * d + 2 * d) * 2)
    ).floor_us
    if use_v2_int8_mega:
        lm_bytes = d * v_local_pad * 1 + v_local_pad * 4 + b * (d * 2 + v_local_pad * 4)
        lm_flops = 2 * b * d * v_local_pad
    else:
        lm_bytes = d * v_local * 2 + b * (d * 2 + v_local * 4)
        lm_flops = 2 * b * d * v_local
    lm_head_us = _stage(lm_flops, lm_bytes).floor_us

    total_hbm_mxu_ms = (
        n_local * local_us + n_global * global_us + emb_us + final_ar_us + lm_head_us
    ) / 1000.0

    # 9. 4-chip v5p-8 ICI collectives: 96 layer AllReduces + 1 embed AllReduce + 1 vocab AllGather
    # (TPU v5p 3D torus ICI ~900 GB/s bidirectional per chip; ring all-gather of B*V*4 bytes)
    vocab_ag_us = 5.0 + (b * VOCAB_SIZE * 4.0) / (400.0 * 1e9) * 1e6
    ici_ms = ((NUM_LAYERS * 2 + 1) * ici_allreduce_us + vocab_ag_us) / 1000.0
    total_step_ms = total_hbm_mxu_ms + ici_ms

    # 10. Per-session 291K KV HBM3 footprint & max concurrent sessions
    global_pages = math.ceil(ctx_len / PAGE_SIZE)
    global_tokens = global_pages * PAGE_SIZE
    near_pages = min(global_pages, math.ceil(REL_EXTENT / PAGE_SIZE) + 1)
    far_pages = max(0, global_pages - near_pages)
    swa_tokens = swa_ring_pages * PAGE_SIZE
    sess_bytes_chip = (
        n_global * hkv * (near_pages * PAGE_SIZE * near_kv_bytes_per_ht + far_pages * PAGE_SIZE * far_kv_bytes_per_ht)
        + n_local * hkv * swa_tokens * local_kv_bytes_per_ht
    )
    sess_gib = sess_bytes_chip / float(1024**3)
    max_sess = int(free_kv_gib_per_chip // sess_gib) if sess_gib > 0 else 0

    tok_u = 1000.0 / total_step_ms
    speedup = 1.0 if v1_ref_step_ms is None else (v1_ref_step_ms / total_step_ms)
    v1_launches = n_local * 6 + n_global * 8

    return FullModelVariantRoofline(
        variant=variant,
        batch_size=b,
        ctx_len=ctx_len,
        active_experts_per_chip=active_experts_per_chip,
        matmul_launches_per_step=attn_proj_launches,
        launches_saved_vs_v1=v1_launches - attn_proj_launches,
        local_layer_us=local_us,
        global_layer_us=global_us,
        global_kv_attn_us_per_layer=attn_global.floor_us,
        dense_attn_us_per_local_layer=dense_local.floor_us,
        moe_down_us_per_layer=moe_dn.floor_us,
        lm_head_us=lm_head_us,
        final_attn_res_us=final_ar_us,
        total_hbm_mxu_ms=total_hbm_mxu_ms,
        ici_ms=ici_ms,
        total_step_ms=total_step_ms,
        tok_s_per_user=tok_u,
        tok_s_aggregate=tok_u * b,
        speedup_vs_v1=speedup,
        kv_session_gib_per_chip=sess_gib,
        free_kv_gib_per_chip=free_kv_gib_per_chip,
        max_concurrent_sessions=max_sess,
        fits_batch_in_hbm3=(b <= max_sess),
    )


def full_model_291k_v5p8_roofline(
    *,
    ctx_len: int = 291_000,
    batch_sizes: tuple[int, ...] = (1, 4, 16, 32),
    swa_ring_pages: int = RING_PAGES,
    ici_allreduce_us: float = 5.0,
) -> FullModel291KRooflineReport:
    """Compute complete 48-layer + LM-head + ICI 291K decode budget on 4x TPU `v5p-8`.

    Compares:
      - `v1_bf16`:      5.0-bpw down + separate BF16 dense projections + BF16 KV + BF16 LM head
      - `v2_int8`:      4.5-bpw down + INT8 Mega-GEMM dense + O(1) SWA ring + INT8 Split-K KV
      - `v2_k8v4`:      4.5-bpw down + INT8 Mega-GEMM dense + O(1) SWA ring + Adaptive Near-INT8/Far-K8V4
      - `v2_fwht_int4`: 4.5-bpw down + INT8 Mega-GEMM dense + O(1) SWA ring + Adaptive Near-INT8/Far-FWHT-INT4
    """
    cap = plan_v5p4_291k_capacity(ctx_len=ctx_len, swa_ring_pages=swa_ring_pages)
    free_v1 = cap.baseline.free_kv_gib_per_chip
    free_v2 = cap.compressed.free_kv_gib_per_chip

    b_bf16 = KV_BYTES_PER_HEAD_TOKEN["bf16"]
    b_int8 = KV_BYTES_PER_HEAD_TOKEN["int8"]
    b_k8v4 = KV_BYTES_PER_HEAD_TOKEN["k8v4"]
    b_int4 = KV_BYTES_PER_HEAD_TOKEN["fwht_int4"]

    rows: list[FullModel291KBatchRow] = []
    for b in batch_sizes:
        active_exp = expected_active_experts_per_chip(b)
        v1 = _eval_full_model_variant(
            variant="v1 BF16/5.0b",
            batch_size=b,
            ctx_len=ctx_len,
            active_experts_per_chip=active_exp,
            down_bpw=5.0,
            use_v2_int8_mega=False,
            local_kv_bytes_per_ht=b_bf16,
            near_kv_bytes_per_ht=b_bf16,
            far_kv_bytes_per_ht=b_bf16,
            free_kv_gib_per_chip=free_v1,
            swa_ring_pages=swa_ring_pages,
            ici_allreduce_us=ici_allreduce_us,
        )
        v2_i8 = _eval_full_model_variant(
            variant="v2 INT8-SplitK",
            batch_size=b,
            ctx_len=ctx_len,
            active_experts_per_chip=active_exp,
            down_bpw=4.5,
            use_v2_int8_mega=True,
            local_kv_bytes_per_ht=b_int8,
            near_kv_bytes_per_ht=b_int8,
            far_kv_bytes_per_ht=b_int8,
            free_kv_gib_per_chip=free_v2,
            swa_ring_pages=swa_ring_pages,
            ici_allreduce_us=ici_allreduce_us,
            v1_ref_step_ms=v1.total_step_ms,
        )
        v2_k8v4 = _eval_full_model_variant(
            variant="v2 Adapt-K8V4",
            batch_size=b,
            ctx_len=ctx_len,
            active_experts_per_chip=active_exp,
            down_bpw=4.5,
            use_v2_int8_mega=True,
            local_kv_bytes_per_ht=b_int8,
            near_kv_bytes_per_ht=b_int8,
            far_kv_bytes_per_ht=b_k8v4,
            free_kv_gib_per_chip=free_v2,
            swa_ring_pages=swa_ring_pages,
            ici_allreduce_us=ici_allreduce_us,
            v1_ref_step_ms=v1.total_step_ms,
        )
        v2_i4 = _eval_full_model_variant(
            variant="v2 FWHT-INT4",
            batch_size=b,
            ctx_len=ctx_len,
            active_experts_per_chip=active_exp,
            down_bpw=4.5,
            use_v2_int8_mega=True,
            local_kv_bytes_per_ht=b_int8,
            near_kv_bytes_per_ht=b_int8,
            far_kv_bytes_per_ht=b_int4,
            free_kv_gib_per_chip=free_v2,
            swa_ring_pages=swa_ring_pages,
            ici_allreduce_us=ici_allreduce_us,
            v1_ref_step_ms=v1.total_step_ms,
        )
        rows.append(
            FullModel291KBatchRow(
                batch_size=b,
                active_experts_per_chip=active_exp,
                v1_bf16=v1,
                v2_int8=v2_i8,
                v2_k8v4=v2_k8v4,
                v2_fwht_int4=v2_i4,
            )
        )

    return FullModel291KRooflineReport(
        ctx_len=ctx_len,
        swa_ring_pages=swa_ring_pages,
        rows=tuple(rows),
    )


__all__ = [
    "FINAL_LOGIT_SOFTCAPPING",
    "GLOBAL_KV_MODES",
    "FullModel291KBatchRow",
    "FullModel291KRooflineReport",
    "FullModelVariantRoofline",
    "Inkling2DecodeOutput",
    "Inkling2Model",
    "Inkling2ModelConfig",
    "Inkling2ModelState",
    "Inkling2ModelWeights",
    "Inkling2V2LayerState",
    "Inkling2V2LayerWeights",
    "default_global_layer_ids",
    "default_target_layer_ids",
    "full_model_291k_v5p8_roofline",
    "inkling2_model_decode_pallas",
    "inkling2_model_decode_ref",
    "inkling2_v2_decode_layer_pallas",
    "inkling2_v2_decode_layer_ref",
    "make_abstract_model_state",
    "make_abstract_model_weights",
    "make_abstract_v2_layer_state",
    "make_abstract_v2_layer_weights",
    "make_random_model_state",
    "make_random_model_weights",
    "make_random_v2_layer_state",
    "make_random_v2_layer_weights",
    "make_v5p4_layer_state_pspec",
    "make_v5p4_layer_weights_pspec",
    "make_v5p4_sharded_decode_step",
    "make_v5p4_state_pspec",
    "make_v5p4_weights_pspec",
]
