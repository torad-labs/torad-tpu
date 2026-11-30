"""Inkling 2 Small DSpark 5-layer parallel draft model, recurrent Markov head, and loader.

Matches upstream `vllm/models/inkling2/nvidia/{dspark.py,ops/dspark.py}` and the
`thinkingmachines/Inkling-2-Small` checkpoint (`config.json` `mtp_config` + `mtp.safetensors`):

  - 5 dense transformer layers (`D=4608`, `I=18432` -> `4608/chip` at TP=4,
    `48Q/8KV` -> `12Q/2KV` per chip at TP=4, `head_dim=128`, dense SiLU MLP, NO MoE).
  - Hybrid attention: `local_layer_ids = (0, 1, 3, 4)` (`sliding_window_size = 1024`),
    layer `2` is the sole global layer (`is_local = False`).
  - Bidirectional (`is_causal = False`) block attention over `block_size = 8` tokens
    (`1` target-embedded anchor + `7` learned `mask_embed` tokens) attending to both
    DFlare-mixed target-feature context KV (`kv_proj_ctx` + `k_norm_ctx` + Neox RoPE)
    and the 8-token draft block itself (`qkv_proj` + `q_norm`/`k_norm` + Neox RoPE).
  - Recurrent `rnn_hidden` Markov head (`markov_rank = 256`):
      * FP64 folding of `hidden_out.{weight,bias}` into TP-local `lm_head` rows.
      * Precomputed FP32 `[hidden, f_rnn]` context projection for all 7 mask positions.
      * Exact 7-step bf16-rounded `markov_gate` recurrence + `add_softcap` (`30.0`)
        + vocab all-gather -> `draft_tokens (B, 7)`, `draft_logits (B, 7, V)`, `final_rnn_state (B, 256)`.
  - Pluggable `block_attn_fn` (defaulting to exact pure-JAX `dspark_block_decode_attention_ref`;
    ready for `dspark_block_decode_pallas` drop-in) and optional `use_int8_dense=True`
    using `dense_int8_linear_pallas` for the 5 dense layers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open
from safetensors.flax import save_file as save_safetensors_flax

from models.inkling2_small.kernels.compressed_weights import dense_int8_linear_pallas
from models.inkling2_small.ref.compressed_weights import (
    QuantizedDenseInt8,
    dense_int8_linear_ref,
    quantize_dense_int8,
)
from models.inkling2_small.ref.rel_paged_attention import PAGE_SIZE
from models.inkling2_small.spec import (
    HEAD_DIM,
    HIDDEN_SIZE,
    NUM_KV_HEADS,
    NUM_Q_HEADS,
    RMS_NORM_EPS,
    SLIDING_WINDOW_SIZE,
    UNPADDED_VOCAB_SIZE,
    V5P_NUM_CHIPS,
    VOCAB_SIZE,
)

# ---------------------------------------------------------------------------
# Inkling 2 Small DSpark constants (from config.json `mtp_config` & `text_config`)
# ---------------------------------------------------------------------------
DSPARK_NUM_LAYERS = 5
DSPARK_LOCAL_LAYER_IDS = (0, 1, 3, 4)
DSPARK_GLOBAL_LAYER_IDS = (2,)
DSPARK_INTERMEDIATE_SIZE = 18432
DSPARK_BLOCK_SIZE = 8
DSPARK_NUM_SPEC_TOKENS = DSPARK_BLOCK_SIZE - 1  # 7
DSPARK_MARKOV_RANK = 256
DSPARK_ROPE_THETA = 1_000_000.0
DSPARK_MAX_POSITION_EMBEDDINGS = 1_048_576
DSPARK_TARGET_LAYER_IDS = (5, 11, 17, 23, 29, 35, 41, 48)
DSPARK_FINAL_LOGIT_SOFTCAPPING = 30.0

DenseWeight = jax.Array | QuantizedDenseInt8


# ---------------------------------------------------------------------------
# Config & PyTree weight / state containers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DSparkConfig:
    """Configuration for Inkling 2 Small's 5-layer DSpark draft model."""

    hidden_size: int = HIDDEN_SIZE
    num_hidden_layers: int = DSPARK_NUM_LAYERS
    local_layer_ids: tuple[int, ...] = DSPARK_LOCAL_LAYER_IDS
    num_attention_heads: int = NUM_Q_HEADS
    num_key_value_heads: int = NUM_KV_HEADS
    head_dim: int = HEAD_DIM
    intermediate_size: int = DSPARK_INTERMEDIATE_SIZE
    sliding_window_size: int = SLIDING_WINDOW_SIZE
    block_size: int = DSPARK_BLOCK_SIZE
    is_causal: bool = False
    rms_norm_eps: float = RMS_NORM_EPS
    rope_theta: float = DSPARK_ROPE_THETA
    max_position_embeddings: int = DSPARK_MAX_POSITION_EMBEDDINGS
    markov_rank: int = DSPARK_MARKOV_RANK
    markov_head_type: str = "rnn_hidden"
    target_layer_ids: tuple[int, ...] = DSPARK_TARGET_LAYER_IDS
    vocab_size: int = VOCAB_SIZE
    unpadded_vocab_size: int = UNPADDED_VOCAB_SIZE
    final_logit_softcapping: float = DSPARK_FINAL_LOGIT_SOFTCAPPING

    @property
    def num_taps(self) -> int:
        return len(self.target_layer_ids)

    @property
    def num_speculative_tokens(self) -> int:
        return self.block_size - 1

    def is_local_layer(self, layer_idx: int) -> bool:
        return layer_idx in self.local_layer_ids

    def q_heads_per_chip(self, tp_size: int = V5P_NUM_CHIPS) -> int:
        if self.num_attention_heads % tp_size != 0:
            raise ValueError(
                f"num_attention_heads={self.num_attention_heads} not divisible by tp_size={tp_size}"
            )
        return self.num_attention_heads // tp_size

    def kv_heads_per_chip(self, tp_size: int = V5P_NUM_CHIPS) -> int:
        if self.num_key_value_heads % tp_size != 0:
            raise ValueError(
                f"num_key_value_heads={self.num_key_value_heads} not divisible by tp_size={tp_size}"
            )
        return self.num_key_value_heads // tp_size

    def intermediate_per_chip(self, tp_size: int = V5P_NUM_CHIPS) -> int:
        if self.intermediate_size % tp_size != 0:
            raise ValueError(
                f"intermediate_size={self.intermediate_size} not divisible by tp_size={tp_size}"
            )
        return self.intermediate_size // tp_size

    def vocab_per_chip(self, tp_size: int = V5P_NUM_CHIPS) -> int:
        if self.vocab_size % tp_size != 0:
            raise ValueError(
                f"vocab_size={self.vocab_size} not divisible by tp_size={tp_size}"
            )
        return self.vocab_size // tp_size


class DSparkLayerWeights(NamedTuple):
    """Per-chip (TP shard) weights for one Inkling 2 DSpark dense transformer layer.

    Matrix weights are stored in JAX right-multiply `(K, N)` layout:
      - `w_qkv`:     `(D, q_loc + 2 * kv_loc)` bf16 or `QuantizedDenseInt8`
      - `w_kv_ctx`:  `(D, 2 * kv_loc)` bf16 or `QuantizedDenseInt8`
      - `w_o`:       `(q_loc, D)` bf16 or `QuantizedDenseInt8` (row-parallel)
      - `w_gate_up`: `(D, 2 * I_loc)` bf16 or `QuantizedDenseInt8`
      - `w_down`:    `(I_loc, D)` bf16 or `QuantizedDenseInt8` (row-parallel)
    """

    input_layernorm_w: jax.Array           # (D,) bf16
    post_attention_layernorm_w: jax.Array  # (D,) bf16
    dflare_norm_w: jax.Array               # (D,) bf16
    q_norm_w: jax.Array                    # (head_dim,) bf16
    k_norm_w: jax.Array                    # (head_dim,) bf16
    k_norm_ctx_w: jax.Array                # (head_dim,) bf16
    w_qkv: DenseWeight                     # (D, q_loc + 2 * kv_loc)
    w_kv_ctx: DenseWeight                  # (D, 2 * kv_loc)
    w_o: DenseWeight                       # (q_loc, D)
    w_gate_up: DenseWeight                 # (D, 2 * I_loc)
    w_down: DenseWeight                    # (I_loc, D)


class DSparkMarkovWeights(NamedTuple):
    """Weights for Inkling 2's recurrent (`rnn_hidden`) Markov head on one TPU chip.

    `rnn_proj.weight` (`(3*r, 2*r + 2*D)` in `mtp.safetensors`) is stored pre-split and
    transposed into `(2*r, 3*r)` for the recurrent step and `(2*D, 3*r)` for the
    parallel `[hidden, f_rnn]` context projection.
    """

    markov_w1: jax.Array        # (V, r) bf16 (replicated)
    rnn_proj_step_w: jax.Array  # (2 * r, 3 * r) bf16 (replicated)
    rnn_proj_ctx_w: jax.Array   # (2 * D, 3 * r) bf16 (replicated)
    rnn_bias: jax.Array         # (3 * r,) f32 (replicated)
    hidden_out_w: jax.Array     # (D, r) bf16 (replicated; kept for re-folding)
    hidden_out_b: jax.Array     # (D,) bf16 (replicated; kept for re-folding)
    dflare_norm_w: jax.Array    # (D,) bf16 (replicated)
    fold_weight: jax.Array      # (V_loc, r) bf16 (TP vocab-sharded; FP64 folded)
    fold_bias: jax.Array        # (V_loc,) bf16 (TP vocab-sharded; FP64 folded)


class DSparkWeights(NamedTuple):
    """Complete per-chip weights for the 5-layer Inkling 2 DSpark draft model."""

    layers: tuple[DSparkLayerWeights, ...]  # length num_hidden_layers (5)
    norm_w: jax.Array                       # (D,) bf16
    fuse_weight: jax.Array                  # (num_layers + 1, num_taps) bf16
    fuse_alpha: jax.Array                   # (num_layers + 1, num_taps) f32 softmax(fuse_weight)
    mask_embed: jax.Array                   # (D,) bf16
    markov: DSparkMarkovWeights


class DSparkKVState(NamedTuple):
    """Per-chip paged BF16 KV cache state for all 5 DSpark draft layers."""

    k_caches: tuple[jax.Array, ...]  # 5x (num_pages, H_kv, PAGE_SIZE, HEAD_DIM) bf16
    v_caches: tuple[jax.Array, ...]  # 5x (num_pages, H_kv, PAGE_SIZE, HEAD_DIM) bf16
    block_tables: jax.Array          # (B, max_pages) int32
    context_seq_lens: jax.Array      # (B,) int32 (committed context KV tokens before block)


class DSparkDraftOutput(NamedTuple):
    """Outputs of one parallel 5-layer DSpark + 7-step Markov head drafting pass."""

    draft_tokens: jax.Array     # (B, block_size - 1) int32
    draft_logits: jax.Array     # (B, block_size - 1, V_out) bf16
    final_rnn_state: jax.Array  # (B, markov_rank) bf16
    kv_state: DSparkKVState     # updated KV caches (with block K/V written at tail)


# ---------------------------------------------------------------------------
# Exact DSpark primitives (matching `vllm/models/inkling2/nvidia/ops/dspark.py`)
# ---------------------------------------------------------------------------
def _round_bf16(x: jax.Array) -> jax.Array:
    """Round FP32 values to nearest-even bfloat16 and widen back to FP32."""
    return x.astype(jnp.bfloat16).astype(jnp.float32)


def rms_norm(
    x: jax.Array,
    weight: jax.Array,
    eps: float = RMS_NORM_EPS,
) -> jax.Array:
    """FP32 RMSNorm rounded once to bfloat16."""
    xf = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + jnp.float32(eps))
    return (xf * inv_rms * weight.astype(jnp.float32)).astype(jnp.bfloat16)


def _fused_add_rmsnorm(
    x: jax.Array,
    residual: jax.Array,
    weight: jax.Array,
    eps: float = RMS_NORM_EPS,
) -> tuple[jax.Array, jax.Array]:
    """`residual_new = bf16(residual + x)`, `normed = rmsnorm(residual_f32, weight, eps)`.

    Matches `flashinfer.norm.fused_add_rmsnorm` used in upstream `dspark.py` (normalizes
    from the unrounded FP32 sum while updating `residual` to bf16).
    """
    sum_f32 = residual.astype(jnp.float32) + x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(
        jnp.mean(sum_f32 * sum_f32, axis=-1, keepdims=True) + jnp.float32(eps)
    )
    normed = (sum_f32 * inv_rms * weight.astype(jnp.float32)).astype(jnp.bfloat16)
    return normed, sum_f32.astype(jnp.bfloat16)


def mix_rmsnorm(
    targets: jax.Array,
    alpha: jax.Array,
    weight: jax.Array,
    eps: float = RMS_NORM_EPS,
) -> jax.Array:
    """DFlare target-tap mixer + RMSNorm (exact match to `_mix_rmsnorm_kernel`).

    Args:
        targets: `(..., num_taps, hidden)` bf16/f32 target hidden states.
        alpha:   `(num_taps,)` f32 softmax mixing weights (`fuse_alpha[row]`).
        weight:  `(hidden,)` bf16/f32 RMSNorm scale (`dflare_norm.weight`).
        eps:     RMSNorm epsilon (`1e-6`).

    Returns:
        `(..., hidden)` tensor with `targets.dtype` (bf16).
    """
    taps = targets.shape[-2]
    if alpha.shape != (taps,):
        raise ValueError(f"alpha shape {alpha.shape} does not match targets taps={taps}")
    if weight.shape != (targets.shape[-1],):
        raise ValueError(
            f"weight shape {weight.shape} does not match hidden={targets.shape[-1]}"
        )
    t_f32 = targets.astype(jnp.float32)
    a_f32 = alpha.astype(jnp.float32)
    # Match sequential fp32 accumulation over taps in `_mix_rmsnorm_kernel`
    mixed = jnp.zeros(targets.shape[:-2] + (targets.shape[-1],), dtype=jnp.float32)
    for tap in range(taps):
        mixed = mixed + t_f32[..., tap, :] * a_f32[tap]
    inv_rms = jax.lax.rsqrt(
        jnp.mean(mixed * mixed, axis=-1, keepdims=True) + jnp.float32(eps)
    )
    out = mixed * inv_rms * weight.astype(jnp.float32)
    return out.astype(targets.dtype)


def silu_and_mul(gate_up: jax.Array) -> jax.Array:
    """Exact FP32 `silu(gate) * up` rounded once to bfloat16 (`_silu_and_mul_kernel`)."""
    half = gate_up.shape[-1] // 2
    gate = gate_up[..., :half].astype(jnp.float32)
    up = gate_up[..., half:].astype(jnp.float32)
    silu = gate / (jnp.float32(1.0) + jnp.exp(-gate))
    return (silu * up).astype(jnp.bfloat16)


def add_softcap(
    a: jax.Array,
    b: jax.Array,
    softcap: float = DSPARK_FINAL_LOGIT_SOFTCAPPING,
) -> jax.Array:
    """Exact bf16 `softcap * tanh(bf16(a + b) / softcap)` (`_add_softcap_kernel`)."""
    x_bf16 = (a.astype(jnp.float32) + b.astype(jnp.float32)).astype(jnp.bfloat16)
    if softcap is None or softcap <= 0.0:
        return x_bf16
    sc = jnp.float32(softcap)
    x = x_bf16.astype(jnp.float32)
    out = sc * jnp.tanh(x / sc)
    return out.astype(jnp.bfloat16)


def markov_gate(
    raw: jax.Array,
    state: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Exact bf16-rounded Markov RNN gate (`_markov_gate_kernel` in `ops/dspark.py`).

    Every intermediate op is rounded to nearest-even bfloat16 to match the reference
    implementation bit-for-bit:
      - `gate = bf16(raw[..., :r])`, `cand = bf16(raw[..., r:2r])`, `out = bf16(raw[..., 2r:3r])`
      - `gate = bf16(1.0 / (1.0 + exp(-gate)))`
      - `cand = bf16(tanh(cand))`
      - `keep = bf16(gate * state)`
      - `update = bf16(bf16(1.0 - gate) * cand)`
      - `new_state = bf16(keep + update)`
      - `latent = bf16(tanh(out))`
    """
    rank = state.shape[-1]
    if raw.shape[-1] != 3 * rank:
        raise ValueError(f"Expected raw last dim 3*rank={3 * rank}, got {raw.shape[-1]}")

    gate = _round_bf16(raw[..., :rank])
    cand = _round_bf16(raw[..., rank : 2 * rank])
    out = _round_bf16(raw[..., 2 * rank : 3 * rank])
    state_f32 = _round_bf16(state.astype(jnp.float32))

    gate = _round_bf16(jnp.float32(1.0) / (jnp.float32(1.0) + jnp.exp(-gate)))
    cand = _round_bf16(jnp.tanh(cand))
    keep = _round_bf16(gate * state_f32)
    one_minus_gate = _round_bf16(jnp.float32(1.0) - gate)
    update = _round_bf16(one_minus_gate * cand)

    new_state = (keep + update).astype(jnp.bfloat16)
    latent = jnp.tanh(out).astype(jnp.bfloat16)
    return new_state, latent


def apply_neox_rope(
    x: jax.Array,
    positions: jax.Array,
    *,
    rope_theta: float = DSPARK_ROPE_THETA,
    cos_sin_cache: jax.Array | None = None,
) -> jax.Array:
    """Apply Neox (split-half) RoPE in FP32 and cast output to bfloat16.

    Args:
        x:         `(..., H, head_dim)` bf16/f32.
        positions: `(...,)` int32 matching `x.shape[:-2]`.
        rope_theta: RoPE base frequency (`1_000_000.0`).
        cos_sin_cache: Optional precomputed `(max_pos, head_dim)` f32 `[cos | sin]` table.
    """
    head_dim = x.shape[-1]
    half = head_dim // 2
    if cos_sin_cache is not None:
        cs = cos_sin_cache[positions].astype(jnp.float32)  # (..., head_dim)
        cos = cs[..., :half][..., None, :]
        sin = cs[..., half:][..., None, :]
    else:
        inv_freq = jnp.float32(1.0) / (
            jnp.float32(rope_theta)
            ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / jnp.float32(head_dim))
        )
        angles = positions.astype(jnp.float32)[..., None] * inv_freq  # (..., half)
        cos = jnp.cos(angles)[..., None, :]
        sin = jnp.sin(angles)[..., None, :]

    x1 = x[..., :half].astype(jnp.float32)
    x2 = x[..., half:].astype(jnp.float32)
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    return jnp.concatenate([o1, o2], axis=-1).astype(jnp.bfloat16)


def qk_norm_and_rope(
    x: jax.Array,
    norm_weight: jax.Array,
    positions: jax.Array,
    *,
    eps: float = RMS_NORM_EPS,
    rope_theta: float = DSPARK_ROPE_THETA,
    cos_sin_cache: jax.Array | None = None,
) -> jax.Array:
    """Per-head RMSNorm (rounded to bf16!) followed by FP32 Neox RoPE (`_qk_norm_rope_kernel`)."""
    normed_bf16 = rms_norm(x, norm_weight, eps=eps)
    return apply_neox_rope(
        normed_bf16,
        positions,
        rope_theta=rope_theta,
        cos_sin_cache=cos_sin_cache,
    )


def fold_markov_head(
    lm_head_weight: jax.Array | np.ndarray,
    hidden_out_weight: jax.Array | np.ndarray,
    hidden_out_bias: jax.Array | np.ndarray,
    *,
    chunk_rows: int = 4096,
) -> tuple[jax.Array, jax.Array]:
    """Fold `hidden_out.{weight,bias}` into TP-local `lm_head` rows in true IEEE FP64.

    Matches `Inkling2MarkovHead.fold` in upstream `dspark.py` lines 353-366:
      - `lm_head_weight`:    `(V_loc, D)` bf16
      - `hidden_out_weight`: `(D, rank)` bf16
      - `hidden_out_bias`:   `(D,)` bf16
      - Returns `(fold_weight (V_loc, rank) bf16, fold_bias (V_loc,) bf16)`.

    Runs chunked NumPy FP64 on host for concrete arrays so true FP64 precision is preserved
    even when `jax_enable_x64` is False.
    """
    is_traced = any(
        isinstance(t, jax.core.Tracer)
        for t in (lm_head_weight, hidden_out_weight, hidden_out_bias)
    )
    if is_traced:
        dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
        head = lm_head_weight.astype(dtype)
        proj = hidden_out_weight.astype(dtype)
        bias = hidden_out_bias.astype(dtype)
        fw = jnp.dot(head, proj, preferred_element_type=dtype).astype(jnp.bfloat16)
        fb = jnp.dot(head, bias, preferred_element_type=dtype).astype(jnp.bfloat16)
        return fw, fb

    head_arr = np.asarray(lm_head_weight, dtype=np.float32)
    proj_f64 = np.asarray(hidden_out_weight, dtype=np.float32).astype(np.float64)
    bias_f64 = np.asarray(hidden_out_bias, dtype=np.float32).astype(np.float64)
    num_rows, hidden = head_arr.shape
    rank = proj_f64.shape[1]
    if proj_f64.shape[0] != hidden or bias_f64.shape != (hidden,):
        raise ValueError(
            f"Incompatible fold shapes: lm_head={head_arr.shape}, "
            f"hidden_out_w={proj_f64.shape}, hidden_out_b={bias_f64.shape}"
        )

    fw_chunks: list[jax.Array] = []
    fb_chunks: list[jax.Array] = []
    for start in range(0, num_rows, chunk_rows):
        h_chunk = head_arr[start : start + chunk_rows].astype(np.float64)
        fw_chunks.append(jnp.asarray(h_chunk @ proj_f64, dtype=jnp.bfloat16))
        fb_chunks.append(jnp.asarray(h_chunk @ bias_f64, dtype=jnp.bfloat16))

    fold_weight = jnp.concatenate(fw_chunks, axis=0) if fw_chunks else jnp.empty((0, rank), jnp.bfloat16)
    fold_bias = jnp.concatenate(fb_chunks, axis=0) if fb_chunks else jnp.empty((0,), jnp.bfloat16)
    return fold_weight, fold_bias


# ---------------------------------------------------------------------------
# Dense linear dispatch (BF16 or optional INT8 Pallas/ref)
# ---------------------------------------------------------------------------
def _dense_linear(
    x: jax.Array,
    weight: DenseWeight,
    *,
    use_pallas_int8: bool = True,
    out_dtype: jnp.dtype = jnp.bfloat16,
) -> jax.Array:
    """Apply a `(K, N)` BF16 or `QuantizedDenseInt8` projection to `(..., K)` bf16."""
    leading = x.shape[:-1]
    k = x.shape[-1]
    x_2d = x.reshape(-1, k).astype(jnp.bfloat16)
    if isinstance(weight, QuantizedDenseInt8):
        if use_pallas_int8:
            y_2d = dense_int8_linear_pallas(
                x_2d, weight.w_i8, weight.scales, out_dtype=out_dtype
            )
        else:
            y_2d = dense_int8_linear_ref(
                x_2d, weight.w_i8, weight.scales, out_dtype=out_dtype
            )
    else:
        y_2d = jnp.dot(
            x_2d, weight.astype(jnp.bfloat16), preferred_element_type=jnp.float32
        ).astype(out_dtype)
    return y_2d.reshape(*leading, y_2d.shape[-1])


def quantize_dspark_weights_int8(weights: DSparkWeights) -> DSparkWeights:
    """Quantize all 5 DSpark dense transformer layers' projections to symmetric INT8."""
    q_layers: list[DSparkLayerWeights] = []
    for lw in weights.layers:
        def _q(w: DenseWeight) -> QuantizedDenseInt8:
            if isinstance(w, QuantizedDenseInt8):
                return w
            return quantize_dense_int8(np.asarray(w, dtype=np.float32))

        q_layers.append(
            lw._replace(
                w_qkv=_q(lw.w_qkv),
                w_kv_ctx=_q(lw.w_kv_ctx),
                w_o=_q(lw.w_o),
                w_gate_up=_q(lw.w_gate_up),
                w_down=_q(lw.w_down),
            )
        )
    return weights._replace(layers=tuple(q_layers))


# ---------------------------------------------------------------------------
# Paged KV scatter & default pure-JAX bidirectional block attention reference
# ---------------------------------------------------------------------------
def _scatter_seq_kv_tokens(
    k_cache: jax.Array,           # (num_pages, H_kv, PAGE_SIZE, HEAD_DIM) bf16
    v_cache: jax.Array,           # (num_pages, H_kv, PAGE_SIZE, HEAD_DIM) bf16
    k_new: jax.Array,             # (B, T, H_kv, HEAD_DIM) bf16
    v_new: jax.Array,             # (B, T, H_kv, HEAD_DIM) bf16
    block_tables: jax.Array,      # (B, max_pages) int32
    positions: jax.Array,         # (B, T) int32
    valid_mask: jax.Array | None = None,  # optional (B, T) bool
) -> tuple[jax.Array, jax.Array]:
    """Scatter `(B, T, H_kv, HEAD_DIM)` K/V tokens into head-major paged KV caches."""
    b_sz, t_len, h_kv, _ = k_new.shape
    page_size = k_cache.shape[2]
    max_pages = block_tables.shape[1]
    b_idx = jnp.arange(b_sz, dtype=jnp.int32)
    h_idx = jnp.arange(h_kv, dtype=jnp.int32)

    # Loop over T (typically 1..8): each step scatters 1 slot per sequence, guaranteeing
    # collision-free indices across B disjoint block_tables even with masked padded slots.
    k_cur = k_cache
    v_cur = v_cache
    for t in range(t_len):
        pos_t = positions[:, t].astype(jnp.int32)
        if valid_mask is not None:
            m_t = valid_mask[:, t].astype(jnp.bool_)
            safe_pos = jnp.where(m_t, pos_t, jnp.int32(0))
        else:
            m_t = None
            safe_pos = pos_t

        logical_p = jnp.clip(safe_pos // page_size, 0, max_pages - 1)
        page_off = safe_pos % page_size
        phys_p = block_tables[b_idx, logical_p]  # (B,)

        kt = k_new[:, t].astype(k_cache.dtype)
        vt = v_new[:, t].astype(v_cache.dtype)
        if m_t is not None:
            old_k = k_cur[phys_p[:, None], h_idx[None, :], page_off[:, None], :]
            old_v = v_cur[phys_p[:, None], h_idx[None, :], page_off[:, None], :]
            kt = jnp.where(m_t[:, None, None], kt, old_k)
            vt = jnp.where(m_t[:, None, None], vt, old_v)

        k_cur = k_cur.at[phys_p[:, None], h_idx[None, :], page_off[:, None], :].set(kt)
        v_cur = v_cur.at[phys_p[:, None], h_idx[None, :], page_off[:, None], :].set(vt)

    return k_cur, v_cur


def dspark_block_decode_attention_ref(
    q: jax.Array,                 # (B, block_size, H_q, HEAD_DIM) bf16
    k_cache: jax.Array,           # (num_pages, H_kv, PAGE_SIZE, HEAD_DIM) bf16
    v_cache: jax.Array,           # (num_pages, H_kv, PAGE_SIZE, HEAD_DIM) bf16
    block_tables: jax.Array,      # (B, max_pages) int32
    seq_lens: jax.Array,          # (B,) int32 (total KV length including the block)
    *,
    is_local: bool = True,
    sliding_window_size: int = SLIDING_WINDOW_SIZE,
) -> jax.Array:
    """Pure-JAX bidirectional (`is_causal=False`) paged block decode attention reference.

    Matches upstream `Inkling2DraftSelfAttention` + `block_decode_attention`:
      - Every query in the `block_size`-token block attends non-causally to:
          * Global (`is_local=False`): all keys `0 <= j < seq_lens[b]`.
          * Local (`is_local=True`): the last `window = sliding_window_size + block_size`
            keys ending at `seq_lens[b] - 1` (`max(0, seq_lens[b] - window) <= j < seq_lens[b]`).
      - Standard `head_dim ** -0.5` scaled dot-product attention in FP32, output bf16.
      - No relative bias, no attention gate, no attention sink.
    """
    b_sz, block_size, h_q, head_dim = q.shape
    h_kv = k_cache.shape[1]
    page_size = k_cache.shape[2]
    max_pages = block_tables.shape[1]
    gqa_group = h_q // h_kv
    seq_lens_i32 = seq_lens.astype(jnp.int32)

    if is_local:
        window = sliding_window_size + block_size
        start_pos = jnp.maximum(seq_lens_i32 - jnp.int32(window), jnp.int32(0))
        first_page = start_pos // page_size
        n_pages = min(max_pages, math.ceil(window / page_size) + 1)
    else:
        start_pos = jnp.zeros_like(seq_lens_i32)
        first_page = jnp.zeros_like(seq_lens_i32)
        n_pages = max_pages

    p_offsets = jnp.arange(n_pages, dtype=jnp.int32)
    logical_pages_raw = first_page[:, None] + p_offsets[None, :]          # (B, n_pages)
    logical_pages = jnp.clip(logical_pages_raw, 0, max_pages - 1)
    phys_pages = jnp.take_along_axis(block_tables, logical_pages, axis=1)  # (B, n_pages)

    # Gather paged K/V: (B, n_pages, H_kv, page_size, head_dim) -> (B, H_kv, K_len, head_dim)
    k_pages = k_cache[phys_pages]
    v_pages = v_cache[phys_pages]
    k_len = n_pages * page_size
    k_gathered = jnp.transpose(k_pages, (0, 2, 1, 3, 4)).reshape(b_sz, h_kv, k_len, head_dim)
    v_gathered = jnp.transpose(v_pages, (0, 2, 1, 3, 4)).reshape(b_sz, h_kv, k_len, head_dim)

    key_pos = (
        logical_pages_raw[:, :, None] * page_size
        + jnp.arange(page_size, dtype=jnp.int32)[None, None, :]
    ).reshape(b_sz, k_len)
    valid = (key_pos >= start_pos[:, None]) & (key_pos < seq_lens_i32[:, None])  # (B, k_len)

    # GQA reshape: Q (B, H_kv, gqa_group, block_size, head_dim)
    q_g = jnp.transpose(
        q.reshape(b_sz, block_size, h_kv, gqa_group, head_dim), (0, 2, 3, 1, 4)
    ).astype(jnp.float32)
    k_f32 = k_gathered.astype(jnp.float32)
    v_f32 = v_gathered.astype(jnp.float32)

    scale = jnp.float32(head_dim ** -0.5)
    scores = jnp.einsum("bhgtd,bhkd->bhgtk", q_g, k_f32) * scale
    scores = jnp.where(valid[:, None, None, None, :], scores, jnp.float32(-1e30))

    # Stable softmax (guard all-masked rows cleanly)
    max_s = jnp.max(scores, axis=-1, keepdims=True)
    probs = jnp.exp(scores - max_s) * valid[:, None, None, None, :].astype(jnp.float32)
    denom = jnp.maximum(jnp.sum(probs, axis=-1, keepdims=True), jnp.float32(1e-30))
    probs = probs / denom

    out_g = jnp.einsum("bhgtk,bhkd->bhgtd", probs, v_f32)  # (B, H_kv, gqa_group, block, D)
    out = jnp.transpose(out_g, (0, 3, 1, 2, 4)).reshape(b_sz, block_size, h_q, head_dim)
    return out.astype(jnp.bfloat16)


# ---------------------------------------------------------------------------
# DSpark forward API: context KV precompute, embed_block, 5 layers, Markov head
# ---------------------------------------------------------------------------
def dspark_compute_f_rnn(
    last_committed_taps: jax.Array,  # (B, num_taps, D) bf16
    weights: DSparkWeights,
    config: DSparkConfig,
) -> jax.Array:
    """Compute recurrent Markov head context `f_rnn (B, D)` from last committed target taps."""
    return mix_rmsnorm(
        last_committed_taps,
        weights.fuse_alpha[-1],
        weights.markov.dflare_norm_w,
        eps=config.rms_norm_eps,
    )


def dspark_store_context_kv(
    context_taps: jax.Array,          # (B, T_ctx, num_taps, D) bf16
    context_positions: jax.Array,     # (B, T_ctx) int32
    weights: DSparkWeights,
    kv_state: DSparkKVState,
    config: DSparkConfig,
    *,
    context_valid: jax.Array | None = None,  # optional (B, T_ctx) bool
    advance_seq_lens: bool = True,
    use_pallas_int8: bool = True,
    cos_sin_cache: jax.Array | None = None,
) -> DSparkKVState:
    """Project DFlare-mixed target taps into context K/V and scatter into all 5 draft layers.

    Matches `Inkling2DSparkModel.precompute_and_store_context_kv` +
    `Inkling2DraftSelfAttention.store_context_kv`:
      For each layer `i in 0..4`:
        1. `ctx = mix_rmsnorm(context_taps, fuse_alpha[i], layer.dflare_norm_w, eps)`
        2. `[k_ctx, v_ctx] = linear(ctx, layer.w_kv_ctx)`
        3. `k_ctx = qk_norm_and_rope(k_ctx, layer.k_norm_ctx_w, context_positions)`
        4. Scatter `(k_ctx, v_ctx)` into `(k_caches[i], v_caches[i])`.
    """
    if context_taps.ndim == 3:
        context_taps = context_taps[:, None, :, :]
        context_positions = context_positions[:, None]
        if context_valid is not None and context_valid.ndim == 1:
            context_valid = context_valid[:, None]

    b_sz, t_ctx, _, _ = context_taps.shape
    h_kv = kv_state.k_caches[0].shape[1]
    head_dim = config.head_dim
    kv_size = h_kv * head_dim

    new_k_caches: list[jax.Array] = []
    new_v_caches: list[jax.Array] = []
    for i, layer_w in enumerate(weights.layers):
        ctx_hidden = mix_rmsnorm(
            context_taps,
            weights.fuse_alpha[i],
            layer_w.dflare_norm_w,
            eps=config.rms_norm_eps,
        )  # (B, T_ctx, D) bf16
        kv_ctx = _dense_linear(
            ctx_hidden, layer_w.w_kv_ctx, use_pallas_int8=use_pallas_int8
        )  # (B, T_ctx, 2 * kv_size)
        k_ctx = kv_ctx[..., :kv_size].reshape(b_sz, t_ctx, h_kv, head_dim)
        v_ctx = kv_ctx[..., kv_size:].reshape(b_sz, t_ctx, h_kv, head_dim)
        k_ctx = qk_norm_and_rope(
            k_ctx,
            layer_w.k_norm_ctx_w,
            context_positions,
            eps=config.rms_norm_eps,
            rope_theta=config.rope_theta,
            cos_sin_cache=cos_sin_cache,
        )
        kc, vc = _scatter_seq_kv_tokens(
            kv_state.k_caches[i],
            kv_state.v_caches[i],
            k_ctx,
            v_ctx,
            kv_state.block_tables,
            context_positions,
            valid_mask=context_valid,
        )
        new_k_caches.append(kc)
        new_v_caches.append(vc)

    if advance_seq_lens:
        if context_valid is not None:
            n_added = jnp.sum(context_valid.astype(jnp.int32), axis=-1)
        else:
            n_added = jnp.full((b_sz,), t_ctx, dtype=jnp.int32)
        new_ctx_lens = kv_state.context_seq_lens.astype(jnp.int32) + n_added
    else:
        new_ctx_lens = kv_state.context_seq_lens.astype(jnp.int32)

    return DSparkKVState(
        k_caches=tuple(new_k_caches),
        v_caches=tuple(new_v_caches),
        block_tables=kv_state.block_tables,
        context_seq_lens=new_ctx_lens,
    )


def embed_draft_block(
    anchor_ids: jax.Array,           # (B,) int32
    embed_tokens: jax.Array,         # (V_emb, D) bf16 (replicated or TP vocab-sharded)
    embed_norm_w: jax.Array,         # (D,) bf16
    mask_embed: jax.Array,           # (D,) bf16
    *,
    block_size: int = DSPARK_BLOCK_SIZE,
    eps: float = RMS_NORM_EPS,
    vocab_offset: int | jax.Array = 0,
    collective_fn: Callable[[jax.Array], jax.Array] | None = None,
) -> jax.Array:
    """Build `(B, block_size, D)` draft block: normalized anchor embedding at pos 0 + masks."""
    b_sz = anchor_ids.shape[0]
    v_local = embed_tokens.shape[0]
    ids = anchor_ids.astype(jnp.int32)

    if collective_fn is not None:
        v_off = jnp.asarray(vocab_offset, dtype=jnp.int32)
        in_shard = (ids >= v_off) & (ids < v_off + jnp.int32(v_local))
        local_idx = jnp.where(in_shard, ids - v_off, jnp.int32(0))
        emb_partial = jnp.where(
            in_shard[:, None],
            embed_tokens[local_idx].astype(jnp.bfloat16),
            jnp.bfloat16(0.0),
        )
        raw_anchor = collective_fn(emb_partial).astype(jnp.bfloat16)
    else:
        raw_anchor = embed_tokens[ids].astype(jnp.bfloat16)

    anchor_normed = rms_norm(raw_anchor, embed_norm_w, eps=eps)[:, None, :]  # (B, 1, D)
    masks = jnp.broadcast_to(
        mask_embed.astype(jnp.bfloat16)[None, None, :],
        (b_sz, block_size - 1, mask_embed.shape[0]),
    )
    return jnp.concatenate([anchor_normed, masks], axis=1)


def markov_head_context(
    hidden: jax.Array,               # (B, num_spec, D) bf16
    f_rnn: jax.Array,                # (B, D) bf16
    markov_w: DSparkMarkovWeights,
) -> jax.Array:
    """Compute FP32 `[hidden, f_rnn]` context projection `(num_spec, B, 3 * rank)`."""
    hidden_tbd = jnp.swapaxes(hidden, 0, 1).astype(jnp.bfloat16)  # (num_spec, B, D)
    f_rnn_tbd = jnp.broadcast_to(f_rnn.astype(jnp.bfloat16)[None, :, :], hidden_tbd.shape)
    inputs = jnp.concatenate([hidden_tbd, f_rnn_tbd], axis=-1)    # (num_spec, B, 2 * D)
    out = jnp.dot(
        inputs,
        markov_w.rnn_proj_ctx_w.astype(jnp.bfloat16),
        preferred_element_type=jnp.float32,
    )
    return out + markov_w.rnn_bias.astype(jnp.float32)[None, None, :]


def markov_head_step(
    state: jax.Array,                # (B, rank) bf16
    prev_tokens: jax.Array,          # (B,) int32
    ctx_t: jax.Array,                # (B, 3 * rank) f32
    markov_w: DSparkMarkovWeights,
) -> tuple[jax.Array, jax.Array]:
    """One recurrent Markov step -> `(new_state (B, rank) bf16, local_bias (B, V_loc) bf16)`."""
    tok_emb = markov_w.markov_w1[prev_tokens.astype(jnp.int32)].astype(jnp.bfloat16)
    inputs = jnp.concatenate([state.astype(jnp.bfloat16), tok_emb], axis=-1)  # (B, 2 * r)
    raw = ctx_t.astype(jnp.float32) + jnp.dot(
        inputs,
        markov_w.rnn_proj_step_w.astype(jnp.bfloat16),
        preferred_element_type=jnp.float32,
    )
    new_state, latent = markov_gate(raw, state)
    # Match `torch.addmm(self.fold_bias, latent, self.fold_weight.T)` (bf16 output)
    bias_f32 = markov_w.fold_bias.astype(jnp.float32)[None, :] + jnp.dot(
        latent,
        markov_w.fold_weight.T.astype(jnp.bfloat16),
        preferred_element_type=jnp.float32,
    )
    return new_state, bias_f32.astype(jnp.bfloat16)


def markov_logits(
    base_logits_t: jax.Array,        # (B, V_loc) bf16
    bias_t: jax.Array,               # (B, V_loc) bf16
    *,
    softcap: float = DSPARK_FINAL_LOGIT_SOFTCAPPING,
    vocab_all_gather_fn: Callable[[jax.Array], jax.Array] | None = None,
    vocab_size: int | None = None,
) -> jax.Array:
    """Apply `add_softcap` to TP-local logits, optionally all-gather over vocab shards."""
    local_logits = add_softcap(base_logits_t, bias_t, softcap=softcap)
    if vocab_all_gather_fn is not None:
        full_logits = vocab_all_gather_fn(local_logits)
        if vocab_size is not None:
            full_logits = full_logits[:, :vocab_size]
        return full_logits
    return local_logits


def dspark_draft_backbone(
    anchor_ids: jax.Array,           # (B,) int32
    weights: DSparkWeights,
    kv_state: DSparkKVState,
    embed_tokens: jax.Array,         # (V_emb, D) bf16
    embed_norm_w: jax.Array,         # (D,) bf16
    config: DSparkConfig,
    *,
    block_attn_fn: Callable[..., jax.Array] = dspark_block_decode_attention_ref,
    collective_fn: Callable[[jax.Array], jax.Array] | None = None,
    vocab_offset: int | jax.Array = 0,
    use_pallas_int8: bool = True,
    cos_sin_cache: jax.Array | None = None,
) -> tuple[jax.Array, DSparkKVState]:
    """Run the 5-layer bidirectional DSpark transformer over an 8-token draft block.

    Returns:
        `(normed_hidden (B, block_size, D) bf16, new_kv_state)` where `new_kv_state`
        retains `context_seq_lens` unchanged (the 8 block K/V slots at
        `[ctx_len .. ctx_len + 7]` are temporary and overwritten once target verifies).
    """
    collective = (lambda t: t) if collective_fn is None else collective_fn
    b_sz = anchor_ids.shape[0]
    block_size = config.block_size
    head_dim = config.head_dim
    h_kv = kv_state.k_caches[0].shape[1]
    kv_size = h_kv * head_dim

    # Block positions: anchor at ctx_len, 7 masks at ctx_len + 1 .. ctx_len + 7
    ctx_lens = kv_state.context_seq_lens.astype(jnp.int32)
    block_positions = ctx_lens[:, None] + jnp.arange(block_size, dtype=jnp.int32)[None, :]
    total_seq_lens = ctx_lens + jnp.int32(block_size)

    # Embed 8-token block (only use collective for embed if vocab-sharded)
    embed_is_sharded = (collective_fn is not None) and (embed_tokens.shape[0] < config.vocab_size)
    x = embed_draft_block(
        anchor_ids,
        embed_tokens,
        embed_norm_w,
        weights.mask_embed,
        block_size=block_size,
        eps=config.rms_norm_eps,
        vocab_offset=vocab_offset,
        collective_fn=collective_fn if embed_is_sharded else None,
    )  # (B, block_size, D) bf16

    residual: jax.Array | None = None
    new_k_caches: list[jax.Array] = []
    new_v_caches: list[jax.Array] = []

    for i, layer_w in enumerate(weights.layers):
        if residual is None:
            residual = x
            h = rms_norm(x, layer_w.input_layernorm_w, eps=config.rms_norm_eps)
        else:
            x_ar = collective(x).astype(jnp.bfloat16)
            h, residual = _fused_add_rmsnorm(
                x_ar, residual, layer_w.input_layernorm_w, eps=config.rms_norm_eps
            )

        # QKV projection + per-head Q/K norm (bf16-rounded) + Neox RoPE
        qkv = _dense_linear(h, layer_w.w_qkv, use_pallas_int8=use_pallas_int8)
        q_size = qkv.shape[-1] - 2 * kv_size
        h_q = q_size // head_dim
        q = qkv[..., :q_size].reshape(b_sz, block_size, h_q, head_dim)
        k = qkv[..., q_size : q_size + kv_size].reshape(b_sz, block_size, h_kv, head_dim)
        v = qkv[..., q_size + kv_size :].reshape(b_sz, block_size, h_kv, head_dim)

        q = qk_norm_and_rope(
            q,
            layer_w.q_norm_w,
            block_positions,
            eps=config.rms_norm_eps,
            rope_theta=config.rope_theta,
            cos_sin_cache=cos_sin_cache,
        )
        k = qk_norm_and_rope(
            k,
            layer_w.k_norm_w,
            block_positions,
            eps=config.rms_norm_eps,
            rope_theta=config.rope_theta,
            cos_sin_cache=cos_sin_cache,
        )

        # Scatter 8-token block K/V at [ctx_len .. ctx_len + 7]
        kc, vc = _scatter_seq_kv_tokens(
            kv_state.k_caches[i],
            kv_state.v_caches[i],
            k,
            v,
            kv_state.block_tables,
            block_positions,
        )
        new_k_caches.append(kc)
        new_v_caches.append(vc)

        # Bidirectional block attention over context KV + block KV
        attn_heads = block_attn_fn(
            q,
            kc,
            vc,
            kv_state.block_tables,
            total_seq_lens,
            is_local=config.is_local_layer(i),
            sliding_window_size=config.sliding_window_size,
        )
        attn_partial = _dense_linear(
            attn_heads.reshape(b_sz, block_size, q_size),
            layer_w.w_o,
            use_pallas_int8=use_pallas_int8,
            out_dtype=jnp.float32,
        )

        # Fused TP all-reduce (in FP32, rounded once to bf16) + residual add + post-attn norm
        attn_ar = collective(attn_partial).astype(jnp.bfloat16)
        h_mlp, residual = _fused_add_rmsnorm(
            attn_ar,
            residual,
            layer_w.post_attention_layernorm_w,
            eps=config.rms_norm_eps,
        )

        # Dense SiLU MLP (gate+up -> silu_and_mul -> down_proj FP32 partial)
        gate_up = _dense_linear(h_mlp, layer_w.w_gate_up, use_pallas_int8=use_pallas_int8)
        mlp_act = silu_and_mul(gate_up)
        x = _dense_linear(
            mlp_act,
            layer_w.w_down,
            use_pallas_int8=use_pallas_int8,
            out_dtype=jnp.float32,
        )

    assert residual is not None
    x_ar = collective(x).astype(jnp.bfloat16)
    out_hidden, _ = _fused_add_rmsnorm(
        x_ar, residual, weights.norm_w, eps=config.rms_norm_eps
    )
    new_kv_state = DSparkKVState(
        k_caches=tuple(new_k_caches),
        v_caches=tuple(new_v_caches),
        block_tables=kv_state.block_tables,
        context_seq_lens=kv_state.context_seq_lens,
    )
    return out_hidden, new_kv_state


def dspark_draft_block(
    anchor_ids: jax.Array,            # (B,) int32
    last_committed_taps: jax.Array,   # (B, num_taps, D) bf16
    weights: DSparkWeights,
    kv_state: DSparkKVState,
    embed_tokens: jax.Array,          # (V_emb, D) bf16
    embed_norm_w: jax.Array,          # (D,) bf16
    lm_head_weight: jax.Array,        # (V_loc, D) bf16 (TP-local LM head rows)
    config: DSparkConfig,
    *,
    init_rnn_state: jax.Array | None = None,  # optional (B, markov_rank) bf16; default zeros
    block_attn_fn: Callable[..., jax.Array] = dspark_block_decode_attention_ref,
    collective_fn: Callable[[jax.Array], jax.Array] | None = None,
    vocab_all_gather_fn: Callable[[jax.Array], jax.Array] | None = None,
    vocab_offset: int | jax.Array = 0,
    temperature: float = 0.0,
    rng_key: jax.Array | None = None,
    use_pallas_int8: bool = True,
    cos_sin_cache: jax.Array | None = None,
) -> DSparkDraftOutput:
    """Full 5-layer DSpark parallel draft + 7-step recurrent Markov head rollout.

    Returns `DSparkDraftOutput(draft_tokens, draft_logits, final_rnn_state, kv_state)`:
      - `draft_tokens`:    `(B, 7)` int32
      - `draft_logits`:    `(B, 7, V)` bf16 (full vocab if `vocab_all_gather_fn` else `V_loc`)
      - `final_rnn_state`: `(B, 256)` bf16
      - `kv_state`:        updated `DSparkKVState`
    """
    b_sz = anchor_ids.shape[0]
    num_spec = config.num_speculative_tokens

    # 1. Parallel 5-layer bidirectional draft backbone over 8-token block
    block_hidden, new_kv_state = dspark_draft_backbone(
        anchor_ids,
        weights,
        kv_state,
        embed_tokens,
        embed_norm_w,
        config,
        block_attn_fn=block_attn_fn,
        collective_fn=collective_fn,
        vocab_offset=vocab_offset,
        use_pallas_int8=use_pallas_int8,
        cos_sin_cache=cos_sin_cache,
    )

    # 2. Extract the 7 mask hidden states (positions 1..7; `sample_from_anchor = False`)
    mask_hidden = block_hidden[:, 1:, :]  # (B, 7, D) bf16

    # 3. Precompute TP-local base logits `(B, 7, V_loc)` and Markov FP32 context `(7, B, 3*r)`
    base_logits = jnp.dot(
        mask_hidden.astype(jnp.bfloat16),
        lm_head_weight.T.astype(jnp.bfloat16),
        preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)  # (B, 7, V_loc)

    f_rnn = dspark_compute_f_rnn(last_committed_taps, weights, config)
    ctx_all = markov_head_context(mask_hidden, f_rnn, weights.markov)  # (7, B, 3 * r) f32

    # 4. Sequential 7-step Markov rollout via `lax.scan` (single compiled step body on TPU!)
    if init_rnn_state is None:
        state0 = jnp.zeros((b_sz, config.markov_rank), dtype=jnp.bfloat16)
    else:
        state0 = init_rnn_state.astype(jnp.bfloat16)
    prev0 = anchor_ids.astype(jnp.int32)

    base_logits_tbv = jnp.swapaxes(base_logits, 0, 1)  # (7, B, V_loc)
    step_keys = (
        jax.random.split(rng_key, num_spec)
        if (temperature > 0.0 and rng_key is not None)
        else jnp.zeros((num_spec, 2), dtype=jnp.uint32)
    )

    def _scan_body(carry, step_in):
        state, prev_tok = carry
        base_t, ctx_t, key_t = step_in
        new_state, bias_t = markov_head_step(state, prev_tok, ctx_t, weights.markov)
        logits_t = markov_logits(
            base_t,
            bias_t,
            softcap=config.final_logit_softcapping,
            vocab_all_gather_fn=vocab_all_gather_fn,
            vocab_size=config.vocab_size,
        )
        if temperature > 0.0 and rng_key is not None:
            next_tok = jax.random.categorical(
                key_t, logits_t.astype(jnp.float32) / jnp.float32(temperature), axis=-1
            ).astype(jnp.int32)
        else:
            # NaN-safe greedy argmax (matching upstream `greedy_argmax`)
            safe_logits = jnp.where(
                jnp.isnan(logits_t), jnp.bfloat16(-jnp.inf), logits_t
            )
            next_tok = jnp.argmax(safe_logits, axis=-1).astype(jnp.int32)
        return (new_state, next_tok), (next_tok, logits_t)

    (final_state, _), (tokens_tb, logits_tbv) = jax.lax.scan(
        _scan_body,
        (state0, prev0),
        (base_logits_tbv, ctx_all, step_keys),
    )

    draft_tokens = jnp.swapaxes(tokens_tb, 0, 1)      # (B, 7) int32
    draft_logits = jnp.swapaxes(logits_tbv, 0, 1)     # (B, 7, V_out) bf16
    return DSparkDraftOutput(
        draft_tokens=draft_tokens,
        draft_logits=draft_logits,
        final_rnn_state=final_state,
        kv_state=new_kv_state,
    )


# ---------------------------------------------------------------------------
# HuggingFace `mtp.safetensors` writer (synthetic) & TP-sharded loader
# ---------------------------------------------------------------------------
def _resolve_key(key_map: dict[str, str], canonical: str, *aliases: str) -> str:
    """Resolve an `mtp.safetensors` tensor key with or without a leading `model.` prefix."""
    candidates = (canonical, f"model.{canonical}", *aliases, *(f"model.{a}" for a in aliases))
    for cand in candidates:
        if cand in key_map:
            return key_map[cand]
    raise KeyError(
        f"Missing required DSpark weight {canonical!r} (checked {candidates}) in safetensors"
    )


def write_synthetic_dspark_safetensors(
    path: str | Path,
    config: DSparkConfig = DSparkConfig(),
    *,
    seed: int = 0,
    prefixed: bool = False,
) -> Path:
    """Write a synthetic `mtp.safetensors` matching exact HuggingFace key names & shapes.

    Key layout verified verbatim against `thinkingmachines/Inkling-2-Small/mtp.safetensors`:
      - `fuse_weight`: `[num_layers + 1, num_taps]` BF16
      - `mask_embed`: `[D]` BF16
      - `norm.weight`: `[D]` BF16
      - `layers.{i}.dflare_norm.weight`, `input_layernorm.weight`, `post_attention_layernorm.weight`: `[D]` BF16
      - `layers.{i}.self_attn.{q,k,v,k_proj_ctx,v_proj_ctx,o}_proj.weight` (exact names `k_proj_ctx`/`v_proj_ctx`!)
      - `layers.{i}.self_attn.{q_norm,k_norm,k_norm_ctx}.weight`: `[head_dim]` BF16
      - `layers.{i}.mlp.{gate,up,down}_proj.weight`
      - `markov_head.{dflare_norm.weight,hidden_out.weight,hidden_out.bias,markov_w1.weight,rnn_proj.weight,rnn_proj.bias}`
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    d = config.hidden_size
    hq_dim = config.num_attention_heads * config.head_dim
    hkv_dim = config.num_key_value_heads * config.head_dim
    hd = config.head_dim
    inter = config.intermediate_size
    rank = config.markov_rank
    vocab = config.vocab_size
    prefix = "model." if prefixed else ""

    def _bf16(shape: tuple[int, ...], std: float = 0.04, mean: float = 0.0) -> jax.Array:
        return jnp.asarray(rng.normal(mean, std, size=shape), dtype=jnp.bfloat16)

    tensors: dict[str, jax.Array] = {
        f"{prefix}fuse_weight": _bf16((config.num_hidden_layers + 1, config.num_taps), std=0.25),
        f"{prefix}mask_embed": _bf16((d,), std=0.15),
        f"{prefix}norm.weight": _bf16((d,), std=0.05, mean=1.0),
    }

    for i in range(config.num_hidden_layers):
        lp = f"{prefix}layers.{i}"
        tensors[f"{lp}.dflare_norm.weight"] = _bf16((d,), std=0.05, mean=1.0)
        tensors[f"{lp}.input_layernorm.weight"] = _bf16((d,), std=0.05, mean=1.0)
        tensors[f"{lp}.post_attention_layernorm.weight"] = _bf16((d,), std=0.05, mean=1.0)
        tensors[f"{lp}.self_attn.q_proj.weight"] = _bf16((hq_dim, d))
        tensors[f"{lp}.self_attn.k_proj.weight"] = _bf16((hkv_dim, d))
        tensors[f"{lp}.self_attn.v_proj.weight"] = _bf16((hkv_dim, d))
        tensors[f"{lp}.self_attn.k_proj_ctx.weight"] = _bf16((hkv_dim, d))
        tensors[f"{lp}.self_attn.v_proj_ctx.weight"] = _bf16((hkv_dim, d))
        tensors[f"{lp}.self_attn.o_proj.weight"] = _bf16((d, hq_dim))
        tensors[f"{lp}.self_attn.q_norm.weight"] = _bf16((hd,), std=0.05, mean=1.0)
        tensors[f"{lp}.self_attn.k_norm.weight"] = _bf16((hd,), std=0.05, mean=1.0)
        tensors[f"{lp}.self_attn.k_norm_ctx.weight"] = _bf16((hd,), std=0.05, mean=1.0)
        tensors[f"{lp}.mlp.gate_proj.weight"] = _bf16((inter, d))
        tensors[f"{lp}.mlp.up_proj.weight"] = _bf16((inter, d))
        tensors[f"{lp}.mlp.down_proj.weight"] = _bf16((d, inter))

    mp = f"{prefix}markov_head"
    tensors[f"{mp}.dflare_norm.weight"] = _bf16((d,), std=0.05, mean=1.0)
    tensors[f"{mp}.hidden_out.weight"] = _bf16((d, rank), std=0.04)
    tensors[f"{mp}.hidden_out.bias"] = _bf16((d,), std=0.02)
    tensors[f"{mp}.markov_w1.weight"] = _bf16((vocab, rank), std=0.08)
    tensors[f"{mp}.rnn_proj.weight"] = _bf16((3 * rank, 2 * rank + 2 * d), std=0.03)
    tensors[f"{mp}.rnn_proj.bias"] = _bf16((3 * rank,), std=0.05)

    save_safetensors_flax(tensors, str(out_path))
    return out_path


def load_dspark_safetensors(
    path: str | Path,
    *,
    lm_head_weight: jax.Array | np.ndarray,
    config: DSparkConfig = DSparkConfig(),
    tp_rank: int = 0,
    tp_size: int = V5P_NUM_CHIPS,
    use_int8_dense: bool = False,
) -> DSparkWeights:
    """Load `mtp.safetensors` and shard cleanly for chip `tp_rank` of `tp_size` (TP=4).

    Args:
        path:           Path to `mtp.safetensors` (accepts both unprefixed HF keys and `model.`-prefixed keys).
        lm_head_weight: TP-local `(V_loc, D)` bf16 target LM head weight (used to FP64-fold `hidden_out`).
        config:         `DSparkConfig` matching the checkpoint.
        tp_rank:        Chip rank in `0..tp_size - 1`.
        tp_size:        Tensor-parallel world size (`4` on 4-chip TPU `v5p-8`, `1` for unsharded).
        use_int8_dense: If True, quantize the 5 dense transformer layers to symmetric INT8.
    """
    if not (0 <= tp_rank < tp_size):
        raise ValueError(f"tp_rank={tp_rank} must be in [0, {tp_size})")

    q_loc = config.q_heads_per_chip(tp_size) * config.head_dim
    kv_loc = config.kv_heads_per_chip(tp_size) * config.head_dim
    i_loc = config.intermediate_per_chip(tp_size)
    rank = config.markov_rank
    d = config.hidden_size

    def _shard_col(w_out_in: jax.Array, chunk: int) -> jax.Array:
        s0 = tp_rank * chunk
        return w_out_in[s0 : s0 + chunk, :].T.astype(jnp.bfloat16)  # (in, chunk)

    def _shard_row(w_out_in: jax.Array, chunk: int) -> jax.Array:
        s0 = tp_rank * chunk
        return w_out_in[:, s0 : s0 + chunk].T.astype(jnp.bfloat16)  # (chunk, out)

    with safe_open(str(path), framework="flax") as f:
        key_map = {k: k for k in f.keys()}

        def _get(canonical: str, *aliases: str) -> jax.Array:
            return f.get_tensor(_resolve_key(key_map, canonical, *aliases)).astype(jnp.bfloat16)

        fuse_weight = _get("fuse_weight")
        fuse_alpha = jax.nn.softmax(fuse_weight.astype(jnp.float32), axis=-1)
        mask_embed = _get("mask_embed")
        norm_w = _get("norm.weight")

        layers: list[DSparkLayerWeights] = []
        for i in range(config.num_hidden_layers):
            lp = f"layers.{i}"
            w_q = _shard_col(_get(f"{lp}.self_attn.q_proj.weight"), q_loc)
            w_k = _shard_col(_get(f"{lp}.self_attn.k_proj.weight"), kv_loc)
            w_v = _shard_col(_get(f"{lp}.self_attn.v_proj.weight"), kv_loc)
            w_qkv: DenseWeight = jnp.concatenate([w_q, w_k, w_v], axis=1)

            w_kc = _shard_col(
                _get(f"{lp}.self_attn.k_proj_ctx.weight", f"{lp}.self_attn.k_ctx_proj.weight"),
                kv_loc,
            )
            w_vc = _shard_col(
                _get(f"{lp}.self_attn.v_proj_ctx.weight", f"{lp}.self_attn.v_ctx_proj.weight"),
                kv_loc,
            )
            w_kv_ctx: DenseWeight = jnp.concatenate([w_kc, w_vc], axis=1)

            w_o: DenseWeight = _shard_row(_get(f"{lp}.self_attn.o_proj.weight"), q_loc)

            w_gate = _shard_col(_get(f"{lp}.mlp.gate_proj.weight"), i_loc)
            w_up = _shard_col(_get(f"{lp}.mlp.up_proj.weight"), i_loc)
            w_gate_up: DenseWeight = jnp.concatenate([w_gate, w_up], axis=1)
            w_down: DenseWeight = _shard_row(_get(f"{lp}.mlp.down_proj.weight"), i_loc)

            layers.append(
                DSparkLayerWeights(
                    input_layernorm_w=_get(f"{lp}.input_layernorm.weight"),
                    post_attention_layernorm_w=_get(f"{lp}.post_attention_layernorm.weight"),
                    dflare_norm_w=_get(f"{lp}.dflare_norm.weight"),
                    q_norm_w=_get(f"{lp}.self_attn.q_norm.weight"),
                    k_norm_w=_get(f"{lp}.self_attn.k_norm.weight"),
                    k_norm_ctx_w=_get(f"{lp}.self_attn.k_norm_ctx.weight"),
                    w_qkv=w_qkv,
                    w_kv_ctx=w_kv_ctx,
                    w_o=w_o,
                    w_gate_up=w_gate_up,
                    w_down=w_down,
                )
            )

        rnn_proj_w = _get("markov_head.rnn_proj.weight")  # (3*r, 2*r + 2*D)
        if rnn_proj_w.shape != (3 * rank, 2 * rank + 2 * d):
            raise ValueError(
                f"Unexpected markov_head.rnn_proj.weight shape {rnn_proj_w.shape}, "
                f"expected {(3 * rank, 2 * rank + 2 * d)}"
            )
        rnn_proj_step_w = rnn_proj_w[:, : 2 * rank].T
        rnn_proj_ctx_w = rnn_proj_w[:, 2 * rank :].T
        rnn_bias = _get("markov_head.rnn_proj.bias").astype(jnp.float32)

        hidden_out_w = _get("markov_head.hidden_out.weight")  # (D, rank)
        hidden_out_b = _get("markov_head.hidden_out.bias")    # (D,)
        fold_w, fold_b = fold_markov_head(lm_head_weight, hidden_out_w, hidden_out_b)

        markov = DSparkMarkovWeights(
            markov_w1=_get("markov_head.markov_w1.weight"),
            rnn_proj_step_w=rnn_proj_step_w,
            rnn_proj_ctx_w=rnn_proj_ctx_w,
            rnn_bias=rnn_bias,
            hidden_out_w=hidden_out_w,
            hidden_out_b=hidden_out_b,
            dflare_norm_w=_get("markov_head.dflare_norm.weight"),
            fold_weight=fold_w,
            fold_bias=fold_b,
        )

    weights = DSparkWeights(
        layers=tuple(layers),
        norm_w=norm_w,
        fuse_weight=fuse_weight,
        fuse_alpha=fuse_alpha,
        mask_embed=mask_embed,
        markov=markov,
    )
    if use_int8_dense:
        weights = quantize_dspark_weights_int8(weights)
    return weights


# ---------------------------------------------------------------------------
# Abstract & concrete fixture builders (for $0 TPU v5p AOT & unit testing)
# ---------------------------------------------------------------------------
def make_abstract_dspark_weights(
    config: DSparkConfig = DSparkConfig(),
    *,
    tp_size: int = V5P_NUM_CHIPS,
    use_int8_dense: bool = False,
) -> DSparkWeights:
    """Create ShapeDtypeStruct abstract DSpark weights for $0 TPU v5p AOT compilation."""
    s = jax.ShapeDtypeStruct
    d = config.hidden_size
    q_loc = config.q_heads_per_chip(tp_size) * config.head_dim
    kv_loc = config.kv_heads_per_chip(tp_size) * config.head_dim
    i_loc = config.intermediate_per_chip(tp_size)
    v_loc = config.vocab_per_chip(tp_size)
    rank = config.markov_rank

    def _mat(k: int, n: int) -> Any:
        if use_int8_dense:
            return QuantizedDenseInt8(w_i8=s((k, n), jnp.int8), scales=s((n,), jnp.float32))
        return s((k, n), jnp.bfloat16)

    layers = tuple(
        DSparkLayerWeights(
            input_layernorm_w=s((d,), jnp.bfloat16),
            post_attention_layernorm_w=s((d,), jnp.bfloat16),
            dflare_norm_w=s((d,), jnp.bfloat16),
            q_norm_w=s((config.head_dim,), jnp.bfloat16),
            k_norm_w=s((config.head_dim,), jnp.bfloat16),
            k_norm_ctx_w=s((config.head_dim,), jnp.bfloat16),
            w_qkv=_mat(d, q_loc + 2 * kv_loc),
            w_kv_ctx=_mat(d, 2 * kv_loc),
            w_o=_mat(q_loc, d),
            w_gate_up=_mat(d, 2 * i_loc),
            w_down=_mat(i_loc, d),
        )
        for _ in range(config.num_hidden_layers)
    )
    markov = DSparkMarkovWeights(
        markov_w1=s((config.vocab_size, rank), jnp.bfloat16),
        rnn_proj_step_w=s((2 * rank, 3 * rank), jnp.bfloat16),
        rnn_proj_ctx_w=s((2 * d, 3 * rank), jnp.bfloat16),
        rnn_bias=s((3 * rank,), jnp.float32),
        hidden_out_w=s((d, rank), jnp.bfloat16),
        hidden_out_b=s((d,), jnp.bfloat16),
        dflare_norm_w=s((d,), jnp.bfloat16),
        fold_weight=s((v_loc, rank), jnp.bfloat16),
        fold_bias=s((v_loc,), jnp.bfloat16),
    )
    return DSparkWeights(
        layers=layers,
        norm_w=s((d,), jnp.bfloat16),
        fuse_weight=s((config.num_hidden_layers + 1, config.num_taps), jnp.bfloat16),
        fuse_alpha=s((config.num_hidden_layers + 1, config.num_taps), jnp.float32),
        mask_embed=s((d,), jnp.bfloat16),
        markov=markov,
    )


def make_abstract_dspark_kv_state(
    *,
    batch_size: int = 16,
    max_pages: int = 16,
    num_pages: int | None = None,
    config: DSparkConfig = DSparkConfig(),
    tp_size: int = V5P_NUM_CHIPS,
    page_size: int = PAGE_SIZE,
) -> DSparkKVState:
    """Create ShapeDtypeStruct abstract 5-layer DSpark KV cache state for TPU v5p AOT."""
    s = jax.ShapeDtypeStruct
    h_kv = config.kv_heads_per_chip(tp_size)
    n_pages = batch_size * max_pages if num_pages is None else num_pages
    kv_shape = (n_pages, h_kv, page_size, config.head_dim)
    return DSparkKVState(
        k_caches=tuple(s(kv_shape, jnp.bfloat16) for _ in range(config.num_hidden_layers)),
        v_caches=tuple(s(kv_shape, jnp.bfloat16) for _ in range(config.num_hidden_layers)),
        block_tables=s((batch_size, max_pages), jnp.int32),
        context_seq_lens=s((batch_size,), jnp.int32),
    )


def make_empty_dspark_kv_state(
    batch_size: int,
    *,
    max_pages: int = 8,
    config: DSparkConfig = DSparkConfig(),
    tp_size: int = V5P_NUM_CHIPS,
    page_size: int = PAGE_SIZE,
    seed: int = 0,
) -> DSparkKVState:
    """Create concrete zero-initialized 5-layer DSpark KV state with shuffled block tables."""
    rng = np.random.default_rng(seed)
    h_kv = config.kv_heads_per_chip(tp_size)
    num_pages = batch_size * max_pages
    kv_shape = (num_pages, h_kv, page_size, config.head_dim)
    return DSparkKVState(
        k_caches=tuple(jnp.zeros(kv_shape, dtype=jnp.bfloat16) for _ in range(config.num_hidden_layers)),
        v_caches=tuple(jnp.zeros(kv_shape, dtype=jnp.bfloat16) for _ in range(config.num_hidden_layers)),
        block_tables=jnp.asarray(
            rng.permutation(num_pages).astype(np.int32).reshape(batch_size, max_pages),
            dtype=jnp.int32,
        ),
        context_seq_lens=jnp.zeros((batch_size,), dtype=jnp.int32),
    )
