"""Pure-JAX reference for Inkling 2 Small Fused Decode Attention Prologue.

Matches upstream `vllm/models/inkling2/nvidia/ops/{sconv.py,norm.py,attention.py}`:
  1. Dynamic (or static) Short Convolution (W=4) on K and V with per-sequence
     conv-state shift (`conv_state` holds lags 1, 2, 3):
       y = (sum_{l=0..W-1} (w[l] + dyn[l]) * x[t - l] + x[t]) * (2*W + 1)^-0.5
     where taps with `pos - l < 0` are masked to zero, and `y` is rounded once to bf16
     before K-clip / V-norm (exact match to `_kv_conv_tile`).
  2. Per-head K L2-clip (`threshold = 16 * sqrt(2) = 22.627416997969522`, no affine scale).
  3. Per-head gamma-free Value RMSNorm (`eps = 1e-6`, `use_value_norm_no_gamma = True`).
  4. Per-head Q L2-clip (`q_scale`, `threshold = 22.627416997969522`) and
     R L2-clip (`r_scale`, `threshold = 8.0`), each multiplied by log-scaling
     `tau = 1 + alpha * log(max((pos + 1) / n_floor, 1.0))` on global layers
     (`has_tau = True`, rounded to bf16 before multiplying by `tau` as in `_l2_clip`).

Unlike GPU vLLM, TPU v5p does NOT materialize the `(B, H_q, 1280)` relative-bias logit table
in HBM — it emits compact `r_out (B, H_q, 16)` straight into `rel_paged_near_decode_pallas`
(80x less HBM traffic for relative queries).

Also exposes `computation` + `get_inputs` for direct `/maxkernel` handoff on a TPU v5p VM.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from models.inkling2_small.spec import (
    D_REL,
    HEAD_DIM,
    KV_HEADS_PER_CHIP,
    LOG_SCALING_ALPHA,
    LOG_SCALING_N_FLOOR,
    QK_L2_CLIP_THRESHOLD,
    Q_HEADS_PER_CHIP,
    REL_L2_CLIP_THRESHOLD,
    RMS_NORM_EPS,
    SCONV_KERNEL_SIZE,
)


def compute_log_scaling_tau_ref(
    positions: jax.Array,
    *,
    n_floor: int = LOG_SCALING_N_FLOOR,
    alpha: float = LOG_SCALING_ALPHA,
) -> jax.Array:
    """Return fp32 `1 + alpha * log(max((positions + 1) / n_floor, 1.0))`."""
    ratio = jnp.maximum(
        (positions + 1).astype(jnp.float32) * jnp.float32(1.0 / n_floor),
        jnp.float32(1.0),
    )
    return jnp.float32(1.0) + jnp.float32(alpha) * jnp.log(ratio)


def _l2_clip_ref(
    x: jax.Array,               # (B, H, C) bf16
    scale: jax.Array | None,    # (H, C) bf16/f32 or None
    threshold: float,
    eps: float,
    tau: jax.Array | None,      # (B, 1, 1) f32 or None
) -> jax.Array:
    xf = x.astype(jnp.float32)
    if scale is not None:
        xf = xf * scale.astype(jnp.float32)[None, :, :]
    sum_sq = jnp.sum(xf * xf, axis=-1, keepdims=True)
    norm = jnp.where(sum_sq > 0.0, jnp.sqrt(jnp.maximum(sum_sq, 1e-30)), 0.0)
    factor = jnp.minimum(jnp.float32(threshold) / (norm + jnp.float32(eps)), jnp.float32(1.0))
    y = xf * factor
    if tau is not None:
        y = y.astype(jnp.bfloat16).astype(jnp.float32) * tau
    return y.astype(jnp.bfloat16)


def _decode_sconv_ref(
    x_cur: jax.Array,           # (B, H_kv, D) bf16
    conv_state: jax.Array,      # (W - 1, B, H_kv, D) bf16 (lags 1..W-1)
    w_static: jax.Array,        # (W, H_kv, D) bf16 (lags 0..W-1)
    dyn: jax.Array | None,      # (B, H_kv, W) bf16/f32 or None
    positions: jax.Array,       # (B,) int32
) -> tuple[jax.Array, jax.Array]:
    w = w_static.shape[0]
    scale = jnp.float32((2 * w + 1) ** -0.5 if dyn is not None else (w + 1) ** -0.5)

    cur_f32 = x_cur.astype(jnp.float32)
    acc = jnp.zeros_like(cur_f32)
    for lag in range(w):
        if lag == 0:
            xt = cur_f32
        else:
            valid = (positions >= lag)[:, None, None]
            xt = jnp.where(valid, conv_state[lag - 1].astype(jnp.float32), jnp.float32(0.0))

        wt = w_static[lag].astype(jnp.float32)[None, :, :]
        if dyn is not None:
            wt = wt + dyn[:, :, lag : lag + 1].astype(jnp.float32)
        acc = acc + xt * wt

    y = ((acc + cur_f32) * scale).astype(jnp.bfloat16)

    # Shift conv_state: lag 1 <- cur, lag 2 <- old lag 1, lag 3 <- old lag 2
    if w > 1:
        new_state = jnp.concatenate(
            [x_cur.astype(jnp.bfloat16)[None, :, :, :], conv_state[:-1]], axis=0
        )
    else:
        new_state = conv_state
    return y, new_state


def attn_prologue_decode_ref(
    q_raw: jax.Array,           # (B, H_q, D) bf16
    r_raw: jax.Array,           # (B, H_q, D_rel) bf16
    k_raw: jax.Array,           # (B, H_kv, D) bf16
    v_raw: jax.Array,           # (B, H_kv, D) bf16
    conv_state_k: jax.Array,    # (W - 1, B, H_kv, D) bf16
    conv_state_v: jax.Array,    # (W - 1, B, H_kv, D) bf16
    wk: jax.Array,              # (W, H_kv, D) bf16
    wv: jax.Array,              # (W, H_kv, D) bf16
    dk: jax.Array | None,       # (B, H_kv, W) bf16/f32 or None
    dv: jax.Array | None,       # (B, H_kv, W) bf16/f32 or None
    q_scale: jax.Array,         # (H_q, D) bf16/f32
    r_scale: jax.Array,         # (H_q, D_rel) bf16/f32
    positions: jax.Array,       # (B,) int32
    *,
    has_tau: bool = False,
    qk_clip_threshold: float = QK_L2_CLIP_THRESHOLD,
    rel_clip_threshold: float = REL_L2_CLIP_THRESHOLD,
    eps: float = RMS_NORM_EPS,
    n_floor: int = LOG_SCALING_N_FLOOR,
    alpha: float = LOG_SCALING_ALPHA,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Pure-JAX reference returning `(q_out, r_out, k_out, v_out, new_state_k, new_state_v)`."""
    tau = (
        compute_log_scaling_tau_ref(positions, n_floor=n_floor, alpha=alpha)[:, None, None]
        if has_tau
        else None
    )

    q_out = _l2_clip_ref(q_raw, q_scale, qk_clip_threshold, eps, tau)
    r_out = _l2_clip_ref(r_raw, r_scale, rel_clip_threshold, eps, tau)

    k_conv, new_state_k = _decode_sconv_ref(k_raw, conv_state_k, wk, dk, positions)
    v_conv, new_state_v = _decode_sconv_ref(v_raw, conv_state_v, wv, dv, positions)

    k_out = _l2_clip_ref(k_conv, None, qk_clip_threshold, eps, None)

    vf = v_conv.astype(jnp.float32)
    v_rstd = jax.lax.rsqrt(jnp.mean(vf * vf, axis=-1, keepdims=True) + jnp.float32(eps))
    v_out = (vf * v_rstd).astype(jnp.bfloat16)

    return q_out, r_out, k_out, v_out, new_state_k, new_state_v


# ---------------------------------------------------------------------------
# MaxKernel entrypoints (computation + get_inputs) for TPU v5p VM handoff
# ---------------------------------------------------------------------------
def computation(
    q_raw,
    r_raw,
    k_raw,
    v_raw,
    conv_state_k,
    conv_state_v,
    wk,
    wv,
    dk,
    dv,
    q_scale,
    r_scale,
    positions,
):
    return attn_prologue_decode_ref(
        q_raw,
        r_raw,
        k_raw,
        v_raw,
        conv_state_k,
        conv_state_v,
        wk,
        wv,
        dk,
        dv,
        q_scale,
        r_scale,
        positions,
        has_tau=True,
    )


def get_inputs(
    *,
    batch_size: int = 32,
    h_q: int = Q_HEADS_PER_CHIP,
    h_kv: int = KV_HEADS_PER_CHIP,
    head_dim: int = HEAD_DIM,
    d_rel: int = D_REL,
    w: int = SCONV_KERNEL_SIZE,
    seed: int = 0,
):
    key = jax.random.PRNGKey(seed)
    keys = jax.random.split(key, 13)
    q_raw = (jax.random.normal(keys[0], (batch_size, h_q, head_dim)) * 3.0).astype(jnp.bfloat16)
    r_raw = (jax.random.normal(keys[1], (batch_size, h_q, d_rel)) * 3.0).astype(jnp.bfloat16)
    k_raw = (jax.random.normal(keys[2], (batch_size, h_kv, head_dim)) * 3.0).astype(jnp.bfloat16)
    v_raw = (jax.random.normal(keys[3], (batch_size, h_kv, head_dim)) * 2.0).astype(jnp.bfloat16)
    conv_state_k = (jax.random.normal(keys[4], (w - 1, batch_size, h_kv, head_dim)) * 3.0).astype(jnp.bfloat16)
    conv_state_v = (jax.random.normal(keys[5], (w - 1, batch_size, h_kv, head_dim)) * 2.0).astype(jnp.bfloat16)
    wk = (jax.random.normal(keys[6], (w, h_kv, head_dim)) * 0.4).astype(jnp.bfloat16)
    wv = (jax.random.normal(keys[7], (w, h_kv, head_dim)) * 0.4).astype(jnp.bfloat16)
    dk = (jax.random.normal(keys[8], (batch_size, h_kv, w)) * 0.3).astype(jnp.bfloat16)
    dv = (jax.random.normal(keys[9], (batch_size, h_kv, w)) * 0.3).astype(jnp.bfloat16)
    q_scale = (jnp.ones((h_q, head_dim)) + 0.2 * jax.random.normal(keys[10], (h_q, head_dim))).astype(jnp.bfloat16)
    r_scale = (jnp.ones((h_q, d_rel)) + 0.2 * jax.random.normal(keys[11], (h_q, d_rel))).astype(jnp.bfloat16)
    # Include pos=0,1,2 (partial conv history), mid-window, and >8192 (active log-scaling tau)
    base_pos = jnp.array([0, 1, 2, 3, 64, 512, 8191, 8192, 16384, 32768], dtype=jnp.int32)
    positions = base_pos[jnp.arange(batch_size) % base_pos.shape[0]]
    return (
        q_raw, r_raw, k_raw, v_raw,
        conv_state_k, conv_state_v,
        wk, wv, dk, dv,
        q_scale, r_scale, positions,
    )
