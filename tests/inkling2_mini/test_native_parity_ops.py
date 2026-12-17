"""Native vLLM (pinned ab18334a) arithmetic parity tests for Mini checkpoint mode."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.pallas import tpu as pltpu
from ml_dtypes import bfloat16

from torad_tpu.models.inkling2_mini import inference as mini


def _np_k_group_bf16_matmul(x: np.ndarray, w: np.ndarray, group_size: int = 1024) -> np.ndarray:
    """Reference for vLLM ops/linear.py: BF16xBF16->FP32 summed in ordered K-groups."""
    x_bf = x.astype(bfloat16).astype(np.float32)
    w_bf = w.astype(bfloat16).astype(np.float32)
    total = None
    for start in range(0, x_bf.shape[-1], group_size):
        end = min(start + group_size, x_bf.shape[-1])
        part = x_bf[..., start:end] @ w_bf[:, start:end].T
        total = part if total is None else total + part
    return total


def test_checkpoint_attention_keeps_fp32_scores_and_output_through_gate_and_sink():
    # Q dot K = 257 in FP32 (rounds to 256 if narrowed to BF16 early).
    # With checkpoint=True, QK, scale-after-add bias, softmax, P@V, gate, and sink
    # all stay FP32 until one final BF16 store (matching vLLM ops/attention.py).
    q = jnp.array([[[256.0, 1.0]]], jnp.bfloat16)
    k = jnp.ones_like(q)
    v = jnp.array([[[5.0, 3.0]]], jnp.bfloat16)
    profile = jnp.array([[[-181.0]]], jnp.bfloat16)
    sink = jnp.array([[0.75]], jnp.bfloat16)
    gate = jnp.array([[0.5, -0.25]], jnp.bfloat16)
    distances = jnp.array([[0]], jnp.int32)

    out_f32, lse = jax.jit(lambda *a: mini._attend(*a, checkpoint=True))(
        q, k, v, profile, sink, distances, 1,
    )
    assert out_f32.dtype == jnp.float32
    assert lse.dtype == jnp.float32

    inv_scale = np.float32(math.sqrt(2.0))
    scale = np.float32(2.0**-0.5)
    expected_score = (np.float32(257.0) + np.float32(-181.0) * inv_scale) * scale
    np.testing.assert_allclose(np.asarray(lse), [[expected_score]], rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(out_f32), np.asarray(v, np.float32))

    # Verify BF16 rounding occurs only ONCE after multiplying gate and sink in FP32.
    q2 = jnp.zeros((1, 1, 2), jnp.bfloat16)
    k2 = jnp.zeros((2, 1, 2), jnp.bfloat16)
    v2 = jnp.array([[[5.0, 7.0]], [[1.0, 1.0]]], jnp.bfloat16)
    profile2 = jnp.zeros((1, 1, 2), jnp.bfloat16)
    sink2 = jnp.array([[0.25]], jnp.bfloat16)
    out2, lse2 = mini._attend(q2, k2, v2, profile2, sink2, jnp.array([[1, 0]], jnp.int32), 2, checkpoint=True)
    # Softmax over 2 equal keys without sink -> probs = [0.5, 0.5] exact in BF16,
    # lse = log(2). P@V = [3.0, 4.0] exact in FP32.
    np.testing.assert_allclose(np.asarray(lse2), [[math.log(2.0)]], rtol=1e-6)
    np.testing.assert_allclose(np.asarray(out2), [[[3.0, 4.0]]], rtol=1e-6)
    sink_scale = jax.nn.sigmoid(lse2 - sink2.astype(jnp.float32))
    gate_scale = jax.nn.sigmoid(gate.astype(jnp.float32))
    y = (out2.reshape(1, 2) * gate_scale * jnp.repeat(sink_scale, 2, axis=-1)).astype(jnp.bfloat16)
    expected_y = (
        np.array([[3.0, 4.0]], np.float32)
        * (1.0 / (1.0 + np.exp(-np.array([[0.5, -0.25]], np.float32))))
        * (1.0 / (1.0 + np.exp(-(math.log(2.0) - 0.25))))
    ).astype(bfloat16)
    np.testing.assert_array_equal(np.asarray(y).view(np.uint16), expected_y.view(np.uint16))


def test_checkpoint_router_uses_bf16_k_groups_of_1024():
    rng = np.random.default_rng(1024)
    # Production H=2304 splits into 1024 + 1024 + 256 K-groups.
    x_f32 = rng.standard_normal((4, 2304), dtype=np.float32)
    w_f32 = rng.standard_normal((128, 2304), dtype=np.float32) * 0.25
    # Inject a sub-BF16 perturbation in the weights that FP32 would keep but BF16 drops.
    w_perturbed = w_f32.copy()
    w_perturbed[:, 0] = 1.0 + (1.0 / 1024.0)
    bias = rng.standard_normal((128,), dtype=np.float32) * 0.05

    x_bf = jnp.asarray(x_f32, jnp.bfloat16)
    w_jax = jnp.asarray(w_perturbed, jnp.float32)
    b_jax = jnp.asarray(bias, jnp.float32)

    cfg = {"num_experts_per_tok": 8, "route_scale": 2.0}
    ids_ckpt, weights_ckpt = jax.jit(
        lambda x, w, b: mini._router(cfg, {"mlp.gate.weight": w, "mlp.gate.bias": b}, x, expert_mode="checkpoint")
    )(x_bf, w_jax, b_jax)

    ref_logits = _np_k_group_bf16_matmul(np.asarray(x_bf, np.float32), w_perturbed, group_size=1024)
    ref_ids, ref_weights = mini._route(jnp.asarray(ref_logits, jnp.float32), b_jax, 8, 2.0, expert_mode="checkpoint")
    np.testing.assert_array_equal(ids_ckpt, ref_ids)
    np.testing.assert_allclose(weights_ckpt, ref_weights, rtol=1e-6, atol=1e-6)

    # Specifically check that sub-BF16 weight precision is dropped in checkpoint mode
    # (matching vLLM BF16 Inkling2Gate.weight) while preserved in transformers mode.
    x_tiny = jnp.ones((1, 2), jnp.bfloat16)
    w_tiny = {"mlp.gate.weight": jnp.array([[1.0, 0.0], [1.0, 1.0 / 1024.0]], jnp.float32),
              "mlp.gate.bias": jnp.zeros(2, jnp.float32)}
    logits_ckpt = mini._k_group_linear(x_tiny, w_tiny["mlp.gate.weight"], output_dtype=jnp.float32)
    np.testing.assert_array_equal(logits_ckpt, [[1.0, 1.0 + float(bfloat16(1.0 / 1024.0))]])
    # A 1.0 + 1/1024 weight rounds to 1.0 in BF16.
    w_sub = jnp.array([[1.0, 0.0], [1.0 + 1.0 / 1024.0, 0.0]], jnp.float32)
    logits_sub = mini._k_group_linear(x_tiny, w_sub, output_dtype=jnp.float32)
    np.testing.assert_array_equal(logits_sub, [[1.0, 1.0]])


def test_checkpoint_controller_keeps_bf16_hidden_and_k_grouped_down():
    rng = np.random.default_rng(77)
    d, r = 2304, 64
    dest = jnp.asarray(rng.standard_normal((3, d), dtype=np.float32))
    msg = jnp.asarray(rng.standard_normal((3, d), dtype=np.float32))
    w = {
        "controllers.attn.down_weight": jnp.asarray(rng.standard_normal((r, 2 * d), dtype=np.float32), jnp.bfloat16),
        "controllers.attn.gain_weight": jnp.asarray(rng.standard_normal((d, r), dtype=np.float32), jnp.bfloat16),
        "controllers.attn.forget_weight": jnp.asarray(rng.standard_normal((d, r), dtype=np.float32), jnp.bfloat16),
    }

    actual = jax.jit(lambda x, m, wt: mini._control(x, m, wt, "attn", checkpoint=True))(dest, msg, w)
    assert actual.dtype == jnp.float32

    # Independent reference from vLLM vllm/models/inkling2/nvidia/loop.py:55-64
    def rms_np(a):
        return a / np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + np.float32(1e-6))

    inp = np.concatenate((rms_np(np.asarray(dest)), rms_np(np.asarray(msg))), axis=-1).astype(bfloat16)
    h = _np_k_group_bf16_matmul(inp, np.asarray(w["controllers.attn.down_weight"]), group_size=1024).astype(bfloat16)
    gain = np.tanh(h.astype(np.float32) @ np.asarray(w["controllers.attn.gain_weight"], np.float32).T)
    forget = np.tanh(h.astype(np.float32) @ np.asarray(w["controllers.attn.forget_weight"], np.float32).T)
    expected = (np.float32(1.0) - forget) * np.asarray(dest) + gain * np.asarray(msg)
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=1e-5, atol=1e-5)

    # Verify sub-BF16 weight perturbations in gain_weight are rounded to BF16 in checkpoint mode.
    x_one = jnp.ones((1, 2), jnp.float32)
    w_small = {
        "controllers.k.down_weight": jnp.array([[1.0, 0.0, 0.0, 0.0]], jnp.bfloat16),
        "controllers.k.gain_weight": jnp.array([[0.2501], [0.5]], jnp.float32),
        "controllers.k.forget_weight": jnp.array([[0.1251], [0.25]], jnp.float32),
    }
    y_ckpt = mini._control(x_one, x_one, w_small, "k", checkpoint=True)
    y_tf = mini._control(x_one, x_one, w_small, "k", checkpoint=False)
    assert not np.array_equal(y_ckpt, y_tf)
    expected_ckpt = 1.0 - np.tanh([float(bfloat16(0.1251)), 0.25]) + np.tanh([float(bfloat16(0.2501)), 0.5])
    np.testing.assert_allclose(np.asarray(y_ckpt), expected_ckpt[None], rtol=1e-6)


def test_checkpoint_attention_matches_shared_attention_at_200k_tau():
    """Verify fixed checkpoint _attention matches Small's shared Pallas attention tightly at 200k scale."""
    rng = np.random.default_rng(202179)

    def bf(*shape, scale=0.35):
        return jnp.asarray(rng.standard_normal(shape, dtype=np.float32) * scale, jnp.bfloat16)

    d = 2304
    cfg = {
        "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128, "d_rel": 16,
        "qk_l2_clip_threshold": 8.0, "rel_l2_clip_threshold": 4.0, "log_scaling_alpha": 0.1,
        "log_scaling_n_floor": 8192, "num_experts_per_tok": 8, "route_scale": 2.0,
    }
    w = {
        "attn_norm.weight": bf(d, scale=1.0),
        "attn.wq_du.weight": bf(3072, d, scale=0.04),
        "attn.wk_dv.weight": bf(1024, d, scale=0.04),
        "attn.wv_dv.weight": bf(1024, d, scale=0.04),
        "attn.wr_du.weight": bf(384, d, scale=0.04),
        "attn.attn_sink_proj.weight": bf(24, d, scale=0.04),
        "attn.gate_attn.weight": bf(3072, d, scale=0.04),
        "attn.wo_ud.weight": bf(d, 3072, scale=0.04),
        "attn.q_l2_clip.scale": bf(24, 128, scale=1.0),
        "attn.rel_l2_clip.scale": bf(24, 16, scale=1.0),
        "attn.rel_logits_proj.proj": bf(16, 1024, scale=0.2),
        "attn.k_sconv.weight": bf(1024, 1, 4, scale=0.5),
        "attn.v_sconv.weight": bf(1024, 1, 4, scale=0.5),
    }
    k_hist = bf(1024, 8, 128, scale=0.8)
    v_hist = bf(1024, 8, 128, scale=0.8)
    k_conv = bf(3, 1024)
    v_conv = bf(3, 1024)
    post = bf(3, d)
    x = bf(1, d)
    start = 202179

    state_base = mini.LayerState(k_hist, v_hist, k_conv, v_conv, post, post)
    state_shared = mini.LayerState(
        k_hist.swapaxes(0, 1)[None], v_hist.swapaxes(0, 1)[None], k_conv, v_conv, post, post,
    )

    out_ckpt, *_ = jax.jit(
        lambda: mini._attention(cfg, w, state_base, (x, x, x), start, shared_attention=False, checkpoint=True)
    )()
    out_tf, *_ = jax.jit(
        lambda: mini._attention(cfg, w, state_base, (x, x, x), start, shared_attention=False, checkpoint=False)
    )()
    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            out_shared, *_ = jax.jit(
                lambda: mini._attention(cfg, w, state_shared, (x, x, x), start, shared_attention=True, checkpoint=True)
            )()
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    diff_ckpt = np.max(np.abs(np.asarray(out_ckpt, np.float32) - np.asarray(out_shared, np.float32)))
    diff_tf = np.max(np.abs(np.asarray(out_tf, np.float32) - np.asarray(out_shared, np.float32)))
    assert diff_ckpt < 0.02
    assert diff_ckpt <= diff_tf + 1e-4
