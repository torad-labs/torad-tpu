"""Single-sequence JAX inference on the original packed Inkling 2 Mini tensors."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from functools import partial
from itertools import repeat
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from torad_tpu.models.inkling2_mini.activation import (
    QuantizedActivations,
    quantize_mxfp8,
    quantize_nvfp4,
)
from torad_tpu.models.inkling2_mini.expert_pallas import nvfp4_projection
from torad_tpu.models.inkling2_mini.grouping import grouped_experts
from torad_tpu.models.inkling2_mini.packed import decode_mxfp8, decode_nvfp4
from torad_tpu.models.inkling2_small.loader.safetensors_stream_loader import _E2M1_NP


class LayerState(NamedTuple):
    k: jax.Array
    v: jax.Array
    k_conv: jax.Array
    v_conv: jax.Array
    attn_conv: jax.Array
    mlp_conv: jax.Array


class _PagedLayer(NamedTuple):
    """A global visit's writable window and immutable prefix, never donated."""

    window: LayerState
    pages: tuple[jax.Array, jax.Array]


class Cache(NamedTuple):
    position: int
    capacity: int
    layers: tuple[LayerState | _PagedLayer, ...]


def _jit(fn):
    # Keep the eager model's narrowing conversions local to Mini executables.
    options = {"xla_allow_excess_precision": False} if jax.default_backend() == "tpu" else None
    return jax.jit(fn, compiler_options=options)


def _round(x, dtype):
    # On TPU a BF16 cast immediately widened by its consumer can disappear.
    if dtype == jnp.bfloat16 and x.dtype == jnp.float32 and jax.default_backend() == "tpu":
        x = lax.reduce_precision(x, exponent_bits=8, mantissa_bits=7)
    return x.astype(dtype)


def _rms(x):
    x = x.astype(jnp.float32)
    var = jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6
    return x * (1.0 / lax.optimization_barrier(jnp.sqrt(var)))


def _norm(x, weight):
    """Weighted norms return BF16 even when the residual mix arrived in FP32."""
    return _round(_rms(x) * weight.astype(jnp.bfloat16), jnp.bfloat16)


def _clip(x, limit, scale=None, tau=None):
    y = x.astype(jnp.float32)
    if scale is not None:
        y *= scale.astype(x.dtype).astype(jnp.float32)
    norm = jnp.linalg.norm(y, axis=-1, keepdims=True)
    y = _round(y * jnp.minimum(1.0, limit / (norm + 1e-6)), x.dtype)
    if tau is not None:
        y = _round(y.astype(jnp.float32) * tau, x.dtype)
    return y


def _dot(equation, x, y, *, output_dtype=None):
    """Use the activation's operand dtype and accumulate in FP32."""
    precision = lax.Precision.HIGHEST if x.dtype == jnp.float32 else lax.Precision.DEFAULT
    out = jnp.einsum(equation, x, y.astype(x.dtype), precision=precision, preferred_element_type=jnp.float32)
    return _round(out, output_dtype or x.dtype)


def _linear(x, weight, *, output_dtype=None):
    if x.dtype == jnp.bfloat16 and x.shape[:-1] in ((), (1,)) and jax.default_backend() == "tpu":
        # TPU GEMV contracts differently from grouped GEMM. Keep two rows
        # through the dot, then discard the duplicate before any consumer.
        rows = jnp.broadcast_to(x, (2, x.shape[-1]))
        out = lax.dot_general(rows, weight.astype(x.dtype), (((1,), (1,)), ((), ())),
                              preferred_element_type=jnp.float32, precision=lax.Precision.DEFAULT)
        out = lax.optimization_barrier(out)[:1].reshape(*x.shape[:-1], weight.shape[0])
        return _round(out, output_dtype or x.dtype)
    return _dot("...d,od->...o", x, weight, output_dtype=output_dtype)


def _k_group_linear(x, weight, *, output_dtype=None, group_size=1024):
    """BF16 matmul with FP32 accumulation in ordered K-groups (vLLM ops/linear.py)."""
    x_bf16 = x.astype(jnp.bfloat16)
    w_bf16 = weight.astype(jnp.bfloat16)
    k = x_bf16.shape[-1]
    total = None
    for start in range(0, k, group_size):
        end = min(start + group_size, k)
        partial = _linear(x_bf16[..., start:end], w_bf16[:, start:end], output_dtype=jnp.float32)
        if total is None:
            total = partial
        else:
            total = total + lax.optimization_barrier(partial)
    return _round(total, output_dtype or x_bf16.dtype)


def _mix(states, queries, count=None):
    """Attend over completed blocks followed by the partial block, all in FP32."""
    states = _rms(states)
    scores = _dot("std,qd->qts", states, jnp.atleast_2d(queries))
    if count is not None:
        slots = jnp.arange(len(states))
        scores = jnp.where((slots < count) | (slots == len(states) - 1), scores, -jnp.inf)
    probs = jax.nn.softmax(scores * states.shape[-1]**-0.5, axis=-1)
    return _dot("qts,std->qtd", probs, states)


def _messages(bank, queries):
    """Mix the previous pass's completed block and final state for each query."""
    if bank.shape[1] == 1024:
        # Keep the FP32 reduction shape of the original controller inputs.
        # A page-wide sum can cross the next BF16 midpoint. This also bounds
        # the four-query product at 9 MiB rather than 72 MiB per core visit.
        tiles = bank.reshape(2, 8, 128, -1).swapaxes(0, 1)
        mixed = lax.map(lambda tile: _messages(tile, queries), tiles)
        return mixed.swapaxes(0, 1).reshape(len(queries), *bank.shape[1:])

    states = _rms(bank).swapaxes(0, 1)  # [tokens, 2, hidden]
    # A singleton scan and a rolled scan can lower the two tiny contractions
    # differently. Keep both FP32 products separate from their reductions.
    products = queries.astype(jnp.float32)[:, None, None, :] * states[None]
    logits = jnp.sum(lax.optimization_barrier(products), axis=-1)
    probs = jax.nn.softmax(logits * states.shape[-1]**-0.5, axis=-1)
    terms = lax.optimization_barrier(probs[..., None] * states[None])
    return terms[:, :, 0] + terms[:, :, 1]


def _control(x, message, w, branch, *, checkpoint=False):
    prefix = f"controllers.{branch}."
    x, message = x.astype(jnp.float32), message.astype(jnp.float32)
    inputs = _round(jnp.concatenate((_rms(x), _rms(message)), axis=-1), jnp.bfloat16)
    if checkpoint:
        # Native vLLM (loop.py) runs k-grouped BF16 down_weight and BF16xBF16->FP32
        # gain/forget projections without widening hidden to FP32.
        h = _k_group_linear(inputs, w[prefix + "down_weight"], output_dtype=jnp.bfloat16)
        gain = jnp.tanh(_linear(h, w[prefix + "gain_weight"], output_dtype=jnp.float32))
        forget = jnp.tanh(_linear(h, w[prefix + "forget_weight"], output_dtype=jnp.float32))
    else:
        h = _linear(inputs, w[prefix + "down_weight"]).astype(jnp.float32)
        gain = jnp.tanh(_linear(h, w[prefix + "gain_weight"]))
        forget = jnp.tanh(_linear(h, w[prefix + "forget_weight"]))
    return (1 - forget) * x + gain * message


def _convolve(x, past, weight, dynamic=None):
    """Causal four-tap convolution. History holds raw inputs, oldest first."""
    history = jnp.concatenate((past, x.astype(past.dtype)))
    taps = weight.astype(jnp.float32)
    if dynamic is None:
        taps = taps[:, 0, :].T  # [channels, 1, 4] in chronological order
    else:
        # Global taps are current-first. Share each dynamic tap within its KV head.
        static = taps.reshape(4, 1, dynamic.shape[1], -1)
        delta = dynamic.astype(jnp.float32).transpose(2, 0, 1)[..., None]
        taps = (static + delta).reshape(4, *x.shape)

    y = jnp.zeros_like(x, dtype=jnp.float32)
    for i in range(4):
        offset = i if dynamic is None else 3 - i
        y += history[offset:offset + len(x)].astype(jnp.float32) * taps[i]
    y = (y + history[3:].astype(jnp.float32)) / (math.sqrt(5) if dynamic is None else 3)
    return y.astype(x.dtype), history[-3:]


def _attend(q, k, v, profile, sink, distances, window, *, checkpoint=False):
    """GQA with a zero-valued sink and finite-support relative logits."""
    t, h, d = q.shape
    grouped = q.reshape(t, k.shape[1], h // k.shape[1], d)
    idx = distances[:, None, :]
    bias = jnp.take_along_axis(profile, jnp.clip(idx, 0, profile.shape[-1] - 1), axis=-1)
    bias = jnp.where(idx < profile.shape[-1], bias, 0)
    if checkpoint:
        # Native vLLM (ops/attention.py) keeps QK, scale-after-add bias, softmax,
        # and P@V accumulation in FP32 through gate and sink, rounding once to BF16.
        qk = _dot("tkgd,skd->tkgs", grouped, k, output_dtype=jnp.float32).reshape(t, h, -1)
        inv_scale = jnp.float32(math.sqrt(d))
        scores = (qk + bias.astype(jnp.float32) * inv_scale) * jnp.float32(d**-0.5)
        scores = jnp.where((idx >= 0) & (idx < window), scores, -jnp.inf)
        lse = jax.scipy.special.logsumexp(scores, axis=-1)
        probs = _round(jax.nn.softmax(scores, axis=-1), v.dtype)
        probs = probs.reshape(t, k.shape[1], h // k.shape[1], -1)
        out = _dot("tkgs,skd->tkgd", probs, v, output_dtype=jnp.float32).reshape(t, h, d)
        return out, lse
    scores = _dot("tkgd,skd->tkgs", grouped, k).reshape(t, h, -1)
    scores = _round(scores.astype(jnp.float32) * d**-0.5, q.dtype)
    scores = _round(scores.astype(jnp.float32) + bias.astype(jnp.float32), q.dtype)
    scores = jnp.where((idx >= 0) & (idx < window), scores, -jnp.inf)
    logits = jnp.concatenate((scores, sink[..., None]), axis=-1).astype(jnp.float32)
    probs = _round(jax.nn.softmax(logits, axis=-1)[..., :-1], v.dtype)
    probs = probs.reshape(t, k.shape[1], h // k.shape[1], -1)
    return _dot("tkgs,skd->tkgd", probs, v).reshape(t, h, d)


def _attention(cfg, w, state, inputs, start, *, shared_attention=False, pages=None, checkpoint=False):
    q_in, k_in, v_in = inputs
    t = len(q_in)
    h, d = cfg["num_attention_heads"], cfg["head_dim"]
    kv = cfg["num_key_value_heads"]
    local = "attn_norm.weight" in w
    positions = start + jnp.arange(t)

    def project_kv(branch, x, past):
        prefix = f"attn.{branch}_sconv."
        raw = _linear(x, w[f"attn.w{branch}_dv.weight"])
        if local:
            return _convolve(raw, past, w[prefix + "weight"])
        dyn = _linear(x, w[prefix + "weight_proj"]).reshape(t, kv, 4)
        return _convolve(raw, past, w[prefix + "static_w"], dyn)

    k, k_conv = project_kv("k", k_in, state.k_conv)
    v, v_conv = project_kv("v", v_in, state.v_conv)
    k = _clip(k.reshape(t, kv, d), cfg["qk_l2_clip_threshold"]).astype(state.k.dtype)
    v = _rms(v.reshape(t, kv, d)).astype(state.v.dtype)
    tau = None
    if not local:
        tau = 1 + cfg["log_scaling_alpha"] * jnp.log(
            jnp.maximum(1, (positions + 1) / cfg["log_scaling_n_floor"])
        )
        tau = tau[:, None, None]
    q = _linear(q_in, w["attn.wq_du.weight"]).reshape(t, h, d)
    q = _clip(q, cfg["qk_l2_clip_threshold"], w["attn.q_l2_clip.scale"], tau)
    r = _linear(q_in, w["attn.wr_du.weight"]).reshape(t, h, cfg["d_rel"])
    r = _clip(r, cfg["rel_l2_clip_threshold"], w["attn.rel_l2_clip.scale"], tau)
    if shared_attention:
        from torad_tpu.models.inkling2_mini.shared_attention import attend

        y, keys, values = attend(
            q, k, v, r, w["attn.rel_logits_proj.proj"].astype(r.dtype),
            _linear(q_in, w["attn.attn_sink_proj.weight"]),
            _linear(q_in, w["attn.gate_attn.weight"]),
            state.k, state.v, start, local=local, pages=pages,
        )
        return _linear(y, w["attn.wo_ud.weight"]), keys, values, k_conv, v_conv

    profile = _dot("thr,rs->ths", r, w["attn.rel_logits_proj.proj"])
    sink = _linear(q_in, w["attn.attn_sink_proj.weight"])

    # One token enters the ring per scan step. The overwritten slot is
    # exactly one window old, so no still-visible key is displaced.
    size = len(state.k)
    slot = start % size
    keys = state.k.at[slot].set(k[0])
    values = state.v.at[slot].set(v[0])
    age = (start - jnp.arange(size)) % size
    distances = jnp.where(age <= start, age, -1)[None, :]
    if checkpoint:
        y_f32, lse = _attend(q, keys, values, profile, sink, distances, size, checkpoint=True)
        gate = jax.nn.sigmoid(_linear(q_in, w["attn.gate_attn.weight"]).astype(jnp.float32))
        sink_scale = jax.nn.sigmoid(lse - sink.astype(jnp.float32))
        y = _round((y_f32.reshape(t, -1) * gate) * jnp.repeat(sink_scale, d, axis=-1), q.dtype)
    else:
        y = _attend(q, keys, values, profile, sink, distances, size)
        gate = jax.nn.sigmoid(_linear(q_in, w["attn.gate_attn.weight"]).astype(jnp.float32))
        y = (y.reshape(t, -1).astype(jnp.float32) * gate).astype(y.dtype)
    out = _linear(y, w["attn.wo_ud.weight"])
    return out, keys, values, k_conv, v_conv


def _route(logits, bias, top_k, scale, *, expert_mode="transformers"):
    logits = logits.astype(jnp.float32)
    scores = jax.nn.sigmoid(logits)
    _, ids = lax.top_k(scores + bias, top_k)
    if expert_mode == "checkpoint":
        # Selection uses biased scores, but the native gamma is normalized
        # from the unbiased log-sigmoids, including for saturated logits.
        selected = jnp.take_along_axis(logits, ids, axis=-1)
        logp = jnp.minimum(selected, 0) - jnp.log1p(jnp.exp(-jnp.abs(selected)))
        peak = logp.max(axis=-1, keepdims=True)
        shifted = jnp.exp(logp - peak)
        if top_k == 8:
            a, b, c, d, e, f, g, h = jnp.split(shifted, 8, axis=-1)
            total = ((a + c) + (b + d)) + ((e + g) + (f + h))
        else:
            total = shifted.sum(axis=-1, keepdims=True)
        weights = jnp.exp(logp - (peak + jnp.log(total)))
    else:
        selected = jnp.take_along_axis(scores, ids, axis=-1)
        weights = selected / (selected.sum(axis=-1, keepdims=True) + 1e-20)
    return ids, weights * scale


def _router(cfg, w, x, *, expert_mode="transformers"):
    if expert_mode == "checkpoint":
        # Native vLLM (ops/linear.py + ops/moe.py) runs BF16xBF16->FP32 in ordered 1024-wide K groups.
        logits = _k_group_linear(x, w["mlp.gate.weight"], output_dtype=jnp.float32)
    else:
        logits = _linear(x.astype(jnp.float32), w["mlp.gate.weight"])
    return _route(logits, w["mlp.gate.bias"], cfg["num_experts_per_tok"], cfg["route_scale"],
                  expert_mode=expert_mode)


# On v5p a 1152-row dot changes the reduction order. 1280 matches the
# original 2304-row result; discard padding only after the full contraction.
_NV_ROWS = 1152
_NV_PAD = 1280 - _NV_ROWS


@partial(jax.jit, static_argnums=(2,))
def _pair_nvfp4(packed, scales, name):
    """Pair output rows instead of adjacent input columns, one expert at a time."""
    def pair(planes):
        p, s = planes
        if name == "w13":
            lo, hi = p[::2], p[1::2]  # Gate and up.
            s = jnp.stack((s[::2], s[1::2]))
        else:
            lo, hi = jnp.split(p, 2)
            s = s.reshape(2, _NV_ROWS, -1)
        even = (lo & 15) | ((hi & 15) << 4)
        odd = (lo >> 4) | (hi & 240)
        paired = jnp.stack((even, odd), axis=-1).reshape(_NV_ROWS, -1)
        return (jnp.pad(paired, ((0, _NV_PAD), (0, 0))),
                jnp.pad(s, ((0, 0), (0, _NV_PAD), (0, 0))))

    return lax.map(pair, (packed, scales))


def _paired_linear(x, packed, scales, outer, name):
    def half(codes, scale):
        # E2M1 x E4M3 fits exactly in BF16. Keep the outer multiply in FP32.
        inner = lax.bitcast_convert_type(scale, jnp.float8_e4m3fn).astype(jnp.bfloat16)
        values = jnp.asarray(_E2M1_NP, jnp.bfloat16)[codes].reshape(*scale.shape, 16)
        weight = (values * inner[..., None]).astype(jnp.float32) * outer
        return _linear(x, weight.reshape(packed.shape).astype(jnp.bfloat16))[..., :_NV_ROWS]

    lo = half(packed & 15, scales[0])
    hi = half(packed >> 4, scales[1])
    if name == "w13":
        return jnp.stack((lo, hi), axis=-1).reshape(*x.shape[:-1], 2 * _NV_ROWS)
    return jnp.concatenate((lo, hi), axis=-1)


def _expert_linear(x, w, name, expert):
    """Gather one expert before unpacking; never widen a whole expert bank."""
    base = "mlp.experts." + name + "_weight"
    packed = w[base][expert]
    scales = w[base + "_scale"][expert]
    if base + "_amax" in w:
        # Transformers casts the expert amax to the model dtype before decoding.
        amax = _round(w[base + "_amax"][expert], x.dtype).astype(jnp.float32)
        outer = amax / w[base + "_outer_scale_denominator"][0]
        if scales.ndim == 3:
            return _paired_linear(x, packed, scales, outer, name)
        nibbles = jnp.stack((packed & 15, packed >> 4), axis=-1)
        values = jnp.asarray(_E2M1_NP)[nibbles].reshape(*scales.shape, 16)
        inner = lax.bitcast_convert_type(scales, jnp.float8_e4m3fn).astype(jnp.float32)
        values = values * inner[..., None] * outer
    else:
        values = lax.bitcast_convert_type(packed, jnp.float8_e4m3fn).astype(jnp.float32)
        values = values.reshape(*scales.shape, 32) * jnp.exp2(scales.astype(jnp.float32) - 127)[..., None]
    return _linear(x, values.reshape(packed.shape[0], -1))


def _encode_expert(x, w, name):
    if f"mlp.experts.{name}_weight_amax" in w:
        return quantize_nvfp4(x)
    return quantize_mxfp8(x)


def _checkpoint_linear(x: QuantizedActivations, w, name, expert, *, grouped_pallas=False):
    """Project the original bytes of one selected expert, preserving logical groups."""
    base = f"mlp.experts.{name}_weight"
    codes = w[base][expert]
    scales = w[base + "_scale"][expert]
    if base + "_amax" not in w:
        return _checkpoint_dot(x, codes, scales)

    def project(rows, packed, bits, amax, denominator):
        return nvfp4_projection(
            rows.codes, rows.scale_bits, rows.outer_amax.reshape(-1), rows.outer_denominator.reshape(-1),
            packed, bits, amax.reshape(1), denominator.reshape(1),
        )

    args = x, codes, scales, w[base + "_amax"][expert], w[base + "_outer_scale_denominator"][0]
    width = {"w13": 1152, "w2": 576}[name]
    supported = x.codes.shape == (1, width) or (grouped_pallas and x.codes.shape == (128, width))
    if supported and codes.shape == (2304, width):
        # Placement is known at lowering, not necessarily while tracing.
        return lax.platform_dependent(*args, tpu=project, default=_checkpoint_dot)
    return _checkpoint_dot(*args)


def _checkpoint_dot(x, codes, scales, amax=None, denominator=None):
    decode = decode_nvfp4 if amax is not None else decode_mxfp8
    lhs = decode(x.codes, x.scale_bits)

    def contract(row):
        rhs = decode(*row)
        return jnp.dot(lhs, rhs, preferred_element_type=jnp.float32)

    # Bound decoded weight storage by output rows, never split or reorder K.
    out = lax.map(contract, (codes, scales), batch_size=128).T
    if amax is not None:
        # Mini's native W13 and W2 both form one FP32 row scale before
        # applying it to the accumulator. Subnormal scales can flush on CPU.
        denom = x.outer_denominator * denominator
        if denom.ndim == 1:
            denom = denom[:, None]  # Row factors broadcast over output columns.
        alpha = (x.outer_amax * amax) * (jnp.float32(1) / denom)
        out *= alpha
    return _round(out, jnp.bfloat16)


def _project_expert(cfg, w, expert, rows, gamma=None, *, grouped_pallas=False):
    """Project a matrix of token rows through one interleaved gate/up and down pair."""
    linear = partial(_checkpoint_linear, grouped_pallas=grouped_pallas) if gamma is not None else _expert_linear
    pair = linear(rows, w, "w13", expert).astype(jnp.float32)
    gate, up = pair[..., 0::2], pair[..., 1::2]
    gate_cap, up_cap = cfg["mlp_gate_softcap"], cfg["mlp_up_softcap"]
    act = gate_cap * jnp.tanh(gate / gate_cap) * jax.nn.sigmoid(gate)
    act *= up_cap * jnp.tanh(up / up_cap)
    if gamma is not None:
        # Native SwiGLU includes the FP32 route weight before BF16 rounding.
        act = _encode_expert(_round(act * gamma, jnp.bfloat16), w, "w2")
    else:
        act = act.astype(rows.dtype)
    return linear(act, w, "w2", expert)


def _combine(projected, ids=None, weights=None):
    """Native rows are already weighted and sum in router slot order."""
    ordered = projected.astype(jnp.float32)
    if weights is not None:
        # Transformers applies weights after W2 and adds in expert ID order.
        order = jnp.argsort(ids, axis=1, stable=False)
        ordered = jnp.take_along_axis(ordered * weights[..., None], order[..., None], axis=1)
    total = lax.fori_loop(0, ordered.shape[1], lambda i, acc: acc + ordered[:, i],
                          jnp.zeros_like(ordered[:, 0]))
    return total.astype(projected.dtype)


def _experts(cfg, w, x, ids, weights, *, expert_mode="transformers", grouped_pallas=False):
    checkpoint = expert_mode == "checkpoint"
    if checkpoint:
        # W13 inputs belong to tokens; W2 inputs belong to individual slots.
        encoded = _encode_expert(x, w, "w13")
        if len(x) == 1:
            # The checkpoint already weights W2 inputs in router order.
            # Accumulate each rounded row directly, without materializing K
            # rows and scanning them again. Keep the singleton projections.
            def accumulate(total, route):
                y = _project_expert(cfg, w, route[0], encoded, route[1])
                return total + y.astype(jnp.float32), None

            total, _ = lax.scan(accumulate, jnp.zeros_like(x, dtype=jnp.float32),
                                (ids[0], weights[0]))
            return total.astype(jnp.bfloat16)

        def project(expert, slots):
            tokens = slots // ids.shape[1]
            rows = jax.tree.map(lambda a: a[tokens] if a.ndim else a, encoded)
            # Only the page path opts in. A 128-token tail has the same
            # group width, but must retain the original JAX projection.
            return _project_expert(cfg, w, expert, rows, weights.ravel()[slots, None],
                                   grouped_pallas=grouped_pallas and len(x) > 128)
    else:
        project = partial(_project_expert, cfg, w)

        if len(x) == 1:
            projected = lax.map(lambda expert: project(expert, x), ids[0])
            return _combine(projected.swapaxes(0, 1), ids, weights)

    projected = grouped_experts(x, ids, cfg["n_routed_experts"], project, by_slot=checkpoint)
    return _combine(projected) if checkpoint else _combine(projected, ids, weights)


def _attend_and_route(cfg, w, state, x, blocks, before, after, bank, start, *,
                      expert_mode, shared_attention=False):
    pages = None
    if isinstance(state, _PagedLayer):
        state, pages = state
    messages = None if bank is None else _messages(bank, w["messages"])
    local = "attn_norm.weight" in w
    if "attn_query" in w:
        mixed = _mix(jnp.concatenate((blocks, x[None])), w["attn_query"], before)
    else:
        mixed = x[None]
    checkpoint = expert_mode == "checkpoint"
    inputs = []
    for i, branch in enumerate(("q", "k", "v")):
        z = mixed[0 if local else i]
        if messages is not None:
            z = _control(z, messages[i], w, "attn" if i == 0 else branch, checkpoint=checkpoint)
        norm = "attn_norm.weight" if local else branch + "_input_norm.weight"
        inputs.append(_norm(z, w[norm]))
    attn, k, v, kc, vc = _attention(
        cfg, w, state, inputs, start, shared_attention=shared_attention, pages=pages,
        checkpoint=checkpoint,
    )
    attn, ac = _convolve(attn, state.attn_conv, w["attn_sconv.weight"])
    # A boundary commits the incoming block and begins a new partial sum.
    blocks = jnp.where(after != before, blocks.at[after - 1].set(x), blocks)
    attn = attn.astype(jnp.float32)
    residual = jnp.where(after != before, attn, x + attn)
    z = _mix(jnp.concatenate((blocks, residual[None])), w["mlp_query"], after)[0]
    if messages is not None:
        z = _control(z, messages[3], w, "mlp", checkpoint=checkpoint)
    rows = _norm(z, w["mlp_norm.weight"])
    ids, weights = _router(cfg, w, rows, expert_mode=expert_mode)
    state = LayerState(k, v, kc, vc, ac, state.mlp_conv)
    if shared_attention:
        return state, (residual, blocks, rows, ids, weights)
    return state, (residual[0], blocks[:, 0], rows[0], ids[0], weights[0])


def _visit(cfg, w, state, x, blocks, before, after, bank, start, *,
           trace_routes=False, expert_mode="transformers", shared_attention=False):
    # The baseline keeps all projections through routing at decode shape:
    # TPU matrix-vector and matrix-matrix reductions can differ.
    def step(history, inputs):
        token, depth, messages, position = inputs
        return _attend_and_route(
            cfg, w, history, token[None], depth[:, None], before, after,
            None if messages is None else messages[:, None], position, expert_mode=expert_mode,
        )

    if shared_attention:
        state, (residual, blocks, rows, ids, weights) = _attend_and_route(
            cfg, w, state, x, blocks, before, after, bank, start,
            expert_mode=expert_mode, shared_attention=True,
        )
    else:
        messages = None if bank is None else bank.swapaxes(0, 1)
        inputs = (x, blocks.swapaxes(0, 1), messages, start + jnp.arange(len(x)))
        state, (residual, depth, rows, ids, weights) = lax.scan(step, state, inputs)

    # No MLP result feeds a later router in this visit. Restore token order
    # before the causal post-MLP convolution advances its own raw history.
    ffn = _experts(cfg, w, rows, ids, weights, expert_mode=expert_mode,
                   grouped_pallas=shared_attention)
    ffn, history = _convolve(ffn, state.mlp_conv, w["mlp_sconv.weight"])
    out = (residual + ffn).astype(x.dtype)
    if not shared_attention:
        blocks = depth.swapaxes(0, 1)
    return out, blocks, state._replace(mlp_conv=history), ids if trace_routes else None


def _embed(ids, table, norm, *, n_blocks):
    """Build the initial hidden state and empty attention-residual blocks together."""
    x = _norm(table[ids].astype(jnp.bfloat16), norm)
    return x, jnp.zeros((n_blocks, *x.shape), x.dtype)


@jax.jit
def _restart(blocks, x):
    """Previous pass's second core-block input and final hidden."""
    return jnp.stack((blocks[2], x))


def _readout(x, blocks, query, norm, head, cap, *, vocab_size=None, checkpoint=False):
    last = jnp.concatenate((blocks[:, -1:], x[None, -1:]))
    hidden = _mix(last, query)[0, 0]
    # Native Mini keeps the BF16 unembedding's FP32 accumulator through
    # softcapping. Transformers narrows it before the same FP32 softcap.
    dtype = jnp.float32 if checkpoint else jnp.bfloat16
    logits = _linear(_norm(hidden, norm), head, output_dtype=dtype).astype(jnp.float32)
    return (cap * jnp.tanh(logits / cap))[:vocab_size]


def _prefill_widths(length: int, *, expert_mode: str, shared_attention: bool) -> Iterator[int]:
    """Use whole pages only for the opt-in blockwise checkpoint graph."""
    widths = (128, 32)
    if shared_attention and expert_mode == "checkpoint":
        from torad_tpu.models.inkling2_mini.shared_attention import PAGE

        # One page fills the local ring and crosses at most one global seal,
        # even on an unaligned cache hit. Keep the original tail contractions:
        # a 64-row projection can change cached keys.
        widths = (PAGE, *widths)
    for width in widths:
        count, length = divmod(length, width)
        yield from repeat(width, count)
    if length:
        yield length


class MiniModel:
    """One-device fixed-loop text target. Cache values belong to visits, not weights."""

    def __init__(
        self, config: dict, weights: dict[str, jax.Array], *,
        on_visit: Callable[[int, jax.Array, jax.Array], None] | None = None,
        expert_mode: str = "transformers",
        shared_attention: bool = False,
    ):
        """Take ownership of weights and optionally observe each layer visit.

        "transformers" stages production NVFP4 banks in place. "checkpoint"
        takes original, unstaged banks and encodes both expert inputs.
        shared_attention opts into blockwise Small BF16 kernels on TPU and
        full-page checkpoint prefill. This changes score rounding and projection
        shapes, not the reference path.
        on_visit receives (owner, post-layer hidden states, routed IDs) per chunk.
        """
        if expert_mode not in ("transformers", "checkpoint"):
            raise ValueError(f"Unknown expert_mode: {expert_mode!r}")
        if shared_attention:
            geometry = tuple(config[key] for key in (
                "num_attention_heads", "num_key_value_heads", "head_dim", "d_rel",
                "sliding_window_size", "log_scaling_n_floor",
            ))
            if geometry != (24, 8, 128, 16, 1024, 8192):
                raise ValueError("Shared attention requires Mini geometry and the 8192 log floor")
        self.shared_attention = shared_attention
        self.config = config
        self.weights = weights
        self.device = weights["model.llm.embed.weight"].device
        self._on_visit = on_visit
        self._prefill_widths = partial(_prefill_widths, expert_mode=expert_mode,
                                       shared_attention=shared_attention)
        self._run_layer = _jit(partial(_visit, config, trace_routes=on_visit is not None,
                                       expert_mode=expert_mode, shared_attention=shared_attention))
        width = config["n_layers_per_attn_res_block"]
        n_blocks = config["num_hidden_layers"] // width
        # Python scalars passed into each layer JIT would upload again on
        # every visit. Only the absolute position changes from tile to tile.
        depths, self._logit_cap = jax.device_put(
            (tuple(range(n_blocks + 1)), config["final_logit_softcapping"]), self.device,
        )
        self._boundaries = tuple(
            (depths[(i + width - 1) // width], depths[i // width + 1])
            for i in range(config["num_hidden_layers"])
        )
        self._run_embed = _jit(partial(_embed, n_blocks=n_blocks))
        self._run_readout = _jit(partial(_readout, vocab_size=config["unpadded_vocab_size"],
                                         checkpoint=expert_mode == "checkpoint"))
        loop = config["loop_config"]
        lo, hi = loop["core_start"], loop["core_end"]
        self._owners = (*range(lo), *tuple(range(lo, hi)) * loop["num_passes"],
                        *range(hi, config["num_hidden_layers"]))
        self._restarts = (hi, hi + hi - lo)
        self._end = self._restarts[-1] + hi - lo
        self._layers = []
        q = weights["model.llm.middle_cycle_cross_pass_queries"]
        kv = weights["model.llm.middle_cycle_cross_pass_kv_queries"]
        for i in range(config["num_hidden_layers"]):
            prefix = f"model.llm.layers.{i}."
            if expert_mode == "transformers":
                # Replace each source bank before taking layer references. Bound
                # staging scratch to one projection even with asynchronous dispatch.
                for name, width in (("w13", 2304), ("w2", 1152)):
                    key = f"{prefix}mlp.experts.{name}_weight"
                    if key + "_amax" in weights and weights[key].shape[1:] == (2304, width // 2):
                        scale = key + "_scale"
                        weights[key], weights[scale] = jax.block_until_ready(
                            _pair_nvfp4(weights[key], weights[scale], name)
                        )
            layer = {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
            if i:
                layer["attn_query"] = weights[f"model.llm.attn_res.attn_queries.{i - 1}"]
            layer["mlp_query"] = weights[f"model.llm.attn_res.mlp_queries.{i}"]
            if lo <= i < hi:
                j = 2 * (i - lo)
                layer["messages"] = jnp.stack((q[j], kv[j], kv[j + 1], q[j + 1]))
            self._layers.append(layer)

    def init_cache(self, capacity: int) -> Cache:
        cfg = self.config
        if not 0 < capacity <= cfg["model_max_length"]:
            raise ValueError("Invalid cache capacity")
        h, d = cfg["num_key_value_heads"], cfg["head_dim"]

        def zeros(*shape):
            return jnp.zeros(shape, dtype=jnp.bfloat16, device=self.device)

        # Immutable arrays can share their empty backing until the first write.
        if self.shared_attention:
            from torad_tpu.models.inkling2_mini.shared_attention import page_shape, ring_shape

            local = zeros(*ring_shape(local=True))
            full = zeros(*ring_shape(local=False))
            pool = zeros(*page_shape(capacity))
        else:
            local = zeros(min(capacity, cfg["sliding_window_size"]), h, d)
            full = zeros(capacity, h, d)
        kv_conv = zeros(3, h * d)
        post = zeros(3, cfg["hidden_size"])
        layers = []
        for owner in self._owners:
            is_local = owner in cfg["local_layer_ids"]
            cache = local if is_local else full
            state = LayerState(cache, cache, kv_conv, kv_conv, post, post)
            if self.shared_attention and not is_local:
                state = _PagedLayer(state, (pool, pool))
            layers.append(state)
        return Cache(0, capacity, tuple(layers))

    def _chunk(self, ids, cache):
        cfg = self.config
        w = self.weights
        x, blocks = self._run_embed(ids, w["model.llm.embed.weight"], w["model.llm.embed_norm.weight"])
        position = jax.device_put(cache.position, self.device)
        states = []
        bank = None
        for visit, owner in enumerate(self._owners):
            if visit == cfg["loop_config"]["core_start"]:
                prelude = x, blocks
            if visit in self._restarts:
                bank = _restart(blocks, x)
                x, blocks = prelude
            if visit == self._end:
                bank = None
            previous = cache.layers[visit]
            x, blocks, state, choices = self._run_layer(
                self._layers[owner], previous, x, blocks,
                *self._boundaries[owner], bank, position,
            )
            if isinstance(previous, _PagedLayer):
                from torad_tpu.models.inkling2_mini.shared_attention import seal_pages

                pages = seal_pages(previous.pages, state.k, state.v, cache.position, len(ids))
                state = _PagedLayer(state, pages)
            if self._on_visit is not None:
                self._on_visit(owner, x, choices)
            states.append(state)
        return x, blocks, Cache(cache.position + len(ids), cache.capacity, tuple(states))

    def prefill(self, token_ids: Sequence[int], cache: Cache) -> tuple[jax.Array, Cache]:
        """Advance by one or more tokens and return next-token logits and new history."""
        cfg = self.config
        if not len(token_ids) or any(not 0 <= i < cfg["unpadded_vocab_size"] for i in token_ids):
            raise ValueError("Expected nonempty, unpadded Mini token IDs")
        if cache.position + len(token_ids) > cache.capacity:
            raise ValueError("Input exceeds cache capacity")
        offset = 0
        for width in self._prefill_widths(len(token_ids)):
            ids = jax.device_put(jnp.asarray(token_ids[offset:offset + width], jnp.int32), self.device)
            x, blocks, cache = self._chunk(ids, cache)
            offset += width
        w = self.weights
        logits = self._run_readout(
            x, blocks, w["model.llm.attn_res.output_query"], w["model.llm.norm.weight"],
            w["model.llm.unembed.weight"], self._logit_cap,
        )
        return logits, cache

    def generate(self, token_ids: Sequence[int], *, max_new_tokens: int, eos_token_id: int) -> Iterator[int]:
        """Greedy continuation. The stop token is consumed, never yielded."""
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        cache = self.init_cache(len(token_ids) + max_new_tokens - 1)
        for _ in range(max_new_tokens):
            logits, cache = self.prefill(token_ids, cache)
            token = int(jnp.argmax(logits))
            if token == eos_token_id:
                return
            yield token
            token_ids = [token]
