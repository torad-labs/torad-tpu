"""Mini decode: independent controller arithmetic and chronological verify state."""

from __future__ import annotations

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from ml_dtypes import bfloat16

from torad_tpu.models.inkling2_mini.decode_fusion import (
    accepted_conv_pallas,
    controlled_norm_pallas,
    post_conv_controlled_norm_q8_pallas,
    post_conv_norm_q8_pallas,
    post_conv_res_2d_pallas,
)
from torad_tpu.models.inkling2_mini.kernels_fast import (
    bf16_dense_nk_pallas,
    mini_ep4_fused_router_small_moe_pallas,
    mini_ep4_fused_small_moe_pallas,
    mini_router_pallas,
)
from torad_tpu.models.inkling2_mini.moe_ep4_pallas import mini_ep4_moe_forward
from torad_tpu.kernels.primitives.fused import post_conv_res_q8_pallas_v3
from torad_tpu.models.inkling2_mini.sharding import mini_tp4_weight_specs
from torad_tpu.models.inkling2_mini.spec import HIDDEN_SIZE as D
from torad_tpu.models.inkling2_mini.spec import MiniControllerWeights, MiniMXFP8Bank
from tests.inkling2_mini.test_tp4_engine import (
    _check_v5p_aot_or_skip,
    _require_v5p8_topology,
)
from torad_tpu.models.inkling2_mini.tp4_engine import (
    _accepted_conv_state,
    _norm,
    _run_48_visits_unrolled,
    _select_accepted_conv_3,
    _wo_tp4,
)


def test_wo_tp4_rounds_only_the_sum():
    if len(jax.devices()) < 4:
        pytest.skip("Needs four CPU devices")
    mesh = Mesh(np.asarray(jax.devices()[:4]), ("tp",))
    x = jnp.ones((1, 512), jnp.bfloat16)
    w = np.zeros((1, 512, 128), dtype=bfloat16)
    w[0, 0, 0], w[0, 1, 0], w[0, 128, 0] = 256, 1, -256
    w[0, 0, 1] = 0.5

    # Chip 0 computes 257 exactly. Rounding it to BF16 before chip 1
    # cancels 256 changes the winning column, not just the final ULP.
    partials = w.astype(np.float32).reshape(4, 128, 128).sum(axis=1)
    early = partials.astype(bfloat16).astype(np.float32).sum(axis=0)
    np.testing.assert_array_equal(early[:2], [0, 0.5])
    assert np.argmax(early) == 1
    project = jax.shard_map(
        lambda x, w: _wo_tp4(x, w, 0, use_pallas=False),
        mesh=mesh, in_specs=(P(None, "tp"), P(None, "tp")), out_specs=P(),
    )
    out = jax.jit(project)(x, jnp.asarray(w))
    assert out.dtype == jnp.bfloat16
    np.testing.assert_array_equal(out[0, :2], [1, 0.5])
    assert int(jnp.argmax(out[0])) == 0


def test_wo_tp4_and_ep4_v5p_aot_keep_fp32_collectives():
    # A float32 psum in JAX can still lower to a BF16 TPU all-reduce.
    topo = _require_v5p8_topology()
    mesh = Mesh(np.asarray(topo.devices[:4]), ("tp",))
    s = jax.ShapeDtypeStruct
    bank = MiniMXFP8Bank(
        s((1, 128, D, D), jnp.float8_e4m3fn), s((1, 128, 72, D), jnp.bfloat16),
        s((1, 128, 1152, D), jnp.float8_e4m3fn), s((1, 128, 40, D), jnp.bfloat16),
    )

    def stage(x, w, ids, rw, bank):
        hidden = _wo_tp4(x, w, 0, use_pallas=True)
        return mini_ep4_moe_forward(
            hidden, ids, rw, bank, layer_idx=0, is_nvfp4=False,
            chip_rank=jax.lax.axis_index("tp"), use_pallas=True,
        )

    args = (
        s((8, 3072), jnp.bfloat16), s((1, 3072, D), jnp.bfloat16),
        s((8, 8), jnp.int32), s((8, 8), jnp.float32), bank,
    )
    specs = (P(None, "tp"), P(None, "tp"), P(), P(), mini_tp4_weight_specs().mxfp8)
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        fn = jax.jit(
            jax.shard_map(stage, mesh=mesh, in_specs=specs, out_specs=P(), check_vma=False),
            in_shardings=jax.tree.map(lambda p: NamedSharding(mesh, p), specs),
            out_shardings=NamedSharding(mesh, P()),
            compiler_options={"xla_allow_excess_precision": False},
        )
        hlo = fn.trace(*args).lower(lowering_platforms=("tpu",)).compile().as_text()
    sums = re.findall(r"= (\w+\[[^\]]+\])\S* all-reduce(?:-start)?\(", hlo.split("ENTRY ")[-1])
    assert sums == [f"f32[8,{D}]"] * 2


def test_decode_rms_matches_checkpoint_before_bf16_store():
    # A fused rsqrt lands across a BF16 midpoint at [2, 84] on CPU.
    from torad_tpu.models.inkling2_mini.inference import _norm as checkpoint_norm

    rng = np.random.default_rng(1)
    x = jnp.asarray(rng.standard_normal((8, D), dtype=np.float32), jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal(D, dtype=np.float32), jnp.bfloat16)
    np.testing.assert_array_equal(jax.jit(_norm)(x, w), jax.jit(checkpoint_norm)(x, w))


def _mix(states, query):
    scores = jnp.sum(states * query, axis=-1, keepdims=True) * jnp.float32(D**-0.5)
    p = jax.nn.softmax(scores, axis=0)
    return sum((p[i] * states[i] for i in range(len(states) - 1)), p[-1] * states[-1])


def _message(bank, query):
    # The engine uses sigmoid(score0 - score1), not two independent softmax
    # quotients. Their FP32 difference can cross a controller BF16 midpoint.
    scores = jnp.sum(bank * query, axis=-1, keepdims=True) * jnp.float32(D**-0.5)
    p = jax.nn.sigmoid(scores[0] - scores[1])
    return p * bank[0] + (1 - p) * bank[1]


def _control(dest, message, down, gf, gamma):
    # Independent grouped checkpoint projections with the existing VMEM
    # controller's rsqrt. Only inputs and the rank-64 hidden narrow to BF16.
    def rms(x):
        return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + jnp.float32(1e-6))

    inputs = jnp.concatenate((rms(dest), rms(message)), axis=-1).astype(jnp.bfloat16).astype(jnp.float32)
    down = down.astype(np.float32)
    h = sum(inputs[:, i:i+1024] @ down[i:i+1024] for i in range(0, 2 * D, 1024))
    h = h.astype(jnp.bfloat16).astype(jnp.float32)
    gain, forget = jnp.split(jnp.tanh(h @ gf.astype(np.float32)), 2, axis=-1)
    return (rms((1 - forget) * dest + gain * message) * gamma.astype(np.float32)).astype(jnp.bfloat16)


@pytest.mark.parametrize(("q", "count", "glob"), [(1, 1, False), (1, 3, True), (2, 2, False), (5, 2, True), (8, 3, False), (8, 3, True)])
def test_controlled_decode_tpu_interpret(q, count, glob):
    rng = np.random.default_rng(450 + q + count)

    def random(*shape, scale=1, dtype=bfloat16):
        return (rng.standard_normal(shape, dtype=np.float32) * scale).astype(dtype)

    core = 1
    ctrl = MiniControllerWeights(
        random(2, 4, D, dtype=np.float32),
        random(2, 2, 2 * D, 128, scale=0.016),
        random(2, 4, 64, 2 * D, scale=0.035),
    )
    blocks = random(4, q, D)
    cur = random(q, D)
    bank = random(2, q, D)
    x = jnp.asarray(cur, jnp.float32)
    normalized = x * (1.0 / jnp.sqrt(jnp.mean(x * x, axis=-1, keepdims=True) + jnp.float32(1e-6)))
    states = jnp.concatenate([blocks[:count].astype(np.float32), normalized[None]])
    queries, gammas = random(4, D, dtype=np.float32), random(4, D)
    expected = []
    for s in range(4):
        i = s if glob or s == 3 else 0
        msg = _message(jnp.asarray(bank, jnp.float32), ctrl.msg_queries[core, s])
        down = ctrl.down_pairs[core, s // 2, :, 64 * (s % 2):64 * (s % 2 + 1)]
        expected.append(_control(_mix(states, queries[i]), msg, down, ctrl.gain_forget[core, s], gammas[i]))

    if q == 1:
        # Row 0 is live; consecutive sublanes hold distinct completed blocks.
        blocks = np.pad(blocks[:, 0], ((0, 4), (0, 0)))
        cur = np.pad(cur, ((0, 7), (0, 0)))
        bank = np.pad(bank, ((0, 0), (0, 7), (0, 0)))
    ctl = jax.tree.map(jnp.asarray, ctrl)
    args = tuple(map(jnp.asarray, (blocks, cur, bank)))
    idx = slice(3) if glob else 0
    try:
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")):
            qkv = controlled_norm_pallas(
                *args, jnp.asarray(queries[idx]), jnp.asarray(gammas[idx]), ctl, core_idx=core, count=count,
            )
            mlp = controlled_norm_pallas(
                *args, jnp.asarray(queries[3]), jnp.asarray(gammas[3]), ctl, core_idx=core, count=count, mlp=True,
            )
            got = np.asarray(jnp.concatenate((qkv, mlp[None])))
    finally:
        pltpu.reset_tpu_interpret_mode_state()
    assert got.dtype == bfloat16
    np.testing.assert_array_equal(got[:, q:], 0)
    got_f = got[:, :q].astype(np.float32)
    exp_f = np.asarray(expected, np.float32)
    cos = float(np.dot(got_f.ravel(), exp_f.ravel()) / (np.linalg.norm(got_f) * np.linalg.norm(exp_f)))
    assert cos > 0.999999, f"cos={cos}"
    # Across CPU ISAs (e.g. AVX vs AVX512_BF16 vdpbf16ps), <0.05% of elements can shift by ~1-2 BF16
    # ULPs when one of the rank-64 controller hidden units crosses a BF16 rounding midpoint.
    assert float(np.mean(np.isclose(got_f, exp_f, atol=1e-4, rtol=0.008))) >= 0.999
    np.testing.assert_allclose(got_f, exp_f, atol=3e-3, rtol=2e-2)


def test_compact_and_verify_use_identical_live_controller_rows():
    # A [1,D] partial score can reduce differently from [8,D], even for
    # the same live token. Compare the actual stored BF16 words.
    rng = np.random.default_rng(833)

    def random(*shape, dtype=jnp.bfloat16, scale=1.0):
        return jnp.asarray(rng.standard_normal(shape, dtype=np.float32) * scale, dtype)

    ctrl = MiniControllerWeights(
        random(1, 4, D, dtype=jnp.float32),
        random(1, 2, 2 * D, 128, scale=0.012),
        random(1, 4, 64, 2 * D, scale=0.04),
    )
    cur, blocks, bank = random(8, D), random(4, 8, D), random(2, 8, D)
    queries, norm = random(4, D, dtype=jnp.float32), random(4, D)
    compact = jnp.pad(blocks[:, 0], ((0, 4), (0, 0)))
    try:
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")):
            for mlp in (False, True):
                i = 3 if mlp else 0
                opts = {"core_idx": 0, "count": 1, "mlp": mlp}
                full = controlled_norm_pallas(blocks, cur, bank, queries[i], norm[i], ctrl, **opts)
                single = controlled_norm_pallas(
                    compact, cur.at[1:].set(0), bank.at[:, 1:].set(0), queries[i], norm[i], ctrl, **opts,
                )
                np.testing.assert_array_equal(single[..., 0, :], full[..., 0, :])
    finally:
        pltpu.reset_tpu_interpret_mode_state()


@pytest.mark.parametrize("q", [1, 3, 8])
def test_controlled_decode_v5p_aot(q):
    t = 8 if q == 1 else q
    s = jax.ShapeDtypeStruct
    weights = MiniControllerWeights(
        s((12, 4, D), jnp.float32),
        s((12, 2, 2 * D, 128), jnp.bfloat16),
        s((12, 4, 64, 2 * D), jnp.bfloat16),
    )

    def visit(blocks, x, bank, queries, norms, ctrl):
        return (
            controlled_norm_pallas(blocks, x, bank, queries[0], norms[0], ctrl, core_idx=0, count=1),
            controlled_norm_pallas(blocks, x, bank, queries[:3], norms[:3], ctrl, core_idx=11, count=3),
            controlled_norm_pallas(blocks, x, bank, queries[3], norms[3], ctrl, core_idx=11, count=3, mlp=True),
        )

    args = (
        s((8, D) if q == 1 else (4, q, D), jnp.bfloat16), s((t, D), jnp.bfloat16),
        s((2, t, D), jnp.bfloat16), s((4, D), jnp.float32), s((4, D), jnp.bfloat16), weights,
    )
    assert _check_v5p_aot_or_skip(visit, args).generated_code_bytes > 0


@pytest.mark.parametrize("q", range(2, 9))
def test_verify_history_every_acceptance(q):
    # All 48 chronological visits, including the same physical core weights
    # seen three times. Advancing a lag by replay must give identical bits.
    rng = np.random.default_rng(q)
    past = rng.standard_normal((48, q + 1, 3, 128)).astype(bfloat16)
    new = rng.standard_normal((48, q + 1, q, 128)).astype(bfloat16)
    n = np.arange(q + 1, dtype=np.int32)[::-1]
    expected = past.copy()
    for b, count in enumerate(n):
        for token in range(count):
            expected[:, b, :2] = expected[:, b, 1:]
            expected[:, b, 2] = new[:, b, token]
    got = jax.jit(_select_accepted_conv_3)(past, new, n)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("q", [2, 5, 8])
def test_unstacked_verify_tpu_interpret(q):
    # No physical weight index is unique across passes. Tag *each* visit
    # independently, and leave the five padding rows poisoned.
    rng = np.random.default_rng(q)
    past = rng.standard_normal((48, 1, 8, 128)).astype(bfloat16)
    new = rng.standard_normal((48, 1, q, 128)).astype(bfloat16)
    history = np.concatenate([past[:, :, :3], new], axis=2)
    select = jax.jit(accepted_conv_pallas)
    try:
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")):
            for n in range(q + 1):
                got = np.asarray(select(past, tuple(new), jnp.array([n], jnp.int32)))
                np.testing.assert_array_equal(got[:, :, :3], history[:, :, n:n+3])
                np.testing.assert_array_equal(got[:, :, 3], 0)
    finally:
        pltpu.reset_tpu_interpret_mode_state()


def test_unrolled_verify_lags_follow_visits_not_physical_weights():
    # The two controlled passes reuse physical layers 6..17. Their histories
    # must not alias the first pass (or each other).
    physical = [*range(6), *(list(range(6, 18)) * 3), *range(18, 24)]
    rng = np.random.default_rng(888)
    raw = rng.standard_normal((4, 48, 1, 3, 128)).astype(bfloat16)
    past = rng.standard_normal((4, 48, 1, 8, 128)).astype(bfloat16)

    def delta(layer, visit):
        assert physical[visit] == layer
        return (jnp.int32(0),) * 4 + tuple(jnp.asarray(raw[:, visit]))

    def local(x, blocks, bank, layer, loc, swa, visit, *args, **kwargs):
        return (x, blocks), delta(layer, visit)

    def glob(x, blocks, bank, layer, idx, gv, visit, *args, **kwargs):
        return x, delta(layer, visit)

    x = jnp.zeros((3, 128), jnp.bfloat16)
    blocks = jnp.zeros((4, 3, 128), jnp.bfloat16)
    _, _, _, _, updates, _ = _run_48_visits_unrolled(x, blocks, local, glob, unstack_conv=True)
    try:
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")):
            lag = _accepted_conv_state((tuple(jnp.asarray(past)), updates), jnp.array([2], jnp.int32))
            got = np.asarray(jnp.stack(lag))
    finally:
        pltpu.reset_tpu_interpret_mode_state()
    expected = np.concatenate([past[:, :, :, 2:3], raw[:, :, :, :2]], axis=3)
    np.testing.assert_array_equal(got[:, :, :, :3], expected)
    np.testing.assert_array_equal(got[:, :, :, 3], 0)


@pytest.mark.parametrize(("q", "width"), [(2, 256), (5, D), (8, D)])
def test_unstacked_verify_v5p_aot(q, width):
    s = jax.ShapeDtypeStruct
    args = (
        s((48, 1, 8, width), jnp.bfloat16),
        (s((1, q, width), jnp.bfloat16),) * 48,
        s((1,), jnp.int32),
    )
    assert _check_v5p_aot_or_skip(accepted_conv_pallas, args).generated_code_bytes > 0


@pytest.mark.parametrize(("q", "streams", "is_block_start"), [(8, 1, False), (8, 3, False), (5, 1, True)])
def test_post_conv_norm_q8_pallas_matches_unfused(q, streams, is_block_start):
    from torad_tpu.models.inkling2_mini.tp4_engine import _attn_res_mix, _rms, _round_bf16

    rng = np.random.default_rng(100 + q + streams * 10 + int(is_block_start))
    res = jnp.asarray(rng.standard_normal((q, D)).astype(bfloat16))
    x_f32 = jnp.asarray(rng.standard_normal((q, D)).astype(np.float32))
    past_all = jnp.asarray(rng.standard_normal((4, 8, D)).astype(bfloat16))
    sconv_w = jnp.asarray(rng.standard_normal((2, 8, D)).astype(np.float32) * 0.25)
    blocks = jnp.asarray(rng.standard_normal((4, q, D)).astype(bfloat16))
    queries = jnp.asarray(rng.standard_normal((D,) if streams == 1 else (streams, D)).astype(np.float32) * 0.5)
    norm_w = jnp.asarray((1.0 + 0.1 * rng.standard_normal((D,) if streams == 1 else (streams, D))).astype(bfloat16))
    count = 2
    block_slot = 1

    try:
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")):
            got_res, got_norm, got_raw, got_blk = post_conv_norm_q8_pallas(
                res, x_f32, past_all, sconv_w, blocks, queries, norm_w,
                visit=2, phys_layer=1, count=count,
                add_residual=(not is_block_start),
                is_block_start=is_block_start, block_slot=block_slot,
            )
            ref_raw = x_f32.astype(jnp.bfloat16)
            ref_res = post_conv_res_q8_pallas_v3(
                res[None], ref_raw[None], past_all[:, None], sconv_w,
                layer_idx=2, w_idx=1, add_residual=(not is_block_start),
            )[0]
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    np.testing.assert_array_equal(np.asarray(got_raw), np.asarray(ref_raw))
    np.testing.assert_allclose(np.asarray(got_res, np.float32), np.asarray(ref_res, np.float32), atol=1e-2, rtol=1e-2)
    ref_blocks = blocks
    if is_block_start:
        ref_blk = _round_bf16(_rms(res))
        np.testing.assert_allclose(np.asarray(got_blk, np.float32), np.asarray(ref_blk, np.float32), atol=1e-2, rtol=1e-2)
        ref_blocks = blocks.at[block_slot].set(ref_blk)
    mixed = _attn_res_mix(ref_blocks, ref_res, queries, count)
    if streams == 1:
        ref_norm = _norm(mixed[0], norm_w)
    else:
        ref_norm = jnp.stack([_norm(mixed[s], norm_w[s]) for s in range(streams)], axis=0)
    np.testing.assert_allclose(np.asarray(got_norm, np.float32), np.asarray(ref_norm, np.float32), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(("q", "mlp", "is_block_start"), [(8, True, False), (8, True, True), (8, False, False)])
def test_post_conv_controlled_norm_q8_pallas_matches_unfused(q, mlp, is_block_start):
    from torad_tpu.models.inkling2_mini.tp4_engine import _rms, _round_bf16

    rng = np.random.default_rng(200 + q + int(mlp) * 10 + int(is_block_start))
    res = jnp.asarray(rng.standard_normal((q, D)).astype(bfloat16))
    x_f32 = jnp.asarray(rng.standard_normal((q, D)).astype(np.float32))
    past_all = jnp.asarray(rng.standard_normal((4, 8, D)).astype(bfloat16))
    sconv_w = jnp.asarray(rng.standard_normal((2, 8, D)).astype(np.float32) * 0.25)
    blocks = jnp.asarray(rng.standard_normal((4, q, D)).astype(bfloat16))
    bank = jnp.asarray(rng.standard_normal((2, q, D)).astype(bfloat16))
    queries = jnp.asarray(rng.standard_normal((D,)).astype(np.float32) * 0.5)
    norm_w = jnp.asarray((1.0 + 0.1 * rng.standard_normal((D,))).astype(bfloat16))
    controllers = MiniControllerWeights(
        msg_queries=jnp.asarray(rng.standard_normal((2, 4, D)).astype(np.float32) * 0.2),
        down_pairs=jnp.asarray(rng.standard_normal((2, 2, 2 * D, 128)).astype(bfloat16) * 0.05),
        gain_forget=jnp.asarray(rng.standard_normal((2, 4, 64, 2 * D)).astype(bfloat16) * 0.05),
    )
    count = 2
    block_slot = 1

    try:
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")):
            got_res, got_ctrl, got_raw, got_blk = post_conv_controlled_norm_q8_pallas(
                res, x_f32, past_all, sconv_w, blocks, bank, queries, norm_w, controllers,
                visit=2, phys_layer=1, core_idx=1, count=count,
                add_residual=(not is_block_start), mlp=mlp,
                is_block_start=is_block_start, block_slot=block_slot,
            )
            ref_raw = x_f32.astype(jnp.bfloat16)
            ref_res = post_conv_res_q8_pallas_v3(
                res[None], ref_raw[None], past_all[:, None], sconv_w,
                layer_idx=2, w_idx=1, add_residual=(not is_block_start),
            )[0]
            ref_blocks = blocks.at[block_slot].set(_round_bf16(_rms(res))) if is_block_start else blocks
            ref_ctrl = controlled_norm_pallas(
                ref_blocks, ref_res, bank, queries, norm_w, controllers,
                core_idx=1, count=count, mlp=mlp,
            )
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    np.testing.assert_array_equal(np.asarray(got_raw), np.asarray(ref_raw))
    np.testing.assert_array_equal(np.asarray(got_res), np.asarray(ref_res))
    np.testing.assert_allclose(np.asarray(got_ctrl, np.float32), np.asarray(ref_ctrl, np.float32), atol=2e-2, rtol=2e-2)
    if is_block_start:
        np.testing.assert_allclose(np.asarray(got_blk, np.float32), np.asarray(_round_bf16(_rms(res)), np.float32), atol=1e-2, rtol=1e-2)


def test_post_conv_res_2d_pallas_and_bf16_dense_nk_pallas():
    rng = np.random.default_rng(303)
    res = jnp.asarray(rng.standard_normal((8, D)).astype(bfloat16))
    x_f32 = jnp.asarray(rng.standard_normal((8, D)).astype(np.float32))
    past_all = jnp.asarray(rng.standard_normal((4, 8, D)).astype(bfloat16))
    sconv_w = jnp.asarray(rng.standard_normal((2, 8, D)).astype(np.float32) * 0.25)

    # Non-128-multiple N=592 (1*512 + 80 tail, mirrors 50256 = 98*512 + 80!)
    x_unemb = jnp.asarray(rng.standard_normal((7, D)).astype(bfloat16))
    w_nk = jnp.asarray(rng.standard_normal((592, D)).astype(bfloat16) * 0.05)

    try:
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")):
            got_res, got_raw = post_conv_res_2d_pallas(res, x_f32, past_all, sconv_w, visit=1, phys_layer=0)
            ref_res = post_conv_res_q8_pallas_v3(res[None], x_f32.astype(jnp.bfloat16)[None], past_all[:, None], sconv_w, layer_idx=1, w_idx=0)[0]
            got_logits = bf16_dense_nk_pallas(x_unemb, w_nk, out_dtype=jnp.float32, use_pallas=True)
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    np.testing.assert_array_equal(np.asarray(got_raw), np.asarray(x_f32.astype(jnp.bfloat16)))
    np.testing.assert_array_equal(np.asarray(got_res), np.asarray(ref_res))
    ref_logits = jax.lax.dot_general(
        x_unemb, w_nk, (((1,), (1,)), ((), ())),
        precision=jax.lax.Precision.DEFAULT, preferred_element_type=jnp.float32,
    )
    np.testing.assert_allclose(np.asarray(got_logits), np.asarray(ref_logits), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("n_tok", [1, 8])
def test_fused_router_small_moe_pallas_matches_separate(n_tok):
    rng = np.random.default_rng(404 + n_tok)
    x = jnp.asarray(rng.standard_normal((n_tok, D)).astype(bfloat16) * 0.5)
    router_w = jnp.asarray(rng.standard_normal((2, D, 128)).astype(bfloat16) * 0.05)
    router_b = jnp.asarray(rng.standard_normal((2, 128)).astype(np.float32) * 0.1)
    router_b_8 = jnp.broadcast_to(router_b[:, None, :], (2, 8, 128))
    valid_tok = jnp.ones((n_tok,), dtype=jnp.bool_)
    valid_tok_8 = jnp.pad(valid_tok.astype(jnp.int32), (0, 8 - n_tok), constant_values=0)

    # Small MXFP8 expert bank (1 layer, 32 local experts)
    e_loc = 32
    w13_fp8 = jnp.asarray(rng.standard_normal((1, e_loc, D, D)).astype(np.float32) * 0.1).astype(jnp.float8_e4m3fn)
    w13_sc = jnp.ones((1, e_loc, 72, D), dtype=jnp.bfloat16)
    w2_fp8 = jnp.asarray(rng.standard_normal((1, e_loc, 1152, D)).astype(np.float32) * 0.1).astype(jnp.float8_e4m3fn)
    w2_sc = jnp.ones((1, e_loc, 40, D), dtype=jnp.bfloat16)
    ones_e = jnp.ones((1, e_loc), dtype=jnp.float32)
    ones_l = jnp.ones((1,), dtype=jnp.float32)

    try:
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")):
            ids, rw = mini_router_pallas(x, router_w, router_b, layer_idx=1, valid_tok=valid_tok, use_pallas=True)
            ref = mini_ep4_fused_small_moe_pallas(
                x, ids, rw, w13_fp8, w13_sc, w2_fp8, w2_sc,
                ones_e, ones_l, ones_e, ones_l,
                layer_idx=0, chip_rank=2, is_nvfp4=False,
            )
            got = mini_ep4_fused_router_small_moe_pallas(
                x, router_w, router_b_8, valid_tok_8, w13_fp8, w13_sc, w2_fp8, w2_sc,
                ones_e, ones_l, ones_e, ones_l,
                router_layer_idx=1, moe_layer_idx=0, chip_rank=2, is_nvfp4=False, n_tok=n_tok,
            )
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("q", [5, 8])
def test_mini_swa_fused_q8_wo_matches_separate(q):
    from torad_tpu.models.inkling2_mini.kernels_fast import (
        MINI_LOCAL_QKVGRS_COLS,
        bf16_dense_pallas_v3,
        mini_swa_fused_q8_pallas,
    )

    rng = np.random.default_rng(505 + q)
    qkvgrs = jnp.asarray(rng.standard_normal((1, q, MINI_LOCAL_QKVGRS_COLS)).astype(bfloat16) * 0.2)
    past_k = jnp.asarray(rng.standard_normal((2, 1, 8, 256)).astype(bfloat16) * 0.2)
    past_v = jnp.asarray(rng.standard_normal((2, 1, 8, 256)).astype(bfloat16) * 0.2)
    k_conv = jnp.asarray(rng.standard_normal((2, 8, 256)).astype(np.float32) * 0.2)
    v_conv = jnp.asarray(rng.standard_normal((2, 8, 256)).astype(np.float32) * 0.2)
    q_clip = jnp.asarray(np.abs(rng.standard_normal((2, 2, 8, 128))).astype(np.float32) + 0.5)
    r_clip = jnp.asarray(np.abs(rng.standard_normal((2, 2, 8, 128))).astype(np.float32) + 0.5)
    rel_bias_rev_t = jnp.asarray(rng.standard_normal((2, 16, 1024)).astype(bfloat16) * 0.05)
    swa_kr = jnp.asarray(rng.integers(-127, 127, size=(2, 2, 2, 1024, 128), dtype=np.int8))
    swa_vr = jnp.asarray(rng.integers(-127, 127, size=(2, 2, 2, 1024, 128), dtype=np.int8))
    swa_ks = jnp.asarray((np.abs(rng.standard_normal((2, 1, 2, 8, 1024))) * 0.02 + 0.005).astype(bfloat16))
    swa_vs = jnp.asarray((np.abs(rng.standard_normal((2, 1, 2, 8, 1024))) * 0.02 + 0.005).astype(bfloat16))
    valid_8 = jnp.ones((1, 8, 1024), dtype=jnp.bfloat16)
    slot_ids = jnp.asarray([1], dtype=jnp.int32)
    qp0_mod_w = jnp.asarray([17], dtype=jnp.int32)
    wo_all = jnp.asarray(rng.standard_normal((2, 768, D)).astype(bfloat16) * 0.05)

    try:
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")):
            gated, kq_ref, vq_ref, ks_ref, vs_ref = mini_swa_fused_q8_pallas(
                qkvgrs, past_k, past_v, k_conv, v_conv, q_clip, r_clip, rel_bias_rev_t,
                swa_kr, swa_vr, swa_ks, swa_vs, valid_8, slot_ids, qp0_mod_w,
                swa_idx=1, loc_idx=1, layer_idx=1,
            )
            wo_ref = bf16_dense_pallas_v3(gated[0], wo_all, layer_idx=1, out_dtype=jnp.float32, use_pallas=True)
            wo_got, kq_got, vq_got, ks_got, vs_got = mini_swa_fused_q8_pallas(
                qkvgrs, past_k, past_v, k_conv, v_conv, q_clip, r_clip, rel_bias_rev_t,
                swa_kr, swa_vr, swa_ks, swa_vs, valid_8, slot_ids, qp0_mod_w,
                swa_idx=1, loc_idx=1, layer_idx=1, wo_all=wo_all,
            )
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    np.testing.assert_array_equal(np.asarray(kq_got), np.asarray(kq_ref))
    np.testing.assert_array_equal(np.asarray(vq_got), np.asarray(vq_ref))
    np.testing.assert_array_equal(np.asarray(ks_got), np.asarray(ks_ref))
    np.testing.assert_array_equal(np.asarray(vs_got), np.asarray(vs_ref))
    np.testing.assert_allclose(np.asarray(wo_got[0]), np.asarray(wo_ref), atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("q", [5, 8])
def test_mini_global_qkv_prep_q8_matches_unfused(q):
    from torad_tpu.models.inkling2_mini.decode_fusion import mini_global_qkv_prep_q8_pallas
    from torad_tpu.models.inkling2_mini.spec import (
        D_REL,
        HEAD_DIM,
        KV_HEADS_PER_CHIP,
        LOCAL_DYN_CONV_DIM,
        LOCAL_KV_DIM,
        Q_HEADS_PER_CHIP,
        QK_L2_CLIP_THRESHOLD,
        REL_L2_CLIP_THRESHOLD,
    )
    from torad_tpu.models.inkling2_mini.tp4_engine import (
        _clip,
        _dequantize_kv_for_attn,
        _dynamic_sconv_batched,
        _quantize_kv_pair,
        _rms,
        _round_bf16,
        _split_qrg_s,
    )

    rng = np.random.default_rng(606 + q)
    qrg_s = jnp.asarray(rng.standard_normal((q, 1664)).astype(bfloat16) * 0.5)
    k_wd = jnp.asarray(rng.standard_normal((q, 384)).astype(bfloat16) * 0.5)
    v_wd = jnp.asarray(rng.standard_normal((q, 384)).astype(bfloat16) * 0.5)
    past_k = jnp.asarray(rng.standard_normal((4, 1, 3, 256)).astype(bfloat16) * 0.5)
    past_v = jnp.asarray(rng.standard_normal((4, 1, 3, 256)).astype(bfloat16) * 0.5)
    past_k_8 = jnp.pad(past_k[:, 0], ((0, 0), (0, 5), (0, 0)))
    past_v_8 = jnp.pad(past_v[:, 0], ((0, 0), (0, 5), (0, 0)))
    k_st = jnp.asarray(rng.standard_normal((2, 4, 256)).astype(bfloat16) * 0.2)
    v_st = jnp.asarray(rng.standard_normal((2, 4, 256)).astype(bfloat16) * 0.2)
    q_clip = jnp.asarray((np.abs(rng.standard_normal((2, Q_HEADS_PER_CHIP, HEAD_DIM))) + 0.5).astype(bfloat16))
    r_clip = jnp.asarray((np.abs(rng.standard_normal((2, Q_HEADS_PER_CHIP, D_REL))) + 0.5).astype(bfloat16))
    tau_global = jnp.asarray((1.0 + 0.1 * np.arange(q, dtype=np.float32))[:, None, None])

    glb_k_st_8 = jnp.pad(k_st.astype(jnp.float32), ((0, 0), (0, 4), (0, 0)))
    glb_v_st_8 = jnp.pad(v_st.astype(jnp.float32), ((0, 0), (0, 4), (0, 0)))
    glb_q_clip_8 = jnp.pad(q_clip.astype(jnp.bfloat16).astype(jnp.float32), ((0, 0), (0, 2), (0, 0)))
    glb_r_clip_8 = jnp.pad(r_clip.astype(jnp.bfloat16).astype(jnp.float32), ((0, 0), (0, 2), (0, HEAD_DIM - D_REL)))
    tau_col = jnp.pad(tau_global[:, 0, :], ((0, 8 - q), (0, 0))) if q < 8 else tau_global[:, 0, :]
    tau_8 = jnp.broadcast_to(tau_col, (8, HEAD_DIM))

    visit, g_idx = 2, 1
    try:
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")):
            q_got, r_got, ka_got, va_got, gk_got, gv_got, gks_got, gvs_got = mini_global_qkv_prep_q8_pallas(
                qrg_s, k_wd, v_wd, past_k_8, past_v_8,
                glb_k_st_8, glb_v_st_8, glb_q_clip_8, glb_r_clip_8, tau_8,
                visit=visit, glob_idx=g_idx,
            )
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    q_raw, _, r_raw, _ = _split_qrg_s(qrg_s)
    k_raw = k_wd[:, :LOCAL_KV_DIM].reshape(1, q, LOCAL_KV_DIM)
    k_dyn = k_wd[:, LOCAL_KV_DIM : LOCAL_KV_DIM + LOCAL_DYN_CONV_DIM].reshape(1, q, KV_HEADS_PER_CHIP, 4)
    v_raw = v_wd[:, :LOCAL_KV_DIM].reshape(1, q, LOCAL_KV_DIM)
    v_dyn = v_wd[:, LOCAL_KV_DIM : LOCAL_KV_DIM + LOCAL_DYN_CONV_DIM].reshape(1, q, KV_HEADS_PER_CHIP, 4)
    n_valid = jnp.asarray([q], dtype=jnp.int32)
    k_c, _ = _dynamic_sconv_batched(k_raw, past_k[visit], k_st[g_idx], k_dyn, n_valid, return_new=True)
    v_c, _ = _dynamic_sconv_batched(v_raw, past_v[visit], v_st[g_idx], v_dyn, n_valid, return_new=True)
    k_ref = _clip(k_c.reshape(1, q, KV_HEADS_PER_CHIP, HEAD_DIM), QK_L2_CLIP_THRESHOLD)
    v_ref = _round_bf16(_rms(v_c.reshape(1, q, KV_HEADS_PER_CHIP, HEAD_DIM)))
    q_ref = _clip(q_raw.reshape(q, Q_HEADS_PER_CHIP, HEAD_DIM), QK_L2_CLIP_THRESHOLD, q_clip[g_idx], tau_global).reshape(1, q, Q_HEADS_PER_CHIP, HEAD_DIM)
    r_ref = _clip(r_raw.reshape(q, Q_HEADS_PER_CHIP, D_REL), REL_L2_CLIP_THRESHOLD, r_clip[g_idx], tau_global).reshape(1, q, Q_HEADS_PER_CHIP, D_REL)
    kq_ref, vq_ref, ksc_ref, vsc_ref = _quantize_kv_pair(k_ref, v_ref, jnp.int8)
    ka_ref, va_ref = _dequantize_kv_for_attn(k_ref, v_ref, kq_ref, vq_ref, ksc_ref, vsc_ref, jnp.int8)

    np.testing.assert_allclose(np.asarray(q_got, np.float32), np.asarray(q_ref, np.float32), atol=2e-2, rtol=1e-2)
    np.testing.assert_allclose(np.asarray(r_got, np.float32), np.asarray(r_ref, np.float32), atol=2e-2, rtol=1e-2)
    np.testing.assert_allclose(np.asarray(ka_got, np.float32), np.asarray(ka_ref, np.float32), atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(np.asarray(va_got, np.float32), np.asarray(va_ref, np.float32), atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(np.asarray(gk_got, np.float32), np.asarray(kq_ref.reshape(q, 2, 128), np.float32), atol=1.0)
    np.testing.assert_allclose(np.asarray(gv_got, np.float32), np.asarray(vq_ref.reshape(q, 2, 128), np.float32), atol=1.0)
    np.testing.assert_allclose(np.asarray(gks_got, np.float32), np.asarray(ksc_ref.reshape(q, 2), np.float32), atol=1e-4, rtol=1e-2)
    np.testing.assert_allclose(np.asarray(gvs_got, np.float32), np.asarray(vsc_ref.reshape(q, 2), np.float32), atol=1e-4, rtol=1e-2)


def test_bf16_dense_nk_double_buffered_and_markov_pallas_parity():
    from torad_tpu.models.inkling2_mini.kernels_fast import (
        mini_dspark_markov_greedy_pallas,
        mini_dspark_markov_logits_pallas,
    )

    rng = np.random.default_rng(707)
    w_nk = jnp.asarray((rng.standard_normal((1104, D)) * 0.05).astype(bfloat16))
    fw = jnp.asarray((rng.standard_normal((256, 1104)) * 0.1).astype(bfloat16))
    fb8 = jnp.broadcast_to(jnp.asarray((rng.standard_normal((1104,)) * 0.2).astype(bfloat16))[None, :], (8, 1104))

    try:
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")):
            for m in (1, 7, 8):
                x = jnp.asarray((rng.standard_normal((m, D)) * 0.5).astype(bfloat16))
                ref = bf16_dense_nk_pallas(x, w_nk, out_dtype=jnp.bfloat16, use_pallas=False)
                got = bf16_dense_nk_pallas(x, w_nk, out_dtype=jnp.bfloat16, use_pallas=True)
                np.testing.assert_allclose(np.asarray(got, np.float32), np.asarray(ref, np.float32), atol=1e-2, rtol=1e-2)

            for bsz in (1, 8):
                lat = jnp.asarray((rng.standard_normal((bsz, 256)) * 0.5).astype(bfloat16))
                sb = jnp.asarray((rng.standard_normal((bsz, 1104)) * 1.0).astype(bfloat16))
                for vlim in (1104, 1060, 520):
                    lim = jnp.int32(vlim)
                    ref_v, ref_i = mini_dspark_markov_greedy_pallas(lat, sb, fw, fb8, valid_limit=lim, cap=30.0, use_pallas=False)
                    got_v, got_i = mini_dspark_markov_greedy_pallas(lat, sb, fw, fb8, valid_limit=lim, cap=30.0, use_pallas=True)
                    np.testing.assert_allclose(np.asarray(got_v), np.asarray(ref_v), atol=1e-2, rtol=1e-2)
                    np.testing.assert_array_equal(np.asarray(got_i), np.asarray(ref_i))

                    ref_l = mini_dspark_markov_logits_pallas(lat, sb, fw, fb8, valid_limit=lim, cap=30.0, use_pallas=False)
                    got_l = mini_dspark_markov_logits_pallas(lat, sb, fw, fb8, valid_limit=lim, cap=30.0, use_pallas=True)
                    np.testing.assert_allclose(np.asarray(got_l), np.asarray(ref_l), atol=2e-2, rtol=1e-2)
    finally:
        pltpu.reset_tpu_interpret_mode_state()


def test_unstacked_kv_and_conv_col_offset_scatter_bit_exact():
    from torad_tpu.kernels.primitives.router import update_global_kv_pages_v3, update_swa_ring_v3
    from torad_tpu.models.inkling2_mini.decode_fusion import (
        update_global_kv_pages_unstacked_b1_pallas,
        update_swa_ring_unstacked_b1_pallas,
    )

    rng = np.random.default_rng(808)
    try:
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")):
            # Unstacked SWA ring scatter (wrap across 1024 + partial mask + empty mask)
            kr = jnp.asarray(rng.integers(-120, 120, size=(4, 8, 2, 1024, 128), dtype=np.int8))
            vr = jnp.asarray(rng.integers(-120, 120, size=(4, 8, 2, 1024, 128), dtype=np.int8))
            ks = jnp.asarray(rng.standard_normal((4, 8, 2, 1024)).astype(bfloat16))
            vs = jnp.asarray(rng.standard_normal((4, 8, 2, 1024)).astype(bfloat16))
            rp = jnp.full((8, 1024), -1, dtype=jnp.int32)
            kq_t = tuple(jnp.asarray(rng.integers(-120, 120, size=(1, 2, 8, 128), dtype=np.int8)) for _ in range(4))
            vq_t = tuple(jnp.asarray(rng.integers(-120, 120, size=(1, 2, 8, 128), dtype=np.int8)) for _ in range(4))
            kvsc_t = tuple(jnp.asarray(rng.standard_normal((1, 2, 8, 128)).astype(bfloat16)) for _ in range(4))
            kq_stk = jnp.stack(kq_t, axis=0)
            vq_stk = jnp.stack(vq_t, axis=0)
            ks_stk = jnp.stack([x[:, :, :, 0] for x in kvsc_t], axis=0)
            vs_stk = jnp.stack([x[:, :, :, 1] for x in kvsc_t], axis=0)
            slot = jnp.array([3], dtype=jnp.int32)
            for q_pos, mask in (
                (np.arange(1020, 1028, dtype=np.int32)[None], np.array([[True] * 8])),
                (np.arange(30, 38, dtype=np.int32)[None], np.array([[True, True, True] + [False] * 5])),
                (np.arange(100, 108, dtype=np.int32)[None], np.array([[False] * 8])),
            ):
                qp, am = jnp.asarray(q_pos), jnp.asarray(mask)
                r_kr, r_vr, r_ks, r_vs, r_rp = update_swa_ring_v3(
                    kr, vr, ks, vs, kq_stk, vq_stk, ks_stk, vs_stk, slot, qp, am, swa_ring_pos=rp, use_pallas=False
                )
                g_kr, g_vr, g_ks, g_vs, g_rp = update_swa_ring_unstacked_b1_pallas(
                    kr, vr, ks, vs, rp, kq_t, vq_t, kvsc_t, slot, qp, am
                )
                np.testing.assert_array_equal(np.asarray(g_kr), np.asarray(r_kr))
                np.testing.assert_array_equal(np.asarray(g_vr), np.asarray(r_vr))
                np.testing.assert_array_equal(np.asarray(g_ks, np.float32), np.asarray(r_ks, np.float32))
                np.testing.assert_array_equal(np.asarray(g_vs, np.float32), np.asarray(r_vs, np.float32))
                np.testing.assert_array_equal(np.asarray(g_rp), np.asarray(r_rp))

            # Unstacked Global KV scatter (page crossing + partial + empty)
            kp = jnp.asarray(rng.integers(-120, 120, size=(4, 6, 2, 1024, 128), dtype=np.int8))
            vp = jnp.asarray(rng.integers(-120, 120, size=(4, 6, 2, 1024, 128), dtype=np.int8))
            ksc = jnp.asarray(rng.standard_normal((4, 6, 2, 8, 128)).astype(bfloat16))
            vsc = jnp.asarray(rng.standard_normal((4, 6, 2, 8, 128)).astype(bfloat16))
            gkq_t = tuple(jnp.asarray(rng.integers(-120, 120, size=(8, 256), dtype=np.int8)) for _ in range(4))
            gvq_t = tuple(jnp.asarray(rng.integers(-120, 120, size=(8, 256), dtype=np.int8)) for _ in range(4))
            gsc_t = tuple(jnp.asarray(rng.standard_normal((8, 128)).astype(bfloat16)) for _ in range(4))
            gkq_stk = jnp.stack([x.reshape(8, 2, 128) for x in gkq_t], axis=0)
            gvq_stk = jnp.stack([x.reshape(8, 2, 128) for x in gvq_t], axis=0)
            gks_stk = jnp.stack([x[:, 0:2] for x in gsc_t], axis=0)
            gvs_stk = jnp.stack([x[:, 2:4] for x in gsc_t], axis=0)
            for pp, po, mask in (
                (np.array([2, 2, 2, 5, 5, 5, 5, 5], np.int32), np.array([1021, 1022, 1023, 0, 1, 2, 3, 4], np.int32), np.array([True] * 8)),
                (np.array([1] * 8, np.int32), np.arange(29, 37, dtype=np.int32), np.array([True] * 4 + [False] * 4)),
                (np.array([0] * 8, np.int32), np.arange(8, dtype=np.int32), np.array([False] * 8)),
            ):
                r_kp, r_vp, r_ks, r_vs = update_global_kv_pages_v3(
                    kp, vp, ksc, vsc, gkq_stk, gvq_stk, jnp.asarray(pp), jnp.asarray(po), jnp.asarray(mask),
                    k_new_sc=gks_stk, v_new_sc=gvs_stk, use_pallas=False
                )
                g_kp, g_vp, g_ks, g_vs = update_global_kv_pages_unstacked_b1_pallas(
                    kp, vp, ksc, vsc, gkq_t, gvq_t, gsc_t, jnp.asarray(pp), jnp.asarray(po), jnp.asarray(mask)
                )
                np.testing.assert_array_equal(np.asarray(g_kp), np.asarray(r_kp))
                np.testing.assert_array_equal(np.asarray(g_vp), np.asarray(r_vp))
                np.testing.assert_array_equal(np.asarray(g_ks, np.float32), np.asarray(r_ks, np.float32))
                np.testing.assert_array_equal(np.asarray(g_vs, np.float32), np.asarray(r_vs, np.float32))

            # accepted_conv_pallas col_offsets
            past = jnp.asarray(rng.standard_normal((6, 8, 256)).astype(bfloat16))
            wide = tuple(jnp.asarray(rng.standard_normal((8, 2176 if i < 5 else 384)).astype(bfloat16)) for i in range(6))
            offs = (1664, 1664, 1664, 1664, 1664, 0)
            sliced = tuple(b[:, off : off + 256] for b, off in zip(wide, offs))
            for na in (1, 3, 8):
                ref_c = accepted_conv_pallas(past, sliced, jnp.asarray([na], jnp.int32))
                got_c = accepted_conv_pallas(past, wide, jnp.asarray([na], jnp.int32), col_offsets=offs)
                np.testing.assert_array_equal(np.asarray(got_c, np.float32), np.asarray(ref_c, np.float32))
    finally:
        pltpu.reset_tpu_interpret_mode_state()


def test_global_qkv_dense_and_prep_cs_paged_attention_parity():
    import math

    from torad_tpu.kernels.attention.paged import (
        _current_and_sink,
        global_paged_attention_concurrent_v4,
    )
    from torad_tpu.kernels.primitives.router import update_global_kv_pages_v3
    from torad_tpu.models.inkling2_mini.decode_fusion import (
        mini_global_qkv_prep_cs_q8_pallas,
        mini_global_qkv_prep_q8_pallas,
        update_global_kv_pages_unstacked_b1_pallas,
    )
    from torad_tpu.models.inkling2_mini.kernels_fast import (
        LOG2E,
        bf16_dense_pallas_v3,
        mini_global_qkv_dense_pallas,
    )

    rng = np.random.default_rng(909)
    try:
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")):
            # 1. Fused 3-in-1 Global QKV dense (qrg_s + k_wd + v_wd)
            wq = jnp.asarray((rng.standard_normal((2, D, 1664)) * 0.05).astype(bfloat16))
            wk = jnp.asarray((rng.standard_normal((2, D, 384)) * 0.05).astype(bfloat16))
            wv = jnp.asarray((rng.standard_normal((2, D, 384)) * 0.05).astype(bfloat16))
            for m in (1, 5, 8, 16):
                qkv_in = jnp.asarray((rng.standard_normal((3, m, D)) * 0.5).astype(bfloat16))
                rq = bf16_dense_pallas_v3(qkv_in[0], wq, layer_idx=1, out_dtype=jnp.bfloat16, use_pallas=False)
                rk = bf16_dense_pallas_v3(qkv_in[1], wk, layer_idx=1, out_dtype=jnp.bfloat16, use_pallas=False)
                rv = bf16_dense_pallas_v3(qkv_in[2], wv, layer_idx=1, out_dtype=jnp.bfloat16, use_pallas=False)
                gq, gk, gv = mini_global_qkv_dense_pallas(qkv_in, wq, wk, wv, layer_idx=1, use_pallas=True)
                np.testing.assert_allclose(np.asarray(gq, np.float32), np.asarray(rq, np.float32), atol=1e-2, rtol=1e-2)
                np.testing.assert_allclose(np.asarray(gk, np.float32), np.asarray(rk, np.float32), atol=1e-2, rtol=1e-2)
                np.testing.assert_allclose(np.asarray(gv, np.float32), np.asarray(rv, np.float32), atol=1e-2, rtol=1e-2)

            # 2. Fused Dual-TC Global QKV prep + _current_and_sink + paged attention v4
            kp = jnp.asarray(rng.integers(-60, 60, size=(2, 4, 2, 1024, 128), dtype=np.int8))
            vp = jnp.asarray(rng.integers(-60, 60, size=(2, 4, 2, 1024, 128), dtype=np.int8))
            ksc = jnp.asarray((np.abs(rng.standard_normal((2, 4, 2, 8, 128))) * 0.02 + 0.005).astype(bfloat16))
            vsc = jnp.asarray((np.abs(rng.standard_normal((2, 4, 2, 8, 128))) * 0.02 + 0.005).astype(bfloat16))
            bt = jnp.asarray([[2, 0, 3, 1]], dtype=jnp.int32)
            rbw = jnp.asarray((rng.standard_normal((2, 1024, 16)) * 0.1).astype(bfloat16))
            rbw8 = jnp.pad(rbw[:, :8, :], ((0, 0), (0, 0), (0, 112)))
            rbw_pad_rev_t = jnp.pad(rbw[1].astype(jnp.bfloat16)[::-1].T, ((0, 0), (2048, 4096)))

            for q_len in (5, 8):
                qrg_s = jnp.asarray((rng.standard_normal((q_len, 1664)) * 0.4).astype(bfloat16))
                k_wd = jnp.asarray((rng.standard_normal((q_len, 384)) * 0.4).astype(bfloat16))
                v_wd = jnp.asarray((rng.standard_normal((q_len, 384)) * 0.4).astype(bfloat16))
                past_k_8 = jnp.asarray((rng.standard_normal((4, 8, 256)) * 0.4).astype(bfloat16))
                past_v_8 = jnp.asarray((rng.standard_normal((4, 8, 256)) * 0.4).astype(bfloat16))
                k_st_8 = jnp.asarray((rng.standard_normal((2, 8, 256)) * 0.2).astype(np.float32))
                v_st_8 = jnp.asarray((rng.standard_normal((2, 8, 256)) * 0.2).astype(np.float32))
                qc_8 = jnp.asarray((np.abs(rng.standard_normal((2, 8, 128))) + 0.5).astype(np.float32))
                rc_8 = jnp.asarray((np.abs(rng.standard_normal((2, 8, 128))) + 0.5).astype(np.float32))
                tau_col = jnp.asarray((1.0 + 0.1 * np.arange(8, dtype=np.float32))[:, None])
                tau_8 = jnp.broadcast_to(tau_col, (8, 128))
                q_pos = jnp.arange(1500, 1500 + q_len, dtype=jnp.int32)[None, :]
                seq_lens = jnp.asarray([1500], dtype=jnp.int32)

                q_r, r_r, ka_r, va_r, gk_r, gv_r, gks_r, gvs_r = mini_global_qkv_prep_q8_pallas(
                    qrg_s, k_wd, v_wd, past_k_8, past_v_8, k_st_8, v_st_8, qc_8, rc_8, tau_8, visit=2, glob_idx=1,
                )
                gate = qrg_s[:, 768:1536].reshape(1, q_len, 768)
                sink = qrg_s[:, 1536 + 96 : 1536 + 102].reshape(1, q_len, 6)
                q_hb_r = q_r.reshape(1, q_len, 2, 3, 128).transpose(2, 0, 1, 3, 4).reshape(2, 1, q_len * 3, 128)
                r_hb_r = r_r.reshape(1, q_len, 2, 3, 16).transpose(2, 0, 1, 3, 4)
                acc_r, m_r, l_r = _current_and_sink(
                    q_hb_r, r_hb_r, sink, rbw[1], q_pos, ka_r, va_r, float((1.0 / math.sqrt(128.0)) * LOG2E),
                )

                precomp, kq_8, vq_8, kvsc_2h = mini_global_qkv_prep_cs_q8_pallas(
                    qrg_s, k_wd, v_wd, past_k_8, past_v_8, k_st_8, v_st_8, qc_8, rc_8, tau_8, rbw8, visit=2, glob_idx=1,
                )
                q_hb_g, r_hb_g, acc_g, m_g, l_g = precomp
                np.testing.assert_array_equal(np.asarray(q_hb_g, np.float32), np.asarray(q_hb_r, np.float32))
                np.testing.assert_array_equal(np.asarray(r_hb_g, np.float32), np.asarray(r_hb_r, np.float32))
                np.testing.assert_allclose(np.asarray(acc_g), np.asarray(acc_r), atol=5e-3, rtol=5e-3)
                np.testing.assert_allclose(np.asarray(m_g[:, :, :, 0]), np.asarray(m_r), atol=5e-3, rtol=5e-3)
                np.testing.assert_allclose(np.asarray(l_g[:, :, :, 0]), np.asarray(l_r), atol=5e-3, rtol=5e-3)
                np.testing.assert_array_equal(np.asarray(kq_8[:q_len].reshape(q_len, 2, 128)), np.asarray(gk_r))
                np.testing.assert_array_equal(np.asarray(vq_8[:q_len].reshape(q_len, 2, 128)), np.asarray(gv_r))
                np.testing.assert_array_equal(np.asarray(kvsc_2h[:, :q_len, 0].T, np.float32), np.asarray(gks_r, np.float32))
                np.testing.assert_array_equal(np.asarray(kvsc_2h[:, :q_len, 1].T, np.float32), np.asarray(gvs_r, np.float32))

                y_ref = global_paged_attention_concurrent_v4(
                    q_r, r_r, sink, rbw[1],
                    kp, vp, ksc, vsc, bt, q_pos, seq_lens,
                    k_new=ka_r, v_new=va_r, layer_idx=1, gate=gate, shared_prefix_pages=0,
                    use_pallas=True,
                )
                y_got = global_paged_attention_concurrent_v4(
                    q_r, r_r, sink, rbw[1],
                    kp, vp, ksc, vsc, bt, q_pos, seq_lens,
                    layer_idx=1, gate=gate, shared_prefix_pages=0,
                    use_pallas=True,
                    precomputed_hb_cs=precomp, precomputed_rbw_pad_rev_T=rbw_pad_rev_t,
                )
                np.testing.assert_allclose(np.asarray(y_got, np.float32), np.asarray(y_ref, np.float32), atol=5e-3, rtol=5e-3)

            # 3. 3D kvsc_2h scatter bit-exactness
            gkq_t = tuple(jnp.asarray(rng.integers(-120, 120, size=(8, 256), dtype=np.int8)) for _ in range(2))
            gvq_t = tuple(jnp.asarray(rng.integers(-120, 120, size=(8, 256), dtype=np.int8)) for _ in range(2))
            gsc_t = tuple(jnp.asarray(rng.standard_normal((2, 8, 128)).astype(bfloat16)) for _ in range(2))
            pp = jnp.array([1, 1, 1, 3, 3, 3, 3, 3], dtype=jnp.int32)
            po = jnp.array([1021, 1022, 1023, 0, 1, 2, 3, 4], dtype=jnp.int32)
            am = jnp.array([True] * 8)
            r_kp, r_vp, r_ks, r_vs = update_global_kv_pages_v3(
                kp, vp, ksc, vsc,
                jnp.stack([x.reshape(8, 2, 128) for x in gkq_t], axis=0),
                jnp.stack([x.reshape(8, 2, 128) for x in gvq_t], axis=0),
                pp, po, am,
                k_new_sc=jnp.stack([x[:, :, 0].T for x in gsc_t], axis=0),
                v_new_sc=jnp.stack([x[:, :, 1].T for x in gsc_t], axis=0),
                use_pallas=False,
            )
            g_kp, g_vp, g_ks, g_vs = update_global_kv_pages_unstacked_b1_pallas(
                kp, vp, ksc, vsc, gkq_t, gvq_t, gsc_t, pp, po, am,
            )
            np.testing.assert_array_equal(np.asarray(g_kp), np.asarray(r_kp))
            np.testing.assert_array_equal(np.asarray(g_vp), np.asarray(r_vp))
            np.testing.assert_array_equal(np.asarray(g_ks, np.float32), np.asarray(r_ks, np.float32))
            np.testing.assert_array_equal(np.asarray(g_vs, np.float32), np.asarray(r_vs, np.float32))

            # 4. Fused Dual-TC Global `_output_hb` + sigmoid(gate) + W_o + inter-TC sum
            from torad_tpu.kernels.attention.paged import _output_hb
            from torad_tpu.models.inkling2_mini.decode_fusion import mini_global_gate_wo_pallas

            wo_glb = jnp.asarray((rng.standard_normal((2, 768, D)) * 0.05).astype(bfloat16))
            for q_len in (5, 8):
                out_hb = jnp.asarray((rng.standard_normal((2, 1, q_len * 3, 128)) * 0.5).astype(np.float32))
                qrg_s = jnp.asarray((rng.standard_normal((q_len, 1664)) * 0.5).astype(bfloat16))
                gate = qrg_s[:, 768:1536].reshape(1, q_len, 768)
                y_ref = _output_hb(out_hb, q_len, 3, gate).reshape(q_len, 768)
                wo_ref = bf16_dense_pallas_v3(y_ref, wo_glb, layer_idx=1, out_dtype=jnp.float32, use_pallas=False)
                wo_got = mini_global_gate_wo_pallas(out_hb, qrg_s, wo_glb, glob_idx=1)
                np.testing.assert_allclose(np.asarray(wo_got), np.asarray(wo_ref), atol=1e-2, rtol=1e-2)
    finally:
        pltpu.reset_tpu_interpret_mode_state()
