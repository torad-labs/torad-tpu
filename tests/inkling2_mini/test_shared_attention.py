"""Mini geometry on Small's unmodified TPU kernels, with chronological operator oracles."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.extend import core
from ml_dtypes import bfloat16

from torad_tpu.models.inkling2_mini import inference as mini
from torad_tpu.models.inkling2_mini.shared_attention import (
    attend,
    page_shape,
    ring_shape,
    seal_pages,
)


@jax.jit
def _mini(q, k, v, r, proj, sink, gate, age, window):
    profile = mini._dot("thr,rs->ths", r, proj)
    y = mini._attend(q, k, v, profile, sink, age, window)
    return (y.reshape(gate.shape).astype(jnp.float32) *
            jax.nn.sigmoid(gate.astype(jnp.float32))).astype(jnp.bfloat16)


def _dense(q, k, v, r, proj, sink, gate, age, window):
    # No page table, circular shift, split softmax, or repeated KV heads.
    # Work one KV head at a time so the reference fits long histories too.
    bias = r.astype(np.float32) @ proj.astype(np.float32)
    bias = np.take_along_axis(bias, age[:, None].clip(0, 1023), axis=2)
    bias = np.where(age[:, None] < 1024, bias, 0)
    out = np.empty(q.shape, np.float32)
    for h in range(8):
        group = slice(3 * h, 3 * h + 3)
        scores = q[:, group].astype(np.float32) @ k[:, h].astype(np.float32).T
        scores = scores * np.float32(128**-0.5) + bias[:, group]
        scores = np.where(((age >= 0) & (age < window))[:, None], scores, -np.inf)
        logits = np.concatenate((scores, sink[:, group, None].astype(np.float32)), axis=-1)
        p = np.exp(logits - logits.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
        out[:, group] = p[..., :-1] @ v[:, h].astype(np.float32)
    return out.reshape(gate.shape) / (1 + np.exp(-gate.astype(np.float32)))


def test_replay_tile_inventory():
    # Real 202179 / 206155 replay geometry (native comparison report).
    # The scoring snapshot precedes both 256 singleton predictor windows.
    def plan(n, *, mode="checkpoint", shared=True):
        return list(mini._prefill_widths(n, expert_mode=mode, shared_attention=shared))

    assert plan(201922) == [1024] * 197 + [128, 32, 32, 2]
    assert plan(205898 - 201922) == [1024] * 3 + [128] * 7 + [8]
    assert plan(202179) == [1024] * 197 + [128] * 3 + [32, 32, 3]
    assert plan(206155 - 201922) == [1024] * 4 + [128, 9]
    assert plan(1) == [1]
    assert plan(1024) == [1024]
    assert plan(1023) == [128] * 7 + [32] * 3 + [31]
    baseline = [128] * 1579 + [32, 32, 3]
    assert plan(202179, shared=False) == baseline
    assert plan(202179, mode="transformers") == baseline
    assert plan(202179, mode="transformers", shared=False) == baseline


@pytest.mark.parametrize("t", [128, 1024])
def test_paged_workspace_and_writes(t):
    # Trace 262,144 slots without allocating the two 512 MiB arguments.
    def bf(*shape):
        return jax.ShapeDtypeStruct(shape, jnp.bfloat16)

    pages = bf(*page_shape(262144))
    ring = bf(*ring_shape(local=False))
    new = bf(t, 8, 128)
    tile = (bf(t, 24, 128), new, new, bf(t, 24, 16), bf(16, 1024),
            bf(t, 24), bf(t, 3072))
    with pytest.raises(TypeError, match="BF16"):
        attend(*tile, ring, ring, 0, local=False, pages=(pages, jax.ShapeDtypeStruct(pages.shape, jnp.int8)))
    graph = jax.make_jaxpr(lambda *args, pages: attend(*args, local=False, pages=pages))(
        *tile, ring, ring, 0, pages=(pages, pages),
    ).jaxpr

    def equations(jaxpr):
        yield from jaxpr.eqns
        for child in core.subjaxprs(jaxpr):
            yield from equations(child)

    # The pool is input-only. Even the conditional far-page branch has
    # no array with more elements than two pages plus the new tile.
    for eqn in equations(graph):
        for var in eqn.outvars:
            assert getattr(var.aval, "size", 0) <= 8 * (2048 + t) * 128
    writes = [e for e in graph.eqns if e.primitive.name == "scatter"]
    assert [e.outvars[0] for e in writes] == list(graph.outvars[1:])
    assert all(e.invars[2].aval.shape == new.shape for e in writes)


@pytest.mark.parametrize("local", [True, False], ids=["ring", "pages"])
def test_wrap_prefill_and_follow(local):
    rng = np.random.default_rng(73)

    def normal(*shape, scale=1.0, mean=0.0):
        return (rng.standard_normal(shape, dtype=np.float32) * scale + mean).astype(bfloat16)

    start = (256 if local else 17) * 1024 - 64
    widths = (128, 1024, 32, 7, 1)
    base = start - 1024 if local else 0
    end = start + sum(widths)
    k, v = (normal(end - base, 8, 128) for _ in range(2))
    # High attention on deliberately separated keys: far, age 1024, a
    # future key in the same tile, and its last key on the next call.
    i = start - base
    k[[0, i - 1024, i + 64, i + 127, i + 128 + 960, i + 128 + 1023], 0] = 0.75
    proj = normal(16, 1024, scale=0.14)
    proj[0, -1] = 7.5  # Last supported age must not be dropped or repeated.

    # Finite poison makes an accidental read past sealed pages conspicuous.
    shape = ring_shape(local=local)
    expected = [np.empty(shape, bfloat16) for _ in range(2)]
    pages = None
    if not local:
        sealed = start // 1024
        pools = [np.full(page_shape(end), 32, bfloat16) for _ in range(2)]
        for pool, history in zip(pools, (k, v)):
            pool[:sealed] = history[:sealed * 1024].reshape(sealed, 1024, 8, 128).swapaxes(1, 2)
        pages = tuple(map(jnp.array, pools))

    def write(lo, hi):
        pos = np.arange(lo, hi)
        for cache, history in zip(expected, (k, v)):
            cache[0, :, pos % shape[2], :] = history[lo - base:hi - base]

    write(start - shape[2], start)
    keys, values = map(jnp.array, expected)
    run = jax.jit(attend, static_argnames="local")
    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            for t in widths:
                q = normal(t, 24, 128)
                q[:, 0] = 1
                r = normal(t, 24, 16)
                r[:, :, 0] = 0
                r[:, 1, 0] = 1
                sink = normal(t, 24, mean=7 if local else 9)
                gate = normal(t, 3072)
                i = start - base
                y, keys, values = run(
                    q, k[i:i + t], v[i:i + t], r, proj, sink, gate,
                    keys, values, start, local=local, pages=pages,
                )
                if not local:
                    old = pages
                    pages = seal_pages(old, keys, values, start, t)
                    if start // 1024 != (start + t) // 1024:
                        sealed = start // 1024
                        for pool, prior, history in zip(pages, old, (k, v)):
                            want = history[:(sealed + 1) * 1024].reshape(-1, 1024, 8, 128)
                            np.testing.assert_array_equal(pool[:sealed + 1], want.swapaxes(1, 2))
                            np.testing.assert_array_equal(prior[sealed], 32)
                    else:
                        assert pages is old
                assert y.dtype == keys.dtype == values.dtype == jnp.bfloat16
                assert y.shape == (t, 3072)
                write(start, start + t)
                for cache, want in zip((keys, values), expected):
                    np.testing.assert_array_equal(cache, want)

                # Sample all heads at both ends and across the page cut.
                rows = np.unique([0, (t - 1) // 2, t // 2, t - 1, (-start - 1) % 1024,
                                  -start % 1024])
                rows = rows[rows < t]
                age = (i + rows[:, None] - np.arange(i + t)).astype(np.int32)
                args = (q[rows], k[:i + t], v[:i + t], r[rows], proj,
                        sink[rows], gate[rows], age, 1024 if local else end)
                actual = np.asarray(y, np.float32)[rows]
                for name, oracle, max_abs, max_rms in (
                    ("fp32", _dense, 0.008, 0.0003),
                    ("mini", _mini, 0.025, 0.0015),
                ):
                    diff = actual - np.asarray(oracle(*args), np.float32)
                    peak, rms = np.max(np.abs(diff)), np.sqrt(np.mean(diff**2))
                    print(f"{local=} {start=} {t=} {name}: max={peak:.6g} rms={rms:.6g}")
                    assert peak < max_abs and rms < max_rms
                start += t

            # Reuse the same storage at position zero. With only an impulse
            # V[0]=2, zero logits, one sink and a half gate, every channel
            # must equal 1/(row+2), independent of the stale history.
            def zeros(*dims):
                return np.zeros((128, *dims), bfloat16)

            impulse = zeros(8, 128)
            impulse[0] = 2
            y, _, _ = run(
                zeros(24, 128), zeros(8, 128), impulse, zeros(24, 16), proj,
                zeros(24), zeros(3072), keys, values, 0, local=local, pages=pages,
            )
            want = (1 / np.arange(2, 130)).astype(bfloat16)
            np.testing.assert_array_equal(y, np.broadcast_to(want[:, None], y.shape))
    finally:
        pltpu.reset_tpu_interpret_mode_state()


def _component(local, d, bf):
    cfg = {
        "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128, "d_rel": 16,
        "qk_l2_clip_threshold": 8., "rel_l2_clip_threshold": 4., "log_scaling_alpha": 0.1,
        "log_scaling_n_floor": 8192, "num_experts_per_tok": 8, "route_scale": 2.,
    }
    w = {f"attn.{name}.weight": bf(rows, d) for name, rows in (
        ("wq_du", 3072), ("wk_dv", 1024), ("wv_dv", 1024),
        ("wr_du", 384), ("attn_sink_proj", 24), ("gate_attn", 3072),
    )}
    w.update({
        "attn.wo_ud.weight": bf(d, 3072),
        "attn.q_l2_clip.scale": bf(24, 128),
        "attn.rel_l2_clip.scale": bf(24, 16),
        "attn.rel_logits_proj.proj": bf(16, 1024),
    })
    for branch in ("k", "v"):
        prefix = f"attn.{branch}_sconv."
        if local:
            w["attn_norm.weight"] = bf(d)
            w[prefix + "weight"] = bf(1024, 1, 4)
        else:
            w[prefix + "static_w"] = bf(4, 1024)
            w[prefix + "weight_proj"] = bf(32, d)
    ring = bf(*ring_shape(local=local))
    past, post = bf(3, 1024), bf(3, d)
    return cfg, w, mini.LayerState(ring, ring, past, past, post, post)


@pytest.mark.parametrize("local", [True, False])
def test_attention_boundary_all_tile_shapes(local, monkeypatch):
    # Trace the real visit/cache interface on abstract production shapes.
    # Stop at the expert boundary: no expert weights, embeddings or tokens.
    def bf(*shape):
        return jax.ShapeDtypeStruct(shape, jnp.bfloat16)

    d = 2304
    cfg, w, window = _component(local, d, bf)
    cfg.update(hidden_size=d, local_layer_ids=[6], model_max_length=262144)
    holder = SimpleNamespace(config=cfg, _owners=(6, 11), device=jax.devices("cpu")[0],
                             shared_attention=True)
    layers = jax.eval_shape(lambda: mini.MiniModel.init_cache(holder, 206155).layers)
    state = layers[0 if local else 1]
    if not local:
        assert state.pages == (bf(202, 8, 1024, 128),) * 2
        for name in ("q", "k", "v"):
            w[f"{name}_input_norm.weight"] = bf(d)
    w.update({
        "attn_query": bf(d) if local else bf(3, d), "mlp_query": bf(d),
        "attn_sconv.weight": bf(d, 1, 4), "mlp_sconv.weight": bf(d, 1, 4),
        "mlp_norm.weight": bf(d), "mlp.gate.weight": bf(16, d), "mlp.gate.bias": bf(16),
    })
    monkeypatch.setattr(mini, "_experts", lambda cfg, w, rows, *args, **kwargs: rows)

    def run(w, state, x, blocks, bank):
        return mini._visit(cfg, w, state, x, blocks, 2, 3, bank, 202179,
                           trace_routes=True, expert_mode="checkpoint", shared_attention=True)

    for t in (*range(1, 33), 128, 1024):
        tile, depth = bf(t, d), bf(4, t, d)
        bank = None
        if t == 1024:
            # Later core passes control Q, K, V and MLP separately even
            # where the original attention uses a single local query.
            bank = bf(2, t, d)
            w["messages"] = jax.ShapeDtypeStruct((4, d), jnp.float32)
            for name in ("attn", "k", "v", "mlp"):
                prefix = f"controllers.{name}."
                w[prefix + "down_weight"] = bf(64, 2 * d)
                for op in ("gain", "forget"):
                    w[prefix + op + "_weight"] = jax.ShapeDtypeStruct((d, 64), jnp.float32)
        y, blocks, updated, ids = jax.eval_shape(run, w, state, tile, depth, bank)
        assert (y, blocks, updated) == (tile, depth, window)
        assert ids.shape == (t, 8)


def test_wide_cross_pass_messages_preserve_controller_inputs():
    # At Mini's real reduction length a different FP32 sum can move the
    # normalized message over a BF16 midpoint before the rank-64 projection.
    rng = np.random.default_rng(733)
    d = 2304
    bank = jnp.asarray(rng.standard_normal((2, 1024, d), dtype=np.float32) * .125, jnp.bfloat16)
    queries = rng.standard_normal((4, d), dtype=np.float32) * .125
    run = jax.jit(mini._messages)
    reference = [run(bank[:, i:i + 128], queries) for i in range(0, 1024, 128)]
    np.testing.assert_array_equal(run(bank, queries), np.concatenate(reference, axis=1))


def test_block_controller_and_fp32_residual():
    # One local operator, no model or experts. Compare the projected KV and
    # raw tap histories to Mini's original singleton path across ring wrap.
    rng = np.random.default_rng(816)

    def bf(*shape):
        return jnp.asarray(rng.normal(0, 0.15, shape), jnp.bfloat16)

    d = 32
    cfg, w, state = _component(True, d, bf)
    w.update({
        "attn_query": bf(d), "mlp_query": bf(d), "messages": bf(4, d),
        "attn_sconv.weight": bf(d, 1, 4), "mlp_norm.weight": bf(d),
        "mlp.gate.weight": bf(16, d), "mlp.gate.bias": bf(16).astype(jnp.float32),
    })
    for name in ("attn", "k", "v", "mlp"):
        prefix = f"controllers.{name}."
        w[prefix + "down_weight"] = bf(4, 2 * d)
        for op in ("gain", "forget"):
            w[prefix + op + "_weight"] = bf(d, 4)

    x, blocks, bank = bf(3, d), bf(4, 3, d), bf(2, 3, d)
    start = 202 * 1024 - 1

    def run(w, state, x, blocks, bank, start, *, shared):
        return mini._attend_and_route(cfg, w, state, x, blocks, 2, 2, bank, start,
                                      expert_mode="checkpoint", shared_attention=shared)

    run = jax.jit(run, static_argnames="shared")
    with pltpu.force_tpu_interpret_mode():
        new, (residual, depth, _, ids, _) = run(w, state, x, blocks, bank, start, shared=True)
        branch, _ = run(w, state, -x, blocks, bank, start, shared=True)
        jax.block_until_ready((new, branch))
    assert not np.array_equal(new.v_conv, branch.v_conv)
    assert residual.dtype == jnp.float32 and ids.shape == (3, 8)
    np.testing.assert_array_equal(depth, blocks)
    post, _ = mini._convolve(new.attn_conv, state.attn_conv, w["attn_sconv.weight"])
    np.testing.assert_array_equal(residual, x.astype(jnp.float32) + post)
    assert not np.array_equal(residual, residual.astype(jnp.bfloat16))

    def flat(ring):
        return ring[0].swapaxes(0, 1)

    ref = state._replace(k=flat(state.k), v=flat(state.v))
    for i in range(3):
        ref, _ = run(w, ref, x[i:i + 1], blocks[:, i:i + 1], bank[:, i:i + 1],
                     start + i, shared=False)
    for actual, want in zip((flat(new.k), flat(new.v), new.k_conv, new.v_conv), ref[:4]):
        np.testing.assert_array_equal(actual, want)
