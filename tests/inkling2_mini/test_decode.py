"""Decode operators, without a model load, generation or prompt."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from torad_tpu.models.inkling2_mini import inference as mini
from tests.inkling2_mini.test_checkpoint_experts import _bank


@pytest.mark.parametrize("nv", [True, False], ids=["nvfp4", "mxfp8"])
def test_decode_routes_preserve_order_without_slot_buffer(nv):
    rng = np.random.default_rng(608)
    cfg = {"n_routed_experts": 5, "mlp_gate_softcap": 4., "mlp_up_softcap": 25.}
    w = _bank(rng, "w13", 2304, 96, nv) | _bank(rng, "w2", 96, 1152, nv)
    rows = jnp.asarray(rng.normal(size=(1, 96)), jnp.bfloat16)
    # Distinct FP32 route weights, including one zero and repeat expert IDs.
    ids = jnp.array([[3, 2, 3, 1, 1, 2, 0, 3]], jnp.int32)
    gamma = jnp.array([[.5053, .744, 0., .316, .1591, .644, .1072, .753]], jnp.float32)

    @jax.jit
    def serial(bank, x, choices, weights):
        encoded = mini._encode_expert(x, bank, "w13")
        projected = jax.lax.map(
            lambda route: mini._project_expert(cfg, bank, route[0], encoded, route[1]),
            (choices[0], weights[0]),
        )
        return mini._combine(projected.swapaxes(0, 1))

    run = jax.jit(partial(mini._experts, cfg, expert_mode="checkpoint"))
    for x in (rows, rows.astype(jnp.float32)):
        expected = serial(w, x, ids, gamma)
        actual = run(w, x, ids, gamma)
        assert actual.dtype == expected.dtype == jnp.bfloat16
        np.testing.assert_array_equal(actual.view(jnp.uint16), expected.view(jnp.uint16))

    # Singleton checkpoint routes are already weighted and in combine order.
    # Only the running FP32 total should leave the route loop.
    graph = run.trace(w, rows, ids, gamma).jaxpr.jaxpr
    scans = [e for e in graph.eqns if e.primitive.name == "scan"]
    assert len(scans) == 1
    assert [(v.aval.shape, v.aval.dtype) for v in scans[0].outvars] == [(rows.shape, jnp.float32)]


@pytest.mark.parametrize("t", [1, 128, 1024])
def test_staged_input_and_restart_match_compiled_norm(t):
    rng = np.random.default_rng(644)
    table = jnp.asarray(rng.standard_normal((1024, 2304), dtype=np.float32), jnp.bfloat16)
    norm = jnp.asarray(rng.standard_normal(2304, dtype=np.float32), jnp.bfloat16)
    ids = jnp.asarray(rng.permutation(len(table))[:t], jnp.int32)
    # Staging must not change the executable's numbers. Compare with the same
    # norm compiled alone: op-by-op dispatch is a different XLA reduction
    # schedule, and on AVX2/AVX-512 CPUs it differs by one BF16 ulp on a few
    # of the 1024 rows (the CI AVX flag hides this).
    reference = mini._jit(mini._norm)(table[ids], norm)
    run = mini._jit(partial(mini._embed, n_blocks=4))
    hidden, blocks = run(ids, table, norm)
    np.testing.assert_array_equal(hidden.view(jnp.uint16), reference.view(jnp.uint16))
    assert blocks.shape == (4, t, 2304) and blocks.dtype == jnp.bfloat16
    np.testing.assert_array_equal(blocks, 0)
    depth = blocks.at[2].set(-hidden)
    np.testing.assert_array_equal(mini._restart(depth, hidden), jnp.stack((depth[2], hidden)))


def test_chunk_shares_device_position_and_depths_across_visits(monkeypatch):
    # Exercise the host visit schedule only, without any layer inference.
    from tests.inkling2_mini.test_inference import _mini

    model = _mini()
    inputs = []
    traced = []

    def visit(w, state, x, blocks, before, after, bank, position):
        inputs.append((before, after, position))
        return x, blocks, state, len(inputs)

    monkeypatch.setattr(model, "_run_layer", visit)
    monkeypatch.setattr(model, "_on_visit", lambda owner, hidden, routes: traced.append((owner, routes)))
    cache = mini.Cache(202179, 206410, (None,) * len(model._owners))
    for _ in range(2):
        _, _, cache = model._chunk(jnp.array([3]), cache)
    assert cache.position == 202181
    assert traced == list(zip(model._owners * 2, range(1, 97), strict=True))
    for i, (before, after, pos) in enumerate(inputs):
        owner = model._owners[i % 48]
        assert all(isinstance(a, jax.Array) and a.device == model.device for a in (before, after, pos))
        assert (int(before), int(after), int(pos)) == ((owner + 5) // 6, owner // 6 + 1, 202179 + i // 48)
        assert pos is inputs[(i // 48) * 48][2]
        assert before is inputs[i % 48][0] and after is inputs[i % 48][1]


def test_checkpoint_head_keeps_fp32_dot_before_softcap():
    # Two BF16 operands sum to 8 + 1/32, a BF16 midpoint that rounds to 8.
    # Rounding before the cap therefore changes the winner to the first row.
    from tests.inkling2_mini.test_inference import _mini

    comparison = _mini()
    cfg = comparison.config | {
        "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128, "d_rel": 16,
        "sliding_window_size": 1024, "log_scaling_n_floor": 8192,
    }
    d = cfg["hidden_size"]
    x = jnp.ones((1, d), jnp.bfloat16)
    head = jnp.zeros((cfg["vocab_size"], d), x.dtype)
    head = head.at[:2, 0].set(8).at[1, 1].set(1 / 32).at[-1, 0].set(16)
    args = x, jnp.empty((0, 1, d), x.dtype), jnp.zeros(d), jnp.ones(d), head, 30.
    rounded = comparison._run_readout(*args)
    assert rounded[0] == rounded[1] and rounded.argmax() == 0

    @jax.jit
    def softcap(logits, cap):
        return cap * jnp.tanh(logits / cap)

    expected = softcap(jnp.array([8., 8.03125], jnp.float32), 30.)
    for shared in (False, True):
        model = mini.MiniModel(cfg, comparison.weights, expert_mode="checkpoint", shared_attention=shared)
        logits = model._run_readout(*args)
        assert logits.shape == (cfg["unpadded_vocab_size"],) and logits.dtype == jnp.float32
        assert logits.argmax() == 1
        np.testing.assert_array_equal(logits[:2], expected)


def test_cropped_readout_keeps_fp32_softcap_and_first_maximum():
    x = jnp.ones((1, 128), jnp.bfloat16)
    head = jnp.asarray([.25, 1, 1, -1, 2], jnp.bfloat16)[:, None] * x
    args = x, jnp.zeros((4, 1, 128), x.dtype), jnp.zeros(128), jnp.ones(128), head, 256.
    padded = mini._jit(mini._readout)(*args)
    actual = mini._jit(partial(mini._readout, vocab_size=4))(*args)
    assert padded.argmax() == 4 and actual.argmax() == 1
    assert actual[1] == actual[2] and actual.dtype == jnp.float32
    np.testing.assert_array_equal(actual, padded[:4])
