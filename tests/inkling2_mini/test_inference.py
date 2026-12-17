"""Small matrices, real 24-owner / 48-visit topology and both release encodings."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from torad_tpu.models.inkling2_mini import inference
from torad_tpu.models.inkling2_mini.inference import MiniModel, _attend, _convolve, _route


def _mini():
    rng = np.random.default_rng(42)
    d, inter, heads, kv, hd, rel, experts = 32, 32, 6, 2, 4, 2, 3
    cfg = {
        "hidden_size": d, "intermediate_size": inter, "num_hidden_layers": 24,
        "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": hd, "d_rel": rel,
        "sliding_window_size": 4, "rel_extent": 4, "rms_norm_eps": 1e-6, "log_scaling_n_floor": 4,
        "log_scaling_alpha": 0.1, "local_layer_ids": [i for i in range(24) if i % 6 != 5],
        "n_layers_per_attn_res_block": 6, "sconv_kernel_size": 4,
        "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 4},
        "qk_l2_clip_threshold": 3.0, "rel_l2_clip_threshold": 2.0,
        "n_routed_experts": experts, "num_experts_per_tok": 2, "route_scale": 2.0,
        "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "final_logit_softcapping": 3.0,
        "unpadded_vocab_size": 23, "vocab_size": 32, "model_max_length": 32,
    }

    def rand(*shape):
        return jnp.asarray(rng.normal(0, 0.15, shape), dtype=jnp.bfloat16)

    w = {
        "embed.weight": rand(32, d), "unembed.weight": rand(32, d),
        "norm.weight": jnp.ones(d), "embed_norm.weight": jnp.ones(d),
        "attn_res.output_query": rand(d),
        "middle_cycle_cross_pass_queries": rand(24, d),
        "middle_cycle_cross_pass_kv_queries": rand(24, d),
    }
    for i in range(24):
        p = f"layers.{i}."
        local = i in cfg["local_layer_ids"]
        if i:
            w[f"attn_res.attn_queries.{i-1}"] = rand(d) if local else rand(3, d)
        w[f"attn_res.mlp_queries.{i}"] = rand(d)
        for stem in (["attn"] if local else ["q_input", "k_input", "v_input"]) + ["mlp"]:
            w[p + stem + "_norm.weight"] = jnp.ones(d)
        for stem in ["attn", "mlp"]:
            w[p + stem + "_sconv.weight"] = rand(d, 1, 4)
        for proj, rows in [("wq_du", heads*hd), ("wk_dv", kv*hd), ("wv_dv", kv*hd),
                           ("wr_du", heads*rel), ("gate_attn", heads*hd), ("attn_sink_proj", heads)]:
            w[p + f"attn.{proj}.weight"] = rand(rows, d)
        w[p + "attn.wo_ud.weight"] = rand(d, heads*hd)
        w[p + "attn.q_l2_clip.scale"] = jnp.ones((heads, hd))
        w[p + "attn.rel_l2_clip.scale"] = jnp.ones((heads, rel))
        w[p + "attn.rel_logits_proj.proj"] = rand(rel, 4)
        for branch in ("k", "v"):
            conv = p + f"attn.{branch}_sconv."
            if local:
                w[conv + "weight"] = rand(kv*hd, 1, 4)
            else:
                w[conv + "static_w"] = rand(4, kv*hd)
                w[conv + "weight_proj"] = rand(kv*4, d)
        if 6 <= i < 18:
            for kind in ("attn", "k", "v", "mlp"):
                c = p + f"controllers.{kind}."
                w[c + "down_weight"] = rand(4, 2*d)
                w[c + "gain_weight"] = rand(d, 4)
                w[c + "forget_weight"] = rand(d, 4)
        w[p + "mlp.gate.weight"] = rand(experts, d)
        w[p + "mlp.gate.bias"] = rand(experts).astype(jnp.float32)
        for stem, rows, width in (("w13", 2*inter, d), ("w2", d, inter)):
            name = p + f"mlp.experts.{stem}_weight"
            if i < 20:
                w[name] = jnp.asarray(rng.integers(256, size=(experts, rows, width//2), dtype=np.uint8))
                w[name + "_scale"] = jnp.full((experts, rows, width//16), 0x38, jnp.uint8)
                w[name + "_amax"] = jnp.ones(experts)
                w[name + "_outer_scale_denominator"] = jnp.array([16.0])
            else:
                w[name] = jax.lax.bitcast_convert_type(rand(experts, rows, width).astype(jnp.float8_e4m3fn), jnp.uint8)
                w[name + "_scale"] = jnp.full((experts, rows, width//32), 127, jnp.uint8)
    return MiniModel(cfg, {"model.llm." + k: v for k, v in w.items()})


def test_prefill_and_cached_tokens_agree_across_wrap_and_restarts():
    model = _mini()
    ids = [1, 7, 4, 9, 8, 11, 5]
    logits, state = model.prefill(ids, model.init_cache(10))
    assert logits.shape == (23,)
    assert np.isfinite(logits).all() and 0 < np.max(np.abs(logits)) <= 3
    assert len(state.layers) == 48 and state.position == len(ids)
    assert sum(layer.k.shape[0] == 4 for layer in state.layers) == 40
    for i in (6, 18):
        assert not np.array_equal(state.layers[i].k, state.layers[i+12].k)
        assert not np.array_equal(state.layers[i].v_conv, state.layers[i+12].v_conv)

    single = model.init_cache(10)
    for token in ids:
        last, single = model.prefill([token], single)
    np.testing.assert_array_equal(logits, last)
    # Includes both packed formats, every loop restart and the wrapped local rings.
    for grouped, cached in zip(state.layers, single.layers, strict=True):
        for actual, expected in zip(grouped, cached, strict=True):
            np.testing.assert_array_equal(actual, expected)
    continuation = list(model.generate(ids, max_new_tokens=3, eos_token_id=-1))
    assert len(continuation) == 3 and continuation[0] == int(jnp.argmax(logits))
    assert all(0 <= token < 23 for token in continuation)
    assert list(model.generate(ids, max_new_tokens=3, eos_token_id=continuation[0])) == []
    assert list(model.generate(ids, max_new_tokens=3, eos_token_id=-1)) == continuation
    with pytest.raises(ValueError, match="capacity"):
        model.prefill([1, 2, 3, 4], state)

    # The last predicted token does not need its own input position.
    model.config["model_max_length"] = len(ids)
    assert list(model.generate(ids, max_new_tokens=1, eos_token_id=-1)) == continuation[:1]


def test_long_prefill_uses_exact_tiles_and_matches_small_chunks(monkeypatch):
    model = _mini()
    # Two long tiles, the problematic 64-token remainder and a short tail.
    ids = [i % model.config["unpadded_vocab_size"] for i in range(128 * 2 + 64 + 7)]
    model.config["model_max_length"] = len(ids)
    initial = model.init_cache(len(ids))
    chunks = []
    original = model._chunk

    def observe(tokens, cache):
        chunks.append((cache.position, len(tokens)))
        return original(tokens, cache)

    monkeypatch.setattr(model, "_chunk", observe)
    logits, state = model.prefill(ids, initial)
    assert chunks == [(0, 128), (128, 128), (256, 32), (288, 32), (320, 7)]
    assert state.position == len(ids)

    chunks.clear()
    model.prefill(ids[:128], initial)
    assert chunks == [(0, 128)]

    chunks.clear()
    reference = initial
    for offset in range(0, len(ids), 64):
        expected, reference = model.prefill(ids[offset:offset + 64], reference)
    assert [size for _, size in chunks] == [32] * 10 + [7]
    np.testing.assert_array_equal(logits, expected)
    for grouped, small in zip(state.layers, reference.layers, strict=True):
        for actual, want in zip(grouped, small, strict=True):
            np.testing.assert_array_equal(actual, want)


def test_prefill_projects_each_active_expert_once_and_preserves_trace(monkeypatch):
    model = _mini()
    cfg = model.config
    layer = model._layers[6]  # loop boundary with messages and a four-token ring
    history = model.init_cache(10).layers[6]
    x = model.weights["model.llm.embed.weight"][jnp.array([1, 7, 4, 9, 8, 11, 5])]
    blocks = jnp.zeros((4, *x.shape), x.dtype).at[0].set(x)
    bank = jnp.stack((x, -x))

    counts = jax.new_ref(jnp.zeros(cfg["n_routed_experts"], jnp.int32))
    project = inference._project_expert

    def observe(cfg, w, expert, rows):
        counts[expert] += 1
        return project(cfg, w, expert, rows)

    monkeypatch.setattr(inference, "_project_expert", observe)

    @inference._jit
    def visit(w, state, inputs, depth, messages, start):
        return inference._visit(cfg, w, state, inputs, depth, 1, 2, messages, start, trace_routes=True)

    hidden, depth, _, ids = visit(layer, history, x, blocks, bank, 0)
    np.testing.assert_array_equal(counts[...], np.isin(np.arange(cfg["n_routed_experts"]), ids))
    for i in range(len(x)):
        y, d, history, choices = visit(layer, history, x[i:i+1], blocks[:, i:i+1], bank[:, i:i+1], i)
        np.testing.assert_array_equal(choices[0], ids[i])
        np.testing.assert_array_equal(y[0], hidden[i])
        np.testing.assert_array_equal(d[:, 0], depth[:, i])


def test_sink_and_global_horizon_are_separate():
    # A global key outside the bias horizon still participates. Newer keys
    # have bias log(2) and the zero-valued sink has unit mass.
    q = jnp.zeros((1, 3, 2))
    k = jnp.zeros((3, 1, 2))
    v = jnp.array([[[6., 0.]], [[0., 3.]], [[0., 3.]]])
    bias = jnp.full((1, 3, 2), jnp.log(2.0))
    out = _attend(q, k, v, bias, jnp.zeros((1, 3)), jnp.array([[2, 1, 0]]), 3)
    np.testing.assert_allclose(out, [[[1, 2]] * 3], atol=1e-5)
    local = _attend(q, k, v, bias, jnp.zeros((1, 3)), jnp.array([[2, 1, 0]]), 2)
    np.testing.assert_allclose(local, [[[0, 2.4]] * 3], atol=1e-5)


def test_dynamic_convolution_uses_current_first_and_keeps_raw_history():
    past = jnp.array([[1., 2.], [3., 4.], [5., 6.]])
    x = jnp.array([[7., 8.]])
    taps = jnp.array([[1., 0.], [0., 0.], [0., 0.], [0., 2.]])
    dyn = jnp.array([[[0., 1., 0., 0.]]])
    y, history = _convolve(x, past, taps, dyn)
    np.testing.assert_allclose(y, [[(7+7+5)/3, (8+4+6)/3]], atol=0.02)
    np.testing.assert_array_equal(history, [[3, 4], [5, 6], [7, 8]])


def test_negative_unit_tap_cancels_the_identity_before_rounding():
    x = jnp.array([[257.0]])  # not exactly representable in the BF16 history
    taps = jnp.array([[[0., 0., 0., -1.]]])
    y, _ = _convolve(x, jnp.zeros((3, 1), jnp.bfloat16), taps)
    np.testing.assert_array_equal(y, [[0.]])


def test_router_bias_changes_selection_not_combine_weights():
    ids, weights = _route(jnp.array([[0., 0., -1.]]), jnp.array([0., 1., 2.]), 2, 8.)
    np.testing.assert_array_equal(ids, [[2, 1]])
    expected = np.array([1/(1+np.e), 0.5])
    np.testing.assert_allclose(weights, [8 * expected / expected.sum()], rtol=1e-6)
