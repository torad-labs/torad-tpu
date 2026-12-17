"""All-greedy and prefix-free batches run in programs other traffic already uses.

Dispatch sends an all-greedy batch to the `full_vocab` program and every multi-row batch
to the shared-prefix program, so warmup compiles no greedy or prefix-free variants and
live traffic never meets one cold. That is sound only if the shared programs emit exactly
what the dedicated ones did, so this runs the same traffic through both and requires the
same tokens, the same accept counts and bit-identical device state.
"""

from __future__ import annotations

import os

# Must run before jax initializes so the engine sees 4 CPU devices.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import numpy as np

from torad_tpu.engine import executor as engine_mod
from torad_tpu.engine.executor import LiveTPUv3Engine
from torad_tpu.engine.compilation.shapes import GREEDY_MAX_TEMPERATURE
from tests.test_flash_swa_and_optimizations import _make_tiny_4chip_v3_bundle

# The long prompt reaches past the relative window, so its rows read far KV pages and the
# shared-prefix program merges an empty shared partial into a real private one.
_PROMPT_LENS = {"long": 2100, "short": 60, "mid": 300}

# (kind, sessions, temperatures, top_ps), run in order against one engine.
_TRAFFIC = (
    ("dspark", ("long", "short", "mid"), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),  # B=4, adaptive verify
    ("dspark", ("long",), (0.0,), (1.0,)),
    ("plain", ("long", "short"), (0.0, 0.0), (1.0, 1.0)),
    ("plain", ("mid",), (0.0,), (1.0,)),
    ("dspark", ("long", "short", "mid"), (0.7, 0.0, 1.0), (0.9, 1.0, 1.0)),  # top_p, sampled
    ("plain", ("long", "short"), (0.8, 0.0), (1.0, 1.0)),  # full_vocab, sampled
)
_STEPS_PER_ENTRY = 3


def _use_dedicated_programs(monkeypatch) -> None:
    """Dispatch as before the programs were shared: greedy and prefix-free variants of their own."""
    sampling_mode = engine_mod.decode_sampling_mode

    def dedicated_mode(temperatures, top_ps):
        if all(float(t) <= GREEDY_MAX_TEMPERATURE for t in temperatures):
            return "greedy"
        return sampling_mode(temperatures, top_ps)

    monkeypatch.setattr(engine_mod, "decode_sampling_mode", dedicated_mode)
    monkeypatch.setattr(engine_mod, "uses_shared_prefix_program", lambda batch_size: False)


def _run_traffic(weights, dspark_w):
    engine = LiveTPUv3Engine(
        weights,
        dspark_weights=dspark_w,
        max_context=4096,
        max_slots=4,
        global_kv_pages=12,
        dspark_ctx_len=64,
        enable_prefix_cache=False,
    )
    engine._rng = np.random.default_rng(2026)
    # Keep both runs on identical nominal batch buckets so `resolve_warm_decode_bucket`
    # does not pad B=1 up to B=4 only when `uses_shared_prefix_program` is patched False.
    engine.resolve_warm_decode_bucket = (
        lambda active_sess, _mode, *, plain: engine_mod.decode_batch_bucket(
            max(1, len(active_sess)), engine_mod.DECODE_BATCH_BUCKETS
        )
    )
    rng = np.random.default_rng(91)
    anchors = {
        sid: engine.prefill(sid, [int(x) for x in rng.integers(0, 480, size=(n,))], temperature=0.0)
        for sid, n in _PROMPT_LENS.items()
    }

    emitted_log = []
    for kind, sids, temps, top_ps in _TRAFFIC:
        # Independent prompts must not share any physical page.
        pages = [set(engine.sessions[s].page_table) for s in sids]
        assert sum(map(len, pages)) == len(set().union(*pages))
        for _ in range(_STEPS_PER_ENTRY):
            batch_anchors = [anchors[s] for s in sids]
            if kind == "dspark":
                emitted = engine.decode_step_dspark(
                    list(sids), batch_anchors, temperatures=list(temps), top_ps=list(top_ps)
                )
            else:
                emitted = [
                    [tok]
                    for tok in engine.decode_step_plain(
                        list(sids), batch_anchors, temperatures=list(temps), top_ps=list(top_ps)
                    )
                ]
            emitted_log.append((kind, sids, emitted))
            anchors.update({s: e[-1] for s, e in zip(sids, emitted)})

    state = [
        np.ascontiguousarray(np.asarray(leaf)).reshape(-1)
        for leaf in jax.tree.leaves((engine.gkv, engine.slots, engine.dkv))
    ]
    histories = {sid: list(engine.sessions[sid].token_ids) for sid in _PROMPT_LENS}
    # (batch, sampling mode, shared-prefix) of every decode program the traffic ran.
    programs = {(k[0], k[2], k[3]) for k in engine._plain_decode_compiled}
    programs |= {(k[0], k[2], k[4]) for k in engine._fused_dspark_compiled}
    return emitted_log, state, histories, programs


def test_shared_programs_emit_what_dedicated_greedy_and_prefix_free_programs_emitted(monkeypatch):
    weights, dspark_w, _ = _make_tiny_4chip_v3_bundle(seed=88)

    shared_log, shared_state, shared_hist, shared_programs = _run_traffic(weights, dspark_w)
    _use_dedicated_programs(monkeypatch)
    dedicated_log, dedicated_state, dedicated_hist, dedicated_programs = _run_traffic(weights, dspark_w)

    # The two runs compared different programs: dedicated greedy and prefix-free ones
    # against the shared ones that replace them.
    assert {mode for _, mode, _ in shared_programs} == {"full_vocab", "top_p"}
    assert all(shared == (batch >= 2) for batch, _, shared in shared_programs)
    assert "greedy" in {mode for _, mode, _ in dedicated_programs}
    assert not any(shared for _, _, shared in dedicated_programs)

    for step, (shared, dedicated) in enumerate(zip(shared_log, dedicated_log)):
        assert shared == dedicated, f"step {step} diverged: {shared} vs {dedicated}"
    assert shared_hist == dedicated_hist
    assert len(shared_state) == len(dedicated_state)
    for i, (a, b) in enumerate(zip(shared_state, dedicated_state)):
        assert a.dtype == b.dtype and a.shape == b.shape, f"state leaf {i}"
        assert np.array_equal(a.view(np.uint8), b.view(np.uint8)), f"state leaf {i} differs"
