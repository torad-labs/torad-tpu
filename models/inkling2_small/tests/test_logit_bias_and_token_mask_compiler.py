"""Sparse bias plans must match a dense sampling oracle without dense working arrays."""

import re
import subprocess
import sys
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

from models.inkling2_small.serving import logit_bias_and_token_mask_compiler as bias


def test_default_vocab_and_canonical_cache_key_ignore_spelling_order_and_zero_bias():
    compiler = bias.LogitBiasCompilerV3()
    assert compiler.compile(None) is compiler.compile({}) is None
    first = compiler.compile(MappingProxyType({"201087": 100, "2": -100, "1": -0.0, "12": -2.5}))
    equivalent = compiler.compile({12: -2.5, 2: -100.0, 201087: 100.0})
    assert equivalent is first
    assert first.vocab_size == 201_088
    assert first.token_ids == (2, 12, 201087)
    assert first.bias_values == (-100.0, -2.5, 100.0)
    assert first.hard_banned_ids == frozenset({2})
    assert first.positive_boost_ids == (201087,)
    assert re.fullmatch("[0-9a-f]+", first.cache_key)
    wider = bias.LogitBiasCompilerV3(vocab_size=201_089)
    assert wider.compile({12: -2.5, 2: -100, 201087: 100}).cache_key != first.cache_key


@pytest.mark.parametrize("request_bias", [
    [], "{}", 0, {True: 1}, {np.bool_(False): 1}, {1.0: 2}, {None: 0},
    {"1.0": 2}, {"1e0": 2}, {"1_0": 2}, {" 12 ": 2}, {"": 2}, {"-1": 2}, {16: 2},
    {12: 1.0, "12": 2.0}, {"012": 0.0, 12: 2.0}, {"12": -1.0, "+12": -1.0},
    {0: True}, {0: np.bool_(False)}, {0: "1"}, {0: 1j}, {0: None},
    {0: np.nan}, {0: np.inf}, {0: -np.inf}, {0: -100.01}, {0: 100.01},
    {0: 1, 1: 2, 2: 0, 3: 0},
])
def test_malformed_bias_is_rejected_even_when_some_entries_would_be_noops(request_bias):
    compiler = bias.LogitBiasCompilerV3(vocab_size=16, max_entries=3)
    with pytest.raises(bias.LogitBiasValidationError):
        compiler.compile(request_bias)
    assert compiler.stats()["validation_errors"] == 1
    assert compiler.stats()["cached_plans"] == 0


def test_rejects_banning_the_entire_vocabulary_and_honors_the_configured_threshold():
    compiler = bias.LogitBiasCompilerV3(vocab_size=3, hard_ban_threshold=-60)
    with pytest.raises(bias.LogitBiasValidationError):
        compiler.compile({0: -60, 1: -100, 2: -75})
    plan = compiler.compile({0: -60, 1: -59.5, 2: 0})
    assert plan.hard_banned_ids == frozenset({0})
    np.testing.assert_array_equal(compiler.apply_to_logits_numpy(plan, np.zeros(3)), [-np.inf, -59.5, 0])
    disabled = bias.LogitBiasCompilerV3(vocab_size=1, hard_ban_threshold=-101)
    np.testing.assert_array_equal(disabled.apply_to_logits_numpy(disabled.compile({0: -100}), np.zeros(1)), [-100])


def test_hits_refresh_lru_and_eviction_keeps_only_the_configured_number_of_plans():
    compiler = bias.LogitBiasCompilerV3(vocab_size=8, max_cached_plans=2)
    first = compiler.compile({0: 1})
    second = compiler.compile({1: 1})
    assert first is compiler.compile({"0": 1.0})
    compiler.compile({2: 1})
    assert first is compiler.compile({0: 1})
    rebuilt = compiler.compile({1: 1})
    assert rebuilt == second and rebuilt is not second
    assert compiler.stats() == {
        "compiles": 6, "cache_hits": 2, "cache_misses": 4, "validation_errors": 0,
        "applications": 0, "cached_plans": 2,
    }


def test_zero_entries_compile_to_noop_and_cache_can_be_disabled():
    compiler = bias.LogitBiasCompilerV3(vocab_size=4, max_cached_plans=0)
    first = compiler.compile({0: -0.0})
    assert first.token_ids == first.bias_values == first.positive_boost_ids == ()
    assert not first.hard_banned_ids
    assert compiler.compile({1: 0.0}) == first
    assert compiler.stats()["cached_plans"] == 0
    logits = np.arange(4, dtype=np.float32)
    for plan in (None, first):
        output = compiler.apply_to_logits_numpy(plan, logits)
        np.testing.assert_array_equal(output, logits)
        assert not np.shares_memory(output, logits)
        assert compiler.apply_to_logits_numpy(plan, logits, in_place=True) is logits


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sparse_scatter_matches_dense_oracle_in_place_or_with_copy(dtype):
    compiler = bias.LogitBiasCompilerV3(vocab_size=19)
    rng = np.random.default_rng(9173)
    raw = {str(i): float(v) for i, v in zip(range(1, 19, 2), rng.uniform(-99, 100, 9))}
    raw.update({"0": -100, "4": -100, "18": 0, "10": 100})
    plan = compiler.compile(raw)
    dense = np.array([raw.get(str(i), 0.0) for i in range(19)])
    for ndim in (1, 2):
        # Real sampler rows can be strided, e.g. a batch slice or shard view.
        logits = rng.normal(size=(4, 38)).astype(dtype)[:, ::2]
        if ndim == 1:
            logits = logits[1]
        original = logits.copy()
        expected = (original + dense).astype(dtype)
        expected[..., [0, 4]] = -np.inf
        copied = compiler.apply_to_logits_numpy(plan, logits)
        assert copied.dtype == logits.dtype and not np.shares_memory(copied, logits)
        np.testing.assert_array_equal(copied, expected)
        np.testing.assert_array_equal(logits, original)
        assert compiler.apply_to_logits_numpy(plan, logits, in_place=True) is logits
        np.testing.assert_array_equal(logits, expected)
    assert compiler.stats()["applications"] == 4


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fallback_is_only_for_rows_with_no_remaining_finite_support(dtype):
    compiler = bias.LogitBiasCompilerV3(vocab_size=6)
    plan = compiler.compile({1: -100, 3: -100, 5: 20})
    logits = np.array([
        [-np.inf, 30, -np.inf, 20, -np.inf, -np.inf],
        [2, 30, -np.inf, 20, -np.inf, -np.inf],
        [-np.inf, 30, -np.inf, 20, 3, -np.inf],
        [-np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf],
        [-np.inf, 30, -np.inf, 20, -np.inf, 1],
    ], dtype=dtype)
    want = np.array([
        [-np.inf, -1e30, -np.inf, -1e30, -np.inf, -np.inf],
        [2, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf],
        [-np.inf, -np.inf, -np.inf, -np.inf, 3, -np.inf],
        [-np.inf, -1e30, -np.inf, -1e30, -np.inf, -np.inf],
        [-np.inf, -np.inf, -np.inf, -np.inf, -np.inf, 21],
    ], dtype=dtype)
    output = compiler.apply_to_logits_numpy(plan, logits)
    np.testing.assert_array_equal(output, want)
    shifted = np.exp(output - np.max(output, axis=1, keepdims=True))
    assert np.isfinite(shifted / shifted.sum(axis=1, keepdims=True)).all()
    np.testing.assert_array_equal(compiler.apply_to_logits_numpy(plan, logits[0]), want[0])


def test_in_place_sparse_scatter_never_allocates_a_vocabulary_sized_work_array():
    compiler = bias.LogitBiasCompilerV3()
    plan = compiler.compile({4: -100, 100: 1.0, 201087: -4})
    logits = np.full((2, 201_088), -np.inf, dtype=np.float32)
    logits[0, 100] = 7
    logits[:, 4] = 5
    tracemalloc.start()
    try:
        compiler.apply_to_logits_numpy(plan, logits, in_place=True)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 128 * 1024
    np.testing.assert_array_equal(logits[:, 4], np.array([-np.inf, -1e30], dtype=np.float32))
    assert logits[0, 100] == 8


@pytest.mark.parametrize("logits", [
    [1.0] * 3, np.ones(3, dtype=np.int64), np.ones(3, dtype=np.float16),
    np.ones((1, 1, 3)), np.array(1.0), np.ones(4), np.ones((3, 4)),
])
def test_wrong_dtype_shape_or_input_type_is_rejected(logits):
    compiler = bias.LogitBiasCompilerV3(vocab_size=3)
    with pytest.raises(ValueError):
        compiler.apply_to_logits_numpy(compiler.compile({0: -100}), logits)


def test_readonly_inputs_work_with_copy_and_empty_batches_are_supported():
    compiler = bias.LogitBiasCompilerV3(vocab_size=3)
    plan = compiler.compile({0: -100, 2: 2})
    readonly = np.ones(3)
    readonly.setflags(write=False)
    np.testing.assert_array_equal(compiler.apply_to_logits_numpy(plan, readonly), [-np.inf, 1, 3])
    with pytest.raises(ValueError):
        compiler.apply_to_logits_numpy(plan, readonly, in_place=True)
    empty = np.empty((0, 3), dtype=np.float32)
    assert compiler.apply_to_logits_numpy(plan, empty, in_place=True) is empty


def test_parallel_compiles_share_a_single_immutable_plan():
    compiler = bias.LogitBiasCompilerV3(vocab_size=20)

    def compile_and_apply(index):
        plan = compiler.compile({7: -100, "3": 8} if index % 2 else {"7": -100.0, 3: 8.0})
        logits = compiler.apply_to_logits_numpy(plan, np.ones(20))
        assert logits[3] == 9 and logits[7] == -np.inf
        return plan

    with ThreadPoolExecutor(max_workers=12) as executor:
        plans = list(executor.map(compile_and_apply, range(128)))
    assert all(plan is plans[0] for plan in plans)
    assert compiler.stats() == {
        "compiles": 128, "cache_hits": 127, "cache_misses": 1, "validation_errors": 0,
        "applications": 128, "cached_plans": 1,
    }


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "logit_bias_and_token_mask_compiler.c"
    translated = subprocess.run([
        sys.executable, "-m", "cython", "-3",
        "-X", "annotation_typing=False,binding=True,embedsignature=False",
        "-o", str(output), str(Path(bias.__file__)),
    ], capture_output=True, text=True)
    assert translated.returncode == 0, f"Cython {cython.__version__}:\n{translated.stderr}"
    assert output.stat().st_size > 0
