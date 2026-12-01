import json
import math
from pathlib import Path
import shutil

import numpy as np
import pytest

from models.inkling2_small.serving import logprobs_calibration_streamer as streamer

compute = streamer.compute_topk_logprobs_from_logits
Assembler = streamer.StreamingLogprobsAssemblerV3


def test_stable_softmax_ranks_known_candidates_and_uses_full_topk_for_entropy():
    chosen, alternatives, margin, entropy = compute(
        21, [29, 21, 8], [10_000.0, 9_999.0, 10_000.0], top_k_return=2
    )
    denominator = 2 + math.exp(-1)
    top = -math.log(denominator)
    expected = top - 1
    assert chosen == pytest.approx(expected)
    assert [tid for tid, _ in alternatives] == [8, 29]
    assert [lp for _, lp in alternatives] == pytest.approx([top, top])
    assert margin == 0.0
    assert entropy == pytest.approx(-(2 * math.exp(top) * top + math.exp(expected) * expected))


@pytest.mark.parametrize("temperature,scale", [(0.0, 1.0), (1e-6, 1.0), (0.5, 2.0), (2.0, 0.5)])
def test_temperature_uses_raw_model_confidence_for_greedy_sampling(temperature, scale):
    chosen, _, margin, entropy = compute(1, [1, 2], [2.0, 0.0], temperature=temperature)
    assert chosen == pytest.approx(-math.log1p(math.exp(-2 * scale)))
    assert margin == pytest.approx(2 * scale)
    p = math.exp(chosen)
    assert entropy == pytest.approx(-p * math.log(p) - (1 - p) * math.log1p(-p))


def test_temperature_scaling_keeps_a_representable_gap_between_extreme_logits():
    chosen, top, margin, entropy = compute(
        2, [1, 2], [1e308, -1e308], temperature=1e308
    )
    assert margin == 2.0
    assert chosen == pytest.approx(-2 - math.log1p(math.exp(-2)))
    assert sum(math.exp(lp) for _, lp in top) == pytest.approx(1.0)
    assert entropy > 0


def test_topk_matches_full_cpu_reference_when_all_logits_are_supplied():
    rng = np.random.default_rng(705)
    for size in (1, 4, 37):
        for temperature in (0.0, 0.35, 1.0, 1.7):
            ids = rng.permutation(size)
            logits = rng.normal(800, 0.4, size)
            scaled = logits / (temperature or 1)
            expected = scaled - np.logaddexp.reduce(scaled)
            result, top, margin, entropy = compute(
                int(ids[-1]), ids, logits, temperature=temperature,
                top_k_return=size, vocab_size=size,
            )
            assert result == pytest.approx(expected[-1], abs=1e-10)
            order = np.argsort(-scaled)
            assert [tid for tid, _ in top] == list(ids[order])
            assert [lp for _, lp in top] == pytest.approx(expected[order], abs=1e-10)
            assert margin == pytest.approx(scaled[order[0]] - scaled[order[1]] if size > 1 else 0)
            assert entropy == pytest.approx(float(-np.dot(np.exp(expected), expected)), abs=1e-10)


def test_tail_bound_is_opt_in_and_exact_partition_takes_precedence():
    ids, logits = [1, 2], [8.0, 6.0]
    truncated, _, _, _ = compute(1, ids, logits, vocab_size=5)
    lower, top, margin, entropy = compute(
        1, ids, logits, vocab_size=5, include_tail_bound=True
    )
    assert truncated == pytest.approx(-math.log1p(math.exp(-2)))
    assert lower == pytest.approx(-math.log1p(4 * math.exp(-2)))
    assert lower < truncated
    assert margin == pytest.approx(2.0)
    assert entropy == pytest.approx(-sum(math.exp(lp) * lp for _, lp in top))

    vocab_logits = [8.0, 6.0, 5.0, 4.0, -15.0]
    temperature = 0.5
    partition = float(np.logaddexp.reduce(np.array(vocab_logits) / temperature))
    exact, top, _, _ = compute(
        1, ids, logits, vocab_size=5, temperature=temperature,
        include_tail_bound=True, logsumexp_override=partition,
    )
    assert exact == pytest.approx(16.0 - partition)
    assert top[1][1] == pytest.approx(12.0 - partition)


def test_explicit_chosen_logit_scores_token_outside_returned_candidates():
    chosen, alternatives, margin, entropy = compute(99, [1, 2], [5.0, 4.0], chosen_logit=3.0)
    assert chosen == pytest.approx(-2.0 - math.log1p(math.exp(-1)))
    assert [tid for tid, _ in alternatives] == [1, 2]
    assert margin == 1.0
    assert entropy > 0

    unavailable, top, _, _ = compute(99, [1, 2], [5.0, 4.0], top_k_return=0)
    assert unavailable == -9999.0
    assert top == []


@pytest.mark.parametrize("ids,logits,kwargs", [
    ([], [], {}),
    ([1, 2], [0], {}),
    ([1, 1], [0, 1], {}),
    ([1, -2], [0, 1], {}),
    ([1, 6], [0, 1], {"vocab_size": 6}),
    ([1, 2], [0, math.nan], {}),
    ([1, 2], [0, 1], {"temperature": -1}),
    ([1, 2], [0, 1], {"top_k_return": -1}),
    ([1, 2], [4, 5], {"logsumexp_override": 4}),
])
def test_invalid_logits_or_partition_cannot_emit_misleading_probabilities(ids, logits, kwargs):
    with pytest.raises(ValueError):
        compute(1, ids, logits, **kwargs)


def test_serialization_preserves_split_utf8_and_only_openai_fields():
    chunks = {7: b"\xf0\x9f", 8: b"\x98\x80", 9: "é"}
    assembly = Assembler(chunks.__getitem__, top_logprobs=2)
    first = assembly.append_step(7, [7, 9], [5.0, 4.0])
    second = assembly.append_step(8, [9, 8], [5.0, 4.0])
    final = assembly.to_openai_final_logprobs()
    assert len(final["content"]) == 2
    assert assembly.to_openai_delta_logprobs(first) == {"content": [final["content"][0]]}
    assert assembly.to_openai_delta_logprobs(second) == {"content": [final["content"][1]]}
    assert [row["token"] for row in final["content"]] == [
        chunks[token].decode(errors="replace") for token in (7, 8)
    ]
    assert bytes(sum((row["bytes"] for row in final["content"]), [])) == "😀".encode()
    for row in final["content"]:
        assert set(row) == {"token", "logprob", "bytes", "top_logprobs"}
        assert all(set(alt) == {"token", "logprob", "bytes"} for alt in row["top_logprobs"])
    assert final["content"][0]["top_logprobs"][1]["bytes"] == [195, 169]
    assert first.utf8_bytes == (240, 159) and second.utf8_bytes == (152, 128)
    assert isinstance(first.top_logprobs[0], streamer.TopTokenLogprob)
    json.dumps(final, allow_nan=False)

    final["content"][0]["bytes"].clear()
    assert assembly.to_openai_final_logprobs()["content"][0]["bytes"] == [240, 159]


def test_assembler_honors_alternative_count_and_forwards_exact_partition():
    seen = []

    def resolver(token_id):
        seen.append(token_id)
        return str(token_id)

    assembly = Assembler(resolver)
    assert assembly.to_openai_final_logprobs() == {"content": []}
    entry = assembly.append_step(1, [1, 2], [6.0, 5.0], logsumexp_override=7.0)
    assert entry.logprob == -1.0
    assert entry.top_logprobs == ()
    assert seen == [1]
    assert assembly.to_openai_final_logprobs()["content"][0]["top_logprobs"] == []
    for k in (-1, 21):
        with pytest.raises(ValueError):
            Assembler(resolver, top_logprobs=k)
    assembly = Assembler(resolver, top_logprobs=20)
    assert len(assembly.append_step(1, list(range(30)), list(range(30))).top_logprobs) == 20


def test_sequence_calibration_counts_low_confidence_and_reports_perplexity():
    assembly = Assembler(
        str, low_confidence_logprob_threshold=-2.0, uncertainty_mean_logprob_threshold=-1.2
    )
    empty = assembly.summarize_confidence()
    assert empty == streamer.SequenceConfidenceSummaryV3(0, 0.0, 1.0, 0.0, 0.0, 0.0, 0, False)
    confident = assembly.append_step(1, [1, 2], [0.0, -4.0])
    assert not assembly.summarize_confidence().uncertainty_flag
    unlikely = assembly.append_step(2, [1, 2], [0.0, -4.0])
    summary = assembly.summarize_confidence()
    expected_mean = (confident.logprob + unlikely.logprob) / 2
    assert summary.token_count == 2
    assert summary.mean_logprob == pytest.approx(expected_mean)
    assert summary.perplexity == pytest.approx(math.exp(-expected_mean))
    assert summary.min_logprob == unlikely.logprob
    assert summary.mean_top1_top2_margin == 4.0
    assert summary.mean_entropy_nats == confident.truncated_entropy_nats
    assert summary.low_confidence_token_count == 1
    assert summary.uncertainty_flag


def test_unknown_chosen_probability_is_json_safe_and_flags_uncertainty():
    assembly = Assembler(str, top_logprobs=2)
    entry = assembly.append_step(8, [1], [0.0])
    assert entry.logprob == -9999.0
    assert assembly.summarize_confidence().uncertainty_flag
    assert assembly.summarize_confidence().perplexity == math.inf
    json.dumps(assembly.to_openai_final_logprobs(), allow_nan=False)


def test_cython_translates_logprob_streamer_with_production_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    from Cython.Build import cythonize
    from setuptools import Extension

    source = tmp_path / Path(streamer.__file__).name
    shutil.copyfile(streamer.__file__, source)
    cythonize(
        [Extension("_logprobs_calibration_streamer_test", [str(source)])],
        compiler_directives={
            "language_level": "3",
            "annotation_typing": False,
            "binding": True,
            "embedsignature": False,
        },
        nthreads=1,
        quiet=True,
    )
    with source.with_suffix(".c").open() as translated:
        assert f"Generated by Cython {cython.__version__}" in translated.readline()
