"""The Mini runner replays the Small matrix; no weights or TPU required."""

import argparse
import json
from types import SimpleNamespace

import numpy as np
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from scripts.eval_mini import (
    DEFAULT_LENGTHS,
    DEFAULT_OUTPUT_TOKENS,
    OWNERS,
    STEPS,
    VOCAB,
    Candidate,
    ReplayPair,
    add_workload_arguments,
    compare,
    main,
    matrix_workloads,
    replay_pairs,
    request_ids,
)
from tools.prepare_claude_code_replay_inputs import TIERS


@pytest.fixture(scope="module")
def tokenizer():
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tok = Tokenizer(models.BPE({ch: i for i, ch in enumerate(alphabet)}, []))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    return tok


def options(*args):
    parser = argparse.ArgumentParser()
    add_workload_arguments(parser)
    return parser.parse_args(args)


@pytest.fixture(scope="module")
def matrix(tokenizer):
    return list(replay_pairs(options(), tokenizer))


def test_same_inputs_as_smalls_first_client(matrix, tokenizer):
    workloads, count = matrix_workloads(options(), tokenizer)
    assert len(workloads) == len(matrix) == len(DEFAULT_LENGTHS)
    for floor, (label, get, _), pair in zip(DEFAULT_LENGTHS, workloads, matrix, strict=True):
        cold, follow = get(0)
        assert pair.name == label
        assert pair.cold == request_ids(cold, tokenizer)
        assert pair.followup == request_ids(follow, tokenizer)
        assert floor <= count(cold) == len(pair.cold) < count(follow)
        assert pair.budgets == (DEFAULT_OUTPUT_TOKENS, DEFAULT_OUTPUT_TOKENS)
        # The serving renderer resolves wire tool IDs into names, not ID strings.
        rendered = tokenizer.decode(pair.cold)
        assert rendered.count("<|message_model|>Read<|content_invoke_tool_json|>") > 1
        assert rendered.count("<|message_tool|>Read<|content_text|>") == (len(cold["messages"]) - 1) // 2


def test_captured_trajectories_replay_actual_next_turns(tmp_path, tokenizer):
    # Build input-only fixtures from different complete public-source histories.
    from benchmarks.claude_code_workload import stdlib_chunks
    from scripts.eval_mini import source_pair

    chunks = stdlib_chunks()
    paths, expected = [], []
    for lane, floor in enumerate(TIERS):
        cold, follow = source_pair(floor, lane, chunks, lambda b: len(request_ids(b, tokenizer)))
        follow["max_tokens"] = 192
        path = tmp_path / f"session-{lane}.json"
        path.write_text(json.dumps({"cold": cold, "followup": follow}))
        paths.append(str(path))
        expected.append((request_ids(cold, tokenizer), request_ids(follow, tokenizer)))
    pairs = list(replay_pairs(options("--bench-traces", *paths), tokenizer))
    assert [(p.cold, p.followup) for p in pairs] == expected
    assert [p.budgets for p in pairs] == [(DEFAULT_OUTPUT_TOKENS, 192)] * len(TIERS)
    assert len({p.name for p in pairs}) == len(TIERS)


def test_cached_turn_reuses_only_the_shared_history(matrix):
    from scripts.bench_mini import benchmark

    pair = matrix[0]
    shared = len(pair.cold) - 1
    follow = pair.cold[:shared] + [(pair.cold[-1] + 1) % 256] + pair.followup[-512:]
    visits = []

    class Replay:
        _layers = ()
        device = SimpleNamespace(memory_stats=dict)

        def init_cache(self, capacity):
            return SimpleNamespace(position=0)

        def prefill(self, inputs, cache):
            visits.append((cache.position, inputs))
            return np.array([0.0, 1.0]), SimpleNamespace(position=cache.position + len(inputs))

    _, sample = next(benchmark(Replay(), pair.cold, follow, pair.budgets, stop_ids={1}))
    assert visits == [(0, pair.cold[:shared]), (shared, pair.cold[shared:]), (shared, follow[shared:])]
    assert sample["cold"]["output_tokens"] == 1
    assert sample["cold"]["stop_reason"] == "eos"
    assert sample["cold"]["decode_steps"] == 0
    assert sample["cold"]["decode_tokens_per_s"] is None
    assert sample["cold"]["decode_p95_ms"] is None
    assert sample["followup"]["reused_tokens"] == shared
    assert sample["followup"]["context_tokens"] == len(follow)


def visit_data(ids):
    passes = np.repeat([0, 1, 2, 0], [18, 12, 12, 6])
    hidden = np.zeros((48, STEPS, 2304), np.float32)
    hidden[..., 0] = 1
    return {
        "ids": np.asarray(ids), "owners": np.array(OWNERS), "passes": passes,
        "predictor_positions": np.arange(len(ids) - 257, len(ids) - 1),
        "hidden_boundary": np.array("post_mlp_residual"),
        "hidden": hidden, "routes": np.tile(np.arange(8, dtype=np.int32), (48, STEPS, 1)),
    }


def test_late_position_metrics_and_alignment(matrix):
    count = STEPS
    ids = matrix[0].followup
    labels = np.array(ids[-count:])
    logits = np.zeros((count, VOCAB), np.float32)
    logits[np.arange(count), labels] = 2
    assert len(OWNERS) == 48
    ref = dict(visit_data(ids), logits=logits)
    port = {k: v.copy() for k, v in ref.items()}
    port["logits"][-1] = np.roll(logits[-1], 1)
    port["hidden"][18, -1, 0] = 2  # a scale change is invisible to cosine
    port["hidden"][41, -1, :2] = [0., 1.]
    port["routes"] = port["routes"][..., ::-1]
    port["routes"][41, -1, :4] += 10
    report = compare(ref, port)
    assert report["n_positions"] == count
    assert report["top1_mismatch_offsets"] == [count - 1]
    assert report["top1_match"] == (count - 1) / count
    assert report["kl_div"] == pytest.approx(2 * (np.exp(2) - 1) / (np.exp(2) + VOCAB - 1) / count)
    last_core = report["visits"][41]
    assert last_core["cosine"] == (count - 1) / count
    assert last_core["router_overlap"] == (count - 0.5) / count
    assert last_core["same_set"] == (count - 1) / count
    assert last_core["pass"] == 2 and last_core["owner"] == 17
    miss, = report["mismatch_visits"]
    assert miss["offset"] == count - 1 and miss["predictor_position"] == len(ids) - 2
    assert miss["first_hidden_difference"] == 18
    assert miss["first_route_difference"] == 41
    assert miss["cosine_by_visit"][41] == 0
    assert miss["relative_l2_by_visit"][18] == 1
    assert miss["router_overlap_by_visit"][41] == 0.5
    json.dumps(report, allow_nan=False)


def test_visit_alignment_and_completeness(matrix):
    ref = visit_data(matrix[0].cold)
    ref["logits"] = np.broadcast_to(np.float32(1), (STEPS, VOCAB))
    for key in ("ids", "owners", "passes", "predictor_positions"):
        with pytest.raises(ValueError, match=key):
            compare(ref, dict(ref, **{key: ref[key] + 1}))
    for key in ("owners", "passes", "predictor_positions", "hidden_boundary", "hidden"):
        with pytest.raises(ValueError, match=key):
            compare(ref, {k: v for k, v in ref.items() if k != key})
    with pytest.raises(ValueError, match="hidden_boundary"):
        compare(ref, dict(ref, hidden_boundary=np.array("next_mix")))
    for key in ("hidden", "routes"):
        for invalid in (ref[key][..., :0], ref[key][..., :1], ref[key][:47], ref[key][:, :-1]):
            with pytest.raises(ValueError, match=key):
                compare(ref, dict(ref, **{key: invalid}))
    for invalid in (ref["routes"].astype(float), ref["routes"] - 1, ref["routes"] + 121,
                    np.zeros_like(ref["routes"])):
        with pytest.raises(ValueError, match="routes"):
            compare(ref, dict(ref, routes=invalid))
    for value in (np.nan, 0.):
        ref["hidden"][17, 42, 0] = value
        with pytest.raises(ValueError, match="hidden"):
            compare(ref, ref)


def test_stale_sidecar_cannot_label_different_rows(matrix, tmp_path):
    from scripts.eval_mini import compare_pair

    pair = matrix[0]
    ids = np.asarray(pair.cold, np.int32)
    for name in ("reference", "candidate"):
        path = tmp_path / name
        path.mkdir()
        np.savez(path / "cold.npz", ids=ids)
    for key, wrong in (("ids_sha256", "old"), ("predictor_start", len(ids) - STEPS), ("visits", 48)):
        (path / "capture.json").write_text(json.dumps({"cold": {key: wrong}}))
        with pytest.raises(ValueError, match=key):
            compare_pair(pair, tmp_path / "reference", path)


def test_confident_miss_trace_without_routes(matrix):
    data = visit_data(matrix[0].cold)
    del data["routes"]
    logits = np.zeros((STEPS, VOCAB), np.float32)
    logits[:, 1] = 30.
    other = logits.copy()
    other[20, 1:3] = [0., 30.]
    result = compare(dict(data, logits=logits), dict(data, logits=other))
    miss, = result["mismatch_visits"]
    assert miss["offset"] == 20 and miss["reference_top1_prob"] > .999
    assert miss["first_hidden_difference"] is None
    assert "first_route_difference" not in miss
    assert "router_overlap" not in result["visits"][0]


def test_export_round_trip_without_retokenizing(tmp_path, tokenizer, matrix):
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    out = tmp_path / "pairs"
    main(["export", str(tmp_path), str(out), "--bench-lengths", str(DEFAULT_LENGTHS[0]),
          "--bench-output-tokens", "89"])
    path = out / f"{matrix[0].name}.npz"
    with np.load(path, allow_pickle=False) as saved:
        assert saved["cold"].dtype == saved["followup"].dtype == np.int32
    pair = ReplayPair.load(path)
    assert pair.cold == matrix[0].cold and pair.followup == matrix[0].followup
    assert pair.budgets == (89, 89)
    duplicate = tmp_path / "again.npz"
    pair.save(duplicate)
    assert path.read_bytes() == duplicate.read_bytes()


def test_greedy_includes_first_prediction_and_stops_on_eos(matrix, monkeypatch):
    from scripts import bench_mini

    pair = matrix[0]
    shared = len(pair.cold)
    assert pair.cold == pair.followup[:shared]
    predictions = iter((3, 4, 5, 7))
    visits = []
    times = iter((1., 3., 3.5, 4., 14., 15., 15.25))
    monkeypatch.setattr(bench_mini, "perf_counter", times.__next__)

    class Greedy:
        _layers = ()
        device = SimpleNamespace(memory_stats=dict)

        def init_cache(self, capacity):
            assert capacity == len(pair.followup) + 5 - 1
            return SimpleNamespace(position=0)

        def prefill(self, inputs, cache):
            visits.append((cache.position, inputs))
            return np.eye(8)[next(predictions)], SimpleNamespace(position=cache.position + len(inputs))

    def publish(label, partial):
        assert label == "first" and "followup" not in partial
        assert next(times) == 4.  # Ten seconds spent reporting must not enter either TTFT.

    _, sample = next(bench_mini.benchmark(Greedy(), pair.cold, pair.followup, (2, 5),
                                          stop_ids={7}, on_cold=publish))
    assert visits == [(0, pair.cold), (shared, [3]), (shared, pair.followup[shared:]), (len(pair.followup), [5])]
    cold, cached = sample["cold"], sample["followup"]
    assert (cold["output_tokens"], cold["stop_reason"]) == (2, "max_tokens")
    assert (cached["output_tokens"], cached["stop_reason"]) == (2, "eos")
    assert cold["ttft_ms"] == 2000 and cached["ttft_ms"] == 1000
    assert cold["decode_tokens_per_s"] == 2 and cached["decode_tokens_per_s"] == 4
    assert cached["input_tokens"] == len(pair.followup) - shared


def test_timed_pair_keeps_the_unscored_snapshot_for_parity(matrix):
    from scripts.bench_mini import shared_prefix, time_pair

    pair = matrix[0]
    shared = shared_prefix(pair.cold, pair.followup, targets=STEPS)
    calls = []

    class Greedy:
        _layers = ()
        device = SimpleNamespace(memory_stats=dict)

        def init_cache(self, capacity):
            return SimpleNamespace(position=0)

        def prefill(self, inputs, cache):
            calls.append((cache.position, inputs))
            return np.array([0., 1.]), SimpleNamespace(position=cache.position + len(inputs))

    stats, snapshot = time_pair(Greedy(), pair.cold, pair.followup, (2, 2), {7}, shared)
    assert snapshot.position == shared == len(pair.cold) - STEPS - 1
    assert calls == [
        (0, pair.cold[:shared]),
        (shared, pair.cold[shared:]), (len(pair.cold), [1]),
        (shared, pair.followup[shared:]), (len(pair.followup), [1]),
    ]
    assert stats["cold"]["input_tokens"] == len(pair.cold)
    assert stats["followup"]["reused_tokens"] == shared


@pytest.mark.parametrize("visits", [False, True])
def test_timing_and_scoring_share_one_untraced_prefix(matrix, tmp_path, monkeypatch, visits):
    """Simulate the actual cold, follow-up and score boundaries without a model run."""
    import jax

    from torad_tpu.models.inkling2_mini import inference, loader
    from scripts import eval_mini

    pair = matrix[1]
    path = tmp_path / "pair.npz"
    ReplayPair(pair.name, pair.cold, pair.followup, (2, 2)).save(path)
    shared = len(pair.cold) - STEPS - 1
    out = tmp_path / "run"
    weight = np.array([151], np.uint8)
    loads, views, calls, branches, saved = [], [], [], [], []

    class Checkpoint:
        def __init__(self, source):
            self.config = {}
            self.index = SimpleNamespace(config={"eos_token_id": 7})

        def load(self, device):
            loads.append(device)
            return {"bank": weight}

    class View:
        _layers = ()
        device = SimpleNamespace(memory_stats=dict)

        def __init__(self, config, weights, *, expert_mode, on_visit, shared_attention):
            assert expert_mode == "checkpoint" and shared_attention
            assert weights["bank"] is weight
            self.config, self.weights, self.shared_attention = config, weights, shared_attention
            self.on_visit = on_visit
            self.trace_routes = on_visit is not None  # fixed when MiniModel builds its layer JIT
            views.append(self)

        def init_cache(self, capacity):
            assert capacity == len(pair.followup) + 1
            return SimpleNamespace(position=0)

        def prefill(self, inputs, cache):
            assert (self.on_visit is not None) == self.trace_routes
            if cache.position == shared:
                branches.append(cache)
            # Cold must already be durable when the cached request begins, and
            # both timings must be durable before the first scored predictor.
            if len(calls) in (3, 5):
                first = json.loads((out / "benchmark.json").read_text())["first"]
                assert first["cold"]["output_tokens"] == 2
                assert ("followup" in first) == (len(calls) == 5)
            calls.append((self.trace_routes, cache.position, inputs))
            advanced = SimpleNamespace(position=cache.position + len(inputs))
            if len(calls) <= 5:
                assert not self.trace_routes and len(views) == 1
                return np.eye(8)[3], advanced
            if self.trace_routes:
                assert len(inputs) == 1
                hidden = np.ones((1, 2304), np.float32)
                hidden[0, 0] = inputs[0]
                for owner in OWNERS:
                    self.on_visit(owner, hidden, np.arange(8)[None, :])
            logits = np.zeros(VOCAB, np.float32)
            logits[inputs[-1]] = 1
            return logits, advanced

    def save(filename, **arrays):
        turn = filename.stem
        saved.append(turn)
        ids = getattr(pair, turn)
        np.testing.assert_array_equal(arrays["ids"], ids)
        np.testing.assert_array_equal(arrays["logits"].argmax(1), ids[-STEPS - 1:-1])
        assert ("hidden" in arrays) == ("routes" in arrays) == visits
        if visits:
            np.testing.assert_array_equal(arrays["hidden"][41, :, 0], ids[-STEPS - 1:-1])
            np.testing.assert_array_equal(arrays["predictor_positions"], np.arange(len(ids) - STEPS - 1, len(ids) - 1))

    monkeypatch.setattr(jax, "devices", lambda backend: [SimpleNamespace(device_kind="mock")])
    monkeypatch.setattr(loader, "MiniCheckpoint", Checkpoint)
    monkeypatch.setattr(inference, "MiniModel", View)
    monkeypatch.setattr(eval_mini, "stop_ids", lambda source, eos: {eos})
    monkeypatch.setattr(np, "savez", save)
    args = ["candidate", str(tmp_path), str(path), str(out), "--shared-attention", "--time-generation"]
    main([*args, "--visits"] if visits else args)

    assert len(loads) == 1 and len(views) == (2 if visits else 1)
    assert not views[0].trace_routes and views[0].on_visit is None
    if visits:
        assert views[1].weights is not views[0].weights
    assert len(branches) == 4 and all(cache is branches[0] for cache in branches)
    expected = [(False, 0, pair.cold[:shared])]
    for ids in (pair.cold, pair.followup):
        expected.extend([(False, shared, ids[shared:]), (False, len(ids), [3])])
    for ids in (pair.cold, pair.followup):
        start = len(ids) - STEPS - 1
        if start > shared:
            expected.append((False, shared, ids[shared:start]))
        expected.extend((visits, i, [ids[i]]) for i in range(start, len(ids) - 1))
    assert calls == expected
    assert saved == ["cold", "followup"]
    timing = json.loads((out / "benchmark.json").read_text())
    capture = json.loads((out / "capture.json").read_text())
    assert capture["variant"] == timing["variant"] == "small-bf16-page1024-nvfp4-pallas-group128-w13-w2"
    assert capture["followup"]["reused_tokens"] == timing["first"]["followup"]["reused_tokens"] == shared


def test_standalone_benchmark_emits_cold_before_followup(matrix, tmp_path, monkeypatch):
    from scripts import eval_mini

    pair = matrix[0]
    path = tmp_path / "pair.npz"
    pair.save(path)

    class Interrupted:
        _layers = ()
        device = SimpleNamespace(memory_stats=dict)

        def init_cache(self, capacity):
            return SimpleNamespace(position=0)

        def prefill(self, inputs, cache):
            if cache.position:
                raise InterruptedError
            assert inputs == pair.cold
            return np.array([0., 1.]), SimpleNamespace(position=len(inputs))

    monkeypatch.setattr(eval_mini, "load_mini", lambda *a, **kw: (Interrupted(), {}, 1))
    monkeypatch.setattr(eval_mini, "stop_ids", lambda source, eos: {eos})
    with pytest.raises(InterruptedError):
        main(["benchmark", str(tmp_path), str(path), str(tmp_path)])
    first = json.loads((tmp_path / "benchmark.json").read_text())["first"]
    assert first["cold"]["context_tokens"] == len(pair.cold)
    assert "followup" not in first


def test_scored_context_floor_and_early_branch(matrix, tmp_path):
    from scripts.bench_mini import shared_prefix

    pair = matrix[0]
    length = TIERS[0] + STEPS
    assert shared_prefix(pair.cold[:length], pair.followup, targets=STEPS) == TIERS[0] - 1
    short = ReplayPair("short", pair.cold[:length - 1], pair.followup, pair.budgets)
    path = tmp_path / "short.npz"
    short.save(path)
    with pytest.raises(ValueError, match="200,000"):
        main(["candidate", str(tmp_path), str(path), str(tmp_path)])
    cold = pair.cold.copy()
    cold[-1024] += 1
    assert shared_prefix(cold, pair.followup, targets=STEPS) == len(cold) - 1024


def test_offline_rejects_misaligned_or_partial_distributions(matrix):
    ids = np.array(matrix[0].cold, np.int32)
    for shape in ((STEPS, VOCAB - 1), (STEPS, VOCAB + 1), (STEPS - 1, VOCAB)):
        bad = {"ids": ids, "logits": np.broadcast_to(np.float32(0), shape)}
        with pytest.raises(ValueError, match="logits"):
            compare(bad, bad)
    with pytest.raises(ValueError, match="ids"):
        compare({"ids": ids}, {"ids": ids.astype(float)})
    changed = ids.copy()
    changed[42] += 1  # identical scored suffixes, different history
    with pytest.raises(ValueError, match="ids"):
        compare({"ids": ids}, {"ids": changed})
    with pytest.raises(ValueError, match="ids"):
        compare({"ids": changed}, {"ids": changed}, expected_ids=ids)
    for invalid in (-1, VOCAB):
        changed[-1] = invalid
        with pytest.raises(ValueError, match="ids"):
            compare({"ids": changed}, {"ids": changed})
    bad = {"ids": ids, "logits": np.broadcast_to(np.float32(np.nan), (STEPS, VOCAB))}
    with pytest.raises(ValueError, match="Non-finite"):
        compare(bad, bad)


def test_checkpoint_capture_and_external_logits_only_comparison(matrix, tmp_path, monkeypatch):
    """Use production-width scores and real rendered histories, but no weights or devices."""
    import jax

    from torad_tpu.models.inkling2_mini import inference, loader

    pair = matrix[0]
    pair_path = tmp_path / "pair.npz"
    pair.save(pair_path)
    shared = len(pair.cold) - STEPS - 1
    calls = []
    device = SimpleNamespace(device_kind="mock")
    candidate = tmp_path / "candidate"
    external = tmp_path / "external"
    external.mkdir()

    class Checkpoint:
        def __init__(self, source):
            self.index = SimpleNamespace(config={"eos_token_id": 200006})
            self.config = {}

        def load(self, device):
            return {}

    class Echo:
        def __init__(self, config, weights, *, expert_mode, on_visit, shared_attention=False):
            assert expert_mode == "checkpoint"
            self.config, self.weights = config, weights
            self.shared_attention = shared_attention
            if on_visit is not None:
                assert shared_attention
            self.on_visit = on_visit

        def init_cache(self, capacity):
            assert capacity == len(pair.followup) - 1
            return 0

        def prefill(self, inputs, cache):
            calls.append((cache, inputs))
            if len(inputs) > 1:
                assert self.on_visit is None  # no instrumentation on the unscored history
                return None, cache + len(inputs)
            for owner in OWNERS:
                state = np.ones((1, 2304), np.float32)
                state[0, :2] = inputs[0], owner
                self.on_visit(owner, state, np.arange(owner, owner + 8)[None, :])
            scores = np.zeros(VOCAB, np.float32)
            scores[inputs[0]] = 1
            return scores, cache + 1

    monkeypatch.setattr(jax, "devices", lambda backend: [device])
    monkeypatch.setattr(loader, "MiniCheckpoint", Checkpoint)
    monkeypatch.setattr(inference, "MiniModel", Echo)
    default = Candidate(tmp_path, visits=False)
    assert default.model.on_visit is None and not default.model.shared_attention
    main(["candidate", str(tmp_path), str(pair_path), str(candidate), "--visits", "--shared-attention"])
    summary = json.loads((candidate / "capture.json").read_text())
    assert summary["kind"] == "mini-checkpoint-shared-attention"
    assert summary["variant"] == "small-bf16-page1024-nvfp4-pallas-group128-w13-w2"
    assert summary["cold"]["reused_tokens"] == 0
    assert summary["followup"]["reused_tokens"] == shared

    expected = [(0, pair.cold[:shared])]
    for turn, ids in (("cold", pair.cold), ("followup", pair.followup)):
        start = len(ids) - STEPS - 1
        if start > shared:
            expected.append((shared, ids[shared:start]))
        expected.extend((i, [ids[i]]) for i in range(start, len(ids) - 1))
        with np.load(candidate / f"{turn}.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["ids"], ids)
            np.testing.assert_array_equal(data["logits"].argmax(1), ids[start:-1])
            np.testing.assert_array_equal(data["hidden"][41, :, 0], ids[start:-1])
            np.testing.assert_array_equal(data["routes"][:, -1, 0], OWNERS)
            np.testing.assert_array_equal(data["predictor_positions"], np.arange(start, len(ids) - 1))
            np.testing.assert_array_equal(data["passes"], np.repeat([0, 1, 2, 0], [18, 12, 12, 6]))
            assert str(data["hidden_boundary"]) == "post_mlp_residual"
        # A second host predicts the targets instead. No visit arrays or metadata required.
        scores = np.zeros((STEPS, VOCAB), np.float16)
        scores[np.arange(STEPS), ids[-STEPS:]] = 1
        np.savez(external / f"{turn}.npz", ids=np.array(ids, np.int32), logits=scores)
    assert calls == expected

    path = tmp_path / "metrics.json"
    main(["compare", str(pair_path), str(external), str(candidate), "--out", str(path)])
    report = json.loads(path.read_text())
    assert report["candidate_variant"] == summary["variant"]
    assert "reference_variant" not in report
    for turn, ids in (("cold", pair.cold), ("followup", pair.followup)):
        result = report[turn]
        assert result["context_tokens"] == len(ids) - STEPS
        assert result["n_positions"] == STEPS
        assert result["ppl_base"] == pytest.approx((VOCAB - 1 + np.e) / np.e)
        assert result["ppl_cand"] > result["ppl_base"]
        assert result["top1_match"] == np.mean(np.diff(ids[-STEPS - 1:]) == 0)
        assert "visits" not in result

