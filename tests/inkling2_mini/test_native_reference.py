"""Index and hook tests. No weights, inference engine or GPU runtime."""

import sys
from contextlib import AbstractContextManager
from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.mini_native_reference import ROWS, VOCAB, PredictorRows, load_pair


def indices(size=250_291):
    # Distinct position markers for checking slices, never sent to a model.
    return np.random.default_rng(73).integers(VOCAB, size=size, dtype=np.int32)


@pytest.mark.parametrize("cached", [0, 245_760, 249_984])
def test_chunk_rows_are_exact_causal_predecessors(cached):
    ids = indices()
    rows = PredictorRows(ids, 250_000 if cached else 0)
    # Split the prediction window across chunks, including a final singleton.
    boundaries = [*range(cached, len(ids) - 2, 8192), len(ids) - 2, len(ids) - 1]
    actual = []
    for a, b in pairwise(boundaries):
        positions = np.arange(a, b)
        for source, dest in rows.slices(positions, ids[a:b]):
            actual.extend(positions[source])
            np.testing.assert_array_equal(rows.targets[dest], ids[positions[source] + 1])
    np.testing.assert_array_equal(actual, np.arange(len(ids) - 1)[-256:])
    np.testing.assert_array_equal(ids[actual], ids[-257:-1])
    assert rows.first == cached
    assert rows.end == len(ids) - 1


def test_full_suffix_and_independent_target_alignment():
    ids = indices()
    rows = PredictorRows(ids, 250_000)
    start = 249_984
    slices = list(rows.slices(np.arange(start, len(ids) - 1), ids[start:-1]))
    assert [dest for _, dest in slices] == [slice(0, 255), slice(255, 256)]
    # A view with value r+c in column c of row r; no dense score allocation.
    logits = np.lib.stride_tricks.sliding_window_view(np.arange(ROWS + VOCAB - 1), VOCAB)
    result = SimpleNamespace(
        num_cached_tokens=start,
        prompt_token_ids=ids[:-1].tolist(),
        prompt_token_id_logprobs=(np.arange(255) + ids[-256:-1])[:, None],
        outputs=[SimpleNamespace(token_ids=[VOCAB - 1])],
    )
    rows.verify(result, logits)
    result.num_cached_tokens -= 1
    with pytest.raises(RuntimeError, match="cache"):
        rows.verify(result, logits)
    result.num_cached_tokens = start
    with pytest.raises(RuntimeError, match="target scoring"):
        rows.verify(result, logits[::-1])
    result.outputs[0].token_ids = [0]
    with pytest.raises(RuntimeError, match="greedy"):
        rows.verify(result, logits)


@pytest.mark.parametrize("begin,limit", [(0, 249_900), (8192, 0), (249_856, 249_855), (250_035, 250_100)])
def test_rejects_cache_miss_cold_hit_or_overclaim(begin, limit):
    ids = indices()
    with pytest.raises(RuntimeError, match="reuse limit"):
        list(PredictorRows(ids, limit).slices(np.arange(begin, len(ids) - 1), ids[begin:-1]))


def test_rejects_gaps_padding_or_changed_ids():
    ids = indices()
    rows = PredictorRows(ids, 0)
    assert not list(rows.slices(np.arange(8192), ids[:8192]))
    with pytest.raises(RuntimeError, match="Gap"):
        list(rows.slices(np.arange(8193, 16384), ids[8193:16384]))
    with pytest.raises(RuntimeError, match="contiguous"):
        list(rows.slices(np.r_[8192:16383, 0], ids[8192:16384]))
    with pytest.raises(RuntimeError, match="token stream"):
        list(rows.slices(np.arange(8192, 16384), ids[8193:16385]))


def test_reuse_stops_at_divergence_or_first_predictor(tmp_path):
    cold = indices()
    path = tmp_path / "pair.npz"
    followup = cold.copy()
    followup[-1] ^= 1
    np.savez(path, cold=cold, followup=followup, budgets=[512, 512])
    assert load_pair(path)[2] == len(followup) - 257
    followup[240_717] ^= 1
    np.savez(path, cold=cold, followup=followup)
    assert load_pair(path)[2] == 240_717
    longer = np.concatenate((cold, followup[-1024:]))
    np.savez(path, cold=cold, followup=longer)
    assert load_pair(path)[2] == len(cold) - 1


def test_invalid_pair_inputs(tmp_path):
    ids = indices()
    path = tmp_path / "pair.npz"
    invalid = ids.copy()
    invalid[-1] = VOCAB
    no_block = ids.copy()
    no_block[63] ^= 1
    for other in (ids, ids.astype(np.int64), ids[:200_000 + ROWS - 1], ids[:, None], invalid, no_block):
        np.savez(path, cold=ids, followup=other)
        with pytest.raises(ValueError):
            load_pair(path)


class Tensor(np.ndarray):
    """Minimal eager tensor interface; slices alias the reused storage."""

    def float(self):
        return self.astype(np.float32, copy=False)

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


class Handle(AbstractContextManager):
    def __init__(self, hooks, hook):
        self.hooks, self.hook = hooks, hook
        hooks.append(hook)

    def remove(self):
        self.hooks.remove(self.hook)

    def __exit__(self, *exc):
        self.remove()


class Module:
    def __init__(self):
        self.pre, self.post = [], []

    def register_forward_pre_hook(self, hook, **kwargs):
        return Handle(self.pre, hook)

    def register_forward_hook(self, hook, **kwargs):
        return Handle(self.post, hook)


# Independent of the exporter's schedule; loop.py:339-342.
VISITS = [(i, 0) for i in range(6)]
VISITS += [(i, p) for p in range(3) for i in range(6, 18)]
VISITS += [(i, 0) for i in range(18, 24)]


class Loop:
    def __init__(self, fault):
        self.fault = fault
        self.layers = [SimpleNamespace(mlp=SimpleNamespace(experts=Module())) for _ in range(24)]

    def _run_layer(self, i, pass_idx, stack, num_blocks, inputs, bank, query, norm, positions, tau, plan):
        # Emulate route()'s tile metadata, NOT select_experts(). Non-identity
        # source-slot order, multiple tiles per expert and unused launch tiles.
        experts = self.layers[i].mlp.experts
        if experts.pre and self.fault != "missing":
            tokens = len(positions)
            stride = (tokens + 127) // 128
            m = 8 * stride + 3
            tiles = np.full(2 * m + 3, -1, np.int32)
            tiles[:8 * stride] = np.repeat(i + pass_idx + np.arange(8) * 10, stride)
            tiles[m:m + 8 * stride] = 128 * np.arange(1, 8 * stride + 1)
            tiles[2 * m] = 8 * stride
            slots = (positions[:, None] + np.arange(8)) % 8
            dst = (slots * stride * 128 + np.arange(tokens)[:, None]).astype(np.int32)
            dst[positions < 0] = -1
            if self.fault == "padding":
                dst[:, 2] = -1
            routing = (dst.ravel().view(Tensor), None, None, tiles.view(Tensor))
            for hook in experts.pre:
                hook(experts, (inputs[0], routing, None, SimpleNamespace(tile=128, max_ctas=m), True, None))

        # Fused MLP writes to the stack. Neither the incoming count nor
        # the returned mix is the post-residual state on a block boundary.
        after = num_blocks + (i % 6 == 0)
        stack[after, :, 0] = positions
        stack[after, :, 1] = i + 100 * pass_idx + 1
        return after, inputs


class Eager(Module):
    def __init__(self, monkeypatch, cached, fault=None):
        super().__init__()
        self.model = Loop(fault)
        self.cached = cached
        monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(
            SamplingParams=SimpleNamespace, envs=SimpleNamespace(VLLM_MOE_SKIP_PADDING=True),
        ))
        monkeypatch.setitem(sys.modules, "vllm.forward_context", SimpleNamespace(get_forward_context=lambda: self))

    def apply_model(self, fn):
        return [fn(self)]

    def compute_logits(self, hidden):
        return np.broadcast_to(np.arange(VOCAB, dtype=np.float32), (len(hidden), VOCAB)).view(Tensor)

    def generate(self, prompt, params, use_tqdm):
        ids = np.asarray(prompt["prompt_token_ids"])
        # Actual capture spans, but exercise splits on both sides of the
        # scoring window, including the separately projected singleton.
        cuts = [*range(self.cached, len(ids) - 150, 8192), len(ids) - 150, len(ids) - 1, len(ids)]
        for a, b in pairwise(cuts):
            # Dead worker slots contain stale values, never history.
            dead = 2 if self.pre else 0
            positions = np.r_[a:b, [-1] * dead].astype(np.int64).view(Tensor)
            kwargs = {"positions": positions, "input_ids": np.r_[ids[a:b], [-1] * dead].view(Tensor)}
            self.is_padding = positions < 0
            for hook in self.pre:
                hook(self, (), kwargs)
            # Only materialize storage for windows the observer should copy.
            width = 2304 if b > params.prompt_logprob_start else 2
            stack = np.zeros((5, len(positions), width), np.float32).view(Tensor)
            mix = np.zeros((1, len(positions), width), np.float32).view(Tensor)
            for k, (i, p) in enumerate(VISITS):
                if k == 18 and self.model.fault == "pass":
                    p = 2
                if k == 47 and self.model.fault == "short":
                    break
                out = self.model._run_layer(i, p, stack, (i + 5) // 6, mix, None, None, None,
                                            positions, None, None)
                assert out[1] is mix
            stack.fill(np.nan)
            for hook in self.post:
                hook(self, (), kwargs, mix[0])
        return [SimpleNamespace(num_cached_tokens=self.cached, prompt_token_ids=ids,
                                prompt_token_id_logprobs=ids[-255:, None],
                                outputs=[SimpleNamespace(token_ids=[VOCAB - 1])])]

    def assert_detached(self):
        assert not self.pre and not self.post
        assert "_run_layer" not in vars(self.model)
        assert all(not layer.mlp.experts.pre for layer in self.model.layers)


@pytest.mark.parametrize(("length", "cached"), [(202_179, 0), (206_155, 202_176)])
def test_native_fused_stack_and_dispatched_routes(monkeypatch, length, cached):
    from scripts.mini_native_reference import score

    llm = Eager(monkeypatch, cached)
    arrays, info = score(llm, indices(length), cached, visits=True)
    llm.assert_detached()
    assert info["reused_tokens"] == cached
    positions = np.arange(length - 257, length - 1)
    np.testing.assert_array_equal(arrays["predictor_positions"], positions)
    assert list(zip(arrays["owners"], arrays["passes"], strict=True)) == VISITS
    assert arrays["hidden"].shape == (48, 256, 2304)
    assert arrays["routes"].shape == (48, 256, 8)
    for k, (i, p) in enumerate(VISITS):
        np.testing.assert_array_equal(arrays["hidden"][k, :, 0], positions)
        np.testing.assert_array_equal(arrays["hidden"][k, :, 1], i + 100 * p + 1)
        expected = i + p + 10 * ((positions[:, None] + np.arange(8)) % 8)
        np.testing.assert_array_equal(arrays["routes"][k], expected)


def test_normal_native_does_not_observe_the_loop(monkeypatch):
    from scripts.mini_native_reference import score

    llm = Eager(monkeypatch, 202_176, fault="pass")
    arrays, info = score(llm, indices(206_155), llm.cached)
    llm.assert_detached()
    assert set(arrays) == {"logits"}
    assert "visits" not in info


@pytest.mark.parametrize("fault", ["pass", "short", "missing", "padding"])
def test_incomplete_visits_fail_and_detach(monkeypatch, fault):
    from scripts.mini_native_reference import score

    llm = Eager(monkeypatch, 202_176, fault)
    with pytest.raises((RuntimeError, ValueError), match="visit|rout"):
        score(llm, indices(206_155), llm.cached, visits=True)
    llm.assert_detached()


def mock_backend(monkeypatch, capability, name):
    """Simulate the pinned worker's loaded modules, without importing torch or vLLM."""
    from scripts import mini_native_reference as native

    class Experts(SimpleNamespace):
        pass

    class Attention(SimpleNamespace):
        pass

    class LoopModel(SimpleNamespace):
        pass

    class Native(SimpleNamespace):
        pass

    major, _ = capability
    layers = []
    for i in range(24):
        experts = Experts(sm100=major == 10, sm120=major == 12, nvfp4=i < 20, ep_size=1,
                          topk=8, num_experts=128, humming_nvfp4=False, humming=None)
        passes = 3 if 6 <= i < 18 else 1
        kv = SimpleNamespace(dtype="torch.bfloat16")
        caches = [SimpleNamespace(kv_cache=SimpleNamespace(dtype=kv.dtype)) for _ in range(passes - 1)]
        attn = Attention(kv_cache=kv, pass_caches=caches, fp8_kv=False)
        layers.append(SimpleNamespace(mlp=SimpleNamespace(experts=experts), attn=attn,
                                      conv_states=tuple(range(passes))))
    loop = LoopModel(layers=layers, loop_core=range(6, 18), allreduce_workspace=None,
                     config=SimpleNamespace(num_loop_passes=3, loop_share_cache=False))
    # Inkling2MMConfig overrides the generic generation-model head default.
    processor = SimpleNamespace(org_vocab_size=VOCAB, soft_cap=30., head_dtype="torch.float32")
    model = Native(model=loop, logits_processor=processor)
    cuda = SimpleNamespace(get_device_capability=lambda device: capability, get_device_name=lambda device: name)
    platform = SimpleNamespace(is_device_capability_family=lambda code: code // 10 == major)
    modules = {
        "torch": SimpleNamespace(cuda=cuda, bfloat16="torch.bfloat16", float32="torch.float32",
                                 version=SimpleNamespace(cuda="13.0"), __version__="test"),
        "huggingface_hub": SimpleNamespace(snapshot_download=lambda **kwargs: "staged"),
        "vllm": SimpleNamespace(LLM=lambda **kwargs: SimpleNamespace(
            apply_model=lambda fn: [fn(model)], options=kwargs)),
        "vllm.platforms": SimpleNamespace(current_platform=platform),
        "vllm.models.inkling2.nvidia.ops": SimpleNamespace(use_sm100_kernels=lambda: major == 10),
        "vllm.models.inkling2.nvidia.loop": SimpleNamespace(
            Inkling2LoopForConditionalGeneration=Native, Inkling2LoopModel=LoopModel),
        "vllm.models.inkling2.nvidia.moe": SimpleNamespace(Inkling2Experts=Experts),
        "vllm.models.inkling2.nvidia.attention": SimpleNamespace(Inkling2Attention=Attention),
    }
    for key, module in modules.items():
        monkeypatch.setitem(sys.modules, key, module)
    versions = {"vllm": native.VLLM_VERSION}
    if major == 10:
        versions["flashinfer-python"] = "0.7.4"
    monkeypatch.setattr(native, "version", versions.__getitem__)
    monkeypatch.setattr(native, "os", SimpleNamespace(environ={}))
    return model


@pytest.mark.parametrize(("capability", "name"), [
    ((10, 0), "NVIDIA B200"), ((10, 3), "Other SM10x"),
    ((12, 0), "NVIDIA GeForce RTX 5090"), ((12, 0), "NVIDIA RTX PRO 6000 Blackwell"),
    ((12, 1), "Other SM12x"),
])
def test_backend_follows_loaded_implementation(monkeypatch, capability, name):
    from scripts.mini_native_reference import open_engine

    mock_backend(monkeypatch, capability, name)
    engine, info = open_engine(206_155, 202_178)
    assert engine.options["enforce_eager"] and engine.options["tensor_parallel_size"] == 1
    assert engine.options["dtype"] == "bfloat16" and engine.options["max_model_len"] == 206_155
    assert info["gpu"] == name and info["compute_capability"] == ".".join(map(str, capability))
    assert info["arithmetic"]["kv_cache"] == "torch.bfloat16"
    assert info["arithmetic"]["head_dtype"] == "torch.float32"
    assert info["arithmetic"]["activation"] == "nvfp4-four-over-six-mae+mxfp8-ue8m0"
    backend = info["backend"]
    if capability[0] == 10:
        assert info["kind"] == "vllm-native-nvfp4-mxfp8" and info["flashinfer"] == "0.7.4"
        assert backend["nvfp4"] == backend["mxfp8"] == "trtllm-gen"
        assert backend["attention_prefill"] == "tml_fa4"
        assert backend["attention_decode"] == "tcgen05"
        assert backend["residual"] == "inkling2_conv_mix"
    else:
        assert "sm12x-diagnostic" in info["kind"] and "flashinfer" not in info
        assert backend["nvfp4"] == "triton-dot-scaled-e2m1"
        assert backend["mxfp8"] == "triton-dequant-bf16-dot"
        assert backend["attention_prefill"] == backend["attention_decode"] == "triton-rel-attention"
        assert backend["residual"] == "short_conv+attn_res"


@pytest.mark.parametrize("capability", [(9, 0), (11, 0), (8, 9)])
def test_name_cannot_authorize_another_backend(monkeypatch, capability):
    from scripts.mini_native_reference import open_engine

    mock_backend(monkeypatch, capability, "NVIDIA B200")
    with pytest.raises(RuntimeError, match="capability"):
        open_engine(206_155, 202_178)


@pytest.mark.parametrize("fault", ["family", "humming", "format", "cache", "loop", "cap", "vocab", "head"])
def test_reject_mixed_or_unverified_backend(monkeypatch, fault):
    from scripts.mini_native_reference import open_engine

    model = mock_backend(monkeypatch, (12, 0), "NVIDIA RTX PRO 6000 Blackwell")
    layer = model.model.layers[7]
    if fault == "family":
        layer.mlp.experts.sm100 = True
    elif fault == "humming":
        layer.mlp.experts.humming_nvfp4 = True
    elif fault == "format":
        layer.mlp.experts.nvfp4 = False
    elif fault == "cache":
        layer.attn.pass_caches[1].kv_cache.dtype = "torch.float16"
    elif fault == "loop":
        model.model.config.loop_share_cache = True
    elif fault == "cap":
        model.logits_processor.soft_cap = None
    elif fault == "head":
        model.logits_processor.head_dtype = "torch.bfloat16"
    else:
        model.logits_processor.org_vocab_size += 1
    with pytest.raises(RuntimeError, match="expert|cache|loop|vocabulary|head dtype"):
        open_engine(206_155, 202_178)

