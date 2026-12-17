"""Export native Mini teacher-forced logits on one NVIDIA SM10x or SM12x GPU.

    python -I scripts/mini_native_reference.py pair.npz native-output [--visits]

With --visits, also record post-MLP residuals and dispatched expert IDs
for the same 256 predictors at all 48 visits. Compare to eval_mini.py
candidate --visits. The instrumented run is not a timing measurement.

Use the pinned Linux wheel indexed at
https://wheels.vllm.ai/ab18334a4f60da74db7de89fe95594e5ed0cda36/vllm/
The original SM100 capture used Python 3.12 and development headers, Ninja,
CUDA toolkit 13.0, torch 2.14.0+cu130, FlashInfer 0.7.4 and Transformers
5.23.0. FlashInfer fetches SM100 TRT-LLM BMM cubins at first use. SM12x
(e.g. RTX 5090 and RTX PRO 6000 Blackwell) uses different native Triton
experts, attention and residual kernels. These captures are labeled diagnostic,
not interchangeable with the SM100 baseline. No cache precision or history
length is reduced to fit smaller devices.
Stage the public HF snapshot and kernel cache before offline operation.
No project runtime, remote model code, tokenizer rendering or MTP is used.

At this revision vllm/v1/worker/gpu/model_runner.py calls the eager model
with input_ids and absolute positions, then selects hidden rows for sampling.
Observe *before* that selection. Inkling2LoopForConditionalGeneration's
compute_logits applies its own head, vocabulary trim and tanh cap. We also
ask the native teacher scorer for one raw value per prompt prediction to
bound prefix hits and independently check the row shift. Those values are
not the exported matrix. The sampler's single token is never fed back.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path

import numpy as np

MODEL = "thinkingmachines/Inkling-2-Mini"
REVISION = "ed40e7da625f594fc9c4990f5f66be24873c22d7"
VLLM_REVISION = "ab18334a4f60da74db7de89fe95594e5ed0cda36"
VLLM_VERSION = "0.34.0rc1.dev1125+gab18334a4"
VOCAB = 200_058
ROWS = 256
BLOCK = 64
WIDTH = 2304
TOP_K = 8
EXPERTS = 128
# vllm/models/inkling2/nvidia/loop.py:339-342, for the fixed Mini config.
VISITS = ([(i, 0) for i in range(6)]
          + [(i, p) for p in range(3) for i in range(6, 18)]
          + [(i, 0) for i in range(18, 24)])
OWNERS = [i for i, _ in VISITS]


def visit_metadata(length):
    """Shared with the TPU and BF16 exporters. Positions are inputs, not targets."""
    return {
        "owners": np.asarray(OWNERS), "passes": np.asarray([p for _, p in VISITS]),
        "predictor_positions": np.arange(length - ROWS - 1, length - 1),
        "hidden_boundary": np.asarray("post_mlp_residual"),
    }


def read_visits(data, length):
    """Validate each trace independently, including repeated owners and the causal axis."""
    expected = visit_metadata(length)
    keys = set(data)
    if keys.isdisjoint((*expected, "hidden", "routes")):
        return None
    for key, value in expected.items():
        if key not in keys:
            raise ValueError(f"Missing {key} for visit trace")
        actual = data[key]
        if actual.dtype.kind != value.dtype.kind or not np.array_equal(actual, value):
            raise ValueError(f"Misaligned {key} for visit trace")
    hidden = data["hidden"] if "hidden" in keys else None
    if (hidden is None or hidden.shape != (len(VISITS), ROWS, WIDTH) or hidden.dtype.kind != "f"
            or not np.isfinite(hidden).all() or not hidden.any(axis=-1).all()):
        raise ValueError("Invalid or missing hidden states in visit trace")
    routes = data["routes"] if "routes" in keys else None
    if routes is not None and (
        routes.shape != (len(VISITS), ROWS, TOP_K) or routes.dtype.kind not in "iu"
        or routes.min() < 0 or routes.max() >= EXPERTS or not np.diff(np.sort(routes)).all()
    ):
        raise ValueError("Invalid routes in visit trace")
    return hidden, routes


def load_pair(path):
    with np.load(path, allow_pickle=False) as pair:
        cold, followup = pair["cold"], pair["followup"]
    for ids in (cold, followup):
        if ids.ndim != 1 or ids.dtype != np.dtype("<i4"):
            raise ValueError("Expected 1-D int32 cold and followup IDs")
        if not 200_000 + ROWS <= len(ids) <= 1_048_576:
            raise ValueError(f"Expected {200_000 + ROWS:,} to 1,048,576 IDs per history")
        if ids.min() < 0 or ids.max() >= VOCAB:
            raise ValueError("Token outside the unpadded Mini vocabulary")

    # The cold call never consumes its last ID. The followup must recompute
    # at least all of its predictor rows, even when the new suffix is short.
    limit = min(len(cold) - 1, len(followup) - 1 - ROWS)
    different = np.flatnonzero(cold[:limit] != followup[:limit])
    shared = int(different[0]) if different.size else limit
    if shared < BLOCK or np.array_equal(cold, followup):
        raise ValueError("Expected a distinct followup sharing at least one full cache block")
    return cold, followup, shared


class PredictorRows:
    """Map a single sequence's chunked forward calls to absolute causal rows."""

    def __init__(self, ids: np.ndarray, reuse_limit: int):
        self.prompt = ids[:-1]
        self.targets = ids[-ROWS:]
        self.start = len(self.prompt) - ROWS
        self.reuse_limit = min(reuse_limit, self.start)
        self.first = self.end = None

    def slices(self, positions, tokens):
        """Yield matching (hidden, output) slices, splitting off the sample row."""
        begin = int(positions[0])
        end = begin + len(positions)
        if self.first is None:
            if not 0 <= begin <= self.reuse_limit or (self.reuse_limit and not begin):
                raise RuntimeError(f"Unexpected first forward position {begin}, reuse limit {self.reuse_limit}")
            self.first = begin
        elif begin != self.end:
            raise RuntimeError("Gap or repeated positions across prefill chunks")
        if not np.array_equal(positions, np.arange(begin, end)):
            raise RuntimeError("Expected contiguous positions within the prefill chunk")
        if len(tokens) != len(positions) or not np.array_equal(tokens, self.prompt[begin:end]):
            raise RuntimeError("Native token stream differs from the exported IDs")
        self.end = end

        # Match the native scorer's chunk intersections and the sampler's
        # separate one-row projection, including when the window straddles chunks.
        last = len(self.prompt) - 1
        for left, right in ((self.start, last), (last, last + 1)):
            lo, hi = max(begin, left), min(end, right)
            if lo < hi:
                yield slice(lo - begin, hi - begin), slice(lo - self.start, hi - self.start)

    def verify(self, result, logits):
        if self.end != len(self.prompt) or self.first != result.num_cached_tokens:
            raise RuntimeError("Observed prefill span disagrees with vLLM's prefix-cache accounting")
        if not np.array_equal(result.prompt_token_ids, self.prompt):
            raise RuntimeError("vLLM returned a different prompt")
        # raw_logits makes compute_prompt_token_id_logprobs gather directly
        # from compute_logits, not from a log-softmax or a ranked list.
        selected = logits[np.arange(ROWS - 1), self.targets[:-1]]
        if not np.array_equal(result.prompt_token_id_logprobs, selected[:, None]):
            raise RuntimeError("Prompt rows disagree with native causal target scoring")
        sampled, = result.outputs[0].token_ids
        if logits[-1, sampled] != logits[-1].max():
            raise RuntimeError("Last row disagrees with native greedy sampling")


def native_model(model, major):
    """Identify the loaded implementation, not just the CUDA instruction set."""
    import torch
    from vllm.models.inkling2.nvidia.attention import Inkling2Attention
    from vllm.models.inkling2.nvidia.loop import (
        Inkling2LoopForConditionalGeneration,
        Inkling2LoopModel,
    )
    from vllm.models.inkling2.nvidia.moe import Inkling2Experts
    from vllm.models.inkling2.nvidia.ops import use_sm100_kernels
    from vllm.platforms import current_platform

    if not isinstance(model, Inkling2LoopForConditionalGeneration) or not isinstance(model.model, Inkling2LoopModel):
        raise TypeError("Expected the native vLLM NVIDIA loop model")
    loop = model.model
    if (len(loop.layers) != 24 or loop.loop_core != range(6, 18) or loop.config.num_loop_passes != 3
            or loop.config.loop_share_cache or loop.allreduce_workspace is not None):
        raise RuntimeError("Expected the fixed three-pass, single-device Mini loop")
    head = model.logits_processor
    # Inkling2MMConfig (configs.py:219-220) sets an FP32 unembedding
    # output despite BF16 inputs. Widening after the cap cannot restore it.
    if head.org_vocab_size != VOCAB or head.soft_cap != 30.0 or head.head_dtype != torch.float32:
        raise RuntimeError("Unexpected Mini vocabulary, soft cap or head dtype")

    # moe.py:150-162, 204-206, 243-249. Humming is a separate SM12x
    # opt-in that repacks the NVFP4 weights and does not use moe_sm120.bmm.
    family = use_sm100_kernels(), current_platform.is_device_capability_family(120)
    if major not in (10, 12) or family != (major == 10, major == 12):
        raise RuntimeError("CUDA capability and native expert dispatch disagree")
    for i, layer in enumerate(loop.layers):
        e = layer.mlp.experts
        if (not isinstance(e, Inkling2Experts) or (e.sm100, e.sm120) != family
                or e.humming_nvfp4 or e.humming is not None or e.nvfp4 != (i < 20)
                or (e.ep_size, e.num_experts, e.topk) != (1, EXPERTS, TOP_K)):
            raise RuntimeError(f"Unexpected packed Mini expert implementation at owner {i}")
        attn = layer.attn
        passes = 3 if i in loop.loop_core else 1
        if (not isinstance(attn, Inkling2Attention) or attn.fp8_kv
                or len(layer.conv_states) != passes or len(attn.pass_caches) != passes - 1
                or any(c.kv_cache.dtype != torch.bfloat16 for c in (attn, *attn.pass_caches))):
            raise RuntimeError(f"Expected per-pass BF16 Mini cache at owner {i}")

    # attention.py:610-645, ops/attention.py:1233-1271, ops/conv_mix.py:90-125.
    # These are dispatch paths, not a claim that a decode step ran.
    sm100 = family[0]
    backend = {
        "nvfp4": "trtllm-gen" if sm100 else "triton-dot-scaled-e2m1",
        "mxfp8": "trtllm-gen" if sm100 else "triton-dequant-bf16-dot",
        "attention_prefill": "tml_fa4" if sm100 else "triton-rel-attention",
        "attention_decode": "tcgen05" if sm100 else "triton-rel-attention",
        "residual": "inkling2_conv_mix" if sm100 else "short_conv+attn_res",
    }
    return {
        "kind": "vllm-native-nvfp4-mxfp8" if sm100 else "vllm-native-sm12x-diagnostic-nvfp4-mxfp8",
        "architecture": type(model).__name__, "backend": backend,
        "arithmetic": {
            "activation": "nvfp4-four-over-six-mae+mxfp8-ue8m0",
            "routing": "top8-gamma-before-w2-quantization",
            "residual": "bf16-conv-fp32-add-bf16-store",
            "kv_cache": str(torch.bfloat16), "head_dtype": str(head.head_dtype),
        },
    }


def open_engine(max_length, shared):
    # Keep the hook and its CPU destination in the caller. No worker RPC
    # serialization, server, or global torch monkey-patch.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_NO_USAGE_STATS"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    if version("vllm") != VLLM_VERSION:
        raise RuntimeError(f"Use vllm=={VLLM_VERSION} from https://wheels.vllm.ai/{VLLM_REVISION}/vllm/")

    import torch
    from huggingface_hub import snapshot_download
    from vllm import LLM

    gpu = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    if not torch.version.cuda or major not in (10, 12):
        raise RuntimeError("Expected CUDA capability family 10.x or 12.x on device 0")

    source = snapshot_download(
        repo_id=MODEL, revision=REVISION, token=False,
        allow_patterns=["*.json", "model-00001-of-00001.safetensors"],
    )
    llm = LLM(
        model=source, trust_remote_code=False, hf_token=False, load_format="safetensors",
        language_model_only=True, generation_config="vllm", dtype="bfloat16",
        tensor_parallel_size=1, distributed_executor_backend="uni", enforce_eager=True,
        async_scheduling=False, max_num_seqs=1, max_model_len=max_length,
        enable_chunked_prefill=True, max_num_batched_tokens=8192, enable_prefix_caching=True,
        # Default sparse retention keeps the cold tail, not necessarily the
        # earlier branch point. Retain SWA and short-conv tails there too.
        block_size=BLOCK, prefix_cache_retention_interval=shared // BLOCK * BLOCK,
        logprobs_mode="raw_logits",
    )
    implementation, = llm.apply_model(lambda model: native_model(model, major))
    info = {
        **implementation, "model": MODEL, "revision": REVISION,
        "gpu": gpu, "compute_capability": f"{major}.{minor}",
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "vllm": VLLM_VERSION, "vllm_revision": VLLM_REVISION,
    }
    if major == 10:
        info["flashinfer"] = version("flashinfer-python")
    return llm, info


def _dispatched_ids(args, source, tokens):
    """Decode the shared SM10x/SM12x route() layout on this single (EP=1) device.

    moe.py:372-374 re-selects for vLLM's optional capture. Instead observe
    experts(x, routing, quantized, plan, ...) at :410. In ops/moe.py:199-218,
    273-285, 887-895 src2dst maps token slots to rows; the first two planes
    of tiles map rows to expert IDs and exclusive ends, for both router paths.
    """
    _, (src2dst, _, _, tiles), _, plan, *_ = args
    m = plan.max_ctas
    if src2dst.shape != (tokens * TOP_K,) or tiles.shape != (2 * m + 3,):
        raise RuntimeError("Unexpected native routing layout")
    dst = src2dst.reshape(tokens, TOP_K)[source].cpu().numpy()
    layout = tiles.cpu().numpy()
    tile = dst // plan.tile
    if (not 0 < layout[2 * m] <= m or np.any(dst < 0) or np.any(tile >= layout[2 * m])
            or np.any(dst >= layout[m + tile])):
        raise RuntimeError("Missing or padded native route in predictor rows")
    return layout[tile]


class NativeVisits:
    """Observe the eager loop on this model instance only, for one generate call."""

    def __init__(self, rows):
        self.rows = rows
        self.hidden = np.full((len(VISITS), ROWS, WIDTH), np.nan, np.float32)
        self.routes = np.full((len(VISITS), ROWS, TOP_K), -1, np.int32)

    def begin(self, model, args, kwargs):
        from vllm import envs
        from vllm.forward_context import get_forward_context

        positions = kwargs["positions"].cpu().numpy()
        tokens = kwargs["input_ids"].cpu().numpy()
        self.size = len(positions)
        # gpu/model_runner.py:1501-1507, 2199: only when enabled is this
        # mask initialized. Eager TP1 uses no graph/DP padding otherwise.
        if envs.VLLM_MOE_SKIP_PADDING:
            padding = get_forward_context().is_padding.cpu().numpy()
            valid = self.size - np.count_nonzero(padding)
            if not valid or not np.array_equal(padding, np.arange(self.size) >= valid):
                raise RuntimeError("Expected a single live prefix of native rows")
            positions, tokens = positions[:valid], tokens[:valid]
        self.parts = list(self.rows.slices(positions, tokens))
        self.index = 0
        if self.parts:
            # The two logit projections are adjacent rows of a single forward.
            self.source = slice(self.parts[0][0].start, self.parts[-1][0].stop)
            self.dest = slice(self.parts[0][1].start, self.parts[-1][1].stop)

    def install(self, model, hooks):
        from unittest.mock import patch

        loop = model.model
        run_layer = loop._run_layer

        def observe_layer(owner, pass_idx, stack, *args):
            if not self.parts:
                return run_layer(owner, pass_idx, stack, *args)
            if self.index >= len(VISITS) or VISITS[self.index] != (owner, pass_idx):
                raise RuntimeError(f"Unexpected native visit {self.index}: {(owner, pass_idx)}")

            dispatched = []

            def record(_module, inputs):
                dispatched.append(_dispatched_ids(inputs, self.source, self.size))

            with loop.layers[owner].mlp.experts.register_forward_pre_hook(record):
                result = run_layer(owner, pass_idx, stack, *args)
            if len(dispatched) != 1:
                raise RuntimeError(f"Expected one native routing result at visit {self.index}")
            # loop.py:284-316, 352-373: decoder.forward isn't called. The
            # MLP short conv writes stack[NEW count] before the NEXT mix
            # (fused on SM10x, separate ops on SM12x).
            # Copy before stack reuse or a pass restart, including visit 47.
            after, _ = result
            state = stack[after]
            if state.shape != (self.size, WIDTH):
                raise RuntimeError("Unexpected native visit hidden shape")
            self.hidden[self.index, self.dest] = state[self.source].float().cpu().numpy()
            self.routes[self.index, self.dest] = dispatched[0]
            self.index += 1
            return result

        hooks.enter_context(model.register_forward_pre_hook(self.begin, with_kwargs=True))
        hooks.enter_context(patch.object(loop, "_run_layer", observe_layer))

    def finish(self):
        if self.parts and self.index != len(VISITS):
            raise RuntimeError(f"Incomplete native visits: {self.index}")
        return self.parts


def score(llm, ids, reuse_limit, *, visits=False):
    from vllm import SamplingParams

    rows = PredictorRows(ids, reuse_limit)
    logits = np.empty((ROWS, VOCAB), np.float32)

    trace = NativeVisits(rows) if visits else None

    def observe(model, args, kwargs, hidden):
        if trace is None:
            parts = rows.slices(kwargs["positions"].cpu().numpy(), kwargs["input_ids"].cpu().numpy())
        else:
            parts = trace.finish()
        for source, dest in parts:
            scores = model.compute_logits(hidden[source])
            if scores.shape != logits[dest].shape:
                raise RuntimeError(f"Unexpected full-logit shape: {scores.shape}")
            logits[dest] = scores.float().cpu().numpy()

    # There are 255 targets *inside* ids[:-1]; the last row normally
    # predicts the sampled token. Request.get_prefix_cache_hit_limit caps
    # local reuse at prompt_logprob_start, rather than disabling it entirely.
    params = SamplingParams(
        temperature=0, max_tokens=1, detokenize=False, skip_reading_prefix_cache=False,
        prompt_logprob_start=rows.start, prompt_logprob_token_ids=rows.targets[:-1, None],
    )
    with ExitStack() as hooks:
        def install(model):
            if trace is not None:
                trace.install(model, hooks)
            hooks.enter_context(model.register_forward_hook(observe, with_kwargs=True))

        llm.apply_model(install)
        result, = llm.generate({"prompt_token_ids": rows.prompt.tolist()}, params, use_tqdm=False)
    rows.verify(result, logits)
    if not np.isfinite(logits).all():
        raise RuntimeError("Nonfinite native logits")
    info = {
        "turn_tokens": len(ids), "context_tokens": len(ids) - ROWS, "scored_tokens": ROWS,
        "generated_tokens": 1, "discarded_tokens": 1, "reused_tokens": int(result.num_cached_tokens),
        "first_forward_position": rows.first, "predictor_start": rows.start, "predictor_stop": rows.end,
        "ids_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
    }
    arrays = {"logits": logits}
    if trace is not None:
        arrays.update(visit_metadata(len(ids)), hidden=trace.hidden, routes=trace.routes)
        read_visits(arrays, len(ids))
        info["visits"] = len(VISITS)
    return arrays, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    parser.add_argument("out", type=Path, help="New output directory")
    parser.add_argument("--visits", action="store_true",
                        help="Include 48 post-MLP residuals and dispatched expert IDs per predictor")
    args = parser.parse_args()
    cold, followup, shared = load_pair(args.pair)
    args.out.mkdir(parents=True)
    llm, report = open_engine(max(len(cold), len(followup)), shared)
    report["reusable_prefix_limit"] = shared
    report["cache_block_tokens"] = BLOCK
    for name, ids, limit in (("cold", cold, 0), ("followup", followup, shared)):
        arrays, report[name] = score(llm, ids, limit, visits=args.visits)
        np.savez(args.out / f"{name}.npz", ids=ids, **arrays)
        del arrays
    metadata = json.dumps(report, indent=2)
    (args.out / "capture.json").write_text(metadata + "\n", encoding="utf-8")
    print(metadata)


if __name__ == "__main__":
    main()
