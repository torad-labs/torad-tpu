# cython: annotation_typing=False
"""Production Direct-GGUF v3 HTTP Server & Continuous-Batching Scheduler for 4-Chip TPU v5p-8.

Used by both `torad-tpu-serve` (source-free ELF binary) when given a `.gguf` file or HTTPS URL
for `--model` and by `scripts/serve.py`.

Endpoints:
  - `GET  /health`              (liveness, HBM usage, model ID, DSpark status)
  - `GET  /metrics`             (prefill/decode counters, DSpark avg accepted tokens/step)
  - `GET  /v1/models`           (OpenAI model discovery)
  - `POST /v1/chat/completions` (OpenAI JSON + SSE with native `reasoning_content`, `content`,
                                 `tool_calls`, `reasoning_effort`)
  - `POST /v1/messages`         (Anthropic Messages JSON + SSE with `thinking`, `text`, `tool_use`)
"""

import array
import asyncio
import base64
import binascii
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict
try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]
from functools import partial
import hashlib
import hmac
import inspect
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, AsyncIterator, Callable, Mapping, Optional, Sequence, Tuple, Union
import urllib.error
import urllib.request
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
import numpy as np
from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import ClientDisconnect

from models.inkling2_small import __version__ as _TORAD_TPU_VERSION, get_build_sha as _get_torad_tpu_build_sha
from models.inkling2_small.kernels.attention import BLOCKSPEC_PAGE_SIZE
from models.inkling2_small.serving.adaptive_sse_frame_coalescer import AdaptiveSSECoalescerPolicyV3
from models.inkling2_small.serving.agent_loop_circuit_breaker import AgentToolLoopBreakerV3
from models.inkling2_small.serving.anthropic_count_tokens_endpoint import (
    AnthropicCountTokensPlannerV3,
    collapse_multimodal_parts,
)
from models.inkling2_small.serving.anthropic_document_citations_bridge import (
    AnthropicDocumentAndCitationsBridgeV3,
    extract_pdf_parts_compat,
)
from models.inkling2_small.serving.anthropic_message_batches_bridge import AnthropicMessageBatchesAdapterV3
from models.inkling2_small.serving.anthropic_prompt_cache_breakpoints import AnthropicCacheBreakpointPlannerV3
from models.inkling2_small.serving.background_warmer import BackgroundShapeWarmer
from models.inkling2_small.serving.batch_sampling_entropy_governor import parse_request_sampling_params
from models.inkling2_small.serving.canary_shadow_gate import CanaryShadowGateV3
from models.inkling2_small.serving.chat_format import (
    END_SAMPLING,
    ENDOFTEXT,
    Inkling2StreamParser,
    fetch_safe_remote_media_bytes,
    render_inkling2_prompt,
)
from models.inkling2_small.serving.compact_snapshot_and_autopin import AutoSystemPrefixDetectorV3
from models.inkling2_small.serving.compaction_guard import (
    CompactionBudgetExceeded,
    fit_compaction_messages_to_budget,
    is_compaction_request,
    resolve_advertised_context,
)
from models.inkling2_small.serving.context_chunk_dedup import IntraSessionBlockDeduplicatorV3
from models.inkling2_small.serving.conversation_compaction_advisor import ConversationCompactionAdvisorV3
from models.inkling2_small.serving.disagg_kv_handoff import DisaggKVHandoffEndpointV3
from models.inkling2_small.serving.flight_recorder import ServingFlightRecorderV3
from models.inkling2_small.serving.hang_watchdog import SchedulerHangWatchdogV3
from models.inkling2_small.serving.kv_cache_topology_inspector import (
    KVCacheTopologyInspectorV3,
    format_topology_markdown,
)
from models.inkling2_small.serving.logit_bias_and_token_mask_compiler import LogitBiasCompilerV3
from models.inkling2_small.serving.multi_replica_kv_directory import (
    FleetKVPageDirectoryV3,
    ReplicaKVDigestV3,
)
from models.inkling2_small.serving.multi_tenant_quota_ledger import TenantCostLedgerV3
from models.inkling2_small.serving.multi_turn_session_affinity_predictor import (
    AgentThinkTimePredictorV3,
)
from models.inkling2_small.serving.numerical_canary import (
    NumericalCanaryConfig,
    NumericalCanaryV3,
    is_numerical_canary_enabled,
)
from models.inkling2_small.serving.offline_batch_idle_filler import OfflineBatchIdleSpoolerV3
from models.inkling2_small.serving.openai_legacy_completions_fim_bridge import LegacyCompletionsAndFIMBridgeV3
from models.inkling2_small.serving.openai_responses_stateful_bridge import StatefulResponsesBridgeV3
from models.inkling2_small.serving.parallel_fork_beam_planner import (
    CandidateBranchOutcome,
    ParallelSampleForkCoordinatorV3,
)
from models.inkling2_small.serving.prefix_cache import compute_page_hashes
from models.inkling2_small.serving.proactive_compaction_cache import ProactiveCompactionCoordinatorV3
from models.inkling2_small.serving.prometheus_fleet_exporter import (
    StatefulFleetAlertEvaluatorV3,
    render_engine_component_gauges,
)
from models.inkling2_small.serving.prompt_cache_savings_reporter import (
    PromptCacheSavingsLedgerV3,
    compute_prompt_cache_attribution,
)
from models.inkling2_small.serving.protocol_message_canonicalizer import (
    ProtocolMessageCanonicalizerV3,
    UnsupportedModalityError,
)
from models.inkling2_small.serving.qos_aging_admission_queue import StarvationFreeQoSAdmissionQueueV3
from models.inkling2_small.serving.request_admission_token_estimator import (
    PreTokenizationContextGuardV3,
)
from models.inkling2_small.serving.request_deadline_and_timeout_budget import DeadlineBudgetPropagatorV3
from models.inkling2_small.serving.request_idempotency_deduplicator import (
    IdempotencyAcquireResultV3,
    IdempotencySingleflightRegistryV3,
)
from models.inkling2_small.serving.response_format_and_json_healer import (
    ResponseFormatAndJSONCoordinatorV3,
    ResponseFormatValidationError,
)
from models.inkling2_small.serving.scheduler import (
    AsyncLiveTPUv3Scheduler,
    IncrementalTokenizerDecoder,
    _ActiveDecode,
    _PendingRequest,
    _PrefillJob,
    aget_stream_item,
    recommend_global_kv_pages,
    resolve_stop_token_ids,
)
from models.inkling2_small.serving.session_checkpoint_bundle import CrossUpgradeWarmStateBundleV3
from models.inkling2_small.serving.session_parking import TurnAwarePrefixCacheV3
from models.inkling2_small.serving.slo_telemetry import (
    ClientRequestCounterRegistry,
    RollingDeltaWindow,
    RollingSLORecorderV3,
    resolve_client_tag,
)
from models.inkling2_small.serving.spot_preemption_live_evacuator import (
    EvacuableSessionCandidate,
    SpotPreemptionEvacuatorV3,
)
from models.inkling2_small.serving.sse_anthropic_thinking_signature_codec import ThinkingBlockSignatureCodecV3
from models.inkling2_small.serving.sse_responses_event_streamer import ResponsesStreamAssemblerV3
from models.inkling2_small.serving.streaming_backpressure_mux import merge_stream_delta_dicts
from models.inkling2_small.serving.tenant_qos_shaper import TenantQoSShaperV3, classify_qos_tier
from models.inkling2_small.serving.tenant_rate_limit_headers_and_token_bucket import (
    MultiDimensionalRateLimiterV3,
)
from models.inkling2_small.serving.tool_call_schema_healer import DeterministicToolCallHealerV3
from models.inkling2_small.serving.tool_choice_and_parallel_calls_governor import (
    ToolChoiceAndParallelGovernorV3,
    ToolChoiceConstraintError,
)
from models.inkling2_small.serving.turn_continuity import (
    TurnEncodingPlan,
    TurnTranscriptTokenCache,
    _messages_have_encodable_images,
    _render_multimodal_messages_segment,
    _vision_spans_token_weight,
    canonical_message_digest,
    compute_cumulative_transcript_digests,
    render_inkling2_suffix_messages,
)
from models.inkling2_small.serving.utf8_byte_piece_and_surrogate_healer import sanitize_utf8_text_strict
from models.inkling2_small.serving.w3c_traceparent_and_genai_spans import GenAITracePropagatorAndRecorderV3

from models.inkling2_small.serving.cli import KV_MODES as V3_DIRECT_GGUF_KV_MODES
# Thinking Machines' official recommended sampling for Inkling 2 Small (agentic non-greedy default)
V3_DEFAULT_TEMPERATURE: float = 1.0
V3_DEFAULT_TOP_P: float = 1.0
DEFAULT_SSE_HEARTBEAT_S: float = 5.0
DEFAULT_TURN_TOKEN_CACHE_MAX_TOKENS: int = 16_777_216  # 64 MiB ceiling at 4 B/token (array('I'))
_TURN_CACHE_GIL_CHUNK: int = 4_096
_MAX_UINT32_TOKEN: int = 0xFFFFFFFF
_MIN_INT32_TOKEN: int = -2_147_483_648
_MAX_INT32_TOKEN: int = 2_147_483_647

# Zero-bubble off-thread detokenizing scheduler (`AsyncLiveTPUv3Scheduler`) is now the default
# `LiveTPUv3Scheduler`, preserving 100% drop-in API & subclass compatibility (`_emit_token`, etc.).
LiveTPUv3Scheduler = AsyncLiveTPUv3Scheduler


# ---------------------------------------------------------------------------
# Compact Untracked `array('I')` Turn Token Cache (`<= 64 MiB` by default)
# ---------------------------------------------------------------------------
def _to_uint32_token_array(token_ids: Any) -> Tuple[array.array, bool]:
    """Pack token IDs into a fresh `array.array('I')` (`4 B/token`, zero `PyLong` referents).

    Returns `(buf, signed_i32)`. Unsigned token IDs in `[0, 2^32 - 1]` are stored directly via
    `array('I')`; multimodal prompts carrying negative signed-32-bit vision sentinel IDs
    (`[-2^31, -1]`) are packed losslessly as 32-bit two's-complement words in `array('I')` with
    `signed_i32=True`.
    """
    if isinstance(token_ids, array.array) and token_ids.typecode == "I":
        return array.array("I", token_ids), False
    if hasattr(token_ids, "dtype") and hasattr(token_ids, "ndim"):
        if int(token_ids.ndim) != 1:
            raise ValueError(f"token_ids must be 1D, got shape {getattr(token_ids, 'shape', None)}")
        dt_str = str(token_ids.dtype)
        if dt_str == "bool" or getattr(token_ids.dtype, "kind", "") not in ("i", "u"):
            raise ValueError(f"token ID must be a 32-bit integer, got dtype {dt_str}")
        n_arr = len(token_ids)
        if n_arr == 0:
            return array.array("I"), False
        lo = int(token_ids.min())
        hi = int(token_ids.max())
        out_np = array.array("I")
        if lo < 0:
            if lo < _MIN_INT32_TOKEN or hi > _MAX_INT32_TOKEN:
                raise ValueError(
                    f"signed token ID outside int32 range [{_MIN_INT32_TOKEN}, {_MAX_INT32_TOKEN}]: "
                    f"min={lo}, max={hi}"
                )
            i32_c = np.ascontiguousarray(token_ids, dtype=np.int32)
            if out_np.itemsize == 4:
                out_np.frombytes(i32_c.view(np.uint32).tobytes())
            else:
                out_np.extend(i32_c.view(np.uint32).tolist())
            return out_np, True
        if hi > _MAX_UINT32_TOKEN:
            raise ValueError(f"token ID outside uint32 range [0, {_MAX_UINT32_TOKEN}]: max={hi}")
        if (
            out_np.itemsize == 4
            and dt_str in ("int32", "uint32")
            and bool(getattr(getattr(token_ids, "flags", None), "c_contiguous", False))
        ):
            out_np.frombytes(token_ids.tobytes())
            return out_np, False
        u32_c = np.ascontiguousarray(token_ids, dtype=np.uint32)
        if out_np.itemsize == 4:
            out_np.frombytes(u32_c.tobytes())
        else:
            out_np.extend(u32_c.tolist())
        return out_np, False

    seq = token_ids if isinstance(token_ids, (list, tuple)) else list(token_ids)
    n = len(seq)
    out = array.array("I")
    if n == 0:
        return out, False
    try:
        for off in range(0, n, _TURN_CACHE_GIL_CHUNK):
            end = min(n, off + _TURN_CACHE_GIL_CHUNK)
            chunk = seq[off:end] if (off > 0 or end < n) else seq
            if any(type(x) is bool for x in chunk):
                raise ValueError("token ID must be an integer, got bool")
            out.extend(chunk)
            if end < n:
                time.sleep(0)
        return out, False
    except OverflowError:
        # Handle negative signed-32-bit multimodal vision sentinel tokens cleanly.
        out_signed = array.array("I")
        try:
            for off in range(0, n, _TURN_CACHE_GIL_CHUNK):
                end = min(n, off + _TURN_CACHE_GIL_CHUNK)
                chunk = seq[off:end] if (off > 0 or end < n) else seq
                if any(type(x) is bool for x in chunk):
                    raise ValueError("token ID must be an integer, got bool")
                arr_c = np.asarray(chunk, dtype=np.int64)
                lo_c = int(arr_c.min())
                hi_c = int(arr_c.max())
                if lo_c < _MIN_INT32_TOKEN or hi_c > _MAX_INT32_TOKEN:
                    raise ValueError(
                        f"token ID outside 32-bit range: min={lo_c}, max={hi_c}"
                    )
                u32_chunk = np.ascontiguousarray(arr_c, dtype=np.int32).view(np.uint32)
                if out_signed.itemsize == 4:
                    out_signed.frombytes(u32_chunk.tobytes())
                else:
                    out_signed.extend(u32_chunk.tolist())
                if end < n:
                    time.sleep(0)
            return out_signed, True
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError(f"token ID must be a 32-bit integer: {exc}") from exc
    except TypeError as exc:
        raise ValueError(f"token ID must be an integer: {exc}") from exc


def _readonly_i32_view_from_uint32_array(
    buf: array.array, *, signed_i32: bool = False
) -> Optional[np.ndarray]:
    """Return a zero-copy read-only `np.int32` view over `buf` so `compute_page_hashes` never walks `PyLong`s."""
    if buf.itemsize != 4:
        return None
    if len(buf) == 0:
        empty_v = np.empty(0, dtype=np.int32)
        empty_v.flags.writeable = False
        return empty_v
    u32_v = np.frombuffer(buf, dtype=np.uint32)
    if not signed_i32 and int(u32_v.max()) > _MAX_INT32_TOKEN:
        return None
    i32_v = u32_v.view(np.int32)
    i32_v.flags.writeable = False
    return i32_v


def _uint32_token_slice_to_list(
    buf: array.array,
    start: int = 0,
    stop: Optional[int] = None,
    *,
    signed_i32: bool = False,
) -> list[int]:
    """Unpack `buf[start:stop]` into a plain `list[int]`, yielding the GIL across large slices."""
    if signed_i32 and buf.itemsize == 4:
        i32_sub = np.frombuffer(buf, dtype=np.int32)[start:stop]
        m = int(i32_sub.shape[0])
        if m <= _TURN_CACHE_GIL_CHUNK:
            return i32_sub.tolist()
        out_s: list[int] = []
        for off in range(0, m, _TURN_CACHE_GIL_CHUNK):
            end = min(m, off + _TURN_CACHE_GIL_CHUNK)
            out_s.extend(i32_sub[off:end].tolist())
            if end < m:
                time.sleep(0)
        return out_s
    sub = buf if (start == 0 and stop is None) else buf[start:stop]
    n = len(sub)
    if n <= _TURN_CACHE_GIL_CHUNK:
        return sub.tolist()
    out: list[int] = []
    for off in range(0, n, _TURN_CACHE_GIL_CHUNK):
        end = min(n, off + _TURN_CACHE_GIL_CHUNK)
        out.extend(sub[off:end].tolist())
        if end < n:
            time.sleep(0)
    return out


class _UntrackedTurnCacheEntry:
    """LRU entry storing `array.array('I')` (`4 B/token`, zero `PyLong` cyclic-GC referents)."""

    __slots__ = ("tokens", "timestamp", "vision_spans", "weight", "signed_i32")

    def __init__(
        self,
        tokens: array.array,
        timestamp: float,
        vision_spans: Tuple[Tuple[int, int, Any], ...] = (),
        weight: Optional[int] = None,
        *,
        signed_i32: bool = False,
    ) -> None:
        self.tokens = tokens
        self.timestamp = timestamp
        self.vision_spans = vision_spans
        self.signed_i32 = signed_i32
        self.weight = (
            int(weight)
            if weight is not None
            else len(tokens) + _vision_spans_token_weight(vision_spans)
        )

    def __len__(self) -> int:
        return 2

    def __iter__(self):
        yield self.tokens
        yield self.timestamp

    def __getitem__(self, idx: int) -> Any:
        if idx == 0:
            return self.tokens
        if idx == 1:
            return self.timestamp
        raise IndexError(idx)


class _UntrackedTurnTokenCache:
    """Thread-safe bounded LRU turn token cache backed by `array.array('I')` (`4 B/token`).

    Replaces boxed Python `int` sequences in HTTP serving with flat `array('I')` C buffers
    (`gc.is_tracked == False`) capped at `max_total_tokens = 16_777_216` (`64 MiB` ceiling)
    with strict LRU eviction when `total_tokens > max_total_tokens`.
    """

    def __init__(
        self,
        max_entries: int = 512,
        *,
        max_total_tokens: int = DEFAULT_TURN_TOKEN_CACHE_MAX_TOKENS,
        ttl_s: float = 3600.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_entries = max(1, int(max_entries))
        self.max_total_tokens = max(1, int(max_total_tokens))
        self.ttl_s = float(ttl_s)
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: "OrderedDict[bytes, _UntrackedTurnCacheEntry]" = OrderedDict()
        self._total_tokens: int = 0
        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0
        self.spliced_tokens_total: int = 0

    @property
    def total_tokens(self) -> int:
        with self._lock:
            return self._total_tokens

    @property
    def token_bytes(self) -> int:
        with self._lock:
            return sum(len(e.tokens) * e.tokens.itemsize for e in self._entries.values())

    @staticmethod
    def _normalize_key(key: Union[bytes, str]) -> bytes:
        if isinstance(key, bytes):
            return key
        if isinstance(key, str):
            return key.encode("utf-8")
        raise TypeError(f"cache key must be bytes or str, got {type(key).__name__}")

    def _evict_expired_and_over_budget_locked(self, now: float) -> None:
        if self.ttl_s > 0:
            stale = [k for k, entry in self._entries.items() if (now - entry.timestamp) > self.ttl_s]
            for k in stale:
                entry = self._entries.pop(k)
                self._total_tokens -= entry.weight
                self.evictions += 1
        while self._entries and (
            len(self._entries) > self.max_entries or self._total_tokens > self.max_total_tokens
        ):
            _, entry = self._entries.popitem(last=False)
            self._total_tokens -= entry.weight
            self.evictions += 1

    def _record_buf(
        self,
        digest: Union[bytes, str],
        buf: array.array,
        signed_i32: bool,
        *,
        vision_spans: Sequence[Tuple[int, int, Any]] = (),
    ) -> None:
        n_toks = len(buf)
        if n_toks == 0:
            return
        spans_tuple = tuple(vision_spans) if vision_spans else ()
        entry_weight = n_toks + _vision_spans_token_weight(spans_tuple)
        if entry_weight > self.max_total_tokens:
            return
        key = self._normalize_key(digest)
        now = float(self._clock())
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                self._total_tokens -= old.weight
            self._entries[key] = _UntrackedTurnCacheEntry(
                buf, now, spans_tuple, entry_weight, signed_i32=signed_i32
            )
            self._total_tokens += entry_weight
            self._evict_expired_and_over_budget_locked(now)

    def record_prefix_tokens(
        self,
        digest: bytes,
        token_ids: Any,
        *,
        vision_spans: Sequence[Tuple[int, int, Any]] = (),
    ) -> None:
        buf, signed_i32 = _to_uint32_token_array(token_ids)
        self._record_buf(digest, buf, signed_i32, vision_spans=vision_spans)

    def get_prefix_tokens(
        self,
        digest: Union[bytes, str],
        start: int = 0,
        stop: Optional[int] = None,
    ) -> Optional[list[int]]:
        """Look up `digest` (updating LRU recency) and return `tokens[start:stop]` as `list[int]`."""
        key = self._normalize_key(digest)
        now = float(self._clock())
        with self._lock:
            self._evict_expired_and_over_budget_locked(now)
            hit = self._entries.get(key)
            if hit is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key, last=True)
            hit.timestamp = now
            self.hits += 1
            buf = hit.tokens
            signed_i32 = hit.signed_i32
        return _uint32_token_slice_to_list(buf, start, stop, signed_i32=signed_i32)

    def put(self, key: Union[bytes, str], token_ids: Any) -> None:
        self.record_prefix_tokens(self._normalize_key(key), token_ids)

    def get(
        self,
        key: Union[bytes, str],
        start: int = 0,
        stop: Optional[int] = None,
    ) -> Optional[list[int]]:
        return self.get_prefix_tokens(key, start=start, stop=stop)

    def record_completed_turn(
        self,
        messages: Sequence[dict[str, Any]],
        assistant_message: dict[str, Any],
        prompt_tokens: Any,
        generated_tokens_before_eos: Any,
        end_sampling_token_id: int,
        *,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        reasoning_effort: Any = None,
        precomputed_input_digest: Optional[bytes] = None,
        vision_spans: Sequence[Tuple[int, int, Any]] = (),
    ) -> bytes:
        if type(end_sampling_token_id) is bool or not isinstance(end_sampling_token_id, int):
            eos_int = int(end_sampling_token_id)
        else:
            eos_int = end_sampling_token_id
        if eos_int < 0 or eos_int > _MAX_UINT32_TOKEN:
            raise ValueError(
                f"end_sampling_token_id {eos_int} outside uint32 range [0, {_MAX_UINT32_TOKEN}]"
            )
        p_buf: Optional[array.array] = None
        p_signed = False
        has_input = False
        if precomputed_input_digest is not None:
            with self._lock:
                cached_in = self._entries.get(precomputed_input_digest)
            if cached_in is not None and len(cached_in.tokens) == len(prompt_tokens):
                p_buf = cached_in.tokens
                p_signed = cached_in.signed_i32
                has_input = True
        if p_buf is None:
            p_buf, p_signed = _to_uint32_token_array(prompt_tokens)
        if len(generated_tokens_before_eos) > 0:
            g_buf, g_signed = _to_uint32_token_array(generated_tokens_before_eos)
        else:
            g_buf, g_signed = array.array("I"), False
        full_signed = bool(p_signed or g_signed)
        full_buf = array.array("I", p_buf)
        if g_buf:
            full_buf.extend(g_buf)
        full_buf.append(eos_int)

        if precomputed_input_digest is not None:
            if not has_input:
                with self._lock:
                    has_input = precomputed_input_digest in self._entries
            if not has_input and len(p_buf) > 0:
                self._record_buf(
                    precomputed_input_digest, p_buf, p_signed, vision_spans=vision_spans
                )
            a_dig = canonical_message_digest(assistant_message)
            completed_digest = hashlib.blake2b(precomputed_input_digest + a_dig, digest_size=16).digest()
            self._record_buf(completed_digest, full_buf, full_signed, vision_spans=vision_spans)
            return completed_digest

        combined = list(messages) + [assistant_message]
        digests = compute_cumulative_transcript_digests(
            combined, tools=tools, reasoning_effort=reasoning_effort
        )
        if len(digests) >= 2 and messages:
            has_non_sys = any(
                str(m.get("role", "user")) not in ("system", "developer") for m in messages
            )
            if has_non_sys:
                self._record_buf(digests[-2], p_buf, p_signed, vision_spans=vision_spans)
        self._record_buf(digests[-1], full_buf, full_signed, vision_spans=vision_spans)
        return digests[-1]

    def encode_with_continuity(
        self,
        tokenizer: Any,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        reasoning_effort: Any = None,
        vision_encoder: Optional[Any] = None,
    ) -> TurnEncodingPlan:
        def _enc_text(txt: str) -> list[int]:
            if len(txt) >= 16_384:
                time.sleep(0)
            ids = tokenizer.encode(txt, add_special_tokens=False).ids
            out_ids = ids if type(ids) is list else list(ids)
            if len(out_ids) >= _TURN_CACHE_GIL_CHUNK:
                time.sleep(0)
            return out_ids

        if not messages:
            prompt_str = render_inkling2_prompt(messages, tools=tools, reasoning_effort=reasoning_effort)
            toks = _enc_text(prompt_str)
            eff_toks = toks if toks else [0]
            return TurnEncodingPlan(eff_toks, last_message_digest=None, plain_tokens=eff_toks)

        has_venc = vision_encoder is not None
        digests = compute_cumulative_transcript_digests(
            messages, tools=tools, reasoning_effort=reasoning_effort
        )
        time.sleep(0)
        last_digest = digests[-1]
        now = float(self._clock())
        matched_idx = -1
        matched_entry: Optional[_UntrackedTurnCacheEntry] = None

        with self._lock:
            self._evict_expired_and_over_budget_locked(now)
            for idx in range(len(digests) - 1, -1, -1):
                has_non_sys = any(
                    str(m.get("role", "user")) not in ("system", "developer")
                    for m in messages[: idx + 1]
                )
                if not has_non_sys:
                    continue
                hit = self._entries.get(digests[idx])
                if hit is not None:
                    if (
                        not hit.vision_spans
                        and _messages_have_encodable_images(messages[: idx + 1], has_vision_encoder=has_venc)
                    ):
                        continue
                    self._entries.move_to_end(digests[idx], last=True)
                    hit.timestamp = now
                    matched_idx = idx
                    matched_entry = hit
                    self.hits += 1
                    self.spliced_tokens_total += len(hit.tokens)
                    break
            else:
                self.misses += 1

        if matched_entry is not None and matched_idx >= 0:
            prefix_list = _uint32_token_slice_to_list(
                matched_entry.tokens, signed_i32=matched_entry.signed_i32
            )
            prefix_spans = matched_entry.vision_spans
            if matched_idx == len(messages) - 1:
                return TurnEncodingPlan(
                    prefix_list,
                    last_message_digest=last_digest,
                    vision_spans=prefix_spans,
                    matched_messages=matched_idx + 1,
                    token_array=_readonly_i32_view_from_uint32_array(
                        matched_entry.tokens, signed_i32=matched_entry.signed_i32
                    ),
                    plain_tokens=prefix_list,
                )

            suffix_msgs = messages[matched_idx + 1 :]
            if _messages_have_encodable_images(suffix_msgs, has_vision_encoder=has_venc):
                suffix_ids, raw_suffix_spans = _render_multimodal_messages_segment(
                    messages,
                    matched_idx + 1,
                    tools=tools,
                    reasoning_effort=reasoning_effort,
                    encode_text_fn=_enc_text,
                    vision_encoder=vision_encoder,
                )
                off = len(prefix_list)
                shifted_spans = tuple((s + off, e + off, emb) for s, e, emb in raw_suffix_spans)
            else:
                suffix_str = render_inkling2_suffix_messages(
                    messages, matched_idx + 1, reasoning_effort=reasoning_effort
                )
                suffix_ids = _enc_text(suffix_str) if suffix_str else []
                shifted_spans = ()

            full_ids = prefix_list + suffix_ids
            full_spans = prefix_spans + shifted_spans
            spliced_view: Optional[np.ndarray] = None
            if full_ids:
                s_buf, s_signed = _to_uint32_token_array(full_ids)
                self._record_buf(last_digest, s_buf, s_signed, vision_spans=full_spans)
                spliced_view = _readonly_i32_view_from_uint32_array(s_buf, signed_i32=s_signed)
            eff_full = full_ids if full_ids else [0]
            return TurnEncodingPlan(
                eff_full,
                last_message_digest=last_digest,
                vision_spans=full_spans,
                matched_messages=matched_idx + 1,
                token_array=spliced_view,
                plain_tokens=eff_full,
            )

        if _messages_have_encodable_images(messages, has_vision_encoder=has_venc):
            full_ids, full_spans = _render_multimodal_messages_segment(
                messages,
                0,
                tools=tools,
                reasoning_effort=reasoning_effort,
                encode_text_fn=_enc_text,
                vision_encoder=vision_encoder,
            )
        else:
            prompt_str = render_inkling2_prompt(messages, tools=tools, reasoning_effort=reasoning_effort)
            full_ids = _enc_text(prompt_str)
            full_spans = ()

        cold_view: Optional[np.ndarray] = None
        if full_ids:
            c_buf, c_signed = _to_uint32_token_array(full_ids)
            if len(c_buf) >= _TURN_CACHE_GIL_CHUNK:
                time.sleep(0)
            cold_view = _readonly_i32_view_from_uint32_array(c_buf, signed_i32=c_signed)
            if any(str(m.get("role", "user")) not in ("system", "developer") for m in messages):
                self._record_buf(last_digest, c_buf, c_signed, vision_spans=full_spans)
            if len(c_buf) >= _TURN_CACHE_GIL_CHUNK:
                time.sleep(0)
        eff_cold = full_ids if full_ids else [0]
        return TurnEncodingPlan(
            eff_cold,
            last_message_digest=last_digest,
            vision_spans=full_spans,
            matched_messages=0,
            token_array=cold_view,
            plain_tokens=eff_cold,
        )

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "total_tokens": self._total_tokens,
                "max_total_tokens": self.max_total_tokens,
                "token_bytes": sum(len(e.tokens) * e.tokens.itemsize for e in self._entries.values()),
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
                "spliced_tokens_total": self.spliced_tokens_total,
            }


# ---------------------------------------------------------------------------
# Multimodal Normalization & Anthropic <-> Inkling 2 Message Conversion
# ---------------------------------------------------------------------------
_MAX_REMOTE_IMAGE_BYTES: int = 20 * 1024 * 1024


def _decode_data_uri_payload(uri: str) -> Tuple[str, bytes]:
    comma = uri.find(",")
    if comma < 0:
        raise ValueError("Malformed data URI: missing comma delimiter")
    header = uri[5:comma]
    payload = uri[comma + 1 :]
    parts = [p.strip() for p in header.split(";") if p.strip()]
    media_type = parts[0].lower() if parts and "/" in parts[0] else "application/octet-stream"
    is_b64 = any(p.lower() == "base64" for p in parts)
    if is_b64:
        from models.inkling2_small.serving.turn_continuity import decode_strict_base64

        try:
            raw = decode_strict_base64(payload)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"Invalid base64 in data URI: {exc}") from exc
    else:
        raw = urllib.request.unquote_to_bytes(payload)
    return media_type, raw


def _normalize_single_media_part(
    part: dict[str, Any],
    *,
    vision_encoder: Optional[Any],
    non_text_placeholder: str = "[{kind} omitted: TPU vision encoder not loaded yet]",
) -> list[dict[str, Any]]:
    ptype = str(part.get("type", "text"))
    if ptype in ("text", "input_text", "output_text"):
        return [{"type": "text", "text": str(part.get("text", ""))}]
    if ptype == "encoded_image":
        raise ValueError("encoded_image is an internal representation and is not accepted in HTTP requests")
    if ptype == "image_bytes":
        raw_b = part.get("bytes")
        if not isinstance(raw_b, (bytes, bytearray, memoryview)):
            raise ValueError("image_bytes block requires bytes")
        b_val = bytes(raw_b)
        if vision_encoder is None:
            return []
        sha = part.get("sha256") or hashlib.sha256(b_val).hexdigest()
        return [{"type": "image_bytes", "bytes": b_val, "media_type": str(part.get("media_type") or "image/png"), "sha256": sha}]

    if ptype in ("image", "input_image", "image_url"):
        if vision_encoder is None:
            return [{"type": "text", "text": non_text_placeholder.format(kind=ptype)}]
        # Extract URL or source
        url_val: Optional[str] = None
        img_u = part.get("image_url")
        if isinstance(img_u, dict) and isinstance(img_u.get("url"), str):
            url_val = img_u["url"].strip()
        elif isinstance(img_u, str):
            url_val = img_u.strip()
        elif isinstance(part.get("url"), str):
            url_val = part["url"].strip()

        if url_val is not None:
            url_low = url_val.lower()
            if url_low.startswith("data:"):
                mtype, raw = _decode_data_uri_payload(url_val)
                return [{"type": "image_bytes", "bytes": raw, "media_type": mtype, "sha256": hashlib.sha256(raw).hexdigest()}]
            if url_low.startswith(("http://", "https://")):
                mtype, raw = fetch_safe_remote_media_bytes(
                    url_val, timeout_s=10.0, max_bytes=_MAX_REMOTE_IMAGE_BYTES
                )
                return [{"type": "image_bytes", "bytes": raw, "media_type": mtype, "sha256": hashlib.sha256(raw).hexdigest()}]
            raise ValueError(f"Unsupported {ptype} URL scheme")

        src = part.get("source")
        if isinstance(src, dict):
            stype = src.get("type")
            if stype == "base64":
                b64_d = src.get("data")
                if not isinstance(b64_d, str) or not b64_d.strip():
                    raise ValueError("image.source.data must be a non-empty base64 string")
                from models.inkling2_small.serving.turn_continuity import decode_strict_base64

                try:
                    raw = decode_strict_base64(b64_d)
                except (binascii.Error, ValueError) as exc:
                    raise ValueError(f"Invalid base64 image data: {exc}") from exc
                mtype = str(src.get("media_type") or "image/png").lower()
                return [{"type": "image_bytes", "bytes": raw, "media_type": mtype, "sha256": hashlib.sha256(raw).hexdigest()}]
            if stype == "url" and isinstance(src.get("url"), str):
                u_s = src["url"].strip()
                u_s_low = u_s.lower()
                if u_s_low.startswith("data:"):
                    mtype, raw = _decode_data_uri_payload(u_s)
                    return [{"type": "image_bytes", "bytes": raw, "media_type": mtype, "sha256": hashlib.sha256(raw).hexdigest()}]
                if u_s_low.startswith(("http://", "https://")):
                    mtype, raw = fetch_safe_remote_media_bytes(
                        u_s, timeout_s=10.0, max_bytes=_MAX_REMOTE_IMAGE_BYTES
                    )
                    return [{"type": "image_bytes", "bytes": raw, "media_type": mtype, "sha256": hashlib.sha256(raw).hexdigest()}]
                raise ValueError(f"Unsupported {ptype} source URL scheme")
        if isinstance(part.get("data"), str) and part["data"].strip():
            from models.inkling2_small.serving.turn_continuity import decode_strict_base64

            raw = decode_strict_base64(part["data"])
            return [{"type": "image_bytes", "bytes": raw, "media_type": "image/png", "sha256": hashlib.sha256(raw).hexdigest()}]
        raise ValueError(f"Malformed {ptype} content block")

    if ptype in ("file", "input_file", "document"):
        f_obj = part.get("file") if isinstance(part.get("file"), dict) else part
        filename = str(f_obj.get("filename") or part.get("title") or "").strip()
        fdata = f_obj.get("file_data")
        if fdata is None and isinstance(part.get("source"), dict):
            src_d = part["source"]
            if src_d.get("type") == "base64" and isinstance(src_d.get("data"), str):
                m_hint = str(src_d.get("media_type") or "application/pdf")
                fdata = f"data:{m_hint};base64,{src_d['data']}"
            elif src_d.get("type") == "text" and isinstance(src_d.get("data"), str):
                return [{"type": "text", "text": src_d["data"]}]
        if not isinstance(fdata, str) or not fdata.strip():
            if vision_encoder is None:
                return []
            raise ValueError(f"{ptype} block requires file_data")
        s_fd = fdata.strip()
        if s_fd.startswith("data:"):
            mtype, raw = _decode_data_uri_payload(s_fd)
        else:
            try:
                raw = base64.b64decode(s_fd, validate=True)
                mtype = "application/pdf" if raw.startswith(b"%PDF-") else "text/plain"
            except (binascii.Error, ValueError):
                raw = s_fd.encode("utf-8")
                mtype = "text/plain"
        if mtype == "application/pdf" or filename.lower().endswith(".pdf") or raw.startswith(b"%PDF-"):
            pdf_parts = extract_pdf_parts_compat(raw)
            if vision_encoder is None:
                return [p for p in pdf_parts if p.get("type") == "text"]
            return pdf_parts
        return [{"type": "text", "text": raw.decode("utf-8", errors="replace")}]

    return []


_collapse_or_keep_parts = collapse_multimodal_parts


def _expand_multimodal_messages(
    messages: list[dict[str, Any]],
    *,
    vision_encoder: Optional[Any],
) -> list[dict[str, Any]]:
    if not any(isinstance(m.get("content"), list) for m in messages):
        return messages
    out: list[dict[str, Any]] = []
    for m in messages:
        c = m.get("content")
        if not isinstance(c, list):
            out.append(m)
            continue
        expanded: list[dict[str, Any]] = []
        for item in c:
            if isinstance(item, str):
                expanded.append({"type": "text", "text": item})
            elif isinstance(item, dict):
                expanded.extend(_normalize_single_media_part(item, vision_encoder=vision_encoder))
        out.append({**m, "content": _collapse_or_keep_parts(expanded)})
    return out


def _anthropic_to_openai_messages(
    body: dict[str, Any],
    *,
    vision_encoder: Optional[Any] = None,
) -> Tuple[list[dict[str, Any]], Optional[list[dict[str, Any]]], Optional[str]]:
    """Convert an Anthropic `/v1/messages` request body into OpenAI-style messages, tools & effort."""
    out_msgs: list[dict[str, Any]] = []
    sys_raw = body.get("system")
    if isinstance(sys_raw, str) and sys_raw:
        out_msgs.append({"role": "system", "content": sys_raw})
    elif isinstance(sys_raw, list):
        parts = [str(b.get("text", "")) for b in sys_raw if isinstance(b, dict) and b.get("type") == "text"]
        if parts:
            out_msgs.append({"role": "system", "content": "\n".join(parts)})
    elif sys_raw is not None and not isinstance(sys_raw, str):
        raise ValueError("system must be a string or list of content blocks")

    for m in body.get("messages") or []:
        role = str(m.get("role", "user"))
        content = m.get("content")
        if isinstance(content, str):
            out_msgs.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            out_msgs.append({"role": role, "content": ""})
            continue

        user_or_asst_parts: list[dict[str, Any]] = []
        reasoning_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []
        for blk in content:
            if not isinstance(blk, dict):
                continue
            btype = blk.get("type")
            if btype == "encoded_image":
                raise ValueError("encoded_image is an internal representation and is not accepted in HTTP requests")
            if btype == "text":
                user_or_asst_parts.append({"type": "text", "text": str(blk.get("text", ""))})
            elif role == "user" and btype in ("image", "image_bytes", "encoded_image", "document"):
                user_or_asst_parts.extend(
                    _normalize_single_media_part(blk, vision_encoder=vision_encoder)
                )
            elif btype == "thinking":
                reasoning_parts.append(str(blk.get("thinking", "")))
            elif btype == "tool_use":
                tool_calls.append(
                    {
                        "id": str(blk.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                        "type": "function",
                        "function": {
                            "name": str(blk.get("name", "")),
                            "arguments": json.dumps(blk.get("input", {}), ensure_ascii=False),
                        },
                    }
                )
            elif btype == "tool_result":
                res_c = blk.get("content", "")
                if isinstance(res_c, list):
                    tr_parts: list[dict[str, Any]] = []
                    for x in res_c:
                        if not isinstance(x, dict):
                            continue
                        xt = x.get("type")
                        if xt == "text":
                            tr_parts.append({"type": "text", "text": str(x.get("text", ""))})
                        elif xt in ("image", "image_bytes", "encoded_image", "document"):
                            tr_parts.extend(
                                _normalize_single_media_part(x, vision_encoder=vision_encoder)
                            )
                    norm_tr_content: Any = _collapse_or_keep_parts(tr_parts)
                else:
                    norm_tr_content = str(res_c)
                tool_results.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(blk.get("tool_use_id", "")),
                        "content": norm_tr_content,
                    }
                )
        if tool_results and role == "user":
            out_msgs.extend(tool_results)
            if user_or_asst_parts:
                out_msgs.append({"role": "user", "content": _collapse_or_keep_parts(user_or_asst_parts)})
        else:
            msg_d: dict[str, Any] = {"role": role, "content": _collapse_or_keep_parts(user_or_asst_parts)}
            if reasoning_parts:
                msg_d["reasoning_content"] = "\n".join(reasoning_parts)
            if tool_calls:
                msg_d["tool_calls"] = tool_calls
            out_msgs.append(msg_d)

    tools_out: Optional[list[dict[str, Any]]] = None
    raw_tools = body.get("tools")
    if isinstance(raw_tools, list) and raw_tools:
        tools_out = []
        for t in raw_tools:
            if not isinstance(t, dict):
                continue
            tools_out.append(
                {
                    "type": "function",
                    "function": {
                        "name": str(t.get("name", "")),
                        "description": str(t.get("description", "")),
                        "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                    },
                }
            )

    from models.inkling2_small.serving.chat_format import (
        coerce_effort_value,
        extract_current_turn_output_config_effort,
        resolve_thinking_effort_from_obj,
    )

    def _msg_or_body_output_config_effort(container: Any) -> Any:
        if not isinstance(container, Mapping):
            return None
        oc = container.get("output_config")
        if oc is None:
            return None
        if not isinstance(oc, Mapping):
            raise ValueError("output_config must be an object")
        return coerce_effort_value(oc.get("effort"))

    thinking = body.get("thinking")
    effort: Any = resolve_thinking_effort_from_obj(thinking) if isinstance(thinking, Mapping) else None

    msg_effort = extract_current_turn_output_config_effort(body.get("messages"))
    top_oc_effort = _msg_or_body_output_config_effort(body)

    if msg_effort is not None:
        effort = msg_effort
    elif body.get("reasoning_effort") is not None:
        effort = coerce_effort_value(body["reasoning_effort"])
    elif top_oc_effort is not None and effort != "none":
        effort = top_oc_effort

    return out_msgs, tools_out, effort


async def _wait_client_disconnect(receive: Callable[[], Any]) -> None:
    """Return once the ASGI server reports that the client went away."""
    while (await receive()).get("type") != "http.disconnect":
        pass


_CLIENT_GONE = object()


async def _run_until_client_disconnect(work: Any, request: Any) -> Any:
    """Await `work`, or cancel it and return `_CLIENT_GONE` if the client disconnects first.

    Only for responses that are sent whole at the end: a streaming response owns
    `receive` once it starts and watches for the disconnect itself.
    """
    receive = getattr(request, "receive", None)
    if not callable(receive):
        return await work
    work_task = asyncio.ensure_future(work)
    gone_task = asyncio.ensure_future(_wait_client_disconnect(receive))
    try:
        done, _ = await asyncio.wait({work_task, gone_task}, return_when=asyncio.FIRST_COMPLETED)
        if work_task in done:
            return work_task.result()
        return _CLIENT_GONE
    finally:
        for task in (work_task, gone_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(work_task, gone_task, return_exceptions=True)


def _check_api_key(request: Request, expected_api_key: Optional[str]) -> Optional[JSONResponse]:
    if not expected_api_key:
        return None
    presented: Optional[str] = None
    auth_hdr = request.headers.get("authorization")
    if auth_hdr:
        parts = auth_hdr.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            presented = parts[1].strip()
    if presented is None:
        x_key = request.headers.get("x-api-key")
        if x_key:
            presented = x_key.strip()
    if presented is None or not hmac.compare_digest(
        presented.encode("utf-8", errors="surrogatepass"),
        expected_api_key.encode("utf-8", errors="surrogatepass"),
    ):
        return JSONResponse(
            status_code=401,
            content={"error": {"type": "authentication_error", "message": "Invalid or missing API key."}},
        )
    return None


def _check_admin_key(request: Request, admin_api_key: Optional[str]) -> Optional[JSONResponse]:
    if not admin_api_key:
        return JSONResponse(
            status_code=403,
            content={"error": {"type": "permission_error", "message": "Internal admin access is disabled."}},
        )
    return _check_api_key(request, admin_api_key)


def _invalid_request(message: str, *, anthropic: bool = False) -> JSONResponse:
    error = {"type": "invalid_request_error", "message": message}
    return JSONResponse(
        status_code=400,
        content={"type": "error", "error": error} if anthropic else {"error": error},
    )

_REQUEST_LOG = logging.getLogger("torad_tpu.requests")


def _request_log_enabled() -> bool:
    return os.environ.get("TORAD_TPU_REQUEST_LOG", "1").strip().lower() not in ("0", "false", "off", "no")


def _log_request(call: "_GenerationCall") -> None:
    usage = getattr(call.span, "usage", None) if call.span is not None else None
    if not isinstance(usage, dict) or not usage:
        e2e_fallback = round(call.elapsed_ms(), 3)
        usage = {
            "prompt_tokens": int(getattr(call, "prompt_tokens", 0) or 0),
            "cached_tokens": int(getattr(call, "cached_tokens", 0) or 0),
            "completion_tokens": int(getattr(call, "decoded_tokens", 0) or 0),
            "ttft_ms": e2e_fallback,
            "decode_ms": 0.0,
            "e2e_ms": e2e_fallback,
            "finish_reason": None,
        }
    request_id = (
        getattr(call.span, "request_id", "")
        if call.span is not None and getattr(call.span, "request_id", "")
        else getattr(call, "request_id", "")
    )
    p_toks = int(usage.get("prompt_tokens", 0) or 0)
    c_toks = int(usage.get("cached_tokens", 0) or 0)
    comp_toks = int(usage.get("completion_tokens", 0) or 0)
    ttft_ms = float(usage.get("ttft_ms", 0.0) or 0.0)
    decode_ms = float(usage.get("decode_ms", 0.0) or 0.0)
    e2e_ms = float(usage.get("e2e_ms", 0.0) or 0.0)
    finish_reason = usage.get("finish_reason")
    payload = {
        "request_id": request_id,
        "tenant_id": call.tenant_id,
        "qos_tier": call.qos_tier,
        "prompt_tokens": p_toks,
        "cached_tokens": c_toks,
        "completion_tokens": comp_toks,
        "ttft_ms": ttft_ms,
        "decode_ms": decode_ms,
        "e2e_ms": e2e_ms,
        "finish_reason": finish_reason,
        "error": call._error_code,
    }
    acct = getattr(call, "accounting", None)
    if not isinstance(acct, dict):
        acct = {}
    has_sched_timing = any(
        k in acct for k in ("queued_ms", "prefilling_ms", "decoding_ms", "paused_ms", "parked_ms")
    )
    if has_sched_timing:
        queued_ms = round(float(acct.get("queued_ms", 0.0) or 0.0), 3)
        prefilling_ms = round(float(acct.get("prefilling_ms", 0.0) or 0.0), 3)
        decoding_ms = round(float(acct.get("decoding_ms", 0.0) or 0.0), 3)
        paused_ms = round(float(acct.get("paused_ms", 0.0) or 0.0), 3)
        parked_ms = round(float(acct.get("parked_ms", 0.0) or 0.0), 3)
    else:
        queued_ms = 0.0
        prefilling_ms = round(ttft_ms, 3)
        decoding_ms = round(decode_ms, 3)
        paused_ms = 0.0
        parked_ms = 0.0
    dev_pf = int(getattr(call, "device_prefilled_tokens", 0) or 0)
    dec_toks = int(getattr(call, "decoded_tokens", comp_toks) or 0)
    resumed = bool(acct.get("resumed", c_toks > 0))
    adaptive_verify = bool(acct.get("adaptive_verify", False))
    padded_batch_size = int(acct.get("padded_batch_size", 0) or 0)
    req_line = {
        "request_id": request_id,
        "client": getattr(call, "client", call.tenant_id),
        "tenant_id": call.tenant_id,
        "qos_tier": call.qos_tier,
        "prompt_tokens": p_toks,
        "cached_tokens": c_toks,
        "device_prefilled_tokens": dev_pf,
        "decoded_tokens": dec_toks,
        "queued_ms": queued_ms,
        "prefilling_ms": prefilling_ms,
        "decoding_ms": decoding_ms,
        "paused_ms": paused_ms,
        "parked_ms": parked_ms,
        "ttft_ms": round(ttft_ms, 3),
        "e2e_ms": round(e2e_ms, 3),
        "resumed": resumed,
        "adaptive_verify": adaptive_verify,
        "padded_batch_size": padded_batch_size,
        "finish_reason": finish_reason,
        "error_code": call._error_code,
    }
    try:
        _REQUEST_LOG.info(json.dumps(payload, separators=(",", ":"), default=str))
    except Exception:
        pass
    try:
        print(
            f"[torad-tpu-req] {json.dumps(req_line, separators=(',', ':'), default=str)}",
            file=sys.stderr,
            flush=True,
        )
    except Exception:
        pass


_DEFAULT_MAX_BODY_BYTES = 32 * 1024 * 1024


def _max_body_bytes() -> int:
    try:
        return max(1, int(os.environ.get("TORAD_TPU_MAX_BODY_BYTES", str(_DEFAULT_MAX_BODY_BYTES))))
    except ValueError:
        return _DEFAULT_MAX_BODY_BYTES


def _request_body_too_large(size: int, limit: int, *, anthropic: bool) -> JSONResponse:
    error = {
        "type": "invalid_request_error",
        "message": f"Request body too large: {size} bytes exceeds the {limit} byte limit.",
    }
    return JSONResponse(
        status_code=413,
        content={"type": "error", "error": error} if anthropic else {"error": error},
    )


def _retry_error_status(status: int) -> bool:
    return status in (503, 504)


def _is_overloaded_error(*, http_status: Optional[int] = None, code: str = "") -> bool:
    if http_status in (429, 503, 504):
        return True
    code_l = code.lower()
    return any(k in code_l for k in ("kv", "overload", "deadline", "budget", "capacity"))


def _exception_is_overloaded(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    text = f"{type(exc).__name__} {exc}".lower()
    return any(k in text for k in ("kv", "overload", "deadline", "budget", "capacity", "timeout"))


def _finalize_stream_tool_calls(
    tool_calls: Sequence[dict[str, Any]],
    tools: Any,
    finish_reason: Optional[str],
    healer: Any,
) -> Tuple[list, list[int]]:
    """Validate/heal tool calls at stream end.

    Returns ``(calls, bad_indices)``. Truncated finishes ("length") keep their
    partial arguments and are never flagged bad; on a complete finish,
    arguments that are neither valid JSON nor healable are reported in
    ``bad`` so the caller can fail loudly instead of committing them.
    """
    if not tool_calls:
        return [], []
    if finish_reason == "length":
        return list(tool_calls), []
    if tools and healer is not None:
        healed, audits = healer.validate_and_heal_batch(tool_calls, tools)
        bad = [i for i, a in enumerate(audits) if getattr(a, "status", None) == "invalid_json"]
        return list(healed), bad
    healed = []
    bad = []
    for i, tc in enumerate(tool_calls):
        fn = tc.get("function") if isinstance(tc, dict) else None
        args = fn.get("arguments") if isinstance(fn, dict) else None
        if isinstance(args, str) and args.strip():
            try:
                json.loads(args)
            except ValueError:
                bad.append(i)
        healed.append(tc)
    return healed, bad


class _GenerationStream(StreamingResponse):
    """Own request resources even if ASGI fails while sending response start/frames."""

    def __init__(self, iterator: AsyncIterator[bytes], call: Any) -> None:
        sse_headers = {
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            **call.response_headers,
        }
        StreamingResponse.__init__(self, iterator, media_type="text/event-stream", headers=sse_headers)
        self.call = call

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await StreamingResponse.__call__(self, scope, receive, send)
        finally:
            try:
                await self.body_iterator.aclose()
            finally:
                self.call.close()


class _InferenceMiddleware:
    _OPERATIONS = {
        "/v1/chat/completions": "chat",
        "/v1/completions": "text_completion",
        "/v1/responses": "responses",
        "/v1/messages": "chat",
    }

    def __init__(self, app: Any, *, recorder: GenAITracePropagatorAndRecorderV3, model: str) -> None:
        self.app = app
        self.recorder = recorder
        self.model = model

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        path = scope.get("path", "").rstrip("/")
        root_path = scope.get("root_path", "").rstrip("/")
        if root_path and path.startswith(root_path + "/"):
            path = path[len(root_path):]
        operation = self._OPERATIONS.get(path)
        if scope["type"] != "http" or scope["method"] != "POST" or operation is None:
            await self.app(scope, receive, send)
            return
        trace, handle = self.recorder.start_span(
            Headers(scope=scope), operation_name=operation, model=self.model, endpoint=path,
        )
        state = scope.setdefault("state", {})
        status = 500
        error: Optional[str] = None

        async def traced_send(message: Any) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                prop = self.recorder.format_propagation_headers(trace)
                hdrs = MutableHeaders(scope=message)
                hdrs["traceparent"] = prop["traceparent"]
                hdrs["x-trace-id"] = prop["x-trace-id"]
                await send(message)
                status = message["status"]
            else:
                await send(message)

        try:
            await self.app(scope, receive, traced_send)
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            slo = state.get("inference_span")
            usage = slo.trace_usage if slo is not None else {}
            self.recorder.finish_span(
                handle, http_status=status, error_type=error or state.get("inference_error"), **usage,
            )


def _sse_event(event_name: str, data: dict[str, Any]) -> bytes:
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")


# ---------------------------------------------------------------------------
# FastAPI App (OpenAI + Anthropic + Health/Metrics)
# ---------------------------------------------------------------------------


class _RetryAfterMiddleware:
    """Stamp ``Retry-After: 1`` on 503/504 responses so clients back off briefly."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_retry_after(message: Any) -> None:
            if message.get("type") == "http.response.start" and message.get("status") in (503, 504):
                hdrs = MutableHeaders(raw=message["headers"])
                if "retry-after" not in hdrs:
                    hdrs["retry-after"] = "1"
            await send(message)

        await self.app(scope, receive, send_with_retry_after)


_GCP_PREEMPTED_URL: str = "http://metadata.google.internal/computeMetadata/v1/instance/preempted"
_GCP_MAINTENANCE_URL: str = "http://metadata.google.internal/computeMetadata/v1/instance/maintenance-event"


class _ActivityTracker:
    """Thread-safe in-flight request counter & idle clock for scale-to-zero telemetry."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._inflight: int = 0
        self._total_requests: int = 0
        self._last_activity: float = float(clock())

    def enter(self) -> None:
        with self._lock:
            self._inflight += 1
            self._total_requests += 1
            self._last_activity = float(self._clock())

    @property
    def total_requests(self) -> int:
        with self._lock:
            return self._total_requests

    def exit(self) -> None:
        with self._lock:
            self._inflight = max(0, self._inflight - 1)
            self._last_activity = float(self._clock())

    def record_completed_without_enter(self) -> None:
        with self._lock:
            self._total_requests += 1
            self._last_activity = float(self._clock())

    def snapshot(self, *, scheduler_busy: bool = False) -> Tuple[int, float]:
        with self._lock:
            inflight = self._inflight
            if inflight > 0 or scheduler_busy:
                return inflight, 0.0
            idle = max(0.0, float(self._clock()) - self._last_activity)
            return 0, round(idle, 2)


class _SLOSpan:
    """Per-request wall-clock TTFT/TPOT/max-ITL tracker feeding SLO, QoS & FlightRecorder."""

    def __init__(
        self,
        tid: str,
        recorder: RollingSLORecorderV3,
        clock: Callable[[], float],
        *,
        flight_recorder: Optional[ServingFlightRecorderV3] = None,
        qos_shaper: Optional[TenantQoSShaperV3] = None,
        quota_ledger: Optional[TenantCostLedgerV3] = None,
        prompt_cache_savings: Optional[PromptCacheSavingsLedgerV3] = None,
        qos_tier: str = "standard",
    ) -> None:
        self.tenant_id = tid
        self.recorder = recorder
        self.clock = clock
        self.flight_recorder = flight_recorder
        self.qos_shaper = qos_shaper
        self.quota_ledger = quota_ledger
        self.prompt_cache_savings = prompt_cache_savings
        self.qos_tier = qos_tier
        self.request_id: str = ""
        self.t0 = float(clock())
        self.t_first: Optional[float] = None
        self.t_prev: Optional[float] = None
        self.max_itl_ms: float = 0.0
        self.trace_usage: dict[str, Any] = {}
        self.usage: dict[str, Any] = {}
        self.completion_tokens = 0
        self.recorded: bool = False
        self.released: bool = False

    def bind_request(self, req_id: str, prompt_tokens: int) -> None:
        self.request_id = str(req_id)
        if self.qos_shaper is not None:
            try:
                self.qos_shaper.on_request_started(
                    self.request_id, self.tenant_id, self.qos_tier  # type: ignore[arg-type]
                )
            except Exception:
                pass
        if self.flight_recorder is not None:
            try:
                self.flight_recorder.record(
                    "request_admit",
                    self.request_id,
                    tenant_id=self.tenant_id,
                    prompt_tokens=int(prompt_tokens),
                )
            except Exception:
                pass

    def on_chunk(self) -> None:
        now = float(self.clock())
        if self.t_first is None:
            self.t_first = now
        elif self.t_prev is not None:
            itl = max(0.0, (now - self.t_prev) * 1000.0)
            if itl > self.max_itl_ms:
                self.max_itl_ms = itl
        self.t_prev = now

    def finish(
        self,
        *,
        prompt_tokens: int,
        cached_tokens: int,
        completion_tokens: int,
        finish_reason: str,
        device_prefilled_tokens: Optional[int] = None,
        is_error: bool = False,
    ) -> None:
        if self.recorded:
            return
        self.recorded = True
        now = float(self.clock())
        e2e_ms = max(0.0, (now - self.t0) * 1000.0)
        ttft_ms = (
            max(0.0, (self.t_first - self.t0) * 1000.0)
            if self.t_first is not None
            else e2e_ms
        )
        decode_ms = max(0.0, e2e_ms - ttft_ms)
        comp = max(0, int(completion_tokens))
        tpot_ms = (decode_ms / max(1, comp - 1)) if comp > 1 else 0.0
        p_toks = int(prompt_tokens)
        c_toks = int(cached_tokens)
        uncached_pf = (
            max(0, int(device_prefilled_tokens))
            if device_prefilled_tokens is not None
            else max(0, p_toks - c_toks)
        )
        self.completion_tokens = comp
        self.usage = {
            "prompt_tokens": p_toks,
            "cached_tokens": c_toks,
            "completion_tokens": comp,
            "ttft_ms": round(ttft_ms, 3),
            "decode_ms": round(decode_ms, 3),
            "e2e_ms": round(e2e_ms, 3),
            "finish_reason": str(finish_reason),
        }
        self.trace_usage = dict(
            input_tokens=p_toks,
            cached_input_tokens=c_toks,
            output_tokens=comp,
            ttft_ms=ttft_ms,
            finish_reason=finish_reason,
        )
        self.recorder.record_request(
            tenant_id=self.tenant_id,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            max_itl_ms=self.max_itl_ms,
            e2e_ms=e2e_ms,
            prompt_tokens=p_toks,
            cached_tokens=c_toks,
            completion_tokens=comp,
            finish_reason=str(finish_reason),
            is_error=is_error,
        )
        if self.qos_shaper is not None:
            try:
                self.qos_shaper.on_tokens_served(
                    self.tenant_id,
                    self.qos_tier,  # type: ignore[arg-type]
                    uncached_prefill_tokens=uncached_pf,
                    cached_prefill_tokens=max(0, c_toks),
                    decode_tokens=comp,
                )
            except Exception:
                pass
        if self.quota_ledger is not None:
            try:
                self.quota_ledger.reconcile_completed(
                    self.tenant_id,
                    None,
                    actual_uncached_tokens=uncached_pf,
                    actual_cached_tokens=max(0, c_toks),
                    actual_decode_tokens=comp,
                    chip_ms=e2e_ms,
                )
            except Exception:
                pass
        if self.prompt_cache_savings is not None and not is_error:
            try:
                attr = compute_prompt_cache_attribution(
                    max(0, p_toks),
                    matched_cached_tokens=max(0, c_toks),
                    page_size=BLOCKSPEC_PAGE_SIZE,
                )
                self.prompt_cache_savings.record(self.tenant_id, attr)
            except Exception:
                pass
        if self.flight_recorder is not None:
            fr_str = str(finish_reason)
            if is_error:
                safe_fr = "cancelled" if "cancel" in fr_str or "disconnect" in fr_str else "error"
            else:
                safe_fr = fr_str if fr_str in ("stop", "length", "tool_calls", "cancelled", "error") else "stop"
            try:
                self.flight_recorder.record(
                    "request_done",
                    self.request_id,
                    tenant_id=self.tenant_id,
                    ttft_ms=ttft_ms,
                    tpot_ms=tpot_ms,
                    max_itl_ms=self.max_itl_ms,
                    completion_tokens=comp,
                    finish_reason=safe_fr,
                )
                if self.max_itl_ms > 250.0:
                    self.flight_recorder.record(
                        "slo_breach",
                        self.request_id,
                        tenant_id=self.tenant_id,
                        max_itl_ms=self.max_itl_ms,
                        ttft_ms=ttft_ms,
                        tpot_ms=tpot_ms,
                        reason="slo",
                    )
            except Exception:
                pass

    def release(self) -> None:
        if self.released:
            return
        self.released = True
        if self.qos_shaper is not None and self.request_id:
            try:
                self.qos_shaper.on_request_finished(self.request_id, self.tenant_id)
            except Exception:
                pass


def _probe_gcp_preempted_metadata(timeout_s: float = 0.5) -> Optional[bool]:
    """Query GCE/TPU metadata server once.

    Returns:
      - `True` if GCP signaled Spot preemption (`preempted=TRUE`) or host termination (`TERMINATE_ON_HOST_MAINTENANCE`)
      - `False` if running on GCP and healthy
      - `None` if metadata server is unreachable (off-GCP host / unit test)
    """
    req = urllib.request.Request(
        _GCP_PREEMPTED_URL,
        headers={"Metadata-Flavor": "Google"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = resp.read(32).decode("utf-8", errors="ignore").strip().upper()
            if body == "TRUE":
                return True
    except (urllib.error.URLError, OSError, ValueError):
        return None
    mreq = urllib.request.Request(
        _GCP_MAINTENANCE_URL,
        headers={"Metadata-Flavor": "Google"},
    )
    try:
        with urllib.request.urlopen(mreq, timeout=timeout_s) as resp:
            mbody = resp.read(64).decode("utf-8", errors="ignore").strip().upper()
            if mbody == "TERMINATE_ON_HOST_MAINTENANCE":
                return True
    except (urllib.error.URLError, OSError, ValueError):
        pass
    return False


class _GCPPreemptionWatcher:
    """Lightweight 1s daemon polling GCP's 30-second Spot preemption notice.

    Auto-disables cleanly on the very first unreachable probe when running off-GCP
    so local dev/tests incur zero background polling overhead or error logs.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        poll_interval_s: float = 1.0,
        probe_fn: Callable[[], Optional[bool]] = _probe_gcp_preempted_metadata,
    ) -> None:
        self._probe_fn = probe_fn
        self._poll_interval_s = max(0.05, float(poll_interval_s))
        self._stop_ev = threading.Event()
        self._lock = threading.Lock()
        self._preempted: bool = False
        self._draining: bool = False
        self._on_gcp: Optional[bool] = None
        self._thread: Optional[threading.Thread] = None
        if enabled:
            self._thread = threading.Thread(
                target=self._run, name="torad-tpu-gcp-preempt", daemon=True
            )
            self._thread.start()

    @property
    def preempted(self) -> bool:
        with self._lock:
            return self._preempted

    @property
    def draining(self) -> bool:
        with self._lock:
            return self._draining

    def mark_draining(self, *, preempted: bool = False) -> None:
        with self._lock:
            self._draining = True
            if preempted:
                self._preempted = True

    def stop(self) -> None:
        self._stop_ev.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def _run(self) -> None:
        consecutive_misses = 0
        while not self._stop_ev.is_set():
            res = self._probe_fn()
            if res is None:
                if self._on_gcp is None:
                    # Off-GCP machine (Mac/Linux dev box or test): stop polling immediately.
                    self._on_gcp = False
                    return
                consecutive_misses += 1
                if consecutive_misses >= 10:
                    return
            else:
                self._on_gcp = True
                consecutive_misses = 0
                if res:
                    self.mark_draining(preempted=True)
                    print(
                        "[torad-tpu-serve] GCP Spot preemption notice received! "
                        "Marking /health=503 draining while finishing in-flight requests.",
                        file=sys.stderr,
                        flush=True,
                    )
                    return
            self._stop_ev.wait(self._poll_interval_s)


def _supports_keyword(fn: Any, name: str) -> bool:
    if not callable(fn):
        return False
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    param = params.get(name)
    return bool(
        param is not None
        and param.kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ) or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


class _ReleasesGILOnEncode:
    """A `tokenizers.Tokenizer` whose single-text `encode` runs as a batch of one.

    `Tokenizer.encode` holds the GIL for the whole encode (about 0.3 s at 250K
    tokens), which freezes the scheduler thread and every stream on the replica;
    `encode_batch` releases it. Every other attribute is the wrapped tokenizer's.
    """

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer

    def encode(self, sequence: Any, pair: Any = None, *args: Any, **kwargs: Any) -> Any:
        if pair is not None or args:
            return self._tokenizer.encode(sequence, pair, *args, **kwargs)
        return self._tokenizer.encode_batch([sequence], **kwargs)[0]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tokenizer, name)


def build_v3_app(
    scheduler: LiveTPUv3Scheduler,
    tokenizer: Any,
    *,
    model_id: str,
    max_context: int,
    advertised_context: Optional[int] = None,
    api_key: Optional[str] = None,
    admin_api_key: Optional[str] = None,
    batch_poll_interval_s: float = 0.15,
    boot_bench: Optional[dict[str, Any]] = None,
    default_temperature: float = V3_DEFAULT_TEMPERATURE,
    default_top_p: float = V3_DEFAULT_TOP_P,
    enable_preemption_watcher: bool = True,
    preemption_probe_fn: Optional[Callable[[], Optional[bool]]] = None,
    clock_fn: Callable[[], float] = time.monotonic,
    background_warmer: Optional[BackgroundShapeWarmer] = None,
    hang_watchdog: Optional[SchedulerHangWatchdogV3] = None,
    numerical_canary: Optional[NumericalCanaryV3] = None,
    canary_gate: Optional[CanaryShadowGateV3] = None,
    vision_encoder: Optional[Any] = None,
    sse_heartbeat_s: Optional[float] = None,
) -> FastAPI:
    if not 0 < batch_poll_interval_s < float("inf"):
        raise ValueError("batch_poll_interval_s must be finite and positive")
    eff_sse_heartbeat_s = (
        float(os.environ.get("TORAD_TPU_SSE_HEARTBEAT_S", str(DEFAULT_SSE_HEARTBEAT_S)))
        if sse_heartbeat_s is None
        else float(sse_heartbeat_s)
    )
    if not 0 < eff_sse_heartbeat_s < float("inf"):
        raise ValueError("sse_heartbeat_s must be finite and positive")
    if callable(getattr(tokenizer, "encode_batch", None)):
        tokenizer = _ReleasesGILOnEncode(tokenizer)
    if admin_api_key is None:
        admin_api_key = os.environ.get("TORAD_TPU_INTERNAL_ADMIN_KEY")
    if admin_api_key == api_key:
        # Identical credentials cannot authorize separate trust levels.
        admin_api_key = None
    if hang_watchdog is None:
        hang_watchdog = SchedulerHangWatchdogV3(scheduler, clock_fn=clock_fn)
    else:
        hang_watchdog.bind_scheduler(scheduler)
    attach_watchdog = getattr(scheduler, "attach_watchdog", None)
    if callable(attach_watchdog):
        attach_watchdog(hang_watchdog)
    else:
        try:
            scheduler.hang_watchdog = hang_watchdog
        except (AttributeError, TypeError):
            pass

    offline_batch_spooler = OfflineBatchIdleSpoolerV3(
        spool_dir=(os.environ.get("TORAD_TPU_BATCH_SPOOL_DIR") or None),
        clock=clock_fn,
    )

    def _available_inference_capacity(*, fallback_slots: int = 32) -> Tuple[int, int, float]:
        eng = getattr(scheduler, "engine", None)
        max_slots = getattr(eng, "max_slots", None)
        total_pages = getattr(eng, "global_kv_pages", None)
        free_pages = getattr(eng, "_free_pages", None)
        sess_map = getattr(eng, "_sessions", None)
        if sess_map is None:
            sess_map = getattr(eng, "sessions", None)
        used_slots = (
            len(sess_map)
            if isinstance(sess_map, dict)
            else len(getattr(scheduler, "_active", ())) + len(getattr(scheduler, "_prefilling", ()))
        )
        free_slots = max(0, max_slots - used_slots) if isinstance(max_slots, int) else fallback_slots
        known_pages = isinstance(free_pages, (Sequence, set, frozenset))
        max_pages = total_pages if isinstance(total_pages, int) else 1280
        page_count = len(free_pages) if known_pages else max_pages
        hbm_ratio = (
            page_count / max(1, total_pages)
            if known_pages and isinstance(total_pages, int)
            else 0.9
        )
        return free_slots, page_count, hbm_ratio

    async def _batch_transaction(_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        # Cancelling a to_thread await does not cancel SQLite work. Finish the
        # transaction before lifespan closes the spool; unfinished leases recover on open.
        transaction = asyncio.create_task(asyncio.to_thread(_fn, *args, **kwargs))
        try:
            return await asyncio.shield(transaction)
        except asyncio.CancelledError:
            await transaction
            raise

    batch_work_ready = asyncio.Event()
    hbm_seeded_box: list[bool] = [False]
    seeded_hbm_gib_box: list[float] = [0.0]
    _last_token_monotonic: list[Optional[float]] = [None]

    def _read_or_seed_chip0_hbm_gib(*, stalled: bool = False) -> float:
        eng = getattr(scheduler, "engine", None)
        if eng is None:
            return 0.0
        cached_hbm_fn = getattr(eng, "cached_chip0_hbm_gib", None)
        refresh_hbm_fn = getattr(eng, "maybe_refresh_cached_hbm", None)
        if callable(cached_hbm_fn):
            try:
                val = float(cached_hbm_fn())
            except Exception:
                val = 0.0
            if val > 0.0 or not callable(refresh_hbm_fn):
                hbm_seeded_box[0] = True
                seeded_hbm_gib_box[0] = val
                return val
        if hbm_seeded_box[0] or stalled:
            if callable(cached_hbm_fn):
                try:
                    c_val = float(cached_hbm_fn())
                    if c_val > 0.0:
                        seeded_hbm_gib_box[0] = c_val
                except Exception:
                    pass
            return seeded_hbm_gib_box[0]
        hbm_seeded_box[0] = True
        if callable(refresh_hbm_fn):
            try:
                seeded_hbm_gib_box[0] = float(refresh_hbm_fn(min_interval_s=0.0))
                return seeded_hbm_gib_box[0]
            except Exception:
                pass
        devs = getattr(eng, "devices", None)
        if devs:
            m_fn = getattr(devs[0], "memory_stats", None)
            if callable(m_fn):
                try:
                    st = m_fn() or {}
                    if "bytes_in_use" in st:
                        gib = float(st["bytes_in_use"]) / (1024**3)
                        seeded_hbm_gib_box[0] = gib
                        try:
                            eng._cached_chip0_hbm_gib = gib
                        except Exception:
                            pass
                except Exception:
                    pass
        return seeded_hbm_gib_box[0]

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        batch_executor: Optional[asyncio.Task[Any]] = None
        try:
            hang_watchdog.start()
            if not bool(hang_watchdog.status()["stalled"]):
                _read_or_seed_chip0_hbm_gib(stalled=False)
            if callable(getattr(scheduler, "submit", None)):
                batch_work_ready.set()  # Also process persisted jobs on startup.
                batch_executor = asyncio.create_task(
                    _execute_offline_batches(), name="offline-batch-executor"
                )
            _app.state.batch_executor = batch_executor
            yield
        finally:
            if batch_executor is not None:
                batch_executor.cancel()
                await asyncio.gather(batch_executor, return_exceptions=True)
            eng_stop = getattr(scheduler, "engine", _eng_init)
            snap_stop = getattr(eng_stop, "_async_snapshotter", None)
            for component, method in (
                (preempt_watcher, "stop"),
                (numerical_canary, "stop"),
                (background_warmer, "stop"),
                (hang_watchdog, "stop"),
                (scheduler, "stop"),
                (getattr(eng_stop, "_async_turn_parker", None), "close"),
                (snap_stop, "close"),
                (getattr(eng_stop, "tiered_kv", None), "close"),
                (offline_batch_spooler, "close"),
            ):
                stop = getattr(component, method, None)
                if callable(stop):
                    try:
                        if component is scheduler and _supports_keyword(stop, "timeout"):
                            await asyncio.to_thread(stop, timeout=30.0)
                        elif component is snap_stop and snap_stop is not None:
                            await asyncio.to_thread(stop, wait=False, timeout=5.0)
                        else:
                            await asyncio.to_thread(stop)
                    except Exception:
                        logging.getLogger(__name__).exception(
                            "Could not stop %s", type(component).__name__
                        )

    app = FastAPI(title="torad-tpu-serve v3 (Direct-GGUF 4-Chip TPU v5p-8)", lifespan=lifespan)
    trace_recorder = GenAITracePropagatorAndRecorderV3()
    app.state.trace_recorder = trace_recorder
    app.add_middleware(_RetryAfterMiddleware)
    app.add_middleware(_InferenceMiddleware, recorder=trace_recorder, model=model_id)
    deadline_propagator = DeadlineBudgetPropagatorV3(clock=clock_fn)
    app.state.deadline_propagator = deadline_propagator
    anthropic_doc_bridge = AnthropicDocumentAndCitationsBridgeV3()
    app.state.anthropic_doc_bridge = anthropic_doc_bridge
    app.state.hang_watchdog = hang_watchdog
    eff_advertised_context = resolve_advertised_context(max_context, advertised_context)
    compaction_advisor = ConversationCompactionAdvisorV3(
        advertised_context=eff_advertised_context, hard_max_context=max_context,
    )
    app.state.compaction_advisor = compaction_advisor
    compaction_self_heals_box = [0]
    activity = _ActivityTracker(clock=clock_fn)
    preempt_watcher = _GCPPreemptionWatcher(
        enabled=enable_preemption_watcher,
        probe_fn=(preemption_probe_fn if preemption_probe_fn is not None else _probe_gcp_preempted_metadata),
    )
    app.state.activity_tracker = activity
    app.state.preemption_watcher = preempt_watcher
    slo_recorder = RollingSLORecorderV3(clock=clock_fn)
    app.state.slo_recorder = slo_recorder
    dspark_window = RollingDeltaWindow(window=64)
    app.state.dspark_window = dspark_window
    client_counters = ClientRequestCounterRegistry(max_clients=256)
    app.state.client_counters = client_counters

    def _observe_dspark_window() -> None:
        eng_cur = getattr(scheduler, "engine", None)
        if eng_cur is not None:
            ds_steps_v = getattr(eng_cur, "dspark_steps", None)
            ds_acc_v = getattr(eng_cur, "dspark_accepted_total", None)
            if ds_steps_v is not None and ds_acc_v is not None:
                dspark_window.observe_cumulative(int(ds_steps_v), int(ds_acc_v))
        split_src = getattr(scheduler, "dspark_split_totals", None)
        if split_src is None and eng_cur is not None:
            split_src = getattr(eng_cur, "dspark_split_totals", None)
        if split_src is not None:
            split_map = split_src() if callable(split_src) else split_src
            if isinstance(split_map, dict) and split_map:
                dspark_window.observe_splits_cumulative(split_map, baseline_zero=True)
    proactive_compactor = ProactiveCompactionCoordinatorV3(
        advertised_context=eff_advertised_context,
        clock=clock_fn,
    )
    app.state.proactive_compactor = proactive_compactor
    _eng_init = getattr(scheduler, "engine", None)
    app.state.numerical_canary = numerical_canary
    if numerical_canary is not None:
        if numerical_canary.is_idle_fn is None:
            def canary_is_idle() -> bool:
                if bool(hang_watchdog.status()["stalled"]):
                    return False
                scheduler_busy = (
                    len(scheduler._active) > 0
                    or len(scheduler._prefilling) > 0
                    or len(scheduler._pending) > 0
                    or bool(getattr(getattr(scheduler, "_pipeline", None), "has_in_flight", False))
                    or bool(getattr(getattr(scheduler, "_preemptor", None), "paused_sessions", None))
                )
                inflight, idle_s = activity.snapshot(scheduler_busy=scheduler_busy)
                return not scheduler_busy and inflight == 0 and idle_s >= numerical_canary.min_idle_s

            numerical_canary.set_idle_fn(canary_is_idle)
        set_canary_hook = getattr(_eng_init, "set_numerical_canary_hook", None)
        if numerical_canary.enabled and callable(set_canary_hook):
            set_canary_hook(numerical_canary.record_live_nan)
    if _eng_init is not None and getattr(_eng_init, "tokenizer", None) is None:
        try:
            _eng_init.tokenizer = tokenizer
        except Exception:
            pass
    kv_handoff: Optional[DisaggKVHandoffEndpointV3] = None
    if (
        _eng_init is not None
        and getattr(_eng_init, "tiered_kv", None) is not None
        and isinstance(getattr(_eng_init, "prefix_cache", None), TurnAwarePrefixCacheV3)
    ):
        _sec_raw = os.environ.get("TORAD_TPU_KV_HANDOFF_SECRET") or api_key or ""
        _mat_fn = getattr(_eng_init, "materialize_handoff_pages", None)
        kv_handoff = DisaggKVHandoffEndpointV3(
            replica_id=os.environ.get("TORAD_TPU_REPLICA_ID", model_id or "replica-0"),
            tiered_kv=_eng_init.tiered_kv,
            prefix_cache=_eng_init.prefix_cache,
            hmac_secret=(_sec_raw.encode("utf-8") if _sec_raw else None),
            clock=clock_fn,
            materialize_pages=(_mat_fn if callable(_mat_fn) else None),
        )
    app.state.kv_handoff = kv_handoff
    flight_recorder = ServingFlightRecorderV3(clock=clock_fn)
    app.state.flight_recorder = flight_recorder
    qos_shaper = TenantQoSShaperV3(
        max_slots=max(1, int(getattr(_eng_init, "max_slots", 32) or 32)),
        total_kv_pages=max(1, int(getattr(_eng_init, "global_kv_pages", 1280) or 1280)),
        page_size=BLOCKSPEC_PAGE_SIZE,
        clock=clock_fn,
    )
    app.state.qos_shaper = qos_shaper
    block_deduplicator = IntraSessionBlockDeduplicatorV3(
        enabled=(os.environ.get("TORAD_TPU_DEDUP_BLOCKS", "0") == "1")
    )
    app.state.block_deduplicator = block_deduplicator
    app.state.canary_gate = canary_gate

    def _canary_gate_status() -> dict[str, Any]:
        return canary_gate.stats() if canary_gate is not None else {"enabled": False}

    quota_ledger = TenantCostLedgerV3(clock=clock_fn)
    app.state.quota_ledger = quota_ledger
    alert_evaluator = StatefulFleetAlertEvaluatorV3()
    app.state.alert_evaluator = alert_evaluator
    prompt_cache_savings = PromptCacheSavingsLedgerV3()
    app.state.prompt_cache_savings = prompt_cache_savings
    kv_topology_inspector = KVCacheTopologyInspectorV3(clock=clock_fn)
    app.state.kv_topology_inspector = kv_topology_inspector
    pretokenization_guard = PreTokenizationContextGuardV3(max_context=max_context)
    app.state.pretokenization_guard = pretokenization_guard
    tool_loop_breaker = AgentToolLoopBreakerV3()
    app.state.tool_loop_breaker = tool_loop_breaker
    think_time_predictor = AgentThinkTimePredictorV3(clock=clock_fn)
    app.state.think_time_predictor = think_time_predictor
    app.state.offline_batch_spooler = offline_batch_spooler
    anthropic_batches_adapter = AnthropicMessageBatchesAdapterV3(offline_batch_spooler)
    app.state.anthropic_batches_adapter = anthropic_batches_adapter
    fork_coordinator = ParallelSampleForkCoordinatorV3(page_size=BLOCKSPEC_PAGE_SIZE)
    app.state.fork_coordinator = fork_coordinator
    responses_bridge = StatefulResponsesBridgeV3(clock=clock_fn)
    app.state.responses_bridge = responses_bridge

    def _responses_scope_kw(fn: Any, tenant_id: str) -> Optional[dict[str, str]]:
        if _supports_keyword(fn, "tenant_id"):
            return {"tenant_id": tenant_id}
        if _supports_keyword(fn, "owner_id"):
            return {"owner_id": tenant_id}
        return None

    class _ResponsesWriter:
        def __init__(self, tenant_id: str) -> None:
            self.tenant_id = tenant_id

        def build_and_store_response(self, **kwargs: Any) -> dict[str, Any]:
            scope_kw = _responses_scope_kw(responses_bridge.build_and_store_response, self.tenant_id)
            if scope_kw is not None:
                kwargs.update(scope_kw)
            if not _supports_keyword(responses_bridge.build_and_store_response, "_created_at"):
                kwargs.pop("_created_at", None)
            if not _supports_keyword(responses_bridge.build_and_store_response, "_output_items"):
                kwargs.pop("_output_items", None)
            result = responses_bridge.build_and_store_response(**kwargs)
            result.pop("full_messages", None)
            result.pop("messages", None)
            return result

    kv_page_directory = FleetKVPageDirectoryV3(clock=clock_fn)
    app.state.kv_page_directory = kv_page_directory
    kv_digest_epoch_box = [0]
    anthropic_cache_planner = AnthropicCacheBreakpointPlannerV3()
    app.state.anthropic_cache_planner = anthropic_cache_planner
    count_tokens_planner = AnthropicCountTokensPlannerV3(clock=clock_fn)
    app.state.count_tokens_planner = count_tokens_planner
    spot_evacuator = SpotPreemptionEvacuatorV3(page_size=BLOCKSPEC_PAGE_SIZE)
    app.state.spot_evacuator = spot_evacuator
    idempotency_registry = IdempotencySingleflightRegistryV3(clock=clock_fn)
    app.state.idempotency_registry = idempotency_registry
    _sig_sec = os.environ.get("TORAD_TPU_KV_HANDOFF_SECRET") or api_key or None
    thinking_signature_codec = ThinkingBlockSignatureCodecV3(secret_key=_sig_sec)
    app.state.thinking_signature_codec = thinking_signature_codec
    tool_call_healer = DeterministicToolCallHealerV3()
    app.state.tool_call_healer = tool_call_healer
    qos_admission_queue = StarvationFreeQoSAdmissionQueueV3(clock=clock_fn)
    app.state.qos_admission_queue = qos_admission_queue
    legacy_completions_bridge = LegacyCompletionsAndFIMBridgeV3()
    app.state.legacy_completions_bridge = legacy_completions_bridge
    tool_choice_governor = ToolChoiceAndParallelGovernorV3()
    app.state.tool_choice_governor = tool_choice_governor
    rate_limiter = MultiDimensionalRateLimiterV3(clock=clock_fn, wall_clock=time.time)
    app.state.rate_limiter = rate_limiter
    _enforce_rate_limits = os.environ.get("TORAD_TPU_ENFORCE_RATE_LIMITS", "0").strip() == "1"
    message_canonicalizer = ProtocolMessageCanonicalizerV3()
    app.state.message_canonicalizer = message_canonicalizer
    response_format_coordinator = ResponseFormatAndJSONCoordinatorV3()
    app.state.response_format_coordinator = response_format_coordinator
    sse_coalescer_policy = AdaptiveSSECoalescerPolicyV3(clock=clock_fn)
    app.state.sse_coalescer_policy = sse_coalescer_policy
    _tok_vocab_n = 0
    try:
        _vs_fn = getattr(tokenizer, "get_vocab_size", None)
        if callable(_vs_fn):
            _tok_vocab_n = int(_vs_fn())
        else:
            _gv_fn = getattr(tokenizer, "get_vocab", None)
            if callable(_gv_fn):
                _tok_vocab_n = len(_gv_fn())
    except Exception:
        _tok_vocab_n = 0
    logit_bias_compiler = LogitBiasCompilerV3(vocab_size=max(_tok_vocab_n, 201_088))
    app.state.logit_bias_compiler = logit_bias_compiler
    _allow_early_pretoken_400 = _tok_vocab_n >= 200_000
    sse_coalesce_Counter = [0]

    def _active_vision_encoder() -> Optional[Any]:
        if vision_encoder is not None:
            return vision_encoder
        return getattr(getattr(scheduler, "engine", None), "vision_encoder", None)

    app.state.vision_encoder = _active_vision_encoder()

    @app.get("/health")
    async def health():
        eng = scheduler.engine
        scheduler_alive = bool(scheduler._thread.is_alive())
        wd_status = hang_watchdog.status()
        watchdog_stalled = bool(wd_status["stalled"])
        watchdog_healthy = bool(wd_status["healthy"]) and scheduler_alive
        oldest_stalled = None
        sampler = getattr(scheduler, "oldest_request_progress", None)
        if callable(sampler):
            try:
                oldest_stalled = sampler()
            except Exception:
                oldest_stalled = None
        if oldest_stalled is None and isinstance(wd_status, dict):
            oldest_stalled = wd_status.get("oldest_stalled_request")
        # Lock-free cached HBM telemetry (seeded once on startup or first unstalled /health read;
        # NEVER calls devices[0].memory_stats() on steady-state or stalled /health polls).
        m_gib = _read_or_seed_chip0_hbm_gib(stalled=watchdog_stalled)
        last_tok_ts = _last_token_monotonic[0]
        last_token_age_s: Optional[float] = (
            round(max(0.0, float(clock_fn()) - last_tok_ts), 3)
            if last_tok_ts is not None
            else None
        )
        n_active = len(scheduler._active)
        n_prefill = len(scheduler._prefilling)
        n_pending = len(scheduler._pending)
        inflight, idle_s = activity.snapshot(
            scheduler_busy=(n_active > 0 or n_prefill > 0 or n_pending > 0)
        )
        draining = preempt_watcher.draining
        preempted = preempt_watcher.preempted
        numerical_healthy = numerical_canary is None or bool(numerical_canary.healthy)
        rollout_verdict = canary_gate.verdict() if canary_gate is not None else None
        canary_healthy = numerical_healthy and (rollout_verdict is None or rollout_verdict.healthy)
        if watchdog_stalled:
            health_status = "stalled"
        elif draining:
            health_status = "draining"
        elif not scheduler_alive or not canary_healthy:
            health_status = "unhealthy"
        else:
            health_status = "ok"
        payload = {
            "status": health_status,
            "version": _TORAD_TPU_VERSION,
            "build_sha": _get_torad_tpu_build_sha(),
            "canary_healthy": canary_healthy,
            "mode": "tpu_v5p_direct_gguf_v3",
            "model_id": model_id,
            "num_chips": eng.num_chips,
            "dspark_enabled": scheduler.use_dspark,
            "stochastic_dspark": bool(getattr(eng, "supports_stochastic_dspark", False)),
            "default_temperature": default_temperature,
            "default_top_p": default_top_p,
            "active_decode_sessions": n_active,
            "prefilling_sessions": n_prefill,
            "pending_requests": n_pending,
            "inflight_requests": inflight,
            "idle_seconds": idle_s,
            "last_token_age_s": last_token_age_s,
            "draining": draining,
            "preempted": preempted,
            "scheduler_alive": scheduler_alive,
            "watchdog_healthy": watchdog_healthy,
            "watchdog_stalled": watchdog_stalled,
            "watchdog_phase": wd_status["phase"],
            "watchdog_stall_seconds": wd_status["stall_seconds"],
            "oldest_stalled_request": oldest_stalled,
            "max_context": max_context,
            "chip0_hbm_gib": round(m_gib, 2),
        }
        if background_warmer is not None:
            payload["warmup_stage"] = background_warmer.status()["stage"]
        if rollout_verdict is not None:
            payload["canary_gate"] = asdict(rollout_verdict)
        if not numerical_healthy and numerical_canary is not None:
            payload["numerical_canary"] = numerical_canary.status()
        if draining or watchdog_stalled or not scheduler_alive or not canary_healthy:
            return JSONResponse(status_code=503, content=payload)
        return payload

    max_turn_cache_tokens = max(
        1,
        int(
            os.environ.get(
                "TORAD_TPU_TURN_TOKEN_CACHE_MAX_TOKENS",
                str(DEFAULT_TURN_TOKEN_CACHE_MAX_TOKENS),
            )
        ),
    )
    turn_token_cache = _UntrackedTurnTokenCache(
        max_total_tokens=max_turn_cache_tokens,
        clock=clock_fn,
    )
    app.state.turn_token_cache = turn_token_cache
    auto_pin_detector = AutoSystemPrefixDetectorV3(
        tokenizer,
        min_prefix_tokens=int(os.environ.get("TORAD_TPU_AUTOPIN_MIN_TOKENS", "512")),
        min_occurrences=int(os.environ.get("TORAD_TPU_AUTOPIN_MIN_OCCURRENCES", "3")),
        max_auto_pins=int(os.environ.get("TORAD_TPU_AUTOPIN_MAX_PINS", "8")),
    )
    app.state.auto_pin_detector = auto_pin_detector
    _end_sampling_tid: Optional[int] = None
    _vocab_fn = getattr(tokenizer, "get_vocab", None)
    if callable(_vocab_fn):
        try:
            _voc = _vocab_fn()
            if isinstance(_voc, dict) and END_SAMPLING in _voc:
                _end_sampling_tid = int(_voc[END_SAMPLING])
        except Exception:
            _end_sampling_tid = None

    def _prefix_cache_stats_sync(engine: Any, default: Any = None) -> Any:
        stats = getattr(engine, "prefix_cache_stats", None)
        if not callable(stats):
            return default
        if _supports_keyword(stats, "flush"):
            return stats(flush=False)
        return stats()

    async def _prefix_cache_stats(engine: Any, default: Any = None) -> Any:
        return await asyncio.to_thread(_prefix_cache_stats_sync, engine, default)

    def _collect_metrics_snapshot() -> dict[str, Any]:
        eng = scheduler.engine
        _observe_dspark_window()
        ds_steps = int(getattr(eng, "dspark_steps", 0))
        ds_acc = int(getattr(eng, "dspark_accepted_total", 0))
        avg_acc = (ds_acc / ds_steps) if ds_steps > 0 else 0.0
        pc_stats = _prefix_cache_stats_sync(eng, {"enabled": False})
        n_active = len(scheduler._active)
        n_prefill = len(scheduler._prefilling)
        n_pending = len(scheduler._pending)
        inflight, idle_s = activity.snapshot(
            scheduler_busy=(n_active > 0 or n_prefill > 0 or n_pending > 0)
        )
        dspark_win_stats = dspark_window.stats()
        out_metrics: dict[str, Any] = {
            "model_id": model_id,
            "total_requests": activity.total_requests,
            "total_prefill_tokens": int(getattr(eng, "total_prefill_tokens", 0)),
            "total_decode_tokens": int(getattr(eng, "total_decode_tokens", 0)),
            "by_client": client_counters.snapshot(),
            "dspark_steps": ds_steps,
            "dspark_avg_accepted_per_step": round(avg_acc, 3),
            "window_dspark_avg_accepted": round(float(dspark_win_stats["window_dspark_avg_accepted"]), 4),
            "dspark_window": dspark_win_stats,
            "prefix_cache": pc_stats,
            "turn_token_cache": turn_token_cache.stats(),
            "auto_pin": {
                "pinned_count": len(auto_pin_detector.pinned),
                "tracked_prefixes": len(auto_pin_detector.occurrences),
            },
            "active_decode_sessions": n_active,
            "prefilling_sessions": n_prefill,
            "pending_requests": n_pending,
            "inflight_requests": inflight,
            "idle_seconds": idle_s,
            "draining": preempt_watcher.draining,
            "preempted": preempt_watcher.preempted,
            "boot_benchmark": boot_bench or {},
        }
        ds_bucket = getattr(eng, "dspark_bucket_stats", None)
        if ds_bucket is not None:
            out_metrics["dspark_by_batch"] = ds_bucket() if callable(ds_bucket) else ds_bucket
        out_metrics["hang_watchdog"] = hang_watchdog.status()
        if background_warmer is not None:
            out_metrics["warmup"] = background_warmer.status()
        preempt_fn = getattr(scheduler, "preemption_stats", None)
        if callable(preempt_fn):
            out_metrics["live_preemption"] = preempt_fn()
        storm_fn = getattr(scheduler, "prefill_storm_stats", None)
        if callable(storm_fn):
            out_metrics["prefill_storm_guard"] = storm_fn()
        pld_fn = getattr(eng, "pld_stats", None)
        if callable(pld_fn):
            out_metrics["pld_drafter"] = pld_fn()
        out_metrics["max_context"] = max_context
        out_metrics["advertised_context"] = eff_advertised_context
        out_metrics["compaction_self_heals"] = compaction_self_heals_box[0]
        out_metrics["proactive_compaction"] = proactive_compactor.stats()
        out_metrics["qos_shaper"] = qos_shaper.stats()
        out_metrics["flight_recorder"] = flight_recorder.stats()
        out_metrics["block_dedup"] = block_deduplicator.stats()
        out_metrics["canary_gate"] = _canary_gate_status()
        out_metrics["numerical_canary"] = (
            numerical_canary.status() if numerical_canary is not None
            else {"enabled": False, "healthy": True}
        )
        out_metrics["quota_ledger"] = quota_ledger.stats()
        out_metrics["prompt_cache_savings"] = prompt_cache_savings.stats()
        out_metrics["pretokenization_guard"] = pretokenization_guard.stats()
        out_metrics["tool_loop_breaker"] = tool_loop_breaker.stats()
        out_metrics["think_time_predictor"] = think_time_predictor.stats()
        out_metrics["offline_batches"] = offline_batch_spooler.stats()
        out_metrics["responses_bridge"] = responses_bridge.stats()
        out_metrics["kv_page_directory"] = kv_page_directory.stats()
        out_metrics["count_tokens_planner"] = count_tokens_planner.stats()
        out_metrics["spot_evacuator"] = spot_evacuator.stats()
        out_metrics["idempotency"] = idempotency_registry.stats()
        out_metrics["thinking_signatures"] = thinking_signature_codec.stats()
        out_metrics["tool_call_healer"] = tool_call_healer.stats()
        out_metrics["qos_admission_queue"] = qos_admission_queue.stats()
        out_metrics["tool_choice_governor"] = tool_choice_governor.stats()
        out_metrics["rate_limiter"] = rate_limiter.stats()
        out_metrics["logit_bias_compiler"] = logit_bias_compiler.stats()
        out_metrics["trace_recorder"] = trace_recorder.stats()
        out_metrics["deadline_propagator"] = deadline_propagator.stats()
        out_metrics["compaction_advisor"] = compaction_advisor.stats()
        out_metrics["anthropic_doc_bridge"] = anthropic_doc_bridge.stats()
        out_metrics["message_canonicalizer"] = message_canonicalizer.stats()
        out_metrics["response_format"] = response_format_coordinator.stats()
        out_metrics["sse_coalescer_policy"] = sse_coalescer_policy.stats()
        draft_arb = getattr(eng, "draft_arbitrator", None)
        if draft_arb is not None:
            out_metrics["draft_arbitrator"] = draft_arb.stats()
        quest_cal = getattr(eng, "quest_budget_calibrator", None)
        if quest_cal is not None:
            out_metrics["quest_budget_calibrator"] = quest_cal.stats()
        kv_prec = getattr(eng, "kv_precision_router", None)
        if kv_prec is not None:
            out_metrics["kv_precision_router"] = kv_prec.stats()
        ici_mon = getattr(eng, "ici_straggler_monitor", None)
        if ici_mon is not None:
            out_metrics["ici_straggler"] = ici_mon.stats()
        warm_prio = getattr(eng, "warmup_prioritizer", None)
        if warm_prio is not None:
            out_metrics["warmup_prioritizer"] = warm_prio.stats()
        kv_scrub = getattr(eng, "kv_page_scrubber", None)
        if kv_scrub is not None:
            out_metrics["kv_page_scrubber"] = kv_scrub.stats()
        out_metrics["sse_coalesced_deltas"] = sse_coalesce_Counter[0]
        pf_plan_fn = getattr(scheduler, "prefill_planner_stats", None)
        if callable(pf_plan_fn):
            out_metrics["prefill_planner"] = pf_plan_fn()
        rep_fn = getattr(scheduler, "prefix_replayer_stats", None)
        if callable(rep_fn):
            out_metrics["prefix_replayer"] = rep_fn()
        disc_fn = getattr(scheduler, "disconnect_reclaimer_stats", None)
        if callable(disc_fn):
            out_metrics["disconnect_reclaimer"] = disc_fn()
        cl_gov_fn = getattr(scheduler, "closed_loop_governor_stats", None)
        if callable(cl_gov_fn):
            out_metrics["closed_loop_governor"] = cl_gov_fn()
        mem_gov = getattr(eng, "memory_governor", None)
        if mem_gov is not None and hasattr(mem_gov, "stats"):
            out_metrics["memory_governor"] = mem_gov.stats()
        warm_aud = getattr(eng, "warmup_auditor", None)
        if warm_aud is not None and hasattr(warm_aud, "coverage_report"):
            out_metrics["warmup_auditor"] = warm_aud.coverage_report()
        if kv_handoff is not None:
            out_metrics["kv_handoff"] = kv_handoff.stats()
        out_metrics["slo"] = slo_recorder.snapshot()
        return out_metrics

    def _build_llama_compat_timings(
        *,
        prompt_total: int,
        cached_tokens: int,
        completion_tokens: int,
        accounting: Optional[dict[str, Any]],
    ) -> dict[str, Any]:
        p_tot = max(0, int(prompt_total))
        c_n = min(p_tot, max(0, int(cached_tokens)))
        p_n = max(0, p_tot - c_n)
        pred_n = max(0, int(completion_tokens))
        acct = accounting if isinstance(accounting, dict) else {}
        p_ms = max(0.0, float(acct.get("prefilling_ms", 0.0) or 0.0))
        d_ms = max(0.0, float(acct.get("decoding_ms", 0.0) or 0.0))
        if pred_n > 1 and d_ms > 0.0:
            pred_pps = (pred_n - 1) / (d_ms / 1000.0)
        elif pred_n == 1 and d_ms > 0.0:
            pred_pps = 1.0 / (d_ms / 1000.0)
        else:
            pred_pps = 0.0
        return {
            "cache_n": c_n,
            "prompt_n": p_n,
            "prompt_ms": round(p_ms, 3),
            "prompt_per_second": round((p_n / (p_ms / 1000.0)), 3) if (p_n > 0 and p_ms > 0.0) else 0.0,
            "predicted_n": pred_n,
            "predicted_ms": round(d_ms, 3),
            "predicted_per_second": round(pred_pps, 3),
        }

    # Metrics name every tenant (taken from clients' `user` fields) with its usage,
    # so they take the same key as inference.
    @app.get("/metrics")
    async def metrics(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        return await asyncio.to_thread(_collect_metrics_snapshot)

    @app.get("/props")
    async def llama_compat_props(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        return {
            "model_alias": model_id,
            "model_path": model_id,
            "default_generation_settings": {
                "n_ctx": int(max_context),
            },
        }

    @app.post("/tokenize")
    async def llama_compat_tokenize(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        body, error = await _parse_json_body(request)
        if error is not None or body is None:
            return error
        content = body.get("content")
        if not isinstance(content, str):
            return _invalid_request("`content` must be a string.")
        add_special = bool(body.get("add_special", False))

        def _do_tokenize() -> list[int]:
            enc = tokenizer.encode(content, add_special_tokens=add_special)
            return [int(x) for x in (enc.ids if hasattr(enc, "ids") else enc)]

        toks = await asyncio.to_thread(_do_tokenize)
        return {"tokens": toks}

    @app.get("/internal/canary/status")
    async def canary_status(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        return _canary_gate_status()

    @app.post("/internal/spot/evacuation-plan")
    async def spot_evacuation_plan(request: Request):
        auth_err = _check_admin_key(request, admin_api_key)
        if auth_err is not None:
            return auth_err
        body, error = await _parse_json_body(request)
        if error is not None or body is None:
            return error
        try:
            candidates = [
                EvacuableSessionCandidate(**{
                    **item,
                    "page_hashes": tuple(item.get("page_hashes", ())),
                })
                for item in body.get("candidates", ())
            ]
            plan = spot_evacuator.build_evacuation_plan(
                candidates,
                healthy_peer_replicas=body.get("healthy_peer_replicas", ()),
                peer_free_kv_pages=body.get("peer_free_kv_pages"),
            )
        except (TypeError, ValueError, AttributeError) as exc:
            return _invalid_request(str(exc))
        return asdict(plan)

    @app.post("/internal/traces/drain")
    async def drain_traces(request: Request):
        auth_err = _check_admin_key(request, admin_api_key)
        if auth_err is not None:
            return auth_err
        return trace_recorder.drain_otlp_json_batch()

    @app.get("/internal/warm-state/export")
    async def warm_state_export(request: Request):
        auth_err = _check_admin_key(request, admin_api_key)
        if auth_err is not None:
            return auth_err
        sec_raw = os.environ.get("TORAD_TPU_KV_HANDOFF_SECRET") or api_key or ""
        eng_curr = getattr(scheduler, "engine", None)
        raw = await asyncio.to_thread(
            CrossUpgradeWarmStateBundleV3.export_bytes,
            auto_pin_detector=auto_pin_detector,
            turn_token_cache=turn_token_cache,
            repo_span_corpus=getattr(eng_curr, "repo_span_corpus", None),
            hmac_secret=(sec_raw.encode("utf-8") if sec_raw else None),
        )
        return Response(content=raw, media_type="application/octet-stream")

    @app.post("/internal/warm-state/import")
    async def warm_state_import(request: Request):
        auth_err = _check_admin_key(request, admin_api_key)
        if auth_err is not None:
            return auth_err
        raw = await request.body()
        sec_raw = os.environ.get("TORAD_TPU_KV_HANDOFF_SECRET") or api_key or ""
        eng_curr = getattr(scheduler, "engine", None)
        try:
            summary = await asyncio.to_thread(
                CrossUpgradeWarmStateBundleV3.import_bytes,
                raw,
                auto_pin_detector=auto_pin_detector,
                turn_token_cache=turn_token_cache,
                repo_span_corpus=getattr(eng_curr, "repo_span_corpus", None),
                hmac_secret=(sec_raw.encode("utf-8") if sec_raw else None),
            )
        except PermissionError as exc:
            return JSONResponse(status_code=403, content={"error": {"message": str(exc)}})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        replayer = getattr(scheduler, "_prefix_replayer", None)
        if replayer is not None and summary.replay_pin_queue:
            replayer.enqueue_batch(summary.replay_pin_queue)
        enqueue_pin_fn = getattr(scheduler, "enqueue_auto_pin", None)
        if callable(enqueue_pin_fn):
            for pin_name, pin_toks in summary.replay_pin_queue:
                enqueue_pin_fn(list(pin_toks), name=pin_name)
        return {
            "pins_restored": summary.pins_restored,
            "turn_entries_restored": summary.turn_entries_restored,
            "tenant_spans_restored": summary.tenant_spans_restored,
            "total_tokens_restored": summary.total_tokens_restored,
            "queued_for_replay": len(summary.replay_pin_queue),
        }

    @app.get("/internal/flight-recorder/bundle")
    async def flight_recorder_bundle(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        eng = scheduler.engine
        pc_stats = await _prefix_cache_stats(eng)
        raw = flight_recorder.export_incident_bundle(
            prefix_cache_stats=pc_stats,
            slo_snapshot=slo_recorder.snapshot(),
            hbm_free_pages=(len(eng._free_pages) if hasattr(eng, "_free_pages") else None),
            hbm_total_pages=getattr(eng, "global_kv_pages", None),
        )
        return Response(content=raw, media_type="application/json")

    @app.get("/metrics/prometheus")
    async def metrics_prometheus(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        eng = getattr(scheduler, "engine", None)
        ds_guard = getattr(eng, "dspark_speedup_guard", None) if eng is not None else None
        moe_an = getattr(eng, "moe_load_analyzer", None) if eng is not None else None
        cl_gov_fn = getattr(scheduler, "closed_loop_governor_stats", None)
        comp_prom = render_engine_component_gauges(
            dspark_stats=(ds_guard.stats() if ds_guard is not None else None),
            moe_stats=(moe_an.stats() if moe_an is not None else None),
            governor_stats=(cl_gov_fn() if callable(cl_gov_fn) else None),
        )
        prom = slo_recorder.render_prometheus(
            extra_gauges={"inkling_dspark_window_avg_accepted": dspark_window.window_avg_accepted()}
        )
        return PlainTextResponse(
            prom + quota_ledger.render_prometheus() + comp_prom,
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get("/internal/alerts")
    async def internal_alerts(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        eng = getattr(scheduler, "engine", None)
        slo_snap = slo_recorder.snapshot()
        ds_guard = getattr(eng, "dspark_speedup_guard", None) if eng is not None else None
        ds_drift = bool(ds_guard.stats().get("global_drift_alert", False)) if ds_guard is not None else False
        total_p = int(getattr(eng, "global_kv_pages", 0) or 0)
        free_p = len(getattr(eng, "_free_pages", ()) or ())
        hbm_util = ((total_p - free_p) / total_p) if total_p > 0 else 0.0
        canary_ok = 1.0 if (numerical_canary is None or bool(numerical_canary.healthy)) else 0.0
        rep_id = os.environ.get("TORAD_TPU_REPLICA_ID", model_id or "replica-0")
        transitions = alert_evaluator.evaluate_replica(
            rep_id,
            {
                "itl_p95_ms": float((slo_snap.get("max_itl_ms") or {}).get("p95", 0.0)),
                "ttft_p95_ms": float((slo_snap.get("ttft_ms") or {}).get("p95", 0.0)),
                "hbm_utilization": hbm_util,
                "dspark_drift_alert": (1.0 if ds_drift else 0.0),
                "canary_healthy": canary_ok,
            },
        )
        return {
            "replica_id": rep_id,
            "transitions": [a.__dict__ for a in transitions],
            "active_alerts": [a.__dict__ for a in alert_evaluator.active_alerts()],
        }

    @app.get("/internal/kv-topology")
    async def internal_kv_topology(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        eng = getattr(scheduler, "engine", None)
        pc = getattr(eng, "prefix_cache", None) if eng is not None else None
        tkv = getattr(eng, "tiered_kv", None) if eng is not None else None
        sess_map = getattr(eng, "sessions", None) or {}
        pt_snap = {sid: tuple(s.page_table) for sid, s in list(sess_map.items())}
        report = kv_topology_inspector.inspect(
            prefix_cache=pc,
            tiered_kv=tkv,
            active_session_page_tables=pt_snap,
        )
        if request.query_params.get("format") == "markdown":
            return PlainTextResponse(format_topology_markdown(report))
        return asdict(report)

    def _batch_unavailable(*, anthropic: bool = False) -> JSONResponse:
        error = {"type": "overloaded_error", "message": "Batch service is unavailable."}
        return JSONResponse(
            status_code=503,
            content={"type": "error", "error": error} if anthropic else {"error": error},
        )

    @app.post("/v1/batches")
    async def create_offline_batch(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        ctype = (request.headers.get("content-type") or "").lower()
        batch_id: Optional[str] = None
        if "application/json" in ctype and "jsonl" not in ctype:
            body, body_err = await _parse_json_body(request, anthropic=False)
            if body_err is not None or body is None:
                return body_err
            raw_jsonl = body.get("jsonl")
            if not isinstance(raw_jsonl, str):
                return JSONResponse(
                    status_code=400,
                    content={"error": {"type": "invalid_request_error", "message": "jsonl field must be a string"}},
                )
            raw_bid = body.get("batch_id")
            if raw_bid is not None:
                batch_id = str(raw_bid)
        else:
            raw_bytes = await request.body()
            raw_jsonl = raw_bytes.decode("utf-8", errors="replace")
            batch_id = request.query_params.get("batch_id")
        try:
            summary = await asyncio.to_thread(
                offline_batch_spooler.submit_jsonl_batch, raw_jsonl, batch_id=batch_id
            )
        except RuntimeError:
            return _batch_unavailable()
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": str(exc)}},
            )
        batch_work_ready.set()
        return asdict(summary)

    @app.post("/v1/batches/{batch_id}/cancel")
    async def cancel_offline_batch(batch_id: str, request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        try:
            summary = await asyncio.to_thread(offline_batch_spooler.cancel_batch, batch_id)
        except RuntimeError:
            return _batch_unavailable()
        except KeyError:
            return JSONResponse(
                status_code=404,
                content={"error": {"type": "not_found_error", "message": f"Batch {batch_id!r} not found"}},
            )
        return asdict(summary)

    @app.get("/v1/batches/{batch_id}/results")
    async def export_offline_batch_results(batch_id: str, request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        try:
            jsonl_out = await asyncio.to_thread(offline_batch_spooler.export_results_jsonl, batch_id)
        except RuntimeError:
            return _batch_unavailable()
        except KeyError:
            return JSONResponse(
                status_code=404,
                content={"error": {"type": "not_found_error", "message": f"Batch {batch_id!r} not found"}},
            )
        return PlainTextResponse(jsonl_out, media_type="application/x-ndjson")

    @app.post("/v1/messages/batches")
    async def create_anthropic_message_batch(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        body, body_err = await _parse_json_body(request, anthropic=True)
        if body_err is not None or body is None:
            return body_err
        try:
            summary = await asyncio.to_thread(anthropic_batches_adapter.submit_message_batch, body)
        except RuntimeError:
            return _batch_unavailable(anthropic=True)
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"type": "error", "error": {"type": "invalid_request_error", "message": str(exc)}},
            )
        batch_work_ready.set()
        return summary

    @app.get("/v1/messages/batches/{batch_id}")
    async def get_anthropic_message_batch(batch_id: str, request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        try:
            return await asyncio.to_thread(anthropic_batches_adapter.get_message_batch, batch_id)
        except RuntimeError:
            return _batch_unavailable(anthropic=True)
        except KeyError:
            return JSONResponse(
                status_code=404,
                content={"type": "error", "error": {"type": "not_found_error", "message": f"Message batch {batch_id!r} not found"}},
            )

    @app.post("/v1/messages/batches/{batch_id}/cancel")
    async def cancel_anthropic_message_batch(batch_id: str, request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        try:
            return await asyncio.to_thread(anthropic_batches_adapter.cancel_message_batch, batch_id)
        except RuntimeError:
            return _batch_unavailable(anthropic=True)
        except KeyError:
            return JSONResponse(
                status_code=404,
                content={"type": "error", "error": {"type": "not_found_error", "message": f"Message batch {batch_id!r} not found"}},
            )

    @app.get("/v1/messages/batches/{batch_id}/results")
    async def export_anthropic_message_batch_results(batch_id: str, request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        try:
            jsonl_out = await asyncio.to_thread(
                anthropic_batches_adapter.export_message_batch_results_jsonl, batch_id
            )
        except RuntimeError:
            return _batch_unavailable(anthropic=True)
        except KeyError:
            return JSONResponse(
                status_code=404,
                content={"type": "error", "error": {"type": "not_found_error", "message": f"Message batch {batch_id!r} not found"}},
            )
        return PlainTextResponse(jsonl_out, media_type="application/x-jsonl")

    @app.get("/internal/kv-directory/digest")
    async def export_kv_directory_digest(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        eng = getattr(scheduler, "engine", None)
        hashes: set[Any] = set()
        pc = getattr(eng, "prefix_cache", None) if eng is not None else None
        if pc is not None and hasattr(pc, "_lock") and hasattr(pc, "_entries"):
            with pc._lock:
                hashes.update(pc._entries.keys())
        tkv = getattr(eng, "tiered_kv", None) if eng is not None else None
        if tkv is not None and hasattr(tkv, "_lock") and hasattr(tkv, "_entries"):
            with tkv._lock:
                hashes.update(tkv._entries.keys())
        kv_digest_epoch_box[0] += 1
        rep_id = os.environ.get("TORAD_TPU_REPLICA_ID", model_id or "replica-0")
        digest = ReplicaKVDigestV3.from_page_hashes(
            rep_id,
            hashes,
            epoch=kv_digest_epoch_box[0],
            created_at=(time.time() if clock_fn is time.monotonic else clock_fn()),
            tier_mask=("hbm+ddr5" if tkv is not None else "hbm"),
        )
        return digest.to_dict()

    @app.post("/internal/kv-directory/ingest")
    async def ingest_kv_directory_digest(request: Request):
        auth_err = _check_admin_key(request, admin_api_key)
        if auth_err is not None:
            return auth_err
        body, body_err = await _parse_json_body(request, anthropic=False)
        if body_err is not None or body is None:
            return body_err
        try:
            digest = ReplicaKVDigestV3.from_dict(body)
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": str(exc)}},
            )
        accepted = kv_page_directory.ingest_digest(digest)
        return {"accepted": accepted, "replica_id": digest.replica_id, "epoch": digest.epoch}

    @app.post("/internal/kv-directory/rank")
    async def rank_kv_donors(request: Request):
        auth_err = _check_admin_key(request, admin_api_key)
        if auth_err is not None:
            return auth_err
        body, body_err = await _parse_json_body(request)
        if body_err is not None or body is None:
            return body_err
        hashes = body.get("page_hashes")
        excludes = body.get("exclude_replicas", [])
        healthy = body.get("healthy_replicas")
        if not isinstance(hashes, list) or any(not isinstance(value, str) for value in hashes):
            return _invalid_request("page_hashes must be a list of hex strings")
        for field_name, values in (("exclude_replicas", excludes), ("healthy_replicas", healthy)):
            if values is None and field_name == "healthy_replicas":
                continue
            if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
                return _invalid_request(f"{field_name} must be a list of replica IDs")
        try:
            candidates = await asyncio.to_thread(
                kv_page_directory.rank_donor_replicas,
                [bytes.fromhex(value) for value in hashes],
                exclude_replicas=excludes,
                healthy_replicas=healthy,
                min_contiguous_pages=body.get("min_contiguous_pages", 1),
            )
        except (TypeError, ValueError) as exc:
            return _invalid_request(str(exc))
        return {"candidates": [asdict(candidate) for candidate in candidates]}

    @app.post("/internal/kv-handoff/negotiate")
    async def kv_handoff_negotiate(request: Request):
        auth_err = _check_admin_key(request, admin_api_key)
        if auth_err is not None:
            return auth_err
        if kv_handoff is None:
            return JSONResponse(
                status_code=503,
                content={"error": {"message": "KV handoff endpoint not enabled on this replica"}},
            )
        body, body_err = await _parse_json_body(request, anthropic=False)
        if body_err is not None or body is None:
            return body_err
        raw_hashes = body.get("page_hashes")
        if not isinstance(raw_hashes, list):
            return JSONResponse(
                status_code=400,
                content={"error": {"message": "page_hashes must be a list of hex strings"}},
            )
        try:
            cand = [bytes.fromhex(str(h)) for h in raw_hashes]
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"message": f"Invalid hex page hash: {exc}"}},
            )
        raw_kv_format = body.get("kv_format")
        if raw_kv_format is not None and not isinstance(raw_kv_format, dict):
            return JSONResponse(
                status_code=400,
                content={"error": {"message": "kv_format must be a JSON object when provided"}},
            )
        try:
            missing = kv_handoff.filter_missing_page_hashes(cand, source_kv_format=raw_kv_format)
        except ValueError as exc:
            return JSONResponse(
                status_code=409,
                content={"error": {"message": str(exc)}},
            )
        return {
            "missing_page_hashes": [h.hex() for h in missing],
            "kv_format": dict(kv_handoff.tiered_kv.kv_descriptor),
        }

    @app.post("/internal/kv-handoff/import")
    async def kv_handoff_import(request: Request):
        auth_err = _check_admin_key(request, admin_api_key)
        if auth_err is not None:
            return auth_err
        if kv_handoff is None:
            return JSONResponse(
                status_code=503,
                content={"error": {"message": "KV handoff endpoint not enabled on this replica"}},
            )
        raw_bundle = await request.body()
        try:
            res = await asyncio.to_thread(kv_handoff.import_handoff_bundle, raw_bundle)
        except PermissionError as exc:
            return JSONResponse(status_code=403, content={"error": {"message": str(exc)}})
        except (ValueError, RuntimeError) as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        return res

    @app.get("/v1/models")
    async def list_models(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        return {
            "object": "list",
            "data": [
                {
                    "id": model_id,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "torad-labs",
                    "context_window": eff_advertised_context,
                }
            ],
        }

    sse_heartbeat_s = eff_sse_heartbeat_s
    app.state.sse_heartbeat_s = sse_heartbeat_s

    async def _parse_json_body(
        request: Request, *, anthropic: bool = False
    ) -> Tuple[Optional[dict[str, Any]], Optional[JSONResponse]]:
        limit = _max_body_bytes()
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > limit:
                    return None, _request_body_too_large(int(content_length), limit, anthropic=anthropic)
            except ValueError:
                pass
        try:
            raw_bytes = await request.body()
            if len(raw_bytes) > limit:
                return None, _request_body_too_large(len(raw_bytes), limit, anthropic=anthropic)
            if len(raw_bytes) >= 32768:
                body = await asyncio.to_thread(json.loads, raw_bytes)
            else:
                body = json.loads(raw_bytes)
        except Exception as exc:
            return None, _invalid_request(f"Invalid JSON body: {exc}", anthropic=anthropic)
        if not isinstance(body, dict):
            return None, _invalid_request("Request body must be a JSON object", anthropic=anthropic)
        return body, None

    def _scheduler_is_alive() -> bool:
        th = getattr(scheduler, "_thread", None)
        return True if th is None else bool(th.is_alive())

    def _maybe_coalesce_ready_backlog(
        first_item: dict[str, Any],
        out_q: Any,
        seen_first_box: list[bool],
    ) -> dict[str, Any]:
        if first_item.get("done") or "error" in first_item or first_item.get("tool_calls"):
            return first_item
        if not seen_first_box[0]:
            seen_first_box[0] = True
            return first_item
        aq = getattr(out_q, "_aq", None)
        raw_dq = getattr(aq, "_queue", None) if (aq is not None and getattr(out_q, "_async_active", False)) else None
        if raw_dq is None or len(raw_dq) < 2:
            return first_item
        merged = first_item
        for _ in range(7):
            if not raw_dq:
                break
            nxt = raw_dq[0]
            if not isinstance(nxt, dict) or nxt.get("done") or "error" in nxt or nxt.get("tool_calls"):
                break
            if "\n" in (merged.get("content") or ""):
                break
            try:
                cand = merge_stream_delta_dicts(merged, nxt)
            except ValueError:
                break
            aq.get_nowait()
            merged = cand
            sse_coalesce_Counter[0] += 1
        return merged

    def _maybe_observe_autopin(
        messages: list[dict[str, Any]],
        tools: Any,
        reasoning_effort: Any,
        out_toks: list[int],
    ) -> None:
        try:
            cand = auto_pin_detector.observe(
                messages,
                tools=tools,
                prompt_tokens=out_toks,
                reasoning_effort=reasoning_effort,
            )
            if cand is None:
                return
            enqueue_fn = getattr(scheduler, "enqueue_auto_pin", None)
            if callable(enqueue_fn):
                enqueue_fn(list(cand.token_ids), name=cand.name)
                return
            eng_pc = getattr(getattr(scheduler, "engine", None), "prefix_cache", None)
            if isinstance(eng_pc, TurnAwarePrefixCacheV3):
                ps = eng_pc.page_size
                aligned_n = (len(cand.token_ids) // ps) * ps
                if aligned_n >= ps:
                    try:
                        eng_pc.pin_prefix(cand.token_ids[:aligned_n], name=cand.name)
                    except KeyError:
                        auto_pin_detector.unmark_pinned(cand.prefix_hash)
        except Exception:
            pass

    def _render_and_encode_plan(
        messages: list[dict[str, Any]],
        tools: Any,
        reasoning_effort: Any,
        *,
        venc: Optional[Any] = None,
    ) -> TurnEncodingPlan:
        eff_venc = _active_vision_encoder() if venc is None else venc
        if _end_sampling_tid is not None:
            return turn_token_cache.encode_with_continuity(
                tokenizer,
                messages,
                tools=tools,
                reasoning_effort=reasoning_effort,
                vision_encoder=eff_venc,
            )
        has_mm = any(isinstance(m.get("content"), list) for m in messages)
        if has_mm:
            toks_mm, spans_mm = _render_multimodal_messages_segment(
                messages,
                0,
                tools=tools,
                reasoning_effort=reasoning_effort,
                encode_text_fn=lambda s: list(tokenizer.encode(s, add_special_tokens=False).ids),
                vision_encoder=eff_venc,
            )
            eff_mm = toks_mm if toks_mm else [0]
            return TurnEncodingPlan(eff_mm, vision_spans=spans_mm, plain_tokens=eff_mm)
        prompt_str = render_inkling2_prompt(messages, tools=tools, reasoning_effort=reasoning_effort)
        raw_ids = tokenizer.encode(prompt_str, add_special_tokens=False).ids
        plain_ids = raw_ids if type(raw_ids) is list else list(raw_ids)
        eff_ids = plain_ids if plain_ids else [0]
        return TurnEncodingPlan(eff_ids, plain_tokens=eff_ids)

    def _render_and_encode(
        messages: list[dict[str, Any]],
        tools: Any,
        reasoning_effort: Any,
    ) -> TurnEncodingPlan:
        return _render_and_encode_plan(messages, tools, reasoning_effort)

    def _warm_prefix_tokens(tokens: Any) -> int:
        """Tokens of `tokens` the engine already holds in a parked/pinned KV entry (read-only)."""
        pc = getattr(getattr(scheduler, "engine", None), "prefix_cache", None)
        estimate = getattr(pc, "estimate_parked_match_tokens", None)
        if not callable(estimate):
            return 0
        return int(estimate(tokens))

    def _render_and_encode_guarded(
        messages: list[dict[str, Any]],
        tools: Any,
        reasoning_effort: Any,
    ) -> Tuple[list[dict[str, Any]], list[int], TurnEncodingPlan, Optional[Tuple[bytes, ...]]]:
        """Encode prompt off-loop; materialize plain `list[int]` & KV page hashes in worker thread."""
        eff_messages = messages
        is_compact = is_compaction_request(messages)
        if is_compact:
            try:
                accel = proactive_compactor.accelerate_compaction_request(
                    messages,
                    encode_fn=lambda ms: _render_and_encode(list(ms), tools, reasoning_effort),
                    matched_tokens_fn=_warm_prefix_tokens,
                )
                if accel.accelerated:
                    eff_messages = accel.messages
            except Exception:
                eff_messages = messages
        elif len(messages) >= 4 and bool(getattr(block_deduplicator, "_enabled", False)):
            try:
                dedup = block_deduplicator.deduplicate_messages(messages)
                if dedup.deduped:
                    eff_messages = dedup.messages
            except Exception:
                eff_messages = messages
        fit = fit_compaction_messages_to_budget(
            eff_messages,
            encode_fn=lambda ms: _render_and_encode_plan(list(ms), tools, reasoning_effort),
            max_context=max_context,
        )
        final_plan = (
            fit.prompt_tokens
            if isinstance(fit.prompt_tokens, TurnEncodingPlan)
            else TurnEncodingPlan(fit.prompt_tokens)
        )
        plain_tokens = final_plan.as_plain_list()
        if fit.trimmed_messages > 0:
            compaction_self_heals_box[0] += 1
            try:
                flight_recorder.record(
                    "compaction_guard",
                    overrun_trim=True,
                    trimmed_messages=int(fit.trimmed_messages),
                    trimmed_tokens=max(0, int(fit.original_tokens) - len(plain_tokens)),
                    action="overrun_trim",
                    reason="overrun",
                )
            except Exception:
                pass
            print(
                f"[torad-tpu-serve] Self-healed compaction overflow: trimmed {fit.trimmed_messages} "
                f"trailing messages, history prefix unchanged ({fit.original_tokens:,} -> {len(plain_tokens):,} tokens, "
                f"max_context={max_context:,})",
                file=sys.stderr,
                flush=True,
            )
        elif (
            not is_compact
            and proactive_compactor.prewarm_worker_active
            and len(plain_tokens) >= int(proactive_compactor.advertised_context * proactive_compactor.soft_watermark_ratio)
        ):
            try:
                proactive_compactor.maybe_plan_prewarm(
                    fit.messages, prompt_tokens=len(plain_tokens)
                )
            except Exception:
                pass
        hash_source: Any = (
            final_plan.token_array
            if (
                final_plan.token_array is not None
                and int(final_plan.token_array.shape[0]) == len(plain_tokens)
            )
            else plain_tokens
        )
        page_hashes: Optional[Tuple[bytes, ...]] = (
            tuple(compute_page_hashes(hash_source))
            if len(plain_tokens) >= BLOCKSPEC_PAGE_SIZE
            else None
        )
        return fit.messages, plain_tokens, final_plan, page_hashes

    def _strip_internal_tool_keys(tc: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in tc.items() if k != "index" and not k.startswith("_")}

    def _tool_calls_valid_for_continuity(tool_calls: Sequence[dict[str, Any]]) -> bool:
        for tc in tool_calls:
            if not isinstance(tc, dict) or bool(tc.get("_invalid_tool_json")):
                return False
            fn = tc.get("function")
            if not isinstance(fn, dict) or not str(fn.get("name") or "").strip():
                return False
            raw_args = fn.get("arguments")
            if raw_args is None or raw_args == "":
                continue
            if isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args)
                except (TypeError, ValueError):
                    return False
                if not isinstance(parsed, dict):
                    return False
            elif not isinstance(raw_args, dict):
                return False
        return True

    def _maybe_record_turn_tokens(
        messages: list[dict[str, Any]],
        tools: Any,
        reasoning_effort: Any,
        prompt_tokens: list[int],
        reason_parts: list[str],
        content_parts: list[str],
        tool_calls: list[dict[str, Any]],
        finish_reason: str,
        gen_before_eos: Any,
        stopped_tid: Any = None,
        *,
        precomputed_input_digest: Optional[bytes] = None,
        vision_spans: Sequence[Any] = (),
    ) -> None:
        if (
            _end_sampling_tid is None
            or gen_before_eos is None
            or finish_reason not in ("stop", "tool_calls")
            or (stopped_tid is not None and int(stopped_tid) != _end_sampling_tid)
        ):
            return
        if tool_calls and not _tool_calls_valid_for_continuity(tool_calls):
            return
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(content_parts) if content_parts else (None if tool_calls else ""),
        }
        if reason_parts:
            assistant_msg["reasoning_content"] = "".join(reason_parts)
        if tool_calls:
            assistant_msg["tool_calls"] = [
                _strip_internal_tool_keys(tc) for tc in tool_calls
            ]
        turn_token_cache.record_completed_turn(
            messages,
            assistant_msg,
            prompt_tokens,
            gen_before_eos,
            _end_sampling_tid,
            tools=tools,
            reasoning_effort=reasoning_effort,
            precomputed_input_digest=precomputed_input_digest,
            vision_spans=vision_spans,
        )

    try:
        submit_parameters = inspect.signature(getattr(scheduler, "submit", None)).parameters
    except (ValueError, TypeError):
        submit_parameters = {}
    submit_keywords = {
        name
        for name, parameter in submit_parameters.items()
        if parameter.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    submit_accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in submit_parameters.values()
    )

    def _sampling_submission_args(sampling: Any, logit_bias_plan: Any) -> dict[str, Any]:
        options: dict[str, Any] = {}
        modifiers = {
            name: getattr(sampling, name)
            for name, default in (
                ("top_k", 0),
                ("min_p", 0.0),
                ("frequency_penalty", 0.0),
                ("presence_penalty", 0.0),
                ("repetition_penalty", 1.0),
            )
            if getattr(sampling, name) != default
        }
        if modifiers or logit_bias_plan is not None:
            if "parsed_sampling" in submit_keywords:
                options["parsed_sampling"] = sampling
            elif "sampling_params" in submit_keywords:
                options["sampling_params"] = sampling
            elif submit_accepts_kwargs:
                options["parsed_sampling"] = sampling
            elif modifiers.keys() <= submit_keywords:
                options.update(modifiers)
            else:
                raise ValueError("The active scheduler does not support the requested sampling modifiers.")

        if logit_bias_plan is not None:
            if "logit_bias_plan" in submit_keywords or submit_accepts_kwargs:
                options["logit_bias_plan"] = logit_bias_plan
            elif "logit_bias" in submit_keywords:
                options["logit_bias"] = sampling.logit_bias
            elif not ("parsed_sampling" in options or "sampling_params" in options):
                raise ValueError("The active scheduler does not support logit_bias.")
        return options

    def _extract_request_deadline(headers: Any) -> Any:
        if headers is not None:
            folded = {k.lower(): v for k, v in headers.items() if isinstance(k, str)}
            if "x-torad-budget-ms" in folded and "x-torad-remaining-budget-ms" not in folded:
                folded["x-torad-remaining-budget-ms"] = folded["x-torad-budget-ms"]
                return deadline_propagator.extract_budget(folded)
        return deadline_propagator.extract_budget(headers)

    def _prefill_budget_error(deadline: Any, *, anthropic: bool = False) -> Optional[JSONResponse]:
        if deadline.source == "default":
            return None
        # Only reject at ingress when the deadline has already expired, or when the caller
        # explicitly opted into strict Torad budget gating (`x-torad-remaining-budget-ms`).
        if deadline.source != "torad_budget_ms" and deadline_propagator.remaining_seconds(deadline) > 0.0:
            return None
        viability = deadline_propagator.evaluate_prefill_viability(
            deadline, uncached_tokens=0, queued_prefill_tokens_ahead=0,
        )
        if viability.viable:
            return None
        error = {
            "type": "overloaded_error" if anthropic else "timeout_error",
            "code": viability.reason,
            "message": "Not enough time remains for prefill.",
        }
        return JSONResponse(
            status_code=504,
            content={"type": "error", "error": error} if anthropic else {"error": error},
        )

    def _make_deadline_gate(
        deadline: Any, loop: asyncio.AbstractEventLoop, *, wait_on_stream: bool = False
    ) -> Tuple[dict[str, Any], Optional[asyncio.Future[Optional[str]]]]:
        # Never block `StreamingResponse` (`200 OK` + initial SSE + `: keepalive\n\n`) or
        # convert SDK socket-idle headers (`x-stainless-timeout`, `x-request-timeout-s`) into
        # mid-flight wall-clock kills while the client connection is still open.
        if deadline.source != "torad_budget_ms":
            return {}, None
        if not ("prefill_viability_check" in submit_keywords or submit_accepts_kwargs):
            return {}, None
        admitted_fut: Optional[asyncio.Future[Optional[str]]] = (
            loop.create_future()
            if (wait_on_stream and isinstance(scheduler, AsyncLiveTPUv3Scheduler) and _scheduler_is_alive())
            else None
        )

        def _resolve_admitted(val: Optional[str]) -> None:
            if admitted_fut is not None and not admitted_fut.done():
                admitted_fut.set_result(val)

        def _notify_admitted(val: Optional[str]) -> None:
            if admitted_fut is None:
                return
            try:
                loop.call_soon_threadsafe(_resolve_admitted, val)
            except RuntimeError:
                pass

        def _check_viability(uncached_tokens: int) -> Optional[str]:
            if uncached_tokens < 0:
                _notify_admitted(None)
                return None
            verdict = deadline_propagator.evaluate_prefill_viability(
                deadline, uncached_tokens=uncached_tokens, queued_prefill_tokens_ahead=0,
            )
            reason = None if verdict.viable else verdict.reason
            _notify_admitted(reason)
            return reason

        return {"prefill_viability_check": _check_viability}, admitted_fut

    async def _await_stream_admission(
        call: Any,
        deadline: Any,
        admitted_fut: Optional[asyncio.Future[Optional[str]]],
        *,
        anthropic: bool = False,
    ) -> Optional[Response]:
        if admitted_fut is None:
            return None
        wait_s = deadline_propagator.remaining_seconds(deadline)
        if deadline.source != "torad_budget_ms":
            wait_s = max(0.0, wait_s - deadline.network_margin_s)
        req_obj = getattr(call, "request", None)
        recv_fn = getattr(req_obj, "receive", None)

        admit_task = asyncio.ensure_future(asyncio.shield(admitted_fut))
        disc_task = asyncio.create_task(_wait_client_disconnect(recv_fn)) if callable(recv_fn) else None
        wait_set = {admit_task, disc_task} if disc_task is not None else {admit_task}
        try:
            done_set, _ = await asyncio.wait(
                wait_set, timeout=wait_s, return_when=asyncio.FIRST_COMPLETED
            )
            if disc_task is not None and disc_task in done_set and disc_task.exception() is None:
                call.record_error("client_disconnected")
                call.close()
                return Response(status_code=499)
            if admit_task in done_set:
                reject_reason = admit_task.result()
            else:
                reject_reason = "deadline_already_expired"
        finally:
            if disc_task is not None and not disc_task.done():
                disc_task.cancel()
                await asyncio.gather(disc_task, return_exceptions=True)
            if not admit_task.done():
                admit_task.cancel()
                await asyncio.gather(admit_task, return_exceptions=True)
        if reject_reason is None:
            return None
        call.record_error("deadline_exceeded")
        error = {
            "type": "overloaded_error" if anthropic else "timeout_error",
            "code": reject_reason,
            "message": "Not enough time remains for prefill.",
        }
        return JSONResponse(
            status_code=504,
            content={"type": "error", "error": error} if anthropic else {"error": error},
            headers=dict(call.response_headers),
        )

    def _scheduler_error_response(
        call: Any, item: dict[str, Any], *, anthropic: bool = False
    ) -> JSONResponse:
        if item.get("http_status") == 503:
            call.record_error("overloaded", item=item)
            err = {
                "type": "overloaded_error" if anthropic else "server_error",
                "code": item.get("error_code") or "overloaded",
                "message": item["error"],
            }
            return JSONResponse(
                status_code=503,
                content={"type": "error", "error": err} if anthropic else {"error": err},
                headers=dict(call.response_headers),
            )
        if item.get("http_status") == 504:
            call.record_error("deadline_exceeded", item=item)
            err = {
                "type": "overloaded_error" if anthropic else "timeout_error",
                "code": item.get("error_code") or "insufficient_budget_for_prefill",
                "message": item["error"],
            }
            return JSONResponse(
                status_code=504,
                content={"type": "error", "error": err} if anthropic else {"error": err},
                headers=dict(call.response_headers),
            )
        call.record_error("scheduler_error", item=item)
        if anthropic:
            return JSONResponse(
                status_code=500,
                content={"type": "error", "error": {"type": "api_error", "message": item["error"]}},
            )
        return JSONResponse(status_code=500, content={"error": {"message": item["error"]}})

    def _pop_chat_admission() -> None:
        decision = qos_admission_queue.pop_next()
        if decision is not None and not decision.ticket.payload.done():
            decision.ticket.payload.set_result(None)

    async def _wait_chat_admission(
        loop: Any, tenant_id: str, qos_tier: str, prompt_size: int, *, deadline: Any = None
    ) -> None:
        ticket_id = uuid.uuid4().hex
        ready = loop.create_future()
        qos_admission_queue.enqueue(
            ticket_id, tenant_id, qos_tier=qos_tier, uncached_tokens=max(1, prompt_size), payload=ready,
        )
        loop.call_soon(_pop_chat_admission)
        try:
            if deadline is not None:
                wait_s = deadline_propagator.remaining_seconds(deadline)
                if wait_s <= 0.0:
                    raise TimeoutError("deadline_already_expired")
                await asyncio.wait_for(asyncio.shield(ready), timeout=wait_s)
            else:
                await asyncio.shield(ready)
        finally:
            if not ready.done():
                qos_admission_queue.cancel(ticket_id)

    def _prepend_instruction(messages: list[dict[str, Any]], hint: Optional[str]) -> list[dict[str, Any]]:
        if not hint:
            return messages
        if messages and messages[0].get("role") == "system":
            return [
                {
                    **messages[0],
                    "content": f"{messages[0].get('content') or ''}\n\n{hint}".strip(),
                },
                *messages[1:],
            ]
        return [{"role": "system", "content": hint}, *messages]

    class _GenerationCall:
        """Own one request's cancellation, quota reservation, coalescer, and replay lease."""

        def __init__(
            self,
            tenant_id: str,
            qos_tier: str,
            *,
            headers: Any = None,
            request: Optional[Request] = None,
            request_state: Any = None,
            large_body: bool = False,
            track_activity: bool = True,
            enforce_rate_limits: bool = True,
        ) -> None:
            self.tenant_id = tenant_id
            self.client = resolve_client_tag(headers, tenant_id)
            self.qos_tier = qos_tier
            self.headers = headers if headers is not None else {}
            self.request = request
            self.request_state = request_state
            self.large_body = large_body
            self.track_activity = track_activity
            self.enforce_rate_limits = enforce_rate_limits
            self._clock = clock_fn
            self.t0 = float(clock_fn())
            self.cancelled = threading.Event()
            self._error_code: Optional[str] = None
            self.reservation_id: Optional[str] = None
            self.response_headers: dict[str, str] = {}
            self.idem_lease: Optional[IdempotencyAcquireResultV3] = None
            self.sse_stream_buf: Optional[Any] = None
            self.request_id: str = ""
            self.prompt_tokens: int = 0
            self.cached_tokens: int = 0
            self.device_prefilled_tokens: int = 0
            self.decoded_tokens: int = 0
            self.output_tokens: int = 0
            self.accounting: Optional[dict[str, Any]] = None
            self.span: Optional[_SLOSpan] = None
            self.activity_entered: bool = False
            self._ever_entered_activity: bool = False
            self._accounting_recorded: bool = False
            self._idempotency_replayed: bool = False
            self.closed: bool = False

        def elapsed_ms(self) -> float:
            return max(0.0, (float(self._clock()) - self.t0) * 1000.0)

        def record_error(self, code: str, *, item: Optional[dict[str, Any]] = None) -> None:
            if self._error_code is None:
                self._error_code = code
            if self.request_state is not None:
                self.request_state.inference_error = code
            if isinstance(item, dict):
                acct = item.get("request_accounting")
                if isinstance(acct, dict):
                    self.accounting = acct
                if item.get("prompt_tokens") is not None:
                    self.prompt_tokens = max(self.prompt_tokens, max(0, int(item["prompt_tokens"])))
                if item.get("cached_tokens") is not None:
                    self.cached_tokens = max(self.cached_tokens, max(0, int(item["cached_tokens"])))
                if item.get("completion_tokens") is not None:
                    self.output_tokens = max(self.output_tokens, max(0, int(item["completion_tokens"])))
                if item.get("device_prefilled_tokens") is not None:
                    self.device_prefilled_tokens = max(
                        self.device_prefilled_tokens, max(0, int(item["device_prefilled_tokens"]))
                    )
                elif item.get("done"):
                    self.device_prefilled_tokens = max(
                        self.device_prefilled_tokens, max(0, self.prompt_tokens - self.cached_tokens)
                    )

        def reserve(
            self, prompt_tokens_count: int, max_output_tokens: int, *, anthropic: bool = False
        ) -> Optional[JSONResponse]:
            has_ovr_fn = getattr(rate_limiter, "has_override", None)
            has_ovr = (
                bool(has_ovr_fn(self.tenant_id))
                if callable(has_ovr_fn)
                else (self.tenant_id in getattr(rate_limiter, "_overrides", ()))
            )
            if not self.enforce_rate_limits or not (_enforce_rate_limits or has_ovr):
                return None
            decision = rate_limiter.check_and_reserve(
                self.tenant_id,
                qos_tier=self.qos_tier,
                uncached_input_tokens=prompt_tokens_count,
                cached_input_tokens=0,
                reserved_output_tokens=min(max(1, max_output_tokens), 1024),
            )
            rate_headers = (
                rate_limiter.format_anthropic_headers(decision)
                if anthropic
                else rate_limiter.format_openai_headers(decision)
            )
            self.response_headers.update(rate_headers)
            if decision.allowed:
                self.reservation_id = decision.reservation_id
                return None
            retry = next((v for k, v in rate_headers.items() if k.lower() == "retry-after"), "1")
            error: dict[str, Any] = {
                "type": "rate_limit_error",
                "message": f"Rate limit exceeded on {decision.limiting_dimension}; retry after {retry}s.",
            }
            if anthropic:
                payload: dict[str, Any] = {"type": "error", "error": error}
            else:
                error["code"] = "rate_limit_exceeded"
                payload = {"error": error}
            return JSONResponse(status_code=429, headers=dict(self.response_headers), content=payload)

        def begin_execution(self) -> _SLOSpan:
            if self.span is None:
                self.span = _SLOSpan(
                    self.tenant_id,
                    slo_recorder,
                    clock_fn,
                    flight_recorder=flight_recorder,
                    qos_shaper=qos_shaper,
                    quota_ledger=quota_ledger,
                    prompt_cache_savings=prompt_cache_savings,
                    qos_tier=self.qos_tier,
                )
                if self.request_state is not None:
                    self.request_state.inference_span = self.span
            if self.track_activity and not self.activity_entered:
                activity.enter()
                self.activity_entered = True
                self._ever_entered_activity = True
            return self.span

        def bind_request(self, request_id: str, prompt_len: int) -> None:
            self.request_id = str(request_id)
            self.prompt_tokens = max(0, int(prompt_len))
            if self.span is not None:
                self.span.bind_request(request_id, prompt_len)

        def submit(
            self,
            prompt_tokens: list[int],
            *,
            vision_spans: Sequence[Any] = (),
            precomputed_page_hashes: Optional[Tuple[bytes, ...]] = None,
            **kwargs: Any,
        ) -> Tuple[str, Any]:
            self.begin_execution()
            if submit_accepts_kwargs or "background" in submit_keywords:
                kwargs["background"] = self.qos_tier == "background"
            if vision_spans and (submit_accepts_kwargs or "vision_spans" in submit_keywords):
                kwargs["vision_spans"] = tuple(vision_spans)
            if precomputed_page_hashes is not None and (
                submit_accepts_kwargs or "precomputed_page_hashes" in submit_keywords
            ):
                kwargs["precomputed_page_hashes"] = precomputed_page_hashes
            request_id, out_q = scheduler.submit(
                prompt_tokens, tenant_id=self.tenant_id, cancelled=self.cancelled, **kwargs,
            )
            self.bind_request(request_id, len(prompt_tokens))
            return request_id, out_q

        def open_sse_coalescer(self) -> Any:
            buf = sse_coalescer_policy.open_stream()
            self.sse_stream_buf = buf
            return buf

        def on_chunk(self) -> None:
            _last_token_monotonic[0] = float(clock_fn())
            if self.span is not None:
                self.span.on_chunk()

        def _fetch_scheduler_accounting(self) -> Optional[dict[str, Any]]:
            if self.accounting is not None:
                return self.accounting
            if not self.request_id:
                return None
            pop_fn = getattr(scheduler, "pop_request_accounting", None)
            if callable(pop_fn):
                try:
                    acct = pop_fn(self.request_id)
                    if isinstance(acct, dict):
                        self.accounting = acct
                        return acct
                except Exception:
                    pass
            return None

        def finish(
            self,
            *,
            prompt_tokens: int,
            cached_tokens: int,
            completion_tokens: int,
            finish_reason: str,
            accounting: Optional[dict[str, Any]] = None,
        ) -> None:
            try:
                _observe_dspark_window()
            except Exception:
                pass
            if isinstance(accounting, dict):
                self.accounting = accounting
            acct = self._fetch_scheduler_accounting() or {}
            p_toks = max(0, int(prompt_tokens))
            c_toks = max(0, int(cached_tokens))
            comp = max(0, int(completion_tokens))
            dev_pf = (
                max(0, int(acct["device_prefilled_tokens"]))
                if "device_prefilled_tokens" in acct
                else max(0, p_toks - c_toks)
            )
            dec_toks = (
                max(comp, int(acct["decoded_tokens"]))
                if "decoded_tokens" in acct
                else comp
            )
            self.prompt_tokens = p_toks
            self.cached_tokens = c_toks
            self.device_prefilled_tokens = dev_pf
            self.decoded_tokens = dec_toks
            self.output_tokens = comp
            if self.output_tokens > 0 and _last_token_monotonic[0] is None:
                _last_token_monotonic[0] = float(clock_fn())
            if self.span is not None:
                self.span.finish(
                    prompt_tokens=p_toks,
                    cached_tokens=c_toks,
                    completion_tokens=comp,
                    finish_reason=finish_reason,
                    device_prefilled_tokens=dev_pf,
                    is_error=False,
                )
            if not self._accounting_recorded:
                self._accounting_recorded = True
                client_counters.record(
                    self.client,
                    prompt_tokens=p_toks,
                    cached_tokens=c_toks,
                    device_prefilled_tokens=dev_pf,
                    decoded_tokens=dec_toks,
                    is_error=False,
                )

        def _finalize_error_accounting(self) -> None:
            if self._accounting_recorded or self._idempotency_replayed:
                return
            self._accounting_recorded = True
            try:
                _observe_dspark_window()
            except Exception:
                pass
            acct = self._fetch_scheduler_accounting() or {}
            p_toks = max(0, int(acct.get("prompt_tokens", self.prompt_tokens) or 0))
            c_toks = max(0, int(acct.get("cached_tokens", self.cached_tokens) or 0))
            dev_pf = max(0, int(acct.get("device_prefilled_tokens", self.device_prefilled_tokens) or 0))
            dec_toks = max(0, int(acct.get("decoded_tokens", self.output_tokens) or 0))
            err_code = (
                self._error_code
                or (str(acct["error_code"]) if acct.get("error_code") else None)
                or ("client_disconnected" if self.cancelled.is_set() else "error")
            )
            if self._error_code is None:
                self._error_code = err_code
            self.prompt_tokens = p_toks
            self.cached_tokens = c_toks
            self.device_prefilled_tokens = dev_pf
            self.decoded_tokens = dec_toks
            if self.span is not None and not self.span.recorded:
                self.span.finish(
                    prompt_tokens=p_toks,
                    cached_tokens=c_toks,
                    completion_tokens=dec_toks,
                    finish_reason=f"error:{err_code}",
                    device_prefilled_tokens=dev_pf,
                    is_error=True,
                )
            if self.track_activity and not self._ever_entered_activity:
                activity.record_completed_without_enter()
                self._ever_entered_activity = True
            client_counters.record(
                self.client,
                prompt_tokens=p_toks,
                cached_tokens=c_toks,
                device_prefilled_tokens=dev_pf,
                decoded_tokens=dec_toks,
                is_error=True,
            )

        def incomplete_response(self, *, anthropic: bool = False) -> Optional[JSONResponse]:
            if self.span is None or self.span.recorded:
                return None
            self.record_error("generation_incomplete")
            payload: dict[str, Any] = {
                "error": {
                    "type": "overloaded_error" if anthropic else "server_error",
                    "message": "Generation ended without a terminal result.",
                }
            }
            if anthropic:
                payload["type"] = "error"
            return JSONResponse(status_code=503, content=payload, headers=dict(self.response_headers))

        def close(self) -> None:
            if self.closed:
                return
            self.closed = True
            self.cancelled.set()
            log = logging.getLogger(__name__)
            if not self._accounting_recorded and not self._idempotency_replayed:
                try:
                    self._finalize_error_accounting()
                except Exception:
                    log.exception("Could not finalize error accounting")
            if self.idem_lease is not None:
                lease, self.idem_lease = self.idem_lease, None
                try:
                    idempotency_registry.abort_inflight(lease.scoped_key_hash)
                except Exception:
                    log.exception("Could not release the idempotency lease")
            if self.reservation_id is not None:
                res_id, self.reservation_id = self.reservation_id, None
                try:
                    rate_limiter.reconcile_completion(
                        res_id, actual_output_tokens=self.output_tokens,
                    )
                except Exception:
                    log.exception("Could not reconcile the rate-limit reservation")
            if self.sse_stream_buf is not None:
                buf, self.sse_stream_buf = self.sse_stream_buf, None
                try:
                    buf.close()
                except Exception:
                    log.exception("Could not close SSE coalescer stream")
            if self.span is not None:
                try:
                    self.span.release()
                except Exception:
                    log.exception("Could not release generation telemetry")
            if self.activity_entered:
                self.activity_entered = False
                try:
                    activity.exit()
                except Exception:
                    log.exception("Could not release the activity counter")
            if _request_log_enabled() and not self._idempotency_replayed:
                _log_request(self)

    async def _await_leader_lease(scoped_key_hash: str) -> Optional[IdempotencyAcquireResultV3]:
        wait_async = getattr(idempotency_registry, "wait_for_leader_async", None)
        cls_wait = getattr(type(idempotency_registry), "wait_for_leader", None)
        inst_wait = getattr(idempotency_registry, "wait_for_leader", None)
        sync_overridden = getattr(inst_wait, "__func__", inst_wait) is not cls_wait
        if callable(wait_async) and not sync_overridden:
            return await wait_async(scoped_key_hash)
        return await asyncio.to_thread(idempotency_registry.wait_for_leader, scoped_key_hash)

    async def _dispatch_generation(
        request: Request,
        body: dict[str, Any],
        generate: Callable[[dict[str, Any], _GenerationCall], Any],
        *,
        anthropic: bool = False,
    ) -> Any:
        tenant, qos = classify_qos_tier(request.headers, body)
        call = _GenerationCall(
            tenant,
            qos,
            headers=request.headers,
            request=request,
            request_state=getattr(request, "state", None),
            large_body=len(await request.body()) > 32 * 1024,
        )
        streaming = False

        def idem_error(status: int, message: str) -> JSONResponse:
            error: dict[str, Any] = {"error": {"type": "idempotency_error", "message": message}}
            if anthropic:
                error["type"] = "error"
            return JSONResponse(status_code=status, content=error)

        try:
            try:
                key = idempotency_registry.extract_idempotency_key(request.headers)
            except ValueError as exc:
                return _invalid_request(str(exc), anthropic=anthropic)
            if key is not None:
                if call.large_body:
                    acquisition = await asyncio.to_thread(
                        idempotency_registry.begin,
                        tenant,
                        key,
                        endpoint=request.url.path,
                        body=body,
                        is_stream=bool(body.get("stream")),
                    )
                else:
                    acquisition = idempotency_registry.begin(
                        tenant,
                        key,
                        endpoint=request.url.path,
                        body=body,
                        is_stream=bool(body.get("stream")),
                    )
                if acquisition.action == "conflict_payload_mismatch":
                    return idem_error(422, "Idempotency-Key reused with different request payload")
                if acquisition.action == "conflict_stream_in_flight":
                    return idem_error(409, "Streaming request with this Idempotency-Key is already in flight")
                if acquisition.action == "leader_execute":
                    call.idem_lease = acquisition
                else:
                    if acquisition.action == "follower_await":
                        # Preserve the exact _AcquiredKey handle so followers wait on the
                        # observed leader generation rather than a later replacement.
                        acquisition = await _await_leader_lease(acquisition.scoped_key_hash)
                    if acquisition is not None and acquisition.cached_response_bytes is not None:
                        call._idempotency_replayed = True
                        return Response(
                            content=acquisition.cached_response_bytes,
                            status_code=acquisition.cached_status_code or 200,
                            headers=acquisition.cached_headers,
                        )
                    return idem_error(409, "Concurrent leader execution aborted; retry request")

            if body.get("stream"):
                result = await generate(body, call)
            else:
                # A whole-body response would otherwise keep generating to max_tokens,
                # holding a slot, KV pages and the reservation for a client that left.
                result = await _run_until_client_disconnect(generate(body, call), request)
                if result is _CLIENT_GONE:
                    call.record_error("client_disconnected")
                    return Response(status_code=499)
            if isinstance(result, _GenerationStream):
                streaming = True
                return result
            if isinstance(result, Response) and result.status_code >= 400 and call._error_code is None:
                call.record_error(f"http_{result.status_code}")
            if call.idem_lease is not None or call.response_headers:
                if not isinstance(result, Response):
                    result = JSONResponse(content=result, headers=call.response_headers)
                if (
                    call.idem_lease is not None
                    and result.status_code < 400
                    and not call.cancelled.is_set()
                ):
                    idempotency_registry.complete_success(
                        call.idem_lease.scoped_key_hash,
                        status_code=result.status_code,
                        response_bytes=result.body,
                    )
                    call.idem_lease = None
            return result
        finally:
            if not streaming:
                call.close()

    async def _estimate_prompt(messages: Any, tools: Any, call: _GenerationCall) -> Any:
        if call.large_body:
            return await asyncio.to_thread(pretokenization_guard.estimate, messages, tools=tools)
        return pretokenization_guard.estimate(messages, tools=tools)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        if preempt_watcher.draining:
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "type": "server_error",
                        "code": "preempting_draining",
                        "message": "TPU node received Spot preemption notice and is draining; retry on replacement.",
                    }
                },
            )
        if numerical_canary is not None and not numerical_canary.healthy:
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "type": "server_error",
                        "code": "numerical_canary_unhealthy",
                        "message": "TPU node failed its numerical integrity check; retry on a healthy node.",
                    },
                },
            )
        body, body_err = await _parse_json_body(request, anthropic=False)
        if body_err is not None or body is None:
            return body_err
        return await _dispatch_generation(request, body, _generate_chat)

    async def _generate_chat(body: dict[str, Any], call: _GenerationCall) -> Any:
        stream = bool(body.get("stream", False))
        n_choices = body.get("n", 1)
        if type(n_choices) is not int or not 1 <= n_choices <= 8:
            return _invalid_request("n must be an integer between 1 and 8")
        if stream and n_choices != 1:
            return _invalid_request("n > 1 is not supported for streaming requests")
        try:
            thinking = body.get("thinking")
            if thinking is not None and not isinstance(thinking, dict):
                raise ValueError("thinking must be an object")
            output_cfg = body.get("output_config")
            if output_cfg is not None and not isinstance(output_cfg, dict):
                raise ValueError("output_config must be an object")
            reasoning_obj = body.get("reasoning")
            if reasoning_obj is not None and not isinstance(reasoning_obj, dict):
                raise ValueError("reasoning must be an object")
            from models.inkling2_small.serving.chat_format import (
                coerce_effort_value,
                extract_current_turn_output_config_effort,
                resolve_thinking_effort_from_obj,
            )

            thinking_eff = resolve_thinking_effort_from_obj(thinking)
            msg_oc_eff = extract_current_turn_output_config_effort(body.get("messages"))
            top_req_eff = coerce_effort_value(body.get("reasoning_effort"))
            top_oc_eff = coerce_effort_value((output_cfg or {}).get("effort"))
            top_reasoning_eff = coerce_effort_value((reasoning_obj or {}).get("effort"))
            if msg_oc_eff is not None:
                reasoning_effort: Any = msg_oc_eff
            elif top_req_eff is not None:
                reasoning_effort = top_req_eff
            elif thinking_eff == "none":
                reasoning_effort = "none"
            elif top_oc_eff is not None:
                reasoning_effort = top_oc_eff
            elif top_reasoning_eff is not None:
                reasoning_effort = top_reasoning_eff
            else:
                reasoning_effort = thinking_eff
            raw_max = (
                body.get("max_completion_tokens")
                if body.get("max_completion_tokens") is not None
                else body.get("max_tokens")
            )
            if isinstance(raw_max, bool):
                raise ValueError("max_tokens must be an integer")
            max_tokens = int(raw_max if raw_max is not None else 4096)
            if max_tokens < 1:
                raise ValueError("max_tokens must be positive")
            base_seed = body.get("seed", 0)
            if base_seed is None:
                base_seed = 0
            if n_choices > 1 and type(base_seed) is not int:
                raise ValueError("seed must be an integer")
            logit_bias_plan = (
                logit_bias_compiler.compile(body["logit_bias"])
                if body.get("logit_bias") is not None
                else None
            )
            deadline = _extract_request_deadline(call.headers)
        except (TypeError, ValueError, OverflowError) as exc:
            return _invalid_request(str(exc))

        raw_messages_c = body.get("messages")
        if raw_messages_c is None:
            raw_messages_c = []
        rf_plan_c = None
        if body.get("response_format") is not None:
            try:
                rf_plan_c = response_format_coordinator.resolve_openai_chat(body.get("response_format"))
            except (ResponseFormatValidationError, ValueError) as exc:
                return _invalid_request(str(exc))
        venc_c = _active_vision_encoder()

        def _prep_chat_messages() -> list[dict[str, Any]]:
            canon_c = message_canonicalizer.canonicalize_openai_messages(
                raw_messages_c,
                reject_non_text_modalities=False,
                non_text_placeholder="[{kind} omitted: TPU vision encoder not loaded yet]",
                preserve_multimodal_parts=True,
            )
            msgs_norm = _expand_multimodal_messages(list(canon_c.messages), vision_encoder=venc_c)
            verdict = tool_loop_breaker.evaluate_messages(msgs_norm)
            if verdict.action == "reject_runaway_loop":
                raise ValueError("Repeated tool calls are not making progress.")
            msgs_norm = tool_loop_breaker.apply_warning_if_needed(msgs_norm, verdict)
            if rf_plan_c is not None:
                msgs_norm = _prepend_instruction(msgs_norm, rf_plan_c.system_instruction_hint)
            return msgs_norm

        try:
            messages = await asyncio.to_thread(_prep_chat_messages)
        except (UnsupportedModalityError, ValueError) as exc:
            return _invalid_request(str(exc))
        tools = body.get("tools")
        if tools is not None and (not isinstance(tools, list) or any(not isinstance(tool, dict) for tool in tools)):
            return _invalid_request("tools must be a list of objects")
        tc_plan_c = None
        if body.get("tool_choice") is not None or body.get("parallel_tool_calls") is not None:
            try:
                tc_plan_c = tool_choice_governor.resolve_openai_chat(
                    tools,
                    body.get("tool_choice"),
                    parallel_tool_calls=(
                        True if body.get("parallel_tool_calls") is None else body.get("parallel_tool_calls")
                    ),
                )
            except (ToolChoiceConstraintError, ValueError) as exc:
                return _invalid_request(str(exc))
            tools = list(tc_plan_c.effective_tools) if tc_plan_c.effective_tools else None
        try:
            parsed_sampling = parse_request_sampling_params(
                body,
                default_temperature=default_temperature,
                default_top_p=default_top_p,
                vocab_size=max(_tok_vocab_n, 201_088),
            )
            sampling_args = _sampling_submission_args(parsed_sampling, logit_bias_plan)
        except ValueError as exc:
            return _invalid_request(str(exc))
        temperature = parsed_sampling.temperature
        top_p = parsed_sampling.top_p
        raw_stop = body.get("stop")
        stop_strings = (
            (raw_stop,)
            if isinstance(raw_stop, str)
            else tuple(str(s) for s in raw_stop)
            if isinstance(raw_stop, list)
            else ()
        )
        ignore_eos = bool(body.get("ignore_eos", False))

        pre_est = await _estimate_prompt(messages, tools, call)
        if _allow_early_pretoken_400 and pre_est.guaranteed_over_context:
            max_prompt = max(1, max_context - 1)
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "type": "exceed_context_size_error",
                        "code": "context_length_exceeded",
                        "n_prompt_tokens": pre_est.strict_lower_bound_tokens,
                        "n_ctx": max_context,
                        "message": (
                            f"This model's maximum context length is {max_context} tokens. "
                            f"However, your messages require at least {pre_est.strict_lower_bound_tokens} tokens "
                            f"(prompt is too long: >= {pre_est.strict_lower_bound_tokens} tokens > {max_prompt} maximum)."
                        ),
                    }
                },
            )

        try:
            messages, prompt_tokens, prompt_plan_c, page_hashes_c = await asyncio.to_thread(
                _render_and_encode_guarded, messages, tools, reasoning_effort
            )
        except CompactionBudgetExceeded as exc:
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "type": "exceed_context_size_error",
                        "code": "context_length_exceeded",
                        "n_prompt_tokens": exc.prompt_tokens,
                        "n_ctx": max_context,
                        "message": str(exc),
                    }
                },
            )
        vision_spans_c = prompt_plan_c.vision_spans
        input_digest_c = prompt_plan_c.last_message_digest
        if not pre_est.is_compaction:
            pretokenization_guard.observe_actual_encoding(pre_est, len(prompt_tokens))
        if len(prompt_tokens) >= max_context:
            max_prompt = max(1, max_context - 1)
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "type": "exceed_context_size_error",
                        "code": "context_length_exceeded",
                        "n_prompt_tokens": len(prompt_tokens),
                        "n_ctx": max_context,
                        "message": (
                            f"This model's maximum context length is {max_context} tokens. "
                            f"However, your messages resulted in {len(prompt_tokens)} tokens "
                            f"(prompt is too long: {len(prompt_tokens)} tokens > {max_prompt} maximum)."
                        ),
                    }
                },
            )

        max_tokens = min(max_tokens, max_context - len(prompt_tokens))
        advisory = compaction_advisor.evaluate(
            messages, prompt_tokens=len(prompt_tokens), reserved_output_tokens=max_tokens,
        )
        call.response_headers.update(compaction_advisor.format_advisory_headers(advisory))
        deadline_error = _prefill_budget_error(deadline)
        if deadline_error is not None:
            return deadline_error

        fork_plan = None
        branches = 1
        if n_choices > 1:
            free_slots, free_kv_pages, _ = _available_inference_capacity()
            try:
                fork_plan = fork_coordinator.plan_fork(
                    uuid.uuid4().hex,
                    len(prompt_tokens),
                    n=n_choices,
                    temperature=temperature,
                    free_slots=max(1, free_slots),
                    free_kv_pages=free_kv_pages,
                    max_completion_tokens=max_tokens,
                    base_seed=base_seed,
                )
            except BufferError as exc:
                return JSONResponse(status_code=503, content={"error": {"message": str(exc)}})
            branches = fork_plan.tpu_branches_to_run

        limited = call.reserve(len(prompt_tokens), max_tokens * branches)
        if limited is not None:
            return limited

        loop = asyncio.get_running_loop()
        sess_id = call.headers.get("x-torad-session-id") if call.headers is not None else None
        session_key = json.dumps((call.tenant_id, sess_id)) if sess_id else None

        def record_turn_completion(calls_done: list[dict[str, Any]], fin_r: str) -> None:
            if session_key is not None:
                think_time_predictor.record_turn_completed(
                    session_key,
                    tenant_id=call.tenant_id,
                    finish_reason=fin_r,
                    assistant_tool_names=[(c.get("function") or {}).get("name", "") for c in calls_done],
                )

        if session_key is not None:
            think_time_predictor.record_next_turn_arrived(session_key)

        call.begin_execution()

        deadline_args_c, admitted_fut_c = _make_deadline_gate(deadline, loop, wait_on_stream=stream)

        async def submit_chat_branch(branch: int) -> Tuple[str, Any]:
            await _wait_chat_admission(
                loop, call.tenant_id, call.qos_tier, len(prompt_tokens), deadline=deadline
            )
            opts = {**sampling_args, **(deadline_args_c if branch == 0 else _make_deadline_gate(deadline, loop)[0])}
            if fork_plan is not None and ("seed" in submit_keywords or submit_accepts_kwargs):
                opts["seed"] = fork_plan.branch_seeds[branch]
            if vision_spans_c and ("vision_spans" in submit_keywords or submit_accepts_kwargs):
                opts["vision_spans"] = vision_spans_c
            if page_hashes_c is not None and ("precomputed_page_hashes" in submit_keywords or submit_accepts_kwargs):
                opts["precomputed_page_hashes"] = page_hashes_c
            if "background" in submit_keywords or submit_accepts_kwargs:
                opts["background"] = call.qos_tier == "background"
            if ignore_eos and ("ignore_eos" in submit_keywords or submit_accepts_kwargs):
                opts["ignore_eos"] = True
            return scheduler.submit(
                prompt_tokens,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop_strings=stop_strings,
                loop=loop,
                cancelled=call.cancelled,
                tenant_id=call.tenant_id,
                **opts,
            )

        try:
            req_id, out_q = await submit_chat_branch(0)
        except BufferError:
            return JSONResponse(status_code=503, content={"error": {"message": "Admission queue is full."}})
        except TimeoutError:
            call.record_error("deadline_exceeded")
            return JSONResponse(
                status_code=504,
                content={
                    "error": {
                        "type": "timeout_error",
                        "code": "deadline_already_expired",
                        "message": "Request deadline expired while waiting for admission.",
                    }
                },
                headers=dict(call.response_headers),
            )
        call.bind_request(req_id, len(prompt_tokens))
        await asyncio.to_thread(_maybe_observe_autopin, messages, tools, reasoning_effort, prompt_tokens)
        created = int(time.time())

        if stream:
            stream_deadline_err = await _await_stream_admission(call, deadline, admitted_fut_c)
            if stream_deadline_err is not None:
                return stream_deadline_err
            sse_buf = call.open_sse_coalescer()

            async def _sse_gen() -> AsyncIterator[bytes]:
                pending_get: Optional[asyncio.Task[Any]] = None
                s_reason: list[str] = []
                s_content: list[str] = []
                s_tcs: list[dict[str, Any]] = []

                def encode_delta(delta: dict[str, Any]) -> bytes:
                    chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                    return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")

                def encode_flush(frame: Any) -> bytes:
                    delta: dict[str, Any] = {}
                    if frame.reasoning_delta:
                        delta["reasoning_content"] = frame.reasoning_delta
                    if frame.text_delta:
                        delta["content"] = frame.text_delta
                    return encode_delta(delta)

                flush_deadline: Optional[float] = None
                try:
                    first_chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n".encode("utf-8")

                    while True:
                        if pending_get is None:
                            pending_get = asyncio.ensure_future(aget_stream_item(out_q, loop))
                        wait_s = sse_heartbeat_s
                        if flush_deadline is not None:
                            wait_s = min(wait_s, max(0.0, flush_deadline - loop.time()))
                        done_set, _ = await asyncio.wait({pending_get}, timeout=wait_s)
                        if not done_set:
                            if flush_deadline is not None:
                                frame = sse_buf.flush_immediate("timer")
                                flush_deadline = None
                                if frame is not None:
                                    yield encode_flush(frame)
                                continue
                            if not _scheduler_is_alive():
                                call.record_error("scheduler_stopped")
                                yield b'data: {"error":{"message":"Scheduler stopped"}}\n\n'
                                return
                            yield b": keepalive\n\n"
                            continue
                        item = pending_get.result()
                        pending_get = None
                        if item is None or "error" in item:
                            frame = sse_buf.flush_immediate("error")
                            if frame is not None:
                                yield encode_flush(frame)
                            err_code_c = (
                                "generation_incomplete"
                                if item is None
                                else str(item.get("error_code") or "scheduler_error")
                            )
                            call.record_error(err_code_c, item=item)
                            err_msg = "Generation ended without a terminal result." if item is None else item["error"]
                            evt = item if isinstance(item, dict) else {}
                            overloaded = _is_overloaded_error(http_status=evt.get("http_status"), code=str(evt.get("error_code") or ""))
                            chat_type = "overloaded_error" if overloaded else "api_error"
                            yield f"data: {json.dumps({'error': {'message': err_msg, 'type': chat_type}})}\n\n".encode("utf-8")
                            return
                        if item.get("done"):
                            frame = sse_buf.flush_immediate()
                            if frame is not None:
                                yield encode_flush(frame)
                            s_tcs, bad_tc = _finalize_stream_tool_calls(s_tcs, tools, item["finish_reason"], tool_call_healer)
                            if bad_tc:
                                call.record_error("tool_call_invalid", item=item)
                                bad_payload = {
                                    "error": {
                                        "message": "Assistant produced invalid tool-call arguments.",
                                        "type": "api_error",
                                        "code": "invalid_tool_call",
                                    }
                                }
                                yield f"data: {json.dumps(bad_payload, ensure_ascii=False)}\n\n".encode("utf-8")
                                return
                            record_turn_completion(s_tcs, item["finish_reason"])
                            await asyncio.to_thread(
                                partial(
                                    _maybe_record_turn_tokens,
                                    messages,
                                    tools,
                                    reasoning_effort,
                                    prompt_tokens,
                                    s_reason,
                                    s_content,
                                    s_tcs,
                                    item["finish_reason"],
                                    item.get("generated_tokens_before_eos"),
                                    item.get("stopped_token_id"),
                                    precomputed_input_digest=input_digest_c,
                                    vision_spans=vision_spans_c,
                                )
                            )
                            cached_n = int(item.get("cached_tokens", 0))
                            call.finish(
                                prompt_tokens=item["prompt_tokens"],
                                cached_tokens=cached_n,
                                completion_tokens=item["completion_tokens"],
                                finish_reason=item["finish_reason"],
                                accounting=item.get("request_accounting"),
                            )
                            fin = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": item["finish_reason"]}],
                                "usage": {
                                    "prompt_tokens": item["prompt_tokens"],
                                    "completion_tokens": item["completion_tokens"],
                                    "total_tokens": item["prompt_tokens"] + item["completion_tokens"],
                                    "prompt_tokens_details": {"cached_tokens": cached_n},
                                },
                                "timings": _build_llama_compat_timings(
                                    prompt_total=item["prompt_tokens"],
                                    cached_tokens=cached_n,
                                    completion_tokens=item["completion_tokens"],
                                    accounting=item.get("request_accounting") if isinstance(item.get("request_accounting"), dict) else item,
                                ),
                            }
                            yield f"data: {json.dumps(fin, ensure_ascii=False)}\n\n".encode("utf-8")
                            break
                        call.on_chunk()
                        if item.get("tool_calls"):
                            s_tcs.extend(item["tool_calls"])
                        reasoning = item.get("reasoning") or ""
                        content = item.get("content") or ""
                        if reasoning:
                            s_reason.append(reasoning)
                        if content:
                            s_content.append(content)
                        frame = sse_buf.push_delta(text=content, reasoning=reasoning)
                        if frame is not None:
                            yield encode_flush(frame)
                            flush_deadline = None
                        if (reasoning or content) and (frame is None or frame.flush_reason == "channel_switch"):
                            # A channel switch flushes the old frame but retains this delta.
                            if flush_deadline is None:
                                flush_deadline = loop.time() + sse_coalescer_policy._current_window_ms() / 1000.0
                        stream_tcs = item.get("tool_call_deltas") if "tool_call_deltas" in item else item.get("tool_calls")
                        if stream_tcs:
                            frame = sse_buf.flush_immediate()
                            flush_deadline = None
                            if frame is not None:
                                yield encode_flush(frame)
                            yield encode_delta({"tool_calls": stream_tcs})
                    yield b"data: [DONE]\n\n"
                except (asyncio.CancelledError, GeneratorExit, ClientDisconnect):
                    if not call._accounting_recorded:
                        call.record_error("client_disconnected")
                    raise
                except Exception as exc:
                    frame = sse_buf.flush_immediate("error")
                    if frame is not None:
                        yield encode_flush(frame)
                    call.record_error("scheduler_error")
                    chat_type = "overloaded_error" if _exception_is_overloaded(exc) else "api_error"
                    yield f"data: {json.dumps({'error': {'message': str(exc) or type(exc).__name__, 'type': chat_type}})}\n\n".encode("utf-8")
                finally:
                    if pending_get is not None and not pending_get.done():
                        pending_get.cancel()
                    call.close()

            return _GenerationStream(_sse_gen(), call)

        outcomes: list[CandidateBranchOutcome] = []
        choices: list[dict[str, Any]] = []
        prompt_n = len(prompt_tokens)
        cached_n = 0
        comp_n = 0
        first_finish = "stop"
        branch_accts: list[dict[str, Any]] = []
        for branch in range(branches):
            if branch > 0:
                try:
                    _, out_q = await submit_chat_branch(branch)
                except BufferError:
                    return JSONResponse(status_code=503, content={"error": {"message": "Admission queue is full."}})
                except TimeoutError:
                    call.record_error("deadline_exceeded")
                    return JSONResponse(
                        status_code=504,
                        content={
                            "error": {
                                "type": "timeout_error",
                                "code": "deadline_already_expired",
                                "message": "Request deadline expired while waiting for admission.",
                            }
                        },
                        headers=dict(call.response_headers),
                    )
            reason_parts: list[str] = []
            content_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            done_item: Optional[dict[str, Any]] = None
            while True:
                item = await aget_stream_item(out_q, loop)
                if item is None:
                    break
                if "error" in item:
                    return _scheduler_error_response(call, item)
                if item.get("done"):
                    done_item = item
                    continue
                call.on_chunk()
                if item.get("reasoning"):
                    reason_parts.append(item["reasoning"])
                if item.get("content"):
                    content_parts.append(item["content"])
                if item.get("tool_calls"):
                    tool_calls.extend(item["tool_calls"])
            if done_item is None:
                incomplete = call.incomplete_response()
                if incomplete is not None:
                    return incomplete
                return JSONResponse(
                    status_code=503,
                    content={"error": {"type": "server_error", "message": "Generation ended without a terminal result."}},
                )
            finish_reason = done_item["finish_reason"]
            branch_tokens = int(done_item["completion_tokens"])
            if isinstance(done_item.get("request_accounting"), dict):
                branch_accts.append(done_item["request_accounting"])
            comp_n += branch_tokens
            call.output_tokens = comp_n
            if branch == 0:
                first_finish = finish_reason
                prompt_n = done_item["prompt_tokens"]
                cached_n = int(done_item.get("cached_tokens", 0))
                await asyncio.to_thread(
                    partial(
                        _maybe_record_turn_tokens,
                        messages,
                        tools,
                        reasoning_effort,
                        prompt_tokens,
                        reason_parts,
                        content_parts,
                        tool_calls,
                        finish_reason,
                        done_item.get("generated_tokens_before_eos"),
                        done_item.get("stopped_token_id"),
                        precomputed_input_digest=input_digest_c,
                        vision_spans=vision_spans_c,
                    )
                )
            content = sanitize_utf8_text_strict("".join(content_parts))
            reasoning = sanitize_utf8_text_strict("".join(reason_parts))
            if tc_plan_c is not None:
                post = tool_choice_governor.postprocess_assistant_output(
                    tc_plan_c, text=content, tool_calls=tool_calls, strict=False,
                )
                content, tool_calls = post.text, list(post.tool_calls)
                if not tool_calls and finish_reason == "tool_calls":
                    finish_reason = "stop"
            if rf_plan_c is not None and rf_plan_c.mode != "text":
                val = response_format_coordinator.validate_and_extract_output(rf_plan_c, content)
                if val.stripped_markdown_fence and val.clean_json_text is not None:
                    content = val.clean_json_text
            if tool_calls and tools:
                tool_calls, _ = tool_call_healer.validate_and_heal_batch(tool_calls, tools)
            if branch == 0:
                record_turn_completion(tool_calls, finish_reason)
            if fork_plan is not None:
                outcomes.append(
                    CandidateBranchOutcome(
                        branch,
                        content,
                        reasoning,
                        tuple(_strip_internal_tool_keys(tc) for tc in tool_calls),
                        finish_reason,
                        branch_tokens,
                    )
                )
            else:
                msg: dict[str, Any] = {"role": "assistant", "content": content or (None if tool_calls else "")}
                if reasoning:
                    msg["reasoning_content"] = reasoning
                if tool_calls:
                    msg["tool_calls"] = [_strip_internal_tool_keys(tc) for tc in tool_calls]
                choices.append({"index": 0, "message": msg, "finish_reason": finish_reason})

        if fork_plan is not None:
            choices, comp_n = fork_coordinator.expand_and_format_openai_choices(fork_plan, outcomes)
        merged_acct: Optional[dict[str, Any]] = None
        if len(branch_accts) == 1:
            merged_acct = branch_accts[0]
        elif len(branch_accts) > 1:
            merged_acct = {
                "prompt_tokens": prompt_n,
                "cached_tokens": cached_n,
                "device_prefilled_tokens": sum(int(a.get("device_prefilled_tokens", 0)) for a in branch_accts),
                "decoded_tokens": sum(int(a.get("decoded_tokens", 0)) for a in branch_accts),
                "queued_ms": round(sum(float(a.get("queued_ms", 0.0)) for a in branch_accts), 3),
                "prefilling_ms": round(sum(float(a.get("prefilling_ms", 0.0)) for a in branch_accts), 3),
                "decoding_ms": round(sum(float(a.get("decoding_ms", 0.0)) for a in branch_accts), 3),
                "paused_ms": round(sum(float(a.get("paused_ms", 0.0)) for a in branch_accts), 3),
                "parked_ms": round(sum(float(a.get("parked_ms", 0.0)) for a in branch_accts), 3),
                "resumed": any(bool(a.get("resumed", False)) for a in branch_accts),
                "adaptive_verify": any(bool(a.get("adaptive_verify", False)) for a in branch_accts),
                "padded_batch_size": max(int(a.get("padded_batch_size", 0)) for a in branch_accts),
            }
        call.finish(
            prompt_tokens=prompt_n,
            cached_tokens=cached_n,
            completion_tokens=comp_n,
            finish_reason=first_finish,
            accounting=merged_acct,
        )

        return {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": choices,
            "usage": {
                "prompt_tokens": prompt_n,
                "completion_tokens": comp_n,
                "total_tokens": prompt_n + comp_n,
                "prompt_tokens_details": {"cached_tokens": cached_n},
            },
            "timings": _build_llama_compat_timings(
                prompt_total=prompt_n,
                cached_tokens=cached_n,
                completion_tokens=comp_n,
                accounting=merged_acct,
            ),
        }

    @app.post("/v1/completions")
    async def legacy_completions(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        if preempt_watcher.draining:
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "type": "server_error",
                        "code": "preempting_draining",
                        "message": "TPU node received Spot preemption notice and is draining; retry on replacement.",
                    }
                },
            )
        if numerical_canary is not None and not numerical_canary.healthy:
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "type": "server_error",
                        "code": "numerical_canary_unhealthy",
                        "message": "TPU node failed its numerical integrity check; retry on a healthy node.",
                    },
                },
            )
        if not _scheduler_is_alive():
            return JSONResponse(
                status_code=503,
                content={"error": {"type": "server_error", "message": "Scheduler thread is not running"}},
            )
        body_l, body_err_l = await _parse_json_body(request, anthropic=False)
        if body_err_l is not None or body_l is None:
            return body_err_l
        return await _dispatch_generation(request, body_l, _generate_legacy)

    async def _generate_legacy(body_l: dict[str, Any], call: _GenerationCall) -> Any:
        try:
            deadline_l = _extract_request_deadline(call.headers)
            resolved_l = legacy_completions_bridge.resolve_request(
                body_l,
                max_vocab_id=(_tok_vocab_n - 1 if _tok_vocab_n > 0 else 201_087),
            )
            logit_bias_l = (
                logit_bias_compiler.compile(body_l["logit_bias"])
                if body_l.get("logit_bias") is not None
                else None
            )
            parsed_sampling_l = parse_request_sampling_params(
                body_l,
                default_temperature=(
                    default_temperature if resolved_l.temperature is None else resolved_l.temperature
                ),
                default_top_p=(default_top_p if resolved_l.top_p is None else resolved_l.top_p),
                vocab_size=max(_tok_vocab_n, 201_088),
            )
            sampling_args_l = _sampling_submission_args(parsed_sampling_l, logit_bias_l)
        except (TypeError, ValueError, OverflowError) as exc:
            return _invalid_request(str(exc))

        if resolved_l.pretokenized_ids is not None:
            if type(resolved_l.pretokenized_ids) is list:
                prompt_tokens_l = resolved_l.pretokenized_ids
            elif len(resolved_l.pretokenized_ids) >= 8192:
                prompt_tokens_l = await asyncio.to_thread(list, resolved_l.pretokenized_ids)
            else:
                prompt_tokens_l = list(resolved_l.pretokenized_ids)
        else:
            prompt_tokens_l = await asyncio.to_thread(
                lambda: list(tokenizer.encode(resolved_l.rendered_prompt_text or "", add_special_tokens=False).ids)
            )
        if not prompt_tokens_l:
            return _invalid_request("prompt encoded to zero tokens")
        if len(prompt_tokens_l) >= max_context:
            max_prompt_l = max(1, max_context - 1)
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "type": "exceed_context_size_error",
                        "code": "context_length_exceeded",
                        "n_prompt_tokens": len(prompt_tokens_l),
                        "n_ctx": max_context,
                        "message": (
                            f"This model's maximum context length is {max_context} tokens. "
                            f"However, your prompt resulted in {len(prompt_tokens_l)} tokens "
                            f"(prompt is too long: {len(prompt_tokens_l)} tokens > {max_prompt_l} maximum)."
                        ),
                    }
                },
            )
        eff_max_tokens_l = min(resolved_l.max_tokens, max(1, max_context - len(prompt_tokens_l)))
        deadline_err_l = _prefill_budget_error(deadline_l)
        if deadline_err_l is not None:
            return deadline_err_l

        temp_l = default_temperature if resolved_l.temperature is None else resolved_l.temperature
        top_p_l = default_top_p if resolved_l.top_p is None else resolved_l.top_p

        loop_l = asyncio.get_running_loop()
        limited = call.reserve(len(prompt_tokens_l), eff_max_tokens_l)
        if limited is not None:
            return limited
        deadline_args_l, admitted_fut_l = _make_deadline_gate(
            deadline_l, loop_l, wait_on_stream=resolved_l.stream
        )
        raw_req_id_l, out_q_l = call.submit(
            prompt_tokens_l,
            max_tokens=eff_max_tokens_l,
            temperature=temp_l,
            top_p=top_p_l,
            stop_strings=resolved_l.stop_sequences,
            loop=loop_l,
            **sampling_args_l,
            **deadline_args_l,
        )
        cmpl_id_l = f"cmpl-{raw_req_id_l}" if not str(raw_req_id_l).startswith("cmpl-") else str(raw_req_id_l)
        created_l = int(time.time())
        empty_lp_l = (
            legacy_completions_bridge.format_legacy_logprobs([])
            if resolved_l.logprobs_top_k is not None
            else None
        )

        echo_text_l = resolved_l.echo_prefix_text
        decode_l = getattr(tokenizer, "decode", None)
        if resolved_l.echo and resolved_l.pretokenized_ids is not None and callable(decode_l):
            echo_text_l = await asyncio.to_thread(decode_l, list(resolved_l.pretokenized_ids))
        echo_text_l = sanitize_utf8_text_strict(echo_text_l)

        def legacy_logprobs(text: str, initial_offset: int, entries: Sequence[Any] = ()) -> Optional[dict[str, Any]]:
            if empty_lp_l is None:
                return None
            if entries:
                return legacy_completions_bridge.format_legacy_logprobs(
                    entries, initial_text_offset=initial_offset,
                )
            if not text:
                return empty_lp_l
            # This scheduler does not carry sampled logprobs. Its tokenizer can
            # identify character spans, but probabilities must remain unknown.
            encoding = tokenizer.encode(text, add_special_tokens=False)
            offsets = getattr(encoding, "offsets", ())
            spans = [(start, end) for start, end in offsets if end > start]
            return {
                "tokens": [text[start:end] for start, end in spans],
                "text_offset": [initial_offset + start for start, _ in spans],
                "token_logprobs": [None] * len(spans),
                "top_logprobs": [None] * len(spans),
            }

        if resolved_l.stream:
            stream_deadline_err_l = await _await_stream_admission(call, deadline_l, admitted_fut_l)
            if stream_deadline_err_l is not None:
                return stream_deadline_err_l
            async def _legacy_sse_gen() -> AsyncIterator[bytes]:
                pending_get_l: Optional[asyncio.Task[Any]] = None
                text_offset = len(echo_text_l)
                try:
                    if echo_text_l:
                        yield legacy_completions_bridge.format_sse_chunk(
                            request_id=cmpl_id_l,
                            model=model_id,
                            created=created_l,
                            text_delta=echo_text_l,
                            logprobs_payload=await asyncio.to_thread(legacy_logprobs, echo_text_l, 0),
                        )
                    else:
                        yield b": keepalive\n\n"
                    seen_first_l = [False]
                    while True:
                        if pending_get_l is None:
                            pending_get_l = asyncio.ensure_future(aget_stream_item(out_q_l, loop_l))
                        done_set_l, _ = await asyncio.wait({pending_get_l}, timeout=sse_heartbeat_s)
                        if not done_set_l:
                            if not _scheduler_is_alive():
                                call.record_error("scheduler_stopped")
                                yield f"data: {json.dumps({'error': {'message': 'Scheduler thread stopped unexpectedly'}})}\n\n".encode("utf-8")
                                return
                            yield b": keepalive\n\n"
                            continue
                        item_l = pending_get_l.result()
                        pending_get_l = None
                        if item_l is None or "error" in item_l:
                            err_code_l = (
                                "generation_incomplete"
                                if item_l is None
                                else str(item_l.get("error_code") or "scheduler_error")
                            )
                            call.record_error(err_code_l, item=item_l)
                            err_l = "Generation ended without a terminal result." if item_l is None else item_l["error"]
                            yield f"data: {json.dumps({'error': {'message': err_l}})}\n\n".encode("utf-8")
                            return
                        if empty_lp_l is None:
                            item_l = _maybe_coalesce_ready_backlog(item_l, out_q_l, seen_first_l)
                        if item_l.get("done"):
                            fin_l = str(item_l.get("finish_reason") or "stop")
                            p_tok_l = int(item_l.get("prompt_tokens", len(prompt_tokens_l)))
                            c_tok_l = int(item_l.get("cached_tokens", 0))
                            g_tok_l = int(item_l.get("completion_tokens", 0))
                            call.finish(
                                prompt_tokens=p_tok_l,
                                cached_tokens=c_tok_l,
                                completion_tokens=g_tok_l,
                                finish_reason=fin_l,
                                accounting=item_l.get("request_accounting"),
                            )
                            yield legacy_completions_bridge.format_sse_chunk(
                                request_id=cmpl_id_l,
                                model=model_id,
                                created=created_l,
                                text_delta="",
                                finish_reason=fin_l,
                                logprobs_payload=empty_lp_l,
                                usage={
                                    "prompt_tokens": p_tok_l,
                                    "completion_tokens": g_tok_l,
                                    "total_tokens": p_tok_l + g_tok_l,
                                    "prompt_tokens_details": {"cached_tokens": c_tok_l},
                                },
                            )
                            break
                        call.on_chunk()
                        piece_l = sanitize_utf8_text_strict(
                            (item_l.get("reasoning") or "") + (item_l.get("content") or "")
                        )
                        if piece_l:
                            yield legacy_completions_bridge.format_sse_chunk(
                                request_id=cmpl_id_l,
                                model=model_id,
                                created=created_l,
                                text_delta=piece_l,
                                logprobs_payload=legacy_logprobs(
                                    piece_l, text_offset, item_l.get("token_logprobs", ())
                                ),
                            )
                            text_offset += len(piece_l)
                    yield b"data: [DONE]\n\n"
                except (asyncio.CancelledError, GeneratorExit, ClientDisconnect):
                    if not call._accounting_recorded:
                        call.record_error("client_disconnected")
                    raise
                finally:
                    if pending_get_l is not None and not pending_get_l.done():
                        pending_get_l.cancel()
                    call.close()

            return _GenerationStream(_legacy_sse_gen(), call)

        token_logprobs_l: list[Any] = []
        text_parts_l: list[str] = []
        finish_reason_l = "stop"
        prompt_n_l = len(prompt_tokens_l)
        cached_n_l = 0
        comp_n_l = 0
        while True:
            item_l = await aget_stream_item(out_q_l, loop_l)
            if item_l is None:
                break
            if "error" in item_l:
                return _scheduler_error_response(call, item_l)
            if item_l.get("done"):
                finish_reason_l = str(item_l.get("finish_reason") or "stop")
                prompt_n_l = int(item_l.get("prompt_tokens", len(prompt_tokens_l)))
                cached_n_l = int(item_l.get("cached_tokens", 0))
                comp_n_l = int(item_l.get("completion_tokens", 0))
                call.finish(
                    prompt_tokens=prompt_n_l,
                    cached_tokens=cached_n_l,
                    completion_tokens=comp_n_l,
                    finish_reason=finish_reason_l,
                    accounting=item_l.get("request_accounting"),
                )
                continue
            call.on_chunk()
            token_logprobs_l.extend(item_l.get("token_logprobs") or ())
            if item_l.get("reasoning"):
                text_parts_l.append(item_l["reasoning"])
            if item_l.get("content"):
                text_parts_l.append(item_l["content"])

        incomplete = call.incomplete_response()
        if incomplete is not None:
            return incomplete

        generated_text_l = sanitize_utf8_text_strict("".join(text_parts_l))
        logprobs_l = None
        if empty_lp_l is not None:
            logprobs_l = await asyncio.to_thread(
                legacy_logprobs, generated_text_l, len(echo_text_l), token_logprobs_l,
            )
            if echo_text_l and logprobs_l is not None:
                echo_probs_l = await asyncio.to_thread(legacy_logprobs, echo_text_l, 0)
                if echo_probs_l is not None:
                    logprobs_l = {key: echo_probs_l[key] + vals for key, vals in logprobs_l.items()}
        return legacy_completions_bridge.format_completion_response(
            request_id=cmpl_id_l,
            model=model_id,
            created=created_l,
            text=generated_text_l,
            finish_reason=finish_reason_l,
            prompt_tokens=prompt_n_l,
            completion_tokens=comp_n_l,
            cached_tokens=cached_n_l,
            echo_prefix_text=echo_text_l,
            logprobs_payload=logprobs_l,
        )

    @app.post("/v1/responses")
    async def openai_responses(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        if preempt_watcher.draining:
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "type": "server_error",
                        "code": "preempting_draining",
                        "message": "TPU node received Spot preemption notice and is draining; retry on replacement.",
                    }
                },
            )
        if numerical_canary is not None and not numerical_canary.healthy:
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "type": "server_error",
                        "code": "numerical_canary_unhealthy",
                        "message": "TPU node failed its numerical integrity check; retry on a healthy node.",
                    }
                },
            )
        body, body_err = await _parse_json_body(request, anthropic=False)
        if body_err is not None or body is None:
            return body_err
        return await _dispatch_generation(request, body, _generate_responses)

    async def _generate_responses(body: dict[str, Any], call: _GenerationCall) -> Any:
        stream_r = bool(body.get("stream", False))
        venc_r = _active_vision_encoder()

        def _prep_responses() -> Tuple[Any, Any, Any, Any, float, float, dict[str, Any]]:
            deadline_loc = _extract_request_deadline(call.headers)
            rf_loc = (
                response_format_coordinator.resolve_openai_responses(body.get("text"))
                if body.get("text") is not None
                else None
            )
            r_scope = _responses_scope_kw(responses_bridge.resolve_request, call.tenant_id)
            w_scope = _responses_scope_kw(responses_bridge.build_and_store_response, call.tenant_id)
            if r_scope is not None and w_scope is not None:
                res_loc = responses_bridge.resolve_request(body, **r_scope)
            elif call.tenant_id == "default":
                res_loc = responses_bridge.resolve_request(body)
            else:
                if body.get("previous_response_id"):
                    raise KeyError(body["previous_response_id"])
                res_loc = responses_bridge.resolve_request({**body, "store": False})
            tc_loc = tool_choice_governor.resolve_openai_responses(
                res_loc.tools,
                body.get("tool_choice"),
                parallel_tool_calls=(
                    True if body.get("parallel_tool_calls") is None else body.get("parallel_tool_calls")
                ),
            )
            lb_loc = (
                logit_bias_compiler.compile(body["logit_bias"])
                if body.get("logit_bias") is not None
                else None
            )
            t_loc = res_loc.temperature if res_loc.temperature is not None else default_temperature
            tp_loc = res_loc.top_p if res_loc.top_p is not None else default_top_p
            ps_loc = parse_request_sampling_params(
                body,
                default_temperature=t_loc,
                default_top_p=tp_loc,
                vocab_size=max(_tok_vocab_n, 201_088),
            )
            s_args_loc = _sampling_submission_args(ps_loc, lb_loc)
            return deadline_loc, rf_loc, res_loc, tc_loc, t_loc, tp_loc, s_args_loc

        try:
            (
                deadline_r,
                rf_plan_r,
                resolved,
                tc_plan_r,
                temp_r,
                top_p_r,
                sampling_args_r,
            ) = await asyncio.to_thread(_prep_responses)
        except KeyError as exc:
            return JSONResponse(
                status_code=404,
                content={"error": {"type": "not_found_error", "message": f"Previous response {exc.args[0]!r} not found"}},
            )
        except (ResponseFormatValidationError, ToolChoiceConstraintError, TypeError, ValueError, OverflowError) as exc:
            return _invalid_request(str(exc))

        tools_r = list(tc_plan_r.effective_tools) if tc_plan_r.effective_tools else None

        def _prep_and_encode_responses():
            expanded_msgs = _expand_multimodal_messages(list(resolved.messages), vision_encoder=venc_r)
            render_msgs = _prepend_instruction(
                expanded_msgs,
                rf_plan_r.system_instruction_hint if rf_plan_r is not None else None,
            )
            return _render_and_encode_guarded(render_msgs, tools_r, resolved.reasoning_effort)

        try:
            messages_r, prompt_tokens_r, prompt_plan_r, page_hashes_r = await asyncio.to_thread(
                _prep_and_encode_responses
            )
        except ValueError as exc:
            return _invalid_request(str(exc))
        vision_spans_r = prompt_plan_r.vision_spans
        input_digest_r = prompt_plan_r.last_message_digest
        if len(prompt_tokens_r) >= max_context:
            max_prompt = max(1, max_context - 1)
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "type": "exceed_context_size_error",
                        "code": "context_length_exceeded",
                        "message": f"prompt is too long: {len(prompt_tokens_r)} tokens > {max_prompt} maximum",
                    }
                },
            )

        deadline_err_r = _prefill_budget_error(deadline_r)
        if deadline_err_r is not None:
            return deadline_err_r

        eff_model_r = str(body.get("model") or model_id)
        loop_r = asyncio.get_running_loop()
        limited = call.reserve(len(prompt_tokens_r), resolved.max_tokens)
        if limited is not None:
            return limited
        deadline_args_r, admitted_fut_r = _make_deadline_gate(
            deadline_r, loop_r, wait_on_stream=stream_r
        )
        req_id_r, out_q_r = call.submit(
            prompt_tokens_r,
            max_tokens=resolved.max_tokens,
            temperature=temp_r,
            top_p=top_p_r,
            loop=loop_r,
            vision_spans=vision_spans_r,
            precomputed_page_hashes=page_hashes_r,
            **sampling_args_r,
            **deadline_args_r,
        )
        await asyncio.to_thread(
            _maybe_observe_autopin, messages_r, resolved.tools, resolved.reasoning_effort, prompt_tokens_r
        )

        if stream_r:
            stream_deadline_err_r = await _await_stream_admission(call, deadline_r, admitted_fut_r)
            if stream_deadline_err_r is not None:
                return stream_deadline_err_r
            enforce_stream_tools_r = tc_plan_r.mode != "auto" or not tc_plan_r.allow_parallel_calls
            assembler_r = ResponsesStreamAssemblerV3(
                model=eff_model_r,
                resolved=resolved,
                bridge=_ResponsesWriter(call.tenant_id),  # type: ignore[arg-type]
            )

            async def _responses_sse_gen() -> AsyncIterator[bytes]:
                pending_get_r: Optional[asyncio.Task[Any]] = None
                sr_reason: list[str] = []
                sr_content: list[str] = []
                sr_tools: list[dict[str, Any]] = []
                next_call_idx = 0
                try:
                    for frame in assembler_r.open_stream():
                        yield frame.encode_sse()
                    while True:
                        if pending_get_r is None:
                            pending_get_r = asyncio.ensure_future(aget_stream_item(out_q_r, loop_r))
                        done_set, _ = await asyncio.wait({pending_get_r}, timeout=sse_heartbeat_s)
                        if not done_set:
                            if not _scheduler_is_alive():
                                call.record_error("scheduler_stopped")
                                for frame in assembler_r.fail("server_error", "Scheduler thread stopped unexpectedly"):
                                    yield frame.encode_sse()
                                return
                            yield b": keepalive\n\n"
                            continue
                        item = pending_get_r.result()
                        pending_get_r = None
                        if item is None or "error" in item:
                            err_code_r = (
                                "generation_incomplete"
                                if item is None
                                else str(item.get("error_code") or "scheduler_error")
                            )
                            call.record_error(err_code_r, item=item)
                            err_r = "Generation ended without a terminal result." if item is None else item["error"]
                            evt_status = item.get("http_status") if isinstance(item, dict) else None
                            evt_code = str(item.get("error_code") or "") if isinstance(item, dict) else ""
                            r_type = "overloaded_error" if _is_overloaded_error(http_status=evt_status, code=evt_code) else "api_error"
                            for frame in assembler_r.fail(r_type, str(err_r)):
                                yield frame.encode_sse()
                            return
                        if item.get("done"):
                            r_fin = item["finish_reason"]
                            sr_tools, bad_tc = _finalize_stream_tool_calls(sr_tools, resolved.tools, r_fin, tool_call_healer)
                            if bad_tc:
                                call.record_error("tool_call_invalid", item=item)
                                for frame in assembler_r.fail("invalid_tool_call", "Assistant produced invalid tool-call arguments."):
                                    yield frame.encode_sse()
                                return
                            if enforce_stream_tools_r:
                                post = tool_choice_governor.postprocess_assistant_output(
                                    tc_plan_r, text="".join(sr_content), tool_calls=sr_tools, strict=False,
                                )
                                sr_tools = list(post.tool_calls)
                                if not sr_tools and r_fin == "tool_calls":
                                    r_fin = "stop"
                                for call_index, tc in enumerate(sr_tools):
                                    fn = tc.get("function") or {}
                                    for frame in assembler_r.push_function_call_delta(
                                        call_index=call_index,
                                        call_id=tc.get("id"),
                                        name=fn.get("name"),
                                        arguments_delta=str(fn.get("arguments") or ""),
                                    ):
                                        yield frame.encode_sse()
                            r_pn = item["prompt_tokens"]
                            r_cn = int(item.get("cached_tokens", 0))
                            r_comp = item["completion_tokens"]
                            r_gen = item.get("generated_tokens_before_eos")
                            r_stop_tid = item.get("stopped_token_id")
                            call.finish(
                                prompt_tokens=r_pn,
                                cached_tokens=r_cn,
                                completion_tokens=r_comp,
                                finish_reason=r_fin,
                                accounting=item.get("request_accounting"),
                            )
                            def _post_stream_responses_sync() -> Tuple[Any, ...]:
                                _maybe_record_turn_tokens(
                                    messages_r,
                                    resolved.tools,
                                    resolved.reasoning_effort,
                                    prompt_tokens_r,
                                    sr_reason,
                                    sr_content,
                                    sr_tools,
                                    r_fin,
                                    r_gen,
                                    r_stop_tid,
                                    precomputed_input_digest=input_digest_r,
                                    vision_spans=vision_spans_r,
                                )
                                comm_ids: Optional[Tuple[int, ...]] = None
                                if (
                                    not vision_spans_r
                                    and r_gen is not None
                                    and _end_sampling_tid is not None
                                    and r_stop_tid == _end_sampling_tid
                                ):
                                    comm_ids = (
                                        tuple(prompt_tokens_r)
                                        + tuple(int(t) for t in r_gen)
                                        + (int(_end_sampling_tid),)
                                    )
                                return tuple(
                                    assembler_r.finalize(
                                        finish_reason=r_fin,
                                        prompt_tokens=r_pn,
                                        cached_tokens=r_cn,
                                        completion_tokens=r_comp,
                                        committed_token_ids=comm_ids,
                                    )
                                )

                            fin_frames = await asyncio.to_thread(_post_stream_responses_sync)
                            for frame in fin_frames:
                                yield frame.encode_sse()
                            return
                        call.on_chunk()
                        if item.get("tool_calls"):
                            sr_tools.extend(item["tool_calls"])
                        if item.get("reasoning"):
                            sr_reason.append(item["reasoning"])
                            for frame in assembler_r.push_reasoning_delta(item["reasoning"]):
                                yield frame.encode_sse()
                        if item.get("content"):
                            sr_content.append(item["content"])
                            for frame in assembler_r.push_text_delta(item["content"]):
                                yield frame.encode_sse()
                        tc_deltas = item.get("tool_call_deltas") if "tool_call_deltas" in item else item.get("tool_calls")
                        if tc_deltas and not enforce_stream_tools_r:
                            for tc in tc_deltas:
                                fn = tc.get("function") or {}
                                c_idx = int(tc.get("index", next_call_idx))
                                if c_idx >= next_call_idx:
                                    next_call_idx = c_idx + 1
                                for frame in assembler_r.push_function_call_delta(
                                    call_index=c_idx,
                                    call_id=tc.get("id"),
                                    name=fn.get("name"),
                                    arguments_delta=str(fn.get("arguments") or ""),
                                ):
                                    yield frame.encode_sse()
                except (asyncio.CancelledError, GeneratorExit, ClientDisconnect):
                    if not call._accounting_recorded:
                        call.record_error("client_disconnected")
                    raise
                except Exception as exc:
                    call.record_error("scheduler_error")
                    d_type = "overloaded_error" if _exception_is_overloaded(exc) else "api_error"
                    for frame in assembler_r.fail(d_type, str(exc) or type(exc).__name__):
                        yield frame.encode_sse()
                finally:
                    if pending_get_r is not None and not pending_get_r.done():
                        pending_get_r.cancel()
                    call.close()

            return _GenerationStream(_responses_sse_gen(), call)

        r_reason: list[str] = []
        r_content: list[str] = []
        r_tools: list[dict[str, Any]] = []
        r_finish = "stop"
        r_prompt_n = len(prompt_tokens_r)
        r_cached_n = 0
        r_comp_n = 0
        r_gen_before_eos: Any = None
        r_stopped_tid: Optional[int] = None
        while True:
            item = await aget_stream_item(out_q_r, loop_r)
            if item is None:
                break
            if "error" in item:
                return _scheduler_error_response(call, item)
            if item.get("done"):
                r_finish = item["finish_reason"]
                r_prompt_n = item["prompt_tokens"]
                r_cached_n = int(item.get("cached_tokens", 0))
                r_comp_n = item["completion_tokens"]
                r_gen_before_eos = item.get("generated_tokens_before_eos")
                r_stopped_tid = item.get("stopped_token_id")
                call.finish(
                    prompt_tokens=r_prompt_n,
                    cached_tokens=r_cached_n,
                    completion_tokens=r_comp_n,
                    finish_reason=r_finish,
                    accounting=item.get("request_accounting"),
                )
                continue
            call.on_chunk()
            if item.get("reasoning"):
                r_reason.append(item["reasoning"])
            if item.get("content"):
                r_content.append(item["content"])
            if item.get("tool_calls"):
                r_tools.extend(item["tool_calls"])

        incomplete = call.incomplete_response()
        if incomplete is not None:
            return incomplete

        def _post_responses_sync() -> dict[str, Any]:
            _maybe_record_turn_tokens(
                messages_r,
                resolved.tools,
                resolved.reasoning_effort,
                prompt_tokens_r,
                r_reason,
                r_content,
                r_tools,
                r_finish,
                r_gen_before_eos,
                r_stopped_tid,
                precomputed_input_digest=input_digest_r,
                vision_spans=vision_spans_r,
            )
            committed_ids: Optional[Tuple[int, ...]] = None
            if (
                not vision_spans_r
                and r_gen_before_eos is not None
                and _end_sampling_tid is not None
                and r_stopped_tid == _end_sampling_tid
            ):
                committed_ids = (
                    tuple(prompt_tokens_r)
                    + tuple(int(t) for t in r_gen_before_eos)
                    + (int(_end_sampling_tid),)
                )

            post_r = tool_choice_governor.postprocess_assistant_output(
                tc_plan_r, text="".join(r_content), tool_calls=r_tools, strict=False,
            )
            content_out_r, eff_tools_r = post_r.text, list(post_r.tool_calls)
            eff_finish_r = "stop" if (not eff_tools_r and r_finish == "tool_calls") else r_finish
            if rf_plan_r is not None and rf_plan_r.mode != "text":
                rf_val_r = response_format_coordinator.validate_and_extract_output(rf_plan_r, content_out_r)
                if rf_val_r.stripped_markdown_fence and rf_val_r.clean_json_text is not None:
                    content_out_r = rf_val_r.clean_json_text

            return _ResponsesWriter(call.tenant_id).build_and_store_response(
                model=str(body.get("model") or model_id),
                resolved=resolved,
                content=content_out_r,
                reasoning_content="".join(r_reason),
                tool_calls=eff_tools_r,
                finish_reason=eff_finish_r,
                prompt_tokens=r_prompt_n,
                cached_tokens=r_cached_n,
                completion_tokens=r_comp_n,
                committed_token_ids=committed_ids,
            )

        return await asyncio.to_thread(_post_responses_sync)

    @app.get("/v1/responses/{response_id}")
    async def get_openai_response(response_id: str, request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        tenant_r, _ = classify_qos_tier(request.headers, {})
        g_scope = _responses_scope_kw(responses_bridge.get_stored, tenant_r)
        if g_scope is not None:
            rec = responses_bridge.get_stored(response_id, **g_scope)
        else:
            rec = responses_bridge.get_stored(response_id) if tenant_r == "default" else None
        if rec is None:
            return JSONResponse(
                status_code=404,
                content={"error": {"type": "not_found_error", "message": f"Response {response_id!r} not found"}},
            )
        return {
            "id": rec.response_id,
            "object": "response",
            "created_at": int(rec.created_at),
            "model": rec.model,
            "status": "completed",
        }

    @app.delete("/v1/responses/{response_id}")
    async def delete_openai_response(response_id: str, request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        tenant_r, _ = classify_qos_tier(request.headers, {})
        d_scope = _responses_scope_kw(responses_bridge.delete_stored, tenant_r)
        if d_scope is not None:
            deleted = responses_bridge.delete_stored(response_id, **d_scope)
        else:
            deleted = tenant_r == "default" and responses_bridge.delete_stored(response_id)
        if not deleted:
            return JSONResponse(
                status_code=404,
                content={"error": {"type": "not_found_error", "message": f"Response {response_id!r} not found"}},
            )
        return {"id": response_id, "object": "response.deleted", "deleted": True}

    def _preprocess_anthropic_body(
        body: dict[str, Any], *, include_pdf_images: bool = True
    ) -> Tuple[dict[str, Any], Any, Optional[str]]:
        messages = body.get("messages")
        if not isinstance(messages, list) or any(not isinstance(msg, dict) for msg in messages):
            raise ValueError("messages must be a list of objects")
        thinking = body.get("thinking")
        if thinking is not None and not isinstance(thinking, dict):
            raise ValueError("thinking must be an object")
        raw_tools = body.get("tools")
        if raw_tools is not None and (not isinstance(raw_tools, list) or any(not isinstance(t, dict) for t in raw_tools)):
            raise ValueError("tools must be a list of objects")
        rewritten, documents, hint = anthropic_doc_bridge.preprocess_messages(
            messages, include_pdf_images=include_pdf_images
        )
        return {**body, "messages": rewritten}, documents, hint

    @app.post("/v1/messages/count_tokens")
    async def anthropic_count_tokens(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        body, body_err = await _parse_json_body(request, anthropic=True)
        if body_err is not None or body is None:
            return body_err

        venc_ct = _active_vision_encoder()

        def _run_count_sync() -> Any:
            norm_body, _, doc_hint = _preprocess_anthropic_body(
                body, include_pdf_images=(venc_ct is not None)
            )
            if doc_hint:
                sys_cur = norm_body.get("system")
                if isinstance(sys_cur, str) and sys_cur:
                    norm_body = {**norm_body, "system": f"{sys_cur}\n\n{doc_hint}"}
                elif isinstance(sys_cur, list):
                    sys_txt = "\n".join(
                        str(b.get("text", ""))
                        for b in sys_cur
                        if isinstance(b, dict) and b.get("type") == "text"
                    )
                    # Validate non-text system blocks identically to count_tokens_planner
                    if any(not isinstance(b, dict) or b.get("type") != "text" or not isinstance(b.get("text"), str) for b in sys_cur):
                        raise ValueError("system must contain only text blocks")
                    norm_body = {
                        **norm_body,
                        "system": f"{sys_txt}\n\n{doc_hint}".strip() if sys_txt else doc_hint,
                    }
                elif sys_cur is None or sys_cur == "":
                    norm_body = {**norm_body, "system": doc_hint}

            def _encode_count(
                msgs_c: list[dict[str, Any]],
                tools_c: Optional[list[dict[str, Any]]],
                effort_c: Optional[str],
            ) -> int:
                eff_tools_c = tools_c
                if norm_body.get("tool_choice") is not None:
                    tc_plan_ct = tool_choice_governor.resolve_anthropic_messages(
                        tools_c, norm_body.get("tool_choice")
                    )
                    eff_tools_c = list(tc_plan_ct.effective_tools) if tc_plan_ct.effective_tools else None
                if any(isinstance(m.get("content"), list) for m in msgs_c):
                    toks_mm, _ = _render_multimodal_messages_segment(
                        msgs_c,
                        0,
                        tools=eff_tools_c,
                        reasoning_effort=effort_c,
                        encode_text_fn=lambda s: list(tokenizer.encode(s, add_special_tokens=False).ids),
                        vision_encoder=venc_ct,
                    )
                    return len(toks_mm)
                rendered_c = render_inkling2_prompt(msgs_c, tools=eff_tools_c, reasoning_effort=effort_c)
                return len(tokenizer.encode(rendered_c, add_special_tokens=False).ids)

            return count_tokens_planner.count_tokens(
                norm_body,
                encode_fn=_encode_count,
                max_context=max_context,
                advertised_context=eff_advertised_context,
                vision_enabled=(venc_ct is not None),
            )

        try:
            res_c = await asyncio.to_thread(_run_count_sync)
        except (ValueError, TypeError, OverflowError) as exc:
            return _invalid_request(str(exc), anthropic=True)
        return JSONResponse(
            status_code=200,
            content=res_c.to_anthropic_response(),
            headers=res_c.to_extended_headers(),
        )

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request):
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        if preempt_watcher.draining:
            return JSONResponse(
                status_code=503,
                content={
                    "type": "error",
                    "error": {
                        "type": "overloaded_error",
                        "message": "TPU node received Spot preemption notice and is draining; retry on replacement.",
                    },
                },
            )
        if numerical_canary is not None and not numerical_canary.healthy:
            return JSONResponse(
                status_code=503,
                content={
                    "type": "error",
                    "error": {
                        "type": "overloaded_error",
                        "message": "TPU node failed its numerical integrity check; retry on a healthy node.",
                    },
                },
            )
        body, body_err = await _parse_json_body(request, anthropic=True)
        if body_err is not None or body is None:
            return body_err
        return await _dispatch_generation(request, body, _generate_anthropic, anthropic=True)

    async def _generate_anthropic(body: dict[str, Any], call: _GenerationCall) -> Any:
        venc_a = _active_vision_encoder()

        def _prep_anthropic_sync():
            dl_a = _extract_request_deadline(call.headers)
            b_a, docs_a, hint_a = _preprocess_anthropic_body(
                body, include_pdf_images=(venc_a is not None)
            )
            bps_a = anthropic_cache_planner.extract_breakpoints(b_a)
            msgs_a, tls_a, eff_a = _anthropic_to_openai_messages(b_a, vision_encoder=venc_a)
            verdict_a = tool_loop_breaker.evaluate_messages(msgs_a)
            if verdict_a.action == "inject_loop_warning":
                msgs_a = tool_loop_breaker.apply_warning_if_needed(msgs_a, verdict_a)
            elif verdict_a.action == "reject_runaway_loop":
                # On /v1/messages (Claude Code), nudge instead of HTTP 400 so the live session
                # breaks its loop and ends/pivots cleanly without crashing the conversation.
                nudge_msg = {
                    "role": "system",
                    "content": (
                        "STOP REPEATING THE SAME TOOL CALL. Your last tool calls repeated without progress. "
                        "If waiting on a background task or monitor, end your turn immediately with zero tool calls; "
                        "otherwise take a different action or report the blocker."
                    ),
                }
                if not msgs_a or msgs_a[-1] != nudge_msg:
                    msgs_a = [*msgs_a, nudge_msg]
            raw_max_a = b_a.get("max_tokens")
            if isinstance(raw_max_a, bool):
                raise ValueError("max_tokens must be an integer")
            max_tok_a = int(raw_max_a if raw_max_a is not None else 4096)
            if max_tok_a < 1:
                raise ValueError("max_tokens must be positive")
            samp_a = parse_request_sampling_params(
                b_a,
                default_temperature=default_temperature,
                default_top_p=default_top_p,
                vocab_size=max(_tok_vocab_n, 201_088),
            )
            lb_a = (
                logit_bias_compiler.compile(b_a["logit_bias"])
                if b_a.get("logit_bias") is not None
                else None
            )
            s_args_a = _sampling_submission_args(samp_a, lb_a)
            raw_stop = b_a.get("stop_sequences")
            if raw_stop is not None and (
                not isinstance(raw_stop, list) or any(not isinstance(s, str) for s in raw_stop)
            ):
                raise ValueError("stop_sequences must be a list of strings")
            stops_a = tuple(s for s in (raw_stop or ()) if s)
            return dl_a, b_a, docs_a, hint_a, bps_a, msgs_a, tls_a, eff_a, max_tok_a, samp_a, s_args_a, stops_a

        try:
            (
                deadline,
                body,
                documents,
                citation_hint,
                anth_breakpoints,
                messages,
                tools,
                reasoning_effort,
                max_tokens,
                sampling,
                sampling_args,
                stop_strings,
            ) = await asyncio.to_thread(_prep_anthropic_sync)
        except (ValueError, TypeError, OverflowError) as exc:
            return _invalid_request(str(exc), anthropic=True)

        messages = _prepend_instruction(messages, citation_hint)
        raw_tools_a = tools
        tc_plan_a = None
        if body.get("tool_choice") is not None:
            try:
                tc_plan_a = tool_choice_governor.resolve_anthropic_messages(tools, body.get("tool_choice"))
            except (ToolChoiceConstraintError, ValueError) as exc:
                return _invalid_request(str(exc), anthropic=True)
            tools = list(tc_plan_a.effective_tools) if tc_plan_a.effective_tools else None
        stream = bool(body.get("stream", False))
        temperature, top_p = sampling.temperature, sampling.top_p

        pre_est_a = await _estimate_prompt(messages, tools, call)
        if _allow_early_pretoken_400 and pre_est_a.guaranteed_over_context:
            max_prompt = max(1, max_context - 1)
            return _invalid_request(
                f"prompt is too long: >= {pre_est_a.strict_lower_bound_tokens} tokens > {max_prompt} maximum",
                anthropic=True,
            )

        try:
            messages, prompt_tokens, prompt_plan_c, page_hashes_c = await asyncio.to_thread(
                _render_and_encode_guarded, messages, tools, reasoning_effort
            )
        except CompactionBudgetExceeded as exc:
            return _invalid_request(str(exc), anthropic=True)
        vision_spans_c = prompt_plan_c.vision_spans
        input_digest_c = prompt_plan_c.last_message_digest
        if not pre_est_a.is_compaction:
            pretokenization_guard.observe_actual_encoding(pre_est_a, len(prompt_tokens))
        if len(prompt_tokens) >= max_context:
            max_prompt = max(1, max_context - 1)
            return _invalid_request(
                f"prompt is too long: {len(prompt_tokens)} tokens > {max_prompt} maximum",
                anthropic=True,
            )

        max_tokens = min(max_tokens, max_context - len(prompt_tokens))
        deadline_error = _prefill_budget_error(deadline, anthropic=True)
        if deadline_error is not None:
            return deadline_error
        advisory = compaction_advisor.evaluate(
            messages,
            prompt_tokens=len(prompt_tokens),
            reserved_output_tokens=max_tokens,
            require_user_boundary=True,
        )
        call.response_headers.update(compaction_advisor.format_advisory_headers(advisory))

        loop = asyncio.get_running_loop()
        limited = call.reserve(len(prompt_tokens), max_tokens, anthropic=True)
        if limited is not None:
            return limited
        deadline_args_a, admitted_fut_a = _make_deadline_gate(
            deadline, loop, wait_on_stream=stream
        )
        req_id, out_q = call.submit(
            prompt_tokens,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop_strings=stop_strings,
            loop=loop,
            vision_spans=vision_spans_c,
            precomputed_page_hashes=page_hashes_c,
            **sampling_args,
            **deadline_args_a,
        )
        await asyncio.to_thread(_maybe_observe_autopin, messages, tools, reasoning_effort, prompt_tokens)
        msg_id = f"msg_{req_id}"

        if stream:
            stream_deadline_err_a = await _await_stream_admission(
                call, deadline, admitted_fut_a, anthropic=True
            )
            if stream_deadline_err_a is not None:
                return stream_deadline_err_a
            async def _anth_sse() -> AsyncIterator[bytes]:
                pending_get: Optional[asyncio.Task[Any]] = None
                try:
                    yield _sse_event(
                        "message_start",
                        {
                            "type": "message_start",
                            "message": {
                                "id": msg_id,
                                "type": "message",
                                "role": "assistant",
                                "model": model_id,
                                "content": [],
                                "stop_reason": None,
                                "stop_sequence": None,
                                "usage": {"input_tokens": len(prompt_tokens), "output_tokens": 0},
                            },
                        },
                    )
                    blk_idx = -1
                    cur_type: Optional[str] = None
                    open_tool_indices: dict[int, int] = {}
                    s_reason_a: list[str] = []
                    cur_thinking_buf_a: list[str] = []
                    s_content_a: list[str] = []
                    s_tcs_a: list[dict[str, Any]] = []
                    terminal: Optional[dict[str, Any]] = None

                    citation_enabled = any(doc.citations_enabled for doc in documents)
                    citation_text: list[str] = []

                    def _close_open() -> Optional[bytes]:
                        nonlocal cur_type, blk_idx
                        if cur_type is None:
                            return None
                        previous_type, cur_type = cur_type, None
                        if previous_type == "citation_text":
                            frames: list[bytes] = []
                            blocks_c = anthropic_doc_bridge.parse_assistant_citations(
                                "".join(citation_text), documents
                            )
                            citation_text.clear()
                            for block_c in blocks_c:
                                blk_idx += 1
                                frames.append(
                                    _sse_event(
                                        "content_block_start",
                                        {
                                            "type": "content_block_start",
                                            "index": blk_idx,
                                            "content_block": {"type": "text", "text": "", "citations": []},
                                        },
                                    )
                                )
                                frames.append(
                                    _sse_event(
                                        "content_block_delta",
                                        {
                                            "type": "content_block_delta",
                                            "index": blk_idx,
                                            "delta": {"type": "text_delta", "text": block_c["text"]},
                                        },
                                    )
                                )
                                for citation in block_c.get("citations", ()):
                                    frames.append(
                                        _sse_event(
                                            "content_block_delta",
                                            {
                                                "type": "content_block_delta",
                                                "index": blk_idx,
                                                "delta": {"type": "citations_delta", "citation": citation},
                                            },
                                        )
                                    )
                                frames.append(
                                    _sse_event("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                                )
                            return b"".join(frames)
                        stop_ev = _sse_event("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                        if previous_type == "thinking":
                            try:
                                sig = thinking_signature_codec.sign_thinking(
                                    "".join(cur_thinking_buf_a), model_id=model_id, block_index=blk_idx
                                )
                            except Exception:
                                # Keep the block open so the error path closes it with content_block_stop.
                                cur_type = previous_type
                                raise
                            cur_thinking_buf_a.clear()
                            sig_ev = _sse_event(
                                "content_block_delta",
                                thinking_signature_codec.format_sse_signature_delta(blk_idx, sig),
                            )
                            return sig_ev + stop_ev
                        return stop_ev

                    def _append_text(text: str):
                        nonlocal cur_type, blk_idx
                        s_content_a.append(text)
                        target = "citation_text" if citation_enabled else "text"
                        if cur_type != target:
                            closing = _close_open()
                            if closing:
                                yield closing
                            cur_type = target
                            if not citation_enabled:
                                blk_idx += 1
                                yield _sse_event(
                                    "content_block_start",
                                    {
                                        "type": "content_block_start",
                                        "index": blk_idx,
                                        "content_block": {"type": "text", "text": ""},
                                    },
                                )
                        if citation_enabled:
                            citation_text.append(text)
                        else:
                            yield _sse_event(
                                "content_block_delta",
                                {
                                    "type": "content_block_delta",
                                    "index": blk_idx,
                                    "delta": {"type": "text_delta", "text": text},
                                },
                            )

                    def _close_open_on_error() -> bytes:
                        nonlocal cur_type
                        frames_err: list[bytes] = []
                        if cur_type == "citation_text":
                            # No content_block_start was emitted while buffering citation_text
                            citation_text.clear()
                            cur_type = None
                        elif cur_type is not None:
                            closed_blk = blk_idx
                            # Close the block without computing the thinking signature:
                            # the error path must always be able to terminate the block.
                            cur_type = None
                            frames_err.append(_sse_event("content_block_stop", {"type": "content_block_stop", "index": closed_blk}))
                            for k_ti, v_bi in list(open_tool_indices.items()):
                                if v_bi == closed_blk:
                                    open_tool_indices.pop(k_ti, None)
                        for _, rem_bi in sorted(open_tool_indices.items(), key=lambda kv: kv[1]):
                            frames_err.append(
                                _sse_event("content_block_stop", {"type": "content_block_stop", "index": rem_bi})
                            )
                        open_tool_indices.clear()
                        return b"".join(frames_err)

                    try:
                        while True:
                            if pending_get is None:
                                pending_get = asyncio.ensure_future(aget_stream_item(out_q, loop))
                            done_set, _ = await asyncio.wait({pending_get}, timeout=sse_heartbeat_s)
                            if not done_set:
                                if not _scheduler_is_alive():
                                    call.record_error("scheduler_stopped")
                                    c_err = _close_open_on_error()
                                    if c_err:
                                        yield c_err
                                    yield _sse_event(
                                        "error",
                                        {"type": "error", "error": {"type": "api_error", "message": "Scheduler thread stopped unexpectedly"}},
                                    )
                                    return
                                yield b": keepalive\n\n"
                                continue
                            item = pending_get.result()
                            pending_get = None
                            if item is None or "error" in item:
                                err_code_a = (
                                    "generation_incomplete"
                                    if item is None
                                    else str(item.get("error_code") or "scheduler_error")
                                )
                                call.record_error(err_code_a, item=item)
                                err_a = "Generation ended without a terminal result." if item is None else item["error"]
                                err_code_l = str((item or {}).get("error_code") or "").lower()
                                http_st_a = (item or {}).get("http_status")
                                anth_err_type = (
                                    "overloaded_error"
                                    if (
                                        http_st_a in (429, 503, 504)
                                        or any(k in err_code_l for k in ("kv", "overload", "deadline", "budget", "capacity"))
                                    )
                                    else "api_error"
                                )
                                c_err = _close_open_on_error()
                                if c_err:
                                    yield c_err
                                yield _sse_event(
                                    "error", {"type": "error", "error": {"type": anth_err_type, "message": err_a}}
                                )
                                return
                            if item.get("done"):
                                terminal = item
                                break
                            call.on_chunk()
                            if item.get("reasoning"):
                                s_reason_a.append(item["reasoning"])
                                if cur_type != "thinking":
                                    c = _close_open()
                                    if c:
                                        yield c
                                    blk_idx += 1
                                    cur_type = "thinking"
                                    yield _sse_event(
                                        "content_block_start",
                                        {"type": "content_block_start", "index": blk_idx, "content_block": {"type": "thinking", "thinking": ""}},
                                    )
                                cur_thinking_buf_a.append(item["reasoning"])
                                yield _sse_event(
                                    "content_block_delta",
                                    {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "thinking_delta", "thinking": item["reasoning"]}},
                                )
                            if item.get("content"):
                                for frame in _append_text(item["content"]):
                                    yield frame
                            # Stream tool_use blocks incrementally token-by-token (fixes 15-25s silent pause on large tool calls!)
                            for tcd in item.get("tool_call_deltas") or []:
                                t_idx = int(tcd.get("index", 0))
                                fn_d = tcd.get("function") or {}
                                if t_idx not in open_tool_indices:
                                    c = _close_open()
                                    if c:
                                        yield c
                                    blk_idx += 1
                                    cur_type = "tool_use"
                                    open_tool_indices[t_idx] = blk_idx
                                    yield _sse_event(
                                        "content_block_start",
                                        {
                                            "type": "content_block_start",
                                            "index": blk_idx,
                                            "content_block": {
                                                "type": "tool_use",
                                                "id": tcd.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                                                "name": fn_d.get("name", ""),
                                                "input": {},
                                            },
                                        },
                                    )
                                arg_piece = fn_d.get("arguments", "")
                                if arg_piece:
                                    yield _sse_event(
                                        "content_block_delta",
                                        {
                                            "type": "content_block_delta",
                                            "index": open_tool_indices[t_idx],
                                            "delta": {"type": "input_json_delta", "partial_json": arg_piece},
                                        },
                                    )
                            for tc in item.get("tool_calls") or []:
                                s_tcs_a.append(tc)
                                t_idx = int(tc.get("index", -1))
                                if t_idx in open_tool_indices:
                                    open_tool_indices.pop(t_idx, None)
                                    c = _close_open()
                                    if c:
                                        yield c
                                else:
                                    c = _close_open()
                                    if c:
                                        yield c
                                    blk_idx += 1
                                    fn = tc.get("function") or {}
                                    yield _sse_event(
                                        "content_block_start",
                                        {
                                            "type": "content_block_start",
                                            "index": blk_idx,
                                            "content_block": {
                                                "type": "tool_use",
                                                "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                                                "name": fn.get("name", ""),
                                                "input": {},
                                            },
                                        },
                                    )
                                    yield _sse_event(
                                        "content_block_delta",
                                        {
                                            "type": "content_block_delta",
                                            "index": blk_idx,
                                            "delta": {"type": "input_json_delta", "partial_json": fn.get("arguments", "{}")},
                                        },
                                    )
                                    yield _sse_event("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                    except (asyncio.CancelledError, GeneratorExit, ClientDisconnect):
                        if not call._accounting_recorded:
                            call.record_error("client_disconnected")
                        raise
                    except Exception as exc:
                        call.record_error("scheduler_error")
                        c_err = _close_open_on_error()
                        if c_err:
                            yield c_err
                        anth_type = "overloaded_error" if _exception_is_overloaded(exc) else "api_error"
                        yield _sse_event(
                            "error",
                            {"type": "error", "error": {"type": anth_type, "message": str(exc) or type(exc).__name__}},
                        )
                        return

                    if terminal is None:
                        call.record_error("generation_incomplete")
                        c_err = _close_open_on_error()
                        if c_err:
                            yield c_err
                        yield _sse_event(
                            "error",
                            {"type": "error", "error": {"type": "api_error", "message": "Generation ended without a result"}},
                        )
                        return
                    # The scheduler flushes its stop holdback before sending this terminal item.
                    fr = terminal["finish_reason"]
                    s_tcs_a, bad_tc = _finalize_stream_tool_calls(s_tcs_a, tools, fr, tool_call_healer)
                    if bad_tc:
                        call.record_error("tool_call_invalid", item=terminal)
                        c_err = _close_open_on_error()
                        if c_err:
                            yield c_err
                        yield _sse_event(
                            "error",
                            {"type": "error", "error": {"type": "api_error", "message": "Assistant produced invalid tool-call arguments."}},
                        )
                        return
                    comp_n = int(terminal["completion_tokens"])
                    matched_stop_a = terminal.get("stop_sequence")
                    stop_reason = (
                        "tool_use" if fr == "tool_calls" else ("max_tokens" if fr == "length" else "end_turn")
                    )
                    call.finish(
                        prompt_tokens=terminal["prompt_tokens"],
                        cached_tokens=int(terminal.get("cached_tokens", 0)),
                        completion_tokens=comp_n,
                        finish_reason=fr,
                        accounting=terminal.get("request_accounting"),
                    )
                    await asyncio.to_thread(
                        partial(
                            _maybe_record_turn_tokens,
                            messages,
                            tools,
                            reasoning_effort,
                            prompt_tokens,
                            s_reason_a,
                            s_content_a,
                            s_tcs_a,
                            fr,
                            terminal.get("generated_tokens_before_eos"),
                            terminal.get("stopped_token_id"),
                            precomputed_input_digest=input_digest_c,
                            vision_spans=vision_spans_c,
                        )
                    )
                    c = _close_open()
                    if c:
                        yield c
                    yield _sse_event(
                        "message_delta",
                        {
                            "type": "message_delta",
                            "delta": {
                                "stop_reason": ("stop_sequence" if matched_stop_a is not None else stop_reason),
                                "stop_sequence": matched_stop_a,
                            },
                            "usage": {"output_tokens": comp_n},
                        },
                    )
                    yield _sse_event("message_stop", {"type": "message_stop"})
                except (asyncio.CancelledError, GeneratorExit, ClientDisconnect):
                    if not call._accounting_recorded:
                        call.record_error("client_disconnected")
                    raise
                except Exception as exc:
                    call.record_error("scheduler_error")
                    c_err = _close_open_on_error()
                    if c_err:
                        yield c_err
                    anth_type = "overloaded_error" if _exception_is_overloaded(exc) else "api_error"
                    yield _sse_event(
                        "error",
                        {"type": "error", "error": {"type": anth_type, "message": str(exc) or type(exc).__name__}},
                    )
                finally:
                        if pending_get is not None and not pending_get.done():
                            pending_get.cancel()
                        call.close()

            return _GenerationStream(_anth_sse(), call)

        reason_parts: list[str] = []
        content_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        finish_reason = "stop"
        prompt_n = len(prompt_tokens)
        cached_n_a = 0
        comp_n = 0
        gen_before_eos_a: Any = None
        stopped_tid_a: Optional[int] = None
        matched_stop_a: Optional[str] = None
        while True:
            item = await aget_stream_item(out_q, loop)
            if item is None:
                break
            if "error" in item:
                return _scheduler_error_response(call, item, anthropic=True)
            if item.get("done"):
                finish_reason = item["finish_reason"]
                prompt_n = item["prompt_tokens"]
                cached_n_a = int(item.get("cached_tokens", 0))
                comp_n = item["completion_tokens"]
                gen_before_eos_a = item.get("generated_tokens_before_eos")
                stopped_tid_a = item.get("stopped_token_id")
                matched_stop_a = item.get("stop_sequence")
                call.finish(
                    prompt_tokens=prompt_n,
                    cached_tokens=cached_n_a,
                    completion_tokens=comp_n,
                    finish_reason=finish_reason,
                    accounting=item.get("request_accounting"),
                )
                continue
            call.on_chunk()
            if item.get("reasoning"):
                reason_parts.append(item["reasoning"])
            if item.get("content"):
                content_parts.append(item["content"])
            if item.get("tool_calls"):
                tool_calls.extend(item["tool_calls"])

        incomplete = call.incomplete_response(anthropic=True)
        if incomplete is not None:
            return incomplete

        await asyncio.to_thread(
            partial(
                _maybe_record_turn_tokens,
                messages,
                tools,
                reasoning_effort,
                prompt_tokens,
                reason_parts,
                content_parts,
                tool_calls,
                finish_reason,
                gen_before_eos_a,
                stopped_tid_a,
                precomputed_input_digest=input_digest_c,
                vision_spans=vision_spans_c,
            )
        )

        if tc_plan_a is not None:
            post_tc_a = tool_choice_governor.postprocess_assistant_output(
                tc_plan_a,
                text="".join(content_parts),
                tool_calls=tool_calls,
                strict=False,
            )
            tool_calls = list(post_tc_a.tool_calls)
            if not tool_calls and finish_reason == "tool_calls":
                finish_reason = "stop"

        blocks: list[dict[str, Any]] = []
        if reason_parts:
            blocks.append(
                thinking_signature_codec.attach_signature_to_block(
                    {"type": "thinking", "thinking": sanitize_utf8_text_strict("".join(reason_parts))},
                    model_id=model_id,
                    block_index=len(blocks),
                )
            )
        if content_parts:
            blocks.extend(
                anthropic_doc_bridge.parse_assistant_citations(
                    sanitize_utf8_text_strict("".join(content_parts)), documents
                )
            )
        if tool_calls and tools:
            tool_calls, _ = tool_call_healer.validate_and_heal_batch(tool_calls, tools)
        for tc in tool_calls:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments")
            if not raw_args:
                inp_obj: dict[str, Any] = {}
            else:
                try:
                    parsed_inp = json.loads(raw_args)
                    inp_obj = parsed_inp if isinstance(parsed_inp, dict) else {"value": parsed_inp}
                except Exception:
                    inp_obj = {"_raw_arguments": str(raw_args)}
            blocks.append(
                {
                    "type": "tool_use",
                    "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                    "name": fn.get("name", ""),
                    "input": inp_obj,
                }
            )
        stop_reason = (
            "tool_use"
            if finish_reason == "tool_calls"
            else ("max_tokens" if finish_reason == "length" else "end_turn")
        )
        if anth_breakpoints:
            bp_iter = iter(anth_breakpoints)

            def _enc_bp_len(pref_msgs: Sequence[dict[str, Any]], inc_tools: bool) -> int:
                spec_cur = next(bp_iter)
                sub_tools = (raw_tools_a[:spec_cur.tool_prefix_count] if raw_tools_a and inc_tools else None)
                if any(isinstance(m.get("content"), list) for m in pref_msgs):
                    bp_toks = _render_and_encode_plan(
                        list(pref_msgs), sub_tools, reasoning_effort, venc=venc_a
                    )
                    return len(bp_toks)
                rendered_bp = render_inkling2_prompt(
                    list(pref_msgs), tools=sub_tools, reasoning_effort=reasoning_effort
                )
                return len(tokenizer.encode(rendered_bp, add_special_tokens=False).ids)

            bp_plan = await asyncio.to_thread(
                anthropic_cache_planner.resolve_token_offsets,
                anth_breakpoints,
                encode_prefix_len_fn=_enc_bp_len,
                total_prompt_tokens=prompt_n,
            )
            anth_usage = anthropic_cache_planner.attribute_usage(
                total_prompt_tokens=prompt_n,
                matched_cached_tokens=cached_n_a,
                token_plan=bp_plan,
            ).to_anthropic_usage_dict(comp_n)
        else:
            anth_usage = {"input_tokens": prompt_n, "output_tokens": comp_n}
        return {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": model_id,
            "content": blocks,
            "stop_reason": "stop_sequence" if matched_stop_a is not None else stop_reason,
            "stop_sequence": matched_stop_a,
            "usage": anth_usage,
        }

    async def _execute_offline_batches() -> None:
        pending_result: Optional[Tuple[str, Any, dict[str, Any]]] = None
        while True:
            try:
                if pending_result is not None:
                    batch_id, item, outcome = pending_result
                    record_dispatched = getattr(offline_batch_spooler, "record_dispatched_item_result", None)
                    if callable(record_dispatched):
                        await _batch_transaction(
                            record_dispatched,
                            batch_id,
                            item.custom_id,
                            dispatch_generation=item.dispatch_generation,
                            **outcome,
                        )
                    else:
                        # Only older test doubles lack the generation-fenced API.
                        await _batch_transaction(
                            offline_batch_spooler.record_item_result,
                            batch_id,
                            item.custom_id,
                            **outcome,
                        )
                    pending_result = None
                batch_work_ready.clear()
                if not (await _batch_transaction(offline_batch_spooler.stats))["queued_items"]:
                    if not batch_work_ready.is_set():
                        await batch_work_ready.wait()
                    continue
                n_active = len(getattr(scheduler, "_active", ())) + len(getattr(scheduler, "_prefilling", ()))
                n_pending = len(getattr(scheduler, "_pending", ()))
                inbox = getattr(scheduler, "_inbox", None)
                if inbox is not None and not inbox.empty():
                    n_pending += 1
                inflight, idle_s = activity.snapshot(scheduler_busy=bool(n_active or n_pending))
                if (
                    _scheduler_is_alive()
                    and not preempt_watcher.draining
                    and (numerical_canary is None or numerical_canary.healthy)
                ):
                    eng_cur = getattr(scheduler, "engine", _eng_init)
                    pages = int(getattr(eng_cur, "global_kv_pages", 0) or 0)
                    # free_page_count drains device reclaims and is scheduler-thread-only.
                    free = getattr(eng_cur, "_free_pages", None)
                    cache = getattr(eng_cur, "prefix_cache", None)
                    free_pages = (
                        pages
                        if free is None
                        else len(free) + int(getattr(cache, "evictable_page_count", 0) or 0)
                    )
                    free_slots_cap, _, _ = _available_inference_capacity(fallback_slots=1)
                    leased = await _batch_transaction(
                        offline_batch_spooler.pop_dispatchable_items,
                        active_interactive_count=max(n_active, inflight),
                        pending_interactive_count=n_pending,
                        last_interactive_completed_age_s=idle_s,
                        free_slots=min(1, free_slots_cap),
                        free_hbm_ratio=(free_pages / pages if pages else 1.0),
                    )
                    if leased:
                        batch_id, item = leased[0]
                        # Its own tenant: batch decode must not raise the fair-share
                        # counter of unlabeled interactive clients ("default").
                        call = _GenerationCall(
                            "offline-batch",
                            "background",
                            large_body=item.estimated_prompt_tokens > 8 * 1024,
                            track_activity=False,
                            enforce_rate_limits=False,
                        )
                        try:
                            result = await _generate_chat({**item.body, "stream": False}, call)
                            if isinstance(result, Response):
                                parsed_body = await asyncio.to_thread(json.loads, result.body)
                                if result.status_code >= 400:
                                    err_obj = parsed_body.get("error", {})
                                    err_msg = (
                                        err_obj.get("message")
                                        if isinstance(err_obj, dict)
                                        else str(err_obj)
                                    )
                                    outcome = {"error": str(err_msg or f"HTTP {result.status_code}")}
                                else:
                                    outcome = {"response_body": parsed_body}
                            else:
                                outcome = {"response_body": result}
                        except Exception as exc:
                            outcome = {"error": str(exc).strip() or type(exc).__name__}
                        finally:
                            call.close()
                        # Preserve the completed result across transient database failures.
                        pending_result = (batch_id, item, outcome)
                        continue
                # Queued work waits for interactive traffic to settle and then checks idle headroom.
                await asyncio.sleep(batch_poll_interval_s)
            except Exception:
                logging.getLogger(__name__).exception("Offline batch executor failed; retrying")
                await asyncio.sleep(batch_poll_interval_s)

    from .qgre_backend_contract_v1 import mount_qgre_backend_contract_v1

    app.state.qgre_contract_registry = mount_qgre_backend_contract_v1(
        app,
        scheduler=scheduler,
        tokenizer=tokenizer,
        model_id=model_id,
        max_context=max_context,
        api_key=api_key,
        check_api_key=_check_api_key,
        render_chat_fn=_render_and_encode_guarded,
        aget_stream_item=aget_stream_item,
        scheduler_is_alive=_scheduler_is_alive,
        is_preempting=lambda: bool(preempt_watcher.draining),
        is_canary_healthy=lambda: numerical_canary is None or bool(numerical_canary.healthy),
        submit_keywords=frozenset(submit_keywords),
        submit_accepts_kwargs=submit_accepts_kwargs,
        heartbeat_s=sse_heartbeat_s,
        default_temperature=V3_DEFAULT_TEMPERATURE,
        default_top_p=V3_DEFAULT_TOP_P,
    )

    return app


def _build_compile_cache_tag(
    *,
    max_context: int,
    kv_mode: str,
    draft_depth: int,
    max_batch_size: int,
    quest_topk_pages: int = 0,
    libtpu_init_args: Optional[str] = None,
) -> str:
    """Build a deterministic compile-cache tag covering static HLO shapes and XLA flags."""
    parts = [f"ctx{int(max_context)}", str(kv_mode), f"d{int(draft_depth)}", f"b{int(max_batch_size)}"]
    if int(quest_topk_pages) > 0:
        parts.append(f"q{int(quest_topk_pages)}")
    raw_flags = (
        os.environ.get("LIBTPU_INIT_ARGS", "")
        if libtpu_init_args is None
        else str(libtpu_init_args)
    ).strip()
    if raw_flags:
        flags_sha8 = hashlib.sha256(raw_flags.encode("utf-8")).hexdigest()[:8]
        parts.append(f"f{flags_sha8}")
    return "-".join(parts)


def _parse_batch_draft_depths(raw: Any) -> Optional[dict[int, int]]:
    """Parse `batch_draft_depths` from `None`, a `{batch: depth}` mapping, or `'1:7,2:7,8:3'` string."""
    if raw is None:
        env_raw = os.environ.get("TORAD_BATCH_DRAFT_DEPTHS", "").strip()
        if not env_raw:
            return None
        raw = env_raw
    if isinstance(raw, Mapping):
        out_map: dict[int, int] = {}
        for k, v in raw.items():
            b_val = int(k)
            d_val = int(v)
            if b_val <= 0 or d_val < 0 or d_val > 15:
                raise ValueError(f"Invalid batch_draft_depths entry {k!r}:{v!r}")
            out_map[b_val] = d_val
        return out_map or None
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        out_str: dict[int, int] = {}
        for item in s.split(","):
            piece = item.strip()
            if not piece:
                continue
            if ":" not in piece:
                raise ValueError(f"Invalid --batch-draft-depths entry {piece!r}; expected 'batch:depth'")
            b_s, d_s = piece.split(":", 1)
            b_val = int(b_s.strip())
            d_val = int(d_s.strip())
            if b_val <= 0 or d_val < 0 or d_val > 15:
                raise ValueError(f"Out-of-range --batch-draft-depths entry {piece!r}")
            out_str[b_val] = d_val
        return out_str or None
    raise ValueError(f"Unsupported batch_draft_depths value: {raw!r}")


def _supports_callable_kw(fn: Any, kw_name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if kw_name in params:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _load_startup_vision_encoder(
    mmproj_source: Optional[str],
    *,
    cache_dir: Path,
    mesh: Optional[Any] = None,
    expected_sha256: Optional[str] = None,
) -> Optional[Any]:
    """Load `Inkling2vWeights` + `Inkling2vEncoder` onto `mesh` ahead of HBM KV budget sizing."""
    from models.inkling2_small.loader.mmproj_loader import (
        load_inkling2v_weights,
        resolve_or_download_mmproj_gguf,
    )
    from models.inkling2_small.vision.inkling2v import Inkling2vEncoder

    mmproj_path = resolve_or_download_mmproj_gguf(
        mmproj_source,
        cache_dir=cache_dir,
        expected_sha256=expected_sha256,
    )
    v_weights = load_inkling2v_weights(mmproj_path, mesh=mesh)
    return Inkling2vEncoder(v_weights, mesh=mesh)


def run_v3_gguf_server(
    *,
    model_source: str,
    tokenizer_source: Optional[str],
    dspark_source: Optional[str],
    host: str,
    port: int,
    model_id: str,
    max_context: int,
    advertised_context: Optional[int] = None,
    max_batch_size: int,
    global_kv_pages: int,
    kv_mode: str,
    api_key: Optional[str],
    log_level: str,
    draft_depth: int = 7,
    idle_offload_ttl_s: float = 1800.0,
    host_kv_gb: float = 224.0,
    kv_disk_cache_dir: Optional[str] = None,
    kv_disk_gb: float = 256.0,
    system_prefix_file: Optional[str] = None,
    quest_topk_pages: int = 0,
    export_checkpoint: Optional[str] = None,
    mmproj_source: Optional[str] = None,
    disable_mmproj: bool = False,
    batch_draft_depths: Optional[Any] = None,
    compact_snapshots: Optional[bool] = None,
    hicache_write_through: Optional[bool] = None,
    quest_min_context_tokens: Optional[int] = None,
) -> int:
    """Boot the direct-GGUF 4-chip TPU v5p-8 v3 engine directly from a local `.gguf` or HTTPS URL."""
    if compact_snapshots is not None:
        os.environ["TORAD_TPU_COMPACT_SNAPSHOTS"] = "1" if compact_snapshots else "0"
    if hicache_write_through is not None:
        os.environ["TORAD_TPU_HICACHE_WRITE_THROUGH"] = "1" if hicache_write_through else "0"
    if quest_min_context_tokens is not None:
        os.environ["TORAD_TPU_QUEST_MIN_CONTEXT_TOKENS"] = str(int(quest_min_context_tokens))
    if str(kv_mode).strip().lower() == "auto":
        from models.inkling2_small.serving.cli import resolve_kv_mode

        kv_mode = resolve_kv_mode(
            kv_mode,
            max_batch_size=max_batch_size,
            max_context=max_context,
            model=model_source,
        )
    if kv_mode not in V3_DIRECT_GGUF_KV_MODES:
        raise ValueError(
            f"Unsupported --kv-mode={kv_mode!r} for direct-GGUF v3 serving; "
            f"supported modes are {V3_DIRECT_GGUF_KV_MODES}."
        )
    if draft_depth < 0 or draft_depth > 15:
        raise ValueError(f"--draft-depth must be in [0, 15], got {draft_depth}")
    parsed_batch_draft_depths = _parse_batch_draft_depths(batch_draft_depths)

    if (
        model_source
        and not model_source.startswith(("http://", "https://", "gs://", "s3://"))
        and model_source.lower().endswith(".gguf")
        and Path(model_source).is_file()
        and os.environ.get("TORAD_TPU_PREBOOT_GGUF_AUDIT", "1") != "0"
    ):
        from models.inkling2_small.serving.gguf_checkpoint_integrity import (
            ModelArtifactIntegrityAuditorV3,
        )

        audit_rep = ModelArtifactIntegrityAuditorV3().audit_gguf_file(model_source)
        if not audit_rep.passed:
            raise ValueError(
                f"Pre-boot GGUF integrity audit failed for {model_source!r}: "
                + "; ".join(audit_rep.errors)
            )

    from models.inkling2_small.serving.prefill_ici import ensure_v5p_libtpu_flags

    ensure_v5p_libtpu_flags()

    import jax
    import jax.numpy as jnp

    compile_cache_raw = os.environ.get(
        "TORAD_TPU_COMPILE_CACHE_DIR", str(Path.home() / ".cache" / "torad-tpu-jax-cache")
    ).strip()
    compile_cache_path = None
    compile_cache_lock_fh = None
    if compile_cache_raw and compile_cache_raw.lower() != "none":
        base_cache_path = Path(compile_cache_raw).expanduser()
        base_cache_path.mkdir(parents=True, exist_ok=True)
        # Claim exclusive per-process ownership of the local JAX compile cache directory so a
        # second process on the same host can never write partial files concurrently with our
        # uploader; if another live process owns `base_cache_path`, isolate into a PID-scoped dir.
        compile_cache_path = base_cache_path
        if fcntl is not None:
            lock_path = base_cache_path.parent / f".{base_cache_path.name}.lock"
            fh = open(lock_path, "a+b")
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                compile_cache_lock_fh = fh
            except BlockingIOError:
                fh.close()
                compile_cache_path = base_cache_path.parent / f"{base_cache_path.name}.pid-{os.getpid()}"
                compile_cache_path.mkdir(parents=True, exist_ok=True)
                iso_fh = open(
                    compile_cache_path.parent / f".{compile_cache_path.name}.lock", "a+b"
                )
                fcntl.flock(iso_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                compile_cache_lock_fh = iso_fh
        jax.config.update("jax_compilation_cache_dir", str(compile_cache_path))
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

    from tokenizers import Tokenizer
    import uvicorn

    from models.inkling2_small.loader.gguf_stream_loader import (
        TOKENIZER_JSON_URL,
        download_file_parallel,
        load_tuned_dspark_v3,
        stream_load_inkling2_v3,
    )
    from models.inkling2_small.loader.sharded_checkpoint import (
        is_sharded_checkpoint_source,
        load_sharded_checkpoint,
        read_checkpoint_mmproj_spec,
        save_sharded_checkpoint,
        upload_compile_cache_to_checkpoint,
    )
    from models.inkling2_small.serving.engine import LiveTPUv3Engine

    cache_dir = Path(os.environ.get("TORAD_TPU_WEIGHTS_DIR", str(Path.home() / "weights"))).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)

    compile_cache_tag = _build_compile_cache_tag(
        max_context=max_context,
        kv_mode=kv_mode,
        draft_depth=draft_depth,
        max_batch_size=max_batch_size,
        quest_topk_pages=quest_topk_pages,
    )
    sharded_source = is_sharded_checkpoint_source(model_source)
    if sharded_source:
        weights, dspark_w, ckpt_tok_path, _ = load_sharded_checkpoint(
            model_source,
            load_dspark=(draft_depth > 0),
            tokenizer_dst=(None if tokenizer_source else (cache_dir / "tokenizer.json")),
            compile_cache_dir=compile_cache_path,
            cache_tag=compile_cache_tag,
        )
        if dspark_source and dspark_w is None and draft_depth > 0:
            dspark_w = load_tuned_dspark_v3(dspark_source, cache_path=cache_dir / "dspark_tuned.gguf")
        if tokenizer_source:
            tok_src = tokenizer_source
            if tok_src.startswith(("http://", "https://", "gs://")):
                tok_path = download_file_parallel(tok_src, cache_dir / "tokenizer.json", max_workers=8)
            else:
                tok_path = Path(tok_src)
                if not tok_path.is_file():
                    raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")
        elif ckpt_tok_path is not None:
            tok_path = ckpt_tok_path
        else:
            tok_path = download_file_parallel(TOKENIZER_JSON_URL, cache_dir / "tokenizer.json", max_workers=8)
        tokenizer = Tokenizer.from_file(str(tok_path))
    else:
        tok_src = tokenizer_source or TOKENIZER_JSON_URL
        if tok_src.startswith(("http://", "https://", "gs://")):
            tok_path = download_file_parallel(tok_src, cache_dir / "tokenizer.json", max_workers=8)
        else:
            tok_path = Path(tok_src)
            if not tok_path.is_file():
                raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")
        tokenizer = Tokenizer.from_file(str(tok_path))

        weights = stream_load_inkling2_v3(model_source)
        dspark_w = None
        if dspark_source:
            dspark_w = load_tuned_dspark_v3(dspark_source, cache_path=cache_dir / "dspark_tuned.gguf")
        if export_checkpoint:
            save_sharded_checkpoint(
                weights,
                export_checkpoint,
                dspark_weights=dspark_w,
                tokenizer_path=tok_path,
                source_main=model_source,
                source_dspark=dspark_source,
            )

    mmproj_disabled = bool(disable_mmproj) or os.environ.get(
        "TORAD_DISABLE_MMPROJ", "0"
    ).strip().lower() in ("1", "true", "yes")
    vision_encoder = None
    if not mmproj_disabled and (
        mmproj_source is not None
        or bool(os.environ.get("TORAD_MMPROJ_PATH", "").strip())
        or weights is not None
    ):
        eff_mmproj_source = mmproj_source
        eff_mmproj_sha256: Optional[str] = None
        if (
            eff_mmproj_source is None
            and sharded_source
            and not any(
                (os.environ.get(k) or "").strip()
                for k in ("TORAD_MMPROJ_PATH", "TORAD_TPU_MMPROJ_URL", "TORAD_MMPROJ_URL")
            )
        ):
            ckpt_mm_src, ckpt_mm_sha = read_checkpoint_mmproj_spec(model_source)
            if ckpt_mm_src is not None:
                eff_mmproj_source = ckpt_mm_src
                eff_mmproj_sha256 = ckpt_mm_sha
        vision_encoder = _load_startup_vision_encoder(
            eff_mmproj_source,
            cache_dir=cache_dir,
            mesh=getattr(weights, "mesh", None),
            expected_sha256=eff_mmproj_sha256,
        )

    kv_dt = jnp.int4 if kv_mode in ("int4", "hybrid_int4") else jnp.int8
    if global_kv_pages <= 0 or global_kv_pages == 1280:
        import gc
        gc.collect()
        global_kv_pages = recommend_global_kv_pages(
            jax.devices(),
            max_slots=max_batch_size,
            has_dspark=(dspark_w is not None),
            kv_dtype_bytes=(0.5 if kv_mode in ("int4", "hybrid_int4") else 1.0),
            k_dtype_bytes=(1.0 if kv_mode == "k8v4_for" else None),
            v_dtype_bytes=(0.5 if kv_mode == "k8v4_for" else None),
            include_v_means_rot=(kv_mode == "k8v4_for"),
            reserve_xla_gib=4.5,
            fallback_pages=max(1280, int(global_kv_pages)),
            include_hybrid_near_ring=(kv_mode == "hybrid_int4"),
        )
    from models.inkling2_small.serving.cli import clamp_host_kv_gb_to_available_ram

    host_kv_gb = clamp_host_kv_gb_to_available_ram(host_kv_gb)
    engine_kw: dict[str, Any] = {
        "dspark_weights": dspark_w,
        "max_context": max_context,
        "max_slots": max_batch_size,
        "global_kv_pages": global_kv_pages,
        "global_kv_dtype": kv_dt,
        "global_kv_mode": kv_mode,
        "draft_depth": draft_depth,
        "idle_offload_ttl_s": (idle_offload_ttl_s if idle_offload_ttl_s > 0 else None),
        "host_kv_budget_bytes": max(0, int(float(host_kv_gb) * (1024**3))),
        "kv_disk_cache_dir": kv_disk_cache_dir,
        "kv_disk_budget_bytes": max(1, int(float(kv_disk_gb) * (1024**3))),
        "stop_token_ids": tuple(sorted(resolve_stop_token_ids(tokenizer))),
        "quest_top_k_pages": (quest_topk_pages if quest_topk_pages > 0 else None),
    }
    if parsed_batch_draft_depths is not None and _supports_callable_kw(LiveTPUv3Engine, "batch_draft_depths"):
        engine_kw["batch_draft_depths"] = parsed_batch_draft_depths
    if vision_encoder is not None and _supports_callable_kw(LiveTPUv3Engine, "vision_encoder"):
        engine_kw["vision_encoder"] = vision_encoder
    engine = LiveTPUv3Engine(weights, **engine_kw)
    if vision_encoder is not None and getattr(engine, "vision_encoder", None) is None:
        try:
            engine.vision_encoder = vision_encoder
        except Exception:
            pass
    # The engine derives every reachable shape from its own capacity.
    warmup = engine.warmup_shapes
    try:
        warmup_params = inspect.signature(engine.warmup_shapes).parameters
    except (TypeError, ValueError):
        warmup_params = {}
    keyword_params = {
        name
        for name, param in warmup_params.items()
        if param.kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    }
    # Only stage an engine that can compile secondary shapes without dummy execution
    # on live buffers. For the legacy signature, call once with its original arguments.
    staged = (
        os.environ.get("TORAD_TPU_STAGED_WARMUP", "1").strip() != "0"
        and {"tier", "run_dummy_exec"} <= keyword_params
    )
    foreground_engine = partial(warmup, tier="essential" if staged else "all") if "tier" in keyword_params else warmup
    if "run_dummy_exec" in keyword_params:
        foreground_engine = partial(foreground_engine, run_dummy_exec=True)

    def foreground() -> Any:
        res_fg = foreground_engine()
        warmup_vis = getattr(vision_encoder, "warmup_buckets", None)
        if callable(warmup_vis):
            warmup_vis((256, 1024, 4096))
        return res_fg

    raw_mirrors = os.environ.get("TORAD_TPU_COMPILE_CACHE_MIRRORS", "")
    mirror_prefixes = [
        item.strip() for item in raw_mirrors.split(",") if item.strip()
    ]
    checkpoint_prefixes = dict.fromkeys(
        prefix.rstrip("/") or prefix
        for prefix in (
            model_source if sharded_source and model_source.startswith("gs://") else None,
            export_checkpoint,
            *mirror_prefixes,
        )
        if prefix
    )

    quiesce_fn = getattr(engine, "quiesce_compiles_for_cache_snapshot", None)

    def _upload_one_prefix(prefix: str) -> bool:
        try:
            up_kw: dict[str, Any] = {"cache_tag": compile_cache_tag}
            if callable(quiesce_fn):
                up_kw["snapshot_quiesce_ctx"] = quiesce_fn
            res = upload_compile_cache_to_checkpoint(compile_cache_path, prefix, **up_kw)
            # Empty dict means the compile quiesce barrier timed out while a live compile was running.
            if isinstance(res, dict) and not res:
                return False
        except Exception as exc:
            logging.getLogger(__name__).warning("Could not upload the JAX compile cache to %s: %s", prefix, exc)
            return False
        return True

    def upload_compile_cache() -> int:
        prefixes = list(checkpoint_prefixes)
        if len(prefixes) <= 1:
            return sum(1 for p in prefixes if _upload_one_prefix(p))
        with ThreadPoolExecutor(max_workers=min(4, len(prefixes)), thread_name_prefix="ckpt-cache-up") as pool:
            return sum(1 for ok in pool.map(_upload_one_prefix, prefixes) if ok)

    warmer_ref: list[BackgroundShapeWarmer] = []

    def _on_secondary_wave_done() -> None:
        if warmer_ref:
            warmer_ref[0].sync_completed_cache()

    if staged:
        bg_workers_env = os.environ.get("TORAD_TPU_BG_WARMUP_WORKERS", "").strip()
        bg_workers = max(1, int(bg_workers_env)) if bg_workers_env.isdigit() else 2
        sec_kw: dict[str, Any] = {
            "tier": "secondary",
            "run_dummy_exec": False,
            "max_compile_workers": bg_workers,
        }
        if "on_wave_done" in keyword_params:
            sec_kw["on_wave_done"] = _on_secondary_wave_done
        secondary = partial(warmup, **sec_kw)
    else:
        secondary = None

    background_warmer = BackgroundShapeWarmer(
        secondary_fn=secondary,
        compile_cache_dir=compile_cache_path,
        on_cache_dirty_fn=upload_compile_cache if checkpoint_prefixes and compile_cache_path is not None else None,
        expected_uploads=(len(checkpoint_prefixes) if checkpoint_prefixes else None),
    )
    warmer_ref.append(background_warmer)
    background_warmer.warm_essential(foreground)
    if system_prefix_file:
        sys_txt = Path(system_prefix_file).read_text(encoding="utf-8")
        if sys_txt:
            sys_prompt_str = render_inkling2_prompt([{"role": "system", "content": sys_txt}])
            sys_toks = list(tokenizer.encode(sys_prompt_str, add_special_tokens=False).ids)
            if sys_toks:
                engine.pin_system_prompt_tokens(sys_toks, name="system")

    canary_cfg = NumericalCanaryConfig.from_env()
    numerical_canary = None
    probe_fn = getattr(engine, "run_numerical_canary_probe", None)
    if canary_cfg.enabled and callable(probe_fn):
        numerical_canary = NumericalCanaryV3(probe_fn, tokenizer=tokenizer, config=canary_cfg)
        set_canary_hook = getattr(engine, "set_numerical_canary_hook", None)
        if callable(set_canary_hook):
            set_canary_hook(numerical_canary.record_live_nan)
        boot_res = numerical_canary.run_boot_probe()
        if not boot_res.ok:
            print(
                f"[torad-tpu-serve] Numerical canary boot failed ({boot_res.reason}): "
                f"{boot_res.detail}; serving unhealthy for replacement.",
                file=sys.stderr,
                flush=True,
            )
    elif not canary_cfg.enabled:
        numerical_canary = NumericalCanaryV3(tokenizer=tokenizer, config=canary_cfg)

    scheduler = LiveTPUv3Scheduler(
        engine,
        tokenizer,
        use_dspark=(dspark_w is not None and draft_depth > 0),
        max_batch_size=max_batch_size,
    )
    hang_watchdog = SchedulerHangWatchdogV3(scheduler)
    app = build_v3_app(
        scheduler,
        tokenizer,
        model_id=model_id,
        max_context=max_context,
        advertised_context=advertised_context,
        api_key=api_key,
        background_warmer=background_warmer,
        hang_watchdog=hang_watchdog,
        numerical_canary=numerical_canary,
        vision_encoder=vision_encoder,
    )
    print(
        f"[torad-tpu-serve] Direct-GGUF v3 listening on http://{host}:{port} "
        f"(model_id={model_id}, kv_mode={kv_mode}, dspark={dspark_w is not None and draft_depth > 0}, "
        f"draft_depth={draft_depth}, default_temp={V3_DEFAULT_TEMPERATURE}, default_top_p={V3_DEFAULT_TOP_P})",
        flush=True,
    )
    background_warmer.start()
    try:
        hang_watchdog.start()
        if numerical_canary is not None:
            numerical_canary.start()
        uvicorn.run(app, host=host, port=port, log_level=log_level)
    finally:
        if numerical_canary is not None:
            numerical_canary.stop()
        hang_watchdog.stop()
        if compile_cache_lock_fh is not None:
            try:
                if fcntl is not None:
                    fcntl.flock(compile_cache_lock_fh.fileno(), fcntl.LOCK_UN)
                compile_cache_lock_fh.close()
            except OSError:
                pass
    return 0


__all__ = [
    "DEFAULT_SSE_HEARTBEAT_S",
    "DEFAULT_TURN_TOKEN_CACHE_MAX_TOKENS",
    "IncrementalTokenizerDecoder",
    "LiveTPUv3Scheduler",
    "V3_DEFAULT_TEMPERATURE",
    "V3_DEFAULT_TOP_P",
    "V3_DIRECT_GGUF_KV_MODES",
    "_UntrackedTurnTokenCache",
    "build_v3_app",
    "run_v3_gguf_server",
]
