"""291K Claude Code Continuous-Batching Serving Engine & Anthropic/OpenAI API Adapter.

Wires Inkling 2 Small's verified `KVSessionManager`, `RadixPrefixCache`, and `HostRAMSessionSwapper`
(`models/inkling2_small/serving/kv_session_manager.py`) into a complete production-ready serving
engine for 4-chip TPU `v5p-8` (with zero-cost `$0` local testing via `LocalMockRunner` and a
ready-to-wire `TPUv5pRunner` adapter for `Inkling2Model` + DSpark):

  1. Pluggable `ModelRunner` protocol:
     - `LocalMockRunner`: fast, deterministic, token-and-position-dependent KV + 48-layer
       `ConvStateBundle` generator for `$0` verification of Radix dedup, chunked prefill,
       shared-prefix batching, host-RAM swap bit-exactness, and API/SSE round-trips.
     - `TPUv5pRunner`: production adapter interface binding v2 compressed shard manifests and
       exact Pallas TPU v5p kernels (`rel_chunked_prefill_int8_pallas`,
       `shared_prefix_paged_decode_int8_pallas`, `global_splitk_paged_decode_int8_pallas`,
       `rel_paged_near_ring_decode_int8_pallas`, `adaptive_near_int8_far_fwht_int4_decode_pallas`,
       `moe_3bit_gate_up_situ_pallas`, `moe_4bit_down_g32_pallas`, `dense_int8_linear_pallas`,
       and optional DSpark 7-token speculative drafting).

  2. Continuous-Batching Scheduler (`Inkling2ServingEngine`):
     - Multi-turn Claude Code session management (`session_id`, `token_ids`, `max_tokens`,
       `temperature`, `stop_sequences`, `cache_prefix_hint`).
     - Automatic **Radix prefix matching**: zero re-prefill on cached system/tools/`CLAUDE.md`/repo
       blocks and prior turns; allocates only delta blocks.
     - **Chunked prefill scheduler** (`chunk_size = 2048`): slices long prompts / tool outputs
       into bounded chunks interleaved with decode so prefill never starves active decode tokens.
     - **Adaptive decode batching**: groups active decode sessions sharing a common prefix via
       `build_shared_prefix_batch(...)` -> dispatches `SHARED_PREFIX_INT8` (~27-31x KV speedup);
       falls back to `SPLITK_INT8` or `ADAPTIVE_FWHT_INT4` for unshared batches.
     - **Idle / paused session auto-swap**: pauses sessions on turn completion and proactively
       swaps LRU paused sessions to host RAM whenever HBM3 utilization crosses `swap_watermark`
       (default 85%), transparently swapping back in (`ensure_resident`) on the next turn.

  3. Pure-Python Anthropic `/v1/messages` & OpenAI `/v1/chat/completions` + `/health` & `/metrics`
     protocol adapter (zero heavy dependencies; usable directly in-process, mounted on
     FastAPI/Starlette, or served via stdlib `ThreadingHTTPServer`).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Protocol, Sequence

import numpy as np

from models.inkling2_small.kernels.chunked_prefill_int8_attention import (
    rel_chunked_prefill_int8_pallas,
)
from models.inkling2_small.kernels.compressed_weights import (
    dense_int8_linear_pallas,
    moe_4bit_down_g32_pallas,
)
from models.inkling2_small.kernels.kv_fwht_int4_attention import (
    adaptive_near_int8_far_fwht_int4_decode_pallas,
)
from models.inkling2_small.kernels.moe_3bit_gate_up_situ import (
    moe_3bit_gate_up_situ_pallas,
)
from models.inkling2_small.kernels.shared_prefix_int8_attention import (
    shared_prefix_paged_decode_int8_pallas,
)
from models.inkling2_small.kernels.splitk_int8_attention import (
    global_splitk_paged_decode_int8_pallas,
    rel_paged_near_ring_decode_int8_pallas,
)
from models.inkling2_small.serving.kv_session_manager import (
    PAGE_SIZE,
    SCONV_TAPS,
    SWA_RING_PAGES,
    ConvStateBundle,
    KVSession,
    KVSessionManager,
    PagedKVPool,
    PoolStats,
    SessionStatus,
    SharedPrefixBatch,
    SwapMetrics,
)
from models.inkling2_small.spec import V5P_NUM_CHIPS, VOCAB_SIZE

_BF16_DTYPE = np.dtype("bfloat16") if hasattr(np, "bfloat16") else None
try:
    import ml_dtypes

    _BF16_DTYPE = np.dtype(ml_dtypes.bfloat16)
except Exception:
    import jax.numpy as jnp

    _BF16_DTYPE = np.dtype(jnp.bfloat16)

_TOOL_USE_TAG_RE = re.compile(r"<tool_use>\s*(\{.*?\})\s*</tool_use>", re.DOTALL)


# ---------------------------------------------------------------------------
# 1. Tokenizer Protocol & Prefix-Stable Pure-Python Byte Tokenizer
# ---------------------------------------------------------------------------
class TokenizerProtocol(Protocol):
    """Minimal tokenizer interface for API <-> engine token conversion."""

    eos_token_id: int
    vocab_size: int

    def encode(self, text: str) -> list[int]: ...

    def decode(self, token_ids: Sequence[int]) -> str: ...


class SimpleByteTokenizer:
    """Lossless, strictly prefix-preserving UTF-8 byte tokenizer for $0 standalone serving.

    Guarantees `encode(a + b) == encode(a) + encode(b)` (zero BPE boundary merges that could
    break Radix prefix caching) and `decode(encode(s)) == s` for every valid UTF-8 string.
    """

    PAD_TOKEN_ID = 0
    BOS_TOKEN_ID = 1
    EOS_TOKEN_ID = 2
    BYTE_OFFSET = 16

    def __init__(self, vocab_size: int = 512) -> None:
        if vocab_size < self.BYTE_OFFSET + 256:
            raise ValueError(f"vocab_size must be >= {self.BYTE_OFFSET + 256}, got {vocab_size}")
        self.eos_token_id = self.EOS_TOKEN_ID
        self.vocab_size = int(vocab_size)

    def encode(self, text: str) -> list[int]:
        raw = text.encode("utf-8")
        return [self.BYTE_OFFSET + b for b in raw]

    def decode(self, token_ids: Sequence[int]) -> str:
        byte_vals = [
            int(t) - self.BYTE_OFFSET
            for t in token_ids
            if self.BYTE_OFFSET <= int(t) < self.BYTE_OFFSET + 256
        ]
        return bytes(byte_vals).decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# 2. Pluggable ModelRunner Protocol, LocalMockRunner & TPUv5pRunner
# ---------------------------------------------------------------------------
class DecodeDispatchMode(str, Enum):
    """Attention/execution path selected by the adaptive decode batcher."""

    SHARED_PREFIX_INT8 = "shared_prefix_int8"
    SPLITK_INT8 = "splitk_int8"
    ADAPTIVE_FWHT_INT4 = "adaptive_fwht_int4"
    DSPARK_SPECULATIVE = "dspark_speculative"


@dataclass
class PrefillChunkOutput:
    """KV cache deltas, updated short-conv state, and tail logits from one prefill chunk."""

    k_global: np.ndarray            # (L_glob, H_kv, T, D) float32
    v_global: np.ndarray            # (L_glob, H_kv, T, D) float32
    k_local: np.ndarray             # (L_loc, H_kv, T, D) float32
    v_local: np.ndarray             # (L_loc, H_kv, T, D) float32
    conv_state: ConvStateBundle
    next_token_logits: np.ndarray   # (vocab_size,) float32


@dataclass
class DecodeBatchInput:
    """Inputs for one continuous-batching decode step across `B` resident sessions."""

    session_ids: tuple[str, ...]
    token_ids: np.ndarray                      # (B,) int32
    positions: np.ndarray                      # (B,) int32
    dispatch_mode: DecodeDispatchMode
    shared_prefix_batch: SharedPrefixBatch | None
    global_block_tables: np.ndarray            # (B, max_pages) int32
    swa_block_tables: np.ndarray               # (B, SWA_RING_PAGES) int32
    seq_lens: np.ndarray                       # (B,) int32 (tokens already in KV before this step)
    conv_states: list[ConvStateBundle]


@dataclass
class DecodeBatchOutput:
    """Single-token KV cache deltas, updated conv states, and next-token logits for a batch."""

    k_global: np.ndarray            # (B, L_glob, H_kv, 1, D) float32
    v_global: np.ndarray            # (B, L_glob, H_kv, 1, D) float32
    k_local: np.ndarray             # (B, L_loc, H_kv, 1, D) float32
    v_local: np.ndarray             # (B, L_loc, H_kv, 1, D) float32
    conv_states: list[ConvStateBundle]
    next_token_logits: np.ndarray   # (B, vocab_size) float32
    dispatch_mode: DecodeDispatchMode


class ModelRunner(Protocol):
    """Execution backend interface for `Inkling2ServingEngine`."""

    name: str
    vocab_size: int

    def prefill_chunk(
        self,
        session: KVSession,
        chunk_tokens: np.ndarray,
        start_pos: int,
        kv_pool: PagedKVPool,
    ) -> PrefillChunkOutput: ...

    def decode_batch(
        self,
        batch: DecodeBatchInput,
        kv_pool: PagedKVPool,
    ) -> DecodeBatchOutput: ...


class LocalMockRunner:
    """Fast, deterministic `$0` mock runner producing content-dependent KV & conv states.

    Features:
      - Synthesizes deterministic, non-zero K/V tensors strictly as a function of
        `(token_id, position, layer, head)` so identical shared prefixes always produce
        bit-identical KV pages while distinct turns produce unique KV pages.
      - Maintains realistic rolling 3-tap `ConvStateBundle` updates across prefill and decode
        so `swap_out` -> `swap_in` bit-exactness is genuinely exercised.
      - Supports scripted per-session or callback-driven token generation (including
        structured `<tool_use>...</tool_use>` payloads for Anthropic API round-trip tests).
    """

    def __init__(
        self,
        *,
        tokenizer: TokenizerProtocol | None = None,
        vocab_size: int | None = None,
        response_fn: Callable[[str, np.ndarray, int], Sequence[int]] | None = None,
        scripted_responses: dict[str, list[Sequence[int]]] | None = None,
    ) -> None:
        self.name = "local_mock_runner"
        self.tokenizer = tokenizer or SimpleByteTokenizer()
        self.vocab_size = int(vocab_size if vocab_size is not None else self.tokenizer.vocab_size)
        self.response_fn = response_fn
        self.scripted_responses: dict[str, deque[list[int]]] = {
            sid: deque([list(seq) for seq in seqs])
            for sid, seqs in (scripted_responses or {}).items()
        }
        # Per-session active generation buffer (populated at end of prefill, consumed during decode)
        self._active_plans: dict[str, list[int]] = {}
        self._plan_cursor: dict[str, int] = {}
        self._session_turn_count: dict[str, int] = {}

        # Telemetry for tests
        self.prefill_calls: list[dict[str, Any]] = []
        self.decode_calls: list[dict[str, Any]] = []

    def queue_response_text(self, session_id: str, text: str, *, append_eos: bool = True) -> None:
        """Queue a deterministic text response for the next turn on `session_id`."""
        toks = list(self.tokenizer.encode(text))
        if append_eos:
            toks.append(self.tokenizer.eos_token_id)
        self.scripted_responses.setdefault(session_id, deque()).append(toks)

    def queue_response_tokens(self, session_id: str, token_ids: Sequence[int]) -> None:
        """Queue raw token IDs for the next turn on `session_id`."""
        self.scripted_responses.setdefault(session_id, deque()).append(list(token_ids))

    @staticmethod
    def _synth_kv_vectors(
        tokens: np.ndarray,
        start_pos: int,
        num_layers: int,
        h_kv: int,
        head_dim: int,
        layer_salt: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Deterministically synthesize `(L, H_kv, T, D)` K and V from `(tokens, positions)`."""
        t_len = int(tokens.shape[0])
        pos = (np.arange(t_len, dtype=np.float32) + np.float32(start_pos))  # (T,)
        tok_f = tokens.astype(np.float32)                                   # (T,)
        layers = (np.arange(num_layers, dtype=np.float32) + np.float32(layer_salt))[:, None, None, None]
        heads = (np.arange(h_kv, dtype=np.float32) + 1.0)[None, :, None, None]
        dims = (np.arange(head_dim, dtype=np.float32) + 1.0)[None, None, None, :]

        phase = (
            tok_f[None, None, :, None] * np.float32(0.037)
            + pos[None, None, :, None] * np.float32(0.013)
            + layers * np.float32(0.29)
            + heads * np.float32(0.53)
            + dims * np.float32(0.071)
        )
        k = (np.sin(phase) * np.float32(0.75) + np.cos(phase * np.float32(0.5)) * np.float32(0.25)).astype(
            np.float32
        )
        v = (np.cos(phase) * np.float32(0.65) - np.sin(phase * np.float32(0.3)) * np.float32(0.35)).astype(
            np.float32
        )
        return k, v

    @staticmethod
    def _advance_conv_state(
        prev: ConvStateBundle,
        tokens: np.ndarray,
        start_pos: int,
    ) -> ConvStateBundle:
        """Deterministically shift the 3-tap short-conv buffers for the trailing tokens."""
        nxt = prev.copy()
        t_len = int(tokens.shape[0])
        if t_len == 0:
            return nxt
        num_layers, taps, h_kv, head_dim = nxt.conv_state_k.shape
        hidden_size = nxt.attn_sconv_state.shape[-1]
        tail_count = min(t_len, taps)
        tail_toks = tokens[-tail_count:]
        tail_start = start_pos + (t_len - tail_count)

        if tail_count < taps:
            nxt.conv_state_k[:, tail_count:, :, :] = nxt.conv_state_k[:, : taps - tail_count, :, :]
            nxt.conv_state_v[:, tail_count:, :, :] = nxt.conv_state_v[:, : taps - tail_count, :, :]
            nxt.attn_sconv_state[:, tail_count:, :] = nxt.attn_sconv_state[:, : taps - tail_count, :]
            nxt.mlp_sconv_state[:, tail_count:, :] = nxt.mlp_sconv_state[:, : taps - tail_count, :]

        for i in range(tail_count):
            # Newest token goes to lag-0 (index 0)
            tok_val = float(tail_toks[tail_count - 1 - i])
            pos_val = float(tail_start + tail_count - 1 - i)
            sig = np.float32(np.sin(tok_val * 0.11 + pos_val * 0.07) * 0.5)
            sig_v = np.float32(np.cos(tok_val * 0.17 + pos_val * 0.05) * 0.5)
            layer_ramp = (np.arange(num_layers, dtype=np.float32) + 1.0) * np.float32(0.01)
            nxt.conv_state_k[:, i, :, :] = (
                sig + layer_ramp[:, None, None]
            ).astype(_BF16_DTYPE)
            nxt.conv_state_v[:, i, :, :] = (
                sig_v - layer_ramp[:, None, None]
            ).astype(_BF16_DTYPE)
            nxt.attn_sconv_state[:, i, :] = (
                np.broadcast_to((sig + layer_ramp[:, None]), (num_layers, hidden_size))
            ).astype(_BF16_DTYPE)
            nxt.mlp_sconv_state[:, i, :] = (
                np.broadcast_to((sig_v + layer_ramp[:, None]), (num_layers, hidden_size))
            ).astype(_BF16_DTYPE)
        return nxt

    def _plan_next_turn_tokens(self, session_id: str, prompt_tokens: np.ndarray) -> list[int]:
        turn_idx = self._session_turn_count.get(session_id, 0)
        self._session_turn_count[session_id] = turn_idx + 1

        q = self.scripted_responses.get(session_id)
        if q:
            return list(q.popleft())
        if self.response_fn is not None:
            return list(self.response_fn(session_id, prompt_tokens, turn_idx))

        # Default deterministic response referencing session & context length
        default_text = f"OK[{session_id}:t{turn_idx}:n{int(prompt_tokens.shape[0])}]"
        return list(self.tokenizer.encode(default_text)) + [self.tokenizer.eos_token_id]

    def _logits_for_token(self, target_tok: int, seed_val: int) -> np.ndarray:
        logits = np.full((self.vocab_size,), -6.0, dtype=np.float32)
        # Small deterministic secondary logits so temperature > 0 sampling is well-behaved
        alt_tok = (int(target_tok) + 1 + (seed_val % 5)) % self.vocab_size
        logits[alt_tok] = 0.5
        logits[int(target_tok) % self.vocab_size] = 12.0
        return logits

    def prefill_chunk(
        self,
        session: KVSession,
        chunk_tokens: np.ndarray,
        start_pos: int,
        kv_pool: PagedKVPool,
    ) -> PrefillChunkOutput:
        chunk_arr = np.asarray(chunk_tokens, dtype=np.int32).reshape(-1)
        k_glob, v_glob = self._synth_kv_vectors(
            chunk_arr, start_pos, kv_pool.num_global_layers, kv_pool.h_kv, kv_pool.head_dim, layer_salt=1.0
        )
        k_loc, v_loc = self._synth_kv_vectors(
            chunk_arr, start_pos, kv_pool.num_local_layers, kv_pool.h_kv, kv_pool.head_dim, layer_salt=101.0
        )
        assert session.conv_state is not None
        new_conv = self._advance_conv_state(session.conv_state, chunk_arr, start_pos)

        full_so_far = (
            np.concatenate([session.token_ids, chunk_arr], axis=0)
            if session.token_ids.size > 0
            else chunk_arr
        )
        # Prepare (or refresh) the session's response plan when this chunk completes prefill
        # Note: engine only reads `next_token_logits` on the final prefill chunk, so we lazily
        # materialize a deterministic plan on every chunk boundary only when requested via
        # `prepare_turn_plan`, OR simpler: keep plan queued when `prefill_cursor == 0`?
        # Even cleaner: expose `begin_turn_plan` hook or generate logits from a fresh plan when
        # `session_id` has no active plan yet!
        if session.session_id not in self._active_plans:
            self._active_plans[session.session_id] = self._plan_next_turn_tokens(
                session.session_id, full_so_far
            )
            self._plan_cursor[session.session_id] = 0

        plan = self._active_plans[session.session_id]
        first_tok = plan[0] if plan else self.tokenizer.eos_token_id
        logits = self._logits_for_token(first_tok, start_pos + int(chunk_arr.shape[0]))

        self.prefill_calls.append(
            {
                "session_id": session.session_id,
                "start_pos": int(start_pos),
                "chunk_len": int(chunk_arr.shape[0]),
            }
        )
        return PrefillChunkOutput(
            k_global=k_glob,
            v_global=v_glob,
            k_local=k_loc,
            v_local=v_loc,
            conv_state=new_conv,
            next_token_logits=logits,
        )

    def begin_turn_plan(self, session_id: str, full_prompt_tokens: np.ndarray) -> None:
        """Prepare deterministic response plan seeing the complete prompt (even under chunked prefill)."""
        self._active_plans[session_id] = self._plan_next_turn_tokens(session_id, full_prompt_tokens)
        self._plan_cursor[session_id] = 0

    def advance_plan_after_prefill_emit(self, session_id: str) -> None:
        """Advance mock response plan cursor after prefill emits token 0."""
        if session_id in self._plan_cursor:
            self._plan_cursor[session_id] = 1

    def clear_turn_plan(self, session_id: str) -> None:
        """Reset per-turn mock response buffer when a turn finishes."""
        self._active_plans.pop(session_id, None)
        self._plan_cursor.pop(session_id, None)

    def decode_batch(
        self,
        batch: DecodeBatchInput,
        kv_pool: PagedKVPool,
    ) -> DecodeBatchOutput:
        b_sz = len(batch.session_ids)
        k_g_list: list[np.ndarray] = []
        v_g_list: list[np.ndarray] = []
        k_l_list: list[np.ndarray] = []
        v_l_list: list[np.ndarray] = []
        new_convs: list[ConvStateBundle] = []
        logits = np.empty((b_sz, self.vocab_size), dtype=np.float32)

        for i, sid in enumerate(batch.session_ids):
            tok_arr = np.asarray([int(batch.token_ids[i])], dtype=np.int32)
            pos = int(batch.positions[i])

            # Touch live resident KV pool to verify every populated slot across all pages is finite
            # (unused trailing slots beyond `seq_len` may hold NaN poison, matching TPU kernel masking).
            if kv_pool.allocate_storage and int(batch.seq_lens[i]) > 0:
                seq_len_i = int(batch.seq_lens[i])
                num_pages_i = (seq_len_i + kv_pool.page_size - 1) // kv_pool.page_size
                assert kv_pool.global_k_scales is not None and kv_pool.global_v_scales is not None
                for lp in range(num_pages_i):
                    if batch.shared_prefix_batch is not None:
                        sp = batch.shared_prefix_batch
                        n_pref = sp.prefix_pages_shared
                        phys_p = (
                            int(sp.prefix_block_table[lp])
                            if lp < n_pref
                            else int(sp.suffix_block_tables[i, lp - n_pref])
                        )
                    else:
                        phys_p = int(batch.global_block_tables[i, lp])
                    valid_slots = (
                        kv_pool.page_size
                        if lp < num_pages_i - 1
                        else ((seq_len_i - 1) % kv_pool.page_size) + 1
                    )
                    if not (
                        np.all(np.isfinite(kv_pool.global_k_scales[:, phys_p, :, :valid_slots]))
                        and np.all(np.isfinite(kv_pool.global_v_scales[:, phys_p, :, :valid_slots]))
                    ):
                        raise RuntimeError(
                            f"NaN/Inf detected in valid slots [0:{valid_slots}) of resident "
                            f"global KV scale page {phys_p} for {sid!r}!"
                        )

            kg, vg = self._synth_kv_vectors(
                tok_arr, pos, kv_pool.num_global_layers, kv_pool.h_kv, kv_pool.head_dim, layer_salt=1.0
            )
            kl, vl = self._synth_kv_vectors(
                tok_arr, pos, kv_pool.num_local_layers, kv_pool.h_kv, kv_pool.head_dim, layer_salt=101.0
            )
            k_g_list.append(kg)
            v_g_list.append(vg)
            k_l_list.append(kl)
            v_l_list.append(vl)
            new_convs.append(self._advance_conv_state(batch.conv_states[i], tok_arr, pos))

            plan = self._active_plans.get(sid, [])
            cur = self._plan_cursor.get(sid, 0)
            if cur < len(plan):
                next_tok = plan[cur]
                self._plan_cursor[sid] = cur + 1
            else:
                next_tok = self.tokenizer.eos_token_id
            logits[i] = self._logits_for_token(next_tok, pos + i)

        self.decode_calls.append(
            {
                "session_ids": batch.session_ids,
                "batch_size": b_sz,
                "dispatch_mode": batch.dispatch_mode.value,
                "prefix_pages_shared": (
                    batch.shared_prefix_batch.prefix_pages_shared
                    if batch.shared_prefix_batch is not None
                    else 0
                ),
            }
        )
        return DecodeBatchOutput(
            k_global=np.stack(k_g_list, axis=0),
            v_global=np.stack(v_g_list, axis=0),
            k_local=np.stack(k_l_list, axis=0),
            v_local=np.stack(v_l_list, axis=0),
            conv_states=new_convs,
            next_token_logits=logits,
            dispatch_mode=batch.dispatch_mode,
        )


@dataclass(frozen=True)
class TPUv5pRunnerConfig:
    """Configuration for production 4-chip TPU `v5p-8` execution (`Inkling2Model` + DSpark)."""

    shard_dir: str | Path
    num_chips: int = V5P_NUM_CHIPS
    global_kv_dtype: Literal["int8", "int4"] = "int8"
    use_dspark: bool = False
    dspark_weights_path: str | Path | None = None
    chunk_size: int = 2048
    max_batch_size: int = 16
    num_spec_tokens: int = 7
    vocab_size: int = VOCAB_SIZE


class TPUv5pRunner:
    """Production TPU `v5p-8` adapter interface ready to bind `Inkling2Model` + DSpark.

    Reads and validates packed v2 (or v1) shard manifests from `shard_dir`, exposes exact
    Pallas TPU v5p kernel bindings for every scheduler dispatch mode, and delegates live
    prefill/decode execution to injected `shard_map` callables (`prefill_fn`, `decode_fn`,
    optional `dspark_draft_fn`).
    """

    def __init__(
        self,
        config: TPUv5pRunnerConfig,
        *,
        prefill_fn: Callable[[KVSession, np.ndarray, int, PagedKVPool], PrefillChunkOutput] | None = None,
        decode_fn: Callable[[DecodeBatchInput, PagedKVPool], DecodeBatchOutput] | None = None,
        dspark_draft_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.name = "tpu_v5p_runner"
        self.config = config
        self.vocab_size = int(config.vocab_size)
        self._prefill_fn = prefill_fn
        self._decode_fn = decode_fn
        self._dspark_draft_fn = dspark_draft_fn
        self.manifest: dict[str, Any] | None = None

    def load_manifest(self) -> dict[str, Any]:
        """Load and validate `<shard_dir>/manifest.json` before TPU mesh weight loading."""
        m_path = Path(self.config.shard_dir) / "manifest.json"
        if not m_path.is_file():
            raise FileNotFoundError(f"Shard manifest not found: {m_path}")
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        if int(manifest.get("num_chips", -1)) != self.config.num_chips:
            raise ValueError(
                f"Shard manifest num_chips={manifest.get('num_chips')} != "
                f"runner num_chips={self.config.num_chips}"
            )
        self.manifest = manifest
        return manifest

    @staticmethod
    def kernel_bindings() -> dict[str, Callable[..., Any]]:
        """Exact Pallas TPU v5p kernel bindings used by `Inkling2Model` on `v5p-8`."""
        return {
            "chunked_prefill_int8": rel_chunked_prefill_int8_pallas,
            "shared_prefix_decode_int8": shared_prefix_paged_decode_int8_pallas,
            "splitk_decode_int8": global_splitk_paged_decode_int8_pallas,
            "swa_ring_decode_int8": rel_paged_near_ring_decode_int8_pallas,
            "adaptive_fwht_int4_decode": adaptive_near_int8_far_fwht_int4_decode_pallas,
            "moe_3bit_gate_up": moe_3bit_gate_up_situ_pallas,
            "moe_4bit_down_g32": moe_4bit_down_g32_pallas,
            "dense_int8_linear": dense_int8_linear_pallas,
        }

    def select_decode_kernel(self, dispatch_mode: DecodeDispatchMode) -> Callable[..., Any]:
        """Return the Pallas TPU v5p attention kernel matching `dispatch_mode`."""
        bindings = self.kernel_bindings()
        if dispatch_mode == DecodeDispatchMode.SHARED_PREFIX_INT8:
            return bindings["shared_prefix_decode_int8"]
        if dispatch_mode == DecodeDispatchMode.ADAPTIVE_FWHT_INT4:
            return bindings["adaptive_fwht_int4_decode"]
        return bindings["splitk_decode_int8"]

    def prefill_chunk(
        self,
        session: KVSession,
        chunk_tokens: np.ndarray,
        start_pos: int,
        kv_pool: PagedKVPool,
    ) -> PrefillChunkOutput:
        if self._prefill_fn is None:
            raise RuntimeError(
                "TPUv5pRunner.prefill_chunk requires an attached 4-chip TPU `shard_map` "
                "`prefill_fn` (bind `Inkling2Model` on a TPU v5p-8 VM)."
            )
        return self._prefill_fn(session, chunk_tokens, start_pos, kv_pool)

    def decode_batch(
        self,
        batch: DecodeBatchInput,
        kv_pool: PagedKVPool,
    ) -> DecodeBatchOutput:
        if self._decode_fn is None:
            raise RuntimeError(
                "TPUv5pRunner.decode_batch requires an attached 4-chip TPU `shard_map` "
                "`decode_fn` (bind `Inkling2Model` + optional DSpark on a TPU v5p-8 VM)."
            )
        return self._decode_fn(batch, kv_pool)


# ---------------------------------------------------------------------------
# 3. Continuous-Batching Scheduler (`Inkling2ServingEngine`)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EngineConfig:
    """Scheduler & memory policy knobs for `Inkling2ServingEngine`."""

    model_name: str = "inkling-2-small"
    max_context: int = 294912                 # configurable max context length in tokens
    chunk_size: int = 2048
    prefill_token_budget: int | None = None   # defaults to chunk_size
    max_decode_batch_size: int = 16
    swap_watermark: float = 0.85              # auto-swap idle PAUSED sessions >= 85% HBM
    min_shared_prefix_pages: int = 1
    prefer_adaptive_fwht_int4: bool = False
    enable_dspark: bool = False
    eos_token_id: int = SimpleByteTokenizer.EOS_TOKEN_ID


@dataclass(frozen=True)
class GenerationRequest:
    """One Claude Code turn submitted to `Inkling2ServingEngine`."""

    session_id: str
    token_ids: Sequence[int]
    max_tokens: int = 1024
    temperature: float = 0.0
    stop_sequences: tuple[str, ...] = ()
    stop_token_ids: tuple[int, ...] = ()
    cache_prefix_hint: int = 0
    request_id: str | None = None
    seed: int | None = None


@dataclass
class ActiveRequest:
    """Mutable scheduler tracking state for an in-flight or completed turn."""

    request_id: str
    session_id: str
    full_prompt_tokens: np.ndarray
    delta_tokens: np.ndarray
    cached_prefix_tokens: int
    cache_creation_tokens: int
    pin_prefix_pages: int
    max_tokens: int
    temperature: float
    stop_sequences: tuple[str, ...]
    stop_token_ids: tuple[int, ...]
    rng: np.random.Generator
    skip_kv_append_zero_delta: bool = False

    prefill_cursor: int = 0
    prefill_chunks_executed: int = 0
    decode_steps_executed: int = 0
    generated_tokens: list[int] = field(default_factory=list)
    pending_decode_token: int | None = None
    finished: bool = False
    finish_reason: str | None = None
    matched_stop_sequence: str | None = None
    swap_in_metrics: SwapMetrics | None = None

    @property
    def prompt_tokens_total(self) -> int:
        return int(self.full_prompt_tokens.shape[0])

    @property
    def uncached_input_tokens(self) -> int:
        return int(self.delta_tokens.shape[0]) if not self.skip_kv_append_zero_delta else 0

    @property
    def is_prefilling(self) -> bool:
        return (not self.finished) and (self.prefill_cursor < int(self.delta_tokens.shape[0]))


@dataclass(frozen=True)
class DecodeBatchRecord:
    """Summary of one decode sub-batch dispatched during `engine.step()`."""

    session_ids: tuple[str, ...]
    dispatch_mode: DecodeDispatchMode
    prefix_pages_shared: int
    dedup_ratio: float


@dataclass(frozen=True)
class StepReport:
    """Per-step observability report returned by `Inkling2ServingEngine.step()`."""

    step_index: int
    prefill_chunks_executed: int
    prefill_tokens_processed: int
    prefill_sessions: tuple[str, ...]
    decode_tokens_emitted: int
    decode_sessions: tuple[str, ...]
    decode_batches: tuple[DecodeBatchRecord, ...]
    finished_requests: tuple[str, ...]
    auto_swapped_out: tuple[str, ...]


class Inkling2ServingEngine:
    """291K Claude Code continuous-batching scheduler wired to `KVSessionManager`.

    Coordinates:
      - Automatic Radix prefix matching & zero re-prefill across turns and concurrent sessions
      - Interleaved chunked prefill (`chunk_size = 2048`) that never starves active decode
      - Adaptive shared-prefix INT8 vs Split-K INT8 / Adaptive FWHT-INT4 decode batching
      - Proactive watermark-driven host-RAM swap-out of paused sessions + transparent swap-in
    """

    def __init__(
        self,
        kv_manager: KVSessionManager,
        runner: ModelRunner,
        *,
        tokenizer: TokenizerProtocol | None = None,
        config: EngineConfig | None = None,
    ) -> None:
        self.kv_manager = kv_manager
        self.runner = runner
        self.tokenizer = tokenizer or SimpleByteTokenizer(vocab_size=max(512, runner.vocab_size))
        self.config = config or EngineConfig(eos_token_id=self.tokenizer.eos_token_id)
        if self.config.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.config.chunk_size}")
        if not (0.0 < self.config.swap_watermark <= 1.0):
            raise ValueError(f"swap_watermark must be in (0, 1], got {self.config.swap_watermark}")

        self._prefill_queue: deque[ActiveRequest] = deque()
        self._decode_active: list[ActiveRequest] = []
        self._requests: dict[str, ActiveRequest] = {}
        self._session_inflight: dict[str, str] = {}  # session_id -> request_id

        # Metrics counters
        self._step_index: int = 0
        self._total_prefill_chunks: int = 0
        self._total_prefill_tokens: int = 0
        self._prefix_hit_tokens_total: int = 0
        self._total_decode_tokens: int = 0
        self._shared_prefix_decode_steps: int = 0
        self._splitk_int8_decode_steps: int = 0
        self._adaptive_fwht_int4_decode_steps: int = 0
        self._dspark_decode_steps: int = 0
        self._max_active_decode_batch: int = 0
        self._coalesced_decode_steps: int = 0
        self._pinned_system_prefix_hashes: list[bytes] = []
        self._pinned_system_prefix_tokens: int = 0
        self._total_swap_outs: int = 0
        self._total_swap_ins: int = 0
        self.swap_history: list[SwapMetrics] = []

    # ---- Queue & state introspection ----
    @property
    def prefill_queue_depth(self) -> int:
        return len(self._prefill_queue)

    @property
    def decode_queue_depth(self) -> int:
        return len(self._decode_active)

    @property
    def has_pending_work(self) -> bool:
        return bool(self._prefill_queue or self._decode_active)

    def get_request(self, request_id: str) -> ActiveRequest:
        return self._requests[request_id]

    def _effective_pool_utilization(self) -> float:
        pool = self.kv_manager.pool
        g_util = pool.used_global_pages / pool.num_global_pages if pool.num_global_pages > 0 else 0.0
        l_util = pool.used_local_pages / pool.num_local_pages if pool.num_local_pages > 0 else 0.0
        return max(pool.hbm_utilization, g_util, l_util)

    def _record_reactive_swaps(self, before_swapped: set[str]) -> list[str]:
        after_swapped = set(self.kv_manager.swapper.swapped_sessions.keys())
        newly = sorted(after_swapped - before_swapped)
        if newly:
            self._total_swap_outs += len(newly)
        return newly

    def _maybe_auto_swap_idle_sessions(self, *, exclude: set[str] | None = None) -> list[str]:
        """Swap LRU `PAUSED` sessions to host RAM whenever pool utilization >= `swap_watermark`."""
        excluded = exclude or set()
        swapped_ids: list[str] = []
        while self._effective_pool_utilization() >= self.config.swap_watermark:
            # Select strict LRU PAUSED session (smallest last_touched_step) using public fields
            paused_candidates = [
                sess
                for sid, sess in self.kv_manager.sessions.items()
                if sess.status == SessionStatus.PAUSED
                and sid not in excluded
                and sid not in self._session_inflight
            ]
            if not paused_candidates:
                break
            victim = min(paused_candidates, key=lambda s: s.last_touched_step)
            metrics = self.kv_manager.swap_out(victim.session_id)
            self._total_swap_outs += 1
            self.swap_history.append(metrics)
            swapped_ids.append(victim.session_id)
        return swapped_ids

    # ---- Turn submission ----
    def submit_turn(self, req: GenerationRequest) -> ActiveRequest:
        """Accept a new or follow-up Claude Code turn, matching Radix prefix & queuing delta."""
        sid = req.session_id
        if sid in self._session_inflight:
            raise ValueError(f"Session {sid!r} already has an in-flight request.")
        tok_arr = np.asarray(req.token_ids, dtype=np.int32).reshape(-1)
        if tok_arr.size == 0:
            raise ValueError("GenerationRequest.token_ids must be non-empty.")
        if int(tok_arr.size) > int(self.config.max_context):
            raise ValueError(
                f"Prompt length {int(tok_arr.size)} exceeds configured max_context={int(self.config.max_context)}."
            )
        if req.max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {req.max_tokens}")
        remaining_ctx = max(1, int(self.config.max_context) - int(tok_arr.size))
        effective_max_tokens = min(int(req.max_tokens), remaining_ctx)

        request_id = req.request_id or f"req_{uuid.uuid4().hex[:12]}"
        page_sz = self.kv_manager.pool.page_size
        pin_pages = max(0, int(req.cache_prefix_hint) // page_sz)

        # Proactively relieve HBM pressure before admitting a turn
        self._maybe_auto_swap_idle_sessions(exclude={sid})

        swap_in_metrics: SwapMetrics | None = None
        skip_zero_delta = False
        existing = self.kv_manager.sessions.get(sid)

        if existing is not None and existing.status != SessionStatus.CLOSED:
            before_sw = set(self.kv_manager.swapper.swapped_sessions.keys())
            swap_in_metrics = self.kv_manager.resume_session(sid)
            self._record_reactive_swaps(before_sw)
            if swap_in_metrics is not None:
                self._total_swap_ins += 1
                self.swap_history.append(swap_in_metrics)

            sess = self.kv_manager.sessions[sid]
            prior_len = sess.seq_len
            if tok_arr.size > prior_len and np.array_equal(tok_arr[:prior_len], sess.token_ids):
                cached_prefix_tokens = prior_len
                delta_tokens = tok_arr[prior_len:].copy()
            elif tok_arr.size == prior_len and np.array_equal(tok_arr, sess.token_ids):
                cached_prefix_tokens = prior_len
                delta_tokens = tok_arr[-1:].copy()
                skip_zero_delta = True
            else:
                # Conversation diverged/rewound -> close and re-create from Radix prefix match
                self.kv_manager.close_session(sid)
                existing = None

        if existing is None or existing.status == SessionStatus.CLOSED:
            matched_nodes, _ = self.kv_manager.prefix_cache.match_tokens(tok_arr)
            matched_toks = len(matched_nodes) * page_sz
            if matched_toks >= int(tok_arr.size):
                matched_toks = max(0, matched_toks - page_sz)
            matched_pages = matched_toks // page_sz

            before_sw = set(self.kv_manager.swapper.swapped_sessions.keys())
            self.kv_manager.create_session(
                sid,
                tok_arr[:matched_toks],
                pin_prefix_pages=min(pin_pages, matched_pages),
            )
            self._record_reactive_swaps(before_sw)
            cached_prefix_tokens = matched_toks
            delta_tokens = tok_arr[matched_toks:].copy()

        cache_creation_tokens = max(
            0, min(int(req.cache_prefix_hint), int(tok_arr.size)) - cached_prefix_tokens
        )
        self._prefix_hit_tokens_total += cached_prefix_tokens

        seed_val = (
            req.seed
            if req.seed is not None
            else int.from_bytes(hashlib.blake2b(request_id.encode("utf-8"), digest_size=8).digest(), "little")
        )
        active_req = ActiveRequest(
            request_id=request_id,
            session_id=sid,
            full_prompt_tokens=tok_arr.copy(),
            delta_tokens=delta_tokens,
            cached_prefix_tokens=cached_prefix_tokens,
            cache_creation_tokens=cache_creation_tokens,
            pin_prefix_pages=pin_pages,
            max_tokens=effective_max_tokens,
            temperature=float(req.temperature),
            stop_sequences=tuple(req.stop_sequences),
            stop_token_ids=tuple(int(t) for t in req.stop_token_ids),
            rng=np.random.default_rng(seed_val),
            skip_kv_append_zero_delta=skip_zero_delta,
            swap_in_metrics=swap_in_metrics,
        )
        self._requests[request_id] = active_req
        self._session_inflight[sid] = request_id
        if isinstance(self.runner, LocalMockRunner):
            self.runner.begin_turn_plan(sid, active_req.full_prompt_tokens)
        self._prefill_queue.append(active_req)
        return active_req

    # ---- Sampling & stopping ----
    def _sample_token(self, logits: np.ndarray, req: ActiveRequest) -> int:
        arr = np.asarray(logits, dtype=np.float64).reshape(-1)
        if req.temperature <= 1e-6:
            return int(np.argmax(arr))
        scaled = arr / float(req.temperature)
        scaled -= np.max(scaled)
        probs = np.exp(scaled)
        probs /= np.sum(probs)
        return int(req.rng.choice(arr.shape[0], p=probs))

    def _consume_generated_token(self, req: ActiveRequest, tok: int) -> bool:
        """Consume a newly sampled token; return True if request is now finished."""
        if tok == self.config.eos_token_id or tok in req.stop_token_ids:
            req.finished = True
            req.finish_reason = "end_turn"
            return True

        req.generated_tokens.append(int(tok))
        self._total_decode_tokens += 1

        if req.stop_sequences:
            max_stop_len = max((len(s) for s in req.stop_sequences if s), default=0)
            if max_stop_len > 0:
                tail_toks = req.generated_tokens[-(max_stop_len + 16) :]
                tail_text = self.tokenizer.decode(tail_toks)
                for stop_seq in req.stop_sequences:
                    if stop_seq and stop_seq in tail_text:
                        req.finished = True
                        req.finish_reason = "stop_sequence"
                        req.matched_stop_sequence = stop_seq
                        return True

        if len(req.generated_tokens) >= req.max_tokens:
            req.finished = True
            req.finish_reason = "max_tokens"
            return True

        return False

    def _finish_request(self, req: ActiveRequest) -> list[str]:
        """Pause the completed turn's session and auto-swap if HBM >= swap_watermark."""
        req.pending_decode_token = None
        self._session_inflight.pop(req.session_id, None)
        if isinstance(self.runner, LocalMockRunner):
            self.runner.clear_turn_plan(req.session_id)
        if req.session_id in self.kv_manager.sessions:
            self.kv_manager.pause_session(req.session_id)
        swapped = self._maybe_auto_swap_idle_sessions()
        # Bound long-lived history tables without evicting active/recent requests.
        if len(self._requests) > 1024:
            inflight_ids = set(self._session_inflight.values())
            for rid in list(self._requests.keys()):
                if len(self._requests) <= 1024:
                    break
                if rid != req.request_id and rid not in inflight_ids and self._requests[rid].finished:
                    self._requests.pop(rid, None)
        if len(self.swap_history) > 4096:
            del self.swap_history[:-4096]
        return swapped

    # ---- Adaptive decode grouping ----
    def _partition_decode_batches(
        self, active_reqs: Sequence[ActiveRequest]
    ) -> list[tuple[list[ActiveRequest], DecodeDispatchMode]]:
        """Group active decode sessions by deepest shared Radix prefix block; fallback for unshared."""
        if not active_reqs:
            return []

        min_pages = max(1, int(self.config.min_shared_prefix_pages))
        hash_counts: dict[bytes, int] = {}
        sess_map: dict[str, KVSession] = {}
        for req in active_reqs:
            sess = self.kv_manager.sessions[req.session_id]
            sess_map[req.session_id] = sess
            for h in sess.full_block_hashes:
                hash_counts[h] = hash_counts.get(h, 0) + 1

        # Assign each request to its deepest full block hash shared by >= 2 active decode sessions
        grouped: dict[bytes, list[ActiveRequest]] = {}
        unshared: list[ActiveRequest] = []
        for req in active_reqs:
            hashes = sess_map[req.session_id].full_block_hashes
            deepest_shared: bytes | None = None
            for idx in range(len(hashes) - 1, min_pages - 2, -1):
                if hash_counts.get(hashes[idx], 0) >= 2:
                    deepest_shared = hashes[idx]
                    break
            if deepest_shared is not None:
                grouped.setdefault(deepest_shared, []).append(req)
            else:
                unshared.append(req)

        # Any bucket that ended up with size 1 cannot share a prefix -> demote to unshared
        batches: list[tuple[list[ActiveRequest], DecodeDispatchMode]] = []
        for reqs in grouped.values():
            if len(reqs) >= 2:
                mode = (
                    DecodeDispatchMode.DSPARK_SPECULATIVE
                    if self.config.enable_dspark
                    else DecodeDispatchMode.SHARED_PREFIX_INT8
                )
                batches.append((reqs, mode))
            else:
                unshared.extend(reqs)

        # Second pass on leftover unshared sessions: check if >=2 share a shallower common prefix
        if len(unshared) >= 2:
            rem_counts: dict[bytes, int] = {}
            for req in unshared:
                for h in sess_map[req.session_id].full_block_hashes:
                    rem_counts[h] = rem_counts.get(h, 0) + 1
            rem_grouped: dict[bytes, list[ActiveRequest]] = {}
            truly_unshared: list[ActiveRequest] = []
            for req in unshared:
                hashes = sess_map[req.session_id].full_block_hashes
                found: bytes | None = None
                for idx in range(len(hashes) - 1, min_pages - 2, -1):
                    if rem_counts.get(hashes[idx], 0) >= 2:
                        found = hashes[idx]
                        break
                if found is not None:
                    rem_grouped.setdefault(found, []).append(req)
                else:
                    truly_unshared.append(req)
            for reqs in rem_grouped.values():
                if len(reqs) >= 2:
                    mode = (
                        DecodeDispatchMode.DSPARK_SPECULATIVE
                        if self.config.enable_dspark
                        else DecodeDispatchMode.SHARED_PREFIX_INT8
                    )
                    batches.append((reqs, mode))
                else:
                    truly_unshared.extend(reqs)
            unshared = truly_unshared

        if unshared:
            if self.config.enable_dspark:
                unshared_mode = DecodeDispatchMode.DSPARK_SPECULATIVE
            elif (
                self.kv_manager.pool.global_kv_dtype == "int4"
                or self.config.prefer_adaptive_fwht_int4
            ):
                unshared_mode = DecodeDispatchMode.ADAPTIVE_FWHT_INT4
            else:
                unshared_mode = DecodeDispatchMode.SPLITK_INT8
            batches.append((unshared, unshared_mode))

        return batches

    # ---- One continuous-batching step (interleaved chunked prefill + adaptive decode) ----
    def step(self) -> StepReport:
        """Execute ONE scheduler step: bounded prefill chunks + full active decode batching."""
        self._step_index += 1
        budget = (
            self.config.prefill_token_budget
            if self.config.prefill_token_budget is not None
            else self.config.chunk_size
        )

        prefill_chunks_step = 0
        prefill_tokens_step = 0
        prefill_sids: list[str] = []
        decode_tokens_step = 0
        decode_sids: list[str] = []
        decode_records: list[DecodeBatchRecord] = []
        finished_ids: list[str] = []
        auto_swapped: list[str] = []
        newly_ready_decode: list[ActiveRequest] = []

        # ---- Phase 1: Chunked Prefill (bounded token budget so decode is NEVER starved!) ----
        remaining_budget = budget
        q_initial = len(self._prefill_queue)
        visited = 0

        while self._prefill_queue and remaining_budget > 0 and visited < q_initial:
            req = self._prefill_queue.popleft()
            visited += 1
            if req.finished:
                continue

            rem_delta = int(req.delta_tokens.shape[0]) - req.prefill_cursor
            c_len = min(self.config.chunk_size, remaining_budget, rem_delta)
            chunk = req.delta_tokens[req.prefill_cursor : req.prefill_cursor + c_len]

            before_sw = set(self.kv_manager.swapper.swapped_sessions.keys())
            sw_in = self.kv_manager.ensure_resident(req.session_id)
            auto_swapped.extend(self._record_reactive_swaps(before_sw))
            if sw_in is not None:
                self._total_swap_ins += 1
                self.swap_history.append(sw_in)

            sess = self.kv_manager.sessions[req.session_id]
            start_pos = (
                max(0, sess.seq_len - 1) if req.skip_kv_append_zero_delta else sess.seq_len
            )
            pf_out = self.runner.prefill_chunk(sess, chunk, start_pos, self.kv_manager.pool)

            if not req.skip_kv_append_zero_delta:
                before_sw = set(self.kv_manager.swapper.swapped_sessions.keys())
                self.kv_manager.append_tokens(
                    req.session_id,
                    chunk,
                    k_global=pf_out.k_global,
                    v_global=pf_out.v_global,
                    k_local=pf_out.k_local,
                    v_local=pf_out.v_local,
                )
                auto_swapped.extend(self._record_reactive_swaps(before_sw))
                sess.conv_state = pf_out.conv_state

                # Pin newly completed prompt-cache prefix blocks when `cache_prefix_hint` was set
                if req.pin_prefix_pages > 0 and sess.full_block_hashes:
                    n_pin = min(req.pin_prefix_pages, len(sess.full_block_hashes))
                    for h in sess.full_block_hashes[:n_pin]:
                        self.kv_manager._pinned_prefixes.add(h)

            req.prefill_cursor += c_len
            req.prefill_chunks_executed += 1
            prefill_chunks_step += 1
            prefill_tokens_step += c_len
            prefill_sids.append(req.session_id)
            self._total_prefill_chunks += 1
            self._total_prefill_tokens += c_len
            remaining_budget -= c_len

            if req.prefill_cursor >= int(req.delta_tokens.shape[0]):
                first_tok = self._sample_token(pf_out.next_token_logits, req)
                if isinstance(self.runner, LocalMockRunner):
                    self.runner.advance_plan_after_prefill_emit(req.session_id)
                done = self._consume_generated_token(req, first_tok)
                if not done:
                    req.pending_decode_token = first_tok
                    newly_ready_decode.append(req)
                else:
                    finished_ids.append(req.request_id)
                    auto_swapped.extend(self._finish_request(req))
            else:
                # Re-enqueue at tail for round-robin fairness across concurrent prefills
                self._prefill_queue.append(req)

        # ---- Phase 2: Adaptive Decode Batching (runs in the SAME step -> zero starvation!) ----
        if self._decode_active:
            batch_reqs = self._decode_active[: self.config.max_decode_batch_size]
            n_active_decode = len(batch_reqs)
            if n_active_decode > self._max_active_decode_batch:
                self._max_active_decode_batch = n_active_decode
            if n_active_decode >= 2:
                self._coalesced_decode_steps += 1
            for req in batch_reqs:
                before_sw = set(self.kv_manager.swapper.swapped_sessions.keys())
                sw_in = self.kv_manager.ensure_resident(req.session_id)
                auto_swapped.extend(self._record_reactive_swaps(before_sw))
                if sw_in is not None:
                    self._total_swap_ins += 1
                    self.swap_history.append(sw_in)

            grouped_batches = self._partition_decode_batches(batch_reqs)
            still_decoding: list[ActiveRequest] = []

            for sub_reqs, mode in grouped_batches:
                sids = tuple(r.session_id for r in sub_reqs)
                sp_batch: SharedPrefixBatch | None = None
                if mode == DecodeDispatchMode.SHARED_PREFIX_INT8 or (
                    mode == DecodeDispatchMode.DSPARK_SPECULATIVE and len(sids) >= 2
                ):
                    cand = self.kv_manager.build_shared_prefix_batch(sids)
                    if cand.prefix_pages_shared > 0:
                        sp_batch = cand
                    elif mode == DecodeDispatchMode.SHARED_PREFIX_INT8:
                        mode = (
                            DecodeDispatchMode.ADAPTIVE_FWHT_INT4
                            if (
                                self.kv_manager.pool.global_kv_dtype == "int4"
                                or self.config.prefer_adaptive_fwht_int4
                            )
                            else DecodeDispatchMode.SPLITK_INT8
                        )

                # Build dense block tables for runner
                all_pages = [self.kv_manager.get_session_global_pages(sid) for sid in sids]
                max_p = max((len(p) for p in all_pages), default=0)
                g_bt = np.zeros((len(sids), max_p), dtype=np.int32)
                for idx_b, pages in enumerate(all_pages):
                    if pages:
                        g_bt[idx_b, : len(pages)] = pages
                swa_bt = np.asarray(
                    [self.kv_manager.sessions[sid].swa_pages for sid in sids], dtype=np.int32
                )
                seq_lens = np.asarray(
                    [self.kv_manager.sessions[sid].seq_len for sid in sids], dtype=np.int32
                )
                in_tokens = np.asarray(
                    [
                        r.pending_decode_token
                        if r.pending_decode_token is not None
                        else self.config.eos_token_id
                        for r in sub_reqs
                    ],
                    dtype=np.int32,
                )
                conv_states = [
                    self.kv_manager.sessions[sid].conv_state  # type: ignore[misc]
                    for sid in sids
                ]

                d_in = DecodeBatchInput(
                    session_ids=sids,
                    token_ids=in_tokens,
                    positions=seq_lens.copy(),
                    dispatch_mode=mode,
                    shared_prefix_batch=sp_batch,
                    global_block_tables=g_bt,
                    swa_block_tables=swa_bt,
                    seq_lens=seq_lens,
                    conv_states=conv_states,
                )
                d_out = self.runner.decode_batch(d_in, self.kv_manager.pool)

                if mode == DecodeDispatchMode.SHARED_PREFIX_INT8:
                    self._shared_prefix_decode_steps += 1
                elif mode == DecodeDispatchMode.ADAPTIVE_FWHT_INT4:
                    self._adaptive_fwht_int4_decode_steps += 1
                elif mode == DecodeDispatchMode.DSPARK_SPECULATIVE:
                    self._dspark_decode_steps += 1
                else:
                    self._splitk_int8_decode_steps += 1

                decode_records.append(
                    DecodeBatchRecord(
                        session_ids=sids,
                        dispatch_mode=mode,
                        prefix_pages_shared=(
                            sp_batch.prefix_pages_shared if sp_batch is not None else 0
                        ),
                        dedup_ratio=sp_batch.dedup_ratio if sp_batch is not None else 1.0,
                    )
                )

                for i, req in enumerate(sub_reqs):
                    before_sw = set(self.kv_manager.swapper.swapped_sessions.keys())
                    self.kv_manager.append_tokens(
                        req.session_id,
                        in_tokens[i : i + 1],
                        k_global=d_out.k_global[i],
                        v_global=d_out.v_global[i],
                        k_local=d_out.k_local[i],
                        v_local=d_out.v_local[i],
                    )
                    auto_swapped.extend(self._record_reactive_swaps(before_sw))
                    self.kv_manager.sessions[req.session_id].conv_state = d_out.conv_states[i]

                    next_tok = self._sample_token(d_out.next_token_logits[i], req)
                    req.decode_steps_executed += 1
                    decode_tokens_step += 1
                    decode_sids.append(req.session_id)

                    done = self._consume_generated_token(req, next_tok)
                    if done:
                        finished_ids.append(req.request_id)
                        auto_swapped.extend(self._finish_request(req))
                    else:
                        req.pending_decode_token = next_tok
                        still_decoding.append(req)

            # Preserve any unscheduled tail beyond max_decode_batch_size + append newly ready
            overflow = self._decode_active[self.config.max_decode_batch_size :]
            self._decode_active = still_decoding + overflow

        if newly_ready_decode:
            self._decode_active.extend(newly_ready_decode)

        # Final proactive watermark sweep
        auto_swapped.extend(self._maybe_auto_swap_idle_sessions())

        return StepReport(
            step_index=self._step_index,
            prefill_chunks_executed=prefill_chunks_step,
            prefill_tokens_processed=prefill_tokens_step,
            prefill_sessions=tuple(prefill_sids),
            decode_tokens_emitted=decode_tokens_step,
            decode_sessions=tuple(decode_sids),
            decode_batches=tuple(decode_records),
            finished_requests=tuple(finished_ids),
            auto_swapped_out=tuple(auto_swapped),
        )

    def run_until_idle(self, *, max_steps: int = 100_000) -> list[StepReport]:
        """Step the scheduler until all queued prefills and active decodes complete."""
        reports: list[StepReport] = []
        while self.has_pending_work and len(reports) < max_steps:
            reports.append(self.step())
        return reports

    def close_session(self, session_id: str, *, evict_unreferenced_prefix: bool = False) -> None:
        """Close a session cleanly (cancelling any in-flight request) with zero page leaks."""
        inflight_id = self._session_inflight.pop(session_id, None)
        if inflight_id is not None:
            req = self._requests.get(inflight_id)
            if req is not None:
                req.finished = True
                req.finish_reason = req.finish_reason or "cancelled"
            self._prefill_queue = deque(r for r in self._prefill_queue if r.session_id != session_id)
            self._decode_active = [r for r in self._decode_active if r.session_id != session_id]
        if isinstance(self.runner, LocalMockRunner):
            self.runner.clear_turn_plan(session_id)
        self.kv_manager.close_session(
            session_id, evict_unreferenced_prefix=evict_unreferenced_prefix
        )

    def warm_and_pin_prefix(
        self,
        token_ids: Sequence[int],
        *,
        bootstrap_session_id: str = "__torad_pinned_system_prefix__",
    ) -> dict[str, Any]:
        """Prefill and permanently pin a shared system-prompt prefix in `RadixPrefixCache`.

        Full 128-token blocks are pinned with an extra refcount (+1) and registered in
        `kv_manager._pinned_prefixes` so LRU eviction or HBM pressure can never evict them.
        The temporary bootstrap session is closed afterward so it consumes zero SWA ring pages
        and never enters the active/paused session list.
        """
        tok_arr = np.asarray(token_ids, dtype=np.int32).reshape(-1)
        if tok_arr.size == 0:
            return {"tokens": 0, "pinned_pages": 0, "pinned_tokens": 0}
        if int(tok_arr.size) > int(self.config.max_context):
            raise ValueError(
                f"Configured system prefix ({int(tok_arr.size)} tokens) exceeds max_context={int(self.config.max_context)}."
            )

        page_sz = self.kv_manager.pool.page_size
        full_tokens = (int(tok_arr.size) // page_sz) * page_sz
        if full_tokens == 0:
            # Fewer than 1 full KV page (128 tokens) — cannot form a Radix block yet.
            return {"tokens": int(tok_arr.size), "pinned_pages": 0, "pinned_tokens": 0}

        prefix_full = tok_arr[:full_tokens]
        matched_nodes, _ = self.kv_manager.prefix_cache.match_tokens(prefix_full)
        matched_toks = len(matched_nodes) * page_sz

        self.kv_manager.create_session(
            bootstrap_session_id,
            prefix_full[:matched_toks],
            pin_prefix_pages=len(matched_nodes),
        )
        try:
            sess = self.kv_manager.sessions[bootstrap_session_id]
            cursor = matched_toks
            while cursor < full_tokens:
                c_len = min(self.config.chunk_size, full_tokens - cursor)
                chunk = prefix_full[cursor : cursor + c_len]
                pf_out = self.runner.prefill_chunk(sess, chunk, sess.seq_len, self.kv_manager.pool)
                self.kv_manager.append_tokens(
                    bootstrap_session_id,
                    chunk,
                    k_global=pf_out.k_global,
                    v_global=pf_out.v_global,
                    k_local=pf_out.k_local,
                    v_local=pf_out.v_local,
                )
                sess.conv_state = pf_out.conv_state
                cursor += c_len

            pinned_hashes = list(sess.full_block_hashes)
            newly_pinned = 0
            for h in pinned_hashes:
                if h not in self._pinned_system_prefix_hashes:
                    self.kv_manager.prefix_cache.acquire_existing(h)
                    self.kv_manager._pinned_prefixes.add(h)
                    self._pinned_system_prefix_hashes.append(h)
                    newly_pinned += 1
        finally:
            self.kv_manager.close_session(bootstrap_session_id, evict_unreferenced_prefix=False)

        self._pinned_system_prefix_tokens = len(self._pinned_system_prefix_hashes) * page_sz
        return {
            "tokens": int(tok_arr.size),
            "pinned_pages": len(self._pinned_system_prefix_hashes),
            "pinned_tokens": self._pinned_system_prefix_tokens,
            "newly_pinned_pages": newly_pinned,
        }

    def evict_unused_prefixes(self) -> int:
        """Reclaim every zero-refcount cached prefix page back into the free pool."""
        return self.kv_manager.evict_all_unreferenced_prefix_pages()

    def metrics(self) -> dict[str, Any]:
        """Return structured JSON telemetry for `/metrics`."""
        st: PoolStats = self.kv_manager.stats()
        gib = float(1024**3)
        mib = float(1024**2)
        return {
            "model": self.config.model_name,
            "runner": self.runner.name,
            "sessions": {
                "active": st.active_sessions,
                "paused": st.paused_sessions,
                "swapped": st.swapped_sessions,
                "total": st.active_sessions + st.paused_sessions + st.swapped_sessions,
            },
            "prefix_cache": {
                "cached_pages": self.kv_manager.prefix_cache.num_cached_pages,
                "pinned_system_prefix_pages": len(self._pinned_system_prefix_hashes),
                "pinned_system_prefix_tokens": self._pinned_system_prefix_tokens,
                "evictable_pages": st.global_pages_cached_evictable,
                "total_logical_global_pages": st.total_logical_global_pages,
                "dedup_ratio": round(st.physical_global_dedup_ratio, 4),
                "prefix_hit_tokens_total": self._prefix_hit_tokens_total,
                "prefill_tokens_total": self._total_prefill_tokens,
            },
            "memory": {
                "hbm_used_gib_per_chip": round(st.hbm_used_bytes_per_chip / gib, 6),
                "hbm_capacity_gib_per_chip": round(st.hbm_capacity_bytes_per_chip / gib, 6),
                "hbm_utilization": round(st.hbm_utilization, 6),
                "host_ram_used_mib_per_chip": round(st.host_ram_used_bytes_per_chip / mib, 6),
                "global_pages_used": st.global_pages_used,
                "global_pages_total": st.global_pages_total,
                "local_pages_used": st.local_pages_used,
                "local_pages_total": st.local_pages_total,
            },
            "scheduler": {
                "chunked_prefill_queue_depth": self.prefill_queue_depth,
                "decode_queue_depth": self.decode_queue_depth,
                "max_context": int(self.config.max_context),
                "max_decode_batch_size": int(self.config.max_decode_batch_size),
                "max_active_decode_batch_size": self._max_active_decode_batch,
                "coalesced_decode_steps": self._coalesced_decode_steps,
                "chunk_size": self.config.chunk_size,
                "swap_watermark": self.config.swap_watermark,
                "total_steps": self._step_index,
                "total_prefill_chunks": self._total_prefill_chunks,
                "total_decode_tokens": self._total_decode_tokens,
                "shared_prefix_decode_steps": self._shared_prefix_decode_steps,
                "splitk_int8_decode_steps": self._splitk_int8_decode_steps,
                "adaptive_fwht_int4_decode_steps": self._adaptive_fwht_int4_decode_steps,
                "dspark_decode_steps": self._dspark_decode_steps,
                "total_swap_outs": self._total_swap_outs,
                "total_swap_ins": self._total_swap_ins,
            },
        }


# ---------------------------------------------------------------------------
# 4. Pure-Python Anthropic `/v1/messages` & OpenAI `/v1/chat/completions` Adapter
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ParsedAPIRequest:
    """Canonical parsed turn ready for `Inkling2ServingEngine.submit_turn`."""

    session_id: str
    model: str
    token_ids: list[int]
    cache_prefix_hint: int
    cache_breakpoints: tuple[int, ...]
    max_tokens: int
    temperature: float
    stop_sequences: tuple[str, ...]
    stream: bool


def _is_ephemeral_cache_control(obj: Any) -> bool:
    return isinstance(obj, dict) and obj.get("type") == "ephemeral"


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _format_content_blocks(content: Any) -> list[tuple[str, bool]]:
    """Serialize Anthropic/OpenAI message content into `(segment_text, has_ephemeral_cache)` pairs."""
    if isinstance(content, str):
        return [(content, False)]
    if not isinstance(content, list):
        return [(str(content), False)]

    segments: list[tuple[str, bool]] = []
    for block in content:
        if isinstance(block, str):
            segments.append((block, False))
            continue
        if not isinstance(block, dict):
            segments.append((str(block), False))
            continue
        btype = block.get("type", "text")
        is_cached = _is_ephemeral_cache_control(block.get("cache_control"))
        if btype == "text":
            segments.append((str(block.get("text", "")), is_cached))
        elif btype == "tool_use":
            payload = {
                "id": block.get("id", ""),
                "name": block.get("name", ""),
                "input": block.get("input", {}),
            }
            segments.append((f"<tool_use>{_canonical_json(payload)}</tool_use>", is_cached))
        elif btype == "tool_result":
            inner = block.get("content", "")
            if isinstance(inner, list):
                inner_text = "".join(
                    str(item.get("text", "")) if isinstance(item, dict) else str(item)
                    for item in inner
                )
            else:
                inner_text = str(inner)
            payload = {
                "tool_use_id": block.get("tool_use_id", ""),
                "is_error": bool(block.get("is_error", False)),
                "content": inner_text,
            }
            segments.append((f"<tool_result>{_canonical_json(payload)}</tool_result>", is_cached))
        else:
            segments.append((_canonical_json(block), is_cached))
    return segments


def _extract_output_blocks(
    generated_text: str,
    raw_finish_reason: str | None,
    matched_stop: str | None,
) -> tuple[list[dict[str, Any]], str]:
    """Parse raw model text into Anthropic content blocks (`text` + `tool_use`) & `stop_reason`."""
    text = generated_text
    if matched_stop and text.endswith(matched_stop):
        text = text[: -len(matched_stop)]

    blocks: list[dict[str, Any]] = []
    has_tool_use = False
    cursor = 0

    for match in _TOOL_USE_TAG_RE.finditer(text):
        prefix_txt = text[cursor : match.start()]
        if prefix_txt:
            blocks.append({"type": "text", "text": prefix_txt})
        raw_json = match.group(1)
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict) and "name" in parsed:
                tool_id = str(parsed.get("id") or f"toolu_{uuid.uuid4().hex[:12]}")
                tool_input = parsed.get("input", {})
                if not isinstance(tool_input, dict):
                    tool_input = {"value": tool_input}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tool_id,
                        "name": str(parsed["name"]),
                        "input": tool_input,
                    }
                )
                has_tool_use = True
            else:
                blocks.append({"type": "text", "text": match.group(0)})
        except json.JSONDecodeError:
            blocks.append({"type": "text", "text": match.group(0)})
        cursor = match.end()

    tail = text[cursor:]
    if tail or not blocks:
        blocks.append({"type": "text", "text": tail})

    if has_tool_use:
        stop_reason = "tool_use"
    elif raw_finish_reason == "max_tokens":
        stop_reason = "max_tokens"
    elif raw_finish_reason == "stop_sequence":
        stop_reason = "stop_sequence"
    else:
        stop_reason = "end_turn"
    return blocks, stop_reason


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class ServingAPIHandler:
    """Pure-Python Anthropic `/v1/messages`, OpenAI `/v1/chat/completions`, `/health`, `/metrics`."""

    def __init__(self, engine: Inkling2ServingEngine) -> None:
        self.engine = engine
        self.tokenizer = engine.tokenizer

    # ---- Request parsers ----
    def parse_anthropic_messages_request(
        self,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
    ) -> ParsedAPIRequest:
        """Translate Anthropic `/v1/messages` payload + `cache_control` into `ParsedAPIRequest`."""
        hdrs = {k.lower(): v for k, v in (headers or {}).items()}
        meta = payload.get("metadata") or {}
        session_id = str(
            hdrs.get("x-session-id")
            or payload.get("session_id")
            or meta.get("session_id")
            or meta.get("user_id")
            or f"sess_{uuid.uuid4().hex[:12]}"
        )
        model = str(payload.get("model") or self.engine.config.model_name)
        max_tokens = int(payload.get("max_tokens", 1024))
        temperature = float(payload.get("temperature", 0.0))
        stop_seqs = tuple(str(s) for s in (payload.get("stop_sequences") or ()))
        stream = bool(payload.get("stream", False))

        token_ids: list[int] = []
        breakpoints: list[int] = []

        def _append_seg(seg_text: str, cached: bool = False) -> None:
            if seg_text:
                token_ids.extend(self.tokenizer.encode(seg_text))
            if cached:
                breakpoints.append(len(token_ids))

        # 1. System prompt (`str` or list of text blocks with optional `cache_control`)
        system = payload.get("system")
        if system:
            _append_seg("<|system|>\n")
            for seg_text, is_cached in _format_content_blocks(system):
                _append_seg(seg_text, cached=is_cached)
            _append_seg("\n<|/system|>\n")
            if isinstance(system, list) and any(
                isinstance(b, dict) and _is_ephemeral_cache_control(b.get("cache_control"))
                for b in system
            ):
                breakpoints.append(len(token_ids))

        # 2. Tool schemas (with optional per-tool `cache_control: {"type": "ephemeral"}`)
        tools = payload.get("tools") or []
        if tools:
            _append_seg("<|tools|>\n")
            for tool in tools:
                if not isinstance(tool, dict):
                    continue
                is_cached = _is_ephemeral_cache_control(tool.get("cache_control"))
                clean_tool = {
                    k: v for k, v in tool.items() if k != "cache_control"
                }
                _append_seg(_canonical_json(clean_tool) + "\n", cached=is_cached)
            _append_seg("<|/tools|>\n")

        # 3. Conversation messages (`user` / `assistant` + `text`, `tool_use`, `tool_result`)
        messages = payload.get("messages") or []
        if not messages:
            raise ValueError("Anthropic /v1/messages payload must include non-empty `messages`.")

        for msg in messages:
            role = str(msg.get("role", "user"))
            _append_seg(f"<|{role}|>\n")
            for seg_text, is_cached in _format_content_blocks(msg.get("content", "")):
                _append_seg(seg_text, cached=is_cached)
            _append_seg(f"\n<|/{role}|>\n")

        # Assistant generation cue
        _append_seg("<|assistant|>\n")

        cache_hint = max(breakpoints) if breakpoints else 0
        return ParsedAPIRequest(
            session_id=session_id,
            model=model,
            token_ids=token_ids,
            cache_prefix_hint=cache_hint,
            cache_breakpoints=tuple(sorted(set(breakpoints))),
            max_tokens=max_tokens,
            temperature=temperature,
            stop_sequences=stop_seqs,
            stream=stream,
        )

    def parse_openai_chat_request(
        self,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
    ) -> ParsedAPIRequest:
        """Translate OpenAI `/v1/chat/completions` payload into `ParsedAPIRequest`."""
        hdrs = {k.lower(): v for k, v in (headers or {}).items()}
        session_id = str(
            hdrs.get("x-session-id")
            or payload.get("session_id")
            or payload.get("user")
            or f"sess_{uuid.uuid4().hex[:12]}"
        )
        model = str(payload.get("model") or self.engine.config.model_name)
        max_tokens = int(
            payload.get("max_completion_tokens")
            if payload.get("max_completion_tokens") is not None
            else payload.get("max_tokens", 1024)
        )
        temperature = float(payload.get("temperature", 0.0))
        raw_stop = payload.get("stop")
        if isinstance(raw_stop, str):
            stop_seqs = (raw_stop,)
        elif isinstance(raw_stop, list):
            stop_seqs = tuple(str(s) for s in raw_stop)
        else:
            stop_seqs = ()
        stream = bool(payload.get("stream", False))

        token_ids: list[int] = []
        breakpoints: list[int] = []

        def _append_seg(seg_text: str, cached: bool = False) -> None:
            if seg_text:
                token_ids.extend(self.tokenizer.encode(seg_text))
            if cached:
                breakpoints.append(len(token_ids))

        messages = payload.get("messages") or []
        if not messages:
            raise ValueError("OpenAI /v1/chat/completions payload must include non-empty `messages`.")

        # Emit leading system/developer prompt BEFORE `<|tools|>` so OpenAI and Anthropic
        # sessions share the exact same byte-for-byte leading Radix system prefix!
        msg_start = 0
        while msg_start < len(messages) and str(messages[msg_start].get("role", "")) in (
            "system",
            "developer",
        ):
            sys_msg = messages[msg_start]
            _append_seg("<|system|>\n")
            content = sys_msg.get("content")
            if content is not None:
                for seg_text, is_cached in _format_content_blocks(content):
                    _append_seg(seg_text, cached=is_cached)
            _append_seg("\n<|/system|>\n")
            breakpoints.append(len(token_ids))
            msg_start += 1

        tools = payload.get("tools") or []
        if tools:
            _append_seg("<|tools|>\n")
            for tool in tools:
                _append_seg(_canonical_json(tool) + "\n")
            _append_seg("<|/tools|>\n")
            breakpoints.append(len(token_ids))

        for msg in messages[msg_start:]:
            role = str(msg.get("role", "user"))
            _append_seg(f"<|{role}|>\n")
            content = msg.get("content")
            if content is not None:
                for seg_text, is_cached in _format_content_blocks(content):
                    _append_seg(seg_text, cached=is_cached)
            tool_calls = msg.get("tool_calls") or []
            for tc in tool_calls:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    parsed_args = {"raw": raw_args}
                tc_payload = {
                    "id": tc.get("id", ""),
                    "name": fn.get("name", ""),
                    "input": parsed_args,
                }
                _append_seg(f"<tool_use>{_canonical_json(tc_payload)}</tool_use>")
            _append_seg(f"\n<|/{role}|>\n")
            if role == "system":
                breakpoints.append(len(token_ids))

        _append_seg("<|assistant|>\n")
        cache_hint = max(breakpoints) if breakpoints else 0
        return ParsedAPIRequest(
            session_id=session_id,
            model=model,
            token_ids=token_ids,
            cache_prefix_hint=cache_hint,
            cache_breakpoints=tuple(sorted(set(breakpoints))),
            max_tokens=max_tokens,
            temperature=temperature,
            stop_sequences=stop_seqs,
            stream=stream,
        )

    # ---- Anthropic `/v1/messages` non-streaming & SSE ----
    def handle_anthropic_messages(
        self,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Run a non-streaming Anthropic `/v1/messages` request to completion."""
        parsed = self.parse_anthropic_messages_request(payload, headers=headers)
        req = self.engine.submit_turn(
            GenerationRequest(
                session_id=parsed.session_id,
                token_ids=parsed.token_ids,
                max_tokens=parsed.max_tokens,
                temperature=parsed.temperature,
                stop_sequences=parsed.stop_sequences,
                cache_prefix_hint=parsed.cache_prefix_hint,
            )
        )
        while not req.finished:
            self.engine.step()

        raw_text = self.tokenizer.decode(req.generated_tokens)
        blocks, stop_reason = _extract_output_blocks(
            raw_text, req.finish_reason, req.matched_stop_sequence
        )
        return {
            "id": f"msg_{req.request_id}",
            "type": "message",
            "role": "assistant",
            "model": parsed.model,
            "content": blocks,
            "stop_reason": stop_reason,
            "stop_sequence": req.matched_stop_sequence,
            "usage": {
                "input_tokens": req.uncached_input_tokens,
                "cache_creation_input_tokens": req.cache_creation_tokens,
                "cache_read_input_tokens": req.cached_prefix_tokens,
                "output_tokens": len(req.generated_tokens),
            },
        }

    def stream_anthropic_messages(
        self,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
    ) -> Iterator[str]:
        """Yield Anthropic `/v1/messages` SSE events (`message_start` .. `message_stop`)."""
        parsed = self.parse_anthropic_messages_request(payload, headers=headers)
        req = self.engine.submit_turn(
            GenerationRequest(
                session_id=parsed.session_id,
                token_ids=parsed.token_ids,
                max_tokens=parsed.max_tokens,
                temperature=parsed.temperature,
                stop_sequences=parsed.stop_sequences,
                cache_prefix_hint=parsed.cache_prefix_hint,
            )
        )
        msg_id = f"msg_{req.request_id}"

        # 1. message_start
        yield _format_sse(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": parsed.model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": req.uncached_input_tokens,
                        "cache_creation_input_tokens": req.cache_creation_tokens,
                        "cache_read_input_tokens": req.cached_prefix_tokens,
                        "output_tokens": 0,
                    },
                },
            },
        )

        # Stream incremental tokens for pure-text turns using lookahead buffering so a partial
        # `<tool_use>` tag never leaks into text_delta events before switching to tool_use blocks.
        tag = "<tool_use>"
        emitted_count = 0
        text_block_open = False
        buffered_for_tool = False
        emitted_text = ""
        pending_buf = ""

        def _holdback_len(buf: str) -> int:
            max_k = min(len(buf), len(tag) - 1)
            for k in range(max_k, 0, -1):
                if buf.endswith(tag[:k]):
                    return k
            return 0

        while not req.finished:
            self.engine.step()
            if len(req.generated_tokens) > emitted_count and not buffered_for_tool:
                new_toks = req.generated_tokens[emitted_count:]
                emitted_count = len(req.generated_tokens)
                pending_buf += self.tokenizer.decode(new_toks)
                tag_pos = pending_buf.find(tag)
                if tag_pos != -1:
                    safe_text = pending_buf[:tag_pos]
                    pending_buf = pending_buf[tag_pos:]
                    buffered_for_tool = True
                else:
                    hold = _holdback_len(pending_buf)
                    safe_text = pending_buf[: len(pending_buf) - hold] if hold else pending_buf
                    pending_buf = pending_buf[len(pending_buf) - hold :] if hold else ""

                if safe_text:
                    if not text_block_open:
                        yield _format_sse(
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": 0,
                                "content_block": {"type": "text", "text": ""},
                            },
                        )
                        text_block_open = True
                    emitted_text += safe_text
                    yield _format_sse(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": {"type": "text_delta", "text": safe_text},
                        },
                    )

        full_text = self.tokenizer.decode(req.generated_tokens)
        blocks, stop_reason = _extract_output_blocks(
            full_text, req.finish_reason, req.matched_stop_sequence
        )

        if not buffered_for_tool and len(blocks) == 1 and blocks[0]["type"] == "text":
            # Flush any trailing unemitted text
            target_text = blocks[0]["text"]
            if not text_block_open:
                yield _format_sse(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "text", "text": ""},
                    },
                )
                text_block_open = True
            if len(target_text) > len(emitted_text):
                rem = target_text[len(emitted_text) :]
                yield _format_sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": rem},
                    },
                )
            yield _format_sse(
                "content_block_stop",
                {"type": "content_block_stop", "index": 0},
            )
        else:
            # Close already-open text block if any, then emit remaining blocks cleanly
            next_idx = 0
            if text_block_open:
                yield _format_sse(
                    "content_block_stop",
                    {"type": "content_block_stop", "index": 0},
                )
                next_idx = 1
                if blocks and blocks[0]["type"] == "text" and blocks[0]["text"].startswith(emitted_text):
                    rem_prefix = blocks[0]["text"][len(emitted_text) :]
                    blocks = (
                        ([{"type": "text", "text": rem_prefix}] if rem_prefix else []) + blocks[1:]
                    )
            for block in blocks:
                if block["type"] == "text":
                    yield _format_sse(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": next_idx,
                            "content_block": {"type": "text", "text": ""},
                        },
                    )
                    if block["text"]:
                        yield _format_sse(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": next_idx,
                                "delta": {"type": "text_delta", "text": block["text"]},
                            },
                        )
                    yield _format_sse(
                        "content_block_stop",
                        {"type": "content_block_stop", "index": next_idx},
                    )
                elif block["type"] == "tool_use":
                    yield _format_sse(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": next_idx,
                            "content_block": {
                                "type": "tool_use",
                                "id": block["id"],
                                "name": block["name"],
                                "input": {},
                            },
                        },
                    )
                    yield _format_sse(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": next_idx,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": _canonical_json(block["input"]),
                            },
                        },
                    )
                    yield _format_sse(
                        "content_block_stop",
                        {"type": "content_block_stop", "index": next_idx},
                    )
                next_idx += 1

        # message_delta + message_stop
        yield _format_sse(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {
                    "stop_reason": stop_reason,
                    "stop_sequence": req.matched_stop_sequence,
                },
                "usage": {"output_tokens": len(req.generated_tokens)},
            },
        )
        yield _format_sse("message_stop", {"type": "message_stop"})

    # ---- OpenAI `/v1/chat/completions` non-streaming & SSE ----
    def handle_openai_chat_completions(
        self,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Run a non-streaming OpenAI `/v1/chat/completions` request to completion."""
        parsed = self.parse_openai_chat_request(payload, headers=headers)
        req = self.engine.submit_turn(
            GenerationRequest(
                session_id=parsed.session_id,
                token_ids=parsed.token_ids,
                max_tokens=parsed.max_tokens,
                temperature=parsed.temperature,
                stop_sequences=parsed.stop_sequences,
                cache_prefix_hint=parsed.cache_prefix_hint,
            )
        )
        while not req.finished:
            self.engine.step()

        raw_text = self.tokenizer.decode(req.generated_tokens)
        blocks, stop_reason = _extract_output_blocks(
            raw_text, req.finish_reason, req.matched_stop_sequence
        )
        text_parts = [b["text"] for b in blocks if b["type"] == "text" and b["text"]]
        tool_calls = [
            {
                "id": b["id"],
                "type": "function",
                "function": {"name": b["name"], "arguments": _canonical_json(b["input"])},
            }
            for b in blocks
            if b["type"] == "tool_use"
        ]
        if stop_reason == "tool_use":
            oai_finish = "tool_calls"
        elif stop_reason == "max_tokens":
            oai_finish = "length"
        else:
            oai_finish = "stop"

        msg_obj: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(text_parts) if text_parts else (None if tool_calls else ""),
        }
        if tool_calls:
            msg_obj["tool_calls"] = tool_calls

        prompt_toks = req.prompt_tokens_total
        comp_toks = len(req.generated_tokens)
        return {
            "id": f"chatcmpl-{req.request_id}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": parsed.model,
            "choices": [
                {
                    "index": 0,
                    "message": msg_obj,
                    "finish_reason": oai_finish,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "total_tokens": prompt_toks + comp_toks,
                "prompt_tokens_details": {
                    "cached_tokens": req.cached_prefix_tokens,
                },
            },
        }

    def stream_openai_chat_completions(
        self,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
    ) -> Iterator[str]:
        """Yield OpenAI `/v1/chat/completions` SSE chunks ending with `data: [DONE]`."""
        parsed = self.parse_openai_chat_request(payload, headers=headers)
        req = self.engine.submit_turn(
            GenerationRequest(
                session_id=parsed.session_id,
                token_ids=parsed.token_ids,
                max_tokens=parsed.max_tokens,
                temperature=parsed.temperature,
                stop_sequences=parsed.stop_sequences,
                cache_prefix_hint=parsed.cache_prefix_hint,
            )
        )
        cmpl_id = f"chatcmpl-{req.request_id}"
        created = int(time.time())

        # Role chunk
        yield "data: " + json.dumps(
            {
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": parsed.model,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
        ) + "\n\n"

        emitted_count = 0
        while not req.finished:
            self.engine.step()
            if len(req.generated_tokens) > emitted_count:
                new_toks = req.generated_tokens[emitted_count:]
                emitted_count = len(req.generated_tokens)
                delta_text = self.tokenizer.decode(new_toks)
                if delta_text:
                    yield "data: " + json.dumps(
                        {
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": parsed.model,
                            "choices": [
                                {"index": 0, "delta": {"content": delta_text}, "finish_reason": None}
                            ],
                        }
                    ) + "\n\n"

        oai_finish = "length" if req.finish_reason == "max_tokens" else "stop"
        prompt_toks = req.prompt_tokens_total
        comp_toks = len(req.generated_tokens)
        yield "data: " + json.dumps(
            {
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": parsed.model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": oai_finish}],
                "usage": {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": comp_toks,
                    "total_tokens": prompt_toks + comp_toks,
                    "prompt_tokens_details": {"cached_tokens": req.cached_prefix_tokens},
                },
            }
        ) + "\n\n"
        yield "data: [DONE]\n\n"

    # ---- `/health` & `/metrics` ----
    def handle_health(self) -> dict[str, Any]:
        st = self.engine.kv_manager.stats()
        return {
            "status": "ok",
            "ready": True,
            "model": self.engine.config.model_name,
            "runner": self.engine.runner.name,
            "active_sessions": st.active_sessions,
            "paused_sessions": st.paused_sessions,
            "swapped_sessions": st.swapped_sessions,
            "hbm_utilization": round(st.hbm_utilization, 6),
        }

    def handle_metrics(self) -> dict[str, Any]:
        return self.engine.metrics()

    # ---- Framework-agnostic HTTP dispatcher ----
    def handle_http_request(
        self,
        method: str,
        path: str,
        body: bytes = b"",
        headers: dict[str, str] | None = None,
    ) -> tuple[int, str, dict[str, Any] | Iterator[str]]:
        """Dispatch `(method, path, body, headers)` -> `(status_code, content_type, payload_or_stream)`."""
        clean_path = path.split("?", 1)[0].rstrip("/") or "/"
        m = method.upper()

        if m == "GET" and clean_path == "/health":
            return int(HTTPStatus.OK), "application/json", self.handle_health()
        if m == "GET" and clean_path == "/metrics":
            return int(HTTPStatus.OK), "application/json", self.handle_metrics()

        if m == "POST" and clean_path in ("/v1/messages", "/v1/chat/completions"):
            try:
                payload = json.loads(body.decode("utf-8")) if body else {}
            except Exception as exc:
                return int(HTTPStatus.BAD_REQUEST), "application/json", {"error": f"Invalid JSON: {exc}"}

            is_stream = bool(payload.get("stream", False))
            if clean_path == "/v1/messages":
                if is_stream:
                    return (
                        int(HTTPStatus.OK),
                        "text/event-stream",
                        self.stream_anthropic_messages(payload, headers=headers),
                    )
                return (
                    int(HTTPStatus.OK),
                    "application/json",
                    self.handle_anthropic_messages(payload, headers=headers),
                )
            else:
                if is_stream:
                    return (
                        int(HTTPStatus.OK),
                        "text/event-stream",
                        self.stream_openai_chat_completions(payload, headers=headers),
                    )
                return (
                    int(HTTPStatus.OK),
                    "application/json",
                    self.handle_openai_chat_completions(payload, headers=headers),
                )

        return (
            int(HTTPStatus.NOT_FOUND),
            "application/json",
            {"error": f"Unsupported route: {m} {clean_path}"},
        )


def create_http_server(
    api_handler: ServingAPIHandler,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> ThreadingHTTPServer:
    """Create a zero-dependency stdlib HTTP server serving `/v1/messages`, `/v1/chat/completions`,
    `/health`, and `/metrics` (pass `port=0` for an ephemeral OS-assigned port in tests).
    """

    class _Inkling2HTTPRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # quiet by default

        def _dispatch(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            hdrs = {k: v for k, v in self.headers.items()}
            status, content_type, result = api_handler.handle_http_request(
                self.command, self.path, body, headers=hdrs
            )
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            if content_type == "text/event-stream":
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                assert not isinstance(result, dict)
                for chunk in result:
                    self.wfile.write(chunk.encode("utf-8"))
                    self.wfile.flush()
            else:
                raw = json.dumps(result, ensure_ascii=False).encode("utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch()

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch()

    return ThreadingHTTPServer((host, port), _Inkling2HTTPRequestHandler)


__all__ = [
    "ActiveRequest",
    "DecodeBatchInput",
    "DecodeBatchOutput",
    "DecodeBatchRecord",
    "DecodeDispatchMode",
    "EngineConfig",
    "GenerationRequest",
    "Inkling2ServingEngine",
    "LocalMockRunner",
    "ModelRunner",
    "ParsedAPIRequest",
    "PrefillChunkOutput",
    "ServingAPIHandler",
    "SimpleByteTokenizer",
    "StepReport",
    "TPUv5pRunner",
    "TPUv5pRunnerConfig",
    "TokenizerProtocol",
    "create_http_server",
]
