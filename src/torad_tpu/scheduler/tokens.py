# cython: annotation_typing=False
"""Tokenizer identity cache, incremental decoding and stop-string holdback."""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Sequence
from dataclasses import dataclass, field
import threading
from typing import AbstractSet, Any, Iterable, Optional, Tuple
import weakref
from torad_tpu.models.inkling2_small.chat import (
    CONTENT_TEXT,
    CONTENT_THINKING,
    CONTENT_TOOL_JSON,
    ENDOFTEXT,
    END_MESSAGE,
    END_SAMPLING,
    MSG_MODEL,
)


STOP_TOKEN_STRINGS: Tuple[str, ...] = (END_SAMPLING, ENDOFTEXT, "<|eos|>", "</s>")


_STOP_ID_CACHE_LOCK = threading.Lock()


_STOP_ID_WEAK_CACHE: dict[
    int, Tuple[weakref.ReferenceType[Any], Tuple[frozenset[int], Optional[int], Optional[int]]]
] = {}


_STOP_ID_STRONG_CACHE: "OrderedDict[int, Tuple[Any, Tuple[frozenset[int], Optional[int], Optional[int]]]]" = (
    OrderedDict()
)


_MAX_STRONG_TOKENIZER_CACHE = 16


def _compute_special_token_bundle(
    tokenizer: Any,
) -> Tuple[frozenset[int], Optional[int], Optional[int], frozenset[int]]:
    vocab = tokenizer.get_vocab() if callable(getattr(tokenizer, "get_vocab", None)) else {}
    if not isinstance(vocab, dict):
        vocab = {}
    def _pick(marker: str) -> Optional[int]:
        val = vocab.get(marker)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            return int(val)
        t2i = getattr(tokenizer, "token_to_id", None)
        if callable(t2i):
            try:
                tid_m = t2i(marker)
                if isinstance(tid_m, int) and not isinstance(tid_m, bool) and tid_m >= 0:
                    return int(tid_m)
            except Exception:
                pass
        return None

    ids: set[int] = set()
    for tok_str in STOP_TOKEN_STRINGS:
        tid = _pick(tok_str)
        if tid is not None:
            ids.add(int(tid))

    ctrl_ids: set[int] = set(ids)
    for m_str in (MSG_MODEL, CONTENT_THINKING, CONTENT_TEXT, CONTENT_TOOL_JSON, END_MESSAGE):
        m_tid = _pick(m_str)
        if m_tid is not None:
            ctrl_ids.add(m_tid)
    return frozenset(ids), _pick(CONTENT_THINKING), _pick(END_MESSAGE), frozenset(ctrl_ids)


def resolve_tokenizer_special_ids(
    tokenizer: Any,
) -> Tuple[frozenset[int], Optional[int], Optional[int], frozenset[int]]:
    """Return cached `(stop_ids, thinking_tid, end_msg_tid, control_ids)`, calling `get_vocab()` at most once."""
    tok_key = id(tokenizer)
    with _STOP_ID_CACHE_LOCK:
        weak_hit = _STOP_ID_WEAK_CACHE.get(tok_key)
        if weak_hit is not None and weak_hit[0]() is tokenizer:
            return weak_hit[1]
        strong_hit = _STOP_ID_STRONG_CACHE.get(tok_key)
        if strong_hit is not None and strong_hit[0] is tokenizer:
            _STOP_ID_STRONG_CACHE.move_to_end(tok_key, last=True)
            return strong_hit[1]

    bundle = _compute_special_token_bundle(tokenizer)

    with _STOP_ID_CACHE_LOCK:
        weak_hit = _STOP_ID_WEAK_CACHE.get(tok_key)
        if weak_hit is not None and weak_hit[0]() is tokenizer:
            return weak_hit[1]
        strong_hit = _STOP_ID_STRONG_CACHE.get(tok_key)
        if strong_hit is not None and strong_hit[0] is tokenizer:
            _STOP_ID_STRONG_CACHE.move_to_end(tok_key, last=True)
            return strong_hit[1]

        try:
            def _evict_dead(_ref: Any, key: int = tok_key) -> None:
                with _STOP_ID_CACHE_LOCK:
                    cur = _STOP_ID_WEAK_CACHE.get(key)
                    if cur is not None and cur[0] is _ref:
                        _STOP_ID_WEAK_CACHE.pop(key, None)

            wref = weakref.ref(tokenizer, _evict_dead)
            _STOP_ID_WEAK_CACHE[tok_key] = (wref, bundle)
        except TypeError:
            _STOP_ID_STRONG_CACHE[tok_key] = (tokenizer, bundle)
            while len(_STOP_ID_STRONG_CACHE) > _MAX_STRONG_TOKENIZER_CACHE:
                _STOP_ID_STRONG_CACHE.popitem(last=False)

    return bundle


def resolve_stop_token_ids(tokenizer: Any) -> frozenset[int]:
    """Return cached `frozenset[int]` stop token IDs for `tokenizer`, calling `get_vocab()` at most once."""
    return resolve_tokenizer_special_ids(tokenizer)[0]


class IncrementalTokenizerDecoder:
    """O(1)-per-token streaming decoder with cached per-tokenizer `stop_ids` (zero per-request vocab copy).

    Decodes only a bounded trailing window (`<= 24` tokens) instead of re-decoding the full
    output history on every token, while preserving multi-byte UTF-8 sequences and leading
    BPE/SentencePiece whitespace identically to full-prefix `decode(all_ids)`.
    """

    _MAX_PREFIX_IDS = 16
    _KEEP_TAIL_IDS = 8
    _MAX_PENDING_UTF8 = 16

    def __init__(
        self,
        tokenizer: Any,
        stop_ids: Optional[Iterable[int]] = None,
    ) -> None:
        self._tok = tokenizer
        self._prefix_ids: list[int] = []
        self._prefix_text: str = ""
        self._pending_ids: list[int] = []
        if stop_ids is None:
            self.stop_ids: AbstractSet[int] = resolve_stop_token_ids(tokenizer)
        elif isinstance(stop_ids, (frozenset, set)):
            self.stop_ids = stop_ids
        else:
            self.stop_ids = frozenset(int(x) for x in stop_ids)

    def push(self, token_id: int) -> Tuple[str, bool]:
        tid = int(token_id)
        if tid in self.stop_ids:
            return "", True
        self._pending_ids.append(tid)
        combined = self._prefix_ids + self._pending_ids
        decoded = self._tok.decode(combined, skip_special_tokens=False)
        if decoded.endswith("\ufffd") and len(self._pending_ids) < self._MAX_PENDING_UTF8:
            return "", False

        if decoded.startswith(self._prefix_text):
            piece = decoded[len(self._prefix_text) :]
        else:
            # Rare fallback if tokenizer rewrites across the prefix boundary
            piece = self._tok.decode(self._pending_ids, skip_special_tokens=False)

        self._prefix_ids = combined
        self._prefix_text = decoded
        self._pending_ids.clear()

        if len(self._prefix_ids) > self._MAX_PREFIX_IDS:
            base_cut = len(self._prefix_ids) - self._KEEP_TAIL_IDS
            chosen_cut = base_cut
            chosen_txt = ""
            # Step forward up to 4 tokens if base_cut splits a multi-byte UTF-8 sequence
            for cand in range(base_cut, min(base_cut + 5, len(self._prefix_ids))):
                txt = self._tok.decode(self._prefix_ids[cand:], skip_special_tokens=False)
                if not txt.startswith("\ufffd"):
                    chosen_cut = cand
                    chosen_txt = txt
                    break
            else:
                chosen_txt = self._tok.decode(self._prefix_ids[base_cut:], skip_special_tokens=False)
            self._prefix_ids = self._prefix_ids[chosen_cut:]
            self._prefix_text = chosen_txt

        return piece, False

    def flush(self) -> str:
        if not self._pending_ids:
            return ""
        combined = self._prefix_ids + self._pending_ids
        decoded = self._tok.decode(combined, skip_special_tokens=False)
        piece = (
            decoded[len(self._prefix_text) :]
            if decoded.startswith(self._prefix_text)
            else self._tok.decode(self._pending_ids, skip_special_tokens=False)
        )
        self._prefix_ids = combined
        self._prefix_text = decoded
        self._pending_ids.clear()
        return piece


@dataclass(frozen=True)
class StopHoldbackResult:
    safe_to_emit: str
    stopped: bool
    matched_stop_sequence: str | None
    held_back_len: int


_EMPTY = StopHoldbackResult("", False, None, 0)


@dataclass
class _Prefix:
    depth: int
    edges: dict[str, int] = field(default_factory=dict)
    failure: int = 0
    output: str | None = None


def _advance(nodes: list[_Prefix], state: int, char: str) -> int:
    while True:
        target = nodes[state].edges.get(char)
        if target is not None:
            return target
        if not state:
            return 0
        state = nodes[state].failure


def _compile(stops: Sequence[str]) -> tuple[list[_Prefix], int]:
    """Build Aho–Corasick failure links for overlaps across arbitrary chunks."""
    nodes = [_Prefix(0)]
    longest = 0
    for stop in stops:
        if not isinstance(stop, str):
            raise TypeError("stop sequences must be strings")
        if not stop:
            continue
        longest = max(longest, len(stop))
        state = 0
        for char in stop:
            parent = nodes[state]
            target = parent.edges.get(char)
            if target is None:
                target = len(nodes)
                parent.edges[char] = target
                nodes.append(_Prefix(parent.depth + 1))
            state = target
        nodes[state].output = stop  # Duplicates land at the same node.

    queue = deque(nodes[0].edges.values())
    while queue:
        parent = nodes[queue.popleft()]
        for char, target in parent.edges.items():
            node = nodes[target]
            node.failure = _advance(nodes, parent.failure, char)
            # A terminal at this node is longer than any failure-link match.
            if node.output is None:
                node.output = nodes[node.failure].output
            queue.append(target)
    return nodes, longest


class StreamingStopSequenceHoldbackV3:
    """Filter decoded Unicode text one stream at a time.

    Each push chooses the earliest start among full matches already available,
    then the longest match at that start. A complete short stop is never held
    back for a longer one that might arrive in a later delta. A flush is terminal
    like EOS, but does not report a stop match.
    """

    def __init__(self, stop_sequences: Sequence[str] = ()) -> None:
        if isinstance(stop_sequences, str):
            stop_sequences = (stop_sequences,)
        self._nodes, self._max_stop_len = _compile(stop_sequences)
        self._state = 0
        # Retain chunks rather than repeatedly copying a growing partial match.
        self._held: deque[str] = deque()
        self._terminal: StopHoldbackResult | None = None

    def _take_prefix(self, size: int) -> str:
        if not size:
            return ""
        first = self._held.popleft()
        if len(first) >= size:
            if len(first) == size:
                return first
            self._held.appendleft(first[size:])
            return first[:size]

        parts = [first]
        remaining = size - len(first)
        while remaining:
            chunk = self._held.popleft()
            if len(chunk) > remaining:
                self._held.appendleft(chunk[remaining:])
                parts.append(chunk[:remaining])
                break
            parts.append(chunk)
            remaining -= len(chunk)
        return "".join(parts)

    def push(self, text_delta: str) -> StopHoldbackResult:
        if self._terminal is not None:
            return self._terminal
        if not isinstance(text_delta, str):
            raise TypeError("text_delta must be decoded text")
        if not self._max_stop_len:
            return StopHoldbackResult(text_delta, False, None, 0)

        nodes = self._nodes
        state = self._state
        prior = nodes[state].depth
        if not text_delta:
            return StopHoldbackResult("", False, None, prior)

        winner = None
        best_start = 0
        max_length = self._max_stop_len
        for end, char in enumerate(text_delta, start=prior + 1):
            state = _advance(nodes, state, char)
            candidate = nodes[state].output
            if candidate is not None:
                start = end - len(candidate)
                if winner is None or start < best_start or (start == best_start and len(candidate) > len(winner)):
                    winner, best_start = candidate, start
            if winner is not None and end - best_start >= max_length:
                # No unread character can finish a competing earlier match.
                break

        self._held.append(text_delta)
        if winner is not None:
            safe = self._take_prefix(best_start)
            self._held.clear()
            self._state = 0
            self._terminal = StopHoldbackResult("", True, winner, 0)
            return StopHoldbackResult(safe, True, winner, 0) if safe else self._terminal

        self._state = state
        hold = nodes[state].depth
        return StopHoldbackResult(self._take_prefix(prior + len(text_delta) - hold), False, None, hold)

    def flush_final(self) -> StopHoldbackResult:
        """Release a remaining false alarm at EOS; never emit a matched stop."""
        if self._terminal is not None:
            return self._terminal
        held = "".join(self._held)
        self._held.clear()
        self._state = 0
        self._terminal = _EMPTY
        return StopHoldbackResult(held, False, None, 0) if held else _EMPTY
