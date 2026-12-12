"""Prompt-Lookup Drafting (PLD) + Tree-Speculative Verification helpers (v3).

Zero-weight speculative drafting for Inkling 2 Small + Tuned DSpark on TPU `v5p-8`.
Drafts are recalled from the prompt/recent output itself (n-gram lookup over the token
stream) instead of from a learned head, and are verified with *exact* Leviathan point-mass
sampling — a deterministic draft is a degenerate proposal with `q(x) = 1[x == d]`, so the
acceptance rule `min(1, p(d) / q(d)) = p(d)` preserves the target distribution exactly at
any temperature (Leviathan et al., ICML 2023, a.k.a. "exact speculative sampling").

Components:

1. **`PromptLookupIndexV3`** — incremental rolling n-gram hash index over the token stream:
   `ngram_sizes=(5, 4, 3, 2)`, bounded `max_positions_per_key=8` keeping the *most recent*
   occurrences (recent file reads/edits win). `build` rehashes the corpus in O(N) with
   vectorized uint64 rolling hashes + one sort (no per-token Python dict fills);
   `append_tokens` stays O(1) per token via a small pending buffer flushed into the sorted
   arrays. `propose_continuation` searches highest-to-lowest order and returns a
   `PLDProposal` with up to `draft_k` continuation tokens (padded to `draft_k`, see
   `valid_len`).
2. **`HybridDraftArbiterV3`** — blends PLD proposals with DSpark drafts:
   `blend_pld_and_dspark_batch` splices PLD tokens (with `q_draft = 1.0` point-mass) into the
   draft rows where the PLD proposal is trustworthy (`matched_order >= min_ngram_order` and
   `valid_len > 0`), keeping DSpark drafts + probabilities beyond `valid_len`, and tracks
   per-session EMA acceptance to adapt the minimum order (`3 -> 4` below 0.35 acceptance,
   back to `3` at `>= 0.5`).
   **`leviathan_point_mass_verify_numpy`** is a reference implementation of exact point-mass
   speculative verification in NumPy (acceptance `u < p(d)`, rejection samples from the
   residual `max(0, p - 1[x == d])`, bonus token after a fully accepted draft) — usable for
   host-side checks and unit tests.
3. **`TreeVerifyTopologyV3`** — the two predefined `verify_q = 8` tree topologies
   (`chain_8`, `top2_branched_8`) plus `build_tree_causal_mask` (node attends to itself and
   its ancestors), `tree_depth_offsets` (`q_positions = anchor_pos + depth_offsets`), and
   `select_accepted_tree_path_greedy` (longest accepted root-to-leaf path plus bonus token).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

_HASH_BASE = np.uint64(1000003)


# ---------------------------------------------------------------------------
# 1. Prompt-Lookup N-gram index
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PLDProposal:
    """Continuation proposed by the n-gram lookup for the current tail.

    - `tokens`: exactly `draft_k` token ids. Positions `>= valid_len` are zero padding;
      callers MUST consult `valid_len` and never consume the padding.
    - `matched_order`: the n-gram size that produced the proposal (0 == no match).
    - `valid_len`: how many leading tokens of `tokens` are real continuation tokens
      (0 when no match, or when the match sat at the very end of the buffer).
    """

    tokens: tuple[int, ...]
    matched_order: int
    valid_len: int


class _SortedHashIndex:
    """Sorted (keys, positions) arrays with O(log N) lookup and O(1) append.

    `keys` is sorted ascending by 64-bit rolling hash; `positions` stores the token
    positions per key (unordered within a group; the lookup sorts the small group slice
    and keeps the newest `max_positions`). New positions from `append` land in a small
    pending buffer and are merged in on lookup/flush.
    """

    def __init__(self, ngram: int, max_positions: int) -> None:
        self.n = ngram
        self.max_positions = max_positions
        self._keys = np.empty(0, dtype=np.uint64)
        self._pos = np.empty(0, dtype=np.int64)
        self._pend_keys: list[np.uint64] = []
        self._pend_pos: list[int] = []
        self._pending_threshold = 256

    def rebuild(
        self,
        tokens: list[int],
        arr: np.ndarray | None = None,
        neg_mask: np.ndarray | None = None,
    ) -> None:
        n = self.n
        m = len(tokens) - n + 1
        self._pend_keys = []
        self._pend_pos = []
        if m <= 0:
            self._keys = np.empty(0, dtype=np.uint64)
            self._pos = np.empty(0, dtype=np.int64)
            return
        if arr is None:
            raw_i64 = np.asarray(tokens, dtype=np.int64)
            neg_mask = raw_i64 < 0
            arr = np.where(neg_mask, np.int64(0), raw_i64 + np.int64(1)).astype(np.uint64)
        has_neg = neg_mask is not None and bool(neg_mask.any())
        # Vectorized rolling polynomial hash: h[i] = sum_j arr[i+j] * BASE^(n-1-j) (mod 2^64)
        h = np.zeros(m, dtype=np.uint64)
        valid_win = np.ones(m, dtype=bool) if has_neg else None
        for j in range(n):
            h += arr[j : j + m] * np.uint64(pow(int(_HASH_BASE), n - 1 - j, 1 << 64))
            if valid_win is not None and neg_mask is not None:
                valid_win &= ~neg_mask[j : j + m]
        if valid_win is not None:
            valid_idx = np.flatnonzero(valid_win)
            if valid_idx.size == 0:
                self._keys = np.empty(0, dtype=np.uint64)
                self._pos = np.empty(0, dtype=np.int64)
                return
            h_valid = h[valid_idx]
            order = np.argsort(h_valid, kind="heapsort")
            self._keys = h_valid[order]
            self._pos = valid_idx[order].astype(np.int64) + np.int64(n - 1)
            return
        order = np.argsort(h, kind="heapsort")
        self._keys = h[order]
        # Store window-end positions (matches `append_tokens`), not start positions.
        self._pos = order.astype(np.int64) + np.int64(n - 1)

    def add(self, key: int, pos: int) -> None:
        self._pend_keys.append(np.uint64(key))
        self._pend_pos.append(pos)
        if len(self._pend_keys) >= self._pending_threshold:
            self.flush()

    def flush(self) -> None:
        if not self._pend_keys:
            return
        new_keys = np.asarray(self._pend_keys, dtype=np.uint64)
        new_pos = np.asarray(self._pend_pos, dtype=np.int64)
        all_keys = np.concatenate([self._keys, new_keys])
        all_pos = np.concatenate([self._pos, new_pos])
        order = np.argsort(all_keys, kind="quicksort")
        self._keys = all_keys[order]
        self._pos = all_pos[order]
        self._pend_keys = []
        self._pend_pos = []

    def candidates(self, key: int) -> list[int]:
        """Return up to `max_positions` positions for `key`, most recent last."""
        out: list[int] = []
        keys = self._keys
        if keys.size:
            lo = int(np.searchsorted(keys, np.uint64(key), side="left"))
            hi = int(np.searchsorted(keys, np.uint64(key), side="right"))
            if lo < hi:
                positions = np.sort(self._pos[lo:hi])  # group slice is tiny
                out.extend(int(p) for p in positions[-self.max_positions :])
        if self._pend_keys:
            pending = [p for k, p in zip(self._pend_keys, self._pend_pos) if int(k) == key]
            out.extend(pending[-self.max_positions :])
            out.sort()
        return out[-self.max_positions :]


class PromptLookupIndexV3:
    """Incremental rolling n-gram index over a token stream.

    Positions are absolute token offsets in the indexed buffer. `append_tokens` extends the
    buffer during decode; `propose_continuation` never mutates the index and never proposes a
    position whose continuation is empty (i.e. it skips the buffer's own last window).
    """

    def __init__(
        self,
        ngram_sizes: Sequence[int] = (5, 4, 3, 2),
        max_positions_per_key: int = 8,
    ) -> None:
        if not ngram_sizes:
            raise ValueError("ngram_sizes must not be empty")
        self.ngram_sizes = tuple(sorted({int(n) for n in ngram_sizes}, reverse=True))
        self.max_positions_per_key = int(max_positions_per_key)
        if self.max_positions_per_key < 1:
            raise ValueError("max_positions_per_key must be >= 1")
        self._index = {n: _SortedHashIndex(n, self.max_positions_per_key) for n in self.ngram_sizes}
        self._tokens: list[int] = []

    @property
    def token_count(self) -> int:
        return len(self._tokens)

    def build(self, token_ids: Sequence[int]) -> None:
        self._tokens = [int(t) for t in token_ids]
        raw_i64 = np.asarray(self._tokens, dtype=np.int64)
        neg_mask = raw_i64 < 0
        arr = (
            np.where(neg_mask, np.int64(0), raw_i64 + np.int64(1)).astype(np.uint64)
            if bool(neg_mask.any())
            else (raw_i64.astype(np.uint64) + np.uint64(1))
        )
        for index in self._index.values():
            index.rebuild(self._tokens, arr, neg_mask=neg_mask)

    def append_tokens(self, new_tokens: Sequence[int]) -> None:
        toks = self._tokens
        for t in new_tokens:
            t = int(t)
            pos = len(toks)
            toks.append(t)
            if t < 0:
                continue
            for n in self.ngram_sizes:
                if pos >= n - 1:
                    if any(toks[k] < 0 for k in range(pos + 1 - n, pos + 1)):
                        continue
                    h = _hash_window(toks, n)
                    self._index[n].add(h, pos)

    def propose_continuation(
        self,
        tail_tokens: Sequence[int],
        *,
        draft_k: int = 7,
    ) -> PLDProposal:
        if draft_k < 1:
            raise ValueError("draft_k must be >= 1")
        buf = self._tokens
        buf_len = len(buf)
        for n in self.ngram_sizes:
            if len(tail_tokens) < n:
                continue
            window = tuple(int(t) for t in tail_tokens[-n:])
            if any(t < 0 for t in window):
                continue
            h = _hash_window(window, n)
            for pos in reversed(self._index[n].candidates(h)):
                # Position must have at least one continuation token available.
                if pos + 1 >= buf_len:
                    continue
                if tuple(buf[pos + 1 - n : pos + 1]) != window:
                    continue  # 64-bit hash collision
                raw_cont = buf[pos + 1 : pos + 1 + draft_k]
                continuation: list[int] = []
                for ct in raw_cont:
                    ci = int(ct)
                    if ci < 0:
                        break
                    continuation.append(ci)
                valid = len(continuation)
                if valid == 0:
                    continue
                padded = tuple(continuation) + (0,) * (draft_k - valid)
                return PLDProposal(padded, n, valid)
        return PLDProposal((0,) * draft_k, 0, 0)


def _hash_window(tokens, n: int) -> int:
    h = 0
    start = len(tokens) - n
    for i in range(start, len(tokens)):
        h = (h * 1000003 + (int(tokens[i]) + 1)) & 0xFFFFFFFFFFFFFFFF
    return h


# ---------------------------------------------------------------------------
# 2. Leviathan point-mass verification & DSpark/PLD blending
# ---------------------------------------------------------------------------
def leviathan_point_mass_verify_numpy(
    target_probs: np.ndarray,
    draft_tokens: np.ndarray,
    rng,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Leviathan point-mass verification (draft = deterministic).

    Args:
        target_probs: `(B, K + 1, V)` (or `(K + 1, V)` for a single sequence) target
            distributions; row `k < K` is the distribution the `k`-th draft token is
            verified against, row `K` is the bonus distribution after a full accept.
            Rows need not be normalized; they are renormalized internally.
        draft_tokens: `(B, K)` (or `(K,)`) draft token ids.
        rng: `np.random.Generator` (or int seed).

    Returns:
        `(emitted, n_accepted)` with `emitted` shape `(B, K + 1)` — positions after the
        final emitted token (rejection or bonus) are padded with -1 — and `n_accepted`
        the per-sequence accepted-draft counts in `[0, K]`.

    Acceptance is `u < p(d)` with `u ~ U(0, 1)` (since `q(d) = 1`); on rejection a token is
    drawn from the residual `max(0, p - 1[x == d])`, which makes the emitted distribution
    exactly the target distribution regardless of the (deterministic) draft.
    """
    p = np.asarray(target_probs, dtype=np.float64)
    single = p.ndim == 2
    if p.ndim == 2:
        p = p[None, :, :]
    if p.ndim != 3:
        raise ValueError(f"target_probs must be (B, K+1, V) or (K+1, V), got {p.shape}")
    p = p / np.maximum(p.sum(axis=-1, keepdims=True), 1e-30)

    draft = np.asarray(draft_tokens, dtype=np.int64)
    if draft.ndim == 1:
        draft = draft[None, :]
    b_size, k_plus_one, vocab = p.shape
    k = k_plus_one - 1
    if draft.shape != (b_size, k):
        raise ValueError(f"draft_tokens shape {draft.shape} != ({b_size}, {k})")

    if isinstance(rng, (int, np.integer)):
        rng = np.random.default_rng(int(rng))

    emitted = np.full((b_size, k + 1), -1, dtype=np.int64)
    n_accepted = np.zeros(b_size, dtype=np.int64)
    for b in range(b_size):
        accepted = 0
        finished = False
        for j in range(k):
            row = p[b, j]
            d = int(draft[b, j])
            if rng.random() < row[d]:
                emitted[b, j] = d
                accepted += 1
                continue
            residual = row.copy()
            residual[d] = 0.0
            total = float(residual.sum())
            if total <= 0.0:
                emitted[b, j] = d  # degenerate target; deterministic draft wins
            else:
                emitted[b, j] = int(rng.choice(vocab, p=residual / total))
            finished = True
            break
        if not finished:
            bonus = p[b, k]
            emitted[b, k] = int(rng.choice(vocab, p=bonus / bonus.sum()))
        n_accepted[b] = accepted
    if single:
        return emitted[0], int(n_accepted[0])
    return emitted, n_accepted


def blend_pld_and_dspark_batch(
    dspark_drafts: np.ndarray,
    dspark_q_draft: np.ndarray,
    pld_proposals: Sequence[PLDProposal],
    *,
    min_ngram_order: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Splice PLD proposals into DSpark draft rows.

    Rows whose proposal has `matched_order >= min_ngram_order` and `valid_len > 0` take the
    PLD tokens (with `q_draft = 1.0` point-mass) for positions `< valid_len`; deeper positions
    keep the DSpark draft token and its `q_draft`. Other rows fall back to DSpark entirely.

    Returns `(merged_drafts, merged_q_draft, use_pld_mask)` — new arrays; inputs are not mutated.
    """
    drafts = np.array(dspark_drafts, dtype=np.int64, copy=True)
    q = np.array(dspark_q_draft, dtype=np.float32, copy=True)
    if drafts.ndim != 2 or q.shape != drafts.shape:
        raise ValueError(
            f"dspark_drafts {drafts.shape} and dspark_q_draft {q.shape} must both be (B, K)"
        )
    batch, k_len = drafts.shape
    if len(pld_proposals) != batch:
        raise ValueError(f"expected {batch} proposals, got {len(pld_proposals)}")
    use_pld = np.zeros(batch, dtype=bool)
    for b, proposal in enumerate(pld_proposals):
        if proposal.matched_order >= min_ngram_order and proposal.valid_len > 0:
            use_pld[b] = True
            for j in range(min(proposal.valid_len, k_len)):
                drafts[b, j] = int(proposal.tokens[j])
                q[b, j] = np.float32(1.0)
    return drafts, q, use_pld


class HybridDraftArbiterV3:
    """Session-level EMA acceptance tracker for PLD proposals.

    Raises `effective_min_order` from the base order (3) to 4 when a session's EMA
    acceptance drops below `low_threshold` (0.35), and drops it back to 3 once the EMA
    recovers to >= `high_threshold` (0.5) — hysteresis prevents flapping near a single
    threshold. Sessions start neutral (0.5 acceptance, base order).
    """

    def __init__(
        self,
        *,
        ema_alpha: float = 0.1,
        low_threshold: float = 0.35,
        high_threshold: float = 0.5,
        base_order: int = 3,
        raised_order: int = 4,
        initial_acceptance: float = 0.5,
    ) -> None:
        self.ema_alpha = float(ema_alpha)
        self.low_threshold = float(low_threshold)
        self.high_threshold = float(high_threshold)
        self.base_order = int(base_order)
        self.raised_order = int(raised_order)
        self.initial_acceptance = float(initial_acceptance)
        self._ema: dict[str, float] = {}
        self._order: dict[str, int] = {}

    def session_acceptance(self, session_id: str) -> float:
        return self._ema.get(session_id, self.initial_acceptance)

    def effective_min_order(self, session_id: str) -> int:
        return self._order.get(session_id, self.base_order)

    def update_session_pld_outcome(
        self, session_id: str, accepted: float, proposed: float
    ) -> float:
        """Update EMA acceptance for a session; returns the new EMA."""
        if proposed <= 0:
            return self.session_acceptance(session_id)
        rate = float(accepted) / float(proposed)
        prev = self.session_acceptance(session_id)
        ema = (1.0 - self.ema_alpha) * prev + self.ema_alpha * rate
        self._ema[session_id] = ema
        order = self._order.get(session_id, self.base_order)
        if ema < self.low_threshold:
            order = self.raised_order
        elif ema >= self.high_threshold:
            order = self.base_order
        self._order[session_id] = order
        return ema

    def reset_session(self, session_id: str) -> None:
        self._ema.pop(session_id, None)
        self._order.pop(session_id, None)


# ---------------------------------------------------------------------------
# 3. Tree verification topologies (verify_q = 8)
# ---------------------------------------------------------------------------
class TreeVerifyTopologyV3:
    """Predefined `verify_q = 8` tree topologies and greedy tree verification."""

    #: anchor + 7 draft nodes, single chain.
    CHAIN_8: tuple[int, ...] = (-1, 0, 1, 2, 3, 4, 5, 6)
    #: depth-4 primary chain (0->1->2->3->4) + depth-3 secondary branch off the anchor
    #: (0->5->6->7) — hedges greedy target mismatch at the first draft position.
    TOP2_BRANCHED_8: tuple[int, ...] = (-1, 0, 1, 2, 3, 0, 5, 6)
    TOPOLOGIES: dict[str, tuple[int, ...]] = {
        "chain_8": CHAIN_8,
        "top2_branched_8": TOP2_BRANCHED_8,
    }

    @staticmethod
    def tree_depth_offsets(parent_indices: Sequence[int]) -> np.ndarray:
        """Depth of every node from the root (parents must precede children)."""
        parent = list(parent_indices)
        n = len(parent)
        if n and parent[0] != -1:
            raise ValueError("node 0 (root) must have parent -1")
        depth = np.zeros(n, dtype=np.int32)
        for i in range(1, n):
            p = parent[i]
            if p < 0:
                raise ValueError(f"node {i} has invalid parent {p}; only the root may use -1")
            if p >= i:
                raise ValueError(f"node {i} has parent {p} >= itself; parents must come first")
            depth[i] = depth[p] + 1
        return depth

    @staticmethod
    def build_tree_causal_mask(parent_indices: Sequence[int]) -> np.ndarray:
        """`(Q, Q)` bool mask; row i attends to node i and its ancestors only."""
        parent = list(parent_indices)
        n = len(parent)
        mask = np.zeros((n, n), dtype=bool)
        for i in range(n):
            j = i
            mask[i, i] = True
            j = parent[j]
            while j != -1:
                mask[i, j] = True
                j = parent[j]
        return mask

    @staticmethod
    def select_accepted_tree_path_greedy(
        tree_tokens: Sequence[int],
        target_greedy_next: Sequence[int],
        parent_indices: Sequence[int],
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Greedy verify a tree draft against the target's greedy next tokens.

        Semantics: `tree_tokens[i]` is the drafted token at node i; `target_greedy_next[i]`
        is the target model's greedy token *after* node i (node 0 is the anchor, so
        `target_greedy_next[0]` is the target's prediction at the first draft position).
        Acceptance rule: child `c` of `cur` is accepted iff
        `tree_tokens[c] == target_greedy_next[cur]` (children of `cur` share that context,
        so at most one child can match).

        Returns `(accepted_node_indices, emitted_tokens)` — the accepted path from the
        root (anchor, always accepted) to the deepest accepted node, plus the bonus token
        (`target_greedy_next` at the final accepted node). `emitted_tokens` is the draft
        tokens along the accepted path (excluding the anchor) followed by the bonus token.
        """
        tokens = list(tree_tokens)
        parent = list(parent_indices)
        greedy = list(target_greedy_next)
        n = len(tokens)
        if len(greedy) != n or len(parent) != n:
            raise ValueError("tree_tokens, target_greedy_next and parent_indices must have equal length")
        children: list[list[int]] = [[] for _ in range(n)]
        for i, p in enumerate(parent):
            if p >= 0:
                children[p].append(i)
        path = [0]
        cur = 0
        while True:
            nxt = int(greedy[cur])
            nxt_node = -1
            for c in children[cur]:
                if int(tokens[c]) == nxt:
                    nxt_node = c
                    break
            if nxt_node == -1:
                break
            path.append(nxt_node)
            cur = nxt_node
        emitted = [int(tokens[i]) for i in path[1:]] + [int(greedy[cur])]
        return tuple(path), tuple(emitted)


__all__ = [
    "HybridDraftArbiterV3",
    "PLDProposal",
    "PromptLookupIndexV3",
    "TreeVerifyTopologyV3",
    "blend_pld_and_dspark_batch",
    "leviathan_point_mass_verify_numpy",
]
