"""Tree-speculative verification bridge for Inkling 2 Small (pure JAX, shard_map-safe).

This module is the on-device half of speculative decoding: it verifies a small
`verify_q = 8` tree of draft tokens against the target model's per-node logits,
and it packs/splices PLD (prompt-lookup) n-gram drafts directly into the
DSpark draft block so no extra host->device RPC is needed.

Components
----------

1. **`verify_tree_leviathan_jax`** — exact SpecInfer (Miao et al., ASPLOS 2024)
   multi-child tree speculative verification, pure JAX, `jax.jit` /
   `jax.shard_map`-safe.

   * Greedy rows (`is_greedy[b] == True`) walk the tree deterministically:
     from the current node `u`, take the target's argmax token `g`; if a child
     of `u` carries token `g`, advance into it, otherwise emit `g` and stop.
   * Stochastic rows: at node `u`, `p_res` starts as the target distribution at
     `u`. Children are tested in ascending node order; child `c` is accepted
     with probability `min(1, p_res(d) / max(q(d), 1e-12))` where `d = token c`.
     On acceptance `d` is emitted and verification continues at `c`'s children
     with a fresh `p_res = target[c]`. On rejection `p_res <- normalize(max(0,
     p_res - draft[c]))` and the next sibling is tried. When the node has no
     accepting child left, the residual token is sampled (bonus token when no
     rejection occurred, i.e. `p_res` untouched) — the emitted distribution is
     exactly the target distribution (Leviathan et al., ICML 2023).

   Returns `(emitted_tokens, accepted_nodes, n_accepted_drafts)`:
   `emitted_tokens[b, :n+1]` are valid (padded with -1), and
   `accepted_nodes[b, :n+1]` are the accepted tree node indices starting with
   the anchor `0` — KV-cache commit slices the tree at exactly those positions.

   Vocabulary sharding: when `axis_name` is set, the local `(B, Q, V_loc)` shard
   is all-gathered along `axis_name` once up front, so verification is exact
   regardless of shard layout; `rank` is accepted for `shard_map` call sites
   and is otherwise unused.

2. **`PLDPackedMetaCodecV3`** — zero-RPC packing of PLD proposals into a single
   `int32 (b_pad, draft_k + 2)` tensor: columns `[:draft_k]` hold draft tokens,
   column `draft_k` the effective `valid_len` (after the `matched_order >=
   min_ngram_order` gate), column `draft_k + 1` the `topology_id`.
   `unpack_pld_meta_jax` slices it back out inside XLA; `splice_pld_into_dspark_jax`
   overwrites the first `valid_len[b]` rows of the DSpark draft with
   `(pld_token, q=1.0, one_hot_on_owning_tp_shard)` — all `jnp.where`s, no
   Python branching on tracers.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

try:  # jax is required at module scope; CPU wheels are fine for tests.
    import jax
    import jax.numpy as jnp
    from jax import lax
except Exception:  # pragma: no cover - import guard for host-side numpy-only users
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]
    lax = None  # type: ignore[assignment]

from torad_tpu.engine.speculation.lookup import PLDProposal

__all__ = [
    "verify_tree_leviathan_jax",
    "PLDPackedMetaCodecV3",
]

_EPS = 1e-12


def _full_vocab(x: "jax.Array", axis_name: str | None) -> "jax.Array":
    """All-gather the vocab axis: (B, ..., V_loc) -> (B, ..., V)."""
    if axis_name is None:
        return x
    gathered = lax.all_gather(x, axis_name, tiled=False)  # (shards, B, ..., V_loc)
    gathered = jnp.moveaxis(gathered, 0, -2)  # (B, ..., shards, V_loc)
    lead = gathered.shape[:-2]
    total = gathered.shape[-2] * gathered.shape[-1]
    return gathered.reshape(lead + (total,))


def _sample_categorical(probs: "jax.Array", key) -> "jax.Array":
    """Gumbel-argmax sampling; `probs` normalized rows, shape (B, V)."""
    u = jax.random.uniform(key, shape=probs.shape, minval=1e-30, maxval=1.0)
    g = -jnp.log(-jnp.log(u))
    return jnp.argmax(jnp.log(jnp.clip(probs, 1e-30, 1.0)) + g, axis=-1)


def verify_tree_leviathan_jax(
    target_probs_loc,
    draft_probs_loc,
    tree_tokens,
    is_greedy,
    rng_key,
    parent_indices: tuple[int, ...],
    axis_name: str | None = None,
    rank=0,
):
    """SpecInfer multi-child tree speculative verification (pure JAX).

    Args:
        target_probs_loc: `(B, Q, V_loc)` float32 target distributions. When
            `axis_name` is set, chip `rank` holds vocab slice
            `[rank * V_loc, (rank + 1) * V_loc)`.
        draft_probs_loc: `(B, Q, V_loc)` float32 draft distributions; row `i >= 1`
            is the draft for tree node `i`. Deterministic PLD nodes pass a
            one-hot row (acceptance degenerates to `p(d)`).
        tree_tokens: `(B, Q)` int32; `[:, 0]` is the anchor, `[:, i]` node `i`'s
            proposed token.
        is_greedy: `(B,)` bool.
        rng_key: JAX PRNG key (used only for stochastic rows).
        parent_indices: static tuple of length Q; `parent[0] == -1` for the anchor.
        axis_name: TP axis name when vocab is shard-mapped, else None.
        rank: this shard's rank (kept for call-site symmetry; shards see the full
            vocab after the initial all-gather).

    Returns:
        `(emitted_tokens, accepted_nodes, n_accepted_drafts)`:
        `(B, Q) i32`, `(B, Q) i32`, `(B,) i32`. Valid tokens occupy
        `[:, :n_accepted_drafts + 1]`; the rest is -1. `accepted_nodes[:, 0] == 0`.
    """
    parent_indices = tuple(int(p) for p in parent_indices)
    q = len(parent_indices)

    target = _full_vocab(target_probs_loc, axis_name).astype(jnp.float32)
    draft = _full_vocab(draft_probs_loc, axis_name).astype(jnp.float32)
    tgt = target / jnp.maximum(target.sum(axis=-1, keepdims=True), 1.0)
    dft = draft / jnp.maximum(draft.sum(axis=-1, keepdims=True), 1.0)

    tokens = tree_tokens.astype(jnp.int32)
    batch = tokens.shape[0]
    batch_idx = jnp.arange(batch)

    # Static child table: rows = parent, cols = child slot (-1 padded).
    children = []
    for i in range(q):
        children.append(tuple(j for j, p in enumerate(parent_indices) if p == i))
    max_children = max((len(c) for c in children), default=1)
    max_children = max(max_children, 1)
    child_table = jnp.array(
        [c + (-1,) * (max_children - len(c)) for c in children],
        dtype=jnp.int32,
    )

    node = jnp.zeros(batch, dtype=jnp.int32)
    p_res = tgt[batch_idx, node]  # (B, V) current residual distribution
    emitted = jnp.full((batch, q), -1, dtype=jnp.int32)
    accepted = jnp.full((batch, q), -1, dtype=jnp.int32)
    accepted = accepted.at[:, 0].set(0)
    n_accepted = jnp.zeros(batch, dtype=jnp.int32)
    done = jnp.zeros(batch, dtype=bool)

    for step in range(q):
        done_prev = done
        rows = child_table[node]  # (B, C) children of current node
        tgt_row = tgt[batch_idx, node]  # (B, V)
        gmax = jnp.argmax(tgt_row, axis=-1)  # greedy token at this node
        greedy_row = is_greedy

        acc_child = jnp.zeros(batch, dtype=jnp.int32)
        acc_d = jnp.zeros(batch, dtype=jnp.int32)
        acc_ok = jnp.zeros(batch, dtype=bool)

        for k in range(max_children):
            child = rows[:, k]
            valid = (child >= 0) & ~done_prev & ~acc_ok
            ct = jnp.clip(child, 0, q - 1)
            d = tokens[batch_idx, ct]  # (B,)
            dft_row = dft[batch_idx, ct]  # (B, V)

            # Residual update bookkeeping: rows that have not accepted at an
            # earlier slot subtract this draft and move on to the next sibling.
            p_d = jnp.take_along_axis(p_res, d[:, None], axis=1)[:, 0]
            q_d = jnp.take_along_axis(dft_row, d[:, None], axis=1)[:, 0]
            accept_prob = jnp.minimum(1.0, p_d / jnp.maximum(q_d, _EPS))
            uni = jax.random.uniform(
                jax.random.fold_in(rng_key, step * 1024 + k), (batch,)
            )
            stoch_accept = uni < accept_prob
            greedy_accept = d == gmax.astype(jnp.int32)
            accept = jnp.where(greedy_row, greedy_accept, stoch_accept) & valid
            newly = accept & ~acc_ok
            acc_child = jnp.where(newly, ct, acc_child)
            acc_d = jnp.where(newly, d, acc_d)
            acc_ok = acc_ok | newly
            # Rejection: subtract this child's draft distribution and renormalize.
            reject = valid & ~newly & ~acc_ok  # acc_ok already updated
            new_pres = p_res - dft_row
            new_pres = jnp.maximum(new_pres, 0.0)
            new_pres = new_pres / jnp.maximum(new_pres.sum(-1, keepdims=True), _EPS)
            p_res = jnp.where(reject[:, None], new_pres, p_res)

        # Commit this step's outcome.
        fresh_row = tgt[batch_idx, acc_child]  # rows with acc_ok advance to child
        final_tok = jnp.where(
            greedy_row,
            gmax,
            _sample_categorical(
                p_res, jax.random.fold_in(rng_key, step + 4096)
            ),
        )
        final_tok = final_tok.astype(jnp.int32)
        emitted = emitted.at[:, step].set(jnp.where(done_prev, -1, jnp.where(acc_ok, acc_d, final_tok)))
        accepted = accepted.at[batch_idx, 1 + n_accepted].set(jnp.where(acc_ok, acc_child, -1))
        n_accepted = n_accepted + acc_ok.astype(jnp.int32)
        node = jnp.where(acc_ok, acc_child, node)
        p_res = jnp.where(acc_ok[:, None], fresh_row, p_res)
        done = done_prev | ~acc_ok

    return emitted, accepted, n_accepted


class PLDPackedMetaCodecV3:
    """Pack/unpack PLD proposal metadata into one `int32 (b_pad, draft_k + 2)` tensor.

    Column layout: `[:draft_k]` draft tokens, `[draft_k]` effective `valid_len`,
    `[draft_k + 1]` topology id.
    """

    @staticmethod
    def pack_pld_meta_np(
        proposals: Sequence[PLDProposal | None],
        min_ngram_order: int | Sequence[int] = 3,
        topology_ids: Sequence[int] | None = None,
        draft_k: int = 7,
        b_pad: int | None = None,
    ) -> np.ndarray:
        """Pack PLD proposals into a TPU-friendly int32 matrix on the host.

        A proposal row keeps its tokens only when `matched_order >=
        min_ngram_order` (per-row gate) and `valid_len > 0`; otherwise it packs
        as all-zero with `valid_len = 0` so the device splice is a pure mask.
        """
        b = len(proposals)
        if b_pad is None:
            b_pad = b
        if b_pad < b:
            raise ValueError(f"b_pad {b_pad} < batch size {b}")

        if isinstance(min_ngram_order, int):
            orders = [int(min_ngram_order)] * b
        else:
            orders = [int(o) for o in min_ngram_order]
            if len(orders) != b:
                raise ValueError(f"min_ngram_order sequence has {len(orders)} entries for {b} proposals")

        if topology_ids is None:
            topos = [0] * b
        else:
            topos = [int(t) for t in topology_ids]
            if len(topos) != b:
                raise ValueError(f"topology_ids has {len(topos)} entries for {b} proposals")

        out = np.zeros((b_pad, draft_k + 2), dtype=np.int32)
        for i in range(b):
            p = proposals[i]
            valid = 0
            toks = [0] * draft_k
            if p is not None and p.matched_order >= orders[i] and p.valid_len > 0:
                valid = min(int(p.valid_len), draft_k)
                for j in range(valid):
                    toks[j] = int(p.tokens[j])
            out[i, :draft_k] = toks
            out[i, draft_k] = valid
            out[i, draft_k + 1] = topos[i]
        return out

    @staticmethod
    def unpack_pld_meta_jax(packed_pld_meta):
        """Slice a packed tensor back into its parts (pure XLA).

        Returns `{"pld_tokens": (B, K) int32, "valid_len": (B,) int32,
        "topology_id": (B,) int32}`.
        """
        draft_k = packed_pld_meta.shape[1] - 2
        return {
            "pld_tokens": packed_pld_meta[:, :draft_k],
            "valid_len": packed_pld_meta[:, draft_k],
            "topology_id": packed_pld_meta[:, draft_k + 1],
        }

    @staticmethod
    def splice_pld_into_dspark_jax(
        dspark_drafts,
        dspark_q,
        dspark_probs_loc,
        packed_pld_meta,
        *,
        rank=0,
        v_loc=None,
    ):
        """Splice packed PLD proposals into DSpark draft rows (XLA, no host branching).

        Positions `k < valid_len[b]` are overwritten with the PLD token,
        `q = 1.0` and a one-hot distribution on the owning TP shard; positions
        `>= valid_len[b]` keep DSpark's token, q and distribution.

        Args:
            dspark_drafts: `(B, K)` token ids (any int dtype).
            dspark_q: `(B, K)` float draft probabilities.
            dspark_probs_loc: `(B, K, V_loc)` float distribution of the draft,
                vocab-sharded across TP (shard `rank` owns
                `[rank * V_loc, (rank + 1) * V_loc)`).
            packed_pld_meta: `int32 (B, draft_k + 2)` from `pack_pld_meta_np`.
            rank: this shard's TP rank (int or traced scalar).
            v_loc: vocab size per shard; defaults to `dspark_probs_loc.shape[-1]`.
        """
        if v_loc is None:
            v_loc = dspark_probs_loc.shape[-1]

        unpacked = PLDPackedMetaCodecV3.unpack_pld_meta_jax(packed_pld_meta)
        pld_tokens = unpacked["pld_tokens"]
        valid_len = unpacked["valid_len"]
        k_max = dspark_drafts.shape[1]
        pld_tokens = pld_tokens[:, :k_max]

        k_idx = jnp.arange(k_max, dtype=jnp.int32)
        mask = k_idx[None, :] < valid_len[:, None]  # (B, K)

        merged_drafts = jnp.where(mask, pld_tokens, dspark_drafts.astype(jnp.int32))
        merged_q = jnp.where(mask, jnp.ones_like(dspark_q.astype(jnp.float32)), dspark_q)

        # One-hot PLD distribution on the owning shard.
        vocab_arange = jnp.arange(v_loc, dtype=jnp.int32)
        rank_arr = jnp.asarray(rank, dtype=jnp.int32)
        off = jnp.minimum(jnp.maximum(pld_tokens - rank_arr * v_loc, 0), v_loc - 1)
        owns = (pld_tokens >= rank_arr * v_loc) & (pld_tokens < (rank_arr + 1) * v_loc)
        one_hot = (vocab_arange[None, None, :] == off[:, :, None]).astype(dspark_probs_loc.dtype)
        one_hot = one_hot * owns[:, :, None].astype(dspark_probs_loc.dtype)
        merged_probs = jnp.where(mask[:, :, None], one_hot, dspark_probs_loc)

        return merged_drafts, merged_q, merged_probs
