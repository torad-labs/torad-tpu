"""$0 CPU tests for `tree_spec_bridge.py` (tree verification + PLD meta codec).

Covers:
  1. `verify_tree_leviathan_jax` greedy path: CHAIN_8 full accept, mid-tree miss,
     bonus token emission, and TOP2_BRANCHED_8 branch switching.
  2. Stochastic exactness: Monte Carlo (>= 8192 keys, V=8) TVD of the emitted
     distribution against the target distribution at step 0 and step 1, for both
     deterministic (one-hot) PLD drafts and soft draft distributions.
  3. Simulated 4-chip TP sharding via `jax.shard_map` (matches unsharded).
  4. `PLDPackedMetaCodecV3` pack/unpack round-trip, `min_order` gating,
     `topology_id` storage, and `splice_pld_into_dspark_jax` under `jax.jit`.
"""

from __future__ import annotations

import os

# Must run before jax initializes so the mesh tests see 4 CPU devices.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import numpy as np
import pytest

import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from models.inkling2_small.serving.prompt_lookup_drafter import PLDProposal, TreeVerifyTopologyV3
from models.inkling2_small.serving.tree_spec_bridge import (
    PLDPackedMetaCodecV3,
    verify_tree_leviathan_jax,
)

CHAIN_8 = TreeVerifyTopologyV3.CHAIN_8
TOP2 = TreeVerifyTopologyV3.TOP2_BRANCHED_8


def _one_hot_probs(tokens, vocab):
    p = np.full((len(tokens), vocab), 1e-6, dtype=np.float32)
    p[np.arange(len(tokens)), tokens] = 1.0
    return p / p.sum(axis=1, keepdims=True)


def _peaked_batch(tokens, vocab):
    out = np.zeros((len(tokens), vocab), dtype=np.float32)
    for i, t in enumerate(tokens):
        out[i, t] = 1.0
    return out


def _run(target, draft, tree_tokens, parent, greedy, key=0):
    return verify_tree_leviathan_jax(
        jnp.asarray(target, dtype=jnp.float32),
        jnp.asarray(draft, dtype=jnp.float32),
        jnp.asarray(np.tile(tree_tokens, (target.shape[0], 1)), dtype=jnp.int32),
        jnp.asarray(greedy, dtype=jnp.bool_),
        jax.random.PRNGKey(key),
        tuple(parent),
    )


# ---------------------------------------------------------------------------
# 1. Greedy path selection
# ---------------------------------------------------------------------------

def test_chain8_greedy_full_accept():
    vocab = 512
    g = [11, 22, 33, 44, 55, 66, 77, 88]  # greedy token at each tree node
    target = np.zeros((1, 8, vocab), dtype=np.float32)
    for i, t in enumerate(g):
        target[0, i, t] = 1.0
    draft = np.zeros((1, 8, vocab), dtype=np.float32)
    for i, t in enumerate([0] + g[:7]):
        draft[0, i, t] = 1.0  # draft rows: row 0 unused; nodes 1..7 propose g
    tree_tokens = [999] + g[:7]
    emitted, accepted, n_accepted = _run(target, draft, tree_tokens, CHAIN_8, [True])
    assert n_accepted.tolist() == [7]
    assert accepted.tolist() == [[0, 1, 2, 3, 4, 5, 6, 7]]
    # 7 draft tokens + bonus = target argmax at final node
    assert emitted.tolist() == [list(g[:7]) + [g[7]]]


def test_chain8_greedy_mid_miss():
    vocab = 512
    g = [11, 22, 33, 44, 55, 66, 77, 88]
    target = np.zeros((1, 8, vocab), dtype=np.float32)
    for i, t in enumerate(g):
        target[0, i, t] = 1.0
    draft = np.zeros((1, 8, vocab), dtype=np.float32)
    for i, t in enumerate([0] + g[:7]):
        draft[0, i, t] = 1.0
    # corrupt node 3's draft token so greedy misses at depth 3
    tree_tokens = [999, 11, 22, 9999, 44, 55, 66, 77]
    emitted, accepted, n_accepted = _run(target, draft, tree_tokens, CHAIN_8, [True])
    assert n_accepted.tolist() == [2]
    assert emitted[0, :3].tolist() == [11, 22, 33]  # 2 accepted + bonus g at node 2 (33)
    assert emitted[0, 3:].tolist() == [-1, -1, -1, -1, -1]
    assert accepted.tolist()[0][:3] == [0, 1, 2]


def test_top2_branched8_greedy_branch_switch():
    """Root argmax = branch token (node 5), so greedy path skips the primary chain."""
    vocab = 512
    branch = [155, 266, 377]
    primary = [111, 222, 333, 444]
    target = np.zeros((1, 8, vocab), dtype=np.float32)
    target[0, 0] = np.eye(vocab, dtype=np.float32)[branch[0]]
    target[0, 5] = np.eye(vocab, dtype=np.float32)[branch[1]]
    target[0, 6] = np.eye(vocab, dtype=np.float32)[branch[2]]
    target[0, 7] = np.eye(vocab, dtype=np.float32)[123]  # bonus
    target[0, 1] = np.eye(vocab, dtype=np.float32)[primary[1]]
    target[0, 2] = np.eye(vocab, dtype=np.float32)[primary[2]]
    target[0, 3] = np.eye(vocab, dtype=np.float32)[primary[3]]
    target[0, 4] = np.eye(vocab, dtype=np.float32)[500]
    # tree tokens: node0 anchor, primary 1-4, branch 5-7
    tree_tokens = [0, primary[0], primary[1], primary[2], primary[3], branch[0], branch[1], branch[2]]
    draft = np.zeros((1, 8, vocab), dtype=np.float32)
    for d, t in enumerate(tree_tokens):
        draft[0, d, t] = 1.0
    emitted, accepted, n_accepted = _run(target, draft, tree_tokens, TOP2, [True])
    assert accepted[0].tolist()[:4] == [0, 5, 6, 7]
    assert n_accepted.tolist() == [3]
    assert emitted[0].tolist() == [branch[0], branch[1], branch[2], 123, -1, -1, -1, -1]


def test_greedy_is_deterministic():
    rng = np.random.default_rng(7)
    logits = rng.normal(size=(1, 8, 64)).astype(np.float32)
    e = np.exp(logits - logits.max(-1, keepdims=True))
    target = e / e.sum(-1, keepdims=True)
    draft = np.zeros_like(target)
    draft[:, :, 5] = 1.0
    t1 = [0, 5, 5, 5, 5, 5, 5, 5]
    e1, a1, n1 = _run(target, draft, t1, TOP2, [True], key=123)
    e2, a2, n2 = _run(target, draft, t1, TOP2, [True], key=123)
    np.testing.assert_array_equal(e1, e2)
    np.testing.assert_array_equal(a1, a2)
    np.testing.assert_array_equal(n1, n2)


# ---------------------------------------------------------------------------
# 2. Stochastic exact distribution (Monte Carlo)
# ---------------------------------------------------------------------------

def _tvd(p, q):
    return 0.5 * float(np.abs(p - q).sum())


def _mc_step_tvd(draft_kind, topology, seed=1234):
    vocab = 8
    n = 8192
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, 1.0, size=(1, 1, vocab)).astype(np.float32)
    e = np.exp(logits - logits.max(-1, keepdims=True))
    target = np.repeat(np.repeat(e / e.sum(-1, keepdims=True), 8, axis=1), n, axis=0)
    draft_logits = rng.normal(0, 1.0, size=(1, 8, vocab)).astype(np.float32)
    de = np.exp(draft_logits - draft_logits.max(-1, keepdims=True))
    soft = np.repeat(de / de.sum(-1, keepdims=True), n, axis=0)
    # Tree tokens are sampled from the draft distribution per row; the
    # speculative-sampling exactness theorem averages over draft randomness.
    if draft_kind == "one_hot":
        dp = np.zeros((n, 8, vocab), dtype=np.float32)
        tree = rng.integers(0, vocab, size=(n, 8))
        rows = np.arange(n)
        for i in range(8):
            dp[rows, i, tree[:, i]] = 1.0
    else:
        dp = soft
        flat = dp.reshape(n * 8, vocab)
        tree = np.stack([rng.choice(vocab, p=flat[i]) for i in range(n * 8)]).reshape(n, 8)
    out = jax.jit(verify_tree_leviathan_jax, static_argnames=["parent_indices"])(
        jnp.asarray(target), jnp.asarray(dp),
        jnp.asarray(tree, dtype=jnp.int32),
        jnp.zeros(n, dtype=bool),
        jax.random.PRNGKey(seed + 1),
        tuple(topology),
    )
    emitted = np.asarray(out[0])
    p = target[0, 0]
    hist0 = np.bincount(emitted[:, 0], minlength=vocab)[:vocab] / n
    tvd0 = _tvd(hist0, p)
    mask = emitted[:, 1] >= 0
    hist1 = np.bincount(emitted[mask, 1], minlength=vocab)[:vocab] / mask.sum()
    tvd1 = _tvd(hist1, p)  # same target dist at every position
    return tvd0, tvd1


def test_stochastic_one_hot_draft_distribution():
    tvd0, tvd1 = _mc_step_tvd("one_hot", TOP2)
    assert tvd0 < 0.03, f"step-0 TVD {tvd0}"
    assert tvd1 < 0.03, f"step-1 TVD {tvd1}"


def test_stochastic_soft_draft_distribution():
    tvd0, tvd1 = _mc_step_tvd("soft", TOP2)
    assert tvd0 < 0.03, f"step-0 TVD {tvd0}"
    assert tvd1 < 0.03, f"step-1 TVD {tvd1}"


def test_emitted_shapes_dtypes_and_padding():
    vocab = 16
    target = np.ones((2, 8, vocab), dtype=np.float32) / vocab
    draft = np.ones((2, 8, vocab), dtype=np.float32) / vocab
    out = verify_tree_leviathan_jax(
        jnp.asarray(target),
        jnp.asarray(draft),
        jnp.zeros((2, 8), dtype=jnp.int32),
        jnp.array([False, True]),
        jax.random.PRNGKey(0),
        CHAIN_8,
    )
    emitted, accepted, n_acc = out
    assert emitted.shape == (2, 8) and emitted.dtype == jnp.int32
    assert accepted.shape == (2, 8) and accepted.dtype == jnp.int32
    assert n_acc.shape == (2,) and n_acc.dtype == jnp.int32
    for b in range(2):
        n = int(n_acc[b])
        assert accepted[b, 0] == 0
        assert (accepted[b, 1 : n + 1] >= 0).all()
        assert (accepted[b, n + 1 :] == -1).all()
        assert (emitted[b, n + 1 :] == -1).all()
        assert (emitted[b, : n + 1] >= 0).all()


# ---------------------------------------------------------------------------
# 3. Simulated 4-chip TP sharding
# ---------------------------------------------------------------------------

def _mesh4():
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires 4 JAX devices")
    return Mesh(np.array(devs[:4]), ("tp",))


def test_shard_map_matches_unsharded():
    mesh = _mesh4()
    rng = np.random.default_rng(7)
    B, Q, V = 2, 8, 32
    V_LOC = V // 4
    target = rng.dirichlet(np.ones(V), size=(B, Q)).astype(np.float32)
    draft = rng.dirichlet(np.ones(V), size=(B, Q)).astype(np.float32)
    tokens = rng.integers(0, V, size=(B, Q)).astype(np.int32)
    greedy = np.zeros(B, dtype=bool)
    greedy[0] = True

    ref = verify_tree_leviathan_jax(
        target, draft, tokens, jnp.asarray(greedy), jax.random.PRNGKey(42), TOP2
    )

    tgt_shard = P(None, None, "tp")
    spec_in = (P(None, None, "tp"), P(None, None, "tp"), P(), P(), P())
    spec_out = (P(), P(), P())

    @jax.jit
    def run_sharded(t, d, tok, gr, key):
        return jax.shard_map(
            lambda ts, ds, tk, g, k: verify_tree_leviathan_jax(
                ts, ds, tk, g, k, TOP2, axis_name="tp", rank=lax.axis_index("tp")
            ),
            mesh=mesh,
            in_specs=spec_in,
            out_specs=spec_out,
            check_vma=False,
        )(t, d, tok, gr, key)

    t_s = jax.device_put(jnp.asarray(target), NamedSharding(mesh, P(None, None, "tp")))
    d_s = jax.device_put(jnp.asarray(draft), NamedSharding(mesh, P(None, None, "tp")))
    tok_s = jax.device_put(jnp.asarray(tokens), NamedSharding(mesh, P()))
    gr_s = jax.device_put(jnp.asarray(greedy), NamedSharding(mesh, P()))
    key = jax.device_put(jax.random.PRNGKey(42), NamedSharding(mesh, P()))
    out = run_sharded(t_s, d_s, tok_s, gr_s, key)
    for a, b in zip(ref, out):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


# ---------------------------------------------------------------------------
# 4. PLDPackedMetaCodecV3
# ---------------------------------------------------------------------------

def test_pack_unpack_roundtrip():
    proposals = [
        PLDProposal(tokens=(11, 22, 33, 44, 55, 66, 77), matched_order=4, valid_len=7),
        PLDProposal(tokens=(99,) + (0,) * 6, matched_order=3, valid_len=1),
        None,
        PLDProposal(tokens=(1, 2, 3, 4, 5, 6, 7), matched_order=2, valid_len=5),  # gated out
    ]
    packed = PLDPackedMetaCodecV3.pack_pld_meta_np(
        proposals, min_ngram_order=3, topology_ids=[1, 0, 0, 1]
    )
    assert packed.dtype == np.int32 and packed.shape == (4, 9)
    assert packed[0, :7].tolist() == [11, 22, 33, 44, 55, 66, 77]
    assert packed[0, 7] == 7 and packed[0, 8] == 1
    assert packed[1, :7].tolist() == [99, 0, 0, 0, 0, 0, 0] and packed[1, 7] == 1
    assert packed[2].sum() == 0
    assert packed[3].sum() == 1  # only topology_id survives the min_order gate
    out = PLDPackedMetaCodecV3.unpack_pld_meta_jax(jnp.asarray(packed))
    np.testing.assert_array_equal(np.asarray(out["pld_tokens"]), packed[:, :7])
    np.testing.assert_array_equal(np.asarray(out["valid_len"]), packed[:, 7])
    np.testing.assert_array_equal(np.asarray(out["topology_id"]), packed[:, 8])


def test_pack_b_pad_and_per_row_min_order():
    proposals = [PLDProposal(tokens=(5, 6, 7), matched_order=3, valid_len=3)]
    packed = PLDPackedMetaCodecV3.pack_pld_meta_np(
        proposals, min_ngram_order=[4], b_pad=4
    )
    assert packed.shape == (4, 9)
    assert packed[0, 7] == 0  # gated: order 3 < 4
    assert packed[1:].sum() == 0


def test_splice_under_jit():
    V_loc = 8
    B, K = 2, 7
    dspark_drafts = np.full((B, K), 7, dtype=np.int32)
    dspark_q = np.full((B, K), 0.25, dtype=np.float32)
    dspark_probs = np.full((B, K, V_loc), 1.0 / V_loc, dtype=np.float32)
    # batch row 0: shard 0 owns tokens 0..7; row 1: PLD token 12 (shard 1)
    proposals = [
        PLDProposal(tokens=(3, 4, 5, 6, 7, 0, 0), matched_order=5, valid_len=3),
        PLDProposal(tokens=(12, 1, 0, 0, 0, 0, 0), matched_order=5, valid_len=2),
    ]
    packed = PLDPackedMetaCodecV3.pack_pld_meta_np(proposals, min_ngram_order=3)

    # rank=0 shard
    f = jax.jit(
        lambda a, b, c, p: PLDPackedMetaCodecV3.splice_pld_into_dspark_jax(
            a, b, c, p, rank=0, v_loc=V_loc
        )
    )
    drafts, q, probs = f(
        jnp.asarray(dspark_drafts), jnp.asarray(dspark_q), jnp.asarray(dspark_probs), jnp.asarray(packed)
    )
    drafts, q, probs = np.asarray(drafts), np.asarray(q), np.asarray(probs)
    assert drafts[0, :3].tolist() == [3, 4, 5]
    assert q[0, :3].tolist() == [1.0, 1.0, 1.0]
    assert drafts[0, 3:].tolist() == [7] * 4  # beyond valid_len -> kept
    assert np.allclose(q[0, 3:], 0.25)
    assert probs[0, 0, 3] == pytest.approx(1.0)
    # row 1: token 12 lives on shard 1 -> all-zero one-hot on shard 0
    assert drafts[1, 0] == 12
    assert probs[1, 0].sum() == pytest.approx(0.0)
    assert probs[1, 1, 1] == pytest.approx(1.0)
    # rank=1 shard
    f1 = jax.jit(
        lambda a, b, c, p: PLDPackedMetaCodecV3.splice_pld_into_dspark_jax(
            a, b, c, p, rank=1, v_loc=V_loc
        )
    )
    drafts1, q1, probs1 = f1(
        jnp.asarray(dspark_drafts), jnp.asarray(dspark_q), jnp.asarray(dspark_probs), jnp.asarray(packed)
    )
    probs1 = np.asarray(probs1)
    assert probs1[1, 0].sum() == pytest.approx(1.0)
    assert probs1[1, 0, 4] == pytest.approx(1.0)  # 12 % 8 == 4 on shard 1
    assert probs1[0, 0].sum() == pytest.approx(0.0)  # token 3 lives on shard 0
