"""Group Mini prefill assignments for one layer visit."""

import jax.numpy as jnp
from jax import lax


def grouped_experts(x, ids, num_experts, project, *, by_slot=False):
    """Return [T, K, H] in original slot order and x.dtype.

    Unweighted projections take T token rows. Checkpoint projections take
    fixed-width runs of flat slot indices, including repeats. Only the rows
    belonging to the current expert survive in the result.
    """
    t, k = ids.shape
    n, h = ids.size, x.shape[-1]
    if not n:
        return jnp.empty((t, k, h), x.dtype)

    experts, slots = lax.sort_key_val(ids.ravel(), jnp.arange(n), is_stable=True)
    counts = jnp.bincount(experts, length=num_experts)

    if by_slot:
        # Small's sorted-run schedule, with Mini's existing 128-row GEMM.
        # A page typically routes 64 slots per expert; a hot expert simply
        # continues on the next iteration. Even duplicate slots carry gamma.
        width = min(t, 128)
        offsets = jnp.arange(n)
        packed = jnp.pad(slots, (0, width))
        ends = jnp.cumsum(counts)
    else:
        # Stable order makes repeated (expert, token) pairs adjacent. Share
        # their unweighted projection so the group needs at most T rows.
        width = t
        tokens = slots // k
        pairs = experts.astype(tokens.dtype) * t + tokens
        offsets = jnp.cumsum(jnp.diff(pairs, prepend=-1) != 0) - 1
        source = (
            jnp.zeros(n + t, tokens.dtype).at[offsets].set(tokens, indices_are_sorted=True)
        )
        packed = x[source]
    inverse = jnp.empty_like(slots).at[slots].set(offsets, unique_indices=True)

    def visit(state):
        i, out = state
        expert, start = experts[i], offsets[i]
        rows = lax.dynamic_slice_in_dim(packed, start, width)
        result = project(expert, rows).astype(x.dtype)
        # Later groups overwrite unused tails; the last tail fits in scratch.
        out = lax.dynamic_update_slice_in_dim(out, result, start, axis=0)
        end = jnp.minimum(i + width, ends[expert]) if by_slot else i + counts[expert]
        return end, out

    init = (0, jnp.empty((n + width, h), x.dtype))
    _, out = lax.while_loop(lambda state: state[0] < n, visit, init)
    return out[inverse].reshape(t, k, h)
