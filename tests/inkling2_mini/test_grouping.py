"""Check every slot against an independent projection and count visits on device."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from torad_tpu.models.inkling2_mini.grouping import grouped_experts


@jax.jit
def _run(x, ids, matrices):
    visits = jax.new_ref(jnp.zeros(matrices.shape[0], jnp.int32))

    def project(expert, rows):
        assert expert.ndim == 0 and rows.ndim == 2 and len(rows) <= len(x)
        visits[expert] += 1
        return rows @ matrices[expert]

    out = grouped_experts(x, ids, matrices.shape[0], project)
    return out, visits[...]


@pytest.mark.parametrize(
    "ids",
    [
        pytest.param([[7, 2], [3, 7], [2, 7]], id="ragged-with-empty-experts"),
        pytest.param([[5, 5, 2], [5, 2, 5], [5, 5, 5]], id="more-slots-than-tokens"),
        pytest.param(
            [np.roll([127, *range(i, i + 7)], i) for i in range(32)], id="hot-expert"
        ),
        pytest.param(
            np.arange(256).reshape(32, 8) * 37 % 128, id="all-experts-reordered"
        ),
        pytest.param([[7]], id="single-slot"),
        pytest.param(np.empty((0, 8), np.int32), id="empty-chunk"),
    ],
)
def test_projects_each_active_expert_once_and_preserves_slots(ids):
    ids = np.asarray(ids, np.int32)
    rng = np.random.default_rng(42)
    # Small integers keep the independent reference exactly representable in BF16.
    x = rng.integers(-4, 5, (len(ids), 8))
    matrices = rng.integers(-4, 5, (128, 8, 8))
    expected = np.einsum("ti,tkij->tkj", x, matrices[ids])

    out, visits = _run(
        jnp.asarray(x, jnp.bfloat16), ids, jnp.asarray(matrices, jnp.bfloat16)
    )
    assert out.dtype == jnp.bfloat16
    np.testing.assert_array_equal(out, expected)
    np.testing.assert_array_equal(visits, np.isin(np.arange(len(matrices)), ids))


@jax.jit
def _checkpoint_runs(ids):
    # Count actual projections and return their identities in original slot order.
    visits = jax.new_ref(jnp.zeros(128, jnp.int32))

    def project(expert, slots):
        assert slots.shape == (128,)
        visits[expert] += 1
        return jnp.stack((slots, jnp.full_like(slots, expert)), axis=-1)

    x = jnp.empty((len(ids), 2), jnp.int32)
    out = grouped_experts(x, ids, 128, project, by_slot=True)
    return out, visits[...]


@pytest.mark.parametrize("pattern", ["balanced", "uniform", "hot", "duplicates"])
def test_checkpoint_projection_work_per_page(pattern):
    # Operator routes, not a capture. Compare the same 8192 assignments under
    # both schedules, including a hot run longer than the original token tile.
    rng = np.random.default_rng(73)
    if pattern == "balanced":
        ids = np.arange(8192, dtype=np.int32).reshape(1024, 8) * 37 % 128
    elif pattern == "duplicates":
        ids = np.full((1024, 8), 39, np.int32)
    else:
        n = 125 if pattern == "hot" else 128
        ids = rng.random((1024, n)).argsort(axis=1)[:, :8].astype(np.int32)
        if pattern == "hot":
            ids[:, 0] = 127
            ids[:129, 1] = 126  # Spill one slot into a second group; 125 stays empty.

    wide, counts = _checkpoint_runs(ids)
    chunks = [_checkpoint_runs(tile) for tile in np.split(ids, 8)]
    old = np.sum([v for _, v in chunks], axis=0)
    expected = (np.bincount(ids.ravel(), minlength=128) + 127) // 128
    np.testing.assert_array_equal(counts, expected)
    np.testing.assert_array_equal(wide[..., 0], np.arange(ids.size).reshape(ids.shape))
    np.testing.assert_array_equal(wide[..., 1], ids)
    assert np.all(counts <= old)
    if pattern == "balanced":
        assert (old.sum(), counts.sum()) == (1024, 128)
    print(f"{pattern}: projection pairs {old.sum()} -> {counts.sum()}, "
          f"rows {128 * old.sum()} -> {128 * counts.sum()}")
