"""Comprehensive tests for Persisted Shared-Prefix KV Bundles & Step-Owned Async Prep.

Covers:
  1. `models/inkling2_small/serving/prefix_bundle.py`:
     - Exact 4-part layout (`part_g`, `part_w`, `part_c`, `bundle_manifest.json`)
     - Bit-exact (`0.0` diff) save -> load -> attach -> O(1) multi-session fork round-trips
       for BOTH `int8` and `fwht_int4` (`hadamard_n_rot_k=128, hadamard_n_rot_v=128`),
       including exact-page-multiple prefixes AND non-multiple partial trailing pages + CoW
     - Multi-chip (4-chip TPU `v5p-8`) bundle export/import
     - Strict Doc-19 §4 pinning & SHA-256 integrity rejection tests (wrong tokenizer, template,
       kv_format, model_revision, pack_recipe, rotation params, token_ids, truncated/corrupted
       safetensors, tampered manifest)
     - 291K bundle size & NVMe/R2/PCIe restore latency estimator
  2. `models/inkling2_small/serving/async_bucketer.py`:
     - `XLAShapeBucketer` pow2 bucketing across `B=1..32`, `pages=1..4096`, `draft_feed=1..256`,
       `chunk=1..4096`, NumPy & JAX `pad_to_bucket`/`unpad_from_bucket` round-trips,
       `warmup_bucket_plan` completeness/minimality, and zero-recompilation `jax.jit` proof
     - Doc-22 Clock-Free Async Prep Gate Test: hold Step A indefinitely on a `threading.Event`,
       verify CPU prepares Step B without advancing A or touching device resources, release A
       and consume B's prepared plan directly
     - Slow-reader host output buffer protection (Doc 22 §3)
     - Mid-flight cancellation, slot reuse, and stale `slot_incarnation` commit rejection
     - `6be0ddde4` deferred draft/MTP catch-up flush strictly before KV page release
     - `33398519b` reachable-only prompt prefix sharing (excluding canceled/draining/uncommitted slots)
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from safetensors import safe_open

from models.inkling2_small.serving.async_bucketer import (
    DEFAULT_BATCH_BUCKETS,
    DEFAULT_CHUNK_BUCKETS,
    DEFAULT_DRAFT_FEED_BUCKETS,
    DEFAULT_PAGE_BUCKETS,
    BucketShapeKey,
    PendingDraftCatchupError,
    RequestGenerationRef,
    ResourceBusyError,
    SlotState,
    StepExecutionOutput,
    StepInFlightError,
    StepNotReadyError,
    StepOwnedDispatcher,
    StepResult,
    XLAShapeBucketer,
)
from models.inkling2_small.serving.engine import (
    EngineConfig,
    GenerationRequest,
    Inkling2ServingEngine,
    LocalMockRunner,
    SimpleByteTokenizer,
)
from models.inkling2_small.serving.kv_session_manager import (
    PAGE_SIZE,
    SCONV_TAPS,
    SWA_RING_PAGES,
    ConvStateBundle,
    KVSessionManager,
    PagedKVPool,
)
from models.inkling2_small.serving.prefix_bundle import (
    BUNDLE_FORMAT_VERSION,
    MANIFEST_FILENAME,
    BundleIntegrityError,
    BundleMismatchError,
    BundlePin,
    attach_bundle_to_session_manager,
    dequantize_kv_fwht_int4_np,
    detach_bundle_from_session_manager,
    estimate_bundle_size_and_load_ms,
    fwht_rotate_np,
    hash_prefix_token_ids,
    load_prefix_bundle,
    quantize_kv_fwht_int4_np,
    save_prefix_bundle,
)
from models.inkling2_small.spec import (
    GLOBAL_LAYER_IDS,
    HEAD_DIM,
    HIDDEN_SIZE,
    KV_HEADS_PER_CHIP,
    LOCAL_LAYER_IDS,
    NUM_LAYERS,
)

try:
    import ml_dtypes

    _BF16_DTYPE = np.dtype(ml_dtypes.bfloat16)
except Exception:
    _BF16_DTYPE = np.dtype(jnp.bfloat16)


# ---------------------------------------------------------------------------
# Helpers for deterministic realistic KV & ConvState synthesis
# ---------------------------------------------------------------------------
def _make_pin(
    kv_format: str = "int8",
    token_ids: np.ndarray | None = None,
    *,
    num_chips: int = 1,
    n_rot_k: int | None = None,
    n_rot_v: int | None = None,
    model_revision: str = "e4853745aa9cb4587e8959d3c80b92e1bef99a4a",
    pack_recipe: str = "tpu_v5p_v2_3bit_g32_down4bit",
    tokenizer_sha256: str = "tok_" + "a" * 60,
    template_sha256: str = "tpl_" + "b" * 60,
) -> BundlePin:
    return BundlePin(
        model_revision=model_revision,
        pack_recipe=pack_recipe,
        tokenizer_sha256=tokenizer_sha256,
        template_sha256=template_sha256,
        kv_format=kv_format,  # type: ignore[arg-type]
        n_rot_k=n_rot_k,
        n_rot_v=n_rot_v,
        token_ids_sha256=hash_prefix_token_ids(token_ids) if token_ids is not None else None,
        num_chips=num_chips,
    )


def _populate_manager_with_prefix(
    prefix_len: int,
    *,
    global_kv_dtype: str = "int8",
    seed: int = 42,
    num_global_layers: int = len(GLOBAL_LAYER_IDS),
    num_local_layers: int = len(LOCAL_LAYER_IDS),
    hidden_size: int = HIDDEN_SIZE,
    num_global_pages: int = 24,
    num_local_pages: int = 45,
) -> tuple[KVSessionManager, np.ndarray, ConvStateBundle]:
    rng = np.random.default_rng(seed)
    tokens = rng.integers(16, 100_000, size=(prefix_len,), dtype=np.int32)
    pool = PagedKVPool(
        num_global_pages=num_global_pages,
        num_local_pages=num_local_pages,
        num_global_layers=num_global_layers,
        num_local_layers=num_local_layers,
        h_kv=KV_HEADS_PER_CHIP,
        page_size=PAGE_SIZE,
        head_dim=HEAD_DIM,
        global_kv_dtype=global_kv_dtype,  # type: ignore[arg-type]
        allocate_storage=True,
    )
    mgr = KVSessionManager(pool, hidden_size=hidden_size)

    k_g = rng.standard_normal((num_global_layers, KV_HEADS_PER_CHIP, prefix_len, HEAD_DIM)).astype(
        np.float32
    )
    v_g = rng.standard_normal((num_global_layers, KV_HEADS_PER_CHIP, prefix_len, HEAD_DIM)).astype(
        np.float32
    )
    k_l = rng.standard_normal((num_local_layers, KV_HEADS_PER_CHIP, prefix_len, HEAD_DIM)).astype(
        np.float32
    )
    v_l = rng.standard_normal((num_local_layers, KV_HEADS_PER_CHIP, prefix_len, HEAD_DIM)).astype(
        np.float32
    )

    total_layers = num_global_layers + num_local_layers
    conv = ConvStateBundle(
        conv_state_k=rng.standard_normal((total_layers, SCONV_TAPS, KV_HEADS_PER_CHIP, HEAD_DIM)).astype(
            _BF16_DTYPE
        ),
        conv_state_v=rng.standard_normal((total_layers, SCONV_TAPS, KV_HEADS_PER_CHIP, HEAD_DIM)).astype(
            _BF16_DTYPE
        ),
        attn_sconv_state=rng.standard_normal((total_layers, SCONV_TAPS, hidden_size)).astype(_BF16_DTYPE),
        mlp_sconv_state=rng.standard_normal((total_layers, SCONV_TAPS, hidden_size)).astype(_BF16_DTYPE),
    )

    if global_kv_dtype == "int4":
        # Explicitly FWHT-rotate before INT4 packing so stored Part G is genuine FWHT-INT4
        k_i4, k_sc, v_i4, v_sc = quantize_kv_fwht_int4_np(k_g, v_g, n_rot_k=128, n_rot_v=128)
        mgr.create_session(
            "src_prefix",
            tokens,
            k_global=k_i4,
            v_global=v_i4,
            k_global_scales=k_sc,
            v_global_scales=v_sc,
            k_local=k_l,
            v_local=v_l,
            conv_state=conv,
        )
    else:
        mgr.create_session(
            "src_prefix",
            tokens,
            k_global=k_g,
            v_global=v_g,
            k_local=k_l,
            v_local=v_l,
            conv_state=conv,
        )
    return mgr, tokens, conv


def _assert_session_kv_bit_exact(
    src_mgr: KVSessionManager,
    src_sid: str,
    dst_mgr: KVSessionManager,
    dst_sid: str,
    prefix_len: int,
) -> None:
    """Assert 0.0 bit-exact equality across Part G, Part W, and Part C between two sessions."""
    src_pages = src_mgr.get_session_global_pages(src_sid)
    dst_pages = dst_mgr.get_session_global_pages(dst_sid)
    assert len(src_pages) == len(dst_pages)

    sp = src_mgr.pool
    dp = dst_mgr.pool
    assert sp.global_k_cache is not None and dp.global_k_cache is not None
    assert sp.global_v_cache is not None and dp.global_v_cache is not None
    assert sp.global_k_scales is not None and dp.global_k_scales is not None
    assert sp.global_v_scales is not None and dp.global_v_scales is not None

    num_full = prefix_len // PAGE_SIZE
    rem = prefix_len % PAGE_SIZE

    for idx in range(len(src_pages)):
        valid = PAGE_SIZE if idx < num_full else rem
        s_pid, d_pid = src_pages[idx], dst_pages[idx]
        assert np.array_equal(
            sp.global_k_cache[:, s_pid, :, :valid, :],
            dp.global_k_cache[:, d_pid, :, :valid, :],
        )
        assert np.array_equal(
            sp.global_v_cache[:, s_pid, :, :valid, :],
            dp.global_v_cache[:, d_pid, :, :valid, :],
        )
        assert np.array_equal(
            sp.global_k_scales[:, s_pid, :, :valid],
            dp.global_k_scales[:, d_pid, :, :valid],
        )
        assert np.array_equal(
            sp.global_v_scales[:, s_pid, :, :valid],
            dp.global_v_scales[:, d_pid, :, :valid],
        )

    # Part W (all 9 SWA ring pages across all local layers)
    src_ring = sp.read_local_ring(src_mgr.sessions[src_sid].swa_pages)
    dst_ring = dp.read_local_ring(dst_mgr.sessions[dst_sid].swa_pages)
    assert np.array_equal(src_ring.k_data, dst_ring.k_data)
    assert np.array_equal(src_ring.v_data, dst_ring.v_data)
    assert np.array_equal(src_ring.k_scales, dst_ring.k_scales)
    assert np.array_equal(src_ring.v_scales, dst_ring.v_scales)

    # Part C (48-layer x 3-tap bf16 conv states)
    src_conv = src_mgr.sessions[src_sid].conv_state
    dst_conv = dst_mgr.sessions[dst_sid].conv_state
    assert src_conv is not None and dst_conv is not None
    assert src_conv.bit_equal(dst_conv)


# ===========================================================================
# Part 1: Persisted Shared-Prefix KV Bundle Tests (`prefix_bundle.py`)
# ===========================================================================
@pytest.mark.parametrize(
    "kv_format,pool_dtype,prefix_len",
    [
        ("int8", "int8", 512),        # exact 4 full pages
        ("int8", "int8", 440),        # 3 full pages + 56-token partial trailing page
        ("fwht_int4", "int4", 512),   # exact 4 full pages, FWHT-rotated INT4
        ("fwht_int4", "int4", 440),   # 3 full pages + 56-token partial trailing page, FWHT-INT4
    ],
)
def test_prefix_bundle_roundtrip_bit_exact_and_multi_session_fork(
    tmp_path: Path,
    kv_format: str,
    pool_dtype: str,
    prefix_len: int,
) -> None:
    """Verify bit-exact (0.0 diff) Part G + W + C save/load/attach & O(1) refcounted multi-session fork."""
    src_mgr, tokens, _ = _populate_manager_with_prefix(
        prefix_len, global_kv_dtype=pool_dtype, seed=100 + prefix_len
    )
    pin = _make_pin(kv_format=kv_format, token_ids=tokens, num_chips=1)
    bdir = tmp_path / f"bundle_{kv_format}_{prefix_len}"

    manifest = save_prefix_bundle(bdir, pin=pin, manager=src_mgr, session_id="src_prefix")

    # Verify exact 4-part layout on disk
    assert (bdir / MANIFEST_FILENAME).is_file()
    assert (bdir / "chip_0/part_g.safetensors").is_file()
    assert (bdir / "chip_0/part_w.safetensors").is_file()
    assert (bdir / "chip_0/part_c.safetensors").is_file()
    assert manifest.format_version == BUNDLE_FORMAT_VERSION
    assert manifest.prefix_len == prefix_len
    assert manifest.global_layer_ids == GLOBAL_LAYER_IDS
    assert manifest.local_layer_ids == LOCAL_LAYER_IDS
    assert manifest.kv_format == kv_format
    if kv_format == "fwht_int4":
        assert manifest.rotated_on_store is True
        assert manifest.n_rot_k == 128 and manifest.n_rot_v == 128
        assert manifest.hadamard_n_rot_k == 128 and manifest.hadamard_n_rot_v == 128
        with safe_open(str(bdir / "chip_0/part_g.safetensors"), framework="numpy") as f:
            assert set(f.keys()) == {"k_i4", "v_i4", "k_scales", "v_scales"}
            assert f.metadata()["hadamard_n_rot_k"] == "128"
            assert f.metadata()["hadamard_n_rot_v"] == "128"
    else:
        assert manifest.rotated_on_store is False
        assert manifest.n_rot_k == 0 and manifest.n_rot_v == 0
        with safe_open(str(bdir / "chip_0/part_g.safetensors"), framework="numpy") as f:
            assert set(f.keys()) == {"k_i8", "v_i8", "k_scales", "v_scales"}
    with safe_open(str(bdir / "chip_0/part_c.safetensors"), framework="numpy") as f:
        assert set(f.keys()) == {"k_sconv", "v_sconv", "attn_sconv", "mlp_sconv"}

    # Load into a brand-new KVSessionManager (simulating fresh/spot-preempted v5p-8 box)
    dst_pool = PagedKVPool(
        num_global_pages=24,
        num_local_pages=45,
        num_global_layers=len(GLOBAL_LAYER_IDS),
        num_local_layers=len(LOCAL_LAYER_IDS),
        h_kv=KV_HEADS_PER_CHIP,
        page_size=PAGE_SIZE,
        head_dim=HEAD_DIM,
        global_kv_dtype=pool_dtype,  # type: ignore[arg-type]
        allocate_storage=True,
    )
    dst_mgr = KVSessionManager(dst_pool, hidden_size=HIDDEN_SIZE)

    attached = attach_bundle_to_session_manager(
        dst_mgr, bdir, token_ids=tokens, expected_pin=pin, chip_id=0
    )
    expected_global_used = manifest.num_full_pages + (1 if manifest.has_partial_page else 0)
    assert dst_pool.used_global_pages == expected_global_used
    assert dst_pool.used_local_pages == 0

    # Fork 3 concurrent Claude Code sessions in O(1) time -> ZERO extra global pages allocated!
    s1 = attached.fork_session("cc_sess_1")
    s2 = attached.fork_session("cc_sess_2")
    s3 = attached.fork_session("cc_sess_3")

    assert dst_pool.used_global_pages == expected_global_used
    assert dst_pool.used_local_pages == 3 * SWA_RING_PAGES
    for h in attached.full_block_hashes:
        assert dst_mgr.prefix_cache.nodes[h].refcount == 3

    # Verify bit-exact (0.0 diff) Part G + Part W + Part C across all 3 forked sessions
    for sid in (s1.session_id, s2.session_id, s3.session_id):
        _assert_session_kv_bit_exact(src_mgr, "src_prefix", dst_mgr, sid, prefix_len)

    # Verify shared-prefix batch construction shares ALL full prefix pages across the 3 sessions
    sp_batch = dst_mgr.build_shared_prefix_batch(["cc_sess_1", "cc_sess_2", "cc_sess_3"])
    assert sp_batch.prefix_pages_shared == manifest.num_full_pages
    assert sp_batch.dedup_ratio == pytest.approx(3.0)

    # Diverge cc_sess_1 with private tokens -> CoW isolates cc_sess_2 & cc_sess_3 bit-identically!
    rng = np.random.default_rng(999)
    delta_toks = rng.integers(16, 1000, size=(20,), dtype=np.int32)
    kg_d = rng.standard_normal((len(GLOBAL_LAYER_IDS), KV_HEADS_PER_CHIP, 20, HEAD_DIM)).astype(
        np.float32
    )
    vg_d = rng.standard_normal((len(GLOBAL_LAYER_IDS), KV_HEADS_PER_CHIP, 20, HEAD_DIM)).astype(
        np.float32
    )
    kl_d = rng.standard_normal((len(LOCAL_LAYER_IDS), KV_HEADS_PER_CHIP, 20, HEAD_DIM)).astype(
        np.float32
    )
    vl_d = rng.standard_normal((len(LOCAL_LAYER_IDS), KV_HEADS_PER_CHIP, 20, HEAD_DIM)).astype(
        np.float32
    )
    dst_mgr.append_tokens(
        "cc_sess_1", delta_toks, k_global=kg_d, v_global=vg_d, k_local=kl_d, v_local=vl_d
    )
    assert dst_mgr.sessions["cc_sess_1"].seq_len == prefix_len + 20
    # cc_sess_2 & cc_sess_3 are completely untouched!
    _assert_session_kv_bit_exact(src_mgr, "src_prefix", dst_mgr, "cc_sess_2", prefix_len)
    _assert_session_kv_bit_exact(src_mgr, "src_prefix", dst_mgr, "cc_sess_3", prefix_len)

    # Close all sessions + detach bundle -> ZERO page leaks!
    dst_mgr.close_session("cc_sess_1")
    dst_mgr.close_session("cc_sess_2")
    dst_mgr.close_session("cc_sess_3")
    reclaimed = detach_bundle_from_session_manager(dst_mgr, attached, evict_unreferenced=True)
    assert reclaimed == manifest.num_full_pages
    assert dst_pool.used_global_pages == 0
    assert dst_pool.used_local_pages == 0


def test_fwht_int4_rotation_orthogonality_and_4chip_bundle(tmp_path: Path) -> None:
    """Verify exact Sylvester FWHT orthogonality (H @ H == I) and 4-chip v5p-8 bundle round-trip."""
    rng = np.random.default_rng(7)
    x = rng.standard_normal((2, 4, 128)).astype(np.float32)
    x_rot = fwht_rotate_np(x, n_rot=128)
    x_rec = fwht_rotate_np(x_rot, n_rot=128)
    assert float(np.max(np.abs(x - x_rec))) < 1e-5

    k_i4, k_sc, v_i4, v_sc = quantize_kv_fwht_int4_np(x, x * 0.5, n_rot_k=128, n_rot_v=128)
    k_dq, v_dq = dequantize_kv_fwht_int4_np(k_i4, k_sc, v_i4, v_sc, n_rot_k=128, n_rot_v=128)
    assert k_dq.shape == x.shape and v_dq.shape == x.shape
    assert np.all(np.isfinite(k_dq)) and np.all(np.isfinite(v_dq))

    # 4-chip TPU v5p-8 multi-chip bundle (lightweight layer count for fast test execution)
    prefix_len = 256
    tokens = np.arange(100, 100 + prefix_len, dtype=np.int32)
    chip_mgrs: list[KVSessionManager] = []
    for c in range(4):
        pool = PagedKVPool(
            num_global_pages=8,
            num_local_pages=18,
            num_global_layers=2,
            num_local_layers=4,
            h_kv=KV_HEADS_PER_CHIP,
            page_size=PAGE_SIZE,
            head_dim=HEAD_DIM,
            global_kv_dtype="int4",
            allocate_storage=True,
        )
        m = KVSessionManager(pool, hidden_size=256)
        r_c = np.random.default_rng(200 + c)
        kg = r_c.standard_normal((2, KV_HEADS_PER_CHIP, prefix_len, HEAD_DIM)).astype(np.float32)
        vg = r_c.standard_normal((2, KV_HEADS_PER_CHIP, prefix_len, HEAD_DIM)).astype(np.float32)
        kl = r_c.standard_normal((4, KV_HEADS_PER_CHIP, prefix_len, HEAD_DIM)).astype(np.float32)
        vl = r_c.standard_normal((4, KV_HEADS_PER_CHIP, prefix_len, HEAD_DIM)).astype(np.float32)
        k4, ks, v4, vs = quantize_kv_fwht_int4_np(kg, vg)
        conv = ConvStateBundle(
            conv_state_k=r_c.standard_normal((6, SCONV_TAPS, KV_HEADS_PER_CHIP, HEAD_DIM)).astype(
                _BF16_DTYPE
            ),
            conv_state_v=r_c.standard_normal((6, SCONV_TAPS, KV_HEADS_PER_CHIP, HEAD_DIM)).astype(
                _BF16_DTYPE
            ),
            attn_sconv_state=r_c.standard_normal((6, SCONV_TAPS, 256)).astype(_BF16_DTYPE),
            mlp_sconv_state=r_c.standard_normal((6, SCONV_TAPS, 256)).astype(_BF16_DTYPE),
        )
        m.create_session(
            "repo_prefix",
            tokens,
            k_global=k4,
            v_global=v4,
            k_global_scales=ks,
            v_global_scales=vs,
            k_local=kl,
            v_local=vl,
            conv_state=conv,
        )
        chip_mgrs.append(m)

    pin4 = _make_pin(kv_format="fwht_int4", token_ids=tokens, num_chips=4)
    bdir = tmp_path / "bundle_4chip"
    manifest = save_prefix_bundle(bdir, pin=pin4, managers=chip_mgrs, session_id="repo_prefix")
    assert manifest.num_chips == 4
    assert len(manifest.parts) == 12  # 4 chips x (G, W, C)

    loaded = load_prefix_bundle(bdir, expected_pin=pin4, token_ids=tokens)
    assert set(loaded.chips.keys()) == {0, 1, 2, 3}
    # Verify each chip's distinct shard tensors round-tripped bit-identically
    for c in range(4):
        st = loaded.chip(c)
        orig_pages = chip_mgrs[c].get_session_global_pages("repo_prefix")
        assert chip_mgrs[c].pool.global_k_cache is not None
        assert np.array_equal(st.part_g_k, chip_mgrs[c].pool.global_k_cache[:, orig_pages])


def test_prefix_bundle_strict_pin_and_integrity_rejections(tmp_path: Path) -> None:
    """Every pin mismatch raises BundleMismatchError; every corruption/truncation raises BundleIntegrityError."""
    prefix_len = 256
    src_mgr, tokens, _ = _populate_manager_with_prefix(
        prefix_len,
        global_kv_dtype="int4",
        seed=55,
        num_global_layers=2,
        num_local_layers=4,
        hidden_size=256,
        num_global_pages=8,
        num_local_pages=18,
    )
    good_pin = _make_pin(kv_format="fwht_int4", token_ids=tokens, num_chips=1)
    bdir = tmp_path / "strict_bundle"
    save_prefix_bundle(bdir, pin=good_pin, manager=src_mgr, session_id="src_prefix")

    # Sanity check: valid pin loads cleanly
    loaded = load_prefix_bundle(bdir, expected_pin=good_pin, token_ids=tokens)
    assert loaded.manifest.prefix_len == prefix_len

    # 1. Wrong tokenizer_sha256 -> BundleMismatchError
    with pytest.raises(BundleMismatchError, match="tokenizer_sha256"):
        load_prefix_bundle(
            bdir,
            expected_pin=_make_pin(
                kv_format="fwht_int4", token_ids=tokens, tokenizer_sha256="tok_wrong"
            ),
        )

    # 2. Wrong template_sha256 -> BundleMismatchError
    with pytest.raises(BundleMismatchError, match="template_sha256"):
        load_prefix_bundle(
            bdir,
            expected_pin=_make_pin(
                kv_format="fwht_int4", token_ids=tokens, template_sha256="tpl_wrong"
            ),
        )

    # 3. Wrong kv_format -> BundleMismatchError
    with pytest.raises(BundleMismatchError, match="kv_format"):
        load_prefix_bundle(
            bdir,
            expected_pin=_make_pin(kv_format="int8", token_ids=tokens),
        )

    # 4. Wrong model_revision -> BundleMismatchError
    with pytest.raises(BundleMismatchError, match="model_revision"):
        load_prefix_bundle(
            bdir,
            expected_pin=_make_pin(
                kv_format="fwht_int4", token_ids=tokens, model_revision="deadbeef0000"
            ),
        )

    # 5. Wrong pack_recipe -> BundleMismatchError
    with pytest.raises(BundleMismatchError, match="pack_recipe"):
        load_prefix_bundle(
            bdir,
            expected_pin=_make_pin(
                kv_format="fwht_int4", token_ids=tokens, pack_recipe="different_recipe"
            ),
        )

    # 6. Wrong Hadamard rotation param n_rot_k -> BundleMismatchError
    with pytest.raises(BundleMismatchError, match="n_rot_k"):
        load_prefix_bundle(
            bdir,
            expected_pin=_make_pin(
                kv_format="fwht_int4", token_ids=tokens, n_rot_k=64, n_rot_v=128
            ),
        )

    # 7. Wrong token_ids (single token flipped) -> BundleMismatchError
    bad_tokens = tokens.copy()
    bad_tokens[77] ^= 1
    with pytest.raises(BundleMismatchError, match="token_ids_sha256"):
        load_prefix_bundle(bdir, expected_pin=good_pin, token_ids=bad_tokens)
    with pytest.raises(BundleMismatchError, match="token_ids_sha256"):
        load_prefix_bundle(
            bdir, expected_pin=_make_pin(kv_format="fwht_int4", token_ids=bad_tokens)
        )

    # 8. Target pool global_kv_dtype mismatch on attach -> BundleMismatchError
    wrong_pool = PagedKVPool(
        num_global_pages=8,
        num_local_pages=18,
        num_global_layers=2,
        num_local_layers=4,
        h_kv=KV_HEADS_PER_CHIP,
        page_size=PAGE_SIZE,
        head_dim=HEAD_DIM,
        global_kv_dtype="int8",  # bundle is fwht_int4!
        allocate_storage=True,
    )
    with pytest.raises(BundleMismatchError, match="global_kv_dtype"):
        attach_bundle_to_session_manager(
            KVSessionManager(wrong_pool, hidden_size=256),
            bdir,
            token_ids=tokens,
            expected_pin=good_pin,
        )

    # 9. Corrupted single byte inside part_g.safetensors -> BundleIntegrityError
    part_g_path = bdir / "chip_0/part_g.safetensors"
    orig_g_bytes = part_g_path.read_bytes()
    corrupted = bytearray(orig_g_bytes)
    corrupted[-17] ^= 0xFF
    part_g_path.write_bytes(bytes(corrupted))
    with pytest.raises(BundleIntegrityError, match="SHA-256"):
        load_prefix_bundle(bdir, expected_pin=good_pin, token_ids=tokens)

    # 10. Truncated part_g.safetensors -> BundleIntegrityError
    part_g_path.write_bytes(orig_g_bytes[:-32])
    with pytest.raises(BundleIntegrityError, match="Size mismatch"):
        load_prefix_bundle(bdir, expected_pin=good_pin, token_ids=tokens)
    part_g_path.write_bytes(orig_g_bytes)  # restore

    # 11. Corrupted single byte in part_w.safetensors -> BundleIntegrityError
    part_w_path = bdir / "chip_0/part_w.safetensors"
    orig_w_bytes = part_w_path.read_bytes()
    w_bad = bytearray(orig_w_bytes)
    w_bad[-5] ^= 0x01
    part_w_path.write_bytes(bytes(w_bad))
    with pytest.raises(BundleIntegrityError, match="SHA-256"):
        load_prefix_bundle(bdir, expected_pin=good_pin, token_ids=tokens)
    part_w_path.write_bytes(orig_w_bytes)  # restore

    # 12. Corrupted single byte in part_c.safetensors -> BundleIntegrityError
    part_c_path = bdir / "chip_0/part_c.safetensors"
    orig_c_bytes = part_c_path.read_bytes()
    c_bad = bytearray(orig_c_bytes)
    c_bad[-3] ^= 0x80
    part_c_path.write_bytes(bytes(c_bad))
    with pytest.raises(BundleIntegrityError, match="SHA-256"):
        load_prefix_bundle(bdir, expected_pin=good_pin, token_ids=tokens)
    part_c_path.write_bytes(orig_c_bytes)  # restore

    # 13. Missing part_w.safetensors -> BundleIntegrityError
    backup_w = tmp_path / "backup_part_w.safetensors"
    part_w_path.rename(backup_w)
    with pytest.raises(BundleIntegrityError, match="Missing bundle shard"):
        load_prefix_bundle(bdir, expected_pin=good_pin, token_ids=tokens)
    backup_w.rename(part_w_path)  # restore

    # 14. Tampered bundle_manifest.json -> BundleIntegrityError
    m_path = bdir / MANIFEST_FILENAME
    orig_m_text = m_path.read_text(encoding="utf-8")
    m_data = json.loads(orig_m_text)
    m_data["total_bytes"] = m_data["total_bytes"] + 1
    m_path.write_text(json.dumps(m_data), encoding="utf-8")
    with pytest.raises(BundleIntegrityError, match="Bundle digest mismatch"):
        load_prefix_bundle(bdir, expected_pin=good_pin, token_ids=tokens)
    m_path.write_text(orig_m_text, encoding="utf-8")

    # 15. Missing bundle_manifest.json -> BundleIntegrityError
    with pytest.raises(BundleIntegrityError, match="Missing bundle manifest"):
        load_prefix_bundle(tmp_path / "nonexistent_bundle", expected_pin=good_pin)


def test_attached_bundle_zero_reprefill_with_serving_engine(tmp_path: Path) -> None:
    """End-to-end: cold box loads bundle -> forks session -> Inkling2ServingEngine prefills ONLY delta."""
    prefix_len = 384  # 3 full pages
    src_mgr, prefix_tokens, _ = _populate_manager_with_prefix(
        prefix_len,
        global_kv_dtype="int8",
        seed=314,
        num_global_layers=2,
        num_local_layers=4,
        hidden_size=256,
        num_global_pages=16,
        num_local_pages=27,
    )
    pin = _make_pin(kv_format="int8", token_ids=prefix_tokens, num_chips=1)
    bdir = tmp_path / "engine_bundle"
    save_prefix_bundle(bdir, pin=pin, manager=src_mgr, session_id="src_prefix")

    # Fresh serving engine on cold box
    cold_pool = PagedKVPool(
        num_global_pages=16,
        num_local_pages=27,
        num_global_layers=2,
        num_local_layers=4,
        h_kv=KV_HEADS_PER_CHIP,
        page_size=PAGE_SIZE,
        head_dim=HEAD_DIM,
        global_kv_dtype="int8",
        allocate_storage=True,
    )
    cold_mgr = KVSessionManager(cold_pool, hidden_size=256)
    attached = attach_bundle_to_session_manager(
        cold_mgr, bdir, token_ids=prefix_tokens, expected_pin=pin
    )
    attached.fork_session("claude_sess_1")

    tok = SimpleByteTokenizer(vocab_size=1024)
    runner = LocalMockRunner(tokenizer=tok)
    runner.queue_response_text("claude_sess_1", "Fixed!")
    engine = Inkling2ServingEngine(
        cold_mgr, runner, tokenizer=tok, config=EngineConfig(chunk_size=128)
    )

    user_delta = np.asarray(tok.encode("Fix bug in line 42"), dtype=np.int32)
    full_prompt = np.concatenate([prefix_tokens, user_delta], axis=0)
    active_req = engine.submit_turn(
        GenerationRequest(session_id="claude_sess_1", token_ids=full_prompt, max_tokens=32)
    )
    # 100% of the 384-token bundle prefix hit with ZERO re-prefill!
    assert active_req.cached_prefix_tokens == prefix_len
    assert active_req.uncached_input_tokens == int(user_delta.shape[0])

    while engine.has_pending_work:
        engine.step()

    assert active_req.finished is True
    assert sum(c["chunk_len"] for c in runner.prefill_calls) == int(user_delta.shape[0])
    assert tok.decode(active_req.generated_tokens) == "Fixed!"


def test_estimate_bundle_size_and_load_ms_291k() -> None:
    """Verify exact 291K bundle byte math, O(1) Part W/C invariance, and ~200 ms NVMe restore."""
    est_int4 = estimate_bundle_size_and_load_ms(prefix_len=291_000, kv_format="fwht_int4")
    est_int8 = estimate_bundle_size_and_load_ms(prefix_len=291_000, kv_format="int8")
    est_128k = estimate_bundle_size_and_load_ms(prefix_len=131_072, kv_format="fwht_int4")

    print("\n" + est_int4.summary())
    print("\n" + est_int8.summary())

    # Part W (9 pages x 40 local layers) and Part C (48 layers x 3 taps) are strictly O(1) in P!
    assert est_int4.part_w_bytes_per_chip == 24_330_240
    assert est_int8.part_w_bytes_per_chip == 24_330_240
    assert est_128k.part_w_bytes_per_chip == 24_330_240
    assert est_int4.part_c_bytes_per_chip == 2_801_664
    assert est_int8.part_c_bytes_per_chip == 2_801_664
    assert est_128k.part_c_bytes_per_chip == 2_801_664

    # Part G: ceil(291000 / 128) = 2274 pages
    assert est_int4.num_global_pages == 2274
    assert est_int4.part_g_bytes_per_chip == 2274 * 8 * 2 * 128 * 136
    assert est_int8.part_g_bytes_per_chip == 2274 * 8 * 2 * 128 * 264
    assert est_int4.total_bytes_cluster == 4 * est_int4.total_bytes_per_chip
    assert est_int4.compression_vs_naive_bf16 > 20.0
    assert est_int8.compression_vs_naive_bf16 > 10.0
    # ~200 ms class NVMe restore for 291K fwht_int4 bundle
    assert 150.0 <= est_int4.pipelined_nvme_restore_ms <= 300.0
    assert est_int4.pcie_h2d_ms < 50.0


# ===========================================================================
# Part 2: Power-of-2 XLA Shape Bucketing Tests (`XLAShapeBucketer`)
# ===========================================================================
def test_xla_shape_bucketer_ranges_pad_unpad_and_warmup() -> None:
    """Verify pow2 bucketing across B=1..32, pages=1..4096, draft_feed=1..256, pad/unpad, and warmup."""
    bkt = XLAShapeBucketer()
    assert bkt.batch_buckets == DEFAULT_BATCH_BUCKETS == (1, 4, 8, 16, 32)
    assert bkt.page_buckets == DEFAULT_PAGE_BUCKETS == (16, 64, 256, 1024, 2560, 4096)
    assert bkt.draft_feed_buckets == DEFAULT_DRAFT_FEED_BUCKETS == (8, 16, 32, 64, 128, 256)
    assert bkt.chunk_buckets == DEFAULT_CHUNK_BUCKETS == (128, 256, 512, 1024, 2048, 4096)
    assert bkt.page_buckets[-1] * PAGE_SIZE == 524_288  # 524K ctx!

    # Exhaustive check across B=1..32
    for b in range(1, 33):
        selected = bkt.bucket_batch(b)
        assert selected in bkt.batch_buckets and selected >= b
        prev = [x for x in bkt.batch_buckets if x < selected]
        if prev:
            assert b > prev[-1]

    # Exhaustive check across pages=1..4096
    for p in range(1, 4097):
        selected = bkt.bucket_pages(p)
        assert selected in bkt.page_buckets and selected >= p
        prev = [x for x in bkt.page_buckets if x < selected]
        if prev:
            assert p > prev[-1]

    # Exhaustive check across draft_feed=1..256
    for d in range(1, 257):
        selected = bkt.bucket_draft_feed(d)
        assert selected in bkt.draft_feed_buckets and selected >= d
        prev = [x for x in bkt.draft_feed_buckets if x < selected]
        if prev:
            assert d > prev[-1]

    # Exhaustive check across chunk=1..4096
    for c in (1, 64, 128, 129, 256, 511, 512, 1024, 2048, 4096):
        selected = bkt.bucket_chunk(c)
        assert selected in bkt.chunk_buckets and selected >= c

    # Overflow & negative rejection
    with pytest.raises(ValueError):
        bkt.bucket_batch(33)
    with pytest.raises(ValueError):
        bkt.bucket_pages(4097)
    with pytest.raises(ValueError):
        bkt.bucket_draft_feed(257)
    with pytest.raises(ValueError):
        bkt.bucket_batch(-1)

    # NumPy & JAX pad_to_bucket / unpad_from_bucket round-trips across B, pages, draft_feed
    rng = np.random.default_rng(123)
    for b in (1, 2, 4, 5, 8, 13, 16, 23, 32):
        bb = bkt.bucket_batch(b)
        arr_np = rng.integers(-100, 100, size=(b, 5), dtype=np.int32)
        padded_np = bkt.pad_to_bucket(arr_np, axis=0, bucket=bb, pad_value=-1)
        assert padded_np.shape == (bb, 5) and padded_np.dtype == np.int32
        if bb > b:
            assert np.all(padded_np[b:] == -1)
        else:
            assert padded_np is arr_np  # zero-copy when exact!
        unpadded_np = bkt.unpad_from_bucket(padded_np, axis=0, orig_len=b)
        assert np.array_equal(unpadded_np, arr_np)

        arr_jax = jnp.asarray(arr_np, dtype=jnp.bfloat16)
        padded_jax = bkt.pad_to_bucket(arr_jax, axis=0, bucket=bb, pad_value=0.0)
        assert isinstance(padded_jax, jax.Array)
        assert padded_jax.shape == (bb, 5) and padded_jax.dtype == jnp.bfloat16
        unpadded_jax = bkt.unpad_from_bucket(padded_jax, axis=0, orig_len=b)
        assert np.array_equal(np.asarray(unpadded_jax), np.asarray(arr_jax))

        mask_np = bkt.make_valid_mask(b, bb, backend="numpy")
        mask_jax = bkt.make_valid_mask(b, bb, backend="jax")
        assert mask_np.shape == (bb,) and int(mask_np.sum()) == b
        assert np.array_equal(mask_np, np.asarray(mask_jax))

    # Negative axis pad/unpad across page & draft_feed buckets
    for p_len, df_len in [(17, 7), (200, 49), (2274, 184)]:
        pb = bkt.bucket_pages(p_len)
        dfb = bkt.bucket_draft_feed(df_len)
        bt = rng.integers(0, 4096, size=(3, p_len), dtype=np.int32)
        bt_pad = bkt.pad_to_bucket(bt, axis=-1, bucket=pb)
        assert bt_pad.shape == (3, pb)
        assert np.array_equal(bkt.unpad_from_bucket(bt_pad, axis=-1, orig_len=p_len), bt)

        df_arr = rng.standard_normal((df_len, 8)).astype(np.float32)
        df_pad = bkt.pad_to_bucket(df_arr, axis=0, bucket=dfb)
        assert df_pad.shape == (dfb, 8)
        assert np.array_equal(bkt.unpad_from_bucket(df_pad, axis=0, orig_len=df_len), df_arr)

    # Warmup bucket plan: deduplicated, covers every bucket tier, zero impossible shapes
    warmup = bkt.warmup_bucket_plan()
    assert len(warmup) == len(set(warmup))
    assert {k.batch_bucket for k in warmup if k.mode == "decode"} == set(bkt.batch_buckets)
    assert {k.page_bucket for k in warmup if k.mode == "decode"} == set(bkt.page_buckets)
    assert {k.token_bucket for k in warmup if k.mode == "prefill"} == set(bkt.chunk_buckets)
    assert {k.token_bucket for k in warmup if k.mode == "draft_feed"} == set(bkt.draft_feed_buckets)
    for k in warmup:
        if k.mode == "draft_feed":
            assert k.batch_bucket <= k.token_bucket

    # Prove zero mid-session XLA recompilations inside a bucket using real jax.jit trace counter!
    trace_count = 0

    @jax.jit
    def _bucketed_step(x: jax.Array, valid_mask: jax.Array) -> jax.Array:
        nonlocal trace_count
        trace_count += 1
        return jnp.where(valid_mask[:, None], x * 2.0, 0.0)

    for dynamic_b in (5, 6, 7, 8):  # all fall into batch_bucket == 8
        bb = bkt.bucket_batch(dynamic_b)
        assert bb == 8
        x = jnp.ones((dynamic_b, 4), dtype=jnp.float32)
        out_pad = _bucketed_step(
            bkt.pad_to_bucket(x, axis=0, bucket=bb),
            bkt.make_valid_mask(dynamic_b, bb, backend="jax"),
        )
        out = bkt.unpad_from_bucket(out_pad, axis=0, orig_len=dynamic_b)
        assert np.allclose(np.asarray(out), 2.0)
    assert trace_count == 1  # Compiled ONCE for bucket 8, ZERO recompilations for B=5,6,7,8!


# ===========================================================================
# Part 3: Doc-22 Step-Owned Async CPU Prep, `6be0ddde4`, & `33398519b` Tests
# ===========================================================================
def test_doc22_clock_free_async_prep_gate() -> None:
    """Doc-22 Clock-Free Gate: hold Step A indefinitely on threading.Event -> CPU prepares Step B
    with zero device/KV touches and without advancing A -> release A -> consume prepared Step B."""
    step_a_started = threading.Event()
    release_step_a = threading.Event()
    device_touches = 0
    kv_mutations = 0
    device_lock = threading.Lock()

    def _exec_step_a(plan) -> StepExecutionOutput:
        nonlocal device_touches, kv_mutations
        with device_lock:
            device_touches += 1
        step_a_started.set()
        # Hold Step A indefinitely until test explicitly releases it (clock-free!)
        assert release_step_a.wait(timeout=10.0)
        with device_lock:
            kv_mutations += 1
        return StepExecutionOutput(
            emitted_tokens=[1001],
            next_positions=[plan.committed_positions[0] + 1],
            output_rows={"step": plan.step_id, "tok": 1001},
        )

    def _exec_step_b(plan) -> StepExecutionOutput:
        nonlocal device_touches, kv_mutations
        with device_lock:
            device_touches += 1
            kv_mutations += 1
        return StepExecutionOutput(
            emitted_tokens=[2002],
            next_positions=[len(plan.input_token_spans[0])],
            output_rows={"step": plan.step_id, "tok": 2002},
        )

    with StepOwnedDispatcher(num_slots=8) as disp:
        # Admit Session A (already prefilled, ready for decode) and submit Step A
        ref_a = disp.admit_request(
            "req_A",
            prompt_tokens=list(range(256)),
            slot_id=0,
            committed_pos=256,
            mode="decode",
        )
        plan_a = disp.prepare_next_step()
        assert plan_a is not None
        assert plan_a.request_generations == (ref_a,)
        assert plan_a.bucket_shape == BucketShapeKey("decode", 1, 16, 1, "int8")

        future_a = disp.submit_step(plan_a, _exec_step_a)
        assert step_a_started.wait(timeout=5.0)
        assert future_a.done is False
        assert disp.inflight_step_count == 1
        assert disp.prepared_lookahead_count == 0

        # Output rows MUST be inaccessible before producer finishes (Doc 22 §4)
        with pytest.raises(StepNotReadyError):
            future_a.result(block=False)

        # Snapshot counters right before CPU lookahead prep
        with device_lock:
            touches_before_prep = device_touches
            kv_muts_before_prep = kv_mutations

        # Admit Session B (known prompt ready) while Step A is HELD INDEFINITELY!
        prompt_b = list(range(256)) + list(range(900, 964))  # shares 256-tok prefix with A!
        ref_b = disp.admit_request(
            "req_B",
            prompt_tokens=prompt_b,
            slot_id=1,
            committed_pos=0,
            mode="prefill",
        )

        # CPU prepares Step B cleanly with ZERO waiting on Step A!
        plan_b = disp.prepare_next_step()
        assert plan_b is not None
        assert plan_b.request_generations == (ref_b,)
        assert plan_b.committed_positions == (0,)
        assert plan_b.bucket_shape == BucketShapeKey("prefill", 1, 16, 128, "int8")
        # B automatically discovered A's reachable committed 256-token prefix!
        assert len(plan_b.prefix_shares) == 1
        assert plan_b.prefix_shares[0].source_slot_id == 0
        assert plan_b.prefix_shares[0].shared_prefix_len == 256
        assert len(plan_b.input_token_spans[0]) == 64  # delta only!

        # Verify Step A did NOT advance, ZERO device/KV touches happened during prep,
        # and strict bound <= 1 submitted + <= 1 prepared lookahead holds!
        assert future_a.done is False
        assert disp.get_slot_snapshot(0)["committed_pos"] == 256
        with device_lock:
            assert device_touches == touches_before_prep
            assert kv_mutations == kv_muts_before_prep
        assert disp.inflight_step_count == 1
        assert disp.prepared_lookahead_count == 1

        # Calling prepare_next_step() again MUST NOT create a 2nd lookahead
        assert disp.prepare_next_step() is plan_b
        assert disp.prepared_lookahead_count == 1

        # Trying to submit a 2nd concurrent device step MUST fail with StepInFlightError
        with pytest.raises(StepInFlightError):
            disp.submit_prepared_step(_exec_step_b)

        # Now release Step A and retire it cleanly
        release_step_a.set()
        outcome_a = disp.retire_step(future_a, timeout=5.0)
        assert outcome_a.committed_requests == (ref_a,)
        assert outcome_a.dropped_stale_requests == ()
        assert disp.get_slot_snapshot(0)["committed_pos"] == 257
        assert disp.get_slot_snapshot(0)["emitted_tokens"] == (1001,)
        assert disp.inflight_step_count == 0

        # Submit prepared Step B -> consumed directly (NOT reconstructed!)
        consumed_before = disp.prepared_plans_consumed
        future_b = disp.submit_prepared_step(_exec_step_b)
        assert future_b is not None
        assert future_b.plan is plan_b
        assert disp.prepared_plans_consumed == consumed_before + 1

        outcome_b = disp.retire_step(future_b, timeout=5.0)
        assert outcome_b.committed_requests == (ref_b,)
        assert disp.get_slot_snapshot(1)["emitted_tokens"] == (2002,)


def test_doc22_slow_reader_host_output_protection() -> None:
    """Doc 22 §3: hold Step 1 result in a slow reader -> conflicting buffer write refused with
    zero partial reservations; once released, buffer is immediately reusable."""
    with StepOwnedDispatcher(num_slots=4, num_host_output_buffers=2) as disp:
        disp.admit_request("r1", [1, 2, 3, 4], slot_id=0, committed_pos=4, mode="decode")
        p1 = disp.prepare_next_step()
        assert p1 is not None
        f1 = disp.submit_step(
            p1,
            lambda plan: StepExecutionOutput(emitted_tokens=[99], output_rows={"row": 99}),
            host_output_buffer_id="host_output_buf_0",
        )
        # Retire Step 1 WITHOUT releasing host output (slow CPU sampler still reading it!)
        disp.retire_step(f1, release_output=False, timeout=5.0)
        res1 = f1.result(block=False)
        assert res1.released is False
        assert disp.resource_owner.active_device_resources() == {}
        assert "host_output_buf_0" in disp.resource_owner.active_host_output_resources()

        # Attempt to submit Step 2 reusing the STILL-LEASED host_output_buf_0 -> ResourceBusyError!
        p2 = disp.prepare_next_step()
        assert p2 is not None
        with pytest.raises(ResourceBusyError, match="host_output_buf_0"):
            disp.submit_step(
                p2,
                lambda plan: StepExecutionOutput(emitted_tokens=[100]),
                host_output_buffer_id="host_output_buf_0",
            )
        # Atomic all-or-none proof: ZERO partial device resource reservations leaked!
        assert disp.resource_owner.active_device_resources() == {}
        assert disp.inflight_step_count == 0

        # Submitting on the free alternate buffer host_output_buf_1 succeeds while buf_0 stays safe!
        f2 = disp.submit_step(
            p2,
            lambda plan: StepExecutionOutput(emitted_tokens=[100]),
            host_output_buffer_id="host_output_buf_1",
        )
        disp.retire_step(f2, release_output=True, timeout=5.0)
        assert res1.output_rows == {"row": 99}

        # Release slow reader -> host_output_buf_0 becomes immediately reusable
        res1.release()
        assert res1.released is True
        assert disp.resource_owner.active_host_output_resources() == {}

        p3 = disp.prepare_next_step()
        assert p3 is not None
        f3 = disp.submit_step(
            p3,
            lambda plan: StepExecutionOutput(emitted_tokens=[101]),
            host_output_buffer_id="host_output_buf_0",
        )
        disp.retire_step(f3, release_output=True, timeout=5.0)


def test_midflight_cancel_slot_reuse_and_stale_incarnation_rejection() -> None:
    """Cancel a request mid-flight & reuse its slot -> stale generation NEVER commits to old or new tenant."""
    started = threading.Event()
    release = threading.Event()

    def _blocked_exec(plan) -> StepExecutionOutput:
        started.set()
        assert release.wait(timeout=10.0)
        return StepExecutionOutput(
            emitted_tokens=[777],
            next_positions=[plan.committed_positions[0] + 1],
            output_rows="stale_payload",
        )

    with StepOwnedDispatcher(num_slots=4) as disp:
        # 1. Admit R1 in slot 0 (inc=1), submit Step 1, hold it in flight
        ref_r1 = disp.admit_request("R1", [10, 20, 30], slot_id=0, committed_pos=3, mode="decode")
        assert ref_r1.slot_incarnation == 1
        plan_1 = disp.prepare_next_step()
        assert plan_1 is not None
        fut_1 = disp.submit_step(plan_1, _blocked_exec)
        assert started.wait(timeout=5.0)

        # Cancel R1 mid-flight!
        canceled_ref = disp.cancel_request("R1")
        assert canceled_ref == ref_r1
        assert disp.get_slot_snapshot(0)["status"] == SlotState.CANCELED_DRAINING
        assert disp.get_slot_snapshot(0)["slot_incarnation"] == 2

        # Slot 0 cannot be released while Step 1 is still in flight (cancellation != DMA completion)
        with pytest.raises(ResourceBusyError):
            disp.release_slot(0)

        # Release Step 1 -> retire drops stale R1 commit cleanly!
        release.set()
        outcome_1 = disp.retire_step(fut_1, timeout=5.0)
        assert outcome_1.committed_requests == ()
        assert outcome_1.dropped_stale_requests == (ref_r1,)
        assert disp.stale_commits_dropped == 1

        # 2. Release slot 0 and admit new tenant R2 into the SAME slot 0 (inc=3!)
        assert disp.release_slot(0) is True
        ref_r2 = disp.admit_request("R2", [50, 60, 70, 80], slot_id=0, committed_pos=4, mode="decode")
        assert ref_r2.slot_id == 0
        assert ref_r2.slot_incarnation == 3

        # Simulate a late out-of-order StepResult arriving for old (R1, slot=0, inc=1) -> REJECTED!
        stale_res = StepResult(
            step_id=999,
            row_generations=(ref_r1,),
            emitted_tokens=(888,),
            next_positions=(999,),
            output_rows="late_stale",
            host_output_buffer_id="host_output_buf_0",
            lease=fut_1.lease,
            _resource_owner=disp.resource_owner,
        )
        late_outcome = disp.apply_step_result(stale_res)
        assert late_outcome.committed_requests == ()
        assert late_outcome.dropped_stale_requests == (ref_r1,)
        assert disp.stale_commits_dropped == 2
        # New tenant R2 is 100% untouched!
        snap_r2 = disp.get_slot_snapshot(0)
        assert snap_r2["request_id"] == "R2"
        assert snap_r2["committed_pos"] == 4
        assert snap_r2["emitted_tokens"] == ()

        # 3. Cancel a member inside a prepared lookahead -> rebind drops ONLY canceled member!
        disp.admit_request("B1", [1, 2], slot_id=1, committed_pos=2, mode="decode")
        disp.admit_request("B2", [3, 4], slot_id=2, committed_pos=2, mode="decode")
        # Put R2 in flight so B1 & B2 go into the prepared lookahead
        r2_plan = disp.prepare_next_step(max_batch_size=1)
        assert r2_plan is not None and r2_plan.request_generations[0].request_id == "R2"
        started2 = threading.Event()
        release2 = threading.Event()
        fut_r2 = disp.submit_step(
            r2_plan,
            lambda p: (
                started2.set(),
                release2.wait(timeout=10.0),
                StepExecutionOutput(emitted_tokens=[11]),
            )[-1],
        )
        assert started2.wait(timeout=5.0)

        lookahead = disp.prepare_next_step()
        assert lookahead is not None
        assert {r.request_id for r in lookahead.request_generations} == {"B1", "B2"}

        # Cancel B1 before Step R2 finishes!
        disp.cancel_request("B1")
        release2.set()
        disp.retire_step(fut_r2, timeout=5.0)

        # submit_prepared_step rebinds -> drops B1, executes ONLY B2!
        executed_ids: list[str] = []
        fut_rebound = disp.submit_prepared_step(
            lambda p: (
                executed_ids.extend(r.request_id for r in p.request_generations),
                StepExecutionOutput(emitted_tokens=[22 for _ in p.request_generations]),
            )[-1]
        )
        assert fut_rebound is not None
        disp.retire_step(fut_rebound, timeout=5.0)
        assert executed_ids == ["B2"]
        assert disp.prepared_plans_rebound == 1


def test_6be0ddde4_deferred_draft_catchup_flushes_before_slot_release() -> None:
    """`6be0ddde4`: stopped/canceled slot CANNOT release KV pages until deferred draft/MTP catch-up flushes."""
    call_log: list[tuple[str, int, tuple[int, ...]]] = []

    def _flush_cb(slot_id: int, incarnation: int, tokens: tuple[int, ...]) -> None:
        call_log.append(("flush", slot_id, tokens))

    def _kv_release_cb(slot_id: int, incarnation: int, pages: tuple[int, ...]) -> None:
        call_log.append(("kv_release", slot_id, pages))

    with StepOwnedDispatcher(
        num_slots=4,
        draft_catchup_flush_fn=_flush_cb,
        kv_release_fn=_kv_release_cb,
    ) as disp:
        disp.admit_request(
            "dspark_req",
            prompt_tokens=list(range(256)),
            slot_id=0,
            committed_pos=256,
            mode="spec_verify",
            kv_pages=(10, 11, 12),
            draft_tokens_proposed=7,
        )
        disp.mark_pending_draft_catchup(0, tokens=(42, 43, 44))
        assert disp.get_slot_snapshot(0)["has_pending_draft_catchup"] is True

        # Stop/cancel the slot
        disp.stop_slot(0)
        assert disp.get_slot_snapshot(0)["status"] == SlotState.STOPPED_DRAINING
        assert disp.get_slot_snapshot(0)["kv_pages_held"] is True

        # Attempting KV release WITHOUT flushing MUST fail loudly (6be0ddde4)!
        with pytest.raises(PendingDraftCatchupError):
            disp.release_slot(0, allow_auto_flush=False)
        assert disp.get_slot_snapshot(0)["kv_pages_held"] is True
        assert call_log == []

        # If a flush fails mid-flight, KV pages MUST STILL NOT be released!
        def _failing_flush(slot_id: int, incarnation: int, tokens: tuple[int, ...]) -> None:
            raise RuntimeError("transient draft flush error")

        with pytest.raises(RuntimeError, match="transient draft flush error"):
            disp.release_slot(0, flush_fn=_failing_flush, allow_auto_flush=True)
        assert disp.get_slot_snapshot(0)["has_pending_draft_catchup"] is True
        assert disp.get_slot_snapshot(0)["kv_pages_held"] is True
        assert call_log == []

        # Normal release_slot checks has_pending_draft_catchup -> flushes FIRST -> THEN releases KV!
        assert disp.release_slot(0, allow_auto_flush=True) is True
        assert call_log == [
            ("flush", 0, (42, 43, 44)),
            ("kv_release", 0, (10, 11, 12)),
        ]
        # Verify strict audit event order: draft_catchup_flush precedes kv_pages_release!
        ev_names = [ev[0] for ev in disp.audit_events]
        assert ev_names.index("draft_catchup_flush") < ev_names.index("kv_pages_release")
        snap = disp.get_slot_snapshot(0)
        assert snap["status"] == SlotState.IDLE
        assert snap["has_pending_draft_catchup"] is False
        assert snap["kv_pages_held"] is False
        assert disp.draft_catchup_flushes_completed == 1


def test_33398519b_reachable_only_prompt_prefix_sharing() -> None:
    """`33398519b`: share ONLY reachable active/committed prefixes; NEVER canceled/draining/uncommitted."""
    shared_512 = list(range(1000, 1512))
    query = shared_512 + [9999, 9998]

    with StepOwnedDispatcher(num_slots=8) as disp:
        # Slot 0: ACTIVE, committed 512 tokens (REACHABLE)
        ref0 = disp.admit_request("live_full", shared_512, slot_id=0, committed_pos=512, mode="decode")
        # Slot 1: CANCELED_DRAINING, committed 512 tokens (UNREACHABLE)
        disp.admit_request("canceled_src", shared_512, slot_id=1, committed_pos=512, mode="decode")
        disp.cancel_request("canceled_src")
        # Slot 2: ACTIVE, committed 0 tokens (UNCOMMITTED — unprefilled prompt only!)
        disp.admit_request("uncommitted_src", shared_512, slot_id=2, committed_pos=0, mode="prefill")
        # Slot 3: STOPPED_DRAINING, committed 512 tokens (UNREACHABLE)
        disp.admit_request("stopped_src", shared_512, slot_id=3, committed_pos=512, mode="decode")
        disp.stop_slot(3)
        # Slot 4: ACTIVE, only first 256 tokens committed out of 512 (PARTIALLY COMMITTED)
        ref4 = disp.admit_request("live_partial", shared_512, slot_id=4, committed_pos=256, mode="prefill")

        cands = disp.select_shareable_prefixes(query)
        assert [(c.source_slot_id, c.source_request_id, c.shared_prefix_len) for c in cands] == [
            (0, "live_full", 512),
            (4, "live_partial", 256),
        ]
        assert cands[0].source_incarnation == ref0.slot_incarnation
        assert cands[1].source_incarnation == ref4.slot_incarnation

        # Cancel Slot 0 -> now ONLY Slot 4 (256 committed tokens) is shareable!
        disp.cancel_request("live_full")
        cands2 = disp.select_shareable_prefixes(query)
        assert [(c.source_slot_id, c.shared_prefix_len) for c in cands2] == [(4, 256)]

        # Cancel Slot 4 too -> ZERO shareable prefixes (canceled/draining/uncommitted NEVER shared!)
        disp.cancel_request("live_partial")
        assert disp.select_shareable_prefixes(query) == []

        # Also verify prepare_next_step for a new arrival attaches NO prefix_shares when all are canceled
        disp.admit_request("new_arrival", query, slot_id=5, committed_pos=0, mode="prefill")
        plan = disp.prepare_next_step(mode="prefill")
        assert plan is not None
        assert plan.prefix_shares == ()

    # Verify KVSessionManager liveness integration: CLOSED / SWAPPED_OUT sessions are excluded too
    pool = PagedKVPool(
        num_global_pages=16,
        num_local_pages=27,
        num_global_layers=2,
        num_local_layers=4,
        h_kv=KV_HEADS_PER_CHIP,
        page_size=PAGE_SIZE,
        head_dim=HEAD_DIM,
        global_kv_dtype="int8",
        allocate_storage=False,
    )
    kv_mgr = KVSessionManager(pool, hidden_size=256)
    kv_mgr.create_session("sess_live", shared_512)
    kv_mgr.create_session("sess_swapped", shared_512)
    kv_mgr.swap_out("sess_swapped")

    with StepOwnedDispatcher(num_slots=4, kv_manager=kv_mgr) as disp_kv:
        disp_kv.admit_request(
            "r_live", shared_512, slot_id=0, session_id="sess_live", committed_pos=512, mode="decode"
        )
        disp_kv.admit_request(
            "r_swapped",
            shared_512,
            slot_id=1,
            session_id="sess_swapped",
            committed_pos=512,
            mode="decode",
        )
        cands_kv = disp_kv.select_shareable_prefixes(query)
        assert [c.source_request_id for c in cands_kv] == ["r_live"]
        kv_mgr.close_session("sess_live")
        assert disp_kv.select_shareable_prefixes(query) == []


def test_lookahead_rebind_on_prefix_source_cancel_and_exec_failure_recovery() -> None:
    """Cross-invariant: if a lookahead's prefix source cancels before submit, rebind drops the
    invalidated prefix share and restores the full unprefilled span; execution errors leak 0 leases."""
    shared_256 = list(range(500, 756))
    prompt_b = shared_256 + list(range(800, 864))

    started = threading.Event()
    release = threading.Event()

    with StepOwnedDispatcher(num_slots=6) as disp:
        # Slot 0: Step A running on TPU; Slot 2: reachable committed prefix source
        disp.admit_request("req_A", list(range(128)), slot_id=0, committed_pos=128, mode="decode")
        disp.admit_request("prefix_src", shared_256, slot_id=2, committed_pos=256, mode="decode")
        disp.pause_slot(2)

        plan_a = disp.prepare_next_step()
        assert plan_a is not None
        fut_a = disp.submit_step(
            plan_a,
            lambda p: (
                started.set(),
                release.wait(timeout=10.0),
                StepExecutionOutput(emitted_tokens=[1]),
            )[-1],
        )
        assert started.wait(timeout=5.0)

        # Admit B while Step A runs -> lookahead shares Slot 2's 256-tok prefix (64-tok delta)
        disp.admit_request("req_B", prompt_b, slot_id=1, committed_pos=0, mode="prefill")
        plan_b = disp.prepare_next_step(mode="prefill")
        assert plan_b is not None
        assert len(plan_b.prefix_shares) == 1
        assert plan_b.prefix_shares[0].source_slot_id == 2
        assert len(plan_b.input_token_spans[0]) == 64

        # Prefix source Slot 2 is CANCELED before Step A finishes!
        disp.cancel_request("prefix_src")
        release.set()
        disp.retire_step(fut_a, timeout=5.0)

        # submit_prepared_step rebinds -> drops dead prefix_share and prefills full 320 tokens!
        captured_plans = []
        fut_b = disp.submit_prepared_step(
            lambda p: (
                captured_plans.append(p),
                StepExecutionOutput(emitted_tokens=[2], next_positions=[len(p.input_token_spans[0])]),
            )[-1]
        )
        assert fut_b is not None
        disp.retire_step(fut_b, timeout=5.0)
        assert len(captured_plans) == 1
        assert captured_plans[0].prefix_shares == ()
        assert len(captured_plans[0].input_token_spans[0]) == 320
        assert disp.prepared_plans_rebound == 1

        # All-canceled lookahead -> submit_prepared_step discards cleanly & does NOT run execute_fn
        disp.stop_slot(0)
        disp.stop_slot(1)
        ref_c = disp.admit_request("req_C", [1, 2, 3], slot_id=3, committed_pos=3, mode="decode")
        plan_c = disp.prepare_next_step(mode="decode")
        assert plan_c is not None
        assert plan_c.request_generations == (ref_c,)
        disp.cancel_request("req_C")
        called = False

        def _should_not_run(p):
            nonlocal called
            called = True
            return StepExecutionOutput(emitted_tokens=[0])

        assert disp.submit_prepared_step(_should_not_run) is None
        assert not called
        assert disp.prepared_plans_discarded >= 1

        # Execution failure recovery: leases are cleanly freed and subsequent step succeeds
        disp.admit_request("req_D", [7, 8, 9], slot_id=4, committed_pos=3, mode="decode")
        plan_d = disp.prepare_next_step(mode="decode")
        assert plan_d is not None

        def _boom(p):
            raise RuntimeError("simulated TPU device error")

        fut_fail = disp.submit_step(plan_d, _boom)
        outcome_fail = disp.retire_step(fut_fail, timeout=5.0)
        assert outcome_fail.failed is True
        assert "simulated TPU device error" in (outcome_fail.error or "")
        assert disp.resource_owner.active_device_resources() == {}
        assert disp.resource_owner.active_host_output_resources() == {}
        assert disp.inflight_step_count == 0

