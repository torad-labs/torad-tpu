"""Unit & roundtrip parity tests for `sharded_checkpoint.py` (pre-quantized 4-chip TPU loader)."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from torad_tpu.kernels.moe.w4a8 import (
    W4A8ExpertWeights,
    W4A8TP4ExpertWeights,
)
from torad_tpu.models.inkling2_small.loader.gguf_stream_loader import (
    Inkling2WeightsV3,
    StackedGlobalDenseV3,
    StackedSWADenseV3,
    TunedDSparkWeightsV3,
)
from torad_tpu.models.inkling2_small.loader.sharded_checkpoint import (
    CHECKPOINT_FORMAT_VERSION,
    COMPILE_CACHE_ARCHIVE_NAME,
    COMPILE_CACHE_META_NAME,
    MANIFEST_FILENAME,
    compute_weights_digest,
    is_sharded_checkpoint_source,
    load_sharded_checkpoint,
    maybe_restore_compile_cache_from_checkpoint,
    pack_int4_to_u8_jax,
    save_sharded_checkpoint,
    unpack_u8_to_int4_jax,
    upload_compile_cache_to_checkpoint,
    verify_weights_exact_parity,
)


def _make_synthetic_weights(
    *,
    num_chips: int = 4,
    moe_sharding: str = "tp4",
    include_rel_bias_rev_t: bool = True,
    include_dspark: bool = True,
) -> tuple[Inkling2WeightsV3, TunedDSparkWeightsV3 | None]:
    rng = np.random.default_rng(1234)
    c = num_chips
    n_swa, n_glob, n_layers = 4, 2, 6
    d, v_loc, e_total, i_loc = 32, 16, 8, 16

    def _f32(*s: int) -> jax.Array:
        return jnp.asarray(rng.normal(0.0, 0.5, s).astype(np.float32))

    def _bf16(*s: int) -> jax.Array:
        return jnp.asarray(rng.normal(0.0, 0.5, s).astype(np.float32), dtype=jnp.bfloat16)

    def _i8(*s: int) -> jax.Array:
        return jnp.asarray(rng.integers(-127, 128, s, dtype=np.int8))

    def _i4(*s: int) -> jax.Array:
        return jnp.asarray(rng.integers(-8, 8, s, dtype=np.int8), dtype=jnp.int4)

    has_ar = jnp.asarray(
        np.broadcast_to(np.array([False] + [True] * (n_swa - 1), dtype=np.bool_)[None, :], (c, n_swa))
    )
    swa = StackedSWADenseV3(
        attn_norm=_f32(c, n_swa, d),
        attn_res_query=_f32(c, n_swa, 1, d),
        has_attn_res=has_ar,
        w_qkvgr_i8=_i8(c, n_swa, d, 48),
        w_qkvgr_sc=_f32(c, n_swa, 8, 48),
        w_sink=_bf16(c, n_swa, d, 4),
        w_o_i8=_i8(c, n_swa, 16, d),
        w_o_sc=_f32(c, n_swa, 8, d),
        q_clip=_f32(c, n_swa, 4, 8),
        rel_clip=_f32(c, n_swa, 4, 4),
        rel_bias=_bf16(c, n_swa, 16, 4),
        k_conv=_f32(c, n_swa, 8, 8),
        v_conv=_f32(c, n_swa, 8, 8),
        attn_post_conv=_f32(c, n_swa, 8, d),
        ffn_post_conv=_f32(c, n_swa, 8, d),
        ffn_norm=_f32(c, n_swa, d),
        ffn_res_query=_f32(c, n_swa, d),
        router_w=_bf16(c, n_swa, d, e_total),
        router_bias=_f32(c, n_swa, e_total),
        rel_bias_rev_t=_bf16(c, n_swa, 4, 16) if include_rel_bias_rev_t else None,
    )
    glob_w = StackedGlobalDenseV3(
        attn_q_norm=_f32(c, n_glob, d),
        attn_k_norm=_f32(c, n_glob, d),
        attn_v_norm=_f32(c, n_glob, d),
        attn_res_query=_f32(c, n_glob, 3, d),
        k_conv_proj=_bf16(c, n_glob, d, 8),
        v_conv_proj=_bf16(c, n_glob, d, 8),
        w_qgr_i8=_i8(c, n_glob, d, 40),
        w_qgr_sc=_f32(c, n_glob, 8, 40),
        w_k_i8=_i8(c, n_glob, d, 8),
        w_k_sc=_f32(c, n_glob, 8),
        w_v_i8=_i8(c, n_glob, d, 8),
        w_v_sc=_f32(c, n_glob, 8),
        w_sink=_bf16(c, n_glob, d, 4),
        w_o_i8=_i8(c, n_glob, 16, d),
        w_o_sc=_f32(c, n_glob, 8, d),
        q_clip=_f32(c, n_glob, 4, 8),
        rel_clip=_f32(c, n_glob, 4, 4),
        rel_bias=_bf16(c, n_glob, 16, 4),
        k_conv=_f32(c, n_glob, 8, 8),
        v_conv=_f32(c, n_glob, 8, 8),
        attn_post_conv=_f32(c, n_glob, 8, d),
        ffn_post_conv=_f32(c, n_glob, 8, d),
        ffn_norm=_f32(c, n_glob, d),
        ffn_res_query=_f32(c, n_glob, d),
        router_w=_bf16(c, n_glob, d, e_total),
        router_bias=_f32(c, n_glob, e_total),
    )
    if moe_sharding == "tp4":
        moe: W4A8TP4ExpertWeights | W4A8ExpertWeights = W4A8TP4ExpertWeights(
            w_gu_i4=_i4(c, n_layers, e_total, d, 2 * i_loc),
            w_gu_sc=_bf16(c, n_layers, e_total, 8, 2 * i_loc),
            w_dn_i4=_i4(c, n_layers, e_total, i_loc, d),
            w_dn_sc=_bf16(c, n_layers, e_total, 8, d),
        )
    else:
        e_loc = e_total // c
        moe = W4A8ExpertWeights(
            w_gate_i4=_i4(c, n_layers, e_loc, d, i_loc),
            w_gate_sc=_bf16(c, n_layers, e_loc, 8, i_loc),
            w_up_i4=_i4(c, n_layers, e_loc, d, i_loc),
            w_up_sc=_bf16(c, n_layers, e_loc, 8, i_loc),
            w_down_i4=_i4(c, n_layers, e_loc, i_loc, d),
            w_down_sc=_bf16(c, n_layers, e_loc, 8, d),
        )

    w = Inkling2WeightsV3(
        token_embd=_bf16(c, v_loc, d),
        token_embd_norm=_f32(c, d),
        output_res_query=_f32(c, d),
        output_norm=_f32(c, d),
        lm_head_i8=_i8(c, d, v_loc),
        lm_head_sc=_bf16(c, v_loc),
        swa=swa,
        glob=glob_w,
        moe=moe,
        group_size=96,
        log_scale_floor=128000,
        log_scale_alpha=0.1,
        situ_beta=1.0,
        situ_linear_beta=0.1,
        qk_clip=5.0,
        rel_clip=5.0,
        route_scale=1.0,
        final_logit_softcapping=30.0,
        unpadded_vocab_size=200058,
    )

    ds: TunedDSparkWeightsV3 | None = None
    if include_dspark:
        ds = TunedDSparkWeightsV3(
            fuse_alpha=_f32(c, 6, 8),
            dflare_norm=_f32(c, 5, d),
            attn_norm=_f32(c, 5, d),
            ffn_norm=_f32(c, 5, d),
            q_norm=_f32(c, 5, 8),
            k_norm=_f32(c, 5, 8),
            k_ctx_norm=_f32(c, 5, 8),
            w_qkv_i8=_i8(c, 5, d, 32),
            w_qkv_sc=_f32(c, 5, 32),
            w_kv_ctx_i8=_i8(c, 5, d, 16),
            w_kv_ctx_sc=_f32(c, 5, 16),
            w_o_i8=_i8(c, 5, 16, d),
            w_o_sc=_f32(c, 5, d),
            w_gate_up_i8=_i8(c, 5, d, 32),
            w_gate_up_sc=_f32(c, 5, 32),
            w_down_i8=_i8(c, 5, 16, d),
            w_down_sc=_f32(c, 5, d),
            dspark_norm=_f32(c, d),
            output_norm=_f32(c, d),
            mask_embd=_bf16(c, d),
            markov_w1=_bf16(c, v_loc * c, 16),
            joint_proj_step_w=_bf16(c, 16, 24),
            joint_proj_ctx_w=_bf16(c, 2 * d, 24),
            joint_proj_b=_f32(c, 24),
            fold_w=_bf16(c, 16, v_loc),
            fold_b=_bf16(c, v_loc),
            rope_freq_base=1_000_000.0,
            final_logit_softcapping=30.0,
            unpadded_vocab_size=200058,
        )
    return w, ds


def test_int4_nibble_pack_unpack_bit_exact_all_values_and_odd_width():
    # Exhaustive all 16x16 signed int4 pairs [-8..+7]
    vals = np.arange(-8, 8, dtype=np.int8)
    grid = np.stack(np.meshgrid(vals, vals, indexing="ij"), axis=-1).reshape(16, 32)
    x_even = jnp.asarray(grid, dtype=jnp.int4)
    packed_even = pack_int4_to_u8_jax(x_even)
    assert packed_even.dtype == jnp.uint8 and packed_even.shape == (16, 16)
    rt_even = unpack_u8_to_int4_jax(packed_even, orig_last=32)
    assert rt_even.dtype == jnp.int4
    assert bool(jnp.all(rt_even == x_even))

    # Odd last dimension
    x_odd = jnp.asarray(np.arange(-8, 7, dtype=np.int8).reshape(1, 15), dtype=jnp.int4)
    packed_odd = pack_int4_to_u8_jax(x_odd)
    assert packed_odd.shape == (1, 8)
    rt_odd = unpack_u8_to_int4_jax(packed_odd, orig_last=15)
    assert rt_odd.shape == (1, 15) and rt_odd.dtype == jnp.int4
    assert bool(jnp.all(rt_odd == x_odd))


@pytest.mark.parametrize("moe_sharding", ["tp4", "ep4"])
@pytest.mark.parametrize("include_rel_bias_rev_t", [True, False])
def test_sharded_checkpoint_save_load_bit_exact_bundled_and_chunked(
    tmp_path: Path, moe_sharding: str, include_rel_bias_rev_t: bool
):
    w_ref, ds_ref = _make_synthetic_weights(
        num_chips=4,
        moe_sharding=moe_sharding,
        include_rel_bias_rev_t=include_rel_bias_rev_t,
        include_dspark=True,
    )
    tok_src = tmp_path / "src_tokenizer.json"
    tok_src.write_text('{"version": "1.0", "model": {"vocab": {}}}', encoding="utf-8")

    ckpt_dir = tmp_path / f"ckpt_{moe_sharding}_{include_rel_bias_rev_t}"
    assert not is_sharded_checkpoint_source(str(ckpt_dir))

    # Force BOTH bundled small tensors AND multi-chunk axis-0 sliced large tensors (including tail chunk!)
    save_rep = save_sharded_checkpoint(
        w_ref,
        str(ckpt_dir),
        dspark_weights=ds_ref,
        tokenizer_path=tok_src,
        source_main="gs://test/main.gguf",
        source_dspark="gs://test/dspark.gguf",
        bundle_threshold_bytes=4096,
        max_chunk_bytes=8192,
        max_upload_workers=4,
        compute_sha256=True,
    )
    assert save_rep.format_version == CHECKPOINT_FORMAT_VERSION
    assert save_rep.num_chips == 4
    assert is_sharded_checkpoint_source(str(ckpt_dir))

    manifest = json.loads((ckpt_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest["format_version"] == CHECKPOINT_FORMAT_VERSION
    assert manifest["moe_sharding"] == moe_sharding
    storages = {t.get("storage") for t in manifest["tensors"] if t.get("present", True)}
    assert storages == {"bundle", "chunked"}, f"Expected both bundle & chunked tensors, got {storages}"

    ref_digest = compute_weights_digest(w_ref, ds_ref)
    tok_dst = tmp_path / "restored_tokenizer.json"
    w_loaded, ds_loaded, tok_out, load_rep = load_sharded_checkpoint(
        str(ckpt_dir),
        load_dspark=True,
        tokenizer_dst=tok_dst,
        max_chunk_workers=4,
        verify_sha256=True,
    )
    assert load_rep.format_version == CHECKPOINT_FORMAT_VERSION
    assert tok_out == tok_dst and tok_dst.read_text(encoding="utf-8") == tok_src.read_text(encoding="utf-8")

    parity = verify_weights_exact_parity(w_ref, w_loaded, ref_dspark=ds_ref, cand_dspark=ds_loaded)
    assert parity["exact_match"] is True
    assert compute_weights_digest(w_loaded, ds_loaded) == ref_digest

    # Verify load_dspark=False skips DSpark cleanly
    w_only, ds_none, _, _ = load_sharded_checkpoint(str(ckpt_dir), load_dspark=False)
    assert ds_none is None
    assert verify_weights_exact_parity(w_ref, w_only)["exact_match"] is True


def test_compile_cache_archive_roundtrip_and_fingerprint_check(tmp_path: Path):
    ckpt_dir = tmp_path / "ckpt_cache"
    ckpt_dir.mkdir()
    src_cache = tmp_path / "src_cache"
    (src_cache / "sub").mkdir(parents=True)
    (src_cache / "entry_a.bin").write_bytes(b"xla-executable-bytes-a" * 100)
    (src_cache / "sub" / "entry_b.bin").write_bytes(b"xla-executable-bytes-b" * 50)

    meta = upload_compile_cache_to_checkpoint(src_cache, str(ckpt_dir))
    assert (ckpt_dir / COMPILE_CACHE_ARCHIVE_NAME).is_file()
    assert meta["num_files"] == 2

    # Restores into empty destination when runtime fingerprint matches
    dst_cache = tmp_path / "dst_cache"
    assert maybe_restore_compile_cache_from_checkpoint(str(ckpt_dir), dst_cache) is True
    assert (dst_cache / "entry_a.bin").read_bytes() == (src_cache / "entry_a.bin").read_bytes()
    assert (dst_cache / "sub" / "entry_b.bin").read_bytes() == (src_cache / "sub" / "entry_b.bin").read_bytes()

    # Already-present entries aren't replaced, but unrelated local files don't block a merge.
    (dst_cache / "entry_a.bin").write_bytes(b"local")
    (dst_cache / "sub" / "entry_b.bin").unlink()
    assert maybe_restore_compile_cache_from_checkpoint(str(ckpt_dir), dst_cache) is True
    assert (dst_cache / "entry_a.bin").read_bytes() == b"local"
    assert (dst_cache / "sub" / "entry_b.bin").read_bytes() == (src_cache / "sub" / "entry_b.bin").read_bytes()
    assert maybe_restore_compile_cache_from_checkpoint(str(ckpt_dir), dst_cache) is False

    meta_file = ckpt_dir / COMPILE_CACHE_META_NAME
    meta["fingerprint"]["jax_version"] = "wrong-version"
    meta_file.write_text(json.dumps(meta))
    assert maybe_restore_compile_cache_from_checkpoint(str(ckpt_dir), tmp_path / "incompatible") is False


def test_tagged_compile_cache_per_entry_incremental_and_skips_stale_legacy_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from torad_tpu.models.inkling2_small.loader import sharded_checkpoint as checkpoint
    from torad_tpu.models.inkling2_small.loader.sharded_checkpoint import (
        count_compile_cache_entries,
        snapshot_compile_cache_keys,
    )

    prefix = str(tmp_path / "ckpt")
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "stale-legacy-cache").write_bytes(b"old-288-ctx")
    legacy = upload_compile_cache_to_checkpoint(shared, prefix)
    del legacy["entry_keys"], legacy["entries_sha256"]
    (Path(prefix) / COMPILE_CACHE_META_NAME).write_text(json.dumps(legacy))

    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "shape-a").write_bytes(b"exec-a")
    (cache / "shape-a-atime").write_bytes(b"access time")
    tag = "ctx327680-int8-d7-b32"
    first = upload_compile_cache_to_checkpoint(cache, prefix, cache_tag=tag)
    assert first["storage"] == "per_entry_v1"
    assert first["num_files"] == count_compile_cache_entries(cache) == 1
    assert snapshot_compile_cache_keys(cache) == {"shape-a"}
    # Updating -atime alone must skip re-upload cleanly.
    (cache / "shape-a-atime").write_bytes(b"new access time")
    assert upload_compile_cache_to_checkpoint(cache, prefix, cache_tag=tag) == first

    # Incremental second upload must write ONLY the newly compiled entry (not re-upload shape-a).
    written_paths: list[str] = []
    orig_write = checkpoint._write_object

    def track_write(p, rel, data, **kw):
        written_paths.append(rel)
        return orig_write(p, rel, data, **kw)

    monkeypatch.setattr(checkpoint, "_write_object", track_write)
    (cache / "shape-b").write_bytes(b"exec-b")
    second = upload_compile_cache_to_checkpoint(cache, prefix, cache_tag=tag)
    assert second["num_files"] == 2
    assert any(p.endswith("/shape-b") for p in written_paths)
    assert not any(p.endswith("/shape-a") for p in written_paths)

    # Another VM publishing shape-c merges into the tag manifest without clobbering shape-a / shape-b.
    other_vm = tmp_path / "other_vm"
    other_vm.mkdir()
    (other_vm / "shape-c").write_bytes(b"exec-c")
    merged = upload_compile_cache_to_checkpoint(other_vm, prefix, cache_tag=tag)
    assert set(merged["entry_keys"]) == {"shape-a", "shape-b", "shape-c"}

    # Tagged restore skips stale untagged legacy entries by default.
    restored = tmp_path / "restored"
    assert maybe_restore_compile_cache_from_checkpoint(prefix, restored, cache_tag=tag)
    assert snapshot_compile_cache_keys(restored) == {"shape-a", "shape-b", "shape-c"}
    assert (restored / "shape-b").read_bytes() == b"exec-b"

    # Unmatched tag must NOT pull in stale legacy tarball unless explicitly opted in.
    other = tmp_path / "other"
    assert maybe_restore_compile_cache_from_checkpoint(prefix, other, cache_tag="ctx4096-int8-d0-b4") is False
    assert snapshot_compile_cache_keys(other) == set()
    assert maybe_restore_compile_cache_from_checkpoint(
        prefix, other, cache_tag="ctx4096-int8-d0-b4", allow_legacy_fallback=True
    ) is True
    assert snapshot_compile_cache_keys(other) == {"stale-legacy-cache"}


def test_failed_tagged_publish_keeps_previous_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from torad_tpu.models.inkling2_small.loader import sharded_checkpoint as checkpoint

    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "existing-cache").write_bytes(b"available")
    prefix = str(tmp_path / "ckpt")
    tag = "same-runtime"
    upload_compile_cache_to_checkpoint(cache, prefix, cache_tag=tag)

    write_object = checkpoint._write_object

    def fail_metadata_write(prefix, name, data, **kwargs):
        if name.endswith(COMPILE_CACHE_META_NAME):
            raise OSError("transient error publishing compile-cache metadata")
        return write_object(prefix, name, data, **kwargs)

    (cache / "new-cache").write_bytes(b"unpublished")
    monkeypatch.setattr(checkpoint, "_write_object", fail_metadata_write)
    assert upload_compile_cache_to_checkpoint(cache, prefix, cache_tag=tag, allow_errors=True) == {}
    restored = tmp_path / "restored"
    assert maybe_restore_compile_cache_from_checkpoint(prefix, restored, cache_tag=tag)
    assert checkpoint.snapshot_compile_cache_keys(restored) == {"existing-cache"}


@pytest.mark.parametrize("error", [PermissionError("read-only GCS"), OSError("transient GCS error")])
def test_background_compile_cache_upload_does_not_raise(tmp_path: Path, monkeypatch, error):
    from torad_tpu.models.inkling2_small.loader import sharded_checkpoint as checkpoint

    def fail_write(*args, **kwargs):
        raise error

    (tmp_path / "entry-cache").write_bytes(b"entry")
    monkeypatch.setattr(checkpoint, "_read_small_object", lambda *args, **kwargs: b"{}")
    monkeypatch.setattr(checkpoint, "_write_object", fail_write)
    assert upload_compile_cache_to_checkpoint(tmp_path, "gs://test/ckpt", allow_errors=True) == {}
    with pytest.raises(type(error), match=str(error)):
        upload_compile_cache_to_checkpoint(tmp_path, "gs://test/ckpt")


@pytest.mark.parametrize("use_multiproc_shm", [True, False])
def test_remote_weight_reads_overlap_cache_restore_and_isolate_tensors(
    tmp_path: Path, use_multiproc_shm: bool, monkeypatch: pytest.MonkeyPatch
):
    """Cache restore overlaps remote weight reads, while chunked tensors load largest-first without HBM interleaving."""
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    import threading

    from torad_tpu.models.inkling2_small.loader import sharded_checkpoint as checkpoint

    if use_multiproc_shm:
        def reject_fallback(*args, **kwargs):
            pytest.fail("SharedMemory roundtrip unexpectedly used the threaded reader")

        monkeypatch.setattr(checkpoint, "_read_object_bytes", reject_fallback)

    w_ref, ds_ref = _make_synthetic_weights(num_chips=4, moe_sharding="tp4", include_dspark=True)
    ckpt_dir = tmp_path / "http_ckpt"
    save_sharded_checkpoint(
        w_ref,
        str(ckpt_dir),
        dspark_weights=ds_ref,
        bundle_threshold_bytes=4096,
        max_chunk_bytes=8192,
        max_upload_workers=4,
        compute_sha256=True,
    )

    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "executable-cache").write_bytes(b"warm")
    upload_compile_cache_to_checkpoint(cache, str(ckpt_dir))
    manifest = json.loads((ckpt_dir / MANIFEST_FILENAME).read_bytes())
    ordered_chunked = sorted(
        (m for m in manifest["tensors"] if m.get("storage") == "chunked"),
        key=lambda m: -int(m.get("nbytes_per_chip", 0)),
    )
    path_to_rank: dict[str, int] = {}
    for rank, m in enumerate(ordered_chunked):
        for ch in m["chunks"]:
            for obj in ch["objects"]:
                path_to_rank[str(obj["path"])] = rank

    weight_started = threading.Event()
    overlaps: dict[str, bool] = {}
    seen_ranks: list[int] = []
    seen_lock = threading.Lock()

    class _RangeHandler(SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            rel = self.path.split("?", 1)[0].lstrip("/")
            if rel == COMPILE_CACHE_META_NAME:
                overlaps["cache"] = weight_started.wait(10)
            if self.headers.get("Range") and rel != COMPILE_CACHE_ARCHIVE_NAME:
                weight_started.set()
                rank = path_to_rank.get(rel)
                if rank is not None:
                    with seen_lock:
                        seen_ranks.append(rank)
            fp = ckpt_dir / rel
            if not fp.is_file():
                self.send_error(404)
                return
            data = fp.read_bytes()
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                lo_s, hi_s = rng[len("bytes=") :].split("-", 1)
                lo = int(lo_s)
                hi = int(hi_s) if hi_s else len(data) - 1
                slice_b = data[lo : hi + 1]
                self.send_response(206)
                self.send_header("Content-Length", str(len(slice_b)))
                self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(data)}")
                self.end_headers()
                self.wfile.write(slice_b)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{port}"
        assert is_sharded_checkpoint_source(url)
        w_loaded, ds_loaded, _, rep = load_sharded_checkpoint(
            url,
            load_dspark=True,
            max_chunk_workers=4,
            range_workers_per_chunk=2,
            verify_sha256=True,
            use_multiproc_shm=use_multiproc_shm,
            shm_min_total_bytes=0,
            compile_cache_dir=tmp_path / "restored",
            large_tensor_isolate_bytes=0,
        )
        assert overlaps == {"cache": True}
        # Strictly non-decreasing tensor rank proves largest-first per-tensor HBM isolation
        # for tensors at or above `large_tensor_isolate_bytes`.
        assert seen_ranks and seen_ranks == sorted(seen_ranks)
        assert len(checkpoint._SLICE_UPDATE_JIT_CACHE) == 0
        assert (tmp_path / "restored" / "executable-cache").read_bytes() == b"warm"
        assert rep.total_bytes > 0
        assert verify_weights_exact_parity(w_ref, w_loaded, ref_dspark=ds_ref, cand_dspark=ds_loaded)["exact_match"]

        # Verify batched small-tensor + bundle streaming path (default 4 GiB isolate threshold)
        # preserves exact parity across both SHM (4-chip parallel H2D) and threaded readers.
        w_batched, ds_batched, _, rep_b = load_sharded_checkpoint(
            url,
            load_dspark=True,
            max_chunk_workers=4,
            range_workers_per_chunk=2,
            verify_sha256=True,
            use_multiproc_shm=use_multiproc_shm,
            shm_min_total_bytes=0,
        )
        assert len(checkpoint._SLICE_UPDATE_JIT_CACHE) == 0
        assert rep_b.total_bytes == rep.total_bytes
        assert verify_weights_exact_parity(w_ref, w_batched, ref_dspark=ds_ref, cand_dspark=ds_batched)["exact_match"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_http_checkpoint_reads_a_whole_shard_from_an_origin_that_ignores_ranges(tmp_path: Path):
    from functools import partial
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    from torad_tpu.models.inkling2_small.loader.sharded_checkpoint import _ShmParallelFetcher, _read_object_bytes

    # Cross the threaded reader's range boundary; repeating the first bytes would silently corrupt the tail.
    data = bytes(16 * 1024 * 1024) + b"unique tail"
    (tmp_path / "weights.bin").write_bytes(data)
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=tmp_path)) as srv:
        th = Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            prefix = f"http://127.0.0.1:{srv.server_port}"
            got = _read_object_bytes(prefix, "weights.bin", len(data))
            assert got[-11:] == b"unique tail"
            assert got == data
            # Whole-object placement must not accept a prefix if the manifest understates the size.
            url = prefix + "/weights.bin"
            with pytest.raises(IOError, match="size differs"):
                _read_object_bytes(prefix, "weights.bin", len(data) - 1)
            with _ShmParallelFetcher(1, len(data), range_workers=1) as reader:
                placed = []
                reader.stream_objects([(0, url, len(data), "")], lambda _, buf, n: placed.append(bytes(buf)))
                assert placed == [data]
                with pytest.raises(IOError, match="size differs"):
                    reader.stream_objects([(0, url, len(data) - 1, "")], lambda *_: None)
            # A caller explicitly asking for parallel ranges must fail rather than splice the wrong bytes.
            with pytest.raises(ValueError, match="ignored non-zero range"):
                _read_object_bytes(f"http://127.0.0.1:{srv.server_port}", "weights.bin", len(data), max_workers=2)
        finally:
            srv.shutdown()
            th.join()


def test_subchunk_plan_and_bit_exact_subchunked_int4_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Sub-chunking caps HBM scratch on 972 MiB MoE chunks and preserves bit-exact parity."""
    from torad_tpu.models.inkling2_small.loader import sharded_checkpoint as checkpoint

    # Real TPU v5p-8 Inkling 2 Small MoE chunk sizes (972.00 MiB each) -> <= 128 MiB sub-chunks
    w_gu_chunk = np.broadcast_to(np.uint8(0), (1, 128, 3456, 2304))
    s0, s1 = checkpoint._choose_subchunk_plan(w_gu_chunk)
    assert (s0, s1) == (1, 16)
    assert (w_gu_chunk.nbytes * s0 * s1) // (1 * 128) <= 128 * 1024 * 1024

    w_dn_chunk = np.broadcast_to(np.uint8(0), (2, 128, 1728, 2304))
    s0, s1 = checkpoint._choose_subchunk_plan(w_dn_chunk)
    assert (s0, s1) == (1, 32)
    assert (w_dn_chunk.nbytes * s0 * s1) // (2 * 128) <= 128 * 1024 * 1024

    # 2D bf16 embedding table must only split axis 0 (never packed/last dim)
    emb_chunk = np.broadcast_to(np.uint16(0), (201088, 1152))
    s0, s1 = checkpoint._choose_subchunk_plan(emb_chunk)
    assert s1 == 1152 and 201088 % s0 == 0 and (emb_chunk.nbytes * s0) // 201088 <= 128 * 1024 * 1024

    # Force multi-axis sub-chunking (`split_ax1=True` & `step0 < dim0`) on a real roundtrip
    w_ref, ds_ref = _make_synthetic_weights(num_chips=4, moe_sharding="tp4", include_dspark=True)
    ckpt_dir = tmp_path / "subchunk_ckpt"
    save_sharded_checkpoint(
        w_ref,
        str(ckpt_dir),
        dspark_weights=ds_ref,
        bundle_threshold_bytes=1024,
        max_chunk_bytes=65536,
        max_upload_workers=4,
        compute_sha256=True,
    )
    monkeypatch.setattr(checkpoint, "_SUBCHUNK_TARGET_BYTES", 512)
    w_loaded, ds_loaded, _, _ = load_sharded_checkpoint(
        str(ckpt_dir),
        load_dspark=True,
        verify_sha256=True,
        use_multiproc_shm=False,
    )
    assert len(checkpoint._SLICE_UPDATE_JIT_CACHE) == 0
    assert verify_weights_exact_parity(w_ref, w_loaded, ref_dspark=ds_ref, cand_dspark=ds_loaded)["exact_match"]


def test_align_u8_transfer_shape_for_w_gu_i4_and_bit_exact_roundtrip(tmp_path: Path):
    """Unaligned packed uint8 minor dims (e.g. w_gu_i4 576 % 128 != 0) reshape zero-copy to 128-lane tiles."""
    from torad_tpu.models.inkling2_small.loader import sharded_checkpoint as checkpoint

    # Real Inkling 2 Small w_gu_i4 subchunk (576 % 128 == 64) -> (1, 48, 2304, 1152) where 1152 == 9 * 128
    assert checkpoint._align_u8_transfer_shape((1, 48, 4608, 576)) == (1, 48, 2304, 1152)
    # Real w_dn_i4 subchunk (2304 == 18 * 128) is already aligned -> unchanged
    assert checkpoint._align_u8_transfer_shape((1, 96, 576, 2304)) == (1, 96, 576, 2304)
    # Odd row dim cannot fold -> unchanged
    assert checkpoint._align_u8_transfer_shape((1, 4, 17, 576)) == (1, 4, 17, 576)

    # Bit-exact unpack + dynamic_update_slice roundtrip with reshaped transfer_shape (packed last=192 -> 384)
    rng = np.random.default_rng(7)
    ref = jnp.asarray(rng.integers(-8, 8, (1, 2, 4, 16, 384), dtype=np.int8), dtype=jnp.int4)
    packed = checkpoint.pack_int4_to_u8_jax(ref[0, 0:1])  # (1, 4, 16, 192) uint8
    packed_np = np.ascontiguousarray(np.asarray(packed, dtype=np.uint8))
    t_shape = checkpoint._align_u8_transfer_shape(packed_np.shape)
    assert t_shape == (1, 4, 8, 384)  # 384 = 3 * 128, 8 = 1 * 8

    buf = jnp.zeros(ref.shape, dtype=jnp.int4)
    upd_fn = checkpoint._get_slice_update_jit(
        ref.shape, packed_np.shape, "int4", 384, split_ax1=False, transfer_shape=t_shape
    )
    buf = upd_fn(buf, jnp.asarray(packed_np.reshape(t_shape)), jnp.int32(0))
    assert bool(jnp.all(buf[0, 0] == ref[0, 0]))
    checkpoint._SLICE_UPDATE_JIT_CACHE.clear()


def test_gcs_compile_cache_cas_merges_concurrent_boots_with_immutable_blobs(tmp_path: Path, monkeypatch):
    """Concurrent GCS boots use content-addressed immutable blobs and retry 412 CAS without losing entries."""
    import hashlib
    from torad_tpu.models.inkling2_small.loader import sharded_checkpoint as checkpoint

    cache_a = tmp_path / "vm_a"
    cache_a.mkdir()
    (cache_a / "shape-a").write_bytes(b"exec-a-v1")

    prefix = "gs://fake-bucket/ckpt"
    tag = "ctx327680-int8-d7-b32"
    fp = checkpoint._runtime_compile_cache_fingerprint()
    obj_dir = checkpoint._compile_cache_object_dir(tag, fp)
    meta_rel = obj_dir + COMPILE_CACHE_META_NAME

    # Simulated GCS store with per-object integer generation.
    store: dict[str, tuple[bytes, int]] = {}
    injected_race = False

    def fake_read_gen(p: str, rel: str, *, timeout_s: float = 30.0):
        assert p == prefix
        if rel not in store:
            raise FileNotFoundError(rel)
        data, gen = store[rel]
        return data, str(gen)

    def fake_write(p: str, rel: str, data: bytes | bytearray | memoryview, *, content_type: str = "", if_generation_match=None):
        nonlocal injected_race
        assert p == prefix
        raw = bytes(data)
        cur_gen = store[rel][1] if rel in store else 0
        # Inject a concurrent VM_B commit right before VM_A's first manifest CAS write!
        if rel == meta_rel and not injected_race:
            injected_race = True
            sha_b = hashlib.sha256(b"exec-b-v1").hexdigest()
            b_path = checkpoint._compile_cache_entry_object_name(fp, "shape-b", sha_b)
            store[b_path] = (b"exec-b-v1", 1)
            concurrent_meta = {
                "format_version": checkpoint.CHECKPOINT_FORMAT_VERSION,
                "storage": checkpoint._COMPILE_CACHE_PER_ENTRY_STORAGE,
                "cache_tag": tag,
                "fingerprint": fp,
                "num_files": 1,
                "entry_keys": ["shape-b"],
                "entries": {"shape-b": {"path": b_path, "nbytes": 9, "sha256": sha_b}},
            }
            store[meta_rel] = (json.dumps(concurrent_meta).encode("utf-8"), 1)
            cur_gen = 1
        if if_generation_match is not None and str(cur_gen) != str(if_generation_match):
            raise checkpoint._GCSPreconditionFailed(f"412 on {rel}: expected {if_generation_match}, got {cur_gen}")
        store[rel] = (raw, cur_gen + 1)
        return len(raw)

    monkeypatch.setattr(checkpoint, "_read_small_object_with_generation", fake_read_gen)
    monkeypatch.setattr(checkpoint, "_write_object", fake_write)

    (cache_a / "foreign-key").write_bytes(b"other tag")
    params = {"global_kv_pages": 1536, "batch_draft_depths": {1: 7, 32: 4}}
    merged = upload_compile_cache_to_checkpoint(
        cache_a, prefix, cache_tag=tag, only_keys=["shape-a", "missing", "../unsafe"],
        static_buffer_params=params,
    )
    assert set(merged["entry_keys"]) == {"shape-a", "shape-b"}
    assert merged["uploaded_keys"] == ["shape-a"] and merged["already_present_keys"] == []
    manifest = json.loads(store[meta_rel][0])
    assert manifest["static_buffer_params"] == json.loads(json.dumps(params))
    assert manifest["fingerprint"] == fp
    assert manifest["published_at"] == merged["published_at"] > 0
    assert "uploaded_keys" not in manifest
    generation = store[meta_rel][1]
    again = upload_compile_cache_to_checkpoint(
        cache_a, prefix, cache_tag=tag, only_keys=["shape-a"], static_buffer_params=params,
    )
    assert again["already_present_keys"] == ["shape-a"] and not again["uploaded_keys"]
    assert again["published_at"] == merged["published_at"] and store[meta_rel][1] == generation
    # Blob path must be content-addressed by full sha256 (immutable!).
    sha_a = hashlib.sha256(b"exec-a-v1").hexdigest()
    assert f"/{sha_a}/shape-a" in merged["entries"]["shape-a"]["path"]


def test_incremental_restore_reports_only_checkpoint_keys(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "one").touch()
    (source / "two").touch()
    prefix = str(tmp_path / "store")
    upload_compile_cache_to_checkpoint(source, prefix, cache_tag="a", only_keys=["one"])
    second = upload_compile_cache_to_checkpoint(source, prefix, cache_tag="a", only_keys=["one", "two"])
    assert second["uploaded_keys"] == ["two"] and second["already_present_keys"] == ["one"]
    target = tmp_path / "target"
    target.mkdir()
    (target / "unrelated").touch()
    restored = set()
    assert maybe_restore_compile_cache_from_checkpoint(
        prefix, target, cache_tag="a", restored_cache_keys=restored,
    )
    assert restored == {"one", "two"}
