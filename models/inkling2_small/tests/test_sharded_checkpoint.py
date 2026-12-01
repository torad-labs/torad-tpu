"""Unit & roundtrip parity tests for `sharded_checkpoint.py` (pre-quantized 4-chip TPU loader)."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from models.inkling2_small.kernels.moe_w4a8 import (
    W4A8ExpertWeights,
    W4A8TP4ExpertWeights,
)
from models.inkling2_small.loader.gguf_stream_loader import (
    Inkling2WeightsV3,
    StackedGlobalDenseV3,
    StackedSWADenseV3,
    TunedDSparkWeightsV3,
)
from models.inkling2_small.loader.sharded_checkpoint import (
    CHECKPOINT_FORMAT_VERSION,
    COMPILE_CACHE_ARCHIVE_NAME,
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

    # Non-empty cache directory is left untouched
    assert maybe_restore_compile_cache_from_checkpoint(str(ckpt_dir), dst_cache) is False


def test_shm_multiproc_http_roundtrip_bit_exact(tmp_path: Path):
    """Exercise the real multi-process SharedMemory fetcher over HTTP Range requests."""
    from functools import partial
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    import threading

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

    class _RangeHandler(SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            rel = self.path.split("?", 1)[0].lstrip("/")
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
            use_multiproc_shm=True,
            shm_min_total_bytes=0,
        )
        assert rep.total_bytes > 0
        assert verify_weights_exact_parity(w_ref, w_loaded, ref_dspark=ds_ref, cand_dspark=ds_loaded)["exact_match"]
    finally:
        srv.shutdown()
        srv.server_close()
