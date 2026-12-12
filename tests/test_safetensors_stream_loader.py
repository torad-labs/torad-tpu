"""Unit tests for direct Safetensors (`NVFP4` + `MXFP8` + `BF16`) -> 4-chip TPU `W4A8` converter."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np
import pytest

from torad_tpu.models.inkling2_small.loader.safetensors_stream_loader import (
    _E2M1_NP,
    _E4M3_NP,
    _bf16_u16_to_f32_np,
    _f32_to_bf16_u16_np,
    _make_moe_tp4_batch_quantizer,
    stream_convert_safetensors_to_sharded_checkpoint,
)
from torad_tpu.models.inkling2_small.loader.sharded_checkpoint import (
    compute_weights_digest,
    load_sharded_checkpoint,
    save_sharded_checkpoint,
)


def _write_safetensors_file(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> dict[str, str]:
    header: dict[str, object] = {}
    body = bytearray()
    sha_map: dict[str, str] = {}
    for name, (dtype, shape, raw) in tensors.items():
        lo = len(body)
        body.extend(raw)
        hi = len(body)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [lo, hi]}
        sha_map[name] = hashlib.sha256(raw).hexdigest()
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        fh.write(body)
    return sha_map


def test_nvfp4_and_mxfp8_dequant_and_interleaved_w13_match_reference() -> None:
    rng = np.random.default_rng(42)
    num_chips = 4
    batch_e = 4
    hidden = 192
    inter = 384
    group_size = 96
    dev = jax.devices()[0]

    # 1. NVFP4 synthetic packed weights: logical w13=(4, 768, 192), w2=(4, 192, 384)
    w13_nib = rng.integers(0, 16, size=(batch_e, 2 * inter, hidden), dtype=np.uint8)
    w13_packed = (w13_nib[..., 0::2] & 0x0F) | ((w13_nib[..., 1::2] & 0x0F) << 4)
    # Valid non-NaN E4M3 codes (exclude 0x7F and 0xFF)
    valid_e4m3 = np.array([i for i in range(256) if (i & 0x7F) != 0x7F], dtype=np.uint8)
    w13_sc = rng.choice(valid_e4m3, size=(batch_e, 2 * inter, hidden // 16))
    w13_amax = rng.uniform(0.5, 4.0, size=(batch_e,)).astype(np.float32)
    w13_den = np.array([2688.0], dtype=np.float32)

    w2_nib = rng.integers(0, 16, size=(batch_e, hidden, inter), dtype=np.uint8)
    w2_packed = (w2_nib[..., 0::2] & 0x0F) | ((w2_nib[..., 1::2] & 0x0F) << 4)
    w2_sc = rng.choice(valid_e4m3, size=(batch_e, hidden, inter // 16))
    w2_amax = rng.uniform(0.5, 4.0, size=(batch_e,)).astype(np.float32)
    w2_den = np.array([2688.0], dtype=np.float32)

    # Reference float dequant matching conversion/inkling2.py
    def _ref_nvfp4(packed, sc, amax, den):
        vals = np.empty((packed.shape[0], packed.shape[1], packed.shape[2] * 2), dtype=np.float32)
        vals[..., 0::2] = _E2M1_NP[packed & 0x0F]
        vals[..., 1::2] = _E2M1_NP[packed >> 4]
        vals.reshape(vals.shape[0], vals.shape[1], -1, 16)[:] *= _E4M3_NP[sc][..., None]
        vals *= (amax / den[0])[:, None, None]
        return vals

    w13_ref = _ref_nvfp4(w13_packed, w13_sc, w13_amax, w13_den)
    w2_ref = _ref_nvfp4(w2_packed, w2_sc, w2_amax, w2_den)

    q_nvfp4 = _make_moe_tp4_batch_quantizer("nvfp4_nearest", batch_e, inter, hidden, num_chips, group_size, dev)
    q_float = _make_moe_tp4_batch_quantizer("float", batch_e, inter, hidden, num_chips, group_size, dev)

    out_nv = q_nvfp4(w13_packed, w13_sc, w13_amax, w13_den, w2_packed, w2_sc, w2_amax, w2_den)
    out_fl = q_float(w13_ref, w2_ref)
    for a, b in zip(out_nv, out_fl):
        np.testing.assert_array_equal(a, b)

    # 2. MXFP8 synthetic packed weights (block size 32, UE8M0 scales in [120..130])
    m13_u8 = rng.choice(valid_e4m3, size=(batch_e, 2 * inter, hidden))
    m13_sc = rng.integers(120, 131, size=(batch_e, 2 * inter, hidden // 32), dtype=np.uint8)
    m2_u8 = rng.choice(valid_e4m3, size=(batch_e, hidden, inter))
    m2_sc = rng.integers(120, 131, size=(batch_e, hidden, inter // 32), dtype=np.uint8)

    def _ref_mxfp8(packed, sc):
        vals = _E4M3_NP[packed].copy()
        blk = np.ldexp(np.ones_like(sc, dtype=np.float32), sc.astype(np.int32) - 127)
        vals.reshape(vals.shape[0], vals.shape[1], -1, 32)[:] *= blk[..., None]
        return vals

    q_mx = _make_moe_tp4_batch_quantizer("mxfp8_nearest", batch_e, inter, hidden, num_chips, group_size, dev)
    out_mx = q_mx(m13_u8, m13_sc, m2_u8, m2_sc)
    out_mx_fl = q_float(_ref_mxfp8(m13_u8, m13_sc), _ref_mxfp8(m2_u8, m2_sc))
    for a, b in zip(out_mx, out_mx_fl):
        np.testing.assert_array_equal(a, b)


def test_streaming_safetensors_converter_roundtrips_bit_exact_with_sharded_loader(tmp_path: Path) -> None:
    """Verify full 2-layer (1 SWA NVFP4 + 1 Global MXFP8) streaming convert -> load -> re-save is bit-exact."""
    rng = np.random.default_rng(7)
    # Use small TP=4-compatible dimensions where every alignment rule holds:
    # hidden=4608? Use hidden=192? Wait: pack_swa_qkvgrs_np / pack_glob_qgrs_np expect 8-sublane / head dims.
    # Let's check exact head dims: num_heads=48, kv_heads=8, head_dim=128, d_rel=16, rel_extent=1024,
    # hidden=192 (divisible by 96), inter=2304 (576/chip, divisible by 96 and 64), n_experts=8, vocab=256!
    hidden = 192
    inter = 2304
    n_experts = 8
    vocab = 256
    num_layers = 2  # Layer 0 = SWA (NVFP4), Layer 1 = Global (MXFP8)

    st_dir = tmp_path / "hf_src"
    st_dir.mkdir()
    (st_dir / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")

    cfg = {
        "model_type": "inkling2",
        "text_config": {
            "hidden_size": hidden,
            "num_hidden_layers": num_layers,
            "moe_intermediate_size": inter,
            "n_routed_experts": n_experts,
            "vocab_size": vocab,
            "unpadded_vocab_size": 250,
            "local_layer_ids": [0],  # Layer 0 SWA, Layer 1 Global
            "log_scaling_n_floor": 128000,
            "log_scaling_alpha": 0.1,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "qk_l2_clip_threshold": 22.627416997969522,
            "rel_l2_clip_threshold": 8.0,
            "route_scale": 8.0,
            "final_logit_softcapping": 30.0,
        },
    }
    (st_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    qcfg = {
        "model": {
            "parameter_groups": [
                {
                    "weight_transform": "nvfp4_nearest",
                    "tensors": [
                        "model.llm.layers.0.mlp.experts.w13_weight",
                        "model.llm.layers.0.mlp.experts.w2_weight",
                    ],
                },
                {
                    "weight_transform": "mxfp8_nearest",
                    "tensors": [
                        "model.llm.layers.1.mlp.experts.w13_weight",
                        "model.llm.layers.1.mlp.experts.w2_weight",
                    ],
                },
            ]
        }
    }
    (st_dir / "hf_quant_config.json").write_text(json.dumps(qcfg), encoding="utf-8")

    def _bf16_entry(shape: tuple[int, ...]) -> tuple[str, tuple[int, ...], bytes]:
        f32 = rng.standard_normal(shape, dtype=np.float32) * 0.05
        u16 = _f32_to_bf16_u16_np(f32)
        return ("BF16", shape, u16.tobytes())

    def _f32_entry(shape: tuple[int, ...]) -> tuple[str, tuple[int, ...], bytes]:
        f32 = rng.standard_normal(shape, dtype=np.float32) * 0.05
        return ("F32", shape, f32.tobytes())

    valid_e4m3 = np.array([i for i in range(256) if (i & 0x7F) != 0x7F], dtype=np.uint8)
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {
        "model.llm.embed.weight": _bf16_entry((vocab, hidden)),
        "model.llm.embed_norm.weight": _bf16_entry((hidden,)),
        "model.llm.attn_res.output_query": _f32_entry((hidden,)),
        "model.llm.norm.weight": _bf16_entry((hidden,)),
        "model.llm.unembed.weight": _bf16_entry((vocab, hidden)),
        "model.llm.attn_res.mlp_queries.0": _f32_entry((hidden,)),
        "model.llm.attn_res.mlp_queries.1": _f32_entry((hidden,)),
        # attn_queries.0 feeds Layer 1 (Global -> shape [3, hidden])
        "model.llm.attn_res.attn_queries.0": _f32_entry((3, hidden)),
    }

    for l_idx in range(num_layers):
        p = f"model.llm.layers.{l_idx}."
        tensors[p + "attn.wq_du.weight"] = _bf16_entry((6144, hidden))
        tensors[p + "attn.gate_attn.weight"] = _bf16_entry((6144, hidden))
        tensors[p + "attn.wk_dv.weight"] = _bf16_entry((1024, hidden))
        tensors[p + "attn.wv_dv.weight"] = _bf16_entry((1024, hidden))
        tensors[p + "attn.wr_du.weight"] = _bf16_entry((768, hidden))
        tensors[p + "attn.attn_sink_proj.weight"] = _bf16_entry((48, hidden))
        tensors[p + "attn.wo_ud.weight"] = _bf16_entry((hidden, 6144))
        tensors[p + "attn.q_l2_clip.scale"] = _bf16_entry((48, 128))
        tensors[p + "attn.rel_l2_clip.scale"] = _bf16_entry((48, 16))
        tensors[p + "attn.rel_logits_proj.proj"] = _bf16_entry((16, 1024))
        tensors[p + "attn_sconv.weight"] = _bf16_entry((hidden, 1, 4))
        tensors[p + "mlp_sconv.weight"] = _bf16_entry((hidden, 1, 4))
        tensors[p + "mlp_norm.weight"] = _bf16_entry((hidden,))
        tensors[p + "mlp.gate.weight"] = _bf16_entry((n_experts, hidden))
        tensors[p + "mlp.gate.bias"] = _f32_entry((n_experts,))
        if l_idx == 0:
            tensors[p + "attn_norm.weight"] = _bf16_entry((hidden,))
            tensors[p + "attn.k_sconv.weight"] = _bf16_entry((1024, 1, 4))
            tensors[p + "attn.v_sconv.weight"] = _bf16_entry((1024, 1, 4))
            # NVFP4 experts
            w13_u8 = rng.integers(0, 256, size=(n_experts, 2 * inter, hidden // 2), dtype=np.uint8)
            w13_sc = rng.choice(valid_e4m3, size=(n_experts, 2 * inter, hidden // 16))
            w2_u8 = rng.integers(0, 256, size=(n_experts, hidden, inter // 2), dtype=np.uint8)
            w2_sc = rng.choice(valid_e4m3, size=(n_experts, hidden, inter // 16))
            tensors[p + "mlp.experts.w13_weight"] = ("U8", w13_u8.shape, w13_u8.tobytes())
            tensors[p + "mlp.experts.w13_weight_scale"] = ("F8_E4M3", w13_sc.shape, w13_sc.tobytes())
            tensors[p + "mlp.experts.w13_weight_amax"] = ("F32", (n_experts,), np.ones((n_experts,), dtype=np.float32).tobytes())
            tensors[p + "mlp.experts.w13_weight_outer_scale_denominator"] = ("F32", (1,), np.array([2688.0], dtype=np.float32).tobytes())
            tensors[p + "mlp.experts.w2_weight"] = ("U8", w2_u8.shape, w2_u8.tobytes())
            tensors[p + "mlp.experts.w2_weight_scale"] = ("F8_E4M3", w2_sc.shape, w2_sc.tobytes())
            tensors[p + "mlp.experts.w2_weight_amax"] = ("F32", (n_experts,), np.ones((n_experts,), dtype=np.float32).tobytes())
            tensors[p + "mlp.experts.w2_weight_outer_scale_denominator"] = ("F32", (1,), np.array([2688.0], dtype=np.float32).tobytes())
        else:
            tensors[p + "q_input_norm.weight"] = _bf16_entry((hidden,))
            tensors[p + "k_input_norm.weight"] = _bf16_entry((hidden,))
            tensors[p + "v_input_norm.weight"] = _bf16_entry((hidden,))
            tensors[p + "attn.k_sconv.static_w"] = _bf16_entry((4, 1024))
            tensors[p + "attn.v_sconv.static_w"] = _bf16_entry((4, 1024))
            tensors[p + "attn.k_sconv.weight_proj"] = _bf16_entry((32, hidden))
            tensors[p + "attn.v_sconv.weight_proj"] = _bf16_entry((32, hidden))
            # MXFP8 experts
            m13_u8 = rng.choice(valid_e4m3, size=(n_experts, 2 * inter, hidden))
            m13_sc = rng.integers(122, 128, size=(n_experts, 2 * inter, hidden // 32), dtype=np.uint8)
            m2_u8 = rng.choice(valid_e4m3, size=(n_experts, hidden, inter))
            m2_sc = rng.integers(122, 128, size=(n_experts, hidden, inter // 32), dtype=np.uint8)
            tensors[p + "mlp.experts.w13_weight"] = ("F8_E4M3", m13_u8.shape, m13_u8.tobytes())
            tensors[p + "mlp.experts.w13_weight_scale"] = ("U8", m13_sc.shape, m13_sc.tobytes())
            tensors[p + "mlp.experts.w2_weight"] = ("F8_E4M3", m2_u8.shape, m2_u8.tobytes())
            tensors[p + "mlp.experts.w2_weight_scale"] = ("U8", m2_sc.shape, m2_sc.tobytes())

    sha_map = _write_safetensors_file(st_dir / "model-00001-of-00001.safetensors", tensors)
    (st_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}}),
        encoding="utf-8",
    )
    (st_dir / "MANIFEST.json").write_text(
        json.dumps({"tensors": {k: {"sha256_merged": v} for k, v in sha_map.items()}}),
        encoding="utf-8",
    )

    # Force small bundle_threshold_bytes & max_chunk_bytes so chunked MoE slicing is exercised!
    out_ckpt = tmp_path / "ckpt_stream"
    stream_convert_safetensors_to_sharded_checkpoint(
        source=str(st_dir),
        dest_prefix=str(out_ckpt),
        dspark_source=None,
        mmproj_source=None,
        num_chips=4,
        group_size=96,
        exp_batch=4,
        bundle_threshold_bytes=512 * 1024,  # 512 KiB -> forces MoE into chunked slices
        max_chunk_bytes=2 * 1024 * 1024,    # 2 MiB -> forces 1-layer slices
    )

    devices = list(jax.devices())[:4]
    assert len(devices) == 4
    mesh = Mesh(np.array(devices), axis_names=("tp",))
    w1, ds1, tok1, _rep1 = load_sharded_checkpoint(str(out_ckpt), mesh=mesh, verify_sha256=True)
    digest_1 = compute_weights_digest(w1, ds1)

    # Re-save via canonical save_sharded_checkpoint and verify identical weights digest & byte-for-byte chunks!
    resaved_ckpt = tmp_path / "ckpt_resaved"
    save_sharded_checkpoint(
        w1,
        str(resaved_ckpt),
        dspark_weights=ds1,
        tokenizer_path=tok1,
        bundle_threshold_bytes=512 * 1024,
        max_chunk_bytes=2 * 1024 * 1024,
    )
    w2, ds2, _tok2, _rep2 = load_sharded_checkpoint(str(resaved_ckpt), mesh=mesh, verify_sha256=True)
    digest_2 = compute_weights_digest(w2, ds2)
    assert digest_1 == digest_2

    for c in range(4):
        assert (out_ckpt / f"chip{c}" / "bundle.bin").read_bytes() == (
            resaved_ckpt / f"chip{c}" / "bundle.bin"
        ).read_bytes()
        for f1 in sorted((out_ckpt / f"chip{c}").glob("*.bin")):
            assert f1.read_bytes() == (resaved_ckpt / f"chip{c}" / f1.name).read_bytes()

    # Verify Spot-resilient `--resume`: simulate interrupted checkpoint with static + Layer 0 MoE chunks cached
    resume_ckpt = tmp_path / "ckpt_resume"
    stream_convert_safetensors_to_sharded_checkpoint(
        source=str(st_dir),
        dest_prefix=str(resume_ckpt),
        dspark_source=None,
        mmproj_source=None,
        num_chips=4,
        group_size=96,
        exp_batch=4,
        bundle_threshold_bytes=8 * 1024,    # forces token_embd & lm_head_i8 AND all MoE leaves into chunked slices
        max_chunk_bytes=2 * 1024 * 1024,
    )
    # Delete manifest, bundles, and Layer 1 MoE chunks (`_s0001_0002.bin` / `_s0000_0002.bin` for 2-layer slices)
    (resume_ckpt / "manifest.json").unlink()
    for c in range(4):
        (resume_ckpt / f"chip{c}" / "bundle.bin").unlink()
        for p_bin in (resume_ckpt / f"chip{c}").glob("*_s0001_0002.bin"):
            p_bin.unlink()

    stream_convert_safetensors_to_sharded_checkpoint(
        source=str(st_dir),
        dest_prefix=str(resume_ckpt),
        dspark_source=None,
        mmproj_source=None,
        num_chips=4,
        group_size=96,
        exp_batch=4,
        bundle_threshold_bytes=8 * 1024,
        max_chunk_bytes=2 * 1024 * 1024,
        resume=True,
    )
    w3, ds3, _tok3, _rep3 = load_sharded_checkpoint(str(resume_ckpt), mesh=mesh, verify_sha256=True)
    assert compute_weights_digest(w3, ds3) == digest_1


def test_resume_recomputes_every_layer_of_a_partly_cached_slice() -> None:
    from torad_tpu.models.inkling2_small.loader.safetensors_stream_loader import _whole_slice_cached_layers

    slices = {"i4": [(0, 1), (1, 2), (2, 3), (3, 4)], "sc": [(0, 2), (2, 4)]}
    # A run stopped inside layer 3: its one-layer chunks are missing, the two-layer [2:4] scale slice is not.
    assert _whole_slice_cached_layers([True, True, True, False], slices) == [True, True, False, False]
    assert _whole_slice_cached_layers([True, True, True, True], slices) == [True, True, True, True]
    # Demotion follows overlapping boundaries until every slice is all-or-nothing.
    chained = {"a": [(0, 2), (2, 4), (4, 6)], "b": [(0, 1), (1, 3), (3, 5), (5, 6)]}
    assert _whole_slice_cached_layers([True, True, True, True, True, False], chained) == [False] * 6


def test_manifest_tamper_detected(tmp_path: Path) -> None:
    st_dir = tmp_path / "tamper"
    st_dir.mkdir()
    (st_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "inkling2",
                "text_config": {
                    "hidden_size": 192,
                    "num_hidden_layers": 0,
                    "moe_intermediate_size": 384,
                    "n_routed_experts": 4,
                    "vocab_size": 256,
                    "unpadded_vocab_size": 250,
                    "local_layer_ids": [],
                },
            }
        ),
        encoding="utf-8",
    )
    z_bf16 = np.zeros((256, 192), dtype=np.uint16).tobytes()
    z_1d = np.zeros((192,), dtype=np.uint16).tobytes()
    z_f32 = np.zeros((192,), dtype=np.float32).tobytes()
    tensors = {
        "model.llm.embed.weight": ("BF16", (256, 192), z_bf16),
        "model.llm.embed_norm.weight": ("BF16", (192,), z_1d),
        "model.llm.attn_res.output_query": ("F32", (192,), z_f32),
        "model.llm.norm.weight": ("BF16", (192,), z_1d),
        "model.llm.unembed.weight": ("BF16", (256, 192), z_bf16),
    }
    _write_safetensors_file(st_dir / "model.safetensors", tensors)
    (st_dir / "MANIFEST.json").write_text(
        json.dumps({"tensors": {"model.llm.embed.weight": {"sha256_merged": "0" * 64}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        stream_convert_safetensors_to_sharded_checkpoint(
            source=str(st_dir),
            dest_prefix=str(tmp_path / "out"),
            dspark_source=None,
            mmproj_source=None,
        )


def test_stock_mtp_safetensors_dspark_and_bundled_mmproj_roundtrip(tmp_path: Path) -> None:
    """Verify stock non-abliterated `mtp.safetensors` DSpark + content-addressed `mmproj` round-trip."""
    import hashlib

    from torad_tpu.models.inkling2_small.loader.sharded_checkpoint import read_checkpoint_mmproj_spec

    rng = np.random.default_rng(77)
    st_dir = tmp_path / "stock_mxfp8"
    st_dir.mkdir()

    hidden, inter, n_experts, vocab, rank = 192, 384, 4, 256, 32
    q_dim, kv_dim, dspark_inter, dspark_layers = 128, 64, 256, 2
    cfg = {
        "model_type": "inkling2",
        "text_config": {
            "hidden_size": hidden,
            "num_hidden_layers": 2,
            "moe_intermediate_size": inter,
            "n_routed_experts": n_experts,
            "vocab_size": vocab,
            "unpadded_vocab_size": 250,
            "local_layer_ids": [0],
            "final_logit_softcapping": 30.0,
        },
        "mtp_config": {
            "hidden_size": hidden,
            "num_hidden_layers": dspark_layers,
            "intermediate_size": dspark_inter,
            "markov_rank": rank,
            "rope_theta": 1_000_000.0,
        },
    }
    (st_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (st_dir / "tokenizer.json").write_text('{"version":"1.0","model":{"vocab":{}}}', encoding="utf-8")
    (st_dir / "hf_quant_config.json").write_text(
        json.dumps(
            {
                "quant_method": "inkling2",
                "model": {
                    "parameter_groups": [
                        {
                            "weight_transform": "mxfp8_nearest",
                            "tensors": [
                                f"model.llm.layers.{li}.mlp.experts.{tn}"
                                for li in range(2)
                                for tn in ("w13_weight", "w2_weight")
                            ],
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )

    def _bf16_entry(shape: tuple[int, ...], scale: float = 0.05):
        arr = rng.normal(0.0, scale, size=shape).astype(np.float32)
        u16 = _f32_to_bf16_u16_np(arr)
        return "BF16", shape, u16.tobytes()

    def _f32_entry(shape: tuple[int, ...], scale: float = 0.1):
        arr = rng.normal(0.0, scale, size=shape).astype(np.float32)
        return "F32", shape, arr.tobytes()

    valid_e4m3 = np.array([c for c in range(256) if (c & 0x7F) != 0x7F], dtype=np.uint8)
    unembed_f32 = rng.normal(0.0, 0.05, size=(vocab, hidden)).astype(np.float32)
    unembed_u16 = _f32_to_bf16_u16_np(unembed_f32)
    unembed_bf16_f32 = (unembed_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)

    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {
        "model.llm.embed.weight": _bf16_entry((vocab, hidden)),
        "model.llm.embed_norm.weight": _bf16_entry((hidden,)),
        "model.llm.attn_res.output_query": _f32_entry((hidden,)),
        "model.llm.norm.weight": _bf16_entry((hidden,)),
        "model.llm.unembed.weight": ("BF16", (vocab, hidden), unembed_u16.tobytes()),
        "model.llm.attn_res.mlp_queries.0": _f32_entry((hidden,)),
        "model.llm.attn_res.mlp_queries.1": _f32_entry((hidden,)),
        "model.llm.attn_res.attn_queries.0": _f32_entry((3, hidden)),
    }
    for l_idx in range(2):
        p = f"model.llm.layers.{l_idx}."
        tensors[p + "attn.wq_du.weight"] = _bf16_entry((6144, hidden))
        tensors[p + "attn.gate_attn.weight"] = _bf16_entry((6144, hidden))
        tensors[p + "attn.wk_dv.weight"] = _bf16_entry((1024, hidden))
        tensors[p + "attn.wv_dv.weight"] = _bf16_entry((1024, hidden))
        tensors[p + "attn.wr_du.weight"] = _bf16_entry((768, hidden))
        tensors[p + "attn.attn_sink_proj.weight"] = _bf16_entry((48, hidden))
        tensors[p + "attn.wo_ud.weight"] = _bf16_entry((hidden, 6144))
        tensors[p + "attn.q_l2_clip.scale"] = _bf16_entry((48, 128))
        tensors[p + "attn.rel_l2_clip.scale"] = _bf16_entry((48, 16))
        tensors[p + "attn.rel_logits_proj.proj"] = _bf16_entry((16, 1024))
        tensors[p + "attn_sconv.weight"] = _bf16_entry((hidden, 1, 4))
        tensors[p + "mlp_sconv.weight"] = _bf16_entry((hidden, 1, 4))
        tensors[p + "mlp_norm.weight"] = _bf16_entry((hidden,))
        tensors[p + "mlp.gate.weight"] = _bf16_entry((n_experts, hidden))
        tensors[p + "mlp.gate.bias"] = _f32_entry((n_experts,))
        if l_idx == 0:
            tensors[p + "attn_norm.weight"] = _bf16_entry((hidden,))
            tensors[p + "attn.k_sconv.weight"] = _bf16_entry((1024, 1, 4))
            tensors[p + "attn.v_sconv.weight"] = _bf16_entry((1024, 1, 4))
        else:
            tensors[p + "q_input_norm.weight"] = _bf16_entry((hidden,))
            tensors[p + "k_input_norm.weight"] = _bf16_entry((hidden,))
            tensors[p + "v_input_norm.weight"] = _bf16_entry((hidden,))
            tensors[p + "attn.k_sconv.static_w"] = _bf16_entry((4, 1024))
            tensors[p + "attn.v_sconv.static_w"] = _bf16_entry((4, 1024))
            tensors[p + "attn.k_sconv.weight_proj"] = _bf16_entry((32, hidden))
            tensors[p + "attn.v_sconv.weight_proj"] = _bf16_entry((32, hidden))
        # All layers MXFP8 (matches thinkingmachines/Inkling-2-Small-MXFP8)
        m13_u8 = rng.choice(valid_e4m3, size=(n_experts, 2 * inter, hidden))
        m13_sc = rng.integers(122, 128, size=(n_experts, 2 * inter, hidden // 32), dtype=np.uint8)
        m2_u8 = rng.choice(valid_e4m3, size=(n_experts, hidden, inter))
        m2_sc = rng.integers(122, 128, size=(n_experts, hidden, inter // 32), dtype=np.uint8)
        tensors[p + "mlp.experts.w13_weight"] = ("F8_E4M3", m13_u8.shape, m13_u8.tobytes())
        tensors[p + "mlp.experts.w13_weight_scale"] = ("U8", m13_sc.shape, m13_sc.tobytes())
        tensors[p + "mlp.experts.w2_weight"] = ("F8_E4M3", m2_u8.shape, m2_u8.tobytes())
        tensors[p + "mlp.experts.w2_weight_scale"] = ("U8", m2_sc.shape, m2_sc.tobytes())

    _write_safetensors_file(st_dir / "model-00001-of-00001.safetensors", tensors)
    (st_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}}),
        encoding="utf-8",
    )

    # Stock mtp.safetensors with exact HF tensor names (no MANIFEST.json in repo!)
    ho_w_f32 = rng.normal(0.0, 0.05, size=(hidden, rank)).astype(np.float32)
    ho_w_u16 = _f32_to_bf16_u16_np(ho_w_f32)
    ho_w_bf16_f64 = (ho_w_u16.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)
    ho_b_f32 = rng.normal(0.0, 0.05, size=(hidden,)).astype(np.float32)
    ho_b_u16 = _f32_to_bf16_u16_np(ho_b_f32)
    ho_b_bf16_f64 = (ho_b_u16.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)

    mtp_tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {
        "fuse_weight": _bf16_entry((6, 8)),
        "markov_head.dflare_norm.weight": _bf16_entry((hidden,)),
        "norm.weight": _bf16_entry((hidden,)),
        "mask_embed": _bf16_entry((hidden,)),
        "markov_head.markov_w1.weight": _bf16_entry((vocab, rank)),
        "markov_head.rnn_proj.weight": _bf16_entry((3 * rank, 2 * rank + 2 * hidden)),
        "markov_head.rnn_proj.bias": _bf16_entry((3 * rank,)),
        "markov_head.hidden_out.weight": ("BF16", (hidden, rank), ho_w_u16.tobytes()),
        "markov_head.hidden_out.bias": ("BF16", (hidden,), ho_b_u16.tobytes()),
    }
    for il in range(dspark_layers):
        lp = f"layers.{il}."
        mtp_tensors[lp + "dflare_norm.weight"] = _bf16_entry((hidden,))
        mtp_tensors[lp + "input_layernorm.weight"] = _bf16_entry((hidden,))
        mtp_tensors[lp + "post_attention_layernorm.weight"] = _bf16_entry((hidden,))
        mtp_tensors[lp + "self_attn.q_norm.weight"] = _bf16_entry((128,))
        mtp_tensors[lp + "self_attn.k_norm.weight"] = _bf16_entry((128,))
        mtp_tensors[lp + "self_attn.k_norm_ctx.weight"] = _bf16_entry((128,))
        mtp_tensors[lp + "self_attn.q_proj.weight"] = _bf16_entry((q_dim, hidden))
        mtp_tensors[lp + "self_attn.k_proj.weight"] = _bf16_entry((kv_dim, hidden))
        mtp_tensors[lp + "self_attn.v_proj.weight"] = _bf16_entry((kv_dim, hidden))
        mtp_tensors[lp + "self_attn.k_proj_ctx.weight"] = _bf16_entry((kv_dim, hidden))
        mtp_tensors[lp + "self_attn.v_proj_ctx.weight"] = _bf16_entry((kv_dim, hidden))
        mtp_tensors[lp + "self_attn.o_proj.weight"] = _bf16_entry((hidden, q_dim))
        mtp_tensors[lp + "mlp.gate_proj.weight"] = _bf16_entry((dspark_inter, hidden))
        mtp_tensors[lp + "mlp.up_proj.weight"] = _bf16_entry((dspark_inter, hidden))
        mtp_tensors[lp + "mlp.down_proj.weight"] = _bf16_entry((hidden, dspark_inter))
    _write_safetensors_file(st_dir / "mtp.safetensors", mtp_tensors)

    # Stock mmproj payload (distinct from abliterated hash!)
    fake_mmproj_bytes = b"GGUF-synthetic-stock-mmproj-payload-" * 64
    fake_mmproj_sha = hashlib.sha256(fake_mmproj_bytes).hexdigest()
    fake_mmproj = tmp_path / "mmproj-F16.gguf"
    fake_mmproj.write_bytes(fake_mmproj_bytes)

    out_ckpt = tmp_path / "stock_out"
    stream_convert_safetensors_to_sharded_checkpoint(
        source=str(st_dir),
        dest_prefix=str(out_ckpt),
        dspark_source="auto",
        mmproj_source=str(fake_mmproj),
        num_chips=4,
        group_size=96,
        exp_batch=4,
    )

    manifest = json.loads((out_ckpt / "manifest.json").read_text(encoding="utf-8"))
    expected_mm_name = f"mmproj-{fake_mmproj_sha[:16]}.gguf"
    assert manifest["has_dspark"] is True
    assert manifest["mmproj_filename"] == expected_mm_name
    assert manifest["mmproj_sha256"] == fake_mmproj_sha
    assert (out_ckpt / expected_mm_name).read_bytes() == fake_mmproj_bytes
    mm_src, mm_sha = read_checkpoint_mmproj_spec(str(out_ckpt))
    assert mm_src == str((out_ckpt / expected_mm_name).resolve())
    assert mm_sha == fake_mmproj_sha

    devices = list(jax.devices())[:4]
    mesh = Mesh(np.array(devices), axis_names=("tp",))
    w_loaded, ds_loaded, tok_loaded, _ = load_sharded_checkpoint(
        str(out_ckpt), mesh=mesh, load_dspark=True, verify_sha256=True
    )
    assert ds_loaded is not None
    assert ds_loaded.w_qkv_i8.shape == (4, dspark_layers, hidden, (q_dim + 2 * kv_dim) // 4)
    assert ds_loaded.fold_w.shape == (4, rank, vocab // 4)
    assert ds_loaded.fold_b.shape == (4, vocab // 4)
    assert ds_loaded.unpadded_vocab_size == 250
    assert ds_loaded.rope_freq_base == 1_000_000.0

    # Verify exact FP64 lm_head fold on chip 0
    v_loc = vocab // 4
    want_fw0 = (unembed_bf16_f32[:v_loc].astype(np.float64) @ ho_w_bf16_f64).T.astype(np.float32)
    want_fb0 = (unembed_bf16_f32[:v_loc].astype(np.float64) @ ho_b_bf16_f64).astype(np.float32)
    np.testing.assert_allclose(
        np.asarray(ds_loaded.fold_w[0], dtype=np.float32),
        np.asarray(jnp.asarray(want_fw0, dtype=jnp.bfloat16), dtype=np.float32),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        np.asarray(ds_loaded.fold_b[0], dtype=np.float32),
        np.asarray(jnp.asarray(want_fb0, dtype=jnp.bfloat16), dtype=np.float32),
        rtol=0.0,
        atol=0.0,
    )

    # Verify Stage-2 save_sharded_checkpoint preserves bundled mmproj metadata + bytes
    out_stage2 = tmp_path / "stock_stage2"
    save_sharded_checkpoint(
        w_loaded,
        str(out_stage2),
        dspark_weights=ds_loaded,
        tokenizer_path=tok_loaded,
        mmproj_path=mm_src,
    )
    mm_src2, mm_sha2 = read_checkpoint_mmproj_spec(str(out_stage2))
    assert mm_src2 == str((out_stage2 / expected_mm_name).resolve())
    assert mm_sha2 == fake_mmproj_sha


def test_quantize_cli_stock_preset() -> None:
    from torad_tpu.models.inkling2_small.loader.mmproj_loader import (
        ABLITERATED_MMPROJ_GGUF_URL,
        OFFICIAL_MMPROJ_GGUF_URL,
    )
    from torad_tpu.models.inkling2_small.loader.safetensors_stream_loader import (
        OFFICIAL_MXFP8_HF_REPO,
        OFFICIAL_MXFP8_HF_REVISION,
        UNCENSORED_HF_REPO,
        UNCENSORED_HF_REVISION,
    )
    from tools.quantize_safetensors_to_tpu import parse_args

    stock_args = parse_args(["--stock", "--dest", "/tmp/stock_ckpt"])
    assert stock_args.source == f"{OFFICIAL_MXFP8_HF_REPO}@{OFFICIAL_MXFP8_HF_REVISION}"
    assert stock_args.dspark_url == "auto"
    assert stock_args.mmproj_url == OFFICIAL_MMPROJ_GGUF_URL

    default_args = parse_args(["--dest", "/tmp/unc_ckpt"])
    assert default_args.source == f"{UNCENSORED_HF_REPO}@{UNCENSORED_HF_REVISION}"
    assert default_args.mmproj_url == ABLITERATED_MMPROJ_GGUF_URL
