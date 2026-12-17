"""4-chip TP=4 / EP=4 sharding specs and streaming checkpoint loader for Inkling 2 Mini."""

from __future__ import annotations

from collections.abc import Mapping

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from torad_tpu.models.inkling2_mini.spec import (
    CORE_END,
    CORE_START,
    GLOBAL_PHYSICAL_LAYERS,
    HIDDEN_SIZE,
    LOCAL_DYN_CONV_DIM,
    LOCAL_KV_DIM,
    LOCAL_PHYSICAL_LAYERS,
    LOCAL_Q_DIM,
    LOCAL_R_DIM,
    MINI_GLOBAL_KV_DYN_COLS,
    MINI_GLOBAL_QRGS_COLS,
    MINI_LOCAL_QKVGRS_COLS,
    MXFP8_W2_GROUPS_PAD8,
    NUM_MXFP8_LAYERS,
    NUM_NVFP4_LAYERS,
    NUM_PHYSICAL_LAYERS,
    Q_HEADS_PER_CHIP,
    V5P_NUM_CHIPS,
    MiniControllerWeights,
    MiniGlobalAttentionWeights,
    MiniLocalAttentionWeights,
    MiniMXFP8Bank,
    MiniNVFP4Bank,
    MiniTP4KVCache,
    MiniTP4Weights,
)
from torad_tpu.models.inkling2_small.loader.safetensors_stream_loader import (
    SafetensorsRepoIndex,
    _fetch_tensor_batch,
)

_STORAGE_NP = {
    "U8": np.uint8,
    "F8_E4M3": np.uint8,
    "BF16": ml_dtypes.bfloat16,
    "F32": np.float32,
}


def mini_tp4_weight_specs() -> MiniTP4Weights:
    """Return the exact `PartitionSpec` PyTree for `MiniTP4Weights` on a `('tp',)` mesh."""
    rep = P()
    sh0 = P("tp", None)
    sh1 = P(None, "tp")
    sh1_3 = P(None, "tp", None)
    sh1_4 = P(None, "tp", None, None)
    sh2_3 = P(None, None, "tp")
    return MiniTP4Weights(
        embed=sh0,
        embed_norm=rep,
        final_norm=rep,
        unembed=sh0,
        output_query=rep,
        local_attn_queries=rep,
        global_attn_queries=rep,
        mlp_queries=rep,
        attn_sconv=rep,
        mlp_sconv=rep,
        attn_sconv_8=rep,
        mlp_sconv_8=rep,
        mlp_norm=rep,
        router_w=rep,
        router_b=rep,
        local_attn=MiniLocalAttentionWeights(
            attn_norm=rep,
            qkvgr_gs=sh1_4,
            wo=sh1_3,
            q_clip_scale=sh1_3,
            r_clip_scale=sh1_3,
            q_clip_8=sh1_4,
            r_clip_8=sh1_4,
            rel_proj_t=rep,
            rel_bias_rev_t=rep,
            k_sconv=sh1_3,
            v_sconv=sh1_3,
            k_sconv_8=sh2_3,
            v_sconv_8=sh2_3,
        ),
        global_attn=MiniGlobalAttentionWeights(
            q_norm=rep,
            k_norm=rep,
            v_norm=rep,
            qrg_s=sh1_4,
            k_wd=sh1_4,
            v_wd=sh1_4,
            wo=sh1_3,
            q_clip_scale=sh1_3,
            r_clip_scale=sh1_3,
            rel_proj_t=rep,
            k_static_w=sh2_3,
            v_static_w=sh2_3,
        ),
        controllers=MiniControllerWeights(
            msg_queries=rep,
            down_pairs=rep,
            gain_forget=rep,
        ),
        nvfp4=MiniNVFP4Bank(
            w13_i4=sh1_4,
            w13_sc=sh1_4,
            w13_amax=sh1,
            w13_denom=rep,
            w2_i4=sh1_4,
            w2_sc=sh1_4,
            w2_amax=sh1,
            w2_denom=rep,
        ),
        mxfp8=MiniMXFP8Bank(
            w13_fp8=sh1_4,
            w13_sc=sh1_4,
            w2_fp8=sh1_4,
            w2_sc=sh1_4,
        ),
    )


def mini_tp4_kv_specs() -> MiniTP4KVCache:
    """Return the exact `PartitionSpec` PyTree for `MiniTP4KVCache` on a `('tp',)` mesh."""
    return MiniTP4KVCache(
        k_pages=P(None, None, "tp", None, None),
        v_pages=P(None, None, "tp", None, None),
        k_scales=P(None, None, "tp", None, None),
        v_scales=P(None, None, "tp", None, None),
        swa_k_ring=P(None, None, "tp", None, None),
        swa_v_ring=P(None, None, "tp", None, None),
        swa_k_sc=P(None, None, "tp", None),
        swa_v_sc=P(None, None, "tp", None),
        swa_ring_pos=P(),
        k_conv=P(None, None, None, "tp"),
        v_conv=P(None, None, None, "tp"),
        attn_conv=P(),
        mlp_conv=P(),
    )


def _put_sharded(arr: np.ndarray | jax.Array, mesh: Mesh, spec: P) -> jax.Array:
    sharding = NamedSharding(mesh, spec)
    # Use make_array_from_callback so host RAM slices go straight to each chip
    # without staging the full global tensor on chip 0.
    np_arr = np.asarray(arr)
    return jax.make_array_from_callback(
        np_arr.shape,
        sharding,
        lambda idx: np.ascontiguousarray(np_arr[idx]),
    )


def _fuse_local_qkvgr_gs(
    wq: np.ndarray,
    wk: np.ndarray,
    wv: np.ndarray,
    wr: np.ndarray,
    gate: np.ndarray,
    sink: np.ndarray,
    n_chips: int = V5P_NUM_CHIPS,
) -> np.ndarray:
    """Build per-chip MXU `(n_chips, 2304, 2176)` = `[wq(768), gate(768), wr(96)+sink(6)+pad(26), wk(256), wv(256)]`."""
    pad_rs = np.zeros((128 - LOCAL_R_DIM - Q_HEADS_PER_CHIP, HIDDEN_SIZE), dtype=ml_dtypes.bfloat16)
    per_chip = []
    for c in range(n_chips):
        packed = np.concatenate(
            [
                wq[c * LOCAL_Q_DIM : (c + 1) * LOCAL_Q_DIM],
                gate[c * LOCAL_Q_DIM : (c + 1) * LOCAL_Q_DIM],
                wr[c * LOCAL_R_DIM : (c + 1) * LOCAL_R_DIM],
                sink[c * Q_HEADS_PER_CHIP : (c + 1) * Q_HEADS_PER_CHIP],
                pad_rs,
                wk[c * LOCAL_KV_DIM : (c + 1) * LOCAL_KV_DIM],
                wv[c * LOCAL_KV_DIM : (c + 1) * LOCAL_KV_DIM],
            ],
            axis=0,
        )
        assert packed.shape == (MINI_LOCAL_QKVGRS_COLS, HIDDEN_SIZE)
        per_chip.append(np.ascontiguousarray(packed.T))
    return np.stack(per_chip, axis=0)


def _fuse_global_qrg_s(
    wq: np.ndarray,
    wr: np.ndarray,
    gate: np.ndarray,
    sink: np.ndarray,
    n_chips: int = V5P_NUM_CHIPS,
) -> np.ndarray:
    """Build per-chip MXU `(n_chips, 2304, 1664)` = `[wq(768), gate(768), wr(96)+sink(6)+pad(26)]`."""
    pad_rs = np.zeros((128 - LOCAL_R_DIM - Q_HEADS_PER_CHIP, HIDDEN_SIZE), dtype=ml_dtypes.bfloat16)
    per_chip = []
    for c in range(n_chips):
        packed = np.concatenate(
            [
                wq[c * LOCAL_Q_DIM : (c + 1) * LOCAL_Q_DIM],
                gate[c * LOCAL_Q_DIM : (c + 1) * LOCAL_Q_DIM],
                wr[c * LOCAL_R_DIM : (c + 1) * LOCAL_R_DIM],
                sink[c * Q_HEADS_PER_CHIP : (c + 1) * Q_HEADS_PER_CHIP],
                pad_rs,
            ],
            axis=0,
        )
        assert packed.shape == (MINI_GLOBAL_QRGS_COLS, HIDDEN_SIZE)
        per_chip.append(np.ascontiguousarray(packed.T))
    return np.stack(per_chip, axis=0)


def _fuse_global_kv_wd(
    w_kv: np.ndarray,
    w_dyn: np.ndarray,
    n_chips: int = V5P_NUM_CHIPS,
) -> np.ndarray:
    """Build per-chip MXU `(n_chips, 2304, 384)` = `[w_kv(256), w_dyn(8), pad(120)]`."""
    pad_kv = np.zeros(
        (MINI_GLOBAL_KV_DYN_COLS - LOCAL_KV_DIM - LOCAL_DYN_CONV_DIM, HIDDEN_SIZE),
        dtype=ml_dtypes.bfloat16,
    )
    per_chip = []
    for c in range(n_chips):
        packed = np.concatenate(
            [
                w_kv[c * LOCAL_KV_DIM : (c + 1) * LOCAL_KV_DIM],
                w_dyn[c * LOCAL_DYN_CONV_DIM : (c + 1) * LOCAL_DYN_CONV_DIM],
                pad_kv,
            ],
            axis=0,
        )
        assert packed.shape == (MINI_GLOBAL_KV_DYN_COLS, HIDDEN_SIZE)
        per_chip.append(np.ascontiguousarray(packed.T))
    return np.stack(per_chip, axis=0)


def _pad_sconv_8(w_c4: np.ndarray) -> np.ndarray:
    """Pad `(C, 4)` bf16 chronological ShortConv weights -> `(8, C)` f32 for Pallas kernels."""
    w4 = np.asarray(w_c4, dtype=np.float32).T  # (4, C)
    return np.pad(w4, ((0, 4), (0, 0)), mode="constant")


def _pad_q_clip_8(qc: np.ndarray) -> np.ndarray:
    """Pack `(24, 128)` Q clip scales -> `(8, 8, 128)` f32 (8 KV heads, rows 0..2 valid)."""
    q3 = np.asarray(qc, dtype=np.float32).reshape(8, 3, 128)
    return np.pad(q3, ((0, 0), (0, 5), (0, 0)), mode="constant")


def _pad_r_clip_8(rc: np.ndarray) -> np.ndarray:
    """Pack `(24, 16)` Rel clip scales -> `(8, 8, 128)` f32 (8 KV heads, rows 0..2, cols 0..15)."""
    r3 = np.asarray(rc, dtype=np.float32).reshape(8, 3, 16)
    return np.pad(r3, ((0, 0), (0, 5), (0, 112)), mode="constant")


def _pack_ctrl_down_pair(w_a_64_2d: np.ndarray, w_b_64_2d: np.ndarray) -> np.ndarray:
    """Pair two `(64, 4608)` down projections -> `(4608, 128)` bf16 with zero padding waste."""
    return np.ascontiguousarray(np.concatenate([w_a_64_2d, w_b_64_2d], axis=0).T)


def _pack_ctrl_gf(gain: np.ndarray, forget: np.ndarray) -> np.ndarray:
    """Pre-transpose `[gain(2304, 64); forget(2304, 64)]` -> native `(64, 4608)` bf16 (zero padding)."""
    return np.ascontiguousarray(np.concatenate([gain, forget], axis=0).T)


def pack_nvfp4_layer_jax(
    codes: jax.Array,
    scales: jax.Array,
    *,
    is_w13: bool,
) -> tuple[jax.Array, jax.Array]:
    """Pack raw official NVFP4 `(E, N, K//2)` + `(E, N, K//16)` uint8 -> bit-exact `(w_i4, w_sc)`.

    Zero requantization (`0` bit mismatches across all 4,096 `(code, scale)` pairs, including `-0.0`):
      - `w_i4`: raw E2M1 4-bit nibble `(sign << 3) | mag` stored in native TPU `int4` `(E, K, N)`.
      - `w_sc`: exact `64.0 * signed_e4m3fn_scale` in `bf16` `(E, K//16, N)` (exact `+6` power-of-2
        exponent shift matching the hardware `(q_u8 << 2) & 0x9C -> float8_e4m3fn` `2^-6` unpack).
    """
    low = codes & jnp.uint8(0x0F)
    high = codes >> jnp.uint8(4)
    nib = jnp.stack([low, high], axis=-1).reshape(codes.shape[0], codes.shape[1], codes.shape[2] * 2)
    # Sign-extend bit 3 into signed int8 [-8..+7] so raw 4-bit E2M1 pattern survives exact in int4.
    q_i4 = ((nib.astype(jnp.int8) << jnp.int8(4)) >> jnp.int8(4)).astype(jnp.int4)

    sc_bf16 = (
        jax.lax.bitcast_convert_type(scales, jnp.float8_e4m3fn).astype(jnp.float32) * jnp.float32(64.0)
    ).astype(jnp.bfloat16)
    if is_w13:
        q_i4 = jnp.concatenate([q_i4[:, 0::2, :], q_i4[:, 1::2, :]], axis=1)
        sc_bf16 = jnp.concatenate([sc_bf16[:, 0::2, :], sc_bf16[:, 1::2, :]], axis=1)
    return jnp.swapaxes(q_i4, 1, 2), jnp.swapaxes(sc_bf16, 1, 2)


def pack_mxfp8_layer_jax(
    codes: jax.Array,
    scales: jax.Array,
    *,
    is_w13: bool,
) -> tuple[jax.Array, jax.Array]:
    """Pack raw official MXFP8 `(E, N, K)` + `(E, N, K//32)` uint8 -> native `(w_fp8, w_sc)`.

    Zero requantization:
      - `w_fp8`: exact original E4M3FN bits in native TPU `float8_e4m3fn` `(E, K, N)`.
      - `w_sc`: exact UE8M0 power-of-two `2^(s - 127)` in `bf16` `(E, G_pad8, N)` (`72` W13, `36->40` W2).
    """
    w_fp8 = jax.lax.bitcast_convert_type(codes, jnp.float8_e4m3fn)
    s_u16 = scales.astype(jnp.uint16)
    sc_bits = jnp.where(
        s_u16 == jnp.uint16(0),
        jnp.uint16(0x0040),
        jnp.where(s_u16 == jnp.uint16(255), jnp.uint16(0x7FC0), s_u16 << jnp.uint16(7)),
    )
    sc_bf16 = jax.lax.bitcast_convert_type(sc_bits, jnp.bfloat16)
    if is_w13:
        w_fp8 = jnp.concatenate([w_fp8[:, 0::2, :], w_fp8[:, 1::2, :]], axis=1)
        sc_bf16 = jnp.concatenate([sc_bf16[:, 0::2, :], sc_bf16[:, 1::2, :]], axis=1)
    w_fp8_kn = jnp.swapaxes(w_fp8, 1, 2)
    sc_gn = jnp.swapaxes(sc_bf16, 1, 2)
    if not is_w13 and int(sc_gn.shape[1]) < MXFP8_W2_GROUPS_PAD8:
        pad_g = MXFP8_W2_GROUPS_PAD8 - int(sc_gn.shape[1])
        sc_gn = jnp.pad(sc_gn, ((0, 0), (0, pad_g), (0, 0)))
    return w_fp8_kn, sc_gn


def _make_ep4_packers(mesh: Mesh):
    """Build 4-chip EP=4 JIT packers converting raw NVFP4/MXFP8 bytes directly to compact TPU HBM layout."""
    sh_ep = P("tp", None, None)

    def _wrap(fn):
        return jax.jit(
            jax.shard_map(
                fn,
                mesh=mesh,
                in_specs=(sh_ep, sh_ep),
                out_specs=(sh_ep, sh_ep),
                check_vma=False,
            ),
            out_shardings=(NamedSharding(mesh, sh_ep), NamedSharding(mesh, sh_ep)),
        )

    return (
        _wrap(lambda c, s: pack_nvfp4_layer_jax(c, s, is_w13=True)),
        _wrap(lambda c, s: pack_nvfp4_layer_jax(c, s, is_w13=False)),
        _wrap(lambda c, s: pack_mxfp8_layer_jax(c, s, is_w13=True)),
        _wrap(lambda c, s: pack_mxfp8_layer_jax(c, s, is_w13=False)),
    )


def pack_weights_tp4(
    raw: Mapping[str, jax.Array | np.ndarray],
    mesh: Mesh,
) -> MiniTP4Weights:
    """Pack a raw Mini checkpoint dict (same keys as `MiniModel`) into sharded `MiniTP4Weights`.

    Works on both full 24-layer checkpoints and synthetic unit-test dicts on a 4-device `('tp',)` mesh.
    """
    n_chips = mesh.shape["tp"]
    if n_chips != V5P_NUM_CHIPS:
        raise ValueError(f"Expected 4-chip ('tp',) mesh, got tp={n_chips}")

    def get(name: str, dtype=None) -> np.ndarray:
        arr = np.asarray(raw[name])
        if dtype is not None and arr.dtype != dtype:
            arr = arr.astype(dtype)
        return arr

    specs = mini_tp4_weight_specs()

    # Top-level tensors
    embed = _put_sharded(get("model.llm.embed.weight", ml_dtypes.bfloat16), mesh, specs.embed)
    embed_norm = _put_sharded(get("model.llm.embed_norm.weight", ml_dtypes.bfloat16), mesh, specs.embed_norm)
    final_norm = _put_sharded(get("model.llm.norm.weight", ml_dtypes.bfloat16), mesh, specs.final_norm)
    unembed = _put_sharded(get("model.llm.unembed.weight", ml_dtypes.bfloat16), mesh, specs.unembed)
    output_query = _put_sharded(get("model.llm.attn_res.output_query", np.float32), mesh, specs.output_query)

    # Per-layer replicated metadata
    local_aq = [np.zeros((HIDDEN_SIZE,), dtype=np.float32)]
    for i in LOCAL_PHYSICAL_LAYERS[1:]:
        local_aq.append(get(f"model.llm.attn_res.attn_queries.{i - 1}", np.float32))
    global_aq = [get(f"model.llm.attn_res.attn_queries.{i - 1}", np.float32) for i in GLOBAL_PHYSICAL_LAYERS]
    mlp_q = [get(f"model.llm.attn_res.mlp_queries.{i}", np.float32) for i in range(NUM_PHYSICAL_LAYERS)]
    attn_sconv = [
        get(f"model.llm.layers.{i}.attn_sconv.weight", ml_dtypes.bfloat16)[:, 0, :]
        for i in range(NUM_PHYSICAL_LAYERS)
    ]
    mlp_sconv = [
        get(f"model.llm.layers.{i}.mlp_sconv.weight", ml_dtypes.bfloat16)[:, 0, :]
        for i in range(NUM_PHYSICAL_LAYERS)
    ]
    attn_sconv_8 = [_pad_sconv_8(w) for w in attn_sconv]
    mlp_sconv_8 = [_pad_sconv_8(w) for w in mlp_sconv]
    mlp_norm = [get(f"model.llm.layers.{i}.mlp_norm.weight", ml_dtypes.bfloat16) for i in range(NUM_PHYSICAL_LAYERS)]
    router_w = [
        np.ascontiguousarray(get(f"model.llm.layers.{i}.mlp.gate.weight", ml_dtypes.bfloat16).T)
        for i in range(NUM_PHYSICAL_LAYERS)
    ]
    router_b = [get(f"model.llm.layers.{i}.mlp.gate.bias", np.float32) for i in range(NUM_PHYSICAL_LAYERS)]

    # Local attention weights (20 physical layers)
    loc_norm, loc_qkvgr, loc_wo, loc_qc, loc_rc = [], [], [], [], []
    loc_qc8, loc_rc8, loc_rel, loc_rel_rev, loc_ks, loc_vs, loc_ks8, loc_vs8 = [], [], [], [], [], [], [], []
    for i in LOCAL_PHYSICAL_LAYERS:
        p = f"model.llm.layers.{i}."
        loc_norm.append(get(p + "attn_norm.weight", ml_dtypes.bfloat16))
        loc_qkvgr.append(
            _fuse_local_qkvgr_gs(
                get(p + "attn.wq_du.weight", ml_dtypes.bfloat16),
                get(p + "attn.wk_dv.weight", ml_dtypes.bfloat16),
                get(p + "attn.wv_dv.weight", ml_dtypes.bfloat16),
                get(p + "attn.wr_du.weight", ml_dtypes.bfloat16),
                get(p + "attn.gate_attn.weight", ml_dtypes.bfloat16),
                get(p + "attn.attn_sink_proj.weight", ml_dtypes.bfloat16),
                n_chips=n_chips,
            )
        )
        loc_wo.append(np.ascontiguousarray(get(p + "attn.wo_ud.weight", ml_dtypes.bfloat16).T))
        qc_i = get(p + "attn.q_l2_clip.scale", ml_dtypes.bfloat16)
        rc_i = get(p + "attn.rel_l2_clip.scale", ml_dtypes.bfloat16)
        loc_qc.append(qc_i)
        loc_rc.append(rc_i)
        loc_qc8.append(_pad_q_clip_8(qc_i))
        loc_rc8.append(_pad_r_clip_8(rc_i))
        rel_raw = get(p + "attn.rel_logits_proj.proj", ml_dtypes.bfloat16)
        loc_rel.append(np.ascontiguousarray(rel_raw.T))
        loc_rel_rev.append(np.ascontiguousarray(rel_raw[:, ::-1]))
        ks_i = get(p + "attn.k_sconv.weight", ml_dtypes.bfloat16)[:, 0, :]
        vs_i = get(p + "attn.v_sconv.weight", ml_dtypes.bfloat16)[:, 0, :]
        loc_ks.append(ks_i)
        loc_vs.append(vs_i)
        loc_ks8.append(_pad_sconv_8(ks_i))
        loc_vs8.append(_pad_sconv_8(vs_i))

    # Global attention weights (4 physical layers)
    g_qn, g_kn, g_vn, g_qrg, g_kwd, g_vwd, g_wo, g_qc, g_rc, g_rel, g_ksw, g_vsw = (
        [], [], [], [], [], [], [], [], [], [], [], [],
    )
    for i in GLOBAL_PHYSICAL_LAYERS:
        p = f"model.llm.layers.{i}."
        g_qn.append(get(p + "q_input_norm.weight", ml_dtypes.bfloat16))
        g_kn.append(get(p + "k_input_norm.weight", ml_dtypes.bfloat16))
        g_vn.append(get(p + "v_input_norm.weight", ml_dtypes.bfloat16))
        g_qrg.append(
            _fuse_global_qrg_s(
                get(p + "attn.wq_du.weight", ml_dtypes.bfloat16),
                get(p + "attn.wr_du.weight", ml_dtypes.bfloat16),
                get(p + "attn.gate_attn.weight", ml_dtypes.bfloat16),
                get(p + "attn.attn_sink_proj.weight", ml_dtypes.bfloat16),
                n_chips=n_chips,
            )
        )
        g_kwd.append(
            _fuse_global_kv_wd(
                get(p + "attn.wk_dv.weight", ml_dtypes.bfloat16),
                get(p + "attn.k_sconv.weight_proj", ml_dtypes.bfloat16),
                n_chips=n_chips,
            )
        )
        g_vwd.append(
            _fuse_global_kv_wd(
                get(p + "attn.wv_dv.weight", ml_dtypes.bfloat16),
                get(p + "attn.v_sconv.weight_proj", ml_dtypes.bfloat16),
                n_chips=n_chips,
            )
        )
        g_wo.append(np.ascontiguousarray(get(p + "attn.wo_ud.weight", ml_dtypes.bfloat16).T))
        g_qc.append(get(p + "attn.q_l2_clip.scale", ml_dtypes.bfloat16))
        g_rc.append(get(p + "attn.rel_l2_clip.scale", ml_dtypes.bfloat16))
        g_rel.append(np.ascontiguousarray(get(p + "attn.rel_logits_proj.proj", ml_dtypes.bfloat16).T))
        g_ksw.append(get(p + "attn.k_sconv.static_w", ml_dtypes.bfloat16))
        g_vsw.append(get(p + "attn.v_sconv.static_w", ml_dtypes.bfloat16))

    # Core loop controllers (layers 6..17, 4 streams: attn, k, v, mlp — zero-pad native rank 64)
    q_cp = get("model.llm.middle_cycle_cross_pass_queries", np.float32)
    kv_cp = get("model.llm.middle_cycle_cross_pass_kv_queries", np.float32)
    c_mq, c_down_pairs, c_gf = [], [], []
    for i in range(CORE_START, CORE_END):
        j = 2 * (i - CORE_START)
        c_mq.append(np.stack([q_cp[j], kv_cp[j], kv_cp[j + 1], q_cp[j + 1]], axis=0))
        p = f"model.llm.layers.{i}.controllers."
        streams = ("attn", "k", "v", "mlp")
        c_down_pairs.append(
            np.stack(
                [
                    _pack_ctrl_down_pair(
                        get(f"{p}attn.down_weight", ml_dtypes.bfloat16),
                        get(f"{p}k.down_weight", ml_dtypes.bfloat16),
                    ),
                    _pack_ctrl_down_pair(
                        get(f"{p}v.down_weight", ml_dtypes.bfloat16),
                        get(f"{p}mlp.down_weight", ml_dtypes.bfloat16),
                    ),
                ],
                axis=0,
            )
        )
        c_gf.append(
            np.stack(
                [
                    _pack_ctrl_gf(
                        get(f"{p}{s}.gain_weight", ml_dtypes.bfloat16),
                        get(f"{p}{s}.forget_weight", ml_dtypes.bfloat16),
                    )
                    for s in streams
                ],
                axis=0,
            )
        )

    # Pack official NVFP4 & MXFP8 experts on device (EP=4 sharded) with zero requantization.
    pack_nv_w13, pack_nv_w2, pack_mx_w13, pack_mx_w2 = _make_ep4_packers(mesh)
    sh_ep = P("tp", None, None)
    nv_w13_i4_l, nv_w13_sc_l, nv_w13_a_l, nv_w13_d_l = [], [], [], []
    nv_w2_i4_l, nv_w2_sc_l, nv_w2_a_l, nv_w2_d_l = [], [], [], []
    for i in range(NUM_NVFP4_LAYERS):
        p = f"model.llm.layers.{i}.mlp.experts."
        c13 = _put_sharded(get(p + "w13_weight", np.uint8), mesh, sh_ep)
        s13 = _put_sharded(get(p + "w13_weight_scale", np.uint8), mesh, sh_ep)
        w13_i4, w13_sc = pack_nv_w13(c13, s13)
        nv_w13_i4_l.append(w13_i4.block_until_ready())
        nv_w13_sc_l.append(w13_sc.block_until_ready())
        del c13, s13
        c2 = _put_sharded(get(p + "w2_weight", np.uint8), mesh, sh_ep)
        s2 = _put_sharded(get(p + "w2_weight_scale", np.uint8), mesh, sh_ep)
        w2_i4, w2_sc = pack_nv_w2(c2, s2)
        nv_w2_i4_l.append(w2_i4.block_until_ready())
        nv_w2_sc_l.append(w2_sc.block_until_ready())
        del c2, s2
        nv_w13_a_l.append(_put_sharded(get(p + "w13_weight_amax", np.float32), mesh, P("tp")))
        nv_w13_d_l.append(np.float32(get(p + "w13_weight_outer_scale_denominator", np.float32).reshape(-1)[0]))
        nv_w2_a_l.append(_put_sharded(get(p + "w2_weight_amax", np.float32), mesh, P("tp")))
        nv_w2_d_l.append(np.float32(get(p + "w2_weight_outer_scale_denominator", np.float32).reshape(-1)[0]))

    mx_w13_fp8_l, mx_w13_sc_l, mx_w2_fp8_l, mx_w2_sc_l = [], [], [], []
    for i in range(NUM_NVFP4_LAYERS, NUM_NVFP4_LAYERS + NUM_MXFP8_LAYERS):
        p = f"model.llm.layers.{i}.mlp.experts."
        c13 = _put_sharded(get(p + "w13_weight", np.uint8), mesh, sh_ep)
        s13 = _put_sharded(get(p + "w13_weight_scale", np.uint8), mesh, sh_ep)
        w13_fp8, w13_sc = pack_mx_w13(c13, s13)
        mx_w13_fp8_l.append(w13_fp8.block_until_ready())
        mx_w13_sc_l.append(w13_sc.block_until_ready())
        del c13, s13
        c2 = _put_sharded(get(p + "w2_weight", np.uint8), mesh, sh_ep)
        s2 = _put_sharded(get(p + "w2_weight_scale", np.uint8), mesh, sh_ep)
        w2_fp8, w2_sc = pack_mx_w2(c2, s2)
        mx_w2_fp8_l.append(w2_fp8.block_until_ready())
        mx_w2_sc_l.append(w2_sc.block_until_ready())
        del c2, s2

    stack_ep4 = jax.jit(
        lambda xs: jnp.stack(xs, axis=0),
        out_shardings=NamedSharding(mesh, P(None, "tp", None, None)),
    )
    stack_amax = jax.jit(
        lambda xs: jnp.stack(xs, axis=0),
        out_shardings=NamedSharding(mesh, P(None, "tp")),
    )
    nv_w13_i4_stk = stack_ep4(nv_w13_i4_l).block_until_ready()
    del nv_w13_i4_l
    nv_w13_sc_stk = stack_ep4(nv_w13_sc_l).block_until_ready()
    del nv_w13_sc_l
    nv_w2_i4_stk = stack_ep4(nv_w2_i4_l).block_until_ready()
    del nv_w2_i4_l
    nv_w2_sc_stk = stack_ep4(nv_w2_sc_l).block_until_ready()
    del nv_w2_sc_l
    mx_w13_fp8_stk = stack_ep4(mx_w13_fp8_l).block_until_ready()
    del mx_w13_fp8_l
    mx_w13_sc_stk = stack_ep4(mx_w13_sc_l).block_until_ready()
    del mx_w13_sc_l
    mx_w2_fp8_stk = stack_ep4(mx_w2_fp8_l).block_until_ready()
    del mx_w2_fp8_l
    mx_w2_sc_stk = stack_ep4(mx_w2_sc_l).block_until_ready()
    del mx_w2_sc_l

    return MiniTP4Weights(
        embed=embed,
        embed_norm=embed_norm,
        final_norm=final_norm,
        unembed=unembed,
        output_query=output_query,
        local_attn_queries=_put_sharded(np.stack(local_aq, axis=0), mesh, specs.local_attn_queries),
        global_attn_queries=_put_sharded(np.stack(global_aq, axis=0), mesh, specs.global_attn_queries),
        mlp_queries=_put_sharded(np.stack(mlp_q, axis=0), mesh, specs.mlp_queries),
        attn_sconv=_put_sharded(np.stack(attn_sconv, axis=0), mesh, specs.attn_sconv),
        mlp_sconv=_put_sharded(np.stack(mlp_sconv, axis=0), mesh, specs.mlp_sconv),
        attn_sconv_8=_put_sharded(np.stack(attn_sconv_8, axis=0), mesh, specs.attn_sconv_8),
        mlp_sconv_8=_put_sharded(np.stack(mlp_sconv_8, axis=0), mesh, specs.mlp_sconv_8),
        mlp_norm=_put_sharded(np.stack(mlp_norm, axis=0), mesh, specs.mlp_norm),
        router_w=_put_sharded(np.stack(router_w, axis=0), mesh, specs.router_w),
        router_b=_put_sharded(np.stack(router_b, axis=0), mesh, specs.router_b),
        local_attn=MiniLocalAttentionWeights(
            attn_norm=_put_sharded(np.stack(loc_norm, axis=0), mesh, specs.local_attn.attn_norm),
            qkvgr_gs=_put_sharded(np.stack(loc_qkvgr, axis=0), mesh, specs.local_attn.qkvgr_gs),
            wo=_put_sharded(np.stack(loc_wo, axis=0), mesh, specs.local_attn.wo),
            q_clip_scale=_put_sharded(np.stack(loc_qc, axis=0), mesh, specs.local_attn.q_clip_scale),
            r_clip_scale=_put_sharded(np.stack(loc_rc, axis=0), mesh, specs.local_attn.r_clip_scale),
            q_clip_8=_put_sharded(np.stack(loc_qc8, axis=0), mesh, specs.local_attn.q_clip_8),
            r_clip_8=_put_sharded(np.stack(loc_rc8, axis=0), mesh, specs.local_attn.r_clip_8),
            rel_proj_t=_put_sharded(np.stack(loc_rel, axis=0), mesh, specs.local_attn.rel_proj_t),
            rel_bias_rev_t=_put_sharded(np.stack(loc_rel_rev, axis=0), mesh, specs.local_attn.rel_bias_rev_t),
            k_sconv=_put_sharded(np.stack(loc_ks, axis=0), mesh, specs.local_attn.k_sconv),
            v_sconv=_put_sharded(np.stack(loc_vs, axis=0), mesh, specs.local_attn.v_sconv),
            k_sconv_8=_put_sharded(np.stack(loc_ks8, axis=0), mesh, specs.local_attn.k_sconv_8),
            v_sconv_8=_put_sharded(np.stack(loc_vs8, axis=0), mesh, specs.local_attn.v_sconv_8),
        ),
        global_attn=MiniGlobalAttentionWeights(
            q_norm=_put_sharded(np.stack(g_qn, axis=0), mesh, specs.global_attn.q_norm),
            k_norm=_put_sharded(np.stack(g_kn, axis=0), mesh, specs.global_attn.k_norm),
            v_norm=_put_sharded(np.stack(g_vn, axis=0), mesh, specs.global_attn.v_norm),
            qrg_s=_put_sharded(np.stack(g_qrg, axis=0), mesh, specs.global_attn.qrg_s),
            k_wd=_put_sharded(np.stack(g_kwd, axis=0), mesh, specs.global_attn.k_wd),
            v_wd=_put_sharded(np.stack(g_vwd, axis=0), mesh, specs.global_attn.v_wd),
            wo=_put_sharded(np.stack(g_wo, axis=0), mesh, specs.global_attn.wo),
            q_clip_scale=_put_sharded(np.stack(g_qc, axis=0), mesh, specs.global_attn.q_clip_scale),
            r_clip_scale=_put_sharded(np.stack(g_rc, axis=0), mesh, specs.global_attn.r_clip_scale),
            rel_proj_t=_put_sharded(np.stack(g_rel, axis=0), mesh, specs.global_attn.rel_proj_t),
            k_static_w=_put_sharded(np.stack(g_ksw, axis=0), mesh, specs.global_attn.k_static_w),
            v_static_w=_put_sharded(np.stack(g_vsw, axis=0), mesh, specs.global_attn.v_static_w),
        ),
        controllers=MiniControllerWeights(
            msg_queries=_put_sharded(np.stack(c_mq, axis=0), mesh, specs.controllers.msg_queries),
            down_pairs=_put_sharded(np.stack(c_down_pairs, axis=0), mesh, specs.controllers.down_pairs),
            gain_forget=_put_sharded(np.stack(c_gf, axis=0), mesh, specs.controllers.gain_forget),
        ),
        nvfp4=MiniNVFP4Bank(
            w13_i4=nv_w13_i4_stk,
            w13_sc=nv_w13_sc_stk,
            w13_amax=stack_amax(nv_w13_a_l),
            w13_denom=_put_sharded(np.asarray(nv_w13_d_l, dtype=np.float32), mesh, specs.nvfp4.w13_denom),
            w2_i4=nv_w2_i4_stk,
            w2_sc=nv_w2_sc_stk,
            w2_amax=stack_amax(nv_w2_a_l),
            w2_denom=_put_sharded(np.asarray(nv_w2_d_l, dtype=np.float32), mesh, specs.nvfp4.w2_denom),
        ),
        mxfp8=MiniMXFP8Bank(
            w13_fp8=mx_w13_fp8_stk,
            w13_sc=mx_w13_sc_stk,
            w2_fp8=mx_w2_fp8_stk,
            w2_sc=mx_w2_sc_stk,
        ),
    )


def load_mini_tp4_from_index(
    index: SafetensorsRepoIndex,
    tensors: Mapping[str, object],
    mesh: Mesh,
) -> MiniTP4Weights:
    """Stream official Mini safetensors directly onto 4 chips (TP=4 / EP=4) without chip-0 OOM."""
    n_chips = mesh.shape["tp"]
    if n_chips != V5P_NUM_CHIPS:
        raise ValueError(f"Expected 4-chip ('tp',) mesh, got tp={n_chips}")

    def read_np(names: list[str]) -> dict[str, np.ndarray]:
        raw = _fetch_tensor_batch(index, names)
        out: dict[str, np.ndarray] = {}
        for name, buf in raw.items():
            t = tensors[name]
            out[name] = np.frombuffer(buf, dtype=_STORAGE_NP[t.dtype]).reshape(t.shape)
        return out

    specs = mini_tp4_weight_specs()

    # 1. Top-level & replicated metadata tensors (all small except embed/unembed which shard 4-way).
    top_names = [
        "model.llm.embed.weight",
        "model.llm.embed_norm.weight",
        "model.llm.norm.weight",
        "model.llm.unembed.weight",
        "model.llm.attn_res.output_query",
        "model.llm.middle_cycle_cross_pass_queries",
        "model.llm.middle_cycle_cross_pass_kv_queries",
        *(f"model.llm.attn_res.attn_queries.{i}" for i in range(NUM_PHYSICAL_LAYERS - 1)),
        *(f"model.llm.attn_res.mlp_queries.{i}" for i in range(NUM_PHYSICAL_LAYERS)),
    ]
    top = read_np(top_names)
    embed = _put_sharded(top["model.llm.embed.weight"], mesh, specs.embed)
    embed_norm = _put_sharded(top["model.llm.embed_norm.weight"], mesh, specs.embed_norm)
    final_norm = _put_sharded(top["model.llm.norm.weight"], mesh, specs.final_norm)
    unembed = _put_sharded(top["model.llm.unembed.weight"], mesh, specs.unembed)
    output_query = _put_sharded(top["model.llm.attn_res.output_query"], mesh, specs.output_query)

    local_aq = [np.zeros((HIDDEN_SIZE,), dtype=np.float32)] + [
        top[f"model.llm.attn_res.attn_queries.{i - 1}"] for i in LOCAL_PHYSICAL_LAYERS[1:]
    ]
    global_aq = [top[f"model.llm.attn_res.attn_queries.{i - 1}"] for i in GLOBAL_PHYSICAL_LAYERS]
    mlp_q = [top[f"model.llm.attn_res.mlp_queries.{i}"] for i in range(NUM_PHYSICAL_LAYERS)]
    q_cp = top["model.llm.middle_cycle_cross_pass_queries"]
    kv_cp = top["model.llm.middle_cycle_cross_pass_kv_queries"]
    del top

    # 2. Stream per-layer dense/attention/controller tensors, then shard expert banks per layer.
    attn_sconv, mlp_sconv, attn_sconv_8, mlp_sconv_8, mlp_norm, router_w, router_b = [], [], [], [], [], [], []
    loc_norm, loc_qkvgr, loc_wo, loc_qc, loc_rc = [], [], [], [], []
    loc_qc8, loc_rc8, loc_rel, loc_rel_rev, loc_ks, loc_vs, loc_ks8, loc_vs8 = [], [], [], [], [], [], [], []
    g_qn, g_kn, g_vn, g_qrg, g_kwd, g_vwd, g_wo, g_qc, g_rc, g_rel, g_ksw, g_vsw = (
        [], [], [], [], [], [], [], [], [], [], [], [],
    )
    c_mq, c_down_pairs, c_gf = [], [], []

    for i in range(NUM_PHYSICAL_LAYERS):
        p = f"model.llm.layers.{i}."
        is_local = i in LOCAL_PHYSICAL_LAYERS
        names = [
            p + "attn_sconv.weight",
            p + "mlp_sconv.weight",
            p + "mlp_norm.weight",
            p + "mlp.gate.weight",
            p + "mlp.gate.bias",
            p + "attn.wq_du.weight",
            p + "attn.wk_dv.weight",
            p + "attn.wv_dv.weight",
            p + "attn.wr_du.weight",
            p + "attn.gate_attn.weight",
            p + "attn.attn_sink_proj.weight",
            p + "attn.wo_ud.weight",
            p + "attn.q_l2_clip.scale",
            p + "attn.rel_l2_clip.scale",
            p + "attn.rel_logits_proj.proj",
        ]
        if is_local:
            names += [p + "attn_norm.weight", p + "attn.k_sconv.weight", p + "attn.v_sconv.weight"]
        else:
            names += [
                p + "q_input_norm.weight",
                p + "k_input_norm.weight",
                p + "v_input_norm.weight",
                p + "attn.k_sconv.static_w",
                p + "attn.k_sconv.weight_proj",
                p + "attn.v_sconv.static_w",
                p + "attn.v_sconv.weight_proj",
            ]
        if CORE_START <= i < CORE_END:
            for s in ("attn", "k", "v", "mlp"):
                names += [
                    f"{p}controllers.{s}.down_weight",
                    f"{p}controllers.{s}.gain_weight",
                    f"{p}controllers.{s}.forget_weight",
                ]
        ld = read_np(names)
        as_i = ld[p + "attn_sconv.weight"][:, 0, :]
        ms_i = ld[p + "mlp_sconv.weight"][:, 0, :]
        attn_sconv.append(as_i)
        mlp_sconv.append(ms_i)
        attn_sconv_8.append(_pad_sconv_8(as_i))
        mlp_sconv_8.append(_pad_sconv_8(ms_i))
        mlp_norm.append(ld[p + "mlp_norm.weight"])
        router_w.append(np.ascontiguousarray(ld[p + "mlp.gate.weight"].T))
        router_b.append(ld[p + "mlp.gate.bias"])
        if is_local:
            loc_norm.append(ld[p + "attn_norm.weight"])
            loc_qkvgr.append(
                _fuse_local_qkvgr_gs(
                    ld[p + "attn.wq_du.weight"],
                    ld[p + "attn.wk_dv.weight"],
                    ld[p + "attn.wv_dv.weight"],
                    ld[p + "attn.wr_du.weight"],
                    ld[p + "attn.gate_attn.weight"],
                    ld[p + "attn.attn_sink_proj.weight"],
                    n_chips=n_chips,
                )
            )
            loc_wo.append(np.ascontiguousarray(ld[p + "attn.wo_ud.weight"].T))
            qc_i = ld[p + "attn.q_l2_clip.scale"]
            rc_i = ld[p + "attn.rel_l2_clip.scale"]
            loc_qc.append(qc_i)
            loc_rc.append(rc_i)
            loc_qc8.append(_pad_q_clip_8(qc_i))
            loc_rc8.append(_pad_r_clip_8(rc_i))
            rel_raw = ld[p + "attn.rel_logits_proj.proj"]
            loc_rel.append(np.ascontiguousarray(rel_raw.T))
            loc_rel_rev.append(np.ascontiguousarray(rel_raw[:, ::-1]))
            ks_i = ld[p + "attn.k_sconv.weight"][:, 0, :]
            vs_i = ld[p + "attn.v_sconv.weight"][:, 0, :]
            loc_ks.append(ks_i)
            loc_vs.append(vs_i)
            loc_ks8.append(_pad_sconv_8(ks_i))
            loc_vs8.append(_pad_sconv_8(vs_i))
        else:
            g_qn.append(ld[p + "q_input_norm.weight"])
            g_kn.append(ld[p + "k_input_norm.weight"])
            g_vn.append(ld[p + "v_input_norm.weight"])
            g_qrg.append(
                _fuse_global_qrg_s(
                    ld[p + "attn.wq_du.weight"],
                    ld[p + "attn.wr_du.weight"],
                    ld[p + "attn.gate_attn.weight"],
                    ld[p + "attn.attn_sink_proj.weight"],
                    n_chips=n_chips,
                )
            )
            g_kwd.append(
                _fuse_global_kv_wd(
                    ld[p + "attn.wk_dv.weight"],
                    ld[p + "attn.k_sconv.weight_proj"],
                    n_chips=n_chips,
                )
            )
            g_vwd.append(
                _fuse_global_kv_wd(
                    ld[p + "attn.wv_dv.weight"],
                    ld[p + "attn.v_sconv.weight_proj"],
                    n_chips=n_chips,
                )
            )
            g_wo.append(np.ascontiguousarray(ld[p + "attn.wo_ud.weight"].T))
            g_qc.append(ld[p + "attn.q_l2_clip.scale"])
            g_rc.append(ld[p + "attn.rel_l2_clip.scale"])
            g_rel.append(np.ascontiguousarray(ld[p + "attn.rel_logits_proj.proj"].T))
            g_ksw.append(ld[p + "attn.k_sconv.static_w"])
            g_vsw.append(ld[p + "attn.v_sconv.static_w"])
        if CORE_START <= i < CORE_END:
            j = 2 * (i - CORE_START)
            c_mq.append(np.stack([q_cp[j], kv_cp[j], kv_cp[j + 1], q_cp[j + 1]], axis=0))
            streams = ("attn", "k", "v", "mlp")
            c_down_pairs.append(
                np.stack(
                    [
                        _pack_ctrl_down_pair(
                            ld[f"{p}controllers.attn.down_weight"],
                            ld[f"{p}controllers.k.down_weight"],
                        ),
                        _pack_ctrl_down_pair(
                            ld[f"{p}controllers.v.down_weight"],
                            ld[f"{p}controllers.mlp.down_weight"],
                        ),
                    ],
                    axis=0,
                )
            )
            c_gf.append(
                np.stack(
                    [
                        _pack_ctrl_gf(ld[f"{p}controllers.{s}.gain_weight"], ld[f"{p}controllers.{s}.forget_weight"])
                        for s in streams
                    ],
                    axis=0,
                )
            )

    # 3. Stream raw packed expert bytes one layer at a time, shard EP=4 onto TPU chips, and
    #    JIT-pack native int4 / float8_e4m3fn + bf16 scales on device (zero requantization, 3.2x smaller HBM).
    pack_nv_w13, pack_nv_w2, pack_mx_w13, pack_mx_w2 = _make_ep4_packers(mesh)
    sh_ep = P("tp", None, None)

    nv_w13_i4_l, nv_w13_sc_l, nv_w13_a_l, nv_w13_d_l = [], [], [], []
    nv_w2_i4_l, nv_w2_sc_l, nv_w2_a_l, nv_w2_d_l = [], [], [], []
    for i in range(NUM_NVFP4_LAYERS):
        p = f"model.llm.layers.{i}.mlp.experts."
        ed = read_np([
            p + "w13_weight", p + "w13_weight_scale", p + "w13_weight_amax", p + "w13_weight_outer_scale_denominator",
            p + "w2_weight", p + "w2_weight_scale", p + "w2_weight_amax", p + "w2_weight_outer_scale_denominator",
        ])
        c13 = _put_sharded(ed[p + "w13_weight"], mesh, sh_ep)
        s13 = _put_sharded(ed[p + "w13_weight_scale"], mesh, sh_ep)
        w13_i4, w13_sc = pack_nv_w13(c13, s13)
        nv_w13_i4_l.append(w13_i4.block_until_ready())
        nv_w13_sc_l.append(w13_sc.block_until_ready())
        del c13, s13
        c2 = _put_sharded(ed[p + "w2_weight"], mesh, sh_ep)
        s2 = _put_sharded(ed[p + "w2_weight_scale"], mesh, sh_ep)
        w2_i4, w2_sc = pack_nv_w2(c2, s2)
        nv_w2_i4_l.append(w2_i4.block_until_ready())
        nv_w2_sc_l.append(w2_sc.block_until_ready())
        del c2, s2
        nv_w13_a_l.append(_put_sharded(ed[p + "w13_weight_amax"], mesh, P("tp")).block_until_ready())
        nv_w13_d_l.append(np.float32(ed[p + "w13_weight_outer_scale_denominator"].reshape(-1)[0]))
        nv_w2_a_l.append(_put_sharded(ed[p + "w2_weight_amax"], mesh, P("tp")).block_until_ready())
        nv_w2_d_l.append(np.float32(ed[p + "w2_weight_outer_scale_denominator"].reshape(-1)[0]))
        del ed

    mx_w13_fp8_l, mx_w13_sc_l, mx_w2_fp8_l, mx_w2_sc_l = [], [], [], []
    for i in range(NUM_NVFP4_LAYERS, NUM_NVFP4_LAYERS + NUM_MXFP8_LAYERS):
        p = f"model.llm.layers.{i}.mlp.experts."
        ed = read_np([p + "w13_weight", p + "w13_weight_scale", p + "w2_weight", p + "w2_weight_scale"])
        c13 = _put_sharded(ed[p + "w13_weight"], mesh, sh_ep)
        s13 = _put_sharded(ed[p + "w13_weight_scale"], mesh, sh_ep)
        w13_fp8, w13_sc = pack_mx_w13(c13, s13)
        mx_w13_fp8_l.append(w13_fp8.block_until_ready())
        mx_w13_sc_l.append(w13_sc.block_until_ready())
        del c13, s13
        c2 = _put_sharded(ed[p + "w2_weight"], mesh, sh_ep)
        s2 = _put_sharded(ed[p + "w2_weight_scale"], mesh, sh_ep)
        w2_fp8, w2_sc = pack_mx_w2(c2, s2)
        mx_w2_fp8_l.append(w2_fp8.block_until_ready())
        mx_w2_sc_l.append(w2_sc.block_until_ready())
        del c2, s2
        del ed

    stack_ep4 = jax.jit(
        lambda xs: jnp.stack(xs, axis=0),
        out_shardings=NamedSharding(mesh, P(None, "tp", None, None)),
    )
    stack_amax = jax.jit(
        lambda xs: jnp.stack(xs, axis=0),
        out_shardings=NamedSharding(mesh, P(None, "tp")),
    )
    nv_w13_i4_stk = stack_ep4(nv_w13_i4_l).block_until_ready()
    del nv_w13_i4_l
    nv_w13_sc_stk = stack_ep4(nv_w13_sc_l).block_until_ready()
    del nv_w13_sc_l
    nv_w2_i4_stk = stack_ep4(nv_w2_i4_l).block_until_ready()
    del nv_w2_i4_l
    nv_w2_sc_stk = stack_ep4(nv_w2_sc_l).block_until_ready()
    del nv_w2_sc_l
    mx_w13_fp8_stk = stack_ep4(mx_w13_fp8_l).block_until_ready()
    del mx_w13_fp8_l
    mx_w13_sc_stk = stack_ep4(mx_w13_sc_l).block_until_ready()
    del mx_w13_sc_l
    mx_w2_fp8_stk = stack_ep4(mx_w2_fp8_l).block_until_ready()
    del mx_w2_fp8_l
    mx_w2_sc_stk = stack_ep4(mx_w2_sc_l).block_until_ready()
    del mx_w2_sc_l

    return MiniTP4Weights(
        embed=embed,
        embed_norm=embed_norm,
        final_norm=final_norm,
        unembed=unembed,
        output_query=output_query,
        local_attn_queries=_put_sharded(np.stack(local_aq, axis=0), mesh, specs.local_attn_queries),
        global_attn_queries=_put_sharded(np.stack(global_aq, axis=0), mesh, specs.global_attn_queries),
        mlp_queries=_put_sharded(np.stack(mlp_q, axis=0), mesh, specs.mlp_queries),
        attn_sconv=_put_sharded(np.stack(attn_sconv, axis=0), mesh, specs.attn_sconv),
        mlp_sconv=_put_sharded(np.stack(mlp_sconv, axis=0), mesh, specs.mlp_sconv),
        attn_sconv_8=_put_sharded(np.stack(attn_sconv_8, axis=0), mesh, specs.attn_sconv_8),
        mlp_sconv_8=_put_sharded(np.stack(mlp_sconv_8, axis=0), mesh, specs.mlp_sconv_8),
        mlp_norm=_put_sharded(np.stack(mlp_norm, axis=0), mesh, specs.mlp_norm),
        router_w=_put_sharded(np.stack(router_w, axis=0), mesh, specs.router_w),
        router_b=_put_sharded(np.stack(router_b, axis=0), mesh, specs.router_b),
        local_attn=MiniLocalAttentionWeights(
            attn_norm=_put_sharded(np.stack(loc_norm, axis=0), mesh, specs.local_attn.attn_norm),
            qkvgr_gs=_put_sharded(np.stack(loc_qkvgr, axis=0), mesh, specs.local_attn.qkvgr_gs),
            wo=_put_sharded(np.stack(loc_wo, axis=0), mesh, specs.local_attn.wo),
            q_clip_scale=_put_sharded(np.stack(loc_qc, axis=0), mesh, specs.local_attn.q_clip_scale),
            r_clip_scale=_put_sharded(np.stack(loc_rc, axis=0), mesh, specs.local_attn.r_clip_scale),
            q_clip_8=_put_sharded(np.stack(loc_qc8, axis=0), mesh, specs.local_attn.q_clip_8),
            r_clip_8=_put_sharded(np.stack(loc_rc8, axis=0), mesh, specs.local_attn.r_clip_8),
            rel_proj_t=_put_sharded(np.stack(loc_rel, axis=0), mesh, specs.local_attn.rel_proj_t),
            rel_bias_rev_t=_put_sharded(np.stack(loc_rel_rev, axis=0), mesh, specs.local_attn.rel_bias_rev_t),
            k_sconv=_put_sharded(np.stack(loc_ks, axis=0), mesh, specs.local_attn.k_sconv),
            v_sconv=_put_sharded(np.stack(loc_vs, axis=0), mesh, specs.local_attn.v_sconv),
            k_sconv_8=_put_sharded(np.stack(loc_ks8, axis=0), mesh, specs.local_attn.k_sconv_8),
            v_sconv_8=_put_sharded(np.stack(loc_vs8, axis=0), mesh, specs.local_attn.v_sconv_8),
        ),
        global_attn=MiniGlobalAttentionWeights(
            q_norm=_put_sharded(np.stack(g_qn, axis=0), mesh, specs.global_attn.q_norm),
            k_norm=_put_sharded(np.stack(g_kn, axis=0), mesh, specs.global_attn.k_norm),
            v_norm=_put_sharded(np.stack(g_vn, axis=0), mesh, specs.global_attn.v_norm),
            qrg_s=_put_sharded(np.stack(g_qrg, axis=0), mesh, specs.global_attn.qrg_s),
            k_wd=_put_sharded(np.stack(g_kwd, axis=0), mesh, specs.global_attn.k_wd),
            v_wd=_put_sharded(np.stack(g_vwd, axis=0), mesh, specs.global_attn.v_wd),
            wo=_put_sharded(np.stack(g_wo, axis=0), mesh, specs.global_attn.wo),
            q_clip_scale=_put_sharded(np.stack(g_qc, axis=0), mesh, specs.global_attn.q_clip_scale),
            r_clip_scale=_put_sharded(np.stack(g_rc, axis=0), mesh, specs.global_attn.r_clip_scale),
            rel_proj_t=_put_sharded(np.stack(g_rel, axis=0), mesh, specs.global_attn.rel_proj_t),
            k_static_w=_put_sharded(np.stack(g_ksw, axis=0), mesh, specs.global_attn.k_static_w),
            v_static_w=_put_sharded(np.stack(g_vsw, axis=0), mesh, specs.global_attn.v_static_w),
        ),
        controllers=MiniControllerWeights(
            msg_queries=_put_sharded(np.stack(c_mq, axis=0), mesh, specs.controllers.msg_queries),
            down_pairs=_put_sharded(np.stack(c_down_pairs, axis=0), mesh, specs.controllers.down_pairs),
            gain_forget=_put_sharded(np.stack(c_gf, axis=0), mesh, specs.controllers.gain_forget),
        ),
        nvfp4=MiniNVFP4Bank(
            w13_i4=nv_w13_i4_stk,
            w13_sc=nv_w13_sc_stk,
            w13_amax=stack_amax(nv_w13_a_l),
            w13_denom=_put_sharded(np.asarray(nv_w13_d_l, dtype=np.float32), mesh, specs.nvfp4.w13_denom),
            w2_i4=nv_w2_i4_stk,
            w2_sc=nv_w2_sc_stk,
            w2_amax=stack_amax(nv_w2_a_l),
            w2_denom=_put_sharded(np.asarray(nv_w2_d_l, dtype=np.float32), mesh, specs.nvfp4.w2_denom),
        ),
        mxfp8=MiniMXFP8Bank(
            w13_fp8=mx_w13_fp8_stk,
            w13_sc=mx_w13_sc_stk,
            w2_fp8=mx_w2_fp8_stk,
            w2_sc=mx_w2_sc_stk,
        ),
    )
