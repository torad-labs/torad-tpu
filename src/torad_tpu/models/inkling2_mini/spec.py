"""Architecture constants, TP=4/EP=4 sharding specs, and PyTree containers for Inkling 2 Mini."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    import jax

# ---------------------------------------------------------------------------
# Official Inkling 2 Mini Text Architecture (thinkingmachines/Inkling-2-Mini)
# ---------------------------------------------------------------------------
HIDDEN_SIZE: int = 2304
INTERMEDIATE_SIZE: int = 1152
NUM_PHYSICAL_LAYERS: int = 24
NUM_VISITS: int = 48
CORE_START: int = 6
CORE_END: int = 18
NUM_CORE_PASSES: int = 3
CONTROLLER_GATE_RANK: int = 64

NUM_ATTENTION_HEADS: int = 24
NUM_KEY_VALUE_HEADS: int = 8
HEAD_DIM: int = 128
GQA_RATIO: int = NUM_ATTENTION_HEADS // NUM_KEY_VALUE_HEADS  # 3
D_REL: int = 16
REL_EXTENT: int = 1024
SLIDING_WINDOW_SIZE: int = 1024
PAGE_SIZE: int = 1024

N_LAYERS_PER_ATTN_RES_BLOCK: int = 6
NUM_ATTN_RES_BLOCKS: int = NUM_PHYSICAL_LAYERS // N_LAYERS_PER_ATTN_RES_BLOCK  # 4
NUM_VISIT_BLOCKS: int = NUM_VISITS // N_LAYERS_PER_ATTN_RES_BLOCK  # 8

VOCAB_SIZE: int = 201024
UNPADDED_VOCAB_SIZE: int = 200058
FINAL_LOGIT_SOFTCAPPING: float = 30.0
RMS_NORM_EPS: float = 1e-6

QK_L2_CLIP_THRESHOLD: float = 22.627416997969522
REL_L2_CLIP_THRESHOLD: float = 8.0
LOG_SCALING_ALPHA: float = 0.1
LOG_SCALING_N_FLOOR: int = 8192

N_ROUTED_EXPERTS: int = 128
NUM_EXPERTS_PER_TOK: int = 8
ROUTE_SCALE: float = 8.0
MLP_GATE_SOFTCAP: float = 4.0
MLP_UP_SOFTCAP: float = 25.0

NUM_NVFP4_LAYERS: int = 20
NUM_MXFP8_LAYERS: int = 4

# ---------------------------------------------------------------------------
# 4-Chip Cloud TPU v5p-8 Sharding Geometry (TP=4 Attention/Unembed, EP=4 MoE)
# ---------------------------------------------------------------------------
V5P_NUM_CHIPS: int = 4
Q_HEADS_PER_CHIP: int = NUM_ATTENTION_HEADS // V5P_NUM_CHIPS  # 6
KV_HEADS_PER_CHIP: int = NUM_KEY_VALUE_HEADS // V5P_NUM_CHIPS  # 2
EXPERTS_PER_CHIP: int = N_ROUTED_EXPERTS // V5P_NUM_CHIPS  # 32
VOCAB_PER_CHIP: int = VOCAB_SIZE // V5P_NUM_CHIPS  # 50256
LOCAL_Q_DIM: int = Q_HEADS_PER_CHIP * HEAD_DIM  # 768
LOCAL_KV_DIM: int = KV_HEADS_PER_CHIP * HEAD_DIM  # 256
LOCAL_R_DIM: int = Q_HEADS_PER_CHIP * D_REL  # 96
LOCAL_DYN_CONV_DIM: int = KV_HEADS_PER_CHIP * 4  # 8

# 128-lane-aligned per-chip packed projection widths for TPU v5p Dual-TC MXU kernels
MINI_LOCAL_QKVGRS_COLS: int = 2176   # [q(768), gate(768), r(96)+sink(6)+pad(26)=128, k(256), v(256)]
MINI_GLOBAL_QRGS_COLS: int = 1664    # [q(768), gate(768), r(96)+sink(6)+pad(26)=128]
MINI_GLOBAL_KV_DYN_COLS: int = 384   # [kv(256), dyn(8), pad(120)]
MINI_CTRL_RANK_PAD: int = 128        # rank 64 zero-padded to 128 for native MXU lanes

# Padded NVFP4/MXFP8 dimensions aligned to TPU 128-lane / 32-sublane tiles
NVFP4_W13_K_PACKED: int = HIDDEN_SIZE // 2  # 1152 (9 * 128)
NVFP4_W13_GROUPS: int = HIDDEN_SIZE // 16  # 144
NVFP4_W13_GROUPS_PAD32: int = 160  # 5 * 32
NVFP4_W2_K_PACKED: int = INTERMEDIATE_SIZE // 2  # 576
NVFP4_W2_K_WORK_PACKED: int = 640  # 5 * 128 (K_work = 1280)
NVFP4_W2_GROUPS: int = INTERMEDIATE_SIZE // 16  # 72
NVFP4_W2_GROUPS_PAD32: int = 96  # 3 * 32

MXFP8_W13_K: int = HIDDEN_SIZE  # 2304 (18 * 128)
MXFP8_W13_GROUPS: int = HIDDEN_SIZE // 32  # 72
MXFP8_W13_GROUPS_PAD32: int = 96  # 3 * 32
MXFP8_W2_K: int = INTERMEDIATE_SIZE  # 1152 (9 * 128)
MXFP8_W2_GROUPS: int = INTERMEDIATE_SIZE // 32  # 36
MXFP8_W2_GROUPS_PAD8: int = 40  # 5 * 8 sublanes (native TPU VMEM tile alignment)
MXFP8_W2_GROUPS_PAD32: int = 64  # 2 * 32

# Physical layer classification (5 local + 1 global per 6-layer block)
LOCAL_PHYSICAL_LAYERS: tuple[int, ...] = tuple(
    i for i in range(NUM_PHYSICAL_LAYERS) if i % N_LAYERS_PER_ATTN_RES_BLOCK != 5
)  # 20 physical local layers
GLOBAL_PHYSICAL_LAYERS: tuple[int, ...] = tuple(
    i for i in range(NUM_PHYSICAL_LAYERS) if i % N_LAYERS_PER_ATTN_RES_BLOCK == 5
)  # (5, 11, 17, 23)

# Visit schedule: 48 chronological visits across 24 physical layers
VISIT_OWNERS: tuple[int, ...] = (
    *range(CORE_START),
    *tuple(range(CORE_START, CORE_END)) * NUM_CORE_PASSES,
    *range(CORE_END, NUM_PHYSICAL_LAYERS),
)
CORE_RESTART_VISITS: tuple[int, ...] = (CORE_END, CORE_END + (CORE_END - CORE_START))  # (18, 30)
CORE_END_VISIT: int = CORE_END + (CORE_END - CORE_START) * (NUM_CORE_PASSES - 1)  # 42

NUM_LOCAL_VISITS: int = 40
NUM_GLOBAL_VISITS: int = 8

# Map each physical layer i -> index within LOCAL_PHYSICAL_LAYERS or GLOBAL_PHYSICAL_LAYERS
PHYS_TO_LOCAL_IDX: dict[int, int] = {layer: idx for idx, layer in enumerate(LOCAL_PHYSICAL_LAYERS)}
PHYS_TO_GLOBAL_IDX: dict[int, int] = {layer: idx for idx, layer in enumerate(GLOBAL_PHYSICAL_LAYERS)}

# Visit block schedule: 8 visit blocks of (5 local visits + 1 global visit)
# Each tuple: (phys_block_idx, is_core_controlled, swa_visit_base, global_visit_idx, visit_base)
VISIT_BLOCK_SCHEDULE: tuple[tuple[int, bool, int, int, int], ...] = (
    (0, False, 0, 0, 0),    # Prelude:      phys 0..5,   visits 0..5
    (1, False, 5, 1, 6),    # Core pass 0a: phys 6..11,  visits 6..11
    (2, False, 10, 2, 12),  # Core pass 0b: phys 12..17, visits 12..17
    (1, True, 15, 3, 18),   # Core pass 1a: phys 6..11,  visits 18..23 (controlled)
    (2, True, 20, 4, 24),   # Core pass 1b: phys 12..17, visits 24..29 (controlled)
    (1, True, 25, 5, 30),   # Core pass 2a: phys 6..11,  visits 30..35 (controlled)
    (2, True, 30, 6, 36),   # Core pass 2b: phys 12..17, visits 36..41 (controlled)
    (3, False, 35, 7, 42),  # Coda:         phys 18..23, visits 42..47
)

# ---------------------------------------------------------------------------
# Official 3-Layer DSpark MTP Drafter Constants (mtp_config in config.json)
# ---------------------------------------------------------------------------
MTP_NUM_LAYERS: int = 3
MTP_HIDDEN_SIZE: int = 2304
MTP_INTERMEDIATE_SIZE: int = 9216
MTP_NUM_ATTENTION_HEADS: int = 24
MTP_NUM_KEY_VALUE_HEADS: int = 8
MTP_HEAD_DIM: int = 128
MTP_LOCAL_LAYER_IDS: tuple[int, ...] = (0, 2)
MTP_GLOBAL_LAYER_IDS: tuple[int, ...] = (1,)
MTP_BLOCK_SIZE: int = 8
MTP_DRAFT_DEPTH: int = MTP_BLOCK_SIZE - 1  # 7
MTP_MARKOV_RANK: int = 256
MTP_ROPE_THETA: float = 1_000_000.0
MTP_TARGET_LAYER_IDS: tuple[int, ...] = (5, 23, 41, 48)


# ---------------------------------------------------------------------------
# TP=4 / EP=4 Stacked Weight Containers
# ---------------------------------------------------------------------------
class MiniNVFP4Bank(NamedTuple):
    """Packed native NVFP4 expert weights for layers 0..19, sharded EP=4 (32 experts/chip).

    Preserves 100% bit-exact official NVFP4 weights (`0` bit mismatches, zero requantization)
    at `4.97 MiB/expert` vs `15.93 MiB/expert` BF16 (`3.21x` less HBM3 & VMEM bandwidth):
      - `w*_i4`: exact raw 4-bit E2M1 nibble `(sign << 3) | mag` in native TPU `int4` `(K, N)`
        layout (W13 columns de-interleaved into `[gate(1152), up(1152)]`).
      - `w*_sc`: exact pre-decoded signed E4M3FN scale in `bf16` `(K // 16, N)`
        (`144 = 18*8` and `72 = 9*8` sublane-aligned, zero padding).
    """

    w13_i4: jax.Array     # (20, E_loc, 2304, 2304) int4 ([gate(1152), up(1152)])
    w13_sc: jax.Array     # (20, E_loc, 144, 2304) bf16 (signed E4M3FN scale)
    w13_amax: jax.Array   # (20, E_loc) float32
    w13_denom: jax.Array  # (20,) float32
    w2_i4: jax.Array      # (20, E_loc, 1152, 2304) int4
    w2_sc: jax.Array      # (20, E_loc, 72, 2304) bf16 (signed E4M3FN scale)
    w2_amax: jax.Array    # (20, E_loc) float32
    w2_denom: jax.Array   # (20,) float32


class MiniMXFP8Bank(NamedTuple):
    """Packed native MXFP8 expert weights for layers 20..23, sharded EP=4 (32 experts/chip).

    Preserves official E4M3FN + UE8M0 weights (`8.47 MiB/expert` vs `15.93 MiB/expert` BF16, `1.88x`
    less HBM3 & VMEM bandwidth) using native TPU `v5p` `float8_e4m3fn` HBM->VMEM DMA:
      - `w*_fp8`: exact original E4M3FN codes in `(K, N)` layout (W13 de-interleaved `[gate, up]`).
      - `w*_sc`: exact UE8M0 `2^(scale - 127)` in `bf16` (`72 = 9*8` W13, `36 -> 40 = 5*8` W2).
    """

    w13_fp8: jax.Array    # (4, E_loc, 2304, 2304) float8_e4m3fn ([gate(1152), up(1152)])
    w13_sc: jax.Array     # (4, E_loc, 72, 2304) bf16
    w2_fp8: jax.Array     # (4, E_loc, 1152, 2304) float8_e4m3fn
    w2_sc: jax.Array      # (4, E_loc, 40, 2304) bf16 (rows 0..35 valid)


class MiniLocalAttentionWeights(NamedTuple):
    """Stacked TP=4 weights for the 20 physical local (SWA) layers (MXU-aligned `(K, N)` layout)."""

    attn_norm: jax.Array       # (20, 2304) bf16
    # 128-aligned [wq(768), gate(768), wr(96)+sink(6)+pad(26)=128, wk(256), wv(256)] -> (20, 4, 2304, 2176) bf16
    qkvgr_gs: jax.Array        # (20, 4, 2304, 2176) bf16 (sharded axis 1)
    wo: jax.Array              # (20, 3072, 2304) bf16 (sharded axis 1 -> 768/chip, direct (K, N))
    q_clip_scale: jax.Array    # (20, 24, 128) bf16 (sharded axis 1 -> 6/chip)
    r_clip_scale: jax.Array    # (20, 24, 16) bf16 (sharded axis 1 -> 6/chip)
    q_clip_8: jax.Array        # (20, 8, 8, 128) f32 (sharded axis 1 -> 2/chip, rows 0..2 valid)
    r_clip_8: jax.Array        # (20, 8, 8, 128) f32 (sharded axis 1 -> 2/chip, rows 0..2, cols 0..15)
    rel_proj_t: jax.Array      # (20, 1024, 16) bf16 (for prefill & BF16 SWA fallback)
    rel_bias_rev_t: jax.Array  # (20, 16, 1024) bf16 (reversed-transposed for fused SWA kernels)
    k_sconv: jax.Array         # (20, 1024, 4) bf16 (sharded axis 1 -> 256/chip, chronological)
    v_sconv: jax.Array         # (20, 1024, 4) bf16 (sharded axis 1 -> 256/chip, chronological)
    k_sconv_8: jax.Array       # (20, 8, 1024) f32 (sharded axis 2 -> 256/chip, rows 0..3 valid)
    v_sconv_8: jax.Array       # (20, 8, 1024) f32 (sharded axis 2 -> 256/chip, rows 0..3 valid)


class MiniGlobalAttentionWeights(NamedTuple):
    """Stacked TP=4 weights for the 4 physical global layers (5, 11, 17, 23) in MXU `(K, N)` layout."""

    q_norm: jax.Array          # (4, 2304) bf16
    k_norm: jax.Array          # (4, 2304) bf16
    v_norm: jax.Array          # (4, 2304) bf16
    # 128-aligned [wq(768), gate(768), wr(96)+sink(6)+pad(26)=128] -> (4, 4, 2304, 1664) bf16
    qrg_s: jax.Array           # (4, 4, 2304, 1664) bf16 (sharded axis 1)
    # 128-aligned [wk(256), k_dyn(8), pad(120)] -> (4, 4, 2304, 384) bf16
    k_wd: jax.Array            # (4, 4, 2304, 384) bf16 (sharded axis 1)
    # 128-aligned [wv(256), v_dyn(8), pad(120)] -> (4, 4, 2304, 384) bf16
    v_wd: jax.Array            # (4, 4, 2304, 384) bf16 (sharded axis 1)
    wo: jax.Array              # (4, 3072, 2304) bf16 (sharded axis 1 -> 768/chip, direct (K, N))
    q_clip_scale: jax.Array    # (4, 24, 128) bf16 (sharded axis 1 -> 6/chip)
    r_clip_scale: jax.Array    # (4, 24, 16) bf16 (sharded axis 1 -> 6/chip)
    rel_proj_t: jax.Array      # (4, 1024, 16) bf16
    k_static_w: jax.Array      # (4, 4, 1024) bf16 (sharded axis 2 -> 256/chip, current-first)
    v_static_w: jax.Array      # (4, 4, 1024) bf16 (sharded axis 2 -> 256/chip, current-first)


class MiniControllerWeights(NamedTuple):
    """Stacked loop message controller weights for core physical layers 6..17 (zero-pad native rank 64)."""

    # Streams ordered (0=attn/q, 1=k, 2=v, 3=mlp)
    msg_queries: jax.Array   # (12, 4, 2304) float32
    # Paired 128-lane-aligned down projections: pair 0 = [attn(64), k(64)], pair 1 = [v(64), mlp(64)]
    down_pairs: jax.Array    # (12, 2, 4608, 128) bf16 (zero padding waste!)
    # Native (64 = 8*8 sublanes, 4608 = 36*128 lanes) [gain(2304) | forget(2304)]
    gain_forget: jax.Array   # (12, 4, 64, 4608) bf16 (zero padding waste!)


class MiniTP4Weights(NamedTuple):
    """Complete 4-chip TP=4/EP=4 weight PyTree for Inkling 2 Mini."""

    embed: jax.Array             # (201024, 2304) bf16 (vocab sharded axis 0 -> 50256/chip)
    embed_norm: jax.Array        # (2304,) bf16
    final_norm: jax.Array        # (2304,) bf16
    unembed: jax.Array           # (201024, 2304) bf16 (vocab sharded axis 0 -> 50256/chip)
    output_query: jax.Array      # (2304,) float32

    # Per-physical-layer replicated metadata (24 layers)
    local_attn_queries: jax.Array   # (20, 2304) float32 (index 0 unused/zeros)
    global_attn_queries: jax.Array  # (4, 3, 2304) float32
    mlp_queries: jax.Array          # (24, 2304) float32
    attn_sconv: jax.Array           # (24, 2304, 4) bf16 (chronological, for prefill/CPU)
    mlp_sconv: jax.Array            # (24, 2304, 4) bf16 (chronological, for prefill/CPU)
    attn_sconv_8: jax.Array         # (24, 8, 2304) f32 (rows 0..3 valid, for post_conv_res Pallas)
    mlp_sconv_8: jax.Array          # (24, 8, 2304) f32 (rows 0..3 valid, for post_conv_res Pallas)
    mlp_norm: jax.Array             # (24, 2304) bf16
    router_w: jax.Array             # (24, 2304, 128) bf16 (direct (K, N) for mini_router_pallas)
    router_b: jax.Array             # (24, 128) float32

    local_attn: MiniLocalAttentionWeights
    global_attn: MiniGlobalAttentionWeights
    controllers: MiniControllerWeights
    nvfp4: MiniNVFP4Bank
    mxfp8: MiniMXFP8Bank


class MiniTP4KVCache(NamedTuple):
    """4-chip TP=4 KV and ShortConv pools for 48 visits (40 SWA + 8 Global).

    Matches Small's exact 5D HBM layouts so Small's Pallas SWA, Global paged,
    and in-place slot updater kernels run directly without adapters or copies:
      - Global KV pages: `(8, num_phys_pages, 2, 1024, 128)` (bf16 or int8)
      - Global KV scales: `(8, num_phys_pages, 2, 8, 128)` bf16
      - SWA KV rings: `(40, max_slots, 2, 1024, 128)` (bf16 or int8)
      - SWA KV scales: `(40, max_slots, 2, 1024)` bf16
      - SWA ring positions: `(max_slots, 1024)` int32
      - ShortConv pools padded `3 -> 4` on lag axis for zero-copy TPU alignment.
    """

    k_pages: jax.Array        # (8, num_phys_pages, 2, 1024, 128) bf16 or int8
    v_pages: jax.Array        # (8, num_phys_pages, 2, 1024, 128) bf16 or int8
    k_scales: jax.Array       # (8, num_phys_pages, 2, 8, 128) bf16
    v_scales: jax.Array       # (8, num_phys_pages, 2, 8, 128) bf16

    swa_k_ring: jax.Array     # (40, max_slots, 2, 1024, 128) bf16 or int8
    swa_v_ring: jax.Array     # (40, max_slots, 2, 1024, 128) bf16 or int8
    swa_k_sc: jax.Array       # (40, max_slots, 2, 1024) bf16
    swa_v_sc: jax.Array       # (40, max_slots, 2, 1024) bf16
    swa_ring_pos: jax.Array   # (max_slots, 1024) int32

    k_conv: jax.Array         # (48, max_slots, 4, 256) bf16 (local KV heads)
    v_conv: jax.Array         # (48, max_slots, 4, 256) bf16
    attn_conv: jax.Array      # (48, max_slots, 4, 2304) bf16
    mlp_conv: jax.Array       # (48, max_slots, 4, 2304) bf16
