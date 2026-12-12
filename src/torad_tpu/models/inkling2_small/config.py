"""Inkling 2 Small architecture specs and 4-chip TPU v5p (v5p-8) HBM3 budget math.

Architecture numbers match `thinkingmachines/Inkling-2-Small` (`config.json`)
and `benthecarman/Inkling-2-Small-abliterated` (revision `e4853745`).
"""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Inkling 2 Small model dimensions (from HuggingFace config.json)
# ---------------------------------------------------------------------------
HIDDEN_SIZE = 4608              # 36 * 128 (exact v5p MXU multiple)
INTERMEDIATE_SIZE = 2304        # 18 * 128 (exact v5p MXU multiple)
NUM_LAYERS = 48
VOCAB_SIZE = 201024
UNPADDED_VOCAB_SIZE = 200058

# Attention (no RoPE; bounded relative position bias)
NUM_Q_HEADS = 48                # 12 per chip at TP=4
NUM_KV_HEADS = 8                # 2 per chip at TP=4
HEAD_DIM = 128
D_REL = 16
REL_EXTENT = 1024
SLIDING_WINDOW_SIZE = 1024
SCONV_KERNEL_SIZE = 4
LOG_SCALING_N_FLOOR = 128000
LOG_SCALING_ALPHA = 0.1
RMS_NORM_EPS = 1e-6
QK_L2_CLIP_THRESHOLD = 22.627416997969522  # 16 * sqrt(2)
REL_L2_CLIP_THRESHOLD = 8.0
GLOBAL_LAYER_IDS = (5, 11, 17, 23, 29, 35, 41, 47)
LOCAL_LAYER_IDS = tuple(i for i in range(NUM_LAYERS) if i not in GLOBAL_LAYER_IDS)

# Block Attention Residuals
N_LAYERS_PER_ATTN_RES_BLOCK = 6
ATTN_RES_NORMALIZE_VALUES = True

# MoE
N_ROUTED_EXPERTS = 384          # 96 per chip at EP=4
NUM_EXPERTS_PER_TOK = 8
N_SHARED_EXPERTS = 0
MLP_GATE_SOFTCAP = 4.0
MLP_UP_SOFTCAP = 25.0
ROUTE_SCALE = 8.0

# ---------------------------------------------------------------------------
# Target hardware: 4-chip TPU v5p (Cloud TPU `v5p-8`, 4 MegaCore JAX devices)
# ---------------------------------------------------------------------------
DEFAULT_TARGET = "v5p"
V5P_NUM_CHIPS = 4
V5P_HBM_GIB_PER_CHIP = 95.0     # 380 GiB HBM3 across 4 chips (all weights fit in HBM3)
V5P_HBM_GB_S_PER_CHIP = 2765.0  # 11.06 TB/s aggregate HBM3 across 4 chips
V5P_PEAK_BF16_TFLOPS_PER_CHIP = 459.0
V5P_MXU_SIZE = 128
V5P_TILE_K = 256                # 256 K-rows -> lo2 (16, N) u32, hi1 (8, N) u32, G=32 scales
V5P_QUANT_GROUP_SIZE = 32

# Per-chip shards at TP=4 / EP=4 (matches Tensor 4 head split 1:1)
Q_HEADS_PER_CHIP = NUM_Q_HEADS // V5P_NUM_CHIPS       # 12
KV_HEADS_PER_CHIP = NUM_KV_HEADS // V5P_NUM_CHIPS     # 2
EXPERTS_PER_CHIP = N_ROUTED_EXPERTS // V5P_NUM_CHIPS  # 96


@dataclass(frozen=True)
class V5P4MemoryPlan:
    """Per-chip and cluster HBM3 memory budget for Inkling 2 Small on 4x TPU v5p."""

    experts_per_chip: int
    gate_up_bpw: float
    down_bpw: float
    expert_bytes: int
    experts_hbm_gib_per_chip: float
    free_hbm_gib_per_chip: float
    free_hbm_gib_cluster: float
    expert_hbm_read_us: float

    def summary(self) -> str:
        return (
            f"4x TPU v5p (v5p-8, {V5P_HBM_GIB_PER_CHIP * V5P_NUM_CHIPS:.0f} GiB HBM3, "
            f"EP=4: {self.experts_per_chip} experts/chip/layer, TP=4: "
            f"{Q_HEADS_PER_CHIP}Q/{KV_HEADS_PER_CHIP}KV)\n"
            f"  1 expert = {self.expert_bytes / 1e6:.2f} MB "
            f"(gate+up @ {self.gate_up_bpw:.2f} bpw, down @ {self.down_bpw:.2f} bpw)\n"
            f"  Experts in HBM3/chip: {self.experts_hbm_gib_per_chip:.2f} GiB "
            f"(leaves ~{self.free_hbm_gib_per_chip:.2f} GiB/chip = "
            f"{self.free_hbm_gib_cluster:.1f} GiB cluster for KV cache + buffers)\n"
            f"  1 expert HBM3 floor:  {self.expert_hbm_read_us:.2f} us/chip "
            f"(@ {V5P_HBM_GB_S_PER_CHIP:.0f} GB/s)"
        )


def plan_v5p4_memory(
    *,
    gate_up_bpw: float = 3.5,   # TPU-native 3-bit bit-planes + G=32 bf16 scales
    down_bpw: float = 4.5,      # TPU-native 4-bit + G=32 bf16 scales (matches Q3_K_M down=Q4_K)
    non_expert_gib_per_chip: float = 4.0,
) -> V5P4MemoryPlan:
    """Compute HBM3 footprint and single-expert bandwidth floor on 4x TPU v5p."""
    gate_up_params = 2 * HIDDEN_SIZE * INTERMEDIATE_SIZE
    down_params = INTERMEDIATE_SIZE * HIDDEN_SIZE
    expert_bytes = int((gate_up_params * gate_up_bpw + down_params * down_bpw) / 8.0)

    gib = 1024**3
    experts_hbm_gib = (EXPERTS_PER_CHIP * NUM_LAYERS * expert_bytes) / gib
    free_per_chip = V5P_HBM_GIB_PER_CHIP - experts_hbm_gib - non_expert_gib_per_chip
    read_us = (expert_bytes / (V5P_HBM_GB_S_PER_CHIP * 1e9)) * 1e6

    return V5P4MemoryPlan(
        experts_per_chip=EXPERTS_PER_CHIP,
        gate_up_bpw=gate_up_bpw,
        down_bpw=down_bpw,
        expert_bytes=expert_bytes,
        experts_hbm_gib_per_chip=experts_hbm_gib,
        free_hbm_gib_per_chip=free_per_chip,
        free_hbm_gib_cluster=free_per_chip * V5P_NUM_CHIPS,
        expert_hbm_read_us=read_us,
    )

DEFAULT_SWA_RING_SIZE = 1024
