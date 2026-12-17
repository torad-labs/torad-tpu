"""Inkling 2 Small architecture specs and 4-chip TPU v5p (v5p-8) HBM3 budget math.

Architecture numbers match `thinkingmachines/Inkling-2-Small` (`config.json`)
and `benthecarman/Inkling-2-Small-abliterated` (revision `e4853745`).
"""

from __future__ import annotations

from dataclasses import dataclass

# Inkling 2 Small shares the default v5p TP=4/EP=4 geometry with `kernels.defaults`.
from torad_tpu.kernels.defaults import (
    ATTN_RES_NORMALIZE_VALUES,
    D_REL,
    DEFAULT_SWA_RING_SIZE,
    DEFAULT_TARGET,
    EXPERTS_PER_CHIP,
    GLOBAL_LAYER_IDS,
    HEAD_DIM,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    KV_HEADS_PER_CHIP,
    LOCAL_LAYER_IDS,
    LOG_SCALING_ALPHA,
    LOG_SCALING_N_FLOOR,
    MLP_GATE_SOFTCAP,
    MLP_UP_SOFTCAP,
    N_LAYERS_PER_ATTN_RES_BLOCK,
    N_ROUTED_EXPERTS,
    N_SHARED_EXPERTS,
    NUM_EXPERTS_PER_TOK,
    NUM_KV_HEADS,
    NUM_LAYERS,
    NUM_Q_HEADS,
    Q_HEADS_PER_CHIP,
    QK_L2_CLIP_THRESHOLD,
    REL_EXTENT,
    REL_L2_CLIP_THRESHOLD,
    RMS_NORM_EPS,
    ROUTE_SCALE,
    SCONV_KERNEL_SIZE,
    SLIDING_WINDOW_SIZE,
    UNPADDED_VOCAB_SIZE,
    V5P_HBM_GB_S_PER_CHIP,
    V5P_HBM_GIB_PER_CHIP,
    V5P_MXU_SIZE,
    V5P_NUM_CHIPS,
    V5P_PEAK_BF16_TFLOPS_PER_CHIP,
    V5P_QUANT_GROUP_SIZE,
    V5P_TILE_K,
    VOCAB_SIZE,
)

__all__ = [
    "ATTN_RES_NORMALIZE_VALUES",
    "D_REL",
    "DEFAULT_SWA_RING_SIZE",
    "DEFAULT_TARGET",
    "EXPERTS_PER_CHIP",
    "GLOBAL_LAYER_IDS",
    "HEAD_DIM",
    "HIDDEN_SIZE",
    "INTERMEDIATE_SIZE",
    "KV_HEADS_PER_CHIP",
    "LOCAL_LAYER_IDS",
    "LOG_SCALING_ALPHA",
    "LOG_SCALING_N_FLOOR",
    "MLP_GATE_SOFTCAP",
    "MLP_UP_SOFTCAP",
    "N_LAYERS_PER_ATTN_RES_BLOCK",
    "N_ROUTED_EXPERTS",
    "N_SHARED_EXPERTS",
    "NUM_EXPERTS_PER_TOK",
    "NUM_KV_HEADS",
    "NUM_LAYERS",
    "NUM_Q_HEADS",
    "Q_HEADS_PER_CHIP",
    "QK_L2_CLIP_THRESHOLD",
    "REL_EXTENT",
    "REL_L2_CLIP_THRESHOLD",
    "RMS_NORM_EPS",
    "ROUTE_SCALE",
    "SCONV_KERNEL_SIZE",
    "SLIDING_WINDOW_SIZE",
    "UNPADDED_VOCAB_SIZE",
    "V5P_HBM_GB_S_PER_CHIP",
    "V5P_HBM_GIB_PER_CHIP",
    "V5P_MXU_SIZE",
    "V5P_NUM_CHIPS",
    "V5P_PEAK_BF16_TFLOPS_PER_CHIP",
    "V5P_QUANT_GROUP_SIZE",
    "V5P_TILE_K",
    "V5P4MemoryPlan",
    "VOCAB_SIZE",
    "plan_v5p4_memory",
]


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
