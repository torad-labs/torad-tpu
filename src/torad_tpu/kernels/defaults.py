# cython: annotation_typing=False
"""Model-neutral TPU v5p kernel geometry and default operator constants.

Kernels import their default shapes, softcaps, and hardware parameters from here rather than
depending upward on `torad_tpu.models.*`. Concrete model specs re-export or override these values.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Default transformer & MoE operator geometry (4-chip TPU v5p, TP=4 / EP=4)
# ---------------------------------------------------------------------------
HIDDEN_SIZE: int = 4608              # 36 * 128 (exact v5p MXU multiple)
INTERMEDIATE_SIZE: int = 2304        # 18 * 128 (exact v5p MXU multiple)
NUM_LAYERS: int = 48
VOCAB_SIZE: int = 201024
UNPADDED_VOCAB_SIZE: int = 200058

# Attention geometry
NUM_Q_HEADS: int = 48                # 12 per chip at TP=4
NUM_KV_HEADS: int = 8                # 2 per chip at TP=4
HEAD_DIM: int = 128
D_REL: int = 16
REL_EXTENT: int = 1024
SLIDING_WINDOW_SIZE: int = 1024
DEFAULT_SWA_RING_SIZE: int = 1024
SCONV_KERNEL_SIZE: int = 4
LOG_SCALING_N_FLOOR: int = 128000
LOG_SCALING_ALPHA: float = 0.1
RMS_NORM_EPS: float = 1e-6
QK_L2_CLIP_THRESHOLD: float = 22.627416997969522  # 16 * sqrt(2)
REL_L2_CLIP_THRESHOLD: float = 8.0
GLOBAL_LAYER_IDS: tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41, 47)
LOCAL_LAYER_IDS: tuple[int, ...] = tuple(i for i in range(NUM_LAYERS) if i not in GLOBAL_LAYER_IDS)

# Block Attention Residuals
N_LAYERS_PER_ATTN_RES_BLOCK: int = 6
ATTN_RES_NORMALIZE_VALUES: bool = True

# MoE defaults
N_ROUTED_EXPERTS: int = 384          # 96 per chip at EP=4
NUM_EXPERTS_PER_TOK: int = 8
N_SHARED_EXPERTS: int = 0
MLP_GATE_SOFTCAP: float = 4.0
MLP_UP_SOFTCAP: float = 25.0
ROUTE_SCALE: float = 8.0

# ---------------------------------------------------------------------------
# Target hardware: 4-chip TPU v5p (Cloud TPU `v5p-8`, 4 MegaCore JAX devices)
# ---------------------------------------------------------------------------
DEFAULT_TARGET: str = "v5p"
V5P_NUM_CHIPS: int = 4
V5P_HBM_GIB_PER_CHIP: float = 95.0
V5P_HBM_GB_S_PER_CHIP: float = 2765.0
V5P_PEAK_BF16_TFLOPS_PER_CHIP: float = 459.0
V5P_MXU_SIZE: int = 128
V5P_TILE_K: int = 256
V5P_QUANT_GROUP_SIZE: int = 32

# Per-chip shards at TP=4 / EP=4
Q_HEADS_PER_CHIP: int = NUM_Q_HEADS // V5P_NUM_CHIPS       # 12
KV_HEADS_PER_CHIP: int = NUM_KV_HEADS // V5P_NUM_CHIPS     # 2
EXPERTS_PER_CHIP: int = N_ROUTED_EXPERTS // V5P_NUM_CHIPS  # 96
