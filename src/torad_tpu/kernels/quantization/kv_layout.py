"""Paged KV layout contract shared by the KV quantizers and the paged attention kernels.

Quantizers write pages and attention kernels read them, so the page geometry and the packed INT4
nibble layout are owned here, below both, and neither side has to import the other to agree on it.

  - `BLOCKSPEC_PAGE_SIZE` / `V3_PAGE_SIZE`: tokens per paged-KV page (`1024`).
  - `V3_PACKED_HEAD_DIM`: `HEAD_DIM = 128` INT4 values pack into `64` `uint8` bytes (two nibbles each).
  - `INT4_QMAX` / `INT4_NIBBLE_OFFSET`: symmetric INT4 range `[-7, 7]` stored offset by `8`.
"""

from __future__ import annotations

from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE
from torad_tpu.models.inkling2_small.config import HEAD_DIM

V3_PAGE_SIZE: int = BLOCKSPEC_PAGE_SIZE  # 1024
V3_PACKED_HEAD_DIM: int = HEAD_DIM // 2  # 64 uint8 bytes for 128 INT4 nibbles
INT4_QMAX: float = 7.0
INT4_NIBBLE_OFFSET: int = 8

__all__ = [
    "BLOCKSPEC_PAGE_SIZE",
    "INT4_NIBBLE_OFFSET",
    "INT4_QMAX",
    "V3_PACKED_HEAD_DIM",
    "V3_PAGE_SIZE",
]
