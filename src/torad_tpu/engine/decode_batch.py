"""Host packing for the first step of a decode batch. Chained steps stay on device."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE
from torad_tpu.engine.pipeline import PipelineBatchSignature, make_batch_signature
from torad_tpu.models.inkling2_small.metadata import PLAIN_META_HDR, dspark_meta_layout


class DecodeRow(Protocol):
    """Only the host coordinates needed to address a session's resident state."""

    @property
    def session_id(self) -> str: ...
    @property
    def slot_id(self) -> int: ...
    @property
    def token_ids(self) -> Sequence[int]: ...
    @property
    def page_table(self) -> Sequence[int]: ...


def shared_far_pages(rows: Sequence[DecodeRow]) -> int:
    """Only a common physical prefix outside every row's near window can be reused."""
    if len(rows) < 2:
        return 0
    far = max(0, min(len(row.token_ids) for row in rows) // BLOCKSPEC_PAGE_SIZE - 1)
    first = rows[0].page_table
    others = rows[1:]
    for index in range(far):
        if any(row.page_table[index] != first[index] for row in others):
            return index
    return far


def pack_decode_batch(
    rows: Sequence[DecodeRow],
    tokens: Sequence[int],
    *,
    temperatures: Sequence[float],
    top_ps: Sequence[float],
    ignore_eos: Sequence[bool] | None,
    batch: int,
    pages: int,
    stochastic_mode: str,
    step_width: int,
    program_width: int | None,
    use_adaptive: bool,
    min_survival: float,
    rng: np.random.Generator,
) -> tuple[PipelineBatchSignature, np.ndarray]:
    """Pack one transfer after reservation, without accessing the device or the allocator.

    A plain step folded into a speculative program writes one token but uses
    the wider program's column offsets. Its unused write locations stay zero.
    """
    shared = shared_far_pages(rows)
    signature = make_batch_signature(
        mode="plain" if step_width == 1 else "dspark",
        session_ids=[row.session_id for row in rows],
        temperatures=temperatures,
        top_ps=top_ps,
        shared_p=shared,
        b_pad=batch,
        pb=pages,
        verify_q=step_width,
        stochastic_mode=stochastic_mode,
        use_adaptive=use_adaptive,
    )
    base, header = dspark_meta_layout(program_width) if program_width is not None else (7, PLAIN_META_HDR)
    meta = np.zeros((batch, header + pages), dtype=np.int32)
    # Sampling fields share storage with integer addresses; never numerically cast the floats.
    floats = meta.view(np.float32)
    floats[:, base + 1] = 1.0
    if program_width is None:
        meta[:, 4] = 1

    for i, row in enumerate(rows):
        position = len(row.token_ids)
        meta[i, 0] = tokens[i]
        meta[i, 1] = position
        meta[i, 2] = row.slot_id
        meta[i, 3] = 3 if ignore_eos is not None and ignore_eos[i] else 1
        if program_width is not None:
            for j in range(step_width):
                page, offset = divmod(position + j, BLOCKSPEC_PAGE_SIZE)
                meta[i, 4 + j] = row.page_table[page]
                meta[i, 4 + program_width + j] = offset
        else:
            page, offset = divmod(position, BLOCKSPEC_PAGE_SIZE)
            meta[i, 4] = position + 1
            meta[i, 5] = row.page_table[page]
            meta[i, 6] = offset
        floats[i, base] = signature.temperatures[i]
        floats[i, base + 1] = signature.top_ps[i]
        count = min(len(row.page_table), pages)
        meta[i, header : header + count] = row.page_table[:count]

    if shared and batch > len(rows):
        # Padded slots must agree on the shared far prefix, but remain invalid.
        padding = meta[len(rows) :]
        padding[:, header : header + shared] = meta[0, header : header + shared]
        padding[:, 1] = (shared + 1) * BLOCKSPEC_PAGE_SIZE
        if program_width is None:
            padding[:, 4] = padding[:, 1] + 1

    meta[0, base + 2] = rng.integers(0, 2**31 - 1)
    if program_width is not None:
        floats[0, base + 3] = min_survival
    meta[0, header - 1] = shared
    return signature, meta
