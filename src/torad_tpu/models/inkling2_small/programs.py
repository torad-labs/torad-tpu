# cython: annotation_typing=False
"""Build Inkling programs from static model settings, without owning live session buffers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

from torad_tpu.kernels.moe.w4a8_layout import choose_moe_max_tiles
from torad_tpu.models.inkling2_small.config import NUM_EXPERTS_PER_TOK
from torad_tpu.models.inkling2_small.decode import (
    _make_fused_dspark_step_fn,
    _make_plain_decode_step_fn,
)
from torad_tpu.models.inkling2_small.forward import _make_sharded_forward_fn

if TYPE_CHECKING:
    from jax.sharding import Mesh

    from torad_tpu.models.inkling2_small.loader.gguf_stream_loader import (
        Inkling2WeightsV3,
        TunedDSparkWeightsV3,
    )


class PlainDecodeKey(NamedTuple):
    batch: int
    pages: int
    mode: str
    shared: bool
    has_dspark: bool


class FusedDecodeKey(NamedTuple):
    batch: int
    pages: int
    mode: str
    adaptive: bool
    shared: bool
    depth: int


class InklingPrograms:
    """Capture scalar settings once. Weight arrays are arguments to the resulting programs."""

    def __init__(
        self, mesh: Mesh, weights: Inkling2WeightsV3, draft: TunedDSparkWeightsV3 | None, *,
        num_layers: int, experts_per_chip: int, ici_wire_mode: str, stop_token_ids: tuple[int, ...],
        quest_top_k_pages: int | None, quest_min_context_tokens: int,
    ) -> None:
        self.mesh = mesh
        self.experts_per_chip = experts_per_chip
        self._target: dict[str, Any] = {
            "num_layers": num_layers, "group_size": weights.group_size,
            "log_scale_floor": weights.log_scale_floor, "log_scale_alpha": weights.log_scale_alpha,
            "situ_beta": weights.situ_beta, "situ_linear_beta": weights.situ_linear_beta,
            "qk_clip": weights.qk_clip, "rel_clip_thr": weights.rel_clip, "route_scale": weights.route_scale,
            "final_logit_softcapping": weights.final_logit_softcapping,
            "unpadded_vocab_size": weights.unpadded_vocab_size, "ici_wire_mode": ici_wire_mode,
        }
        self._decode: dict[str, Any] = {
            "stop_token_ids": stop_token_ids, "quest_top_k_pages": quest_top_k_pages,
            "quest_min_context_tokens": quest_min_context_tokens if quest_top_k_pages else 0,
        }
        if draft is not None:
            self._decode["dspark_rope_freq_base"] = draft.rope_freq_base
        self._draft: dict[str, Any] | None = None if draft is None else {
            "dspark_final_logit_softcapping": draft.final_logit_softcapping,
            "dspark_unpadded_vocab_size": draft.unpadded_vocab_size,
        }

    def _tiles(self, tokens: int) -> int:
        # Size for the worst route distribution; Pallas executes only active tiles.
        return choose_moe_max_tiles(tokens, NUM_EXPERTS_PER_TOK, self.experts_per_chip)

    def prefill(
        self, is_prefill: bool, batch: int, q_len: int, pages: int, logits_mode: str, *,
        use_padded_prefill: bool, has_vision: bool,
    ):
        return _make_sharded_forward_fn(
            self.mesh, **self._target, moe_max_tiles=self._tiles(batch * q_len),
            is_prefill=is_prefill, global_num_splits=min(16, max(1, pages)), logits_mode=logits_mode,
            compute_taps=self._draft is not None, use_padded_prefill=use_padded_prefill, has_vision=has_vision,
        )

    def decode(self, key: PlainDecodeKey | FusedDecodeKey):
        common = dict(
            **self._target, **self._decode,
            global_num_splits=1 if key.batch == 1 else min(2, max(1, key.pages)),
            stochastic_mode=key.mode, enable_shared_prefix=key.shared,
        )
        if isinstance(key, PlainDecodeKey):
            return _make_plain_decode_step_fn(
                self.mesh, **common, moe_max_tiles=self._tiles(key.batch), has_dspark=key.has_dspark,
            )
        assert self._draft is not None
        return _make_fused_dspark_step_fn(
            self.mesh, **common, **self._draft, moe_max_tiles=self._tiles(key.batch * (key.depth + 1)),
            enable_adaptive_verify=key.adaptive, draft_depth=key.depth,
        )
