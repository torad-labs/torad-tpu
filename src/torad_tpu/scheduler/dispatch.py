# cython: annotation_typing=False
"""Dispatch packed decode groups and commit device results. No queue or HTTP ownership."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

from torad_tpu.engine.compilation.shapes import decode_batch_bucket, decode_sampling_mode
from torad_tpu.engine.interface import Engine
from torad_tpu.engine.pipeline import (
    AsyncDecodePipelineController,
    InFlightDecodeHandle,
)
from torad_tpu.scheduler.decode import sampling_partitions
from torad_tpu.scheduler.fairness import BatchAwareDraftControllerV3
from torad_tpu.scheduler.requests import PackedDecodeStepMeta, _ActiveDecode


@dataclass(slots=True)
class DecodeGroup:
    """One call to an engine. Plain rows and each compatible sampling regime dispatch separately."""

    acts: Sequence[_ActiveDecode]
    session_ids: list[str]
    inputs: list[int]
    sampling: dict[str, Any]
    speculative: bool
    budgeted_bucket: int | None = None

    def draft_options(self) -> dict[str, Any]:
        if self.budgeted_bucket is None:
            return self.sampling
        return dict(self.sampling, budgeted_bucket=self.budgeted_bucket)


@dataclass(slots=True)
class DecodedBatch:
    """Committed rows in dispatch order. Empty rows are suppressed lookahead, not new tokens."""

    acts: Sequence[_ActiveDecode]
    tokens: Sequence[Sequence[int]]
    padded_batch: int
    draft_depth: int = 0
    adaptive: bool = False


def _sampling(
    acts: Sequence[_ActiveDecode], temperatures: list[float] | None, top_ps: list[float] | None,
) -> dict[str, Any]:
    options: dict[str, Any] = {}
    if temperatures is not None:
        options.update(temperatures=temperatures, top_ps=top_ps)
    ignore = [a.req.ignore_eos for a in acts]
    if any(ignore):
        options["ignore_eos"] = ignore
    return options


class DecodeDispatcher:
    def __init__(
        self, engine: Engine, pipeline: AsyncDecodePipelineController, drafts: BatchAwareDraftControllerV3,
    ) -> None:
        self.engine = engine
        self.pipeline = pipeline
        self.drafts = drafts

    def _draft_disabled(self, session_ids: Sequence[str]) -> bool:
        if len(session_ids) < 16:
            return False
        sessions = self.engine.sessions
        longest = max((len(sessions[sid].token_ids) for sid in session_ids if sid in sessions), default=1)
        return self.drafts.select(len(session_ids), max(1, longest)) == 0

    def select_drafting(
        self, draft: PackedDecodeStepMeta, plain: PackedDecodeStepMeta,
    ) -> tuple[PackedDecodeStepMeta, PackedDecodeStepMeta]:
        """Choose logical widths before reserving pages, including a draft-off decision."""
        if not self._draft_disabled(draft.session_ids):
            return draft, plain
        return PackedDecodeStepMeta.empty(), PackedDecodeStepMeta(
            acts=plain.acts + draft.acts,
            session_ids=plain.session_ids + draft.session_ids,
            input_tokens=plain.input_tokens + draft.input_tokens,
            temperatures=plain.temperatures + draft.temperatures,
            top_ps=plain.top_ps + draft.top_ps,
            has_stochastic=plain.has_stochastic or draft.has_stochastic,
        )

    def groups(self, draft: PackedDecodeStepMeta, plain: PackedDecodeStepMeta) -> list[DecodeGroup]:
        groups = []
        for meta, speculative in ((draft, True), (plain, False)):
            if not meta.acts:
                continue
            for group in meta.partitions or sampling_partitions(meta):
                greedy = group.mode == "greedy"
                acts = [meta.acts[i] for i in group.indices]
                groups.append(DecodeGroup(
                    acts,
                    [meta.session_ids[i] for i in group.indices],
                    [meta.input_tokens[i] for i in group.indices],
                    _sampling(acts, None if greedy else [meta.temperatures[i] for i in group.indices],
                              None if greedy else [meta.top_ps[i] for i in group.indices]),
                    speculative=speculative, budgeted_bucket=group.bucket,
                ))
        return groups

    def synchronous(self, group: DecodeGroup) -> DecodedBatch:
        # Non-pipelined engines expose no submit signature. Ask the same warm-bucket
        # selector used for page budgeting when the backend provides one.
        resolve = getattr(self.engine, "resolve_warm_decode_bucket", None)
        if group.budgeted_bucket is not None:
            padded = group.budgeted_bucket
        elif resolve is None:
            padded = decode_batch_bucket(len(group.acts))
        else:
            mode = decode_sampling_mode(
                group.sampling.get("temperatures", ()), group.sampling.get("top_ps", ()),
            )
            padded = resolve([self.engine.sessions[sid] for sid in group.session_ids], mode, plain=not group.speculative)
        if not group.speculative:
            next_tokens = self.engine.decode_step_plain(group.session_ids, group.inputs, **group.sampling)
            return DecodedBatch(group.acts, [(token,) for token in next_tokens], padded)

        draft_for_batch = getattr(self.engine, "draft_k_for_batch", None)
        depth = draft_for_batch(padded) if draft_for_batch is not None else self.engine.draft_depth
        tokens = self.engine.decode_step_dspark(group.session_ids, group.inputs, **group.draft_options())
        adaptive = getattr(self.engine, "uses_adaptive_verify", None)
        enabled = adaptive() if adaptive is not None else getattr(self.engine, "enable_adaptive_verify", False)
        return DecodedBatch(group.acts, tokens, padded, max(1, int(depth)), bool(enabled))

    def submit(self, group: DecodeGroup, *, preallocate_lookahead: bool = True) -> InFlightDecodeHandle:
        sampling = group.draft_options() if group.speculative else group.sampling
        if not preallocate_lookahead:
            sampling = dict(sampling, preallocate_lookahead=False)
        if group.speculative:
            sig, emitted, accepts, meta = self.engine.submit_dspark_step(
                group.session_ids, group.inputs, **sampling,
            )
        else:
            sig, emitted, meta = self.engine.submit_plain_step(group.session_ids, group.inputs, **sampling)
            accepts = None
        return self.pipeline.submit_initial(
            sig, emitted, accepts, meta, input_tokens=group.inputs, user_context=tuple(group.acts),
        )

    def batch_unchanged(self, current: InFlightDecodeHandle, active: Sequence[_ActiveDecode]) -> bool:
        sig = current.signature
        return (
            len(active) == len(sig.session_ids)
            and all(a.session_id == sid for a, sid in zip(active, sig.session_ids, strict=True))
            and not (sig.mode == "dspark" and self._draft_disabled(sig.session_ids))
        )

    def can_chain(self, current: InFlightDecodeHandle, max_context: int, prefill_due: bool) -> bool:
        sig = current.signature
        return self.pipeline.can_pipeline_step(
            mode=sig.mode, session_ids=sig.session_ids, sessions=self.engine.sessions,
            temperatures=sig.temperatures, top_ps=sig.top_ps, shared_p=sig.shared_p,
            b_pad=sig.b_pad, pb=sig.pb, step_max_tokens=sig.step_max_tokens, max_context=max_context,
            prefill_due=prefill_due, active_decodes=current.user_context,
            stochastic_mode=sig.stochastic_mode, use_adaptive=sig.use_adaptive,
        )

    def complete(self, current: InFlightDecodeHandle, *, chain: bool, drain: bool = False) -> DecodedBatch:
        """Issue lookahead before the blocking read, then commit exactly the materialized batch."""
        sig = current.signature
        acts = current.user_context
        if chain:
            submit = (self.engine.submit_dspark_step_from_meta if sig.mode == "dspark"
                      else self.engine.submit_plain_step_from_meta)
            current, _ = self.pipeline.enqueue_lookahead(partial(submit, sig), user_context=acts)
        result = self.pipeline.flush() if drain else self.pipeline.materialize(current)
        assert result is not None
        if sig.mode == "dspark":
            self.engine.commit_dspark_materialized(
                sig.session_ids, result.input_tokens, result.emitted_tokens, b_pad=sig.b_pad,
                submitted_at=current.submitted_at,
            )
            return DecodedBatch(acts, result.emitted_tokens, sig.b_pad, sig.verify_q - 1, sig.use_adaptive)
        self.engine.commit_plain_materialized(sig.session_ids, result.input_tokens, result.emitted_tokens)
        return DecodedBatch(acts, result.emitted_tokens, sig.b_pad)
