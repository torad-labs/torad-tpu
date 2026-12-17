# cython: annotation_typing=False
"""Build batched decode rows and reserve enough pages for admitted prefills."""

from __future__ import annotations

from dataclasses import replace
from typing import Callable
from torad_tpu.scheduler.requests import DecodePartition, PackedDecodeStepMeta, PackedDetokEntry, _ActiveDecode
from torad_tpu.engine.interface import Engine
from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE
from torad_tpu.scheduler.admission import decompose_engine_page_pool_v3, partition_batch_by_sampling_regime_v3


def sampling_partitions(meta: PackedDecodeStepMeta) -> tuple[DecodePartition, ...]:
    """Use the same packed parameters to select and submit each sampling program."""
    partition = partition_batch_by_sampling_regime_v3(list(zip(meta.temperatures, meta.top_ps, strict=True)))
    return tuple(DecodePartition(group.indices, group.stochastic_mode) for group in partition.groups)


def partition_decode_by_page_budget(
    engine: Engine,
    dspark_meta: PackedDecodeStepMeta,
    plain_meta: PackedDecodeStepMeta,
) -> tuple[PackedDecodeStepMeta, PackedDecodeStepMeta, list[_ActiveDecode]]:
    """Defer ONLY individual decoders needing a new page blocked by an admitted prefill reservation."""
    reserved_pf = engine.reserved_prefill_pages()
    if reserved_pf <= 0:
        return dspark_meta, plain_meta, []

    free_unpinned, evictable_cached = decompose_engine_page_pool_v3(engine)
    avail_base = free_unpinned + evictable_cached - reserved_pf
    sessions_map = engine.sessions
    deferred: list[_ActiveDecode] = []

    def _slice_meta(meta: PackedDecodeStepMeta, kept_idx: list[int]) -> PackedDecodeStepMeta:
        if len(kept_idx) == len(meta.acts):
            return meta
        if not kept_idx:
            return PackedDecodeStepMeta.empty()
        return PackedDecodeStepMeta(
            acts=[meta.acts[i] for i in kept_idx],
            session_ids=[meta.session_ids[i] for i in kept_idx],
            input_tokens=[meta.input_tokens[i] for i in kept_idx],
            temperatures=[meta.temperatures[i] for i in kept_idx],
            top_ps=[meta.top_ps[i] for i in kept_idx],
            has_stochastic=any(meta.temperatures[i] > 0.0 for i in kept_idx),
        )

    # Reserve from one shared budget. Removing a row can both change the sampling
    # split and increase the verify width, so only commit a stable trial.
    avail = avail_base
    kept = []
    for meta, speculative in ((dspark_meta, True), (plain_meta, False)):
        while meta.acts:
            trial = avail
            indices = range(len(meta.acts))
            widths = [1] * len(meta.acts)
            plans = []
            if speculative:
                for group in sampling_partitions(meta):
                    rows = [sessions_map[meta.session_ids[i]] for i in group.indices if meta.session_ids[i] in sessions_map]
                    if not rows:
                        plans.append(group)
                        continue
                    mode = "full_vocab" if group.mode == "greedy" else group.mode
                    bucket = engine.resolve_warm_decode_bucket(rows, mode, plain=False)
                    plans.append(replace(group, bucket=bucket))
                    width = engine.verify_q_for_batch(bucket)
                    for i in group.indices:
                        widths[i] = width
            admitted = []
            for i in indices:
                sess = sessions_map.get(meta.session_ids[i])
                extra = 0
                if sess is not None:
                    required = (len(sess.token_ids) + widths[i] + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
                    extra = max(0, required - len(sess.page_table))
                if extra and extra > trial:
                    deferred.append(meta.acts[i])
                else:
                    trial -= extra
                    admitted.append(i)
            if len(admitted) == len(indices):
                avail = trial
                if plans:
                    meta = replace(meta, partitions=tuple(plans))
                break
            meta = _slice_meta(meta, admitted)
        kept.append(meta)

    for act in deferred:
        act.consecutive_page_deferrals = int(getattr(act, "consecutive_page_deferrals", 0)) + 1
    return kept[0], kept[1], deferred


def pack_decode_step(
    engine: Engine,
    active: list[_ActiveDecode],
    use_dspark: bool,
    abort: Callable[[str], None],
    max_ctx: int,
    detok_entries: list[PackedDetokEntry],
) -> tuple[list[_ActiveDecode], PackedDecodeStepMeta, PackedDecodeStepMeta]:
    """Filter finished/cancelled streams and pack DSpark & Plain step metadata in ONE O(B) pass."""
    supports_stoch = use_dspark and engine.supports_stochastic_dspark
    sessions_map = engine.sessions

    live_acts: list[_ActiveDecode] = []
    ds_acts: list[_ActiveDecode] = []
    ds_sids: list[str] = []
    ds_toks: list[int] = []
    ds_temps: list[float] = []
    ds_top_ps: list[float] = []
    ds_has_stoch = False

    pl_acts: list[_ActiveDecode] = []
    pl_sids: list[str] = []
    pl_toks: list[int] = []
    pl_temps: list[float] = []
    pl_top_ps: list[float] = []
    pl_has_stoch = False
    # Packing precedes sampling-group partitioning. The configured maximum is safe
    # for every reachable bucket, even if removing a row increases its draft depth.
    verify_window = engine.draft_depth + 1 if use_dspark else 1

    for act in active:
        if act.req.cancelled.is_set():
            abort(act.session_id)
            detok_entries.append(PackedDetokEntry(act=act, token_ids=(), cancelled=True))
            continue
        if act.async_stopped:
            act.finished = True
            act.finish_reason = "stop"
            abort(act.session_id)
            detok_entries.append(
                PackedDetokEntry(act=act, token_ids=(), finalize=True, finish_reason="stop")
            )
            continue
        sess = sessions_map.get(act.session_id)
        seq_len = len(sess.token_ids) if sess is not None else 0
        if seq_len >= max_ctx:
            act.finished = True
            act.finish_reason = "length"
            abort(act.session_id)
            detok_entries.append(
                PackedDetokEntry(act=act, token_ids=(), finalize=True, finish_reason="length")
            )
            continue

        live_acts.append(act)
        if (
            use_dspark
            and not act.force_plain_step_once
            and (supports_stoch or not act.is_stochastic)
            and (seq_len + verify_window <= max_ctx)
        ):
            ds_acts.append(act)
            ds_sids.append(act.session_id)
            ds_toks.append(act.next_input_token)
            ds_temps.append(act.req.temperature)
            ds_top_ps.append(act.req.top_p)
            if act.is_stochastic:
                ds_has_stoch = True
        else:
            pl_acts.append(act)
            pl_sids.append(act.session_id)
            pl_toks.append(act.next_input_token)
            pl_temps.append(act.req.temperature)
            pl_top_ps.append(act.req.top_p)
            if act.is_stochastic:
                pl_has_stoch = True


    dspark_meta = PackedDecodeStepMeta(
        acts=ds_acts,
        session_ids=ds_sids,
        input_tokens=ds_toks,
        temperatures=ds_temps,
        top_ps=ds_top_ps,
        has_stochastic=ds_has_stoch,
    )
    plain_meta = PackedDecodeStepMeta(
        acts=pl_acts,
        session_ids=pl_sids,
        input_tokens=pl_toks,
        temperatures=pl_temps,
        top_ps=pl_top_ps,
        has_stochastic=pl_has_stoch,
    )
    return live_acts, dspark_meta, plain_meta
