# cython: annotation_typing=False
"""Build batched decode rows and reserve enough pages for admitted prefills."""

from __future__ import annotations

from typing import Callable
from torad_tpu.scheduler.requests import PackedDecodeStepMeta, PackedDetokEntry, _ActiveDecode
from torad_tpu.engine.interface import Engine
from torad_tpu.kernels.attention.dispatch import BLOCKSPEC_PAGE_SIZE
from torad_tpu.scheduler.admission import decompose_engine_page_pool_v3
from torad_tpu.engine.compilation.shapes import decode_batch_bucket, decode_sampling_mode


def partition_decode_by_page_budget(
    engine: Engine,
    dspark_meta: PackedDecodeStepMeta,
    plain_meta: PackedDecodeStepMeta,
) -> tuple[PackedDecodeStepMeta, PackedDecodeStepMeta, list[_ActiveDecode]]:
    """Defer ONLY individual decoders needing a new page blocked by an admitted prefill reservation."""
    res_fn = getattr(engine, "reserved_prefill_pages", None)
    if not callable(res_fn):
        return dspark_meta, plain_meta, []
    reserved_pf = int(res_fn() or 0)
    if reserved_pf <= 0:
        return dspark_meta, plain_meta, []

    free_unpinned, evictable_cached = decompose_engine_page_pool_v3(engine)
    avail_base = free_unpinned + evictable_cached - reserved_pf
    sessions_map = getattr(engine, "sessions", {})
    vq_fn = getattr(engine, "verify_q_for_batch", None)
    rw_fn = getattr(engine, "resolve_warm_decode_bucket", None)
    buckets = getattr(engine, "BATCH_BUCKETS", None)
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

    # Fixed-point filter for DSpark: shrinking `len(cand_indices)` into a smaller `b_pad` can
    # increase `verify_q` (e.g. `B=8 Q=4` -> `B=4 Q=8`), so re-evaluate page capacity until stable!
    avail = avail_base
    if dspark_meta.acts:
        cand_indices = list(range(len(dspark_meta.acts)))
        while cand_indices:
            if callable(rw_fn):
                cand_sess = [
                    sessions_map[dspark_meta.session_ids[i]]
                    for i in cand_indices
                    if dspark_meta.session_ids[i] in sessions_map
                ]
                cand_mode = decode_sampling_mode(
                    [dspark_meta.temperatures[i] for i in cand_indices],
                    [dspark_meta.top_ps[i] for i in cand_indices],
                )
                b_pad_ds = (
                    int(rw_fn(cand_sess, cand_mode, plain=False))
                    if cand_sess
                    else (
                        decode_batch_bucket(len(cand_indices), buckets)
                        if buckets
                        else decode_batch_bucket(len(cand_indices))
                    )
                )
            else:
                b_pad_ds = (
                    decode_batch_bucket(len(cand_indices), buckets)
                    if buckets
                    else decode_batch_bucket(len(cand_indices))
                )
            verify_q = (
                max(1, int(vq_fn(b_pad_ds)))
                if callable(vq_fn)
                else max(1, int(getattr(engine, "draft_depth", 7) or 7) + 1)
            )
            trial_avail = avail_base
            next_cands: list[int] = []
            newly_deferred: list[int] = []
            for idx in cand_indices:
                act = dspark_meta.acts[idx]
                sess = sessions_map.get(act.session_id)
                if sess is None:
                    next_cands.append(idx)
                    continue
                need_p = (len(sess.token_ids) + verify_q + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
                extra = max(0, need_p - len(sess.page_table))
                if extra == 0:
                    next_cands.append(idx)
                elif trial_avail >= extra:
                    trial_avail -= extra
                    next_cands.append(idx)
                else:
                    newly_deferred.append(idx)
            if not newly_deferred:
                avail = trial_avail
                break
            deferred.extend(dspark_meta.acts[i] for i in newly_deferred)
            cand_indices = next_cands
        if not cand_indices:
            avail = avail_base
        ds_kept = _slice_meta(dspark_meta, cand_indices)
    else:
        ds_kept = dspark_meta

    if plain_meta.acts:
        pl_kept_idx: list[int] = []
        for i, act in enumerate(plain_meta.acts):
            sess = sessions_map.get(act.session_id)
            if sess is None:
                pl_kept_idx.append(i)
                continue
            need_p = (len(sess.token_ids) + 1 + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
            extra = max(0, need_p - len(sess.page_table))
            if extra == 0:
                pl_kept_idx.append(i)
            elif avail >= extra:
                avail -= extra
                pl_kept_idx.append(i)
            else:
                deferred.append(act)
        pl_kept = _slice_meta(plain_meta, pl_kept_idx)
    else:
        pl_kept = plain_meta
    if deferred:
        for act in deferred:
            act.consecutive_page_deferrals = int(getattr(act, "consecutive_page_deferrals", 0)) + 1
    return ds_kept, pl_kept, deferred


def pack_decode_step(
    engine: Engine,
    active: list[_ActiveDecode],
    use_dspark: bool,
    abort: Callable[[str], None],
    max_ctx: int,
    detok_entries: list[PackedDetokEntry],
) -> tuple[list[_ActiveDecode], PackedDecodeStepMeta, PackedDecodeStepMeta]:
    """Filter finished/cancelled streams and pack DSpark & Plain step metadata in ONE O(B) pass."""
    supports_stoch = bool(getattr(engine, "supports_stochastic_dspark", False))
    sessions_map = getattr(engine, "sessions", {})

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
    pl_has_forced_plain_once = False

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
        use_plain_once = act.force_plain_step_once
        if use_plain_once:
            act.force_plain_step_once = False
            pl_has_forced_plain_once = True
        if (
            use_dspark
            and not use_plain_once
            and (supports_stoch or not act.is_stochastic)
            and (seq_len + 8 <= max_ctx)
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
        has_forced_plain_once=pl_has_forced_plain_once,
    )
    return live_acts, dspark_meta, plain_meta
