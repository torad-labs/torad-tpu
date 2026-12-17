# cython: annotation_typing=False
"""Prompt rendering, compaction and turn continuity."""

from __future__ import annotations

import asyncio
from functools import partial
import json
import sys
from typing import Any, Optional, Sequence, Tuple
from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE
from torad_tpu.models.inkling2_small.chat import render_inkling2_prompt
from torad_tpu.config.context import fit_compaction_messages_to_budget, is_compaction_request
from torad_tpu.cache.prefix.pages import compute_page_hashes
from torad_tpu.cache.prefix.turns import TurnAwarePrefixCacheV3
from torad_tpu.cache.transcript.continuity import TurnEncodingPlan, _render_multimodal_messages_segment
from torad_tpu.api.services import ApiServices
from torad_tpu.api.generation import GenerationCall


def _active_vision_encoder(services: ApiServices) -> Optional[Any]:
    if services.prompts.vision_encoder is not None:
        return services.prompts.vision_encoder
    return getattr(getattr(services.runtime.scheduler, "engine", None), "vision_encoder", None)


def _maybe_observe_autopin(services: ApiServices,
    messages: list[dict[str, Any]],
    tools: Any,
    reasoning_effort: Any,
    out_toks: list[int],
) -> None:
    try:
        cand = services.prompts.auto_pin_detector.observe(
            messages,
            tools=tools,
            prompt_tokens=out_toks,
            reasoning_effort=reasoning_effort,
        )
        if cand is None:
            return
        enqueue_fn = getattr(services.runtime.scheduler, "enqueue_auto_pin", None)
        if callable(enqueue_fn):
            enqueue_fn(list(cand.token_ids), name=cand.name)
            return
        eng_pc = getattr(getattr(services.runtime.scheduler, "engine", None), "prefix_cache", None)
        if isinstance(eng_pc, TurnAwarePrefixCacheV3):
            ps = eng_pc.page_size
            aligned_n = (len(cand.token_ids) // ps) * ps
            if aligned_n >= ps:
                try:
                    eng_pc.pin_prefix(cand.token_ids[:aligned_n], name=cand.name)
                except KeyError:
                    services.prompts.auto_pin_detector.unmark_pinned(cand.prefix_hash)
    except Exception:
        pass


def _render_and_encode_plan(services: ApiServices,
    messages: list[dict[str, Any]],
    tools: Any,
    reasoning_effort: Any,
    *,
    venc: Optional[Any] = None,
) -> TurnEncodingPlan:
    eff_venc = _active_vision_encoder(services) if venc is None else venc
    if services.prompts.end_sampling_id is not None:
        return services.prompts.turn_token_cache.encode_with_continuity(
            services.prompts.tokenizer,
            messages,
            tools=tools,
            reasoning_effort=reasoning_effort,
            vision_encoder=eff_venc,
        )
    has_mm = any(isinstance(m.get("content"), list) for m in messages)
    if has_mm:
        toks_mm, spans_mm = _render_multimodal_messages_segment(
            messages,
            0,
            tools=tools,
            reasoning_effort=reasoning_effort,
            encode_text_fn=lambda s: list(services.prompts.tokenizer.encode(s, add_special_tokens=False).ids),
            vision_encoder=eff_venc,
        )
        eff_mm = toks_mm if toks_mm else [0]
        return TurnEncodingPlan(eff_mm, vision_spans=spans_mm, plain_tokens=eff_mm)
    prompt_str = render_inkling2_prompt(messages, tools=tools, reasoning_effort=reasoning_effort)
    raw_ids = services.prompts.tokenizer.encode(prompt_str, add_special_tokens=False).ids
    plain_ids = raw_ids if type(raw_ids) is list else list(raw_ids)
    eff_ids = plain_ids if plain_ids else [0]
    return TurnEncodingPlan(eff_ids, plain_tokens=eff_ids)


def _render_and_encode(services: ApiServices,
    messages: list[dict[str, Any]],
    tools: Any,
    reasoning_effort: Any,
) -> TurnEncodingPlan:
    return _render_and_encode_plan(services, messages, tools, reasoning_effort)


def _warm_prefix_tokens(
    services: ApiServices, tokens: Any, *, precomputed_hashes: Optional[Sequence[bytes]] = None
) -> int:
    """Tokens of `tokens` the engine already holds in a parked/pinned KV entry (read-only)."""
    pc = getattr(getattr(services.runtime.scheduler, "engine", None), "prefix_cache", None)
    estimate = getattr(pc, "estimate_parked_match_tokens", None)
    if not callable(estimate):
        return 0
    if precomputed_hashes is not None:
        try:
            return int(estimate(tokens, precomputed_hashes=precomputed_hashes))
        except TypeError:
            pass
    return int(estimate(tokens))


def _render_and_encode_guarded(services: ApiServices,
    messages: list[dict[str, Any]],
    tools: Any,
    reasoning_effort: Any,
) -> Tuple[list[dict[str, Any]], list[int], TurnEncodingPlan, Optional[Tuple[bytes, ...]]]:
    """Encode prompt off-loop; materialize plain `list[int]` & KV page hashes in worker thread."""
    eff_messages = messages
    is_compact = is_compaction_request(messages)
    if is_compact:
        try:
            accel = services.prompts.proactive_compactor.accelerate_compaction_request(
                messages,
                encode_fn=lambda ms: _render_and_encode(services, list(ms), tools, reasoning_effort),
                matched_tokens_fn=partial(_warm_prefix_tokens, services),
            )
            if accel.accelerated:
                eff_messages = accel.messages
        except Exception:
            eff_messages = messages
    elif len(messages) >= 4 and bool(getattr(services.prompts.block_deduplicator, "_enabled", False)):
        try:
            dedup = services.prompts.block_deduplicator.deduplicate_messages(messages)
            if dedup.deduped:
                eff_messages = dedup.messages
        except Exception:
            eff_messages = messages
    fit = fit_compaction_messages_to_budget(
        eff_messages,
        encode_fn=lambda ms: _render_and_encode_plan(services, list(ms), tools, reasoning_effort),
        max_context=services.config.max_context,
    )
    final_plan = (
        fit.prompt_tokens
        if isinstance(fit.prompt_tokens, TurnEncodingPlan)
        else TurnEncodingPlan(fit.prompt_tokens)
    )
    plain_tokens = final_plan.as_plain_list()
    if fit.trimmed_messages > 0:
        services.counters.compaction_self_heals += 1
        try:
            services.telemetry.flight_recorder.record(
                "compaction_guard",
                overrun_trim=True,
                trimmed_messages=int(fit.trimmed_messages),
                trimmed_tokens=max(0, int(fit.original_tokens) - len(plain_tokens)),
                action="overrun_trim",
                reason="overrun",
            )
        except Exception:
            pass
        print(
            f"[torad-tpu-serve] Self-healed compaction overflow: trimmed {fit.trimmed_messages} "
            f"trailing messages, history prefix unchanged ({fit.original_tokens:,} -> {len(plain_tokens):,} tokens, "
            f"max_context={services.config.max_context:,})",
            file=sys.stderr,
            flush=True,
        )
    elif (
        not is_compact
        and services.prompts.proactive_compactor.prewarm_worker_active
        and len(plain_tokens) >= int(services.prompts.proactive_compactor.advertised_context * services.prompts.proactive_compactor.soft_watermark_ratio)
    ):
        try:
            services.prompts.proactive_compactor.maybe_plan_prewarm(
                fit.messages, prompt_tokens=len(plain_tokens)
            )
        except Exception:
            pass
    hash_source: Any = (
        final_plan.token_array
        if (
            final_plan.token_array is not None
            and int(final_plan.token_array.shape[0]) == len(plain_tokens)
        )
        else plain_tokens
    )
    page_hashes: Optional[Tuple[bytes, ...]] = (
        tuple(compute_page_hashes(hash_source))
        if len(plain_tokens) >= BLOCKSPEC_PAGE_SIZE
        else None
    )
    return fit.messages, plain_tokens, final_plan, page_hashes


def _strip_internal_tool_keys(tc: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in tc.items() if k != "index" and not k.startswith("_")}


def _tool_calls_valid_for_continuity(tool_calls: Sequence[dict[str, Any]]) -> bool:
    for tc in tool_calls:
        if not isinstance(tc, dict) or bool(tc.get("_invalid_tool_json")):
            return False
        fn = tc.get("function")
        if not isinstance(fn, dict) or not str(fn.get("name") or "").strip():
            return False
        raw_args = fn.get("arguments")
        if raw_args is None or raw_args == "":
            continue
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
            except (TypeError, ValueError):
                return False
            if not isinstance(parsed, dict):
                return False
        elif not isinstance(raw_args, dict):
            return False
    return True


def _maybe_record_turn_tokens(services: ApiServices,
    messages: list[dict[str, Any]],
    tools: Any,
    reasoning_effort: Any,
    prompt_tokens: list[int],
    reason_parts: list[str],
    content_parts: list[str],
    tool_calls: list[dict[str, Any]],
    finish_reason: str,
    gen_before_eos: Any,
    stopped_tid: Any = None,
    *,
    precomputed_input_digest: Optional[bytes] = None,
    vision_spans: Sequence[Any] = (),
) -> None:
    if (
        services.prompts.end_sampling_id is None
        or gen_before_eos is None
        or finish_reason not in ("stop", "tool_calls")
        or (stopped_tid is not None and int(stopped_tid) != services.prompts.end_sampling_id)
    ):
        return
    if tool_calls and not _tool_calls_valid_for_continuity(tool_calls):
        return
    assistant_msg: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(content_parts) if content_parts else (None if tool_calls else ""),
    }
    if reason_parts:
        assistant_msg["reasoning_content"] = "".join(reason_parts)
    if tool_calls:
        assistant_msg["tool_calls"] = [
            _strip_internal_tool_keys(tc) for tc in tool_calls
        ]
    services.prompts.turn_token_cache.record_completed_turn(
        messages,
        assistant_msg,
        prompt_tokens,
        gen_before_eos,
        services.prompts.end_sampling_id,
        tools=tools,
        reasoning_effort=reasoning_effort,
        precomputed_input_digest=precomputed_input_digest,
        vision_spans=vision_spans,
    )


def _prepend_instruction(messages: list[dict[str, Any]], hint: Optional[str]) -> list[dict[str, Any]]:
    if not hint:
        return messages
    if messages and messages[0].get("role") == "system":
        return [
            {
                **messages[0],
                "content": f"{messages[0].get('content') or ''}\n\n{hint}".strip(),
            },
            *messages[1:],
        ]
    return [{"role": "system", "content": hint}, *messages]


async def _estimate_prompt(services: ApiServices, messages: Any, tools: Any, call: GenerationCall) -> Any:
    if call.large_body:
        return await asyncio.to_thread(services.prompts.pretokenization_guard.estimate, messages, tools=tools)
    return services.prompts.pretokenization_guard.estimate(messages, tools=tools)
