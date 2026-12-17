# cython: annotation_typing=False
"""Live NaN latching, prefill/decode token checks, and isolated numerical canary probes."""

from __future__ import annotations

import uuid
from typing import Any, Callable, Sequence

import numpy as np

from torad_tpu.cache.paging.chunks import build_padded_prefill_batch, plan_next_prefill_chunk
from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE
from torad_tpu.engine.compilation.shapes import PREFILL_LOGITS_MODE
from torad_tpu.engine.runtime_types import _EngineMixinBase
from torad_tpu.kernels.attention.common import NEG_INF


class _CanaryProbeMixin(_EngineMixinBase):
    """Extracted _CanaryProbeMixin methods mixed into `LiveTPUv3Engine`."""

    def set_numerical_canary_hook(self, hook: Callable[..., Any] | None) -> None:
        with self._hold_exec_lock("set_numerical_canary_hook"):
            self._numerical_canary_nan_hook = hook

    def _trip_live_nan_latch(
        self, *, source: str, session_id: str | None = None, detail: str = ""
    ) -> None:
        with self._hold_exec_lock("trip_live_nan_latch"):
            self.live_nan_events += 1
            hook = self._numerical_canary_nan_hook
        if hook is not None:
            try:
                hook(source=source, detail=detail, session_id=session_id)
            except Exception:
                # A broken reporter must not let a corrupt request continue.
                pass

    def _check_live_prefill_logits(
        self,
        top_vals_np: np.ndarray,
        greedy_id: int,
        *,
        source: str,
        session_id: str | None = None,
    ) -> None:
        if np.all(np.isfinite(top_vals_np)) and 0 <= int(greedy_id) < int(self.weights.unpadded_vocab_size):
            return
        detail = f"non-finite prefill logits or invalid greedy token ({greedy_id})"
        self._trip_live_nan_latch(source=source, session_id=session_id, detail=detail)
        raise RuntimeError(f"{source}: {detail}")

    def _check_live_emitted_tokens(
        self, emitted: Sequence[int], *, source: str, session_id: str | None = None
    ) -> None:
        vocab_size = int(self.weights.unpadded_vocab_size)
        for token in emitted:
            if not 0 <= int(token) < vocab_size:
                detail = f"invalid token ({token}) emitted by decode"
                self._trip_live_nan_latch(source=source, session_id=session_id, detail=detail)
                raise RuntimeError(f"{source}: {detail}")

    @staticmethod
    def _extract_canary_probe_metrics(
        top_vals_np: np.ndarray,
        top_ids_np: np.ndarray,
        greedy_id: int,
        *,
        unpadded_vocab_size: int,
        top_k: int = 8,
    ) -> tuple[tuple[int, ...], tuple[float, ...], bool, float]:
        raw_vals = np.asarray(top_vals_np, dtype=np.float64)
        raw_ids = np.asarray(top_ids_np)
        finite = np.isfinite(raw_vals)
        has_nonfinite = not np.all(finite) or not 0 <= greedy_id < unpadded_vocab_size
        valid = finite & (raw_vals > NEG_INF * 0.5) & (raw_ids >= 0) & (raw_ids < unpadded_vocab_size)
        if has_nonfinite or not np.any(valid):
            return (), (), True, float("nan")

        vals, ids = raw_vals[valid], raw_ids[valid]
        order = np.lexsort((ids, -vals))
        # Keep the first (highest scoring) occurrence of each ID, in ranked order.
        _, first = np.unique(ids[order], return_index=True)
        order = order[np.sort(first)]
        vals, ids = vals[order], ids[order]
        logit_l2_norm = float(np.linalg.norm(vals))
        shifted = vals - np.max(vals)
        logprobs = shifted - np.log(np.sum(np.exp(shifted)))
        has_nonfinite = not np.isfinite(logit_l2_norm) or not np.all(np.isfinite(logprobs))
        k = max(1, int(top_k))
        return tuple(map(int, ids[:k])), tuple(map(float, logprobs[:k])), has_nonfinite, logit_l2_norm

    def run_numerical_canary_probe(
        self, prompt_tokens: Sequence[int], top_k: int = 8, *, skip_if_busy: bool = False
    ) -> tuple[tuple[int, ...], tuple[float, ...], bool, float] | None:
        """Run a fresh target-only prefill without publishing any cache entries."""
        with self._hold_exec_lock("run_numerical_canary_probe"):
            if skip_if_busy and (
                self.sessions or not self._free_slots
                or any(worker is not None and worker.pending_count for worker in (
                    self._async_turn_parker, getattr(self, "_async_snapshotter", None),
                ))
            ):
                return None
            tokens = [int(t) for t in prompt_tokens]
            total = len(tokens)
            if not 0 < total <= self.max_context:
                raise ValueError(f"Canary prompt length must be in [1, {self.max_context}], got {total}")

            probe_sid = f"__numerical_canary_{uuid.uuid4().hex[:8]}__"
            self._numerical_canary_probe_sid = probe_sid
            try:
                sess = self.open_session(probe_sid)
                self.ensure_pages(sess, total)
                pos = 0
                while pos < total:
                    rem = total - pos
                    n_valid, padded_chunk = plan_next_prefill_chunk(
                        pos, total, page_size=BLOCKSPEC_PAGE_SIZE, buckets=self.PREFILL_CHUNKS,
                        align_to_page_boundary=False,
                    )
                    processed_pages = (pos + n_valid + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
                    pb = self._choose_page_bucket([sess], override_pages=processed_pages)
                    is_last = n_valid == rem
                    if is_last:
                        # Pin the final chunk bucket chosen at boot so periodic idle probes always
                        # execute the exact same compiled XLA/Pallas tile shape as the boot baseline
                        # (e.g. Q=256 both at boot and after background warmup compiles Q=64).
                        pinned_chunks = getattr(self, "_canary_last_chunks", None)
                        if pinned_chunks is None:
                            pinned_chunks = {}
                            self._canary_last_chunks = pinned_chunks
                        pin_key = (total, pb)
                        pinned_q = pinned_chunks.get(pin_key)
                        if pinned_q is not None:
                            padded_chunk = pinned_q
                        else:
                            padded_chunk = min(
                                (q for q in self.PREFILL_CHUNKS if q >= rem
                                 and (q > 1, 1, q, pb, PREFILL_LOGITS_MODE, True) in self._prefill_compiled),
                                default=padded_chunk,
                            )
                            pinned_chunks[pin_key] = padded_chunk

                    batch = build_padded_prefill_batch(
                        tokens, pos, n_valid, padded_chunk, sess.page_table, page_size=BLOCKSPEC_PAGE_SIZE,
                    )
                    greedy, tv, ti, _, _ = self._run_forward_raw(
                        is_prefill=(padded_chunk > 1),
                        tok_ids=batch.tok_ids,
                        q_positions=batch.q_positions,
                        slot_ids=np.asarray([sess.slot_id], dtype=np.int32),
                        valid_batch=np.asarray([True], dtype=np.bool_),
                        block_tables=self._build_bt_array([sess], pb, limit_pages=processed_pages),
                        seq_lens=batch.seq_lens,
                        write_phys=batch.write_phys,
                        write_offs=batch.write_offs,
                        logits_mode=PREFILL_LOGITS_MODE,
                        valid_tok_mask=batch.valid_tok_mask,
                        n_valid_tokens=batch.n_valid_arr,
                    )
                    pos += n_valid

                return self._extract_canary_probe_metrics(
                    np.asarray(tv)[0, -1], np.asarray(ti)[0, -1], int(np.asarray(greedy)[0, -1]),
                    unpadded_vocab_size=int(self.weights.unpadded_vocab_size), top_k=top_k,
                )
            finally:
                try:
                    self.close_session(probe_sid, commit_turn=False)
                finally:
                    self._numerical_canary_probe_sid = None
