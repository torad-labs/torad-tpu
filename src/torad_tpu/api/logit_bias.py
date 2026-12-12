# cython: annotation_typing=False
"""Compile OpenAI logit bias into bounded, sparse NumPy scatter plans."""

from __future__ import annotations

import hashlib
import math
import re
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from numbers import Integral, Real
from threading import Lock
from typing import Any

import numpy as np


_INTEGER_TOKEN = re.compile(r"[+-]?[0-9]+")
_MASK_FALLBACK = -1e30


class LogitBiasValidationError(ValueError):
    """A logit-bias request or input array is outside the supported contract."""


@dataclass(frozen=True)
class CompiledLogitBiasPlanV3:
    cache_key: str
    vocab_size: int
    token_ids: tuple[int, ...]
    bias_values: tuple[float, ...]
    hard_banned_ids: frozenset[int]
    positive_boost_ids: tuple[int, ...]


def _integer_setting(name: str, value: int, minimum: int) -> int:
    if not isinstance(value, Integral) or isinstance(value, (bool, np.bool_)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _token_id(key: Any, vocab_size: int) -> int:
    if isinstance(key, str) and _INTEGER_TOKEN.fullmatch(key):
        try:
            token = int(key, 10)
        except ValueError as exc:
            raise LogitBiasValidationError("logit_bias token IDs must be decimal integers") from exc
    elif isinstance(key, Integral) and not isinstance(key, (bool, np.bool_)):
        token = int(key)
    else:
        raise LogitBiasValidationError("logit_bias token IDs must be decimal integers")
    if not 0 <= token < vocab_size:
        raise LogitBiasValidationError("logit_bias token ID is outside the vocabulary")
    return token


def _bias_number(value: Any) -> float:
    if not isinstance(value, (Real, Decimal)) or isinstance(value, (bool, np.bool_)):
        raise LogitBiasValidationError("logit_bias values must be finite numbers in [-100, 100]")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise LogitBiasValidationError("logit_bias values must be finite numbers in [-100, 100]") from exc
    if not math.isfinite(number) or not -100 <= value <= 100:
        raise LogitBiasValidationError("logit_bias values must be finite numbers in [-100, 100]")
    return number


def _scatter(plan: CompiledLogitBiasPlanV3, rows: np.ndarray) -> None:
    banned = plan.hard_banned_ids
    if banned:
        non_banned = [
            (token, value) for token, value in zip(plan.token_ids, plan.bias_values)
            if token not in banned
        ]
        ids, values = zip(*non_banned) if non_banned else ((), ())
    else:
        ids, values = plan.token_ids, plan.bias_values

    if ids:
        rows[:, ids] += np.asarray(values, dtype=np.float64)
    if not banned:
        return

    banned_ids = tuple(banned)
    rows[:, banned_ids] = -np.inf

    # Most rows retain the first unbanned token and need only sparse work.
    # If the probe is masked, only a reduction can distinguish an entirely
    # masked row from one whose surviving support is elsewhere.
    probe = 0
    while probe in banned:
        probe += 1
    suspect = np.isneginf(rows[:, probe])
    if plan.positive_boost_ids:
        suspect &= np.isneginf(rows[:, plan.positive_boost_ids[0]])
    for index in np.flatnonzero(suspect):
        if np.isneginf(rows[index].max()):
            rows[index, banned_ids] = _MASK_FALLBACK


class LogitBiasCompilerV3:
    """Canonicalize requests and share immutable plans across worker threads.

    Validated keys are hashed after canonicalization; LRU operations on the
    digest are constant-time. Scatter uses no vocabulary-sized work arrays:
    an entirely masked row is detected with a reduction, not a dense mask.
    """

    def __init__(
        self, vocab_size: int = 201_088, max_entries: int = 300,
        max_cached_plans: int = 512, hard_ban_threshold: float = -100.0,
    ) -> None:
        self._vocab_size = _integer_setting("vocab_size", vocab_size, 1)
        self._max_entries = _integer_setting("max_entries", max_entries, 0)
        self._cache_limit = _integer_setting("max_cached_plans", max_cached_plans, 0)
        if (
            not isinstance(hard_ban_threshold, (Real, Decimal))
            or isinstance(hard_ban_threshold, (bool, np.bool_))
            or not math.isfinite(hard_ban_threshold)
        ):
            raise ValueError("hard_ban_threshold must be a finite number")
        self._hard_ban_threshold = float(hard_ban_threshold)
        self._cache: OrderedDict[str, CompiledLogitBiasPlanV3] = OrderedDict()
        self._lock = Lock()
        self._counts = dict.fromkeys(("compiles", "cache_hits", "cache_misses", "validation_errors", "applications"), 0)

    def _canonical_items(self, logit_bias: Mapping[Any, Any] | None) -> tuple[tuple[int, float], ...] | None:
        if logit_bias is None:
            return None
        if not isinstance(logit_bias, Mapping):
            raise LogitBiasValidationError("logit_bias must be a mapping")
        size = len(logit_bias)
        if size > self._max_entries:
            raise LogitBiasValidationError("logit_bias exceeds the maximum number of entries")
        if size == 0:
            return None

        normalized: dict[int, float] = {}
        for key, value in logit_bias.items():
            token = _token_id(key, self._vocab_size)
            if token in normalized:
                raise LogitBiasValidationError("logit_bias contains duplicate token IDs")
            normalized[token] = _bias_number(value)
        return tuple((token, value) for token, value in sorted(normalized.items()) if value != 0)

    def compile(self, logit_bias: Mapping[Any, Any] | None) -> CompiledLogitBiasPlanV3 | None:
        try:
            items = self._canonical_items(logit_bias)
        except LogitBiasValidationError:
            with self._lock:
                self._counts["compiles"] += 1
                self._counts["validation_errors"] += 1
            raise
        key = None if items is None else hashlib.blake2b(
            repr((self._vocab_size, items)).encode("ascii"), digest_size=16,
        ).hexdigest()
        with self._lock:
            self._counts["compiles"] += 1
            if key is None:
                return None
            plan = self._cache.get(key)
            if plan is not None:
                self._cache.move_to_end(key)
                self._counts["cache_hits"] += 1
                return plan

            banned = frozenset(token for token, value in items if value <= self._hard_ban_threshold)
            if len(banned) >= self._vocab_size:
                self._counts["validation_errors"] += 1
                raise LogitBiasValidationError("logit_bias cannot ban the entire vocabulary")
            plan = CompiledLogitBiasPlanV3(
                key, self._vocab_size, tuple(token for token, _ in items),
                tuple(value for _, value in items), banned,
                tuple(token for token, value in items if value > 0 and token not in banned),
            )
            self._counts["cache_misses"] += 1
            if self._cache_limit:
                if len(self._cache) == self._cache_limit:
                    self._cache.popitem(last=False)
                self._cache[key] = plan
            return plan

    def apply_to_logits_numpy(
        self, plan: CompiledLogitBiasPlanV3 | None, logits: Any, *, in_place: bool = False,
    ) -> Any:
        error = None
        if (
            not isinstance(logits, np.ndarray) or logits.ndim not in (1, 2)
            or logits.dtype.kind != "f" or logits.dtype.itemsize not in (4, 8)
        ):
            error = "logits must be a 1D or 2D NumPy float32 or float64 array"
        elif plan is not None and logits.shape[-1] != plan.vocab_size:
            error = "logits trailing dimension must equal the plan vocabulary size"
        elif plan is not None and plan.token_ids and in_place and not logits.flags.writeable:
            error = "in-place bias application requires writable logits"
        if error is not None:
            with self._lock:
                self._counts["validation_errors"] += 1
            raise LogitBiasValidationError(error)

        result = logits if in_place else logits.copy()
        if plan is not None and plan.token_ids:
            _scatter(plan, result[np.newaxis, :] if result.ndim == 1 else result)
        with self._lock:
            self._counts["applications"] += 1
        return result

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {**self._counts, "cached_plans": len(self._cache)}
