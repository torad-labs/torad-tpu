# cython: annotation_typing=False
"""Typed reads of one environment variable. No JAX imports.

A blank value is the same as an unset one, and a malformed value names the variable it came from.
"""

from __future__ import annotations

from collections.abc import Mapping


def env_text(env: Mapping[str, str], name: str) -> str | None:
    """Return the stripped value, or `None` when the variable is unset or blank."""
    raw = env.get(name)
    if raw is None:
        return None
    raw = raw.strip()
    return raw or None


def env_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env_text(env, name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None


def env_float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env_text(env, name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None


def env_flag(env: Mapping[str, str], name: str) -> bool:
    """Opt-in switches are on only for the exact value `1`."""
    return env_text(env, name) == "1"


def env_secret(env: Mapping[str, str], name: str) -> str | None:
    """Return a credential exactly as set: stripping would change the key other replicas share."""
    return env.get(name) or None
