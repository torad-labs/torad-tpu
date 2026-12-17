# cython: annotation_typing=False
"""Attention backend selection, page boundaries, compiler parameters and relative bias."""

from __future__ import annotations

from typing import Any, Literal, Sequence

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu

from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE
from torad_tpu.kernels.defaults import REL_EXTENT


LOG2E = 1.4426950408889634
NEG_INF = -1e30


def _is_tpu_backend() -> bool:
    return jax.default_backend() == "tpu"


def _is_tpu_interpret_active() -> bool:
    """True while a Pallas TPU interpret context (`force_tpu_interpret_mode` / `set_tpu_interpret_mode`) is active.

    The single probe for every attention module. JAX 0.12 keeps this state only in
    `jax._src.config.pallas_tpu_interpret_mode_context_manager`; older releases exposed a getter.
    """
    getter = getattr(pltpu, "get_tpu_interpret_mode_state", None)
    if callable(getter):
        try:
            return getter() is not None
        except Exception:
            pass
    try:
        from jax._src import config as jax_config

        if jax_config.pallas_tpu_interpret_mode_context_manager.value is not None:
            return True
    except Exception:
        pass
    state = getattr(pltpu, "_INTERPRET_MODE_STATE", None)
    if state is not None:
        return getattr(state, "params", None) is not None
    return False


def _has_abstract_tpu_mesh() -> bool:
    try:
        mesh = jax.sharding.get_abstract_mesh()
        if mesh.abstract_device is None:
            return False
        kind = getattr(mesh.abstract_device, "device_kind", "")
        return "TPU" in str(kind).upper()
    except Exception:
        return False


def _should_use_pallas(use_pallas: bool | None, *, interpret: bool = False) -> bool:
    """Explicit `use_pallas` wins; `None` picks Pallas on a TPU target or under Pallas TPU interpret, else XLA."""
    if use_pallas is not None:
        return bool(use_pallas)
    return bool(interpret) or _is_tpu_backend() or _has_abstract_tpu_mesh() or _is_tpu_interpret_active()


def global_num_far_pages_v3(q_pos_min: jax.Array, *, page_size: int = BLOCKSPEC_PAGE_SIZE) -> jax.Array:
    """Number of leading logical pages a global layer reads through Far Split-K for queries `>= q_pos_min`.

    A page is Far only when every one of its tokens is at least `REL_EXTENT - 1` behind the earliest
    query, so no relative bias reaches it; the Near window covers `[n * page_size, q_pos_min)` instead.
    Anything that picks Far pages on the attention's behalf (Quest selection) must use this same count,
    or a page is dropped from both stages or attended by both.
    """
    far_tok_limit = jnp.maximum(q_pos_min.astype(jnp.int32) - REL_EXTENT + 1, 0)
    return far_tok_limit // page_size


def _mosaic_cparams(
    dimension_semantics: Sequence[Literal["parallel", "core_parallel", "subcore_parallel", "arbitrary"]],
    *,
    interpret: bool = False,
    vmem_limit_bytes: int | None = None,
    disable_semaphore_checks: bool = False,
) -> pltpu.CompilerParams:
    is_interp = bool(interpret) or _is_tpu_interpret_active()
    kw: dict[str, Any] = {"dimension_semantics": dimension_semantics}
    if vmem_limit_bytes is not None:
        kw["vmem_limit_bytes"] = int(vmem_limit_bytes)
    if disable_semaphore_checks:
        try:
            return pltpu.CompilerParams(
                **kw,
                disable_bounds_checks=(not is_interp),
                disable_semaphore_checks=(not is_interp),
            )
        except TypeError:
            pass
    try:
        return pltpu.CompilerParams(**kw, disable_bounds_checks=(not is_interp))
    except TypeError:
        return pltpu.CompilerParams(dimension_semantics=dimension_semantics)


# ---------------------------------------------------------------------------
# Fast TPU-Native Bounded Relative Position Bias (Zero-Big-Gather MXU + Toeplitz)
# ---------------------------------------------------------------------------
def _compute_rel_bias_fast(
    r: jax.Array,
    rel_bias_w: jax.Array,
    q_positions: jax.Array,
    k_positions: jax.Array,
    *,
    h_kv: int,
    k_start: jax.Array | int | None = None,
    q_contiguous: bool = False,
    is_self: bool = False,
) -> jax.Array:
    """Compute exact Inkling 2 bounded relative position bias `(B, H_kv, Q * g_ratio, W)` FP32.

    Eliminates multi-MB 4D gathers (`42 MB/layer` at `Q=512`) and avoids TPU minor-axis scalar gathers:
      1. **`is_self=True`** (`k_positions == q_positions == q0 + arange(Q)`): slices a static
         `(2*Q - 1, 16)` BF16 window (`< 128 KiB`), runs ONE BF16->FP32 MXU GEMM, and applies
         zero-gather Toeplitz `rel_shift` (`0` gathers, `0` `dynamic_slice`).
      2. **`k_start is not None`** (`k_positions == k_start + arange(W)`): dynamically slices a tiny
         `(Q + W - 1, 16)` BF16 window per sequence (`81 KiB` at `Q=512, W=2048`!) + BF16->FP32 MXU
         GEMM + zero-gather Toeplitz `rel_shift` when `q_contiguous` or `Q == 1` or `Q % 8 == 0`,
         or per-`(b, q)` `(W, 16)` `dynamic_slice` for arbitrary small non-8-aligned `Q`.
      3. **General circular/arbitrary `k_positions`** (`k_start is None`, e.g. `ring_pos`): uses
         128-lane tile-aligned `(1032, 128)` row gathers, tiled via `jax.lax.scan` in 32-query
         blocks when `Q > 32` so temporary gather buffers stay `<= ~1-2 MiB`.
    """
    bsz, q_len, h_q, d_rel = r.shape
    w_len = k_positions.shape[1]
    g_ratio = h_q // h_kv
    q_grp = q_len * g_ratio
    rbw_bf16 = rel_bias_w.astype(jnp.bfloat16)  # (REL_EXTENT, d_rel)

    # Path 1: Static Toeplitz self-bias (k_positions == q_positions == q0 + arange(Q))
    if is_self and w_len == q_len:
        slice_w = 2 * q_len - 1
        rbw_rev = rbw_bf16[::-1]
        pad_l = max(0, (q_len - 1) - (REL_EXTENT - 1))
        pad_r = q_len
        rbw_pad = jnp.pad(rbw_rev, ((pad_l, pad_r), (0, 0)))
        u_start = pad_l + (REL_EXTENT - 1) - (q_len - 1)
        rbw_win = rbw_pad[u_start : u_start + slice_w]  # (2*Q - 1, d_rel) bf16
        r_h = r.astype(jnp.bfloat16).reshape(bsz, q_len, h_kv, g_ratio, d_rel).transpose(0, 2, 3, 1, 4)
        sub = jnp.einsum("bhgqr,sr->bhgqs", r_h, rbw_win, preferred_element_type=jnp.float32)
        sub_p1 = jnp.pad(sub, ((0, 0), (0, 0), (0, 0), (0, 0), (0, 1)))
        flat = sub_p1.reshape(bsz, h_kv, g_ratio, q_len * (2 * q_len))
        sh = flat[:, :, :, q_len - 1 : q_len - 1 + q_len * slice_w].reshape(
            bsz, h_kv, g_ratio, q_len, slice_w
        )
        return sh[:, :, :, :, :q_len].transpose(0, 1, 3, 2, 4).reshape(bsz, h_kv, q_grp, q_len)

    # Path 2: Contiguous key range k_positions = k_start + arange(W) -> zero-gather dynamic_slice + MXU!
    if k_start is not None:
        k0 = jnp.broadcast_to(jnp.asarray(k_start, dtype=jnp.int32), (bsz,))
        rbw_rev = rbw_bf16[::-1]

        if q_contiguous or q_len == 1 or q_len % 8 == 0:
            if not q_contiguous and q_len > 8 and q_len % 8 == 0:
                # Group by 8 consecutive queries so multi-group non-contiguous callers remain exact
                n_grp8 = q_len // 8
                r_8 = r.reshape(bsz * n_grp8, 8, h_q, d_rel)
                qp_8 = q_positions.reshape(bsz * n_grp8, 8)
                k0_8 = jnp.repeat(k0, n_grp8, axis=0)
                kp_8 = jnp.repeat(k_positions, n_grp8, axis=0)
                out_8 = _compute_rel_bias_fast(
                    r_8, rel_bias_w, qp_8, kp_8, h_kv=h_kv, k_start=k0_8, q_contiguous=True
                )
                return out_8.reshape(bsz, n_grp8, h_kv, 8 * g_ratio, w_len).transpose(0, 2, 1, 3, 4).reshape(
                    bsz, h_kv, q_grp, w_len
                )

            slice_w = q_len + w_len - 1
            rbw_pad = jnp.pad(rbw_rev, ((slice_w, slice_w + 1), (0, 0)))
            q0 = q_positions[:, 0]
            delta = q0 - k0
            raw_start = slice_w + (REL_EXTENT - 1) - delta - (q_len - 1)
            u_start_arr = jnp.where(k0 >= 0, jnp.clip(raw_start, 0, slice_w + REL_EXTENT), slice_w + REL_EXTENT)
            r_h = r.astype(jnp.bfloat16).reshape(bsz, q_len, h_kv, g_ratio, d_rel).transpose(0, 2, 3, 1, 4)

            if bsz == 1:
                rbw_win = jax.lax.dynamic_slice(rbw_pad, (u_start_arr[0], 0), (slice_w, d_rel))
                sub = jnp.einsum("bhgqr,sr->bhgqs", r_h, rbw_win, preferred_element_type=jnp.float32)
            else:
                rbw_win = jax.vmap(lambda us: jax.lax.dynamic_slice(rbw_pad, (us, 0), (slice_w, d_rel)))(u_start_arr)
                sub = jnp.einsum("bhgqr,bsr->bhgqs", r_h, rbw_win, preferred_element_type=jnp.float32)

            sub_p1 = jnp.pad(sub, ((0, 0), (0, 0), (0, 0), (0, 0), (0, 1)))
            flat = sub_p1.reshape(bsz, h_kv, g_ratio, q_len * (q_len + w_len))
            sh = flat[:, :, :, q_len - 1 : q_len - 1 + q_len * slice_w].reshape(
                bsz, h_kv, g_ratio, q_len, slice_w
            )
            return sh[:, :, :, :, :w_len].transpose(0, 1, 3, 2, 4).reshape(bsz, h_kv, q_grp, w_len)

        # Arbitrary q_positions (1 < Q < 8): per-(b, q) contiguous slice on (W, d_rel), zero gather!
        rbw_pad = jnp.pad(rbw_rev, ((w_len, w_len), (0, 0)))
        delta = q_positions - k0[:, None]
        raw_start = w_len + (REL_EXTENT - 1) - delta
        u_start_arr = jnp.where(
            k0[:, None] >= 0, jnp.clip(raw_start, 0, w_len + REL_EXTENT), w_len + REL_EXTENT
        ).reshape(bsz * q_len)
        rbw_win = jax.vmap(lambda us: jax.lax.dynamic_slice(rbw_pad, (us, 0), (w_len, d_rel)))(u_start_arr)
        r_flat = r.astype(jnp.bfloat16).reshape(bsz * q_len, h_kv, g_ratio, d_rel)
        out = jnp.einsum("nhgr,nwr->nhgw", r_flat, rbw_win, preferred_element_type=jnp.float32)
        return out.reshape(bsz, q_len, h_kv, g_ratio, w_len).transpose(0, 2, 1, 3, 4).reshape(
            bsz, h_kv, q_grp, w_len
        )

    # Path 3: Arbitrary/circular k_positions (e.g. SWA ring_pos)
    if q_len > 32:
        q_step = 32
        n_steps = (q_len + q_step - 1) // q_step
        q_pad_len = n_steps * q_step
        pad_q = q_pad_len - q_len
        if pad_q > 0:
            r_in = jnp.pad(r, ((0, 0), (0, pad_q), (0, 0), (0, 0)))
            qp_last = q_positions[:, -1:] + jnp.arange(1, pad_q + 1, dtype=jnp.int32)[None, :]
            qp_in = jnp.concatenate([q_positions, qp_last], axis=1)
        else:
            r_in = r
            qp_in = q_positions

        r_steps = r_in.reshape(bsz, n_steps, q_step, h_q, d_rel).transpose(1, 0, 2, 3, 4)
        qp_steps = qp_in.reshape(bsz, n_steps, q_step).transpose(1, 0, 2)

        def _step_fn(_, step_inp):
            r_s, qp_s = step_inp
            rb_s = _compute_rel_bias_fast(r_s, rel_bias_w, qp_s, k_positions, h_kv=h_kv)
            return None, rb_s

        _, rb_steps = jax.lax.scan(_step_fn, None, (r_steps, qp_steps))
        return rb_steps.transpose(1, 2, 0, 3, 4).reshape(bsz, h_kv, q_pad_len * g_ratio, w_len)[
            :, :, :q_grp, :
        ]

    if q_len % 8 == 0 and d_rel == 16:
        # Pack 8 consecutive query offsets into a single 128-wide TPU lane (`q_len <= 32` -> `<= 4` groups!)
        # On x86 CPUs without AVX-512 BF16, jaxlib 0.12's LLVM hits `Cannot select: v8bf16 = VBROADCAST`
        # on a 128-wide bf16 gather inside `lax.scan`; gather in f32 on CPU and cast back to bf16 (bit-exact).
        _cpu_safe = jax.default_backend() == "cpu" and not _has_abstract_tpu_mesh()
        rbw_src = rbw_bf16.astype(jnp.float32) if _cpu_safe else rbw_bf16
        rbw_p = jnp.pad(rbw_src, ((7, 8), (0, 0)), constant_values=0.0)  # (1039, 16)
        rbw_8 = jnp.concatenate(
            [rbw_p[q : q + (REL_EXTENT + 8)] for q in range(8)], axis=-1
        )  # (1032, 128) bf16 — exact TPU lane width!
        n_grp = q_len // 8
        q0 = q_positions[:, 0::8]  # (B, n_grp)
        d0 = q0[:, :, None] - k_positions[:, None, :]  # (B, n_grp, W)
        valid_d0 = (k_positions[:, None, :] >= 0) & (d0 >= -7) & (d0 < REL_EXTENT)
        s_idx = jnp.where(valid_d0, d0 + 7, REL_EXTENT + 7)
        rel_128 = rbw_8[s_idx]  # (B, n_grp, W, 128) — exact 128-wide row gather!
        if _cpu_safe:
            rel_v = rel_128.reshape(bsz, n_grp, w_len, 8, 16)
            r_g = r.astype(jnp.bfloat16).astype(jnp.float32).reshape(bsz, n_grp, 8, h_kv, g_ratio, 16)
        else:
            rel_v = rel_128.reshape(bsz, n_grp, w_len, 8, 16)
            r_g = r.astype(jnp.bfloat16).reshape(bsz, n_grp, 8, h_kv, g_ratio, 16)
        rb = jnp.einsum(
            "bnokhr,bnwor->bknohw",
            r_g,
            rel_v,
            preferred_element_type=jnp.float32,
        )  # (B, H_kv, n_grp, 8, g_ratio, W)
        return rb.reshape(bsz, h_kv, q_grp, w_len)

    # Small Q (e.g. Q=1 decode): direct rank-16 gather on (1025, 16) + BF16 MXU dot
    rbw_pad = jnp.pad(rbw_bf16, ((0, 1), (0, 0)), constant_values=0.0)  # (1025, 16)
    dist = q_positions[:, :, None] - k_positions[:, None, :]            # (B, Q, W)
    rel_idx = jnp.where((k_positions[:, None, :] >= 0) & (dist >= 0) & (dist < REL_EXTENT), dist, REL_EXTENT)
    rel_vecs = rbw_pad[rel_idx]                                         # (B, Q, W, 16) bf16
    r_h = r.astype(jnp.bfloat16).reshape(bsz, q_len, h_kv, g_ratio, d_rel)
    rb = jnp.einsum(
        "bqkhr,bqwr->bkqhw", r_h, rel_vecs, preferred_element_type=jnp.float32
    )  # (B, H_kv, Q, g_ratio, W)
    return rb.reshape(bsz, h_kv, q_grp, w_len)
