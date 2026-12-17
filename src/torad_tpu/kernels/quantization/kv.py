"""Compatibility surface for the FWHT-rotated INT4 KV stack (291K global KV, mixed ragged trunk).

The implementation lives with its owners; every name previously defined here is re-exported
explicitly so existing importers keep working:

  - `torad_tpu.kernels.quantization.kv_layout`: page size and INT4 nibble layout constants.
  - `torad_tpu.kernels.quantization.fwht`: `fwht_rotate_128` and the Hadamard sign matrices.
  - `torad_tpu.kernels.quantization.kv_fwht_int4`: INT4 quantize / pack / dequantize / scatter / evict.
  - `torad_tpu.kernels.attention.fwht_int4`: Split-K global attention over FWHT-INT4 pools.
  - `torad_tpu.kernels.primitives.mixed_trunk`: mixed ragged prefill + decode trunk and roofline.

Nothing in this module may be imported by the modules above (it sits on top of them).
"""

from __future__ import annotations

from torad_tpu.kernels.attention.fwht_int4 import (
    _far_splitk_fwht_int4_partials_pallas,
    adaptive_near_int8_far_fwht_int4_v3,
    blockspec_far_splitk_fwht_int4_v3,
    global_paged_attention_fwht_int4_v3,
)
from torad_tpu.kernels.primitives.mixed_trunk import (
    TRUNK_TOKEN_BUCKETS,
    MixedStepRooflineReport,
    MixedTrunkBatch,
    _local_causal_rel_sink_attention,
    estimate_mixed_step_speedup,
    pack_mixed_tokens_for_dense_and_moe,
    plan_mixed_prefill_decode_step,
    run_mixed_trunk_swa_moe_layer_v3,
    split_mixed_trunk_activations,
    unpack_mixed_tokens_from_dense_and_moe,
)
from torad_tpu.kernels.quantization.fwht import (
    INV_SQRT_128,
    OUTLIER_SMOOTHING_FACTOR_128,
    fwht_rotate_128,
    get_fwht_128_bf16,
    get_fwht_sign_128_bf16,
)
from torad_tpu.kernels.quantization.kv_fwht_int4 import (
    dequant_kv_fwht_int4_v3,
    dequant_unpack_int4_v3,
    dequant_v_for_fwht_int4_v3,
    evict_v3_int8_page_to_fwht_int4,
    quantize_kv_fwht_int4_v3,
    quantize_kv_fwht_native_int4_v3,
    quantize_kv_k8v4_for_v3,
    quantize_tensor_fwht_int4_v3,
    scatter_global_kv_fwht_int4_pages_v3,
)
from torad_tpu.kernels.quantization.kv_layout import (
    INT4_NIBBLE_OFFSET,
    INT4_QMAX,
    V3_PACKED_HEAD_DIM,
    V3_PAGE_SIZE,
)

__all__ = [
    "INT4_NIBBLE_OFFSET",
    "INT4_QMAX",
    "INV_SQRT_128",
    "MixedStepRooflineReport",
    "MixedTrunkBatch",
    "OUTLIER_SMOOTHING_FACTOR_128",
    "TRUNK_TOKEN_BUCKETS",
    "V3_PACKED_HEAD_DIM",
    "V3_PAGE_SIZE",
    "_far_splitk_fwht_int4_partials_pallas",
    "_local_causal_rel_sink_attention",
    "adaptive_near_int8_far_fwht_int4_v3",
    "blockspec_far_splitk_fwht_int4_v3",
    "dequant_kv_fwht_int4_v3",
    "dequant_unpack_int4_v3",
    "dequant_v_for_fwht_int4_v3",
    "estimate_mixed_step_speedup",
    "evict_v3_int8_page_to_fwht_int4",
    "fwht_rotate_128",
    "get_fwht_128_bf16",
    "get_fwht_sign_128_bf16",
    "global_paged_attention_fwht_int4_v3",
    "pack_mixed_tokens_for_dense_and_moe",
    "plan_mixed_prefill_decode_step",
    "quantize_kv_fwht_int4_v3",
    "quantize_kv_fwht_native_int4_v3",
    "quantize_kv_k8v4_for_v3",
    "quantize_tensor_fwht_int4_v3",
    "run_mixed_trunk_swa_moe_layer_v3",
    "scatter_global_kv_fwht_int4_pages_v3",
    "split_mixed_trunk_activations",
    "unpack_mixed_tokens_from_dense_and_moe",
]
