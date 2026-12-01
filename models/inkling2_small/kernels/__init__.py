"""Pallas TPU v5p kernels for Inkling 2 Small (4-chip v5p-8, 291K+ Claude Code serving)."""

from models.inkling2_small.kernels.attn_prologue import attn_prologue_decode_pallas
from models.inkling2_small.kernels.block_attn_res import block_attn_res_pallas
from models.inkling2_small.kernels.chunked_prefill_int8_attention import (
    rel_chunked_prefill_int8_pallas,
)
from models.inkling2_small.kernels.compressed_weights import (
    dense_int8_linear_pallas,
    moe_4bit_down_g32_pallas,
)
from models.inkling2_small.kernels.dspark_attention import (
    dspark_block_decode_global_splitk_pallas,
    dspark_block_decode_local_pallas,
    dspark_block_decode_pallas,
    dspark_qk_norm_rope_pallas,
    dspark_splitk_merge_pallas,
)
from models.inkling2_small.kernels.far_and_prefill_attention import (
    far_paged_decode_pallas,
    global_paged_decode_attention_pallas,
    rel_prefill_attention_pallas,
)
from models.inkling2_small.kernels.fused_qkv_mega_gemm import (
    attn_prologue_aligned_pallas,
    qkv_mega_int8_pallas,
)
from models.inkling2_small.kernels.ici_int8_collective import (
    int8_all_reduce_wire,
    int8_wire_dequant_sum_pallas,
    int8_wire_quantize_pallas,
    make_int8_all_reduce_collective,
)
from models.inkling2_small.kernels.kv_fwht_int4_attention import (
    adaptive_near_int8_far_fwht_int4_decode_pallas,
    adaptive_near_int8_far_k8v4_decode_pallas,
    far_paged_decode_fwht_int4_pallas,
    far_paged_decode_k8v4_pallas,
    global_paged_decode_fwht_int4_pallas,
    rel_paged_near_decode_fwht_int4_pallas,
)
from models.inkling2_small.kernels.kv_int8_attention import (
    far_paged_decode_int8_pallas,
    global_paged_decode_int8_pallas,
    rel_paged_near_decode_int8_pallas,
)
from models.inkling2_small.kernels.layer_sconv import layer_sconv_decode_pallas
from models.inkling2_small.kernels.moe_3bit_gate_up_situ import (
    moe_3bit_gate_up_situ_pallas,
)
from models.inkling2_small.kernels.moe_4bit_down import moe_4bit_down_pallas
from models.inkling2_small.kernels.moe_ragged_verify_banks import (
    moe_ragged_3bit_gate_up_situ_pallas,
    moe_ragged_4bit_down_g32_pallas,
    moe_ragged_verify_ep4_pallas,
    pack_ragged_expert_banks,
)
from models.inkling2_small.kernels.rel_grouped_and_prefix_attention import (
    private_suffix_merge_pallas,
    rel_spec_verify_paged_pallas,
    shared_prefix_paged_decode_pallas,
    shared_prefix_pages_pallas,
)
from models.inkling2_small.kernels.rel_paged_attention import (
    rel_paged_near_decode_pallas,
)
from models.inkling2_small.kernels.shared_prefix_int8_attention import (
    private_suffix_merge_int8_pallas,
    shared_prefix_paged_decode_int8_pallas,
    shared_prefix_pages_int8_pallas,
)
from models.inkling2_small.kernels.spec_verify_quant_attention import (
    adaptive_spec_verify_near_int8_far_fwht_int4_pallas,
    adaptive_spec_verify_near_int8_far_k8v4_pallas,
    far_spec_verify_splitk_fwht_int4_pallas,
    far_spec_verify_splitk_int8_pallas,
    far_spec_verify_splitk_k8v4_pallas,
    global_spec_verify_int8_pallas,
    rel_spec_verify_ring_int8_pallas,
    spec_verify_splitk_merge_gate_sink_pallas,
)
from models.inkling2_small.kernels.splitk_far_attention import (
    far_paged_decode_splitk_pallas,
    global_splitk_paged_decode_pallas,
    splitk_merge_gate_sink_pallas,
)
from models.inkling2_small.kernels.blockspec_paged_attention import (
    BLOCKSPEC_PAGE_SIZE,
    blockspec_far_splitk_pallas,
    chunked_prefill_attention_v3,
    global_paged_attention_v3,
    quantize_kv_tokens,
    scatter_global_kv_pages,
    swa_ring_attention_v3,
)
from models.inkling2_small.kernels.v3_flash_swa_and_prefill import (
    prefill_flash_band_pallas_v3,
    swa_ring_verify_flash_pallas_v3,
)
from models.inkling2_small.kernels.moe_w4a8_int4 import (
    W4A8_DEFAULT_GROUP_SIZE,
    W4A8ExpertWeights,
    W4A8TP4ExpertWeights,
    W8A8DenseWeight,
    choose_moe_max_tiles,
    dynamic_quantize_activations_i8,
    moe_ep4_w4a8_forward,
    moe_tp4_w4a8_forward,
    moe_tp4_w4a8_ref,
    pack_ep_ragged_tiles,
    pack_tp4_gu_weights_jax,
    quantize_w4a8_jax,
    quantize_w8a8_dense_jax,
    situ_activation,
    unpack_tp4_gu_weights_jax,
    w4a8_moe_down_rw_pallas,
    w4a8_moe_down_rw_ref,
    w4a8_moe_gate_up_situ_pallas,
    w4a8_moe_gate_up_situ_ref,
    w8a8_dense_linear,
    w8a8_dense_pallas_v3,
)
from models.inkling2_small.kernels.splitk_int8_attention import (
    far_paged_decode_splitk_int8_pallas,
    global_splitk_paged_decode_int8_pallas,
    rel_paged_near_ring_decode_int8_pallas,
)

__all__ = [
    # Core decoder-layer kernels
    "block_attn_res_pallas",
    "attn_prologue_decode_pallas",
    "layer_sconv_decode_pallas",
    "moe_3bit_gate_up_situ_pallas",
    "moe_4bit_down_pallas",
    "moe_4bit_down_g32_pallas",
    "dense_int8_linear_pallas",
    # BF16 attention kernels (decode, global far, Split-K, spec-verify, shared-prefix, prefill)
    "rel_paged_near_decode_pallas",
    "far_paged_decode_pallas",
    "global_paged_decode_attention_pallas",
    "rel_prefill_attention_pallas",
    "rel_spec_verify_paged_pallas",
    "shared_prefix_pages_pallas",
    "private_suffix_merge_pallas",
    "shared_prefix_paged_decode_pallas",
    "far_paged_decode_splitk_pallas",
    "splitk_merge_gate_sink_pallas",
    "global_splitk_paged_decode_pallas",
    # 291K+ INT8 KV attention kernels (decode, Split-K, SWA ring, shared-prefix, chunked prefill)
    "rel_paged_near_decode_int8_pallas",
    "far_paged_decode_int8_pallas",
    "global_paged_decode_int8_pallas",
    "far_paged_decode_splitk_int8_pallas",
    "global_splitk_paged_decode_int8_pallas",
    "rel_paged_near_ring_decode_int8_pallas",
    "shared_prefix_pages_int8_pallas",
    "private_suffix_merge_int8_pallas",
    "shared_prefix_paged_decode_int8_pallas",
    "rel_chunked_prefill_int8_pallas",
    # FWHT INT4 & Adaptive Near-INT8 / Far-FWHT-INT4 (+ K8V4) attention kernels
    "rel_paged_near_decode_fwht_int4_pallas",
    "far_paged_decode_fwht_int4_pallas",
    "far_paged_decode_k8v4_pallas",
    "global_paged_decode_fwht_int4_pallas",
    "adaptive_near_int8_far_fwht_int4_decode_pallas",
    "adaptive_near_int8_far_k8v4_decode_pallas",
    # Fused QKV Mega-GEMM, DSpark bidirectional RoPE & 291K quantized spec-verify
    "qkv_mega_int8_pallas",
    "attn_prologue_aligned_pallas",
    "dspark_qk_norm_rope_pallas",
    "dspark_block_decode_local_pallas",
    "dspark_block_decode_global_splitk_pallas",
    "dspark_splitk_merge_pallas",
    "dspark_block_decode_pallas",
    "rel_spec_verify_ring_int8_pallas",
    "far_spec_verify_splitk_int8_pallas",
    "far_spec_verify_splitk_fwht_int4_pallas",
    "far_spec_verify_splitk_k8v4_pallas",
    "spec_verify_splitk_merge_gate_sink_pallas",
    "global_spec_verify_int8_pallas",
    "adaptive_spec_verify_near_int8_far_fwht_int4_pallas",
    "adaptive_spec_verify_near_int8_far_k8v4_pallas",
    # INT8 ICI wire all-reduce & ragged zero-DMA verify-8 MoE banks
    "int8_wire_quantize_pallas",
    "int8_wire_dequant_sum_pallas",
    "int8_all_reduce_wire",
    "make_int8_all_reduce_collective",
    "pack_ragged_expert_banks",
    "moe_ragged_3bit_gate_up_situ_pallas",
    "moe_ragged_4bit_down_g32_pallas",
    "moe_ragged_verify_ep4_pallas",
    # Real-silicon v3 W4A8 native INT4 MoE (2,269 GB/s) & BlockSpec 291K Attention (213 us)
    "W4A8_DEFAULT_GROUP_SIZE",
    "W4A8ExpertWeights",
    "W4A8TP4ExpertWeights",
    "W8A8DenseWeight",
    "quantize_w4a8_jax",
    "quantize_w8a8_dense_jax",
    "dynamic_quantize_activations_i8",
    "w8a8_dense_linear",
    "w8a8_dense_pallas_v3",
    "situ_activation",
    "pack_tp4_gu_weights_jax",
    "unpack_tp4_gu_weights_jax",
    "w4a8_moe_gate_up_situ_ref",
    "w4a8_moe_down_rw_ref",
    "w4a8_moe_gate_up_situ_pallas",
    "w4a8_moe_down_rw_pallas",
    "pack_ep_ragged_tiles",
    "choose_moe_max_tiles",
    "moe_ep4_w4a8_forward",
    "moe_tp4_w4a8_ref",
    "moe_tp4_w4a8_forward",
    "BLOCKSPEC_PAGE_SIZE",
    "quantize_kv_tokens",
    "scatter_global_kv_pages",
    "blockspec_far_splitk_pallas",
    "global_paged_attention_v3",
    "swa_ring_attention_v3",
    "chunked_prefill_attention_v3",
]
