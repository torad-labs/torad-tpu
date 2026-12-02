"""Inkling-2 Vision (`inkling2v`) encoder, preprocessing, negative token allocation, and PDF tools."""

from models.inkling2_small.loader.mmproj_loader import (
    ABLITERATED_MMPROJ_GGUF_URL,
    ABLITERATED_MMPROJ_SHA256,
    ABLITERATED_MMPROJ_SHA256_PREFIX,
    Inkling2vWeights,
    load_inkling2v_weights,
    resolve_or_download_mmproj_gguf,
)
from models.inkling2_small.vision.inkling2v import (
    EncodedVisionPart,
    Inkling2vEncoder,
    MAX_VISION_NEG_ID,
    MIN_VISION_NEG_ID,
    PreprocessedImage,
    allocate_image_token_span,
    apply_2d_axial_rope,
    calc_size_preserved_ratio,
    ensure_multimodal_runtime_deps,
    extract_pdf_multimodal_parts,
    interpolate_position_embeddings_2d,
    preprocess_inkling2v_image,
    spatial_merge_2x2,
)

__all__ = [
    "ABLITERATED_MMPROJ_GGUF_URL",
    "ABLITERATED_MMPROJ_SHA256",
    "ABLITERATED_MMPROJ_SHA256_PREFIX",
    "EncodedVisionPart",
    "Inkling2vEncoder",
    "Inkling2vWeights",
    "MAX_VISION_NEG_ID",
    "MIN_VISION_NEG_ID",
    "PreprocessedImage",
    "allocate_image_token_span",
    "apply_2d_axial_rope",
    "calc_size_preserved_ratio",
    "ensure_multimodal_runtime_deps",
    "extract_pdf_multimodal_parts",
    "interpolate_position_embeddings_2d",
    "load_inkling2v_weights",
    "preprocess_inkling2v_image",
    "resolve_or_download_mmproj_gguf",
    "spatial_merge_2x2",
]
