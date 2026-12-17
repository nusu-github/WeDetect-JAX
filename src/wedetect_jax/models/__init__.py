"""Flax NNX model definitions for the WeDetect family."""

from wedetect_jax.models.convnext import ConvNeXtBackbone
from wedetect_jax.models.head import BNContrastiveHead, YOLOWorldHead, make_grid_priors
from wedetect_jax.models.neck import CSPRepBiFPANNeck
from wedetect_jax.models.qwen3_vl_preprocess import (
    compute_mrope_position_ids,
    format_generative_prompt,
    format_referring_prompt,
    load_qwen3_vl_tokenizer,
    patchify_image_np,
    patchify_video_np,
    precompute_vision_grid_arrays,
    prepare_ref_inputs,
    preprocess_image_pil,
    smart_resize,
)
from wedetect_jax.models.qwen3_vl_ref import (
    WeDetectRefModel,
    compute_mrope_position_ids_single,
    generate_text,
    sample_next_token,
)
from wedetect_jax.models.roi_align import roi_align_nhwc
from wedetect_jax.models.wedetect import (
    PromptMLPAdapter,
    WeDetectProposalTower,
    WeDetectVisionTower,
)
from wedetect_jax.models.xlm_roberta import XLMRobertaTextTower, tokenize_xlmr_prompts

__all__ = [
    "BNContrastiveHead",
    "CSPRepBiFPANNeck",
    "ConvNeXtBackbone",
    "PromptMLPAdapter",
    "WeDetectProposalTower",
    "WeDetectRefModel",
    "WeDetectVisionTower",
    "XLMRobertaTextTower",
    "YOLOWorldHead",
    "compute_mrope_position_ids",
    "compute_mrope_position_ids_single",
    "format_generative_prompt",
    "format_referring_prompt",
    "generate_text",
    "load_qwen3_vl_tokenizer",
    "make_grid_priors",
    "patchify_image_np",
    "patchify_video_np",
    "precompute_vision_grid_arrays",
    "prepare_ref_inputs",
    "preprocess_image_pil",
    "roi_align_nhwc",
    "sample_next_token",
    "smart_resize",
    "tokenize_xlmr_prompts",
]
