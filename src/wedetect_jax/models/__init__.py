"""Flax NNX model definitions for the WeDetect family."""

from wedetect_jax.models.convnext import ConvNeXtBackbone
from wedetect_jax.models.head import BNContrastiveHead, YOLOWorldHead, make_grid_priors
from wedetect_jax.models.neck import CSPRepBiFPANNeck
from wedetect_jax.models.qwen3_vl_ref import (
    WeDetectRefModel,
    compute_mrope_position_ids_single,
    precompute_vision_grid_arrays,
)
from wedetect_jax.models.roi_align import roi_align_nhwc
from wedetect_jax.models.wedetect import WeDetectProposalTower, WeDetectVisionTower
from wedetect_jax.models.xlm_roberta import XLMRobertaTextTower

__all__ = [
    "ConvNeXtBackbone",
    "CSPRepBiFPANNeck",
    "BNContrastiveHead",
    "YOLOWorldHead",
    "make_grid_priors",
    "XLMRobertaTextTower",
    "WeDetectVisionTower",
    "WeDetectProposalTower",
    "roi_align_nhwc",
    "WeDetectRefModel",
    "precompute_vision_grid_arrays",
    "compute_mrope_position_ids_single",
]
