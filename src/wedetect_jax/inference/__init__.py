"""High-level inference preprocessing, NMS, visualization, and predictors.

Canonical import path: ``wedetect_jax.inference``.
"""

from wedetect_jax.inference._nms import (
    batched_nms_numpy,
    filter_scores_and_topk,
    nms_numpy,
    postprocess_detections,
    proposal_nms,
)
from wedetect_jax.inference._predictors import (
    DetectionResult,
    ProposalResult,
    ReferringResult,
    WeDetectAnythingPredictor,
    WeDetectPredictor,
    WeDetectRefPredictor,
    WeDetectUniPredictor,
)
from wedetect_jax.inference._preprocess import (
    DEFAULT_LETTERBOX_PAD_VALUE,
    LetterboxResult,
    letterbox_batch_jax,
    letterbox_image,
    letterbox_image_jax,
    load_image_rgb,
    rescale_bboxes,
)
from wedetect_jax.inference._visualize import draw_detections

__all__ = [
    "DEFAULT_LETTERBOX_PAD_VALUE",
    "DetectionResult",
    "LetterboxResult",
    "ProposalResult",
    "ReferringResult",
    "WeDetectAnythingPredictor",
    "WeDetectPredictor",
    "WeDetectRefPredictor",
    "WeDetectUniPredictor",
    "batched_nms_numpy",
    "draw_detections",
    "filter_scores_and_topk",
    "letterbox_batch_jax",
    "letterbox_image",
    "letterbox_image_jax",
    "load_image_rgb",
    "nms_numpy",
    "postprocess_detections",
    "proposal_nms",
    "rescale_bboxes",
]
