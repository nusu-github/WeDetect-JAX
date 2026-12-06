"""Losses, task-aligned assigner, and evaluation metrics for WeDetect-JAX.

Canonical import path: ``wedetect_jax.losses``.
"""

from wedetect_jax.losses._assigner import (
    AssignResult,
    TaskAlignedAssignerConfig,
    batch_task_aligned_assign,
    bbox_overlaps_ciou,
    bbox_overlaps_iou,
    select_candidates_in_gts,
    select_highest_overlaps,
    select_topk_candidates,
)
from wedetect_jax.losses._detection import (
    DetectionLossBreakdown,
    DetectionLossConfig,
    bbox2distance,
    bce_with_logits_loss,
    ciou_loss,
    dfl_loss,
    distance2bbox,
    wedetect_detection_loss,
)
from wedetect_jax.losses._metrics import (
    DEFAULT_COCO_IOU_THRESHOLDS,
    DetectionAPResult,
    ProposalRecallResult,
    RetrievalMetricsResult,
    compute_detection_ap,
    compute_proposal_recall,
    compute_referring_accuracy,
    compute_retrieval_metrics,
    evaluate_retrieval_sets,
    pairwise_iou_numpy,
)
from wedetect_jax.losses._referring import (
    compute_referring_targets,
    lm_cross_entropy_loss,
    sigmoid_focal_loss,
)

__all__ = [
    "DEFAULT_COCO_IOU_THRESHOLDS",
    "AssignResult",
    "DetectionAPResult",
    "DetectionLossBreakdown",
    "DetectionLossConfig",
    "ProposalRecallResult",
    "RetrievalMetricsResult",
    "TaskAlignedAssignerConfig",
    "batch_task_aligned_assign",
    "bbox2distance",
    "bbox_overlaps_ciou",
    "bbox_overlaps_iou",
    "bce_with_logits_loss",
    "ciou_loss",
    "compute_detection_ap",
    "compute_proposal_recall",
    "compute_referring_accuracy",
    "compute_referring_targets",
    "compute_retrieval_metrics",
    "dfl_loss",
    "distance2bbox",
    "evaluate_retrieval_sets",
    "lm_cross_entropy_loss",
    "pairwise_iou_numpy",
    "select_candidates_in_gts",
    "select_highest_overlaps",
    "select_topk_candidates",
    "sigmoid_focal_loss",
    "wedetect_detection_loss",
]
