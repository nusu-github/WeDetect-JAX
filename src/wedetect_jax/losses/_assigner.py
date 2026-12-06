"""Pure JAX Batch Task-Aligned Assigner (TAL) matching upstream WeDetect.

Implements static-shape, JIT-compatible ground-truth assignment following
``BatchTaskAlignedAssigner`` from WeChatCV/WeDetect (TOOD / YOLOv6 / YOLO-World)
without any dynamic boolean indexing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

# Minimum positive denominator epsilon matching upstream YOLOv5/WeDetect CIoU.
_DEFAULT_CIOU_EPS: float = 1e-7


@dataclass(frozen=True, slots=True)
class TaskAlignedAssignerConfig:
    """Hyperparameters for :func:`batch_task_aligned_assign`.

    Attributes:
        topk: Number of highest-alignment candidate priors selected per ground-truth box.
        alpha: Classification probability exponent in the alignment metric ``s^alpha * iou^beta``.
        beta: Localization overlap exponent in the alignment metric ``s^alpha * iou^beta``.
        use_ciou: When ``True``, compute YOLOv5-style CIoU clamped to ``[0, 1]`` for overlaps;
            when ``False``, compute standard axis-aligned IoU.
        eps: Numerical stability constant used for center-in-GT testing and score normalization.
    """

    topk: int = 10
    alpha: float = 0.5
    beta: float = 6.0
    use_ciou: bool = True
    eps: float = 1e-9

    def __post_init__(self) -> None:
        if self.topk <= 0:
            msg = f"topk must be positive, got {self.topk}."
            raise ValueError(msg)
        if self.alpha < 0.0:
            msg = f"alpha must be non-negative, got {self.alpha}."
            raise ValueError(msg)
        if self.beta < 0.0:
            msg = f"beta must be non-negative, got {self.beta}."
            raise ValueError(msg)
        if self.eps <= 0.0:
            msg = f"eps must be positive, got {self.eps}."
            raise ValueError(msg)


class AssignResult(NamedTuple):
    """Static-shape outputs produced by :func:`batch_task_aligned_assign`.

    Attributes:
        assigned_labels: ``int32`` tensor of shape ``(B, N)`` giving the assigned class index for
            each foreground prior and ``num_classes`` for background priors.
        assigned_bboxes: ``float32`` tensor of shape ``(B, N, 4)`` giving the assigned ``xyxy``
            ground-truth box for each foreground prior (zeros for background priors).
        assigned_scores: ``float32`` tensor of shape ``(B, N, C)`` giving normalized soft
            task-aligned classification targets.
        fg_mask: ``bool`` tensor of shape ``(B, N)`` marking foreground (positive) priors.
    """

    assigned_labels: jax.Array
    assigned_bboxes: jax.Array
    assigned_scores: jax.Array
    fg_mask: jax.Array


def bbox_overlaps_iou(
    pred_bboxes: jax.Array,
    gt_bboxes: jax.Array,
    *,
    eps: float = 1e-9,
) -> jax.Array:
    """Compute elementwise axis-aligned IoU between broadcastable ``xyxy`` boxes.

    Args:
        pred_bboxes: Predicted boxes of shape ``(..., 4)`` in ``(x1, y1, x2, y2)`` format.
        gt_bboxes: Ground-truth boxes broadcastable to ``pred_bboxes`` in ``xyxy`` format.
        eps: Positive denominator constant preventing division by zero on degenerate boxes.

    Returns:
        ``float32`` IoU tensor of shape ``(...)`` in ``[0, 1]``.
    """
    pred = pred_bboxes.astype(jnp.float32)
    target = gt_bboxes.astype(jnp.float32)

    inter_lt = jnp.maximum(pred[..., :2], target[..., :2])
    inter_rb = jnp.minimum(pred[..., 2:], target[..., 2:])
    inter_wh = jnp.maximum(inter_rb - inter_lt, 0.0)
    overlap = inter_wh[..., 0] * inter_wh[..., 1]

    pred_wh = jnp.maximum(pred[..., 2:] - pred[..., :2], 0.0)
    target_wh = jnp.maximum(target[..., 2:] - target[..., :2], 0.0)
    area_pred = pred_wh[..., 0] * pred_wh[..., 1]
    area_target = target_wh[..., 0] * target_wh[..., 1]

    union = area_pred + area_target - overlap + eps
    return jnp.clip(overlap / union, 0.0, 1.0)


def bbox_overlaps_ciou(
    pred_bboxes: jax.Array,
    gt_bboxes: jax.Array,
    *,
    eps: float = _DEFAULT_CIOU_EPS,
) -> jax.Array:
    """Compute YOLOv5/WeDetect Complete-IoU (CIoU) between broadcastable ``xyxy`` boxes.

    Matches ``wedetect/models/assigner/batch_task_aligned_assigner.py`` and
    ``wedetect/models/losses/iou_loss.py`` exactly: uses YOLOv5's
    ``alpha = stop_gradient(v / (v - iou + 1 + eps))`` formulation and clamps the result to
    ``[-1.0, 1.0]``.

    Args:
        pred_bboxes: Predicted boxes of shape ``(..., 4)`` in ``(x1, y1, x2, y2)`` format.
        gt_bboxes: Target boxes broadcastable to ``pred_bboxes`` in ``xyxy`` format.
        eps: Positive numerical stability constant (upstream default ``1e-7``).

    Returns:
        ``float32`` CIoU tensor of shape ``(...)`` in ``[-1.0, 1.0]``.
    """
    pred = pred_bboxes.astype(jnp.float32)
    target = gt_bboxes.astype(jnp.float32)

    b1_x1, b1_y1, b1_x2, b1_y2 = pred[..., 0], pred[..., 1], pred[..., 2], pred[..., 3]
    b2_x1, b2_y1, b2_x2, b2_y2 = target[..., 0], target[..., 1], target[..., 2], target[..., 3]

    inter_w = jnp.maximum(jnp.minimum(b1_x2, b2_x2) - jnp.maximum(b1_x1, b2_x1), 0.0)
    inter_h = jnp.maximum(jnp.minimum(b1_y2, b2_y2) - jnp.maximum(b1_y1, b2_y1), 0.0)
    overlap = inter_w * inter_h

    w1 = b1_x2 - b1_x1
    h1 = b1_y2 - b1_y1
    w2 = b2_x2 - b2_x1
    h2 = b2_y2 - b2_y1
    union = (w1 * h1) + (w2 * h2) - overlap + eps

    # Add eps to heights before aspect-ratio division (exact upstream YOLOv5/WeDetect order).
    h1_safe = h1 + eps
    h2_safe = h2 + eps

    ious = overlap / union

    enclose_x1y1 = jnp.minimum(pred[..., :2], target[..., :2])
    enclose_x2y2 = jnp.maximum(pred[..., 2:], target[..., 2:])
    enclose_wh = jnp.maximum(enclose_x2y2 - enclose_x1y1, 0.0)
    enclose_area = jnp.square(enclose_wh[..., 0]) + jnp.square(enclose_wh[..., 1]) + eps

    rho2 = (
        jnp.square((b2_x1 + b2_x2) - (b1_x1 + b1_x2))
        + jnp.square((b2_y1 + b2_y2) - (b1_y1 + b1_y2))
    ) / 4.0

    wh_ratio = (4.0 / (math.pi**2)) * jnp.square(
        jnp.arctan(w2 / h2_safe) - jnp.arctan(w1 / h1_safe)
    )
    # Stop gradient on alpha matches upstream `with torch.no_grad():` for stable CIoU optimization.
    alpha_ciou = jax.lax.stop_gradient(wh_ratio / (wh_ratio - ious + (1.0 + eps)))

    ciou = ious - ((rho2 / enclose_area) + (alpha_ciou * wh_ratio))
    return jnp.clip(ciou, -1.0, 1.0)


def select_candidates_in_gts(
    priors_xy: jax.Array,
    gt_bboxes: jax.Array,
    *,
    eps: float = 1e-9,
) -> jax.Array:
    """Return a float32 mask marking priors whose center falls strictly inside each GT box.

    Args:
        priors_xy: Anchor center points of shape ``(N, 2)`` (or ``(N, >=2)`` using ``[:, :2]``).
        gt_bboxes: Ground-truth boxes of shape ``(B, M, 4)`` in ``xyxy`` format.
        eps: Strict interior margin (``min(px - x1, py - y1, x2 - px, y2 - py) > eps``).

    Returns:
        ``float32`` binary mask of shape ``(B, M, N)``.
    """
    pts = priors_xy[:, :2].astype(jnp.float32)  # (N, 2)
    gts = gt_bboxes.astype(jnp.float32)  # (B, M, 4)

    lt = pts[None, None, :, :] - gts[:, :, None, :2]  # (B, M, N, 2)
    rb = gts[:, :, None, 2:] - pts[None, None, :, :]  # (B, M, N, 2)
    deltas = jnp.concatenate([lt, rb], axis=-1)  # (B, M, N, 4)
    return (jnp.min(deltas, axis=-1) > eps).astype(jnp.float32)


def select_topk_candidates(
    alignment_metrics: jax.Array,
    topk: int,
    pad_bbox_flag: jax.Array,
) -> jax.Array:
    """Select the top-``k`` candidate priors per ground-truth box using ``jax.lax.top_k``.

    Args:
        alignment_metrics: Masked alignment metric tensor of shape ``(B, M, N)``.
        topk: Maximum number of candidate priors per ground-truth box.
        pad_bbox_flag: Valid GT indicator of shape ``(B, M, 1)`` (1 for valid, 0 for padded).

    Returns:
        ``float32`` binary candidate mask of shape ``(B, M, N)``.
    """
    batch_size, num_gt, num_priors = alignment_metrics.shape
    k = min(topk, num_priors)
    _, topk_idxs = jax.lax.top_k(alignment_metrics, k)  # (B, M, k)

    valid_gt = pad_bbox_flag.astype(jnp.bool_)  # (B, M, 1)
    topk_mask = jnp.broadcast_to(valid_gt, topk_idxs.shape)  # (B, M, k)
    safe_idxs = jnp.where(topk_mask, topk_idxs, jnp.zeros_like(topk_idxs))

    # Scatter-add into (B, M, N) avoids materializing an O(B * M * k * N) one-hot tensor
    # (~269 MB at 640x640 B=8, ~1.07 GB at 1280x1280 B=8) while preserving exact duplicate
    # counts for the upstream `where(is_in_topk > 1, 0, is_in_topk)` guard.
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None, None]
    m_idx = jnp.arange(num_gt, dtype=jnp.int32)[None, :, None]
    is_in_topk = (
        jnp.zeros((batch_size, num_gt, num_priors), dtype=jnp.float32)
        .at[b_idx, m_idx, safe_idxs]
        .add(topk_mask.astype(jnp.float32))
    )
    # Guard against any duplicate indices as in upstream `where(is_in_topk > 1, 0, is_in_topk)`.
    return jnp.where(is_in_topk > 1.0, 0.0, is_in_topk)


def select_highest_overlaps(
    pos_mask: jax.Array,
    overlaps: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Resolve multi-GT conflicts by assigning each prior to its highest-overlap GT box.

    Uses pure ``jnp.where`` without Python control flow on traced arrays so the conflict
    resolution compiles cleanly inside ``@jax.jit``.

    Args:
        pos_mask: Candidate assignment mask of shape ``(B, M, N)``.
        overlaps: Pairwise overlaps of shape ``(B, M, N)``.

    Returns:
        Tuple ``(assigned_gt_idxs, fg_mask_pre_prior, resolved_pos_mask)`` with shapes
        ``(B, N)``, ``(B, N)``, and ``(B, M, N)``.
    """
    num_gt = pos_mask.shape[1]
    fg_mask_pre_prior = jnp.sum(pos_mask, axis=1)  # (B, N)

    mask_multi_gts = fg_mask_pre_prior[:, None, :] > 1.0  # (B, 1, N)
    best_gt_idx = jnp.argmax(overlaps, axis=1)  # (B, N)
    is_max_overlaps = jax.nn.one_hot(best_gt_idx, num_gt, dtype=pos_mask.dtype)  # (B, N, M)
    is_max_overlaps = jnp.swapaxes(is_max_overlaps, 1, 2)  # (B, M, N)

    resolved_pos_mask = jnp.where(mask_multi_gts, is_max_overlaps, pos_mask)
    resolved_fg_mask = jnp.sum(resolved_pos_mask, axis=1)  # (B, N)
    assigned_gt_idxs = jnp.argmax(resolved_pos_mask, axis=1).astype(jnp.int32)  # (B, N)
    return assigned_gt_idxs, resolved_fg_mask, resolved_pos_mask


def batch_task_aligned_assign(
    pred_bboxes: jax.Array,
    pred_scores: jax.Array,
    priors: jax.Array,
    gt_labels: jax.Array,
    gt_bboxes: jax.Array,
    pad_bbox_flag: jax.Array,
    config: TaskAlignedAssignerConfig = TaskAlignedAssignerConfig(),
) -> AssignResult:
    """Assign ground-truth boxes to dense priors using Batch Task-Aligned Assignment.

    Matches upstream ``BatchTaskAlignedAssigner.forward`` in pure static-shape JAX. All outputs
    are wrapped in ``jax.lax.stop_gradient`` to match ``@torch.no_grad()``.

    Args:
        pred_bboxes: Decoded predicted ``xyxy`` boxes of shape ``(B, N, 4)``.
        pred_scores: Predicted class probabilities (post-sigmoid, in ``[0, 1]``) of shape
            ``(B, N, C)``.
        priors: Prior center points of shape ``(N, 2)`` or ``(N, 4)`` (first two coords are
            ``(cx, cy)``).
        gt_labels: Ground-truth class indices of shape ``(B, M)`` or ``(B, M, 1)``.
        gt_bboxes: Ground-truth ``xyxy`` boxes of shape ``(B, M, 4)``.
        pad_bbox_flag: Valid GT mask of shape ``(B, M)`` or ``(B, M, 1)`` (``True``/``1`` for
            real boxes, ``False``/``0`` for padded slots).
        config: Frozen :class:`TaskAlignedAssignerConfig`.

    Returns:
        :class:`AssignResult` containing ``assigned_labels``, ``assigned_bboxes``,
        ``assigned_scores``, and ``fg_mask``.
    """
    batch_size, num_priors, num_classes = pred_scores.shape
    num_gt = gt_bboxes.shape[1]

    if num_gt == 0:
        return AssignResult(
            assigned_labels=jnp.full((batch_size, num_priors), num_classes, dtype=jnp.int32),
            assigned_bboxes=jnp.zeros((batch_size, num_priors, 4), dtype=jnp.float32),
            assigned_scores=jnp.zeros((batch_size, num_priors, num_classes), dtype=jnp.float32),
            fg_mask=jnp.zeros((batch_size, num_priors), dtype=jnp.bool_),
        )

    pred_bboxes_sg = jax.lax.stop_gradient(pred_bboxes.astype(jnp.float32))
    pred_scores_sg = jax.lax.stop_gradient(jnp.clip(pred_scores.astype(jnp.float32), 0.0, 1.0))
    gt_bboxes_f32 = gt_bboxes.astype(jnp.float32)

    gt_labels_2d = gt_labels[..., 0] if gt_labels.ndim == 3 else gt_labels
    gt_labels_i32 = gt_labels_2d.astype(jnp.int32)  # (B, M)

    pad_flag_3d = pad_bbox_flag if pad_bbox_flag.ndim == 3 else pad_bbox_flag[..., None]
    pad_flag_f32 = (pad_flag_3d > 0).astype(jnp.float32)  # (B, M, 1)

    # Zero padded GT boxes so junk coordinates in masked slots cannot influence overlaps.
    gt_bboxes_clean = jnp.where(pad_flag_f32 > 0.0, gt_bboxes_f32, 0.0)

    # Gather predicted score for each GT's class across all priors -> (B, M, N).
    safe_gt_labels = jnp.clip(gt_labels_i32, 0, num_classes - 1)
    pred_scores_bcn = jnp.swapaxes(pred_scores_sg, 1, 2)  # (B, C, N)
    batch_idx = jnp.arange(batch_size)[:, None]
    bbox_scores = pred_scores_bcn[batch_idx, safe_gt_labels]  # (B, M, N)

    # Pairwise overlaps between GT boxes (B, M, 1, 4) and predicted boxes (B, 1, N, 4).
    if config.use_ciou:
        raw_overlaps = bbox_overlaps_ciou(
            pred_bboxes_sg[:, None, :, :],
            gt_bboxes_clean[:, :, None, :],
            eps=_DEFAULT_CIOU_EPS,
        )
        overlaps = jnp.maximum(raw_overlaps, 0.0)
    else:
        overlaps = bbox_overlaps_iou(
            pred_bboxes_sg[:, None, :, :],
            gt_bboxes_clean[:, :, None, :],
            eps=config.eps,
        )
    overlaps = overlaps * pad_flag_f32  # (B, M, N)

    alignment_metrics = jnp.power(bbox_scores, config.alpha) * jnp.power(overlaps, config.beta)

    is_in_gts = select_candidates_in_gts(priors[:, :2], gt_bboxes_clean, eps=config.eps)
    topk_mask = select_topk_candidates(
        alignment_metrics * is_in_gts,
        config.topk,
        pad_flag_f32,
    )
    pos_mask = topk_mask * is_in_gts * pad_flag_f32  # (B, M, N)

    assigned_gt_idxs, fg_mask_pre_prior, pos_mask = select_highest_overlaps(pos_mask, overlaps)
    fg_mask = fg_mask_pre_prior > 0.0  # (B, N)

    gathered_labels = gt_labels_i32[batch_idx, assigned_gt_idxs]  # (B, N)
    gathered_bboxes = gt_bboxes_clean[batch_idx, assigned_gt_idxs]  # (B, N, 4)
    safe_assigned_labels = jnp.where(gathered_labels < 0, 0, gathered_labels)

    one_hot_scores = jax.nn.one_hot(safe_assigned_labels, num_classes, dtype=jnp.float32)
    assigned_scores = jnp.where(fg_mask[..., None], one_hot_scores, 0.0)

    # Task-aligned soft target normalization matching upstream lines 275-281.
    pos_alignment = alignment_metrics * pos_mask
    pos_align_max = jnp.max(pos_alignment, axis=-1, keepdims=True)  # (B, M, 1)
    pos_overlaps_max = jnp.max(overlaps * pos_mask, axis=-1, keepdims=True)  # (B, M, 1)
    norm_align_metric = jnp.max(
        pos_alignment * pos_overlaps_max / (pos_align_max + config.eps),
        axis=-2,
    )[..., None]  # (B, N, 1)
    assigned_scores = assigned_scores * norm_align_metric

    assigned_labels = jnp.where(fg_mask, safe_assigned_labels, num_classes).astype(jnp.int32)
    assigned_bboxes = jnp.where(fg_mask[..., None], gathered_bboxes, 0.0).astype(jnp.float32)

    return AssignResult(
        assigned_labels=jax.lax.stop_gradient(assigned_labels),
        assigned_bboxes=jax.lax.stop_gradient(assigned_bboxes),
        assigned_scores=jax.lax.stop_gradient(assigned_scores),
        fg_mask=jax.lax.stop_gradient(fg_mask),
    )
