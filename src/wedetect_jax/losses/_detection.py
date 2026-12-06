"""Pure JAX WeDetect detection losses (BCE, CIoU, DFL, and combined detection loss).

All functions operate on static shapes with pure masking (no dynamic boolean indexing) so the
entire training objective compiles cleanly inside ``@jax.jit`` and ``@nnx.jit``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import optax

from wedetect_jax.losses._assigner import (
    TaskAlignedAssignerConfig,
    batch_task_aligned_assign,
    bbox_overlaps_ciou,
)

type ReductionMode = Literal["none", "mean", "sum"]


@dataclass(frozen=True, slots=True)
class DetectionLossConfig:
    """Loss weights and assigner settings matching upstream WeDetect / YOLO-World configs.

    Attributes:
        cls_weight: Classification BCE loss multiplier (upstream default ``0.5``).
        bbox_weight: Box CIoU loss multiplier (upstream default ``7.5``).
        dfl_weight: Distribution Focal Loss multiplier (upstream ``1.5 / 4 = 0.375``).
        reg_max: Number of discrete DFL bins per box side (upstream default ``16``).
        assigner: Frozen :class:`TaskAlignedAssignerConfig`.
        scale_by_batch_size: When ``True``, multiplies loss terms by ``batch_size`` to match
            MMDetection / YOLO-World's ``loss * num_imgs`` DDP scaling convention.
    """

    cls_weight: float = 0.5
    bbox_weight: float = 7.5
    dfl_weight: float = 0.375
    reg_max: int = 16
    assigner: TaskAlignedAssignerConfig = field(default_factory=TaskAlignedAssignerConfig)
    scale_by_batch_size: bool = False

    def __post_init__(self) -> None:
        if self.cls_weight < 0.0:
            msg = f"cls_weight must be non-negative, got {self.cls_weight}."
            raise ValueError(msg)
        if self.bbox_weight < 0.0:
            msg = f"bbox_weight must be non-negative, got {self.bbox_weight}."
            raise ValueError(msg)
        if self.dfl_weight < 0.0:
            msg = f"dfl_weight must be non-negative, got {self.dfl_weight}."
            raise ValueError(msg)
        if self.reg_max < 2:
            msg = f"reg_max must be >= 2, got {self.reg_max}."
            raise ValueError(msg)


class DetectionLossBreakdown(NamedTuple):
    """Scalar loss breakdown returned by :func:`wedetect_detection_loss`."""

    total_loss: jax.Array
    loss_cls: jax.Array
    loss_bbox: jax.Array
    loss_dfl: jax.Array
    num_positives: jax.Array


def distance2bbox(
    points: jax.Array,
    distances: jax.Array,
    strides: jax.Array | None = None,
) -> jax.Array:
    """Decode anchor-free ``(l, t, r, b)`` distances into ``(x1, y1, x2, y2)`` boxes.

    Args:
        points: Prior centers ``(cx, cy)`` of shape ``(..., 2)``.
        distances: Predicted distances ``(l, t, r, b)`` of shape ``(..., 4)``.
        strides: Optional per-prior stride broadcastable to ``distances[..., :1]``.

    Returns:
        Decoded ``float32`` ``xyxy`` boxes of shape ``(..., 4)``.
    """
    pts = points.astype(jnp.float32)
    dist = distances.astype(jnp.float32)
    if strides is not None:
        stride_arr = strides.astype(jnp.float32)
        if stride_arr.ndim < dist.ndim:
            stride_arr = stride_arr[..., None]
        dist = dist * stride_arr
    x1 = pts[..., 0] - dist[..., 0]
    y1 = pts[..., 1] - dist[..., 1]
    x2 = pts[..., 0] + dist[..., 2]
    y2 = pts[..., 1] + dist[..., 3]
    return jnp.stack([x1, y1, x2, y2], axis=-1)


def bbox2distance(
    points: jax.Array,
    bboxes: jax.Array,
    *,
    max_dis: float = 15.0,
    eps: float = 0.01,
) -> jax.Array:
    """Encode ``xyxy`` boxes into clipped ``(l, t, r, b)`` DFL target distances.

    Matches ``WeDetectDistancePointBBoxCoder.encode`` (``max_dis = reg_max - 1``, ``eps = 0.01``
    so continuous targets stay strictly below ``max_dis`` for two-bin DFL interpolation).

    Args:
        points: Prior centers ``(cx, cy)`` in stride-normalized coordinates, shape ``(..., 2)``.
        bboxes: Target ``xyxy`` boxes in stride-normalized coordinates, shape ``(..., 4)``.
        max_dis: Upper bin index ``reg_max - 1`` (default ``15.0``).
        eps: Margin keeping encoded distances strictly less than ``max_dis`` (default ``0.01``).

    Returns:
        ``float32`` distances ``(l, t, r, b)`` clipped to ``[0.0, max_dis - eps]``.
    """
    pts = points.astype(jnp.float32)
    boxes = bboxes.astype(jnp.float32)
    left = pts[..., 0] - boxes[..., 0]
    top = pts[..., 1] - boxes[..., 1]
    right = boxes[..., 2] - pts[..., 0]
    bottom = boxes[..., 3] - pts[..., 1]
    return jnp.clip(jnp.stack([left, top, right, bottom], axis=-1), 0.0, max_dis - eps)


def ciou_loss(
    pred_bboxes: jax.Array,
    target_bboxes: jax.Array,
    *,
    eps: float = 1e-7,
) -> jax.Array:
    """Compute per-box YOLOv5/WeDetect Complete-IoU loss ``1 - CIoU``.

    Args:
        pred_bboxes: Predicted ``xyxy`` boxes of shape ``(..., 4)``.
        target_bboxes: Target ``xyxy`` boxes broadcastable to ``pred_bboxes``.
        eps: Numerical stability constant passed to :func:`bbox_overlaps_ciou`.

    Returns:
        ``float32`` per-box CIoU loss of shape ``(...)`` in ``[0.0, 2.0]``.
    """
    return 1.0 - bbox_overlaps_ciou(pred_bboxes, target_bboxes, eps=eps)


def dfl_loss(pred_dist: jax.Array, target_ltrb: jax.Array) -> jax.Array:
    """Compute elementwise continuous Distribution Focal Loss (DFL).

    For each continuous target ``y in [0, reg_max - 1)``, interpolates cross-entropy linearly
    between adjacent integer bins ``y_l = floor(y)`` and ``y_r = y_l + 1``:
    ``w_l * CE(pred, y_l) + w_r * CE(pred, y_r)`` where ``w_r = y - y_l``, ``w_l = 1 - w_r``.

    Args:
        pred_dist: Raw distribution logits of shape ``(..., reg_max)``.
        target_ltrb: Continuous distance targets of shape ``(...)``.

    Returns:
        ``float32`` elementwise DFL loss of shape ``(...)``.
    """
    logits = pred_dist.astype(jnp.float32)
    reg_max = logits.shape[-1]
    # Keep targets strictly inside [0, reg_max - 1) so y_l + 1 is always a valid bin index.
    target = jnp.clip(target_ltrb.astype(jnp.float32), 0.0, float(reg_max - 1) - 1e-4)

    dis_left = jnp.floor(target).astype(jnp.int32)
    dis_right = jnp.minimum(dis_left + 1, reg_max - 1)
    weight_right = target - dis_left.astype(jnp.float32)
    weight_left = 1.0 - weight_right

    log_probs = jax.nn.log_softmax(logits, axis=-1)
    ce_left = -jnp.take_along_axis(log_probs, dis_left[..., None], axis=-1)[..., 0]
    ce_right = -jnp.take_along_axis(log_probs, dis_right[..., None], axis=-1)[..., 0]
    return weight_left * ce_left + weight_right * ce_right


def bce_with_logits_loss(
    logits: jax.Array,
    targets: jax.Array,
    *,
    reduction: ReductionMode = "mean",
) -> jax.Array:
    """Numerically stable binary cross-entropy with raw logits via Optax.

    Args:
        logits: Unnormalized classification logits of arbitrary shape.
        targets: Target probabilities/scores in ``[0, 1]`` with the same shape as ``logits``.
        reduction: ``"none"`` (elementwise), ``"mean"``, or ``"sum"``.

    Returns:
        ``float32`` BCE loss tensor (elementwise or scalar depending on ``reduction``).
    """
    elementwise = optax.sigmoid_binary_cross_entropy(
        logits.astype(jnp.float32),
        targets.astype(jnp.float32),
    )
    if reduction == "none":
        return elementwise
    if reduction == "mean":
        return jnp.mean(elementwise)
    if reduction == "sum":
        return jnp.sum(elementwise)
    msg = f"Unsupported reduction mode: {reduction!r}. Expected 'none', 'mean', or 'sum'."
    raise ValueError(msg)


def wedetect_detection_loss(
    cls_scores: jax.Array,
    bbox_preds: jax.Array,
    bbox_dist_preds: jax.Array,
    gt_bboxes: jax.Array,
    gt_labels: jax.Array,
    gt_mask: jax.Array,
    priors: jax.Array,
    strides: jax.Array,
    config: DetectionLossConfig = DetectionLossConfig(),
    *,
    bbox_preds_are_distances: bool = False,
) -> DetectionLossBreakdown:
    """Compute the full static-shape WeDetect detection loss (TAL + BCE + CIoU + DFL).

    Matches upstream ``YOLOWorldHead.loss_by_feat`` normalization:
    all three loss terms are normalized by ``assigned_scores_sum = max(assigned_scores.sum(), 1.0)``
    and weighted by ``(cls_weight, bbox_weight, dfl_weight)`` (plus optional ``batch_size``
    scaling when ``config.scale_by_batch_size=True``).

    Args:
        cls_scores: Raw classification logits of shape ``(B, N, C)``.
        bbox_preds: Predicted boxes of shape ``(B, N, 4)``, either decoded pixel-space ``xyxy``
            (default) or stride-unit ``(l, t, r, b)`` distances when
            ``bbox_preds_are_distances=True``.
        bbox_dist_preds: Raw DFL logits of shape ``(B, N, 4 * reg_max)`` or ``(B, N, 4, reg_max)``.
        gt_bboxes: Padded ground-truth ``xyxy`` boxes of shape ``(B, M, 4)``.
        gt_labels: Padded ground-truth class indices of shape ``(B, M)`` or ``(B, M, 1)``.
        gt_mask: Valid GT mask of shape ``(B, M)`` or ``(B, M, 1)`` (``True``/``1`` for real GTs).
        priors: Prior center coordinates of shape ``(N, 2)`` or ``(N, 4)``.
        strides: Per-prior feature-map strides of shape ``(N,)`` or ``(N, 1)``.
        config: Frozen :class:`DetectionLossConfig`.
        bbox_preds_are_distances: Set ``True`` if ``bbox_preds`` contains stride-unit
            ``(l, t, r, b)`` distances instead of decoded pixel-space ``xyxy`` boxes.

    Returns:
        :class:`DetectionLossBreakdown` with ``total_loss``, ``loss_cls``, ``loss_bbox``,
        ``loss_dfl``, and ``num_positives``.
    """
    batch_size, num_priors, _ = cls_scores.shape
    priors_xy = priors[:, :2].astype(jnp.float32)  # (N, 2)
    strides_n = strides.astype(jnp.float32).reshape(num_priors)  # (N,)
    strides_1_n_1 = strides_n.reshape(1, num_priors, 1)

    if bbox_preds_are_distances:
        pred_bboxes_xyxy = distance2bbox(priors_xy[None, :, :], bbox_preds, strides_1_n_1)
    else:
        pred_bboxes_xyxy = bbox_preds.astype(jnp.float32)

    assign = batch_task_aligned_assign(
        pred_bboxes=pred_bboxes_xyxy,
        pred_scores=jax.nn.sigmoid(cls_scores.astype(jnp.float32)),
        priors=priors_xy,
        gt_labels=gt_labels,
        gt_bboxes=gt_bboxes,
        pad_bbox_flag=gt_mask,
        config=config.assigner,
    )

    assigned_bboxes = assign.assigned_bboxes  # (B, N, 4)
    assigned_scores = assign.assigned_scores  # (B, N, C)
    fg_mask = assign.fg_mask  # (B, N) bool
    fg_mask_f32 = fg_mask.astype(jnp.float32)

    assigned_scores_sum = jnp.maximum(jnp.sum(assigned_scores), 1.0)
    num_positives = jnp.sum(fg_mask_f32)

    # 1. Classification BCE loss against soft task-aligned targets.
    raw_loss_cls = (
        bce_with_logits_loss(cls_scores, assigned_scores, reduction="sum") / assigned_scores_sum
    )

    # 2. Stride-normalized CIoU loss on positive priors (double-where prevents 0 * NaN grads).
    pred_bboxes_scaled = pred_bboxes_xyxy / strides_1_n_1
    assigned_bboxes_scaled = assigned_bboxes / strides_1_n_1
    unit_box = jnp.array([0.0, 0.0, 1.0, 1.0], dtype=jnp.float32)
    safe_pred_bboxes = jnp.where(fg_mask[..., None], pred_bboxes_scaled, unit_box)
    safe_assigned_bboxes = jnp.where(fg_mask[..., None], assigned_bboxes_scaled, unit_box)

    bbox_weight = jnp.sum(assigned_scores, axis=-1) * fg_mask_f32  # (B, N)
    per_prior_ciou = ciou_loss(safe_pred_bboxes, safe_assigned_bboxes)  # (B, N)
    raw_loss_bbox = jnp.sum(per_prior_ciou * bbox_weight) / assigned_scores_sum

    # 3. Distribution Focal Loss on positive priors across all 4 box sides.
    priors_scaled = priors_xy / strides_n[:, None]  # (N, 2)
    target_ltrb = bbox2distance(
        priors_scaled[None, :, :],
        assigned_bboxes_scaled,
        max_dis=float(config.reg_max - 1),
        eps=0.01,
    )  # (B, N, 4)
    pred_dist = bbox_dist_preds.astype(jnp.float32).reshape(
        batch_size,
        num_priors,
        4,
        config.reg_max,
    )
    per_side_dfl = dfl_loss(pred_dist, target_ltrb)  # (B, N, 4)
    raw_loss_dfl = jnp.sum(per_side_dfl * bbox_weight[..., None]) / assigned_scores_sum

    batch_scale = float(batch_size) if config.scale_by_batch_size else 1.0
    loss_cls = raw_loss_cls * config.cls_weight * batch_scale
    loss_bbox = raw_loss_bbox * config.bbox_weight * batch_scale
    loss_dfl = raw_loss_dfl * config.dfl_weight * batch_scale
    total_loss = loss_cls + loss_bbox + loss_dfl

    return DetectionLossBreakdown(
        total_loss=total_loss,
        loss_cls=loss_cls,
        loss_bbox=loss_bbox,
        loss_dfl=loss_dfl,
        num_positives=num_positives,
    )
