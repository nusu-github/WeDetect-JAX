"""Complete training loss suite for WeDetect (OV / Closed-Set / Uni) and WeDetect-Ref (Stage 1-3).

Implements:
- ``yolo_world_loss``: Soft-BCE classification + stride-normalized CIoU + Distribution Focal Loss
  with exact ``BatchTaskAlignedAssigner`` targets and global-batch scaling.
- ``cov_mse_loss``: Coefficient-of-Variation MSE auxiliary loss (``dynamic_loss.py``).
- ``ref_causal_lm_loss``: Stage 1 & Stage 2 shifted causal LM loss masking ``pad_token_id`` and
  visual/object placeholder tokens ``[151652, 151653, 151655, 151656, 151669]``.
- ``build_stage3_proposals_and_targets`` + ``ref_stage3_focal_loss``: Stage 3 missed-GT proposal
  injection, random permutation, soft IoU ``> 0.5`` target assignment, and ``sigmoid_focal_loss``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jaxtyping import Array, Bool, Float, Int

from wedetect_jax.models.qwen3_vl_preprocess import (
    IMAGE_TOKEN_ID,
    OBJECT_TOKEN_ID,
    PAD_TOKEN_ID,
    VIDEO_TOKEN_ID,
    VISION_END_TOKEN_ID,
    VISION_START_TOKEN_ID,
)
from wedetect_jax.training.assigner import AssignResult, batch_task_aligned_assign
from wedetect_jax.training.losses_iou import bbox_overlaps
from wedetect_jax.types import DetectorTrainPreds

VISUAL_MASKED_TOKEN_IDS: tuple[int, ...] = (
    VISION_START_TOKEN_ID,
    VISION_END_TOKEN_ID,
    IMAGE_TOKEN_ID,
    VIDEO_TOKEN_ID,
    OBJECT_TOKEN_ID,
)


def bbox2distance(
    points_xy: jax.Array,
    gt_bboxes: jax.Array,
    max_dis: float = 15.0,
    eps: float = 0.01,
) -> jax.Array:
    """Encode ``xyxy`` target boxes into ``(left, top, right, bottom)`` clipped to ``[0, max_dis - eps]``."""
    px, py = points_xy[..., 0], points_xy[..., 1]
    left = px - gt_bboxes[..., 0]
    top = py - gt_bboxes[..., 1]
    right = gt_bboxes[..., 2] - px
    bottom = gt_bboxes[..., 3] - py
    ltrb = jnp.stack([left, top, right, bottom], axis=-1)
    return jnp.clip(ltrb, 0.0, max_dis - eps)


def distribution_focal_loss(
    dfl_logits: Float[Array, "... reg_max"],
    target_dis: Float[Array, "..."],
) -> Float[Array, "..."]:
    """Elementwise Distribution Focal Loss matching ``mmdet`` ``DistributionFocalLoss``."""
    logits_f = dfl_logits.astype(jnp.float32)
    dis_left = jnp.floor(target_dis).astype(jnp.int32)
    dis_right = dis_left + 1
    weight_left = dis_right.astype(jnp.float32) - target_dis
    weight_right = target_dis - dis_left.astype(jnp.float32)

    reg_max = dfl_logits.shape[-1]
    log_probs = jax.nn.log_softmax(logits_f, axis=-1)
    ce_left = -jnp.sum(jax.nn.one_hot(dis_left, reg_max, dtype=jnp.float32) * log_probs, axis=-1)
    ce_right = -jnp.sum(jax.nn.one_hot(dis_right, reg_max, dtype=jnp.float32) * log_probs, axis=-1)
    return ce_left * weight_left + ce_right * weight_right


def yolo_world_loss(
    preds: DetectorTrainPreds,
    gt_bboxes: Float[Array, "b m 4"],
    gt_labels: Int[Array, "b m"],
    gt_valid_mask: Bool[Array, "b m"],
    *,
    num_classes: int,
    global_batch_size: int | None = None,
    loss_cls_weight: float = 0.5,
    loss_bbox_weight: float = 7.5,
    loss_dfl_weight: float = 1.5 / 4.0,
    topk: int = 10,
    alpha: float = 0.5,
    beta: float = 6.0,
) -> tuple[Float[Array, ""], dict[str, Float[Array, ""]], AssignResult]:
    """Compute exact WeDetect ``YOLOWorldHead.loss_by_feat`` in static-shape float32."""
    cls_logits = preds.cls_logits.astype(jnp.float32)
    if cls_logits.shape[-1] != num_classes:
        raise ValueError(
            f"yolo_world_loss cls_logits.shape[-1]={cls_logits.shape[-1]} != num_classes={num_classes}"
        )
    pred_bboxes = preds.pred_bboxes.astype(jnp.float32)
    dfl_logits = preds.dfl_logits.astype(jnp.float32)
    priors_xy = preds.priors_xy.astype(jnp.float32)
    strides = preds.strides.astype(jnp.float32)  # (N, 1)
    reg_max = dfl_logits.shape[-1]

    assign = batch_task_aligned_assign(
        pred_bboxes=pred_bboxes,
        pred_scores=jax.nn.sigmoid(cls_logits),
        priors_xy=priors_xy,
        gt_labels=gt_labels,
        gt_bboxes=gt_bboxes,
        gt_valid_mask=gt_valid_mask,
        num_classes=num_classes,
        topk=topk,
        alpha=alpha,
        beta=beta,
        eps=1e-9,
        use_ciou=True,
    )

    assigned_scores_sum = jnp.maximum(jnp.sum(assign.assigned_scores), 1.0)

    # 1. Soft-target BCE classification loss
    bce = optax.sigmoid_binary_cross_entropy(cls_logits, assign.assigned_scores)
    loss_cls = loss_cls_weight * (jnp.sum(bce) / assigned_scores_sum)

    # 2. Stride-normalized CIoU bbox regression loss on positive priors
    assigned_bboxes_s = assign.assigned_bboxes / strides[None, :, :]
    pred_bboxes_s = pred_bboxes / strides[None, :, :]
    fg_f = assign.fg_mask.astype(jnp.float32)
    bbox_weight = jnp.sum(assign.assigned_scores, axis=-1) * fg_f  # (B, N)

    # Substitute safe unit boxes on negative priors so arctan/division never sees degenerate 0/0
    unit_box = jnp.array([[[0.0, 0.0, 1.0, 1.0]]], dtype=jnp.float32)
    safe_pred_s = jnp.where(assign.fg_mask[:, :, None], pred_bboxes_s, unit_box)
    safe_tgt_s = jnp.where(assign.fg_mask[:, :, None], assigned_bboxes_s, unit_box)
    ciou = bbox_overlaps(safe_pred_s, safe_tgt_s, iou_mode="ciou", bbox_format="xyxy", eps=1e-7)
    loss_bbox = loss_bbox_weight * (jnp.sum((1.0 - ciou) * bbox_weight) / assigned_scores_sum)

    # 3. Distribution Focal Loss on stride-normalized [0, reg_max - 1 - 0.01] targets
    priors_s = (priors_xy / strides)[None, :, :]  # (1, N, 2)
    target_ltrb = bbox2distance(priors_s, safe_tgt_s, max_dis=float(reg_max - 1), eps=0.01)
    dfl_elem = distribution_focal_loss(dfl_logits, target_ltrb)  # (B, N, 4)
    loss_dfl = loss_dfl_weight * (jnp.sum(dfl_elem * bbox_weight[:, :, None]) / assigned_scores_sum)

    b_scale = float(cls_logits.shape[0] if global_batch_size is None else global_batch_size)
    loss_cls = loss_cls * b_scale
    loss_bbox = loss_bbox * b_scale
    loss_dfl = loss_dfl * b_scale
    total = loss_cls + loss_bbox + loss_dfl

    return (
        total,
        {
            "loss_total": total,
            "loss_cls": loss_cls,
            "loss_bbox": loss_bbox,
            "loss_dfl": loss_dfl,
        },
        assign,
    )


def cov_mse_loss(
    pred: jax.Array,
    axis: int = 0,
    loss_weight: float = 1.0,
    eps: float = 1e-6,
) -> jax.Array:
    """Coefficient-of-Variation MSE auxiliary loss matching ``wedetect/models/losses/dynamic_loss.py``."""
    pf = pred.astype(jnp.float32)
    std = jnp.std(pf, axis=axis, ddof=1 if pf.shape[axis] > 1 else 0)
    mean = jnp.maximum(jnp.mean(pf, axis=axis), eps)
    cov = std / mean
    return jnp.asarray(loss_weight, dtype=jnp.float32) * jnp.mean(cov * cov)


# --------------------------------------------------------------------------- #
#  WeDetect-Ref Stage 1, Stage 2, and Stage 3 SFT Losses                      #
# --------------------------------------------------------------------------- #
def ref_causal_lm_loss(
    logits: Float[Array, "b s vocab"],
    input_ids: Int[Array, "b s"],
    attention_mask: Bool[Array, "b s"] | Int[Array, "b s"] | None = None,
    loss_mask: Bool[Array, "b s"] | Int[Array, "b s"] | None = None,
    *,
    pad_token_id: int = PAD_TOKEN_ID,
    masked_token_ids: tuple[int, ...] = VISUAL_MASKED_TOKEN_IDS,
) -> Float[Array, ""]:
    """Shifted float32 Causal LM Cross-Entropy matching ``wedetect_ref/sft.py`` (Stage 1 & 2).

    Masks ``pad_token_id`` and all visual/object tokens ``[151652, 151653, 151655, 151656, 151669]``
    from the target labels (equivalent to ``labels[...] = -100`` in HuggingFace ``ForCausalLMLoss``).
    """
    shift_logits = logits[:, :-1, :].astype(jnp.float32)
    shift_targets = input_ids[:, 1:].astype(jnp.int32)

    valid = shift_targets != pad_token_id
    for tid in masked_token_ids:
        valid = valid & (shift_targets != tid)
    if attention_mask is not None:
        valid = valid & attention_mask[:, 1:].astype(jnp.bool_)
    if loss_mask is not None:
        valid = valid & loss_mask[:, 1:].astype(jnp.bool_)

    safe_targets = jnp.where(valid, shift_targets, 0)
    token_ce = optax.softmax_cross_entropy_with_integer_labels(shift_logits, safe_targets)
    valid_f = valid.astype(jnp.float32)
    denom = jnp.maximum(jnp.sum(valid_f), 1.0)
    return jnp.sum(token_ce * valid_f) / denom


def _pairwise_box_iou_np(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Compute ``(N, M)`` IoU matrix between two ``xyxy`` float32 arrays."""
    if boxes1.shape[0] == 0 or boxes2.shape[0] == 0:
        return np.zeros((boxes1.shape[0], boxes2.shape[0]), dtype=np.float32)
    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area1 = np.clip(boxes1[:, 2] - boxes1[:, 0], 0.0, None) * np.clip(
        boxes1[:, 3] - boxes1[:, 1], 0.0, None
    )
    area2 = np.clip(boxes2[:, 2] - boxes2[:, 0], 0.0, None) * np.clip(
        boxes2[:, 3] - boxes2[:, 1], 0.0, None
    )
    union = area1[:, None] + area2[None, :] - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-9), 0.0).astype(np.float32)


def build_stage3_proposals_and_targets(
    proposals_xyxy: np.ndarray,
    gt_bboxes_xyxy: np.ndarray,
    rng: np.random.Generator | None = None,
    *,
    iou_threshold: float = 0.5,
    max_proposals: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Inject missed GTs (IoU < 0.5), shuffle, and assign soft IoU targets matching ``sft_referring.py:262-279``."""
    props = np.asarray(proposals_xyxy, dtype=np.float32).reshape(-1, 4)
    gts = np.asarray(gt_bboxes_xyxy, dtype=np.float32).reshape(-1, 4)
    gen = np.random.default_rng(0) if rng is None else rng

    if gts.shape[0] == 0:
        if max_proposals is not None and props.shape[0] > max_proposals:
            props = props[:max_proposals]
        return props, np.zeros((props.shape[0],), dtype=np.float32)

    if props.shape[0] > 0:
        ious_gt_prop = _pairwise_box_iou_np(gts, props)
        max_per_gt = np.max(ious_gt_prop, axis=1)
        missed_gts = gts[max_per_gt < iou_threshold]
        merged = np.concatenate([props, missed_gts], axis=0) if missed_gts.shape[0] > 0 else props
    else:
        merged = gts.copy()

    if max_proposals is not None and merged.shape[0] > max_proposals:
        # Preserve injected/matched GTs first before truncating
        ious_all = np.max(_pairwise_box_iou_np(gts, merged), axis=0)
        keep_order = np.argsort(-ious_all)[:max_proposals]
        merged = merged[keep_order]

    perm = gen.permutation(merged.shape[0])
    merged = merged[perm]

    ious_final = _pairwise_box_iou_np(gts, merged)
    max_iou_per_prop = np.max(ious_final, axis=0)
    targets = np.where(max_iou_per_prop > iou_threshold, max_iou_per_prop, 0.0).astype(np.float32)
    return merged, targets


def ref_stage3_focal_loss(
    pred_logits: Float[Array, "..."],
    target_scores: Float[Array, "..."],
    proposal_valid_mask: Bool[Array, "..."] | Int[Array, "..."] | None = None,
    *,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> Float[Array, ""]:
    """Exact port of ``torchvision.ops.sigmoid_focal_loss(..., reduction='mean')`` with soft targets.

    Matches ``wedetect_ref/models/qwen3vl_referring.py:377``:
      ``ce = BCEWithLogits(logits, targets)``
      ``p_t = p * targets + (1 - p) * (1 - targets)``
      ``alpha_t = alpha * targets + (1 - alpha) * (1 - targets)``
      ``loss = alpha_t * ((1 - p_t) ** gamma) * ce``
    """
    logits_f = pred_logits.astype(jnp.float32)
    targets_f = target_scores.astype(jnp.float32)

    p = jax.nn.sigmoid(logits_f)
    ce_loss = optax.sigmoid_binary_cross_entropy(logits_f, targets_f)
    p_t = p * targets_f + (1.0 - p) * (1.0 - targets_f)
    modulating = jnp.maximum(1.0 - p_t, 0.0) ** gamma
    loss = ce_loss * modulating
    if alpha >= 0.0:
        alpha_t = alpha * targets_f + (1.0 - alpha) * (1.0 - targets_f)
        loss = alpha_t * loss

    if proposal_valid_mask is None:
        return jnp.mean(loss)
    mask_f = proposal_valid_mask.astype(jnp.float32)
    denom = jnp.maximum(jnp.sum(mask_f), 1.0)
    return jnp.sum(loss * mask_f) / denom


__all__ = [
    "VISUAL_MASKED_TOKEN_IDS",
    "bbox2distance",
    "bbox_overlaps",
    "build_stage3_proposals_and_targets",
    "cov_mse_loss",
    "distribution_focal_loss",
    "ref_causal_lm_loss",
    "ref_stage3_focal_loss",
    "yolo_world_loss",
]
