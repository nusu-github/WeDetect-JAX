"""Static-shape JAX port of WeDetect ``BatchTaskAlignedAssigner`` (TOOD / YOLOv6 / YOLO-World).

Entire assignment executes under ``jax.lax.stop_gradient`` with fixed-size ``max_gt`` padding
masks so ``@jax.jit`` compiles a single static XLA graph with zero data-dependent control flow.
"""

import jax
import jax.numpy as jnp
from flax import struct
from jaxtyping import Array, Bool, Float, Int

from wedetect_jax.training.losses_iou import bbox_overlaps


@struct.dataclass
class AssignResult:
    """Static-shape output of ``batch_task_aligned_assign``."""

    assigned_labels: Int[Array, "b n"]
    assigned_bboxes: Float[Array, "b n 4"]
    assigned_scores: Float[Array, "b n k"]
    fg_mask: Bool[Array, "b n"]


def select_candidates_in_gts(
    priors_xy: Float[Array, "n 2"],
    gt_bboxes: Float[Array, "b m 4"],
    eps: float = 1e-9,
) -> Float[Array, "b m n"]:
    """Return 1.0 where prior centers ``(x, y)`` lie strictly inside ``gt_bboxes``."""
    px = priors_xy[None, None, :, 0].astype(jnp.float32)
    py = priors_xy[None, None, :, 1].astype(jnp.float32)
    x1 = gt_bboxes[:, :, None, 0].astype(jnp.float32)
    y1 = gt_bboxes[:, :, None, 1].astype(jnp.float32)
    x2 = gt_bboxes[:, :, None, 2].astype(jnp.float32)
    y2 = gt_bboxes[:, :, None, 3].astype(jnp.float32)
    min_delta = jnp.minimum(jnp.minimum(px - x1, x2 - px), jnp.minimum(py - y1, y2 - py))
    return (min_delta > eps).astype(jnp.float32)


def batch_task_aligned_assign(
    pred_bboxes: Float[Array, "b n 4"],
    pred_scores: Float[Array, "b n k"],
    priors_xy: Float[Array, "n 2"],
    gt_labels: Int[Array, "b m"],
    gt_bboxes: Float[Array, "b m 4"],
    gt_valid_mask: Bool[Array, "b m"],
    *,
    num_classes: int,
    topk: int = 10,
    alpha: float = 0.5,
    beta: float = 6.0,
    eps: float = 1e-9,
    use_ciou: bool = True,
) -> AssignResult:
    """Assign ground-truth boxes to anchor priors matching ``BatchTaskAlignedAssigner``."""
    pred_bboxes = jax.lax.stop_gradient(pred_bboxes.astype(jnp.float32))
    pred_scores = jax.lax.stop_gradient(pred_scores.astype(jnp.float32))
    priors_xy = jax.lax.stop_gradient(priors_xy.astype(jnp.float32))
    gt_bboxes = jax.lax.stop_gradient(gt_bboxes.astype(jnp.float32))
    gt_labels = jax.lax.stop_gradient(gt_labels.astype(jnp.int32))
    valid_f = jax.lax.stop_gradient(gt_valid_mask.astype(jnp.float32))  # (B, M)

    bsz, num_priors, _ = pred_bboxes.shape
    num_gt = gt_bboxes.shape[1]

    if num_gt == 0:
        return AssignResult(
            assigned_labels=jnp.full((bsz, num_priors), num_classes, dtype=jnp.int32),
            assigned_bboxes=jnp.zeros((bsz, num_priors, 4), dtype=jnp.float32),
            assigned_scores=jnp.zeros((bsz, num_priors, num_classes), dtype=jnp.float32),
            fg_mask=jnp.zeros((bsz, num_priors), dtype=jnp.bool_),
        )

    # 1. Gather predicted class probabilities for each GT label: (B, K, N) -> (B, M, N)
    scores_bkn = jnp.swapaxes(pred_scores, 1, 2)
    safe_labels = jnp.clip(gt_labels, 0, num_classes - 1)
    if num_classes == 1:
        lbl_oh = None
        bbox_scores = jnp.broadcast_to(scores_bkn, (bsz, num_gt, num_priors)) * valid_f[:, :, None]
    else:
        lbl_oh = jax.nn.one_hot(safe_labels, num_classes, dtype=jnp.float32)  # (B, M, K)
        bbox_scores = (
            jnp.einsum("bmk,bkn->bmn", lbl_oh, scores_bkn, precision=jax.lax.Precision.HIGHEST)
            * valid_f[:, :, None]
        )

    # 2. Pairwise overlaps: (B, 1, N, 4) vs (B, M, 1, 4) -> (B, M, N)
    iou_mode = "ciou" if use_ciou else "iou"
    raw_overlaps = bbox_overlaps(
        pred_bboxes[:, None, :, :],
        gt_bboxes[:, :, None, :],
        iou_mode=iou_mode,
        bbox_format="xyxy",
        eps=1e-7 if use_ciou else 1e-9,
    )
    overlaps = jnp.clip(raw_overlaps, 0.0, 1.0) * valid_f[:, :, None]

    alignment_metrics = (jnp.maximum(bbox_scores, 0.0) ** alpha) * (overlaps**beta)

    # 3. Restrict candidates to priors inside GT boxes and select top-k per GT
    is_in_gts = select_candidates_in_gts(priors_xy, gt_bboxes, eps=1e-9) * valid_f[:, :, None]
    k_eff = min(topk, num_priors)
    _, topk_idxs = jax.lax.top_k(alignment_metrics * is_in_gts, k_eff)  # (B, M, k_eff)

    topk_valid = gt_valid_mask[:, :, None]  # (B, M, 1)
    topk_idxs = jnp.where(topk_valid, topk_idxs, 0)
    # Scatter-add integer hits instead of materializing a 4D (B, M, k_eff, N) one_hot tensor.
    # Derive index shardings from topk_idxs so Shardy AxisType.Explicit meshes stay unambiguous.
    sh_topk = jax.typeof(topk_idxs).sharding
    z_idx = jnp.zeros_like(topk_idxs, dtype=jnp.int32)
    b_idx = z_idx + jnp.arange(bsz, dtype=jnp.int32)[:, None, None]
    m_idx = z_idx + jnp.arange(num_gt, dtype=jnp.int32)[None, :, None]
    counts = (
        jnp.zeros_like(alignment_metrics, dtype=jnp.int32)
        .at[b_idx, m_idx, topk_idxs]
        .add(
            jnp.ones_like(topk_idxs, dtype=jnp.int32),
            out_sharding=sh_topk,
        )
    )
    # Match upstream line 408: drop duplicate index collisions produced by zero-masked padded slots
    is_in_topk = (counts == 1).astype(jnp.float32)  # (B, M, N)

    pos_mask = is_in_topk * is_in_gts * valid_f[:, :, None]  # (B, M, N)

    # 4. Resolve multi-GT conflicts per prior by picking the candidate GT with highest overlap
    fg_count = jnp.sum(pos_mask, axis=1)  # (B, N)
    conflict_overlaps = jnp.where(pos_mask > 0.0, overlaps, -1.0)
    best_gt_per_prior = jnp.argmax(conflict_overlaps, axis=1)  # (B, N)
    is_max_overlaps = jnp.swapaxes(
        jax.nn.one_hot(best_gt_per_prior, num_gt, dtype=jnp.float32), 1, 2
    )  # (B, M, N)
    pos_mask = jnp.where(
        fg_count[:, None, :] > 1.0, pos_max := is_max_overlaps * pos_mask, pos_mask
    )
    del pos_max
    fg_mask = jnp.sum(pos_mask, axis=1) > 0.0  # (B, N)

    # 5. Gather assigned labels and bboxes per prior without XLA dynamic gather overhead
    if num_classes == 1:
        assigned_labels = jnp.where(fg_mask, 0, num_classes)
        one_hot_cls = fg_mask[:, :, None].astype(jnp.float32)
    else:
        assert lbl_oh is not None
        one_hot_cls = jnp.einsum(
            "bmn,bmk->bnk", pos_mask, lbl_oh, precision=jax.lax.Precision.HIGHEST
        )
        assigned_labels_raw = jnp.argmax(one_hot_cls, axis=-1)
        assigned_labels = jnp.where(fg_mask, assigned_labels_raw, num_classes)
    assigned_bboxes = jnp.einsum(
        "bmn,bmf->bnf", pos_mask, gt_bboxes, precision=jax.lax.Precision.HIGHEST
    )

    # 6. Soft target score normalization: s = (align * max_overlap_per_gt) / (max_align_per_gt + eps)
    align_pos = alignment_metrics * pos_mask
    pos_align_max = jnp.max(align_pos, axis=-1, keepdims=True)  # (B, M, 1)
    pos_overlap_max = jnp.max(overlaps * pos_mask, axis=-1, keepdims=True)  # (B, M, 1)
    norm_align = jnp.max(
        align_pos * pos_overlap_max / (pos_align_max + eps),
        axis=1,
    )  # (B, N)

    assigned_scores = one_hot_cls * fg_mask[:, :, None].astype(jnp.float32) * norm_align[:, :, None]

    return AssignResult(
        assigned_labels=jax.lax.stop_gradient(assigned_labels),
        assigned_bboxes=jax.lax.stop_gradient(assigned_bboxes),
        assigned_scores=jax.lax.stop_gradient(assigned_scores),
        fg_mask=jax.lax.stop_gradient(fg_mask),
    )
