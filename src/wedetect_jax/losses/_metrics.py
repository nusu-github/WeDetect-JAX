"""Pure NumPy/JAX evaluation metrics for detection, proposals, retrieval, and referring.

Provides zero-``pycocotools`` implementations of:
- COCO-style ``AP@[0.50:0.95]``, ``AP50``, ``AP75`` (:func:`compute_detection_ap`)
- Proposal ``AR@100`` / ``AR@300`` matching ``eval_recall/recall.py``
  (:func:`compute_proposal_recall`)
- Image-level object retrieval Precision / Recall / F1 matching
  ``eval_retrieval/retrieval_metric.py`` (:func:`compute_retrieval_metrics`)
- Referring Expression Comprehension ``Acc@0.5`` (:func:`compute_referring_accuracy`)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

# Standard COCO evaluation IoU thresholds: 0.50, 0.55, ..., 0.95.
DEFAULT_COCO_IOU_THRESHOLDS: tuple[float, ...] = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))
_RECALL_EVAL_POINTS: np.ndarray = np.linspace(0.0, 1.0, 101, dtype=np.float64)


class DetectionAPResult(NamedTuple):
    """COCO-style object detection AP summary."""

    ap: float
    ap50: float
    ap75: float
    per_class_ap: dict[int, float]


class ProposalRecallResult(NamedTuple):
    """Class-agnostic proposal recall summary across proposal counts and IoU thresholds."""

    ar_by_num: dict[int, float]
    recall_matrix: np.ndarray
    proposal_nums: tuple[int, ...]
    iou_thresholds: tuple[float, ...]


class RetrievalMetricsResult(NamedTuple):
    """Image-level object retrieval evaluation summary across score thresholds."""

    macro_precision: float
    macro_recall: float
    macro_f1: float
    best_threshold: float
    per_threshold: dict[float, dict[str, float]]
    per_class: dict[str, dict[str, float]]


def pairwise_iou_numpy(boxes1: np.ndarray, boxes2: np.ndarray, *, eps: float = 1e-6) -> np.ndarray:
    """Compute exact pairwise IoU matrix ``(N, M)`` between two ``xyxy`` box arrays."""
    b1 = np.asarray(boxes1, dtype=np.float64).reshape(-1, 4)
    b2 = np.asarray(boxes2, dtype=np.float64).reshape(-1, 4)
    if b1.shape[0] == 0 or b2.shape[0] == 0:
        return np.zeros((b1.shape[0], b2.shape[0]), dtype=np.float64)

    inter_lt = np.maximum(b1[:, None, :2], b2[None, :, :2])
    inter_rb = np.minimum(b1[:, None, 2:], b2[None, :, 2:])
    inter_wh = np.maximum(inter_rb - inter_lt, 0.0)
    inter = inter_wh[:, :, 0] * inter_wh[:, :, 1]

    area1 = np.maximum(b1[:, 2] - b1[:, 0], 0.0) * np.maximum(b1[:, 3] - b1[:, 1], 0.0)
    area2 = np.maximum(b2[:, 2] - b2[:, 0], 0.0) * np.maximum(b2[:, 3] - b2[:, 1], 0.0)
    union = np.maximum(area1[:, None] + area2[None, :] - inter, eps)
    return inter / union


def _compute_ap_101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute COCO 101-point interpolated average precision from sorted recall/precision curves."""
    if recalls.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for idx in range(mpre.size - 2, -1, -1):
        if mpre[idx] < mpre[idx + 1]:
            mpre[idx] = mpre[idx + 1]
    inds = np.searchsorted(mrec, _RECALL_EVAL_POINTS, side="left")
    valid = inds < mpre.size
    sampled = np.zeros_like(_RECALL_EVAL_POINTS)
    sampled[valid] = mpre[inds[valid]]
    return float(np.mean(sampled))


def compute_detection_ap(
    predictions: Sequence[Mapping[str, Any]],
    ground_truths: Sequence[Mapping[str, Any]],
    *,
    iou_thresholds: Sequence[float] = DEFAULT_COCO_IOU_THRESHOLDS,
    max_dets: int = 100,
) -> DetectionAPResult:
    """Compute COCO-style ``AP@[0.50:0.95]``, ``AP50``, ``AP75``, and per-class AP.

    Each element of ``predictions`` must contain ``"boxes"`` ``(P, 4)`` (``xyxy``), ``"scores"``
    ``(P,)``, and ``"labels"`` ``(P,)``. Each element of ``ground_truths`` must contain ``"boxes"``
    ``(G, 4)`` and ``"labels"`` ``(G,)``.

    Args:
        predictions: Per-image detection predictions.
        ground_truths: Per-image ground-truth annotations matching ``predictions`` length.
        iou_thresholds: Sequence of IoU thresholds (defaults to COCO ``0.50:0.95:0.05``).
        max_dets: Maximum detections retained per image and category after sorting by score.

    Returns:
        :class:`DetectionAPResult` summarizing ``ap``, ``ap50``, ``ap75``, and ``per_class_ap``.
    """
    if len(predictions) != len(ground_truths):
        msg = (
            f"predictions ({len(predictions)}) and ground_truths ({len(ground_truths)}) "
            "must have equal length."
        )
        raise ValueError(msg)
    if max_dets <= 0:
        msg = f"max_dets must be positive, got {max_dets}."
        raise ValueError(msg)

    thrs = tuple(float(t) for t in iou_thresholds)
    if not thrs:
        msg = "iou_thresholds must be non-empty."
        raise ValueError(msg)

    num_images = len(predictions)
    all_classes_set: set[int] = set()
    gt_boxes_by_img_cls: dict[tuple[int, int], np.ndarray] = {}
    pred_by_img_cls: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    for img_idx in range(num_images):
        gt_boxes = np.asarray(ground_truths[img_idx]["boxes"], dtype=np.float64).reshape(-1, 4)
        gt_labels = np.asarray(ground_truths[img_idx]["labels"], dtype=np.int64).reshape(-1)
        for cls_id in np.unique(gt_labels):
            cls_int = int(cls_id)
            all_classes_set.add(cls_int)
            gt_boxes_by_img_cls[(img_idx, cls_int)] = gt_boxes[gt_labels == cls_id]

        p_boxes = np.asarray(predictions[img_idx]["boxes"], dtype=np.float64).reshape(-1, 4)
        p_scores = np.asarray(predictions[img_idx]["scores"], dtype=np.float64).reshape(-1)
        p_labels = np.asarray(predictions[img_idx]["labels"], dtype=np.int64).reshape(-1)
        for cls_id in np.unique(p_labels):
            cls_int = int(cls_id)
            mask = p_labels == cls_id
            cls_scores = p_scores[mask]
            cls_boxes = p_boxes[mask]
            order = np.argsort(-cls_scores, kind="mergesort")[:max_dets]
            pred_by_img_cls[(img_idx, cls_int)] = (cls_boxes[order], cls_scores[order])

    sorted_classes = sorted(all_classes_set)
    if not sorted_classes:
        return DetectionAPResult(ap=0.0, ap50=0.0, ap75=0.0, per_class_ap={})

    num_thrs = len(thrs)
    ap_table = np.zeros((len(sorted_classes), num_thrs), dtype=np.float64)
    per_class_ap: dict[int, float] = {}

    for cls_pos, cls_id in enumerate(sorted_classes):
        total_gt = sum(
            gt_boxes_by_img_cls[(img_idx, cls_id)].shape[0]
            for img_idx in range(num_images)
            if (img_idx, cls_id) in gt_boxes_by_img_cls
        )
        if total_gt == 0:
            continue

        all_scores_list: list[np.ndarray] = []
        all_tp_list: list[np.ndarray] = []

        for img_idx in range(num_images):
            if (img_idx, cls_id) not in pred_by_img_cls:
                continue
            p_boxes, p_scores = pred_by_img_cls[(img_idx, cls_id)]
            num_preds = p_boxes.shape[0]
            tp_mat = np.zeros((num_thrs, num_preds), dtype=np.float64)

            if (img_idx, cls_id) in gt_boxes_by_img_cls:
                g_boxes = gt_boxes_by_img_cls[(img_idx, cls_id)]
                ious = pairwise_iou_numpy(p_boxes, g_boxes)  # (P, G)
                for t_idx, thr in enumerate(thrs):
                    matched_gt = np.zeros(g_boxes.shape[0], dtype=np.bool_)
                    for p_idx in range(num_preds):
                        best_iou = -1.0
                        best_gt = -1
                        for g_idx in range(g_boxes.shape[0]):
                            if matched_gt[g_idx]:
                                continue
                            iou_val = float(ious[p_idx, g_idx])
                            if iou_val >= thr and iou_val > best_iou:
                                best_iou = iou_val
                                best_gt = g_idx
                        if best_gt >= 0:
                            matched_gt[best_gt] = True
                            tp_mat[t_idx, p_idx] = 1.0

            all_scores_list.append(p_scores)
            all_tp_list.append(tp_mat)

        if not all_scores_list:
            per_class_ap[cls_id] = 0.0
            continue

        scores_cat = np.concatenate(all_scores_list, axis=0)
        tp_cat = np.concatenate(all_tp_list, axis=1)  # (T, total_preds)
        order = np.argsort(-scores_cat, kind="mergesort")
        tp_sorted = tp_cat[:, order]

        tp_cum = np.cumsum(tp_sorted, axis=1)
        fp_cum = np.cumsum(1.0 - tp_sorted, axis=1)
        recalls = tp_cum / float(total_gt)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

        for t_idx in range(num_thrs):
            ap_table[cls_pos, t_idx] = _compute_ap_101(recalls[t_idx], precisions[t_idx])
        per_class_ap[cls_id] = float(np.mean(ap_table[cls_pos]))

    mean_ap = float(np.mean(ap_table))
    ap50_idx = next((i for i, t in enumerate(thrs) if abs(t - 0.50) < 1e-6), None)
    ap75_idx = next((i for i, t in enumerate(thrs) if abs(t - 0.75) < 1e-6), None)
    ap50 = float(np.mean(ap_table[:, ap50_idx])) if ap50_idx is not None else float("nan")
    ap75 = float(np.mean(ap_table[:, ap75_idx])) if ap75_idx is not None else float("nan")
    return DetectionAPResult(ap=mean_ap, ap50=ap50, ap75=ap75, per_class_ap=per_class_ap)


def compute_proposal_recall(
    proposals: Sequence[np.ndarray],
    ground_truths: Sequence[np.ndarray],
    *,
    proposal_nums: Sequence[int] = (100, 300),
    iou_thresholds: Sequence[float] = DEFAULT_COCO_IOU_THRESHOLDS,
) -> ProposalRecallResult:
    """Compute class-agnostic proposal Average Recall (AR@100, AR@300) matching upstream.

    Faithfully mirrors ``eval_recall/recall.py``: sorts proposals by column 4 when shape is
    ``(K, 5)``, performs greedy global-maximum 1-to-1 IoU matching between GT boxes and top-``N``
    proposals per image, and computes recall across all IoU thresholds.

    Args:
        proposals: Per-image proposal arrays of shape ``(K, 4)`` (pre-sorted) or ``(K, 5)``
            (``x1, y1, x2, y2, score``).
        ground_truths: Per-image GT ``xyxy`` arrays of shape ``(G, 4)``.
        proposal_nums: Top-``N`` proposal cutoffs to evaluate (default ``(100, 300)``).
        iou_thresholds: IoU thresholds to average over (default ``0.50:0.95:0.05``).

    Returns:
        :class:`ProposalRecallResult` containing ``ar_by_num`` (e.g. ``{100: ..., 300: ...}``)
        and full ``recall_matrix`` of shape ``(len(proposal_nums), len(iou_thresholds))``.
    """
    if len(proposals) != len(ground_truths):
        msg = (
            f"proposals ({len(proposals)}) and ground_truths ({len(ground_truths)}) "
            "must have equal length."
        )
        raise ValueError(msg)

    prop_nums = tuple(proposal_nums)
    thrs = tuple(float(t) for t in iou_thresholds)
    if not prop_nums or any(n <= 0 for n in prop_nums):
        msg = f"proposal_nums must contain positive integers, got {prop_nums}."
        raise ValueError(msg)
    if not thrs:
        msg = "iou_thresholds must be non-empty."
        raise ValueError(msg)

    max_prop = max(prop_nums)
    all_ious: list[np.ndarray] = []
    total_gt_num = 0

    for props_raw, gts_raw in zip(proposals, ground_truths, strict=True):
        props = np.asarray(props_raw, dtype=np.float64)
        gts = np.asarray(gts_raw, dtype=np.float64).reshape(-1, 4)
        total_gt_num += gts.shape[0]

        if props.ndim == 2 and props.shape[1] >= 5:
            order = np.argsort(-props[:, 4], kind="mergesort")
            props_sorted = props[order, :4]
        else:
            props_sorted = props.reshape(-1, 4)

        top_props = props_sorted[:max_prop]
        if gts.shape[0] == 0:
            all_ious.append(np.zeros((0, top_props.shape[0]), dtype=np.float64))
        else:
            all_ious.append(pairwise_iou_numpy(gts, top_props))

    recall_matrix = np.zeros((len(prop_nums), len(thrs)), dtype=np.float64)
    if total_gt_num == 0:
        ar_by_num = dict.fromkeys(prop_nums, 0.0)
        return ProposalRecallResult(
            ar_by_num=ar_by_num,
            recall_matrix=recall_matrix,
            proposal_nums=prop_nums,
            iou_thresholds=thrs,
        )

    matched_ious = np.zeros((len(prop_nums), total_gt_num), dtype=np.float64)
    for k, prop_num in enumerate(prop_nums):
        cursor = 0
        for ious_full in all_ious:
            num_gt = ious_full.shape[0]
            if num_gt == 0:
                continue
            ious = ious_full[:, :prop_num].copy()
            gt_ious = np.zeros(num_gt, dtype=np.float64)
            if ious.size > 0:
                for match_idx in range(num_gt):
                    gt_max_cols = np.argmax(ious, axis=1)
                    max_vals = ious[np.arange(num_gt), gt_max_cols]
                    best_gt = int(np.argmax(max_vals))
                    best_val = float(max_vals[best_gt])
                    if best_val < 0.0:
                        break
                    gt_ious[match_idx] = best_val
                    best_col = int(gt_max_cols[best_gt])
                    ious[best_gt, :] = -1.0
                    ious[:, best_col] = -1.0
            matched_ious[k, cursor : cursor + num_gt] = gt_ious
            cursor += num_gt

    for t_idx, thr in enumerate(thrs):
        recall_matrix[:, t_idx] = np.sum(matched_ious >= thr, axis=1) / float(total_gt_num)

    ar_by_num = {prop_num: float(np.mean(recall_matrix[k])) for k, prop_num in enumerate(prop_nums)}
    return ProposalRecallResult(
        ar_by_num=ar_by_num,
        recall_matrix=recall_matrix,
        proposal_nums=prop_nums,
        iou_thresholds=thrs,
    )


def evaluate_retrieval_sets(
    predictions: Mapping[str, Sequence[int] | set[int]],
    ground_truths: Mapping[str, Sequence[int] | set[int]],
) -> dict[str, dict[str, float]]:
    """Compute per-class Precision, Recall, and F1 from category-to-image-ID sets.

    Matches ``eval_retrieval/retrieval_metric.py::evaluate_retrieval_per_class``.

    Args:
        predictions: Mapping from category name to predicted image IDs.
        ground_truths: Mapping from category name to ground-truth positive image IDs.

    Returns:
        Per-class dict containing ``precision``, ``recall``, ``f1``, ``support``, and ``n_pred``.
    """
    results: dict[str, dict[str, float]] = {}
    for cat_name, gt_ids in ground_truths.items():
        gt_set = set(gt_ids)
        if not gt_set:
            continue
        pred_set = set(predictions.get(cat_name, ()))
        tp = len(pred_set & gt_set)
        fp = len(pred_set - gt_set)
        fn = len(gt_set - pred_set)

        precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0.0 else 0.0
        results[cat_name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": float(len(gt_set)),
            "n_pred": float(len(pred_set)),
        }
    return results


def compute_retrieval_metrics(
    image_class_scores: np.ndarray,
    image_class_targets: np.ndarray,
    *,
    thresholds: Sequence[float] = (0.3,),
    class_names: Sequence[str] | None = None,
) -> RetrievalMetricsResult:
    """Compute image-level object retrieval Precision, Recall, and F1 across thresholds.

    Matches ``eval_retrieval/retrieval_metric.py``: an image is retrieved for category ``c`` when
    its maximum proposal probability for category ``c`` exceeds ``threshold``.

    Args:
        image_class_scores: Float array of shape ``(num_images, num_classes)`` containing per-image
            maximum class probabilities in ``[0, 1]``.
        image_class_targets: Binary/boolean array of shape ``(num_images, num_classes)`` indicating
            whether each category is present in each image.
        thresholds: Score thresholds to evaluate (default ``(0.3,)``).
        class_names: Optional category names of length ``num_classes``.

    Returns:
        :class:`RetrievalMetricsResult` with macro averages at the best-F1 threshold, full
        ``per_threshold`` breakdown, and ``per_class`` metrics at ``best_threshold``.
    """
    scores = np.asarray(image_class_scores, dtype=np.float64)
    targets = np.asarray(image_class_targets) > 0
    if scores.ndim != 2 or targets.shape != scores.shape:
        msg = (
            f"Expected matching 2D (num_images, num_classes) arrays, got "
            f"scores={scores.shape}, targets={targets.shape}."
        )
        raise ValueError(msg)

    thrs = tuple(float(t) for t in thresholds)
    if not thrs:
        msg = "thresholds must be non-empty."
        raise ValueError(msg)

    _num_images, num_classes = scores.shape
    names = (
        tuple(class_names)
        if class_names is not None
        else tuple(f"class_{idx}" for idx in range(num_classes))
    )
    if len(names) != num_classes:
        msg = f"Expected {num_classes} class_names, got {len(names)}."
        raise ValueError(msg)

    gt_by_cat: dict[str, set[int]] = {}
    for c_idx, name in enumerate(names):
        gt_imgs = set(np.flatnonzero(targets[:, c_idx]).tolist())
        if gt_imgs:
            gt_by_cat[name] = gt_imgs

    per_threshold: dict[float, dict[str, float]] = {}
    best_thr = thrs[0]
    best_f1 = -1.0
    best_per_class: dict[str, dict[str, float]] = {}

    for thr in thrs:
        pred_by_cat: dict[str, set[int]] = {}
        for c_idx, name in enumerate(names):
            pred_imgs = set(np.flatnonzero(scores[:, c_idx] > thr).tolist())
            pred_by_cat[name] = pred_imgs

        per_cls = evaluate_retrieval_sets(pred_by_cat, gt_by_cat)
        if per_cls:
            macro_p = float(np.mean([v["precision"] for v in per_cls.values()]))
            macro_r = float(np.mean([v["recall"] for v in per_cls.values()]))
            macro_f1 = float(np.mean([v["f1"] for v in per_cls.values()]))
        else:
            macro_p = 0.0
            macro_r = 0.0
            macro_f1 = 0.0

        per_threshold[thr] = {
            "precision": macro_p,
            "recall": macro_r,
            "f1": macro_f1,
        }
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_thr = thr
            best_per_class = per_cls

    best_summary = per_threshold[best_thr]
    return RetrievalMetricsResult(
        macro_precision=best_summary["precision"],
        macro_recall=best_summary["recall"],
        macro_f1=best_summary["f1"],
        best_threshold=best_thr,
        per_threshold=per_threshold,
        per_class=best_per_class,
    )


def compute_referring_accuracy(
    pred_boxes: np.ndarray,
    gt_boxes: np.ndarray,
    *,
    iou_thr: float = 0.5,
) -> float:
    """Compute Referring Expression Comprehension accuracy (Acc@0.5).

    Args:
        pred_boxes: Top-1 predicted ``xyxy`` boxes of shape ``(N, 4)``.
        gt_boxes: Ground-truth ``xyxy`` boxes of shape ``(N, 4)``.
        iou_thr: IoU threshold for a correct prediction (default ``0.5``).

    Returns:
        Scalar accuracy in ``[0.0, 1.0]`` (``0.0`` if ``N == 0``).
    """
    preds = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)
    gts = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    if preds.shape != gts.shape:
        msg = f"pred_boxes {preds.shape} and gt_boxes {gts.shape} must have identical shape."
        raise ValueError(msg)
    if preds.shape[0] == 0:
        return 0.0

    inter_lt = np.maximum(preds[:, :2], gts[:, :2])
    inter_rb = np.minimum(preds[:, 2:], gts[:, 2:])
    inter_wh = np.maximum(inter_rb - inter_lt, 0.0)
    inter = inter_wh[:, 0] * inter_wh[:, 1]

    area_p = np.maximum(preds[:, 2] - preds[:, 0], 0.0) * np.maximum(preds[:, 3] - preds[:, 1], 0.0)
    area_g = np.maximum(gts[:, 2] - gts[:, 0], 0.0) * np.maximum(gts[:, 3] - gts[:, 1], 0.0)
    union = np.maximum(area_p + area_g - inter, 1e-12)
    ious = inter / union
    return float(np.mean(ious >= iou_thr))
