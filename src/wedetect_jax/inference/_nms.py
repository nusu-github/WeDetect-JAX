"""Pure NumPy NMS, class-aware batched NMS, and WeDetect post-processing helpers.

Implements exact ``torchvision.ops.batched_nms`` coordinate-offset class isolation
and WeDetect / WeDetect-Uni filtering without any PyTorch or torchvision dependency.
"""

from __future__ import annotations

import numpy as np


def nms_numpy(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.7,
) -> np.ndarray:
    """Run greedy Non-Maximum Suppression (NMS) in pure NumPy.

    Args:
        boxes: ``(N, 4)`` ``xyxy`` bounding boxes.
        scores: ``(N,)`` confidence scores.
        iou_threshold: Suppress boxes whose IoU with a higher-scoring box strictly
            exceeds ``iou_threshold``.

    Returns:
        1D ``int64`` array of kept box indices sorted by descending score.

    Raises:
        ValueError: If input shapes are mismatched or ``iou_threshold`` is outside ``[0, 1]``.
    """
    if not (0.0 <= iou_threshold <= 1.0):
        msg = f"iou_threshold must be in [0, 1], got {iou_threshold}."
        raise ValueError(msg)

    boxes_f = np.asarray(boxes, dtype=np.float32)
    scores_f = np.asarray(scores, dtype=np.float32)
    if boxes_f.ndim != 2 or boxes_f.shape[1] != 4:
        msg = f"Expected boxes of shape (N, 4), got {boxes_f.shape}."
        raise ValueError(msg)
    if scores_f.ndim != 1 or scores_f.shape[0] != boxes_f.shape[0]:
        msg = f"Expected scores of shape ({boxes_f.shape[0]},), got {scores_f.shape}."
        raise ValueError(msg)

    num_boxes = boxes_f.shape[0]
    if num_boxes == 0:
        return np.empty((0,), dtype=np.int64)

    x1 = boxes_f[:, 0]
    y1 = boxes_f[:, 1]
    x2 = boxes_f[:, 2]
    y2 = boxes_f[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    # Stable descending sort preserves deterministic tie-breaking matching torchvision.
    order = np.argsort(-scores_f, kind="mergesort")
    keep: list[int] = []

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        inter_w = np.maximum(0.0, xx2 - xx1)
        inter_h = np.maximum(0.0, yy2 - yy1)
        inter = inter_w * inter_h
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)

        order = rest[iou <= iou_threshold]

    return np.asarray(keep, dtype=np.int64)


def batched_nms_numpy(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    iou_threshold: float = 0.7,
) -> np.ndarray:
    """Run class-aware NMS via the ``torchvision.ops.batched_nms`` coordinate-offset trick.

    Shifts boxes of each class into disjoint spatial regions by adding
    ``label * (max_coordinate + 1)`` to all coordinates before applying standard NMS.

    Args:
        boxes: ``(N, 4)`` ``xyxy`` bounding boxes.
        scores: ``(N,)`` confidence scores.
        labels: ``(N,)`` integer class indices.
        iou_threshold: IoU suppression threshold within each class.

    Returns:
        1D ``int64`` array of kept indices sorted by descending score.
    """
    boxes_f = np.asarray(boxes, dtype=np.float32)
    scores_f = np.asarray(scores, dtype=np.float32)
    labels_i = np.asarray(labels, dtype=np.int64)
    if boxes_f.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)
    if labels_i.ndim != 1 or labels_i.shape[0] != boxes_f.shape[0]:
        msg = f"Expected labels of shape ({boxes_f.shape[0]},), got {labels_i.shape}."
        raise ValueError(msg)

    # Use float64 offsets so large label counts never lose spatial precision.
    max_coordinate = float(np.max(boxes_f))
    min_coordinate = float(np.min(boxes_f))
    span = max(abs(max_coordinate), abs(min_coordinate)) + 1.0
    offsets = labels_i.astype(np.float64) * (2.0 * span)
    shifted = boxes_f.astype(np.float64) + offsets[:, None]

    # Run float64 NMS when shifted coordinates could overflow float32 precision.
    x1 = shifted[:, 0]
    y1 = shifted[:, 1]
    x2 = shifted[:, 2]
    y2 = shifted[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    order = np.argsort(-scores_f, kind="mergesort")
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)
        order = rest[iou <= iou_threshold]

    return np.asarray(keep, dtype=np.int64)


def filter_scores_and_topk(
    scores: np.ndarray,
    score_thr: float,
    pre_nms_topk: int = 30000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Filter multi-label ``(N, K)`` scores above ``score_thr`` and retain top-K entries.

    Matches upstream ``filter_scores_and_topk`` in ``deploy/test_coco_pytorch.py``:
    enumerates all ``(anchor_idx, class_idx)`` pairs with ``score > score_thr``,
    sorts descending by score, and truncates to ``pre_nms_topk``.

    Args:
        scores: 2D score matrix of shape ``(N, K)`` (post-sigmoid probabilities).
        score_thr: Strict lower score threshold (keeps ``scores > score_thr``).
        pre_nms_topk: Maximum number of candidate detections retained before NMS.

    Returns:
        Tuple ``(filtered_scores, box_indices, labels)`` of 1D arrays with dtypes
        ``(float32, int64, int32)``.
    """
    scores_f = np.asarray(scores, dtype=np.float32)
    if scores_f.ndim != 2:
        msg = f"Expected 2D scores of shape (N, K), got {scores_f.shape}."
        raise ValueError(msg)
    if pre_nms_topk < 0:
        msg = f"pre_nms_topk must be non-negative, got {pre_nms_topk}."
        raise ValueError(msg)

    box_idx, cls_idx = np.nonzero(scores_f > score_thr)
    if box_idx.size == 0 or pre_nms_topk == 0:
        return (
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int32),
        )

    kept_scores = scores_f[box_idx, cls_idx]
    order = np.argsort(-kept_scores, kind="mergesort")
    if pre_nms_topk > 0 and order.size > pre_nms_topk:
        order = order[:pre_nms_topk]

    return (
        kept_scores[order].astype(np.float32, copy=False),
        box_idx[order].astype(np.int64, copy=False),
        cls_idx[order].astype(np.int32, copy=False),
    )


def postprocess_detections(
    scores: np.ndarray,
    bboxes: np.ndarray,
    *,
    score_thr: float = 0.05,
    iou_thr: float = 0.7,
    pre_nms_topk: int = 30000,
    post_nms_topk: int = 300,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run full WeDetect open-vocabulary post-processing on single-image outputs.

    Args:
        scores: Post-sigmoid class probabilities of shape ``(N, K)`` (or ``(1, N, K)``).
        bboxes: Decoded ``xyxy`` boxes of shape ``(N, 4)`` (or ``(1, N, 4)``).
        score_thr: Minimum class score threshold (strict ``>``).
        iou_thr: Class-aware NMS IoU threshold (default ``0.7``).
        pre_nms_topk: Candidate cap before NMS (default ``30000``).
        post_nms_topk: Final detection cap after NMS (default ``300``).

    Returns:
        Tuple ``(boxes, scores, labels)`` with shapes ``(M, 4)``, ``(M,)``, ``(M,)``.
    """
    scores_2d = np.asarray(scores, dtype=np.float32)
    bboxes_2d = np.asarray(bboxes, dtype=np.float32)
    if scores_2d.ndim == 3:
        if scores_2d.shape[0] != 1:
            msg = f"Expected single-image scores (1, N, K) or (N, K), got {scores_2d.shape}."
            raise ValueError(msg)
        scores_2d = scores_2d[0]
    if bboxes_2d.ndim == 3:
        if bboxes_2d.shape[0] != 1:
            msg = f"Expected single-image bboxes (1, N, 4) or (N, 4), got {bboxes_2d.shape}."
            raise ValueError(msg)
        bboxes_2d = bboxes_2d[0]

    if post_nms_topk < 0:
        msg = f"post_nms_topk must be non-negative, got {post_nms_topk}."
        raise ValueError(msg)

    filt_scores, box_idx, filt_labels = filter_scores_and_topk(
        scores_2d,
        score_thr=score_thr,
        pre_nms_topk=pre_nms_topk,
    )
    if filt_scores.size == 0 or post_nms_topk == 0:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
        )

    filt_boxes = bboxes_2d[box_idx]
    keep = batched_nms_numpy(filt_boxes, filt_scores, filt_labels, iou_threshold=iou_thr)
    if post_nms_topk > 0 and keep.size > post_nms_topk:
        keep = keep[:post_nms_topk]

    return (
        filt_boxes[keep].astype(np.float32, copy=False),
        filt_scores[keep].astype(np.float32, copy=False),
        filt_labels[keep].astype(np.int32, copy=False),
    )


def proposal_nms(
    scores: np.ndarray,
    bboxes: np.ndarray,
    *,
    score_thr: float = 0.1,
    iou_thr: float = 0.7,
    keep_top_k: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run class-agnostic proposal NMS for WeDetect-Uni and WeDetect-Anything.

    Matches upstream ``wedetect_anything/infer_anything.py``: reduces per-prompt scores
    via ``obj = scores.max(axis=-1)``, keeps ``obj > score_thr``, applies class-agnostic
    NMS at ``iou_thr``, and returns the top ``keep_top_k`` proposals along with their
    original anchor indices for indexing ``cls_embeds`` and level ``(scale, bias)``.

    Args:
        scores: Proposal scores of shape ``(N, P)``, ``(1, N, P)``, or ``(N,)``.
        bboxes: Proposal ``xyxy`` boxes of shape ``(N, 4)`` or ``(1, N, 4)``.
        score_thr: Minimum objectness score (strict ``>``).
        iou_thr: Class-agnostic NMS IoU threshold (default ``0.7``).
        keep_top_k: Maximum number of proposals to keep (default ``100``).

    Returns:
        Tuple ``(kept_boxes, kept_scores, kept_anchor_indices)`` with shapes
        ``(M, 4)``, ``(M,)``, ``(M,)`` and dtypes ``(float32, float32, int64)``.
    """
    scores_arr = np.asarray(scores, dtype=np.float32)
    bboxes_arr = np.asarray(bboxes, dtype=np.float32)

    if scores_arr.ndim == 3:
        if scores_arr.shape[0] != 1:
            msg = f"Expected single-image scores (1, N, P), got {scores_arr.shape}."
            raise ValueError(msg)
        scores_arr = scores_arr[0]
    if bboxes_arr.ndim == 3:
        if bboxes_arr.shape[0] != 1:
            msg = f"Expected single-image bboxes (1, N, 4), got {bboxes_arr.shape}."
            raise ValueError(msg)
        bboxes_arr = bboxes_arr[0]

    obj_scores = np.max(scores_arr, axis=-1) if scores_arr.ndim == 2 else scores_arr
    if obj_scores.ndim != 1 or obj_scores.shape[0] != bboxes_arr.shape[0]:
        msg = (
            f"Proposal scores length ({obj_scores.shape}) does not match "
            f"bboxes count ({bboxes_arr.shape[0]})."
        )
        raise ValueError(msg)
    if keep_top_k < 0:
        msg = f"keep_top_k must be non-negative, got {keep_top_k}."
        raise ValueError(msg)

    valid_idx = np.nonzero(obj_scores > score_thr)[0]
    if valid_idx.size == 0 or keep_top_k == 0:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    valid_boxes = bboxes_arr[valid_idx]
    valid_scores = obj_scores[valid_idx]
    keep_local = nms_numpy(valid_boxes, valid_scores, iou_threshold=iou_thr)
    if keep_top_k > 0 and keep_local.size > keep_top_k:
        keep_local = keep_local[:keep_top_k]

    anchor_indices = valid_idx[keep_local].astype(np.int64, copy=False)
    return (
        valid_boxes[keep_local].astype(np.float32, copy=False),
        valid_scores[keep_local].astype(np.float32, copy=False),
        anchor_indices,
    )


__all__ = [
    "batched_nms_numpy",
    "filter_scores_and_topk",
    "nms_numpy",
    "postprocess_detections",
    "proposal_nms",
]
