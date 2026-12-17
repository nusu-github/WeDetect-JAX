"""Image pre-processing, static-shape JAX NMS, host NMS, and WeDetect-Anything matching."""

from typing import Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image


def letterbox_pil(
    img: Image.Image,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114),
    scale_up: bool = True,
) -> Tuple[np.ndarray, float, Tuple[float, float], Tuple[int, int]]:
    """Resize a PIL RGB image preserving aspect ratio with constant padding.

    Returns:
        ``(image_nhwc_f32, ratio, (dw_half, dh_half), (ori_h, ori_w))``
        where ``image_nhwc_f32`` has shape ``(1, H, W, 3)`` in ``[0, 1]``.
    """
    ori_w, ori_h = img.size
    target_w, target_h = new_shape[1], new_shape[0]

    r = min(target_w / ori_w, target_h / ori_h)
    if not scale_up:
        r = min(r, 1.0)

    new_unpad = (int(round(ori_w * r)), int(round(ori_h * r)))
    img_resized = img.resize(new_unpad, Image.Resampling.BILINEAR)

    dw, dh = target_w - new_unpad[0], target_h - new_unpad[1]
    left, top = dw // 2, dh // 2

    canvas = Image.new("RGB", (target_w, target_h), color)
    canvas.paste(img_resized, (left, top))
    arr = (np.asarray(canvas, dtype=np.float32) / 255.0)[None, ...]
    return arr, r, (dw / 2.0, dh / 2.0), (ori_h, ori_w)


def rescale_bboxes(
    bboxes: np.ndarray,
    ratio: float,
    offset: Tuple[float, float],
    ori_shape: Tuple[int, int],
) -> np.ndarray:
    """Undo letterbox padding and scaling, clipping xyxy boxes to ``(ori_h, ori_w)``."""
    out = bboxes.astype(np.float32).copy()
    off_x, off_y = offset
    out[..., 0::2] -= off_x
    out[..., 1::2] -= off_y
    out /= ratio
    ori_h, ori_w = ori_shape
    out[..., 0::2] = np.clip(out[..., 0::2], 0.0, float(ori_w))
    out[..., 1::2] = np.clip(out[..., 1::2], 0.0, float(ori_h))
    return out


def _box_iou_matrix(boxes: jax.Array) -> jax.Array:
    """Pairwise IoU matrix for ``boxes`` of shape ``(M, 4)`` in xyxy."""
    x1 = jnp.maximum(boxes[:, None, 0], boxes[None, :, 0])
    y1 = jnp.maximum(boxes[:, None, 1], boxes[None, :, 1])
    x2 = jnp.minimum(boxes[:, None, 2], boxes[None, :, 2])
    y2 = jnp.minimum(boxes[:, None, 3], boxes[None, :, 3])
    inter = jnp.maximum(0.0, x2 - x1) * jnp.maximum(0.0, y2 - y1)
    areas = jnp.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * jnp.maximum(
        0.0, boxes[:, 3] - boxes[:, 1]
    )
    union = areas[:, None] + areas[None, :] - inter
    return jnp.where(union > 0.0, inter / jnp.maximum(union, 1e-7), 0.0)


def static_padded_nms(
    bboxes: jax.Array,
    scores: jax.Array,
    iou_thr: float = 0.7,
    score_thr: float = 0.05,
    pre_nms_topk: int = 300,
    max_dets: int = 100,
    class_aware: bool = True,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Static-shape, JIT- and ``jax.export``-compatible greedy NMS.

    Suitable for single-graph XSE / Direct PJRT / LiteRT deployment where dynamic
    boolean indexing is disallowed.

    Args:
        bboxes: ``(N, 4)`` xyxy boxes.
        scores: ``(N, K)`` per-class confidences (or ``(N,)`` for class-agnostic).
        iou_thr: IoU suppression threshold.
        score_thr: Confidence threshold.
        pre_nms_topk: Candidate pool size selected via ``jax.lax.top_k``.
        max_dets: Fixed output detection slot count (padded with zeros).
        class_aware: Apply class-aware offset suppression when ``scores.ndim == 2``.

    Returns:
        ``(out_boxes, out_scores, out_labels, valid_mask)`` each of leading length ``max_dets``.
    """
    if scores.ndim == 2:
        n, k = scores.shape
        flat_scores = scores.reshape(-1)
        top_k = min(pre_nms_topk, n * k)
        cand_scores, flat_idx = jax.lax.top_k(flat_scores, top_k)
        box_idx = flat_idx // k
        cand_labels = flat_idx % k
        cand_boxes = bboxes[box_idx]
    else:
        n = scores.shape[0]
        top_k = min(pre_nms_topk, n)
        cand_scores, box_idx = jax.lax.top_k(scores, top_k)
        cand_labels = jnp.zeros((top_k,), dtype=jnp.int32)
        cand_boxes = bboxes[box_idx]

    active = cand_scores > score_thr
    ious = _box_iou_matrix(cand_boxes)
    if class_aware and scores.ndim == 2:
        same_class = cand_labels[:, None] == cand_labels[None, :]
        suppress_mat = (ious > iou_thr) & same_class
    else:
        suppress_mat = ious > iou_thr

    out_boxes = jnp.zeros((max_dets, 4), dtype=bboxes.dtype)
    out_scores = jnp.zeros((max_dets,), dtype=scores.dtype)
    out_labels = jnp.zeros((max_dets,), dtype=jnp.int32)
    out_valid = jnp.zeros((max_dets,), dtype=jnp.bool_)

    def body_fn(step, state):
        active_mask, ob, os_, ol, ov = state
        eff_scores = jnp.where(active_mask, cand_scores, -1.0)
        best = jnp.argmax(eff_scores)
        best_score = eff_scores[best]
        is_valid = best_score > score_thr

        ob = jax.lax.cond(
            is_valid, lambda x: x.at[step].set(cand_boxes[best]), lambda x: x, ob
        )
        os_ = jax.lax.cond(
            is_valid, lambda x: x.at[step].set(best_score), lambda x: x, os_
        )
        ol = jax.lax.cond(
            is_valid, lambda x: x.at[step].set(cand_labels[best]), lambda x: x, ol
        )
        ov = ov.at[step].set(is_valid)

        # Suppress best and all overlapping candidates of same class.
        new_active = active_mask & (~suppress_mat[best])
        new_active = new_active.at[best].set(False)
        return (new_active, ob, os_, ol, ov)

    _, out_boxes, out_scores, out_labels, out_valid = jax.lax.fori_loop(
        0, max_dets, body_fn, (active, out_boxes, out_scores, out_labels, out_valid)
    )
    return out_boxes, out_scores, out_labels, out_valid


def host_batched_nms(
    bboxes: np.ndarray,
    scores: np.ndarray,
    score_thr: float = 0.05,
    iou_thr: float = 0.7,
    pre_nms_topk: int = 30000,
    max_dets: int = 300,
) -> Dict[str, np.ndarray]:
    """NumPy host-side class-aware NMS mirroring ``deploy/eval_onnx.py``."""
    bboxes = np.asarray(bboxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    valid_mask = scores > score_thr
    if not np.any(valid_mask):
        return {
            "bboxes": np.zeros((0, 4), dtype=np.float32),
            "scores": np.zeros((0,), dtype=np.float32),
            "labels": np.zeros((0,), dtype=np.int32),
            "anchor_indices": np.zeros((0,), dtype=np.int32),
        }

    box_idxs, labels = np.nonzero(valid_mask)
    cand_scores = scores[box_idxs, labels]
    order = np.argsort(-cand_scores)[:pre_nms_topk]
    cand_scores = cand_scores[order]
    box_idxs = box_idxs[order]
    labels = labels[order].astype(np.int32)
    cand_boxes = bboxes[box_idxs]

    # Coordinate offset trick identical to torchvision.ops.batched_nms.
    max_coord = float(cand_boxes.max()) if cand_boxes.size else 0.0
    offsets = labels.astype(np.float32) * (max_coord + 1.0)
    shifted = cand_boxes + offsets[:, None]

    x1, y1, x2, y2 = shifted[:, 0], shifted[:, 1], shifted[:, 2], shifted[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    rem = np.arange(len(cand_scores), dtype=np.int32)
    keep = []
    while rem.size > 0 and len(keep) < max_dets:
        i = rem[0]
        keep.append(int(i))
        if rem.size == 1:
            break
        rest = rem[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-7)
        rem = rest[iou <= iou_thr]

    keep_arr = np.asarray(keep, dtype=np.int32)
    return {
        "bboxes": cand_boxes[keep_arr],
        "scores": cand_scores[keep_arr],
        "labels": labels[keep_arr],
        "anchor_indices": box_idxs[keep_arr].astype(np.int32),
    }


def proposal_nms_and_vocab_match(
    scores: np.ndarray,
    bboxes: np.ndarray,
    embeds: np.ndarray,
    text_bank: np.ndarray,
    grid_sizes: Tuple[int, int, int],
    level_scales: Tuple[float, float, float],
    level_biases: Tuple[float, float, float],
    obj_thr: float = 0.1,
    iou_thr: float = 0.7,
    keep_top_k: int = 100,
    match_thr: float = 0.4,
) -> Dict[str, np.ndarray]:
    """WeDetect-Anything post-processing: objectness NMS -> vocabulary cosine match."""
    obj = scores.max(axis=1, keepdims=True)  # (N, 1)
    nms_res = host_batched_nms(
        bboxes, obj, score_thr=obj_thr, iou_thr=iou_thr, max_dets=keep_top_k
    )
    anchor_idx = nms_res["anchor_indices"]
    if anchor_idx.size == 0:
        return {
            "bboxes": np.zeros((0, 4), dtype=np.float32),
            "scores": np.zeros((0,), dtype=np.float32),
            "labels": np.zeros((0,), dtype=np.int32),
            "objectness": np.zeros((0,), dtype=np.float32),
        }

    box_scales = np.concatenate(
        [np.full(g, s, dtype=np.float32) for g, s in zip(grid_sizes, level_scales)]
    )
    box_biases = np.concatenate(
        [np.full(g, b, dtype=np.float32) for g, b in zip(grid_sizes, level_biases)]
    )

    kept_embeds = embeds[anchor_idx].astype(np.float32)  # (M, C)
    logits = (kept_embeds @ text_bank.astype(np.float32).T) * box_scales[anchor_idx, None] + box_biases[anchor_idx, None]
    probs = 1.0 / (1.0 + np.exp(-logits))
    best_cls = np.argmax(probs, axis=-1).astype(np.int32)
    best_conf = probs[np.arange(len(anchor_idx)), best_cls]

    keep = best_conf >= match_thr
    return {
        "bboxes": nms_res["bboxes"][keep],
        "scores": best_conf[keep].astype(np.float32),
        "labels": best_cls[keep],
        "objectness": nms_res["scores"][keep].astype(np.float32),
    }
