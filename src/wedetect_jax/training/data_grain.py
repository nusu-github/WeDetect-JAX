"""Deterministic Grain data pipelines for WeDetect (all 4 modes) and WeDetect-Ref (Stages 1-3).

Implements pure Python + NumPy + OpenCV ports of:
  - ``YOLOLoadAnnotations.merge_multi_segment`` + RLE-to-polygon contour extraction
  - ``MultiModalMosaic`` (4-image mosaic with polygon & bbox coordinate translation)
  - ``WeDetectRandomAffine`` (homography warp + 1000-vertex polygon resampling mask-refine)
  - ``YOLOv5MultiModalMixUp`` (Beta(32, 32) blend)
  - ``WeDetectHSVRandomAug`` & ``RandomFlip``
  - ``WeDetectLetterResize`` (Stage 2 post-Mosaic-close pipeline)
  - ``RandomLoadText`` (positive + negative class sampling, synonym selection, XLM-R tokenization)
  - ``WeDetect-Ref`` Stage 1/2 generative SFT and Stage 3 referring SFT (missed-GT injection,
    random proposal permutation, and soft IoU ``> 0.5`` targets).
"""

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast

import grain
import numpy as np
from PIL import Image

from wedetect_jax.models.qwen3_vl_preprocess import prepare_ref_inputs
from wedetect_jax.models.xlm_roberta import tokenize_xlmr_prompts
from wedetect_jax.training.losses import build_stage3_proposals_and_targets


# --------------------------------------------------------------------------- #
#  Mask-Refine Polygon Bridging & 1000-Vertex Resampling                      #
# --------------------------------------------------------------------------- #
def _min_pair_index(arr1: np.ndarray, arr2: np.ndarray) -> tuple[int, int]:
    dis = np.sum((arr1[:, None, :] - arr2[None, :, :]) ** 2, axis=-1)
    i1, i2 = np.unravel_index(int(np.argmin(dis)), dis.shape)
    return int(i1), int(i2)


def merge_multi_segment(polygons: Sequence[np.ndarray]) -> np.ndarray:
    """Bridge disjoint polygons of one instance via minimum-distance thin lines.

    Exact port of ``YOLOLoadAnnotations.merge_multi_segment`` in ``transforms.py:1017-1088``.
    """
    if len(polygons) == 0:
        return np.zeros((0,), dtype=np.float32)
    if len(polygons) == 1:
        return np.asarray(polygons[0], dtype=np.float32).reshape(-1)

    segments = [np.asarray(p, dtype=np.float32).reshape(-1, 2) for p in polygons]
    idx_list: list[list[int]] = [[] for _ in range(len(segments))]
    for i in range(1, len(segments)):
        idx1, idx2 = _min_pair_index(segments[i - 1], segments[i])
        idx_list[i - 1].append(idx1)
        idx_list[i].append(idx2)

    s: list[np.ndarray] = []
    for k in range(2):
        if k == 0:
            for i, idx in enumerate(idx_list):
                cur_idx = list(idx)
                if len(cur_idx) == 2 and cur_idx[0] > cur_idx[1]:
                    cur_idx = cur_idx[::-1]
                    segments[i] = segments[i][::-1, :]
                segments[i] = np.roll(segments[i], -cur_idx[0], axis=0)
                segments[i] = np.concatenate([segments[i], segments[i][:1]], axis=0)
                if i in (0, len(idx_list) - 1):
                    s.append(segments[i])
                else:
                    span = cur_idx[1] - cur_idx[0]
                    s.append(segments[i][0 : span + 1])
        else:
            for i in range(len(idx_list) - 1, -1, -1):
                if i not in (0, len(idx_list) - 1):
                    idx = idx_list[i]
                    nidx = abs(idx[1] - idx[0])
                    s.append(segments[i][nidx:])
    return np.concatenate(s, axis=0).reshape(-1).astype(np.float32)


def rle_to_polygons(segmentation: dict[str, Any], height: int, width: int) -> list[np.ndarray]:
    """Decode COCO compressed or uncompressed RLE mask into ``[x1, y1, ...]`` polygons."""
    import cv2

    mask_u8: np.ndarray | None = None
    counts = segmentation.get("counts")
    if isinstance(counts, list):
        flat = np.zeros((height * width,), dtype=np.uint8)
        pos = 0
        val = 0
        for c in counts:
            c_int = int(c)
            if val == 1:
                flat[pos : pos + c_int] = 1
            pos += c_int
            val ^= 1
        # COCO RLE is column-major (Fortran order)
        mask_u8 = flat.reshape((height, width), order="F")
    else:
        from pycocotools import mask as coco_mask  # type: ignore[import-untyped]

        rle_obj: Any = segmentation
        if isinstance(counts, str):
            rle_obj = {"size": [height, width], "counts": counts.encode("utf-8")}
        decoded = coco_mask.decode(cast(Any, rle_obj))
        mask_u8 = decoded[:, :, 0] if decoded.ndim == 3 else decoded

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys: list[np.ndarray] = []
    for cnt in contours:
        pts = cnt.reshape(-1, 2)
        if pts.shape[0] >= 3:
            polys.append(pts.reshape(-1).astype(np.float32))
    return polys


def parse_instance_polygon(segmentation: Any, height: int, width: int) -> np.ndarray | None:
    """Parse a COCO polygon list or RLE dict into a single bridged polygon ``(2*V,)``."""
    polys: list[np.ndarray] = []
    if isinstance(segmentation, list):
        for p in segmentation:
            if len(p) >= 6 and len(p) % 2 == 0:
                polys.append(np.asarray(p, dtype=np.float32))
    elif isinstance(segmentation, dict) and "counts" in segmentation:
        polys = rle_to_polygons(segmentation, height, width)
    if not polys:
        return None
    return merge_multi_segment(polys)


def resample_polygon(poly: np.ndarray, resample_num: int = 1000) -> np.ndarray:
    """Resample a ``(2*V,)`` polygon to ``resample_num`` vertices matching ``transforms.py:693-714``."""
    pts = poly.reshape(-1, 2).astype(np.float32)
    if pts.shape[0] < 3:
        return np.zeros((resample_num * 2,), dtype=np.float32)
    closed = np.concatenate([pts, pts[0:1, :]], axis=0)
    x = np.linspace(0.0, float(len(closed) - 1), resample_num, dtype=np.float32)
    xp = np.arange(len(closed), dtype=np.float32)
    xs = np.interp(x, xp, closed[:, 0])
    ys = np.interp(x, xp, closed[:, 1])
    return np.stack([xs, ys], axis=1).reshape(-1).astype(np.float32)


def _warp_xy_points(pts_xy: np.ndarray, warp_matrix: np.ndarray) -> np.ndarray:
    hom = np.concatenate([pts_xy, np.ones((pts_xy.shape[0], 1), dtype=np.float32)], axis=-1)
    proj = hom @ warp_matrix.T
    denom = np.where(np.abs(proj[:, 2:3]) > 1e-8, proj[:, 2:3], 1.0)
    return (proj[:, :2] / denom).astype(np.float32)


# --------------------------------------------------------------------------- #
#  WeDetect Augmentations (Mosaic, RandomAffine, MixUp, HSV, Flip, Letterbox) #
# --------------------------------------------------------------------------- #
def filter_gt_bboxes(
    orig_bboxes: np.ndarray,
    warped_bboxes: np.ndarray,
    *,
    min_bbox_size: float = 2.0,
    min_area_ratio: float = 0.1,
    max_aspect_ratio: float = 100.0,
) -> np.ndarray:
    """Filter degenerate warped boxes matching ``WeDetectRandomAffine.filter_gt_bboxes``."""
    ow = np.maximum(orig_bboxes[:, 2] - orig_bboxes[:, 0], 0.0)
    oh = np.maximum(orig_bboxes[:, 3] - orig_bboxes[:, 1], 0.0)
    ww = np.maximum(warped_bboxes[:, 2] - warped_bboxes[:, 0], 0.0)
    wh = np.maximum(warped_bboxes[:, 3] - warped_bboxes[:, 1], 0.0)
    ar = np.maximum(ww / (wh + 1e-16), wh / (ww + 1e-16))
    wh_ok = (ww > min_bbox_size) & (wh > min_bbox_size)
    area_ok = (ww * wh) / (ow * oh + 1e-16) > min_area_ratio
    ar_ok = ar < max_aspect_ratio
    return wh_ok & area_ok & ar_ok


def apply_wedetect_random_affine(
    img_rgb: np.ndarray,
    bboxes: np.ndarray,
    labels: np.ndarray,
    polygons: list[np.ndarray | None] | None,
    rng: np.random.Generator,
    *,
    border: tuple[int, int] = (0, 0),
    scaling_ratio_range: tuple[float, float] = (0.5, 1.5),
    max_rotate_degree: float = 0.0,
    max_shear_degree: float = 0.0,
    max_translate_ratio: float = 0.1,
    max_aspect_ratio: float = 100.0,
    border_val: tuple[int, int, int] = (114, 114, 114),
    use_mask_refine: bool = False,
    resample_num: int = 1000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray | None] | None]:
    """Apply ``WeDetectRandomAffine`` with optional 1000-vertex polygon mask-refine."""
    import cv2

    in_h, in_w = img_rgb.shape[:2]
    out_w = in_w + border[0] * 2
    out_h = in_h + border[1] * 2

    center = np.eye(3, dtype=np.float32)
    center[0, 2] = -in_w / 2.0
    center[1, 2] = -in_h / 2.0

    rot_deg = float(rng.uniform(-max_rotate_degree, max_rotate_degree))
    rad = math.radians(rot_deg)
    rot_m = np.array(
        [
            [math.cos(rad), -math.sin(rad), 0.0],
            [math.sin(rad), math.cos(rad), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    scale = float(rng.uniform(scaling_ratio_range[0], scaling_ratio_range[1]))
    scale_m = np.array([[scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    sx = math.radians(float(rng.uniform(-max_shear_degree, max_shear_degree)))
    sy = math.radians(float(rng.uniform(-max_shear_degree, max_shear_degree)))
    shear_m = np.array(
        [[1.0, math.tan(sx), 0.0], [math.tan(sy), 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    tx = float(rng.uniform(0.5 - max_translate_ratio, 0.5 + max_translate_ratio)) * out_w
    ty = float(rng.uniform(0.5 - max_translate_ratio, 0.5 + max_translate_ratio)) * out_h
    trans_m = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]], dtype=np.float32)

    warp_m = trans_m @ shear_m @ rot_m @ scale_m @ center
    warped_img = cv2.warpPerspective(img_rgb, warp_m, dsize=(out_w, out_h), borderValue=border_val)

    if bboxes.shape[0] == 0:
        return warped_img, bboxes, labels, ([] if polygons is not None else None)

    orig_scaled = bboxes.astype(np.float32) * scale
    new_polys: list[np.ndarray | None] | None = [] if polygons is not None else None
    new_boxes = np.zeros_like(bboxes, dtype=np.float32)

    for idx in range(bboxes.shape[0]):
        poly = polygons[idx] if (use_mask_refine and polygons is not None) else None
        if poly is not None and poly.size >= 6:
            res = resample_polygon(poly, resample_num=resample_num).reshape(-1, 2)
            w_pts = _warp_xy_points(res, warp_m)
            inside = (
                (w_pts[:, 0] >= 0.0)
                & (w_pts[:, 1] >= 0.0)
                & (w_pts[:, 0] <= float(out_w))
                & (w_pts[:, 1] <= float(out_h))
            )
            in_pts = w_pts[inside]
            if in_pts.shape[0] > 0:
                xy_min = np.min(in_pts, axis=0)
                xy_max = np.max(in_pts, axis=0)
                new_boxes[idx] = np.array(
                    [
                        np.clip(xy_min[0], 0.0, out_w - 1e-3),
                        np.clip(xy_min[1], 0.0, out_h - 1e-3),
                        np.clip(xy_max[0], 0.0, out_w - 1e-3),
                        np.clip(xy_max[1], 0.0, out_h - 1e-3),
                    ],
                    dtype=np.float32,
                )
            clipped_pts = np.stack(
                [np.clip(w_pts[:, 0], 0.0, float(out_w)), np.clip(w_pts[:, 1], 0.0, float(out_h))],
                axis=1,
            ).reshape(-1)
            if new_polys is not None:
                new_polys.append(clipped_pts)
        else:
            x1, y1, x2, y2 = bboxes[idx]
            corners = np.array([[x1, y1], [x2, y2], [x1, y2], [x2, y1]], dtype=np.float32)
            wc = _warp_xy_points(corners, warp_m)
            bx1 = float(np.clip(np.min(wc[:, 0]), 0.0, float(out_w)))
            by1 = float(np.clip(np.min(wc[:, 1]), 0.0, float(out_h)))
            bx2 = float(np.clip(np.max(wc[:, 0]), 0.0, float(out_w)))
            by2 = float(np.clip(np.max(wc[:, 1]), 0.0, float(out_h)))
            new_boxes[idx] = np.array([bx1, by1, bx2, by2], dtype=np.float32)
            if new_polys is not None:
                new_polys.append(None)

    keep = filter_gt_bboxes(orig_scaled, new_boxes, max_aspect_ratio=max_aspect_ratio)
    kept_polys = (
        [p for p, k in zip(new_polys, keep.tolist(), strict=True) if k]
        if new_polys is not None
        else None
    )
    return warped_img, new_boxes[keep], labels[keep], kept_polys


def apply_mosaic_4(
    items: Sequence[dict[str, Any]],
    img_scale: tuple[int, int],
    rng: np.random.Generator,
    pad_val: int = 114,
) -> dict[str, Any]:
    """Combine 4 samples into a ``(2*H, 2*W)`` canvas matching ``MultiModalMosaic``."""
    import cv2

    target_w, target_h = img_scale
    yc = int(rng.uniform(0.5 * target_h, 1.5 * target_h))
    xc = int(rng.uniform(0.5 * target_w, 1.5 * target_w))
    mosaic_img = np.full((target_h * 2, target_w * 2, 3), pad_val, dtype=np.uint8)

    all_boxes: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_polys: list[np.ndarray | None] = []
    has_polys = any(it.get("polygons") is not None for it in items)

    for i, it in enumerate(items):
        img = it["img"]
        h0, w0 = img.shape[:2]
        ratio = min(target_h / float(h0), target_w / float(w0))
        if ratio != 1.0:
            interp = cv2.INTER_AREA if ratio < 1.0 else cv2.INTER_LINEAR
            img = cv2.resize(
                img, (max(1, int(w0 * ratio)), max(1, int(h0 * ratio))), interpolation=interp
            )
        h, w = img.shape[:2]

        if i == 0:  # top-left
            x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
            x1b, y1b, x2b, y2b = w - (x2a - x1a), h - (y2a - y1a), w, h
        elif i == 1:  # top-right
            x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, target_w * 2), yc
            x1b, y1b, x2b, y2b = 0, h - (y2a - y1a), min(w, x2a - x1a), h
        elif i == 2:  # bottom-left
            x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(target_h * 2, yc + h)
            x1b, y1b, x2b, y2b = w - (x2a - x1a), 0, w, min(y2a - y1a, h)
        else:  # bottom-right
            x1a, y1a, x2a, y2a = xc, yc, min(xc + w, target_w * 2), min(target_h * 2, yc + h)
            x1b, y1b, x2b, y2b = 0, 0, min(w, x2a - x1a), min(y2a - y1a, h)

        mosaic_img[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
        pad_w = float(x1a - x1b)
        pad_h = float(y1a - y1b)
        sx = w / float(w0)
        sy = h / float(h0)

        boxes = it["bboxes"].astype(np.float32).copy()
        labels = it["labels"].astype(np.int32).copy()
        if boxes.shape[0] > 0:
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]] * sx + pad_w, 0.0, float(target_w * 2))
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]] * sy + pad_h, 0.0, float(target_h * 2))
            all_boxes.append(boxes)
            all_labels.append(labels)
            if has_polys:
                it_polys = it.get("polygons") or [None] * boxes.shape[0]
                for p in it_polys:
                    if p is not None and p.size >= 6:
                        pc = p.astype(np.float32).copy()
                        pc[0::2] = np.clip(pc[0::2] * sx + pad_w, 0.0, float(target_w * 2))
                        pc[1::2] = np.clip(pc[1::2] * sy + pad_h, 0.0, float(target_h * 2))
                        all_polys.append(pc)
                    else:
                        all_polys.append(None)

    cat_boxes = (
        np.concatenate(all_boxes, axis=0) if all_boxes else np.zeros((0, 4), dtype=np.float32)
    )
    cat_labels = (
        np.concatenate(all_labels, axis=0) if all_labels else np.zeros((0,), dtype=np.int32)
    )
    return {
        "img": mosaic_img,
        "bboxes": cat_boxes,
        "labels": cat_labels,
        "polygons": all_polys if has_polys else None,
    }


def apply_mixup(
    item1: dict[str, Any],
    item2: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Blend two mosaic-affine samples with ``Beta(32.0, 32.0)`` matching ``YOLOv5MultiModalMixUp``."""
    alpha = float(rng.beta(32.0, 32.0))
    blended = (
        item1["img"].astype(np.float32) * alpha + item2["img"].astype(np.float32) * (1.0 - alpha)
    ).astype(np.uint8)
    boxes = np.concatenate([item1["bboxes"], item2["bboxes"]], axis=0)
    labels = np.concatenate([item1["labels"], item2["labels"]], axis=0)
    return {"img": blended, "bboxes": boxes, "labels": labels, "polygons": None}


def apply_hsv_aug(
    img_rgb: np.ndarray,
    rng: np.random.Generator,
    hue_delta: float = 0.015,
    saturation_delta: float = 0.7,
    value_delta: float = 0.4,
) -> np.ndarray:
    """Apply ``WeDetectHSVRandomAug`` via OpenCV LUTs."""
    import cv2

    gains = (
        rng.uniform(-1.0, 1.0, size=3) * np.array([hue_delta, saturation_delta, value_delta]) + 1.0
    )
    hue, sat, val = cv2.split(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV))
    table = np.arange(0, 256, dtype=np.float32)
    lut_h = ((table * gains[0]) % 180).astype(np.uint8)
    lut_s = np.clip(table * gains[1], 0, 255).astype(np.uint8)
    lut_v = np.clip(table * gains[2], 0, 255).astype(np.uint8)
    hsv = cv2.merge((cv2.LUT(hue, lut_h), cv2.LUT(sat, lut_s), cv2.LUT(val, lut_v)))
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def apply_random_flip(
    img_rgb: np.ndarray,
    bboxes: np.ndarray,
    rng: np.random.Generator,
    prob: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    if float(rng.random()) >= prob:
        return img_rgb, bboxes
    w = float(img_rgb.shape[1])
    flipped = np.ascontiguousarray(img_rgb[:, ::-1, :])
    if bboxes.shape[0] == 0:
        return flipped, bboxes
    fb = bboxes.copy()
    fb[:, 0] = w - bboxes[:, 2]
    fb[:, 2] = w - bboxes[:, 0]
    return flipped, fb


def apply_letterbox_train(
    img_rgb: np.ndarray,
    bboxes: np.ndarray,
    polygons: list[np.ndarray | None] | None,
    img_scale: tuple[int, int],
    pad_val: int = 114,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray | None] | None]:
    """Resize + integer letterbox pad matching ``WeDetectKeepRatioResize`` + ``WeDetectLetterResize``."""
    import cv2

    target_w, target_h = img_scale
    h0, w0 = img_rgb.shape[:2]
    ratio = min(target_h / float(h0), target_w / float(w0))
    new_w = max(1, round(w0 * ratio))
    new_h = max(1, round(h0 * ratio))
    if (new_w, new_h) != (w0, h0):
        interp = cv2.INTER_AREA if ratio < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=interp)
    else:
        resized = img_rgb

    pad_h = target_h - new_h
    pad_w = target_w - new_w
    top = round(pad_h // 2 - 0.1)
    left = round(pad_w // 2 - 0.1)
    bottom = pad_h - top
    right = pad_w - left
    canvas = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(pad_val, pad_val, pad_val)
    )

    sx = new_w / float(w0)
    sy = new_h / float(h0)
    out_boxes = bboxes.astype(np.float32).copy()
    if out_boxes.shape[0] > 0:
        out_boxes[:, [0, 2]] = np.clip(
            out_boxes[:, [0, 2]] * sx + float(left), 0.0, float(target_w)
        )
        out_boxes[:, [1, 3]] = np.clip(out_boxes[:, [1, 3]] * sy + float(top), 0.0, float(target_h))

    out_polys: list[np.ndarray | None] | None = None
    if polygons is not None:
        out_polys = []
        for p in polygons:
            if p is not None and p.size >= 6:
                pc = p.astype(np.float32).copy()
                pc[0::2] = pc[0::2] * sx + float(left)
                pc[1::2] = pc[1::2] * sy + float(top)
                out_polys.append(pc)
            else:
                out_polys.append(None)
    return canvas, out_boxes, out_polys


def random_load_text(
    bboxes: np.ndarray,
    labels: np.ndarray,
    class_texts: Sequence[Sequence[str]],
    rng: np.random.Generator,
    *,
    num_neg_samples: tuple[int, int] = (80, 80),
    max_num_samples: int = 80,
    padding_value: str = "",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Sample positive + negative categories and random synonyms matching ``RandomLoadText``."""
    num_classes = len(class_texts)
    pos_set = sorted({int(x) for x in labels.tolist() if 0 <= int(x) < num_classes})
    if len(pos_set) > max_num_samples:
        chosen = rng.choice(len(pos_set), size=max_num_samples, replace=False)
        pos_set = [pos_set[int(i)] for i in chosen]
    pos_lookup = set(pos_set)

    cap = min(num_classes, max_num_samples) - len(pos_set)
    n_neg_req = int(rng.integers(num_neg_samples[0], num_neg_samples[1] + 1))
    n_neg = max(0, min(cap, n_neg_req))
    neg_cands = [i for i in range(num_classes) if i not in pos_lookup]
    if n_neg > 0 and neg_cands:
        neg_idx = rng.choice(len(neg_cands), size=min(n_neg, len(neg_cands)), replace=False)
        neg_list = [neg_cands[int(i)] for i in neg_idx]
    else:
        neg_list = []

    sampled = list(pos_set) + neg_list
    rng.shuffle(sampled)
    label2id = {lbl: idx for idx, lbl in enumerate(sampled)}

    keep_mask = np.array([int(lbl) in label2id for lbl in labels.tolist()], dtype=bool)
    kept_boxes = bboxes[keep_mask] if bboxes.shape[0] > 0 else bboxes
    remapped_labels = np.array(
        [label2id[int(lbl)] for lbl in labels[keep_mask].tolist()], dtype=np.int32
    )

    texts: list[str] = []
    for lbl in sampled:
        syns = class_texts[lbl]
        choice = syns[int(rng.integers(0, len(syns)))] if len(syns) > 0 else ""
        texts.append(choice)
    while len(texts) < max_num_samples:
        texts.append(padding_value)
    return kept_boxes, remapped_labels, texts


# --------------------------------------------------------------------------- #
#  Grain RandomAccessDataSources & Iterators                                  #
# --------------------------------------------------------------------------- #
class COCOGrainSource:
    """COCO-format detection source supporting Open-Vocabulary, Mask-Refine, Closed-Set, and Uni."""

    def __init__(
        self,
        ann_file: str | Path,
        img_dir: str | Path,
        *,
        class_texts: Sequence[Sequence[str]] | None = None,
        img_scale: tuple[int, int] = (640, 640),
        max_gt: int = 100,
        max_num_samples: int = 80,
        max_text_len: int = 32,
        use_mask_refine: bool = False,
        class_agnostic: bool = False,
        close_mosaic: bool = False,
        mixup_prob: float = 0.15,
        affine_scale: float = 0.5,
        min_size: float = 32.0,
        as_uint8: bool = False,
        seed: int = 42,
    ):
        self.img_dir = Path(img_dir)
        self.class_texts = class_texts
        self.img_scale = img_scale
        self.max_gt = max_gt
        self.max_num_samples = max_num_samples
        self.max_text_len = max_text_len
        self.use_mask_refine = use_mask_refine
        self.class_agnostic = class_agnostic
        self.close_mosaic = close_mosaic
        self.mixup_prob = mixup_prob
        self.affine_scale = affine_scale
        self.as_uint8 = as_uint8
        self.base_seed = seed

        with open(ann_file, encoding="utf-8") as fp:
            coco = json.load(fp)
        cats = sorted(coco.get("categories", []), key=lambda c: int(c["id"]))
        cat_id_to_contig = {int(c["id"]): idx for idx, c in enumerate(cats)}

        anns_by_img: dict[int, list[dict[str, Any]]] = {}
        for ann in coco.get("annotations", []):
            if ann.get("iscrowd", 0):
                continue
            anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

        self.records: list[dict[str, Any]] = []
        for im in coco.get("images", []):
            w, h = int(im.get("width", 0)), int(im.get("height", 0))
            if min(w, h) < min_size:
                continue
            im_id = int(im["id"])
            self.records.append(
                {
                    "image_id": im_id,
                    "file_name": im["file_name"],
                    "width": w,
                    "height": h,
                    "anns": anns_by_img.get(im_id, []),
                }
            )
        self._cat_map = cat_id_to_contig

    def __len__(self) -> int:
        return len(self.records)

    def _load_raw(self, index: int) -> dict[str, Any]:
        rec = self.records[index % len(self.records)]
        img_path = self.img_dir / rec["file_name"]
        with Image.open(img_path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]

        boxes_list: list[list[float]] = []
        labels_list: list[int] = []
        polys_list: list[np.ndarray | None] = []

        for ann in rec["anns"]:
            cat_id = int(ann["category_id"])
            if not self.class_agnostic and cat_id not in self._cat_map:
                continue
            lbl = 0 if self.class_agnostic else self._cat_map[cat_id]
            bx, by, bw, bh = (float(v) for v in ann["bbox"])
            if bw <= 1.0 or bh <= 1.0:
                continue
            poly: np.ndarray | None = None
            if self.use_mask_refine and "segmentation" in ann:
                poly = parse_instance_polygon(ann["segmentation"], h, w)
                if poly is None:
                    continue
                pts = poly.reshape(-1, 2)
                x1, y1 = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
                x2, y2 = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
            else:
                x1, y1, x2, y2 = bx, by, bx + bw, by + bh
            boxes_list.append([x1, y1, x2, y2])
            labels_list.append(lbl)
            if self.use_mask_refine:
                polys_list.append(poly)

        bboxes = (
            np.asarray(boxes_list, dtype=np.float32)
            if boxes_list
            else np.zeros((0, 4), dtype=np.float32)
        )
        labels = (
            np.asarray(labels_list, dtype=np.int32)
            if labels_list
            else np.zeros((0,), dtype=np.int32)
        )
        return {
            "img": rgb,
            "bboxes": bboxes,
            "labels": labels,
            "polygons": polys_list if self.use_mask_refine else None,
        }

    def _mosaic_and_affine(self, index: int, rng: np.random.Generator) -> dict[str, Any]:
        extra = [int(rng.integers(0, len(self.records))) for _ in range(3)]
        four = [self._load_raw(index), *(self._load_raw(i) for i in extra)]
        mos = apply_mosaic_4(four, self.img_scale, rng)
        border = (-self.img_scale[0] // 2, -self.img_scale[1] // 2)
        img, boxes, labels, _ = apply_wedetect_random_affine(
            mos["img"],
            mos["bboxes"],
            mos["labels"],
            mos["polygons"],
            rng,
            border=border,
            scaling_ratio_range=(1.0 - self.affine_scale, 1.0 + self.affine_scale),
            use_mask_refine=self.use_mask_refine,
        )
        return {"img": img, "bboxes": boxes, "labels": labels, "polygons": None}

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(self.base_seed + index * 1000003)
        return self.sample_with_rng(index, rng)

    def sample_with_rng(self, index: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        if not self.close_mosaic and len(self.records) >= 4:
            cur = self._mosaic_and_affine(index, rng)
            if self.mixup_prob > 0.0 and float(rng.random()) < self.mixup_prob:
                other_idx = int(rng.integers(0, len(self.records)))
                other = self._mosaic_and_affine(other_idx, rng)
                cur = apply_mixup(cur, other, rng)
            img, boxes, labels = cur["img"], cur["bboxes"], cur["labels"]
        else:
            raw = self._load_raw(index)
            img_lb, boxes_lb, polys_lb = apply_letterbox_train(
                raw["img"], raw["bboxes"], raw["polygons"], self.img_scale
            )
            img, boxes, labels, _ = apply_wedetect_random_affine(
                img_lb,
                boxes_lb,
                raw["labels"],
                polys_lb,
                rng,
                border=(0, 0),
                scaling_ratio_range=(1.0 - self.affine_scale, 1.0 + self.affine_scale),
                use_mask_refine=self.use_mask_refine,
            )

        img = apply_hsv_aug(img, rng)
        img, boxes = apply_random_flip(img, boxes, rng, prob=0.5)

        out: dict[str, np.ndarray] = {
            "images": (
                np.ascontiguousarray(img, dtype=np.uint8)
                if self.as_uint8
                else (img.astype(np.float32) / 255.0)
            ),
        }

        if self.class_texts is not None and not self.class_agnostic:
            boxes, labels, texts = random_load_text(
                boxes,
                labels,
                self.class_texts,
                rng,
                num_neg_samples=(self.max_num_samples, self.max_num_samples),
                max_num_samples=self.max_num_samples,
            )
            tok_ids, tok_mask = tokenize_xlmr_prompts(texts, max_len=self.max_text_len)
            out["text_input_ids"] = tok_ids
            out["text_attention_mask"] = tok_mask

        gt_bboxes = np.zeros((self.max_gt, 4), dtype=np.float32)
        gt_labels = np.zeros((self.max_gt,), dtype=np.int32)
        gt_valid = np.zeros((self.max_gt,), dtype=bool)
        n_keep = min(int(boxes.shape[0]), self.max_gt)
        if n_keep > 0:
            gt_bboxes[:n_keep] = boxes[:n_keep]
            gt_labels[:n_keep] = labels[:n_keep]
            gt_valid[:n_keep] = True

        out["gt_bboxes"] = gt_bboxes
        out["gt_labels"] = gt_labels
        out["gt_valid_mask"] = gt_valid
        return out


class _SampleWithRngMap:
    """Picklable top-level mapper so Grain multiprocessing workers can run ``sample_with_rng``."""

    def __init__(self, source: "COCOGrainSource | RefSFTGrainSource") -> None:
        self.source = source

    def __call__(self, idx: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        return self.source.sample_with_rng(int(idx), rng)


def _finalize_grain_iterator(
    ds: grain.MapDataset,
    *,
    batch_size: int,
    num_workers: int,
    num_threads: int,
    prefetch_buffer_size: int | None,
    worker_buffer_size: int,
) -> grain.DatasetIterator:
    """Attach bounded prefetching / worker processes BEFORE batching to avoid host RAM bloat."""
    if num_workers > 0:
        iter_ds = ds.to_iter_dataset(
            grain.ReadOptions(
                num_threads=max(num_threads, 1),
                prefetch_buffer_size=max(prefetch_buffer_size or 2, 1),
            )
        ).mp_prefetch(
            grain.MultiprocessingOptions(
                num_workers=num_workers,
                per_worker_buffer_size=max(worker_buffer_size, 1),
            )
        )
        return iter(iter_ds.batch(batch_size=batch_size, drop_remainder=True))
    if num_threads > 0 or prefetch_buffer_size is not None:
        # Prefetch per-image records BEFORE batching so Grain's default 500-element buffer
        # never retains 500 stacked float32 batches in host RAM.
        buf = prefetch_buffer_size if prefetch_buffer_size is not None else max(batch_size, 8)
        iter_ds = ds.to_iter_dataset(
            grain.ReadOptions(num_threads=max(num_threads, 1), prefetch_buffer_size=max(buf, 1))
        )
        return iter(iter_ds.batch(batch_size=batch_size, drop_remainder=True))
    return iter(ds.to_iter_dataset().batch(batch_size=batch_size, drop_remainder=True))


def build_wedetect_grain_iterator(
    source: Sequence[dict[str, np.ndarray]] | COCOGrainSource,
    *,
    batch_size: int,
    seed: int = 42,
    num_epochs: int | None = None,
    shuffle: bool = True,
    num_workers: int = 0,
    num_threads: int = 0,
    prefetch_buffer_size: int | None = None,
    worker_buffer_size: int = 2,
) -> grain.DatasetIterator:
    """Build a deterministic, checkpointable ``grain.DatasetIterator`` for WeDetect training."""
    if isinstance(source, COCOGrainSource):
        ds: grain.MapDataset = grain.MapDataset.range(len(source))  # type: ignore[assignment]
        if shuffle:
            ds = ds.shuffle(seed=seed)
        ds = ds.repeat(num_epochs=num_epochs)
        ds = ds.random_map(_SampleWithRngMap(source), seed=seed)
    else:
        ds = grain.MapDataset.source(source)  # type: ignore[arg-type,assignment]
        if shuffle:
            ds = ds.shuffle(seed=seed)
        ds = ds.repeat(num_epochs=num_epochs)
    return _finalize_grain_iterator(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        num_threads=num_threads,
        prefetch_buffer_size=prefetch_buffer_size,
        worker_buffer_size=worker_buffer_size,
    )


class RefSFTGrainSource:
    """Grain data source for ``WeDetect-Ref`` Stage 1, Stage 2, and Stage 3 SFT JSON datasets."""

    def __init__(
        self,
        data_json: str | Path,
        data_folder: str | Path = "",
        *,
        stage: Literal[1, 2, 3] = 3,
        proposals_json: str | Path | None = None,
        resized_hw: tuple[int, int] = (640, 640),
        pad_proposals_to: int = 100,
        pad_seq_to: int = 1024,
        seed: int = 42,
    ):
        self.data_folder = Path(data_folder)
        self.stage = stage
        self.resized_hw = resized_hw
        self.pad_proposals_to = pad_proposals_to
        self.pad_seq_to = pad_seq_to
        self.base_seed = seed

        with open(data_json, encoding="utf-8") as fp:
            self.items: list[dict[str, Any]] = json.load(fp)

        self.proposals_map: dict[str, list[list[float]]] = {}
        if proposals_json is not None and Path(proposals_json).is_file():
            with open(proposals_json, encoding="utf-8") as fp:
                self.proposals_map = json.load(fp)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(self.base_seed + index * 1000003)
        return self.sample_with_rng(index, rng)

    def sample_with_rng(self, index: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        src = self.items[index % len(self.items)]
        rel_img = str(src["image"])
        img_path = Path(rel_img) if Path(rel_img).is_file() else (self.data_folder / rel_img)

        if self.stage == 3:
            raw_props = np.asarray(
                self.proposals_map.get(rel_img, src.get("proposals", [])), dtype=np.float32
            ).reshape(-1, 4)
            gt_boxes = np.asarray(src.get("bounding_boxes", []), dtype=np.float32).reshape(-1, 4)
            merged_props, soft_targets = build_stage3_proposals_and_targets(
                raw_props, gt_boxes, rng=rng, max_proposals=self.pad_proposals_to
            )
            prep = prepare_ref_inputs(
                image=img_path,
                proposals_xyxy=merged_props,
                query=str(src.get("class_name", src.get("query", "object"))),
                caption=src.get("caption"),
                mode="referring",
                resized_hw=self.resized_hw,
                pad_proposals_to=self.pad_proposals_to,
                pad_seq_to=self.pad_seq_to,
            )
            padded_targets = np.zeros((self.pad_proposals_to,), dtype=np.float32)
            n_t = min(int(soft_targets.shape[0]), self.pad_proposals_to)
            if n_t > 0:
                padded_targets[:n_t] = soft_targets[:n_t]
            return {
                "input_ids": prep["input_ids"][0],
                "attention_mask": prep["attention_mask"][0],
                "pixel_values": prep["pixel_values"],
                "interp_indices": prep["interp_indices"],
                "interp_weights": prep["interp_weights"],
                "vision_pos_ids": prep["vision_pos_ids"],
                "text_pos_ids": prep["text_pos_ids"][:, 0, :],
                "bboxes": prep["bboxes"],
                "proposal_valid_mask": prep["proposal_valid_mask"],
                "target_scores": padded_targets,
                "ori_wh": prep["ori_wh"],
                "image_token_indices": prep["image_token_indices"],
                "object_token_indices": prep["object_token_indices"],
            }

        # Stage 1 / Stage 2 generative region VLM SFT
        convs = src.get("conversations", [])
        user_msg = ""
        asst_msg = ""
        for c in convs:
            if c.get("from") in ("human", "user") and not user_msg:
                user_msg = str(c.get("value", ""))
            elif c.get("from") in ("gpt", "assistant") and not asst_msg:
                asst_msg = str(c.get("value", ""))
        bboxes = np.asarray(src.get("bounding_boxes", []), dtype=np.float32).reshape(-1, 4)
        n_obj = user_msg.count("<object>")
        if n_obj > self.pad_proposals_to:
            raise ValueError(
                f"Stage {self.stage} sample has {n_obj} <object> tokens exceeding pad_proposals_to={self.pad_proposals_to}"
            )
        if bboxes.shape[0] > self.pad_proposals_to:
            bboxes = bboxes[: self.pad_proposals_to]
        prep = prepare_ref_inputs(
            image=img_path,
            proposals_xyxy=bboxes,
            query=user_msg,
            assistant_response=asst_msg,
            mode="generative",
            resized_hw=self.resized_hw,
            pad_proposals_to=self.pad_proposals_to,
            pad_seq_to=self.pad_seq_to,
        )
        return {
            "input_ids": prep["input_ids"][0],
            "attention_mask": prep["attention_mask"][0],
            "pixel_values": prep["pixel_values"],
            "interp_indices": prep["interp_indices"],
            "interp_weights": prep["interp_weights"],
            "vision_pos_ids": prep["vision_pos_ids"],
            "text_pos_ids": prep["text_pos_ids"][:, 0, :],
            "bboxes": prep["bboxes"],
            "ori_wh": prep["ori_wh"],
            "image_token_indices": prep["image_token_indices"],
            "object_token_indices": prep["object_token_indices"],
        }


def build_ref_grain_iterator(
    source: Sequence[dict[str, np.ndarray]] | RefSFTGrainSource,
    *,
    batch_size: int,
    seed: int = 42,
    num_epochs: int | None = None,
    shuffle: bool = True,
    num_workers: int = 0,
    num_threads: int = 0,
    prefetch_buffer_size: int | None = None,
    worker_buffer_size: int = 2,
) -> grain.DatasetIterator:
    """Build a deterministic, checkpointable ``grain.DatasetIterator`` for WeDetect-Ref SFT."""
    if isinstance(source, RefSFTGrainSource):
        ds: grain.MapDataset = grain.MapDataset.range(len(source))  # type: ignore[assignment]
        if shuffle:
            ds = ds.shuffle(seed=seed)
        ds = ds.repeat(num_epochs=num_epochs)
        ds = ds.random_map(_SampleWithRngMap(source), seed=seed)
    else:
        ds = grain.MapDataset.source(source)  # type: ignore[arg-type,assignment]
        if shuffle:
            ds = ds.shuffle(seed=seed)
        ds = ds.repeat(num_epochs=num_epochs)
    return _finalize_grain_iterator(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        num_threads=num_threads,
        prefetch_buffer_size=prefetch_buffer_size,
        worker_buffer_size=worker_buffer_size,
    )
