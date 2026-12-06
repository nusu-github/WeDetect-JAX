"""Deterministic PIL/NumPy detection and referring transforms for Grain pipelines.

All stochastic operations strictly consume an explicit ``np.random.Generator`` supplied by Grain
(never global ``np.random`` or stdlib ``random``). All spatial transforms keep images and ``xyxy``
bounding boxes geometrically aligned and output static-shape padded arrays ready for ``@jax.jit``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import grain
import numpy as np
from PIL import Image

from wedetect_jax.losses._metrics import pairwise_iou_numpy

if TYPE_CHECKING:
    from collections.abc import Sequence

# Upstream WeDetect letterbox canvas fill value (gray 114, RGB / 255.0 with no ImageNet norm).
WEDETECT_PAD_VALUE: tuple[int, int, int] = (114, 114, 114)


def _clip_and_filter_boxes(
    boxes: np.ndarray,
    width: float,
    height: float,
    *,
    min_edge: float = 1.0,
    min_area: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Clip ``xyxy`` boxes to ``[0, width] x [0, height]`` and return valid boolean mask."""
    if boxes.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.bool_)
    clipped = boxes.astype(np.float32, copy=True)
    clipped[:, 0::2] = np.clip(clipped[:, 0::2], 0.0, float(width))
    clipped[:, 1::2] = np.clip(clipped[:, 1::2], 0.0, float(height))
    bw = clipped[:, 2] - clipped[:, 0]
    bh = clipped[:, 3] - clipped[:, 1]
    keep = (bw >= min_edge) & (bh >= min_edge) & ((bw * bh) >= min_area)
    return clipped[keep], keep


def _pad_boxes_and_labels(
    boxes: np.ndarray,
    labels: np.ndarray,
    max_num_boxes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pad variable-length boxes and labels to fixed ``max_num_boxes`` with a boolean mask."""
    padded_boxes = np.zeros((max_num_boxes, 4), dtype=np.float32)
    padded_labels = np.zeros((max_num_boxes,), dtype=np.int32)
    mask = np.zeros((max_num_boxes,), dtype=np.bool_)

    count = min(int(boxes.shape[0]), max_num_boxes)
    if count > 0:
        padded_boxes[:count] = boxes[:count]
        padded_labels[:count] = labels[:count]
        mask[:count] = True
    return padded_boxes, padded_labels, mask


@dataclass(frozen=True, slots=True)
class LetterboxConfig:
    """Configuration for WeDetect aspect-ratio-preserving letterbox preprocessing.

    Attributes:
        image_size: Target ``(height, width)`` (e.g. ``(640, 640)`` or ``(1280, 1280)``).
        pad_value: Constant RGB fill value (upstream default ``(114, 114, 114)``).
        allow_scale_up: Whether to allow upscaling images smaller than ``image_size``.
        max_num_boxes: Static box capacity for padded ``gt_bboxes`` / ``gt_labels`` / ``gt_mask``.
        normalize: When ``True``, scales output image to ``float32`` in ``[0.0, 1.0]`` via
            ``RGB / 255.0`` (no ImageNet mean/std subtraction).
    """

    image_size: tuple[int, int] = (640, 640)
    pad_value: tuple[int, int, int] = WEDETECT_PAD_VALUE
    allow_scale_up: bool = True
    max_num_boxes: int = 100
    normalize: bool = True

    def __post_init__(self) -> None:
        if self.image_size[0] <= 0 or self.image_size[1] <= 0:
            msg = f"image_size must be positive (H, W), got {self.image_size}."
            raise ValueError(msg)
        if self.max_num_boxes <= 0:
            msg = f"max_num_boxes must be positive, got {self.max_num_boxes}."
            raise ValueError(msg)


def letterbox_image_and_boxes(
    image: np.ndarray,
    boxes: np.ndarray | None = None,
    *,
    image_size: tuple[int, int] = (640, 640),
    pad_value: tuple[int, int, int] = WEDETECT_PAD_VALUE,
    allow_scale_up: bool = True,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray, float, tuple[int, int]]:
    """Letterbox an RGB image to ``image_size`` and transform ``xyxy`` boxes identically.

    Matches upstream ``deploy/test_coco_pytorch.py`` and ``generate_proposal.py``:
    bilinear aspect-preserving resize, centered paste onto ``(114, 114, 114)`` canvas, and
    ``RGB / 255.0`` normalization.

    Args:
        image: Input ``uint8`` RGB image of shape ``(H_in, W_in, 3)``.
        boxes: Optional ``xyxy`` boxes of shape ``(M, 4)``.
        image_size: Target ``(H_out, W_out)``.
        pad_value: RGB pad tuple (default ``(114, 114, 114)``).
        allow_scale_up: Allow scaling ratio ``> 1.0`` when input is smaller than target.
        normalize: Return ``float32`` divided by ``255.0`` when ``True``, else ``uint8``.

    Returns:
        Tuple ``(letterboxed_image, transformed_boxes, ratio, (pad_left, pad_top))``.
    """
    if image.ndim != 3 or image.shape[-1] != 3:
        msg = f"Expected RGB image of shape (H, W, 3), got {image.shape}."
        raise ValueError(msg)

    orig_h, orig_w = int(image.shape[0]), int(image.shape[1])
    target_h, target_w = image_size

    ratio = min(target_w / float(orig_w), target_h / float(orig_h))
    if not allow_scale_up:
        ratio = min(ratio, 1.0)

    new_w = max(1, round(orig_w * ratio))
    new_h = max(1, round(orig_h * ratio))

    pil_img = Image.fromarray(np.ascontiguousarray(image, dtype=np.uint8), mode="RGB")
    if (new_w, new_h) != (orig_w, orig_h):
        pil_img = pil_img.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)

    pad_left = (target_w - new_w) // 2
    pad_top = (target_h - new_h) // 2

    canvas = Image.new("RGB", (target_w, target_h), color=pad_value)
    canvas.paste(pil_img, (pad_left, pad_top))
    out_u8 = np.asarray(canvas, dtype=np.uint8)
    out_img = out_u8.astype(np.float32) / 255.0 if normalize else out_u8

    if boxes is None or boxes.shape[0] == 0:
        out_boxes = np.zeros((0, 4), dtype=np.float32)
    else:
        out_boxes = boxes.astype(np.float32, copy=True)
        out_boxes[:, 0::2] = out_boxes[:, 0::2] * ratio + float(pad_left)
        out_boxes[:, 1::2] = out_boxes[:, 1::2] * ratio + float(pad_top)
        out_boxes[:, 0::2] = np.clip(out_boxes[:, 0::2], 0.0, float(target_w))
        out_boxes[:, 1::2] = np.clip(out_boxes[:, 1::2], 0.0, float(target_h))

    return out_img, out_boxes, float(ratio), (pad_left, pad_top)


class LetterboxTransform(grain.transforms.Map):
    """Grain ``Map`` applying WeDetect letterbox resize, ``RGB / 255.0``, and static box padding."""

    def __init__(self, config: LetterboxConfig = LetterboxConfig()) -> None:
        self._config = config

    @property
    def config(self) -> LetterboxConfig:
        """Frozen letterbox configuration."""
        return self._config

    def map(self, element: dict[str, Any]) -> dict[str, np.ndarray]:  # type: ignore[override,bad-override]
        image = element["image"]
        orig_h, orig_w = int(image.shape[0]), int(image.shape[1])
        gt_bboxes = np.asarray(
            element.get("gt_bboxes", np.zeros((0, 4), dtype=np.float32)), dtype=np.float32
        ).reshape(-1, 4)
        gt_labels = np.asarray(
            element.get("gt_labels", np.zeros((gt_bboxes.shape[0],), dtype=np.int32)),
            dtype=np.int32,
        ).reshape(-1)

        out_img, out_boxes, ratio, (pad_left, pad_top) = letterbox_image_and_boxes(
            image,
            gt_bboxes,
            image_size=self._config.image_size,
            pad_value=self._config.pad_value,
            allow_scale_up=self._config.allow_scale_up,
            normalize=self._config.normalize,
        )
        valid_boxes, keep = _clip_and_filter_boxes(
            out_boxes,
            width=float(self._config.image_size[1]),
            height=float(self._config.image_size[0]),
        )
        valid_labels = gt_labels[keep] if gt_labels.shape[0] == keep.shape[0] else gt_labels
        padded_boxes, padded_labels, gt_mask = _pad_boxes_and_labels(
            valid_boxes, valid_labels, self._config.max_num_boxes
        )
        return {
            "image": out_img,
            "gt_bboxes": padded_boxes,
            "gt_labels": padded_labels,
            "gt_mask": gt_mask,
            "orig_size": np.array([orig_h, orig_w], dtype=np.int32),
            "ratio": np.array(ratio, dtype=np.float32),
            "pad": np.array([float(pad_left), float(pad_top)], dtype=np.float32),
        }

    def __repr__(self) -> str:
        return f"LetterboxTransform(config={self._config!r})"


def random_horizontal_flip(
    image: np.ndarray,
    boxes: np.ndarray,
    rng: np.random.Generator,
    *,
    prob: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Deterministically flip image and ``xyxy`` boxes horizontally with probability ``prob``."""
    if float(rng.random()) >= prob:
        return image, boxes, False
    width = float(image.shape[1])
    flipped_img = np.ascontiguousarray(image[:, ::-1, :])
    if boxes.shape[0] == 0:
        return flipped_img, boxes.astype(np.float32, copy=True), True
    flipped_boxes = boxes.astype(np.float32, copy=True)
    old_x1 = flipped_boxes[:, 0].copy()
    old_x2 = flipped_boxes[:, 2].copy()
    flipped_boxes[:, 0] = width - old_x2
    flipped_boxes[:, 2] = width - old_x1
    return flipped_img, flipped_boxes, True


class RandomHorizontalFlip(grain.transforms.RandomMap):
    """Grain ``RandomMap`` horizontally flipping image and bounding boxes with ``rng``."""

    def __init__(self, prob: float = 0.5) -> None:
        if not 0.0 <= prob <= 1.0:
            msg = f"prob must be in [0, 1], got {prob}."
            raise ValueError(msg)
        self._prob = prob

    def random_map(  # type: ignore[override,bad-override]
        self,
        element: dict[str, Any],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        out = dict(element)
        img, boxes, _ = random_horizontal_flip(
            element["image"],
            np.asarray(element["gt_bboxes"], dtype=np.float32).reshape(-1, 4),
            rng,
            prob=self._prob,
        )
        out["image"] = img
        out["gt_bboxes"] = boxes
        return out


def _rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Vectorized pure-NumPy RGB ``[0, 1]`` -> HSV ``[0, 1]`` conversion."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    nz = delta > 1e-7
    r_max = nz & (cmax == r)
    g_max = nz & (cmax == g) & (~r_max)
    b_max = nz & (~r_max) & (~g_max)

    h[r_max] = (((g[r_max] - b[r_max]) / delta[r_max]) % 6.0) / 6.0
    h[g_max] = (((b[g_max] - r[g_max]) / delta[g_max]) + 2.0) / 6.0
    h[b_max] = (((r[b_max] - g[b_max]) / delta[b_max]) + 4.0) / 6.0

    s = np.where(cmax > 1e-7, delta / np.maximum(cmax, 1e-7), 0.0)
    return np.stack([h, s, cmax], axis=-1)


def _hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    """Vectorized pure-NumPy HSV ``[0, 1]`` -> RGB ``[0, 1]`` conversion."""
    h = (hsv[..., 0] % 1.0) * 6.0
    s = np.clip(hsv[..., 1], 0.0, 1.0)
    v = np.clip(hsv[..., 2], 0.0, 1.0)

    sector = np.floor(h).astype(np.int32) % 6
    frac = h - np.floor(h)
    p = v * (1.0 - s)
    q = v * (1.0 - s * frac)
    t = v * (1.0 - s * (1.0 - frac))

    r = np.select(
        [sector == 0, sector == 1, sector == 2, sector == 3, sector == 4], [v, q, p, p, t], v
    )
    g = np.select(
        [sector == 0, sector == 1, sector == 2, sector == 3, sector == 4], [t, v, v, q, p], p
    )
    b = np.select(
        [sector == 0, sector == 1, sector == 2, sector == 3, sector == 4], [p, p, t, v, v], q
    )
    return np.stack([r, g, b], axis=-1)


def random_hsv_aug(
    image: np.ndarray,
    rng: np.random.Generator,
    *,
    hue_delta: float = 0.015,
    saturation_delta: float = 0.7,
    value_delta: float = 0.4,
) -> np.ndarray:
    """Apply deterministic YOLOv5/WeDetect random HSV color jitter in pure NumPy."""
    if hue_delta == 0.0 and saturation_delta == 0.0 and value_delta == 0.0:
        return image
    gains = rng.uniform(-1.0, 1.0, size=(3,)) * np.array(
        [hue_delta, saturation_delta, value_delta], dtype=np.float64
    )
    rgb = image.astype(np.float32) / 255.0
    hsv = _rgb_to_hsv(rgb)
    hsv[..., 0] = (hsv[..., 0] + float(gains[0])) % 1.0
    hsv[..., 1] = np.clip(hsv[..., 1] * (1.0 + float(gains[1])), 0.0, 1.0)
    hsv[..., 2] = np.clip(hsv[..., 2] * (1.0 + float(gains[2])), 0.0, 1.0)
    out_rgb = np.clip(_hsv_to_rgb(hsv) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    return out_rgb


class RandomHSVAug(grain.transforms.RandomMap):
    """Grain ``RandomMap`` applying YOLOv5/WeDetect HSV jitter using Grain's ``rng``."""

    def __init__(
        self,
        *,
        hue_delta: float = 0.015,
        saturation_delta: float = 0.7,
        value_delta: float = 0.4,
    ) -> None:
        self._hue_delta = hue_delta
        self._saturation_delta = saturation_delta
        self._value_delta = value_delta

    def random_map(  # type: ignore[override,bad-override]
        self,
        element: dict[str, Any],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        out = dict(element)
        out["image"] = random_hsv_aug(
            element["image"],
            rng,
            hue_delta=self._hue_delta,
            saturation_delta=self._saturation_delta,
            value_delta=self._value_delta,
        )
        return out


def random_affine_transform(
    image: np.ndarray,
    boxes: np.ndarray,
    labels: np.ndarray,
    rng: np.random.Generator,
    *,
    scale_range: tuple[float, float] = (0.5, 1.5),
    translate_ratio: float = 0.1,
    pad_value: tuple[int, int, int] = WEDETECT_PAD_VALUE,
    min_box_area: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply scale + translation affine augmentation matching upstream ``WeDetectRandomAffine``.

    Uses ``PIL.Image.transform(..., Image.Transform.AFFINE)`` with constant gray fill ``(114, 114,
    114)`` and updates ``xyxy`` bounding boxes analytically, filtering out boxes clipped away.

    Returns:
        Tuple ``(warped_image, valid_boxes, valid_labels, keep_mask)``.
    """
    height, width = int(image.shape[0]), int(image.shape[1])
    scale = float(rng.uniform(scale_range[0], scale_range[1]))
    tx = float(rng.uniform(-translate_ratio, translate_ratio)) * width
    ty = float(rng.uniform(-translate_ratio, translate_ratio)) * height

    cx = width * 0.5
    cy = height * 0.5
    # Forward mapping: x' = scale * (x - cx) + cx + tx = scale * x + bx
    bx = (1.0 - scale) * cx + tx
    by = (1.0 - scale) * cy + ty

    # PIL.Image.transform takes the INVERSE mapping: x = (x' - bx) / scale
    inv_scale = 1.0 / scale
    coeffs = (inv_scale, 0.0, -bx * inv_scale, 0.0, inv_scale, -by * inv_scale)

    pil_img = Image.fromarray(np.ascontiguousarray(image, dtype=np.uint8), mode="RGB")
    warped = pil_img.transform(
        (width, height),
        Image.Transform.AFFINE,
        coeffs,
        resample=Image.Resampling.BILINEAR,
        fillcolor=pad_value,
    )
    warped_arr = np.asarray(warped, dtype=np.uint8)

    if boxes.shape[0] == 0:
        empty_mask = np.zeros((0,), dtype=np.bool_)
        return warped_arr, np.zeros((0, 4), dtype=np.float32), labels[:0], empty_mask

    transformed = boxes.astype(np.float32, copy=True)
    transformed[:, 0::2] = transformed[:, 0::2] * scale + bx
    transformed[:, 1::2] = transformed[:, 1::2] * scale + by

    valid_boxes, keep = _clip_and_filter_boxes(
        transformed,
        width=float(width),
        height=float(height),
        min_edge=1.0,
        min_area=min_box_area,
    )
    valid_labels = labels[keep]
    return warped_arr, valid_boxes, valid_labels, keep


class RandomAffineTransform(grain.transforms.RandomMap):
    """Grain ``RandomMap`` applying scale+translation affine augmentation to images and boxes."""

    def __init__(
        self,
        *,
        scale_range: tuple[float, float] = (0.5, 1.5),
        translate_ratio: float = 0.1,
        pad_value: tuple[int, int, int] = WEDETECT_PAD_VALUE,
        min_box_area: float = 4.0,
    ) -> None:
        if scale_range[0] <= 0.0 or scale_range[1] < scale_range[0]:
            msg = f"Invalid scale_range: {scale_range}."
            raise ValueError(msg)
        if translate_ratio < 0.0:
            msg = f"translate_ratio must be non-negative, got {translate_ratio}."
            raise ValueError(msg)
        self._scale_range = scale_range
        self._translate_ratio = translate_ratio
        self._pad_value = pad_value
        self._min_box_area = min_box_area

    def random_map(  # type: ignore[override,bad-override]
        self,
        element: dict[str, Any],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        out = dict(element)
        boxes = np.asarray(element["gt_bboxes"], dtype=np.float32).reshape(-1, 4)
        labels = np.asarray(element["gt_labels"], dtype=np.int32).reshape(-1)
        img, new_boxes, new_labels, keep = random_affine_transform(
            element["image"],
            boxes,
            labels,
            rng,
            scale_range=self._scale_range,
            translate_ratio=self._translate_ratio,
            pad_value=self._pad_value,
            min_box_area=self._min_box_area,
        )
        out["image"] = img
        out["gt_bboxes"] = new_boxes
        out["gt_labels"] = new_labels
        if "candidate_labels" in element:
            cands = element["candidate_labels"]
            out["candidate_labels"] = [c for c, k in zip(cands, keep.tolist(), strict=False) if k]
        return out


def sample_multi_granularity_labels(
    gt_labels: np.ndarray,
    candidate_labels: Sequence[Sequence[int]] | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample one concrete label ID per object from its multi-granularity candidate list."""
    labels = np.asarray(gt_labels, dtype=np.int32).copy()
    if candidate_labels is None:
        return labels
    for idx, cands in enumerate(candidate_labels):
        if idx >= labels.shape[0]:
            break
        if len(cands) > 0:
            choice = int(rng.integers(0, len(cands)))
            labels[idx] = cands[choice]
    return labels


class MultiGranularityLabelSampler(grain.transforms.RandomMap):
    """Grain ``RandomMap`` sampling per-object labels from multi-granularity candidate lists."""

    def random_map(  # type: ignore[override,bad-override]
        self,
        element: dict[str, Any],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        out = dict(element)
        out["gt_labels"] = sample_multi_granularity_labels(
            element["gt_labels"],
            element.get("candidate_labels"),
            rng,
        )
        return out


def mosaic_transform(
    records: Sequence[dict[str, Any]],
    output_size: tuple[int, int],
    rng: np.random.Generator,
    *,
    pad_value: tuple[int, int, int] = WEDETECT_PAD_VALUE,
    center_ratio_range: tuple[float, float] = (0.5, 1.5),
) -> dict[str, Any]:
    """Compose 4 detection records into a single YOLO-style mosaic image and merged GT boxes.

    Args:
        records: Sequence of exactly 4 detection records (each with ``"image"``, ``"gt_bboxes"``,
            ``"gt_labels"``, and optional ``"candidate_labels"``).
        output_size: Target mosaic ``(height, width)`` (canvas is ``(height, width)``).
        rng: Explicit ``np.random.Generator`` driving mosaic center sampling.
        pad_value: Canvas fill color (default ``(114, 114, 114)``).
        center_ratio_range: Relative range ``(low, high)`` around half-size for mosaic center.

    Returns:
        Combined detection record dictionary with ``"image"``, ``"gt_bboxes"``, ``"gt_labels"``,
        and ``"candidate_labels"``.
    """
    if len(records) != 4:
        msg = f"mosaic_transform expects exactly 4 records, got {len(records)}."
        raise ValueError(msg)

    out_h, out_w = output_size
    xc = int(rng.uniform(center_ratio_range[0], center_ratio_range[1]) * out_w * 0.5)
    yc = int(rng.uniform(center_ratio_range[0], center_ratio_range[1]) * out_h * 0.5)
    xc = int(np.clip(xc, 1, out_w - 1))
    yc = int(np.clip(yc, 1, out_h - 1))

    canvas = np.full((out_h, out_w, 3), pad_value, dtype=np.uint8)
    all_boxes: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_cands: list[list[int]] = []

    quadrants = (
        (0, 0, xc, yc),  # top-left
        (xc, 0, out_w, yc),  # top-right
        (0, yc, xc, out_h),  # bottom-left
        (xc, yc, out_w, out_h),  # bottom-right
    )

    for rec, (qx1, qy1, qx2, qy2) in zip(records, quadrants, strict=True):
        qw, qh = qx2 - qx1, qy2 - qy1
        img = np.asarray(rec["image"], dtype=np.uint8)
        boxes = np.asarray(rec["gt_bboxes"], dtype=np.float32).reshape(-1, 4)
        labels = np.asarray(rec["gt_labels"], dtype=np.int32).reshape(-1)

        resized_img, resized_boxes, _, _ = letterbox_image_and_boxes(
            img,
            boxes,
            image_size=(qh, qw),
            pad_value=pad_value,
            allow_scale_up=True,
            normalize=False,
        )
        canvas[qy1:qy2, qx1:qx2] = resized_img

        if resized_boxes.shape[0] > 0:
            shifted = resized_boxes.copy()
            shifted[:, 0::2] += float(qx1)
            shifted[:, 1::2] += float(qy1)
            valid_boxes, keep = _clip_and_filter_boxes(shifted, float(out_w), float(out_h))
            all_boxes.append(valid_boxes)
            all_labels.append(labels[keep])
            cands = rec.get("candidate_labels")
            if cands is not None:
                all_cands.extend(c for c, k in zip(cands, keep.tolist(), strict=False) if k)
            else:
                all_cands.extend([[int(lbl)] for lbl in labels[keep].tolist()])

    merged_boxes = (
        np.concatenate(all_boxes, axis=0) if all_boxes else np.zeros((0, 4), dtype=np.float32)
    )
    merged_labels = (
        np.concatenate(all_labels, axis=0) if all_labels else np.zeros((0,), dtype=np.int32)
    )
    return {
        "image": canvas,
        "gt_bboxes": merged_boxes,
        "gt_labels": merged_labels,
        "candidate_labels": all_cands,
    }


class MosaicTransform:
    """Callable helper composing 4 detection records into a YOLO mosaic sample."""

    def __init__(
        self,
        output_size: tuple[int, int] = (640, 640),
        *,
        pad_value: tuple[int, int, int] = WEDETECT_PAD_VALUE,
        center_ratio_range: tuple[float, float] = (0.5, 1.5),
    ) -> None:
        self._output_size = output_size
        self._pad_value = pad_value
        self._center_ratio_range = center_ratio_range

    def __call__(
        self,
        records: Sequence[dict[str, Any]],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        return mosaic_transform(
            records,
            self._output_size,
            rng,
            pad_value=self._pad_value,
            center_ratio_range=self._center_ratio_range,
        )


def mixup_transform(
    record_a: dict[str, Any],
    record_b: dict[str, Any],
    rng: np.random.Generator,
    *,
    beta: float = 32.0,
    pad_value: tuple[int, int, int] = WEDETECT_PAD_VALUE,
) -> dict[str, Any]:
    """Blend two detection records via YOLO-style MixUp with a ``Beta(beta, beta)`` ratio."""
    img_a = np.asarray(record_a["image"], dtype=np.uint8)
    img_b = np.asarray(record_b["image"], dtype=np.uint8)
    boxes_a = np.asarray(record_a["gt_bboxes"], dtype=np.float32).reshape(-1, 4)
    boxes_b = np.asarray(record_b["gt_bboxes"], dtype=np.float32).reshape(-1, 4)
    labels_a = np.asarray(record_a["gt_labels"], dtype=np.int32).reshape(-1)
    labels_b = np.asarray(record_b["gt_labels"], dtype=np.int32).reshape(-1)

    target_hw = (int(img_a.shape[0]), int(img_a.shape[1]))
    if img_b.shape[:2] != target_hw:
        img_b, boxes_b, _, _ = letterbox_image_and_boxes(
            img_b,
            boxes_b,
            image_size=target_hw,
            pad_value=pad_value,
            allow_scale_up=True,
            normalize=False,
        )

    lam = float(rng.beta(beta, beta))
    blended = np.clip(
        lam * img_a.astype(np.float32) + (1.0 - lam) * img_b.astype(np.float32) + 0.5,
        0.0,
        255.0,
    ).astype(np.uint8)

    merged_boxes = np.concatenate([boxes_a, boxes_b], axis=0)
    merged_labels = np.concatenate([labels_a, labels_b], axis=0)
    cands_a = record_a.get("candidate_labels", [[int(lbl)] for lbl in labels_a.tolist()])
    cands_b = record_b.get("candidate_labels", [[int(lbl)] for lbl in labels_b.tolist()])
    return {
        "image": blended,
        "gt_bboxes": merged_boxes,
        "gt_labels": merged_labels,
        "candidate_labels": [*cands_a, *cands_b],
    }


class MixUpTransform:
    """Callable helper blending two detection records via YOLO-style MixUp."""

    def __init__(
        self,
        *,
        beta: float = 32.0,
        pad_value: tuple[int, int, int] = WEDETECT_PAD_VALUE,
    ) -> None:
        if beta <= 0.0:
            msg = f"beta must be positive, got {beta}."
            raise ValueError(msg)
        self._beta = beta
        self._pad_value = pad_value

    def __call__(
        self,
        record_a: dict[str, Any],
        record_b: dict[str, Any],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        return mixup_transform(
            record_a,
            record_b,
            rng,
            beta=self._beta,
            pad_value=self._pad_value,
        )


@dataclass(frozen=True, slots=True)
class DetectionAugmentConfig:
    """End-to-end deterministic augmentation + letterbox config for WeDetect Grain pipelines."""

    image_size: tuple[int, int] = (640, 640)
    max_num_boxes: int = 100
    enable_augment: bool = True
    enable_multi_granularity: bool = True
    enable_affine: bool = True
    affine_scale_range: tuple[float, float] = (0.5, 1.5)
    affine_translate_ratio: float = 0.1
    enable_hsv: bool = True
    hue_delta: float = 0.015
    saturation_delta: float = 0.7
    value_delta: float = 0.4
    enable_flip: bool = True
    flip_prob: float = 0.5
    allow_scale_up: bool = True
    pad_value: tuple[int, int, int] = WEDETECT_PAD_VALUE

    def __post_init__(self) -> None:
        if self.image_size[0] <= 0 or self.image_size[1] <= 0:
            msg = f"image_size must be positive (H, W), got {self.image_size}."
            raise ValueError(msg)
        if self.max_num_boxes <= 0:
            msg = f"max_num_boxes must be positive, got {self.max_num_boxes}."
            raise ValueError(msg)
        if not 0.0 <= self.flip_prob <= 1.0:
            msg = f"flip_prob must be in [0, 1], got {self.flip_prob}."
            raise ValueError(msg)
        if (
            self.affine_scale_range[0] <= 0.0
            or self.affine_scale_range[1] < self.affine_scale_range[0]
        ):
            msg = f"Invalid affine_scale_range: {self.affine_scale_range}."
            raise ValueError(msg)


class DetectionPipelineTransform(grain.transforms.RandomMap):
    """Grain ``RandomMap`` composing WeDetect detection augmentations and static letterbox."""

    def __init__(self, config: DetectionAugmentConfig = DetectionAugmentConfig()) -> None:
        self._config = config
        self._letterbox = LetterboxTransform(
            LetterboxConfig(
                image_size=config.image_size,
                pad_value=config.pad_value,
                allow_scale_up=config.allow_scale_up,
                max_num_boxes=config.max_num_boxes,
                normalize=True,
            )
        )
        self._label_sampler = MultiGranularityLabelSampler()
        self._affine = RandomAffineTransform(
            scale_range=config.affine_scale_range,
            translate_ratio=config.affine_translate_ratio,
            pad_value=config.pad_value,
        )
        self._hsv = RandomHSVAug(
            hue_delta=config.hue_delta,
            saturation_delta=config.saturation_delta,
            value_delta=config.value_delta,
        )
        self._flip = RandomHorizontalFlip(prob=config.flip_prob)

    @property
    def config(self) -> DetectionAugmentConfig:
        """Frozen detection augmentation configuration."""
        return self._config

    def random_map(  # type: ignore[override,bad-override]
        self,
        element: dict[str, Any],
        rng: np.random.Generator,
    ) -> dict[str, np.ndarray]:
        rec = element
        if self._config.enable_augment:
            if self._config.enable_multi_granularity:
                rec = self._label_sampler.random_map(rec, rng)
            if self._config.enable_affine:
                rec = self._affine.random_map(rec, rng)
            if self._config.enable_hsv:
                rec = self._hsv.random_map(rec, rng)
            if self._config.enable_flip:
                rec = self._flip.random_map(rec, rng)
        return self._letterbox.map(rec)

    def __repr__(self) -> str:
        return f"DetectionPipelineTransform(config={self._config!r})"


@dataclass(frozen=True, slots=True)
class ReferringTransformConfig:
    """Configuration for WeDetect-Ref Stage 3 proposal preprocessing and soft IoU targets."""

    image_size: tuple[int, int] = (448, 448)
    max_num_proposals: int = 100
    max_num_gt: int = 16
    iou_thr: float = 0.5
    inject_uncovered_gt: bool = True
    shuffle_proposals: bool = True
    pad_value: tuple[int, int, int] = WEDETECT_PAD_VALUE

    def __post_init__(self) -> None:
        if self.image_size[0] <= 0 or self.image_size[1] <= 0:
            msg = f"image_size must be positive (H, W), got {self.image_size}."
            raise ValueError(msg)
        if self.max_num_proposals <= 0:
            msg = f"max_num_proposals must be positive, got {self.max_num_proposals}."
            raise ValueError(msg)
        if self.max_num_gt <= 0:
            msg = f"max_num_gt must be positive, got {self.max_num_gt}."
            raise ValueError(msg)
        if not 0.0 <= self.iou_thr <= 1.0:
            msg = f"iou_thr must be in [0, 1], got {self.iou_thr}."
            raise ValueError(msg)


class ReferringPipelineTransform(grain.transforms.RandomMap):
    """Grain ``RandomMap`` preparing static-shape referring batches matching ``sft_referring.py``.

    Letterboxes the RGB image, transforms proposals and GT boxes, optionally injects uncovered GT
    boxes (``max_iou < iou_thr``) and shuffles proposals with ``rng``, computes soft IoU targets
    (``max_iou if > iou_thr else 0.0``), and pads to static ``max_num_proposals`` / ``max_num_gt``.
    """

    def __init__(self, config: ReferringTransformConfig = ReferringTransformConfig()) -> None:
        self._config = config

    @property
    def config(self) -> ReferringTransformConfig:
        """Frozen referring transform configuration."""
        return self._config

    def random_map(  # type: ignore[override,bad-override]
        self,
        element: dict[str, Any],
        rng: np.random.Generator,
    ) -> dict[str, np.ndarray]:
        cfg = self._config
        image = element["image"]
        orig_h, orig_w = int(image.shape[0]), int(image.shape[1])
        proposals_raw = np.asarray(element["proposals"], dtype=np.float32).reshape(-1, 4)
        gt_raw = np.asarray(element["gt_boxes"], dtype=np.float32).reshape(-1, 4)

        out_img, proposals, ratio, (pad_left, pad_top) = letterbox_image_and_boxes(
            image,
            proposals_raw,
            image_size=cfg.image_size,
            pad_value=cfg.pad_value,
            allow_scale_up=True,
            normalize=True,
        )
        if gt_raw.shape[0] > 0:
            gt_boxes = gt_raw.astype(np.float32, copy=True)
            gt_boxes[:, 0::2] = np.clip(
                gt_boxes[:, 0::2] * ratio + float(pad_left), 0.0, float(cfg.image_size[1])
            )
            gt_boxes[:, 1::2] = np.clip(
                gt_boxes[:, 1::2] * ratio + float(pad_top), 0.0, float(cfg.image_size[0])
            )
        else:
            gt_boxes = np.zeros((0, 4), dtype=np.float32)

        if gt_boxes.shape[0] > 0 and cfg.inject_uncovered_gt:
            if proposals.shape[0] > 0:
                gt_to_prop_iou = pairwise_iou_numpy(gt_boxes, proposals)
                max_gt_iou = np.max(gt_to_prop_iou, axis=1)
                uncovered = gt_boxes[max_gt_iou < cfg.iou_thr]
            else:
                uncovered = gt_boxes
            if uncovered.shape[0] > 0:
                proposals = np.concatenate([proposals, uncovered], axis=0)

        if proposals.shape[0] > 1 and cfg.shuffle_proposals:
            perm = rng.permutation(proposals.shape[0])
            proposals = proposals[perm]

        if proposals.shape[0] > 0 and gt_boxes.shape[0] > 0:
            prop_to_gt_iou = pairwise_iou_numpy(proposals, gt_boxes)
            max_prop_iou = np.max(prop_to_gt_iou, axis=1).astype(np.float32)
            soft_targets = np.where(max_prop_iou > cfg.iou_thr, max_prop_iou, 0.0).astype(
                np.float32
            )
        else:
            soft_targets = np.zeros((proposals.shape[0],), dtype=np.float32)

        padded_props = np.zeros((cfg.max_num_proposals, 4), dtype=np.float32)
        padded_targets = np.zeros((cfg.max_num_proposals,), dtype=np.float32)
        prop_mask = np.zeros((cfg.max_num_proposals,), dtype=np.bool_)
        n_props = min(int(proposals.shape[0]), cfg.max_num_proposals)
        if n_props > 0:
            padded_props[:n_props] = proposals[:n_props]
            padded_targets[:n_props] = soft_targets[:n_props]
            prop_mask[:n_props] = True

        padded_gt = np.zeros((cfg.max_num_gt, 4), dtype=np.float32)
        gt_mask = np.zeros((cfg.max_num_gt,), dtype=np.bool_)
        n_gt = min(gt_boxes.shape[0], cfg.max_num_gt)
        if n_gt > 0:
            padded_gt[:n_gt] = gt_boxes[:n_gt]
            gt_mask[:n_gt] = True

        return {
            "image": out_img,
            "proposals": padded_props,
            "proposal_targets": padded_targets,
            "proposal_mask": prop_mask,
            "gt_boxes": padded_gt,
            "gt_mask": gt_mask,
            "orig_size": np.array([orig_h, orig_w], dtype=np.int32),
            "ratio": np.array(ratio, dtype=np.float32),
            "pad": np.array([float(pad_left), float(pad_top)], dtype=np.float32),
        }

    def __repr__(self) -> str:
        return f"ReferringPipelineTransform(config={self._config!r})"
