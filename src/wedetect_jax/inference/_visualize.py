"""Pure PIL bounding-box and label visualization helper for WeDetect-JAX."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from wedetect_jax.inference._preprocess import load_image_rgb

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

# High-contrast 20-color RGB palette cycling deterministically by class index.
_PALETTE: tuple[tuple[int, int, int], ...] = (
    (230, 57, 70),
    (42, 157, 143),
    (233, 196, 106),
    (38, 70, 83),
    (244, 162, 97),
    (69, 123, 157),
    (138, 90, 245),
    (236, 72, 153),
    (16, 185, 129),
    (245, 158, 11),
    (59, 130, 246),
    (239, 68, 68),
    (20, 184, 166),
    (168, 85, 247),
    (249, 115, 22),
    (34, 197, 94),
    (14, 165, 233),
    (217, 70, 239),
    (132, 204, 22),
    (99, 102, 241),
)


def _color_for_label(label: int) -> tuple[int, int, int]:
    return _PALETTE[label % len(_PALETTE)]


def _load_font(
    font_path: str | Path | None,
    font_size: int,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if font_path is not None:
        return ImageFont.truetype(str(font_path), size=font_size)
    return ImageFont.load_default()


def draw_detections(
    image: Image.Image | np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray | None = None,
    class_names: Sequence[str] | None = None,
    *,
    score_thr: float = 0.0,
    line_width: int = 2,
    font_path: str | Path | None = None,
    font_size: int = 14,
) -> Image.Image:
    """Overlay bounding boxes, class labels, and confidence scores onto an RGB image.

    Args:
        image: Input PIL image or HWC NumPy array (not mutated in place).
        boxes: ``(N, 4)`` ``xyxy`` bounding boxes in pixel coordinates.
        scores: ``(N,)`` confidence scores in ``[0, 1]``.
        labels: Optional ``(N,)`` integer class indices; defaults to all zeros when omitted.
        class_names: Optional sequence mapping integer class IDs to display strings.
        score_thr: Skip detections with ``score < score_thr``.
        line_width: Bounding-box outline thickness in pixels.
        font_path: Optional path to a TrueType/OpenType font (useful for CJK labels).
        font_size: Font size in points when ``font_path`` is supplied.

    Returns:
        New ``PIL.Image.Image`` copy with rendered detections.
    """
    canvas = load_image_rgb(image).copy()
    draw = ImageDraw.Draw(canvas)
    font = _load_font(font_path, font_size)

    boxes_arr = np.asarray(boxes, dtype=np.float32)
    scores_arr = np.asarray(scores, dtype=np.float32)
    if boxes_arr.size == 0 or scores_arr.size == 0:
        return canvas

    if labels is None:
        labels_arr = np.zeros((boxes_arr.shape[0],), dtype=np.int32)
    else:
        labels_arr = np.asarray(labels, dtype=np.int32)

    img_w, img_h = canvas.size

    for idx in range(boxes_arr.shape[0]):
        score = float(scores_arr[idx])
        if score < score_thr:
            continue
        x1, y1, x2, y2 = (float(v) for v in boxes_arr[idx])
        x1_c = max(0.0, min(float(img_w - 1), x1))
        y1_c = max(0.0, min(float(img_h - 1), y1))
        x2_c = max(0.0, min(float(img_w - 1), x2))
        y2_c = max(0.0, min(float(img_h - 1), y2))
        if x2_c <= x1_c or y2_c <= y1_c:
            continue

        label_id = int(labels_arr[idx])
        color = _color_for_label(label_id)
        draw.rectangle([x1_c, y1_c, x2_c, y2_c], outline=color, width=max(1, line_width))

        if class_names is not None and 0 <= label_id < len(class_names):
            tag = f"{class_names[label_id]} {score:.2f}"
        elif labels is not None:
            tag = f"cls_{label_id} {score:.2f}"
        else:
            tag = f"{score:.2f}"

        text_box = draw.textbbox((0, 0), tag, font=font)
        text_w = text_box[2] - text_box[0]
        text_h = text_box[3] - text_box[1]
        pad = 2
        bg_y0 = max(0.0, y1_c - text_h - 2 * pad)
        bg_x1 = min(float(img_w), x1_c + text_w + 2 * pad)
        bg_y1 = min(float(img_h), bg_y0 + text_h + 2 * pad)
        draw.rectangle([x1_c, bg_y0, bg_x1, bg_y1], fill=color)
        draw.text((x1_c + pad, bg_y0 + pad), tag, fill=(255, 255, 255), font=font)

    return canvas


__all__ = [
    "draw_detections",
]
