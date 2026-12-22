"""Chinese & English bounding-box visualization matching upstream ``vis.py`` + ``simsun.ttc``."""

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FONT_PATH = _REPO_ROOT / "assets" / "simsun.ttc"

BASE_PALETTE: tuple[str, ...] = (
    "red",
    "green",
    "blue",
    "yellow",
    "orange",
    "pink",
    "purple",
    "brown",
    "gray",
    "beige",
    "turquoise",
    "cyan",
    "magenta",
    "lime",
    "navy",
    "maroon",
    "teal",
    "olive",
    "coral",
    "lavender",
    "violet",
    "gold",
    "silver",
)
FULL_PALETTE: tuple[str, ...] = BASE_PALETTE + tuple(ImageColor.colormap.keys())


@lru_cache(maxsize=8)
def load_vis_font(
    size: int = 18, font_path: str | None = None
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load bundled Chinese ``simsun.ttc`` font (or fallback to default PIL font)."""
    p = Path(font_path) if font_path is not None else DEFAULT_FONT_PATH
    if p.is_file():
        return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


def plot_bounding_boxes(
    image: Image.Image | np.ndarray | str | Path,
    bounding_boxes: Sequence[Sequence[int | float]] | np.ndarray,
    labels: Sequence[str] | None = None,
    scores: Sequence[int | float] | np.ndarray | None = None,
    *,
    line_width: int = 4,
    font_size: int = 18,
    font_path: str | None = None,
) -> Image.Image:
    """Plot ``xyxy`` pixel bounding boxes with optional Chinese/English label badges."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as src:
            img = src.convert("RGB")
    elif isinstance(image, np.ndarray):
        arr = image
        if arr.dtype != np.uint8:
            arr = np.clip(arr * (255.0 if arr.max() <= 1.5 else 1.0), 0, 255).astype(np.uint8)
        img = Image.fromarray(arr).convert("RGB")
    else:
        img = image.copy().convert("RGB")

    draw = ImageDraw.Draw(img)
    font = load_vis_font(size=font_size, font_path=font_path)
    boxes_arr = np.asarray(bounding_boxes, dtype=np.float32).reshape(-1, 4)

    for i in range(boxes_arr.shape[0]):
        color = FULL_PALETTE[i % len(FULL_PALETTE)]
        x1, y1, x2, y2 = (round(float(v)) for v in boxes_arr[i])
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1

        draw.rectangle(((x1, y1), (x2, y2)), outline=color, width=line_width)

        caption_parts: list[str] = []
        if labels is not None and i < len(labels):
            caption_parts.append(labels[i])
        if scores is not None and i < len(scores):
            caption_parts.append(f"{float(scores[i]):.2f}")
        if caption_parts:
            caption = " ".join(caption_parts)
            tx = max(0, x1)
            ty = max(0, y1 - font_size - 6) if y1 >= font_size + 6 else y1 + 4
            bbox_txt = draw.textbbox((tx, ty), caption, font=font)
            pad_rect = (
                bbox_txt[0] - 2,
                bbox_txt[1] - 2,
                bbox_txt[2] + 4,
                bbox_txt[3] + 2,
            )
            draw.rectangle(pad_rect, fill=color)
            rgb_c = ImageColor.getrgb(color)
            lum = 0.299 * rgb_c[0] + 0.587 * rgb_c[1] + 0.114 * rgb_c[2]
            txt_fill = "black" if lum > 155 else "white"
            draw.text((tx, ty), caption, fill=txt_fill, font=font)

    return img


def visualize_batch(
    images_nhwc: np.ndarray,
    gt_bboxes: np.ndarray,
    gt_labels: np.ndarray,
    gt_valid_mask: np.ndarray,
    class_names: Sequence[str] | None = None,
    max_images: int = 4,
) -> list[Image.Image]:
    """Render training batch samples + GT boxes for pipeline debugging (port of ``utils/vis.py``)."""
    rendered: list[Image.Image] = []
    n = min(int(images_nhwc.shape[0]), max_images)
    for b in range(n):
        valid = gt_valid_mask[b].astype(bool)
        boxes = gt_bboxes[b][valid]
        lbl_ids = gt_labels[b][valid]
        lbl_strs = [
            (
                class_names[int(lbl)]
                if (class_names and 0 <= int(lbl) < len(class_names))
                else str(int(lbl))
            )
            for lbl in lbl_ids
        ]
        rendered.append(plot_bounding_boxes(images_nhwc[b], boxes, labels=lbl_strs))
    return rendered
