"""RGB image loading, aspect-preserving letterboxing, and bounding-box rescaling.

Matches upstream ``deploy/test_coco_pytorch.py`` and ``generate_proposal.py``:
RGB ``[0, 1]`` normalization via ``/ 255.0`` (no ImageNet mean/std subtraction)
and constant gray ``(114, 114, 114)`` letterbox padding.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

# Canonical gray fill value used across WeDetect / YOLO-World letterboxing.
DEFAULT_LETTERBOX_PAD_VALUE: int = 114


@dataclass(frozen=True, slots=True)
class LetterboxResult:
    """Preprocessed image tensor and geometric metadata for coordinate inversion.

    Attributes:
        image: NHWC ``float32`` RGB tensor of shape ``(1, target_h, target_w, 3)``
            scaled to ``[0.0, 1.0]`` via ``RGB / 255.0``.
        ratio: Uniform resize scale factor applied to the original image.
        offset_x: Horizontal letterbox padding offset ``(target_w - resized_w) / 2.0``.
        offset_y: Vertical letterbox padding offset ``(target_h - resized_h) / 2.0``.
        ori_size: Original image dimensions as ``(width, height)`` in pixels.
    """

    image: np.ndarray
    ratio: float
    offset_x: float
    offset_y: float
    ori_size: tuple[int, int]


def load_image_rgb(image: Image.Image | np.ndarray | str | Path) -> Image.Image:
    """Load or coerce an image path, PIL image, or HWC NumPy array into an RGB PIL image.

    Args:
        image: Filesystem path, ``PIL.Image.Image``, or 3D ``(H, W, C)`` NumPy array.

    Returns:
        ``PIL.Image.Image`` in ``"RGB"`` mode.

    Raises:
        FileNotFoundError: If a path is given and does not exist.
        ValueError: If a NumPy array does not have 3 spatial/channel dimensions.
    """
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            msg = f"Image file not found: {path}"
            raise FileNotFoundError(msg)
        with Image.open(path) as handle:
            return handle.convert("RGB")

    if isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] not in (1, 3, 4):
            msg = f"Expected HWC image array with 1, 3, or 4 channels, got shape {image.shape}."
            raise ValueError(msg)
        arr = image
        if arr.dtype != np.uint8:
            scale = 255.0 if arr.size > 0 and float(np.max(arr)) <= 1.0 else 1.0
            arr = np.clip(np.round(arr.astype(np.float32) * scale), 0, 255).astype(np.uint8)
        if arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        return Image.fromarray(arr).convert("RGB")

    return image.convert("RGB")


def letterbox_image(
    img: Image.Image | np.ndarray | str | Path,
    target_size: tuple[int, int] = (640, 640),
    *,
    pad_value: int = DEFAULT_LETTERBOX_PAD_VALUE,
    scale_up: bool = True,
    normalize: bool = True,
) -> LetterboxResult:
    """Resize an image with preserved aspect ratio and centered constant padding.

    Args:
        img: Input PIL image, HWC NumPy array, or image file path.
        target_size: Target canvas dimensions ``(height, width)`` (e.g. ``(640, 640)``).
        pad_value: Constant RGB fill intensity in ``[0, 255]`` (default ``114``).
        scale_up: Allow scaling ratio ``> 1.0`` when the input is smaller than ``target_size``.
        normalize: When ``True`` (default), return a ``float32`` tensor scaled to ``[0, 1]``
            via ``RGB / 255.0``. When ``False``, return a contiguous ``uint8`` tensor so
            host-to-device transfer is 4x smaller and normalization executes fused on GPU.

    Returns:
        :class:`LetterboxResult` containing NHWC RGB tensor (``float32`` or ``uint8``) and
        geometric mapping metadata.

    Raises:
        ValueError: If ``target_size`` dimensions are non-positive or ``pad_value`` is invalid.
    """
    target_h, target_w = target_size
    if target_h <= 0 or target_w <= 0:
        msg = f"target_size must be positive (height, width), got {target_size}."
        raise ValueError(msg)
    if not (0 <= pad_value <= 255):
        msg = f"pad_value must be in [0, 255], got {pad_value}."
        raise ValueError(msg)

    pil_rgb = load_image_rgb(img)
    ori_w, ori_h = pil_rgb.size
    if ori_w <= 0 or ori_h <= 0:
        msg = f"Input image has invalid dimensions {(ori_w, ori_h)}."
        raise ValueError(msg)

    ratio = min(float(target_w) / float(ori_w), float(target_h) / float(ori_h))
    if not scale_up:
        ratio = min(ratio, 1.0)

    new_w = max(1, round(ori_w * ratio))
    new_h = max(1, round(ori_h * ratio))

    resized = (
        pil_rgb
        if (new_w, new_h) == (ori_w, ori_h)
        else pil_rgb.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)
    )

    dw = target_w - new_w
    dh = target_h - new_h
    left = dw // 2
    top = dh // 2

    canvas = Image.new("RGB", (target_w, target_h), (pad_value, pad_value, pad_value))
    canvas.paste(resized, (left, top))

    if normalize:
        image_hwc = np.asarray(canvas, dtype=np.float32) * np.float32(1.0 / 255.0)
        image_nhwc = np.ascontiguousarray(image_hwc[None, ...], dtype=np.float32)
    else:
        image_hwc = np.asarray(canvas, dtype=np.uint8)
        image_nhwc = np.ascontiguousarray(image_hwc[None, ...], dtype=np.uint8)

    return LetterboxResult(
        image=image_nhwc,
        ratio=float(ratio),
        offset_x=float(dw) / 2.0,
        offset_y=float(dh) / 2.0,
        ori_size=(ori_w, ori_h),
    )


def rescale_bboxes(
    bboxes: np.ndarray,
    ratio: float,
    offset_x: float,
    offset_y: float,
    ori_size: tuple[int, int],
    *,
    clip: bool = True,
) -> np.ndarray:
    """Map letterbox-space ``xyxy`` boxes back to original image pixel coordinates.

    Args:
        bboxes: Array of ``xyxy`` boxes of shape ``(..., 4)``.
        ratio: Resize ratio recorded by :func:`letterbox_image`.
        offset_x: Horizontal letterbox offset in pixels.
        offset_y: Vertical letterbox offset in pixels.
        ori_size: Original image size ``(width, height)`` in pixels.
        clip: Clamp rescaled coordinates to ``[0, width] x [0, height]`` when ``True``.

    Returns:
        Rescaled ``float32`` ``xyxy`` array with the same shape as ``bboxes``.

    Raises:
        ValueError: If ``ratio <= 0`` or ``bboxes`` does not have last dimension ``4``.
    """
    if ratio <= 0.0:
        msg = f"ratio must be positive, got {ratio}."
        raise ValueError(msg)
    ori_w, ori_h = ori_size
    if ori_w <= 0 or ori_h <= 0:
        msg = f"ori_size must be positive (width, height), got {ori_size}."
        raise ValueError(msg)

    arr = np.asarray(bboxes, dtype=np.float32)
    if arr.ndim < 1 or arr.shape[-1] != 4:
        msg = f"Expected bboxes with trailing dimension 4, got shape {arr.shape}."
        raise ValueError(msg)
    if arr.size == 0:
        return arr.copy()

    offset = np.array([offset_x, offset_y, offset_x, offset_y], dtype=np.float32)
    rescaled = (arr - offset) / np.float32(ratio)
    if clip:
        rescaled[..., 0::2] = np.clip(rescaled[..., 0::2], 0.0, float(ori_w))
        rescaled[..., 1::2] = np.clip(rescaled[..., 1::2], 0.0, float(ori_h))
    return rescaled


__all__ = [
    "DEFAULT_LETTERBOX_PAD_VALUE",
    "LetterboxResult",
    "letterbox_image",
    "load_image_rgb",
    "rescale_bboxes",
]
