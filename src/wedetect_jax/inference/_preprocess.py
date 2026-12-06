"""RGB image loading, aspect-preserving letterboxing, and bounding-box rescaling.

Matches upstream ``deploy/test_coco_pytorch.py`` and ``generate_proposal.py``:
RGB ``[0, 1]`` normalization via ``/ 255.0`` (no ImageNet mean/std subtraction)
and constant gray ``(114, 114, 114)`` letterbox padding.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from collections.abc import Sequence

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


def _compute_letterbox_geometry(
    ori_w: int,
    ori_h: int,
    target_size: tuple[int, int],
    *,
    scale_up: bool = True,
) -> tuple[float, int, int, int, int, float, float]:
    """Compute canonical WeDetect letterbox scale, resized dims, and padding offsets."""
    target_h, target_w = target_size
    ratio = min(float(target_w) / float(ori_w), float(target_h) / float(ori_h))
    if not scale_up:
        ratio = min(ratio, 1.0)
    new_w = max(1, round(ori_w * ratio))
    new_h = max(1, round(ori_h * ratio))
    dw = target_w - new_w
    dh = target_h - new_h
    left = dw // 2
    top = dh // 2
    return float(ratio), new_h, new_w, top, left, float(dw) / 2.0, float(dh) / 2.0


def _to_rgb_uint8_array(image: Image.Image | np.ndarray | str | Path) -> np.ndarray:
    """Coerce an image path, PIL image, or HWC NumPy array directly to contiguous RGB uint8."""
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
        elif arr.shape[2] == 4:
            arr = arr[:, :, :3]
        return np.ascontiguousarray(arr, dtype=np.uint8)
    return np.ascontiguousarray(np.asarray(load_image_rgb(image), dtype=np.uint8))


@jax.jit(static_argnames=("target_h", "target_w", "new_h", "new_w", "top", "left", "pad_value"))
def _jit_letterbox_u8_batch(
    images_u8: jax.Array,
    *,
    target_h: int,
    target_w: int,
    new_h: int,
    new_w: int,
    top: int,
    left: int,
    pad_value: int,
) -> jax.Array:
    """Portable on-device bilinear resize + centered constant padding (``uint8 -> uint8``)."""
    b = images_u8.shape[0]
    if images_u8.shape[1] == new_h and images_u8.shape[2] == new_w:
        resized_u8 = images_u8
    else:
        resized_f = jax.image.resize(
            images_u8.astype(jnp.float32),
            (b, new_h, new_w, 3),
            method="linear",
            antialias=False,
        )
        resized_u8 = jnp.clip(jnp.rint(resized_f), 0.0, 255.0).astype(jnp.uint8)
    if new_h == target_h and new_w == target_w:
        return resized_u8
    canvas = jnp.full((b, target_h, target_w, 3), pad_value, dtype=jnp.uint8)
    return canvas.at[:, top : top + new_h, left : left + new_w, :].set(resized_u8)


def letterbox_image_jax(
    img: Image.Image | np.ndarray | str | Path,
    target_size: tuple[int, int] = (640, 640),
    *,
    pad_value: int = DEFAULT_LETTERBOX_PAD_VALUE,
    scale_up: bool = True,
    normalize: bool = False,
) -> tuple[jax.Array, float, float, float, tuple[int, int]]:
    """Portable on-device JAX letterbox resize + constant padding (~10x faster than PIL on GPU).

    Intended for fixed-resolution video/camera streams where input ``(H, W)`` repeats across
    frames so the static resize kernel compiles once and executes directly on the accelerator.

    Args:
        img: Input PIL image, HWC NumPy array, or image file path.
        target_size: Target canvas dimensions ``(height, width)``.
        pad_value: Constant RGB fill intensity in ``[0, 255]`` (default ``114``).
        scale_up: Allow scaling ratio ``> 1.0`` when the input is smaller than ``target_size``.
        normalize: Return ``float32`` in ``[0, 1]`` when ``True``, or ``uint8`` when ``False``.

    Returns:
        Tuple ``(image_nhwc, ratio, offset_x, offset_y, ori_size)`` where ``image_nhwc`` is a
        device :class:`jax.Array` of shape ``(1, target_h, target_w, 3)``.
    """
    target_h, target_w = target_size
    if target_h <= 0 or target_w <= 0:
        msg = f"target_size must be positive (height, width), got {target_size}."
        raise ValueError(msg)
    if not (0 <= pad_value <= 255):
        msg = f"pad_value must be in [0, 255], got {pad_value}."
        raise ValueError(msg)

    arr_u8 = _to_rgb_uint8_array(img)
    ori_h, ori_w = int(arr_u8.shape[0]), int(arr_u8.shape[1])
    if ori_w <= 0 or ori_h <= 0:
        msg = f"Input image has invalid dimensions {(ori_w, ori_h)}."
        raise ValueError(msg)

    ratio, new_h, new_w, top, left, offset_x, offset_y = _compute_letterbox_geometry(
        ori_w, ori_h, target_size, scale_up=scale_up
    )
    out_u8 = _jit_letterbox_u8_batch(
        jnp.asarray(arr_u8[None, ...], dtype=jnp.uint8),
        target_h=target_h,
        target_w=target_w,
        new_h=new_h,
        new_w=new_w,
        top=top,
        left=left,
        pad_value=pad_value,
    )
    out = (
        out_u8.astype(jnp.float32) * jnp.asarray(1.0 / 255.0, dtype=jnp.float32)
        if normalize
        else out_u8
    )
    return out, ratio, offset_x, offset_y, (ori_w, ori_h)


def letterbox_batch_jax(
    images: Sequence[Image.Image | np.ndarray | str | Path],
    target_size: tuple[int, int] = (640, 640),
    *,
    pad_value: int = DEFAULT_LETTERBOX_PAD_VALUE,
    scale_up: bool = True,
    pad_to_batch: int | None = None,
) -> tuple[jax.Array, list[tuple[float, float, float, tuple[int, int]]]]:
    """Portable batched on-device JAX letterbox returning ``(batch_u8, metas)``.

    When all images in ``images`` share identical ``(H, W)``, transfers one contiguous
    ``(B, H, W, 3)`` ``uint8`` batch and runs a single batched ``jax.image.resize`` call on
    the accelerator. Mixed-resolution batches fall back cleanly to per-image resizing.
    """
    target_h, target_w = target_size
    if target_h <= 0 or target_w <= 0:
        msg = f"target_size must be positive (height, width), got {target_size}."
        raise ValueError(msg)
    if not (0 <= pad_value <= 255):
        msg = f"pad_value must be in [0, 255], got {pad_value}."
        raise ValueError(msg)
    if not images:
        msg = "images must be non-empty."
        raise ValueError(msg)

    arrays = [_to_rgb_uint8_array(im) for im in images]
    valid_n = len(arrays)
    target_b = valid_n if pad_to_batch is None else max(valid_n, pad_to_batch)
    first_hw = (int(arrays[0].shape[0]), int(arrays[0].shape[1]))

    if all((int(a.shape[0]), int(a.shape[1])) == first_hw for a in arrays):
        ori_h, ori_w = first_hw
        ratio, new_h, new_w, top, left, ox, oy = _compute_letterbox_geometry(
            ori_w, ori_h, target_size, scale_up=scale_up
        )
        if valid_n < target_b:
            arrays.extend([arrays[-1]] * (target_b - valid_n))
        stacked = np.stack(arrays, axis=0)
        batch_u8 = _jit_letterbox_u8_batch(
            jnp.asarray(stacked, dtype=jnp.uint8),
            target_h=target_h,
            target_w=target_w,
            new_h=new_h,
            new_w=new_w,
            top=top,
            left=left,
            pad_value=pad_value,
        )
        meta = (ratio, ox, oy, (ori_w, ori_h))
        return batch_u8, [meta] * valid_n

    tensors: list[jax.Array] = []
    metas: list[tuple[float, float, float, tuple[int, int]]] = []
    for arr in arrays:
        t_u8, ratio, ox, oy, ori = letterbox_image_jax(
            arr, target_size=target_size, pad_value=pad_value, scale_up=scale_up, normalize=False
        )
        tensors.append(t_u8)
        metas.append((ratio, ox, oy, ori))
    if valid_n < target_b:
        tensors.append(jnp.repeat(tensors[-1], target_b - valid_n, axis=0))
    return jnp.concatenate(tensors, axis=0), metas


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

    ratio, new_h, new_w, top, left, offset_x, offset_y = _compute_letterbox_geometry(
        ori_w, ori_h, target_size, scale_up=scale_up
    )

    resized = (
        pil_rgb
        if (new_w, new_h) == (ori_w, ori_h)
        else pil_rgb.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)
    )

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
        ratio=ratio,
        offset_x=offset_x,
        offset_y=offset_y,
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
    "letterbox_batch_jax",
    "letterbox_image",
    "letterbox_image_jax",
    "load_image_rgb",
    "rescale_bboxes",
]
