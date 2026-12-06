"""Pure NumPy/PIL preprocessing and prompt helpers for WeDetect-Ref (Qwen3-VL).

Matches ``wedetect_ref/models/vision_process.py``, ``infer_wedetect_ref.py``, and
Qwen3-VL's ``preprocessor_config.json`` (``mean=0.5, std=0.5, patch_size=16,
temporal_patch_size=2, merge_size=2``) without importing PyTorch or ``transformers``.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np
from PIL import Image

MAX_ASPECT_RATIO = 200
SPATIAL_MERGE_SIZE = 2
IMAGE_MIN_TOKEN_NUM = 900
IMAGE_MAX_TOKEN_NUM = 1600
QWEN3VL_IMAGE_MEAN: tuple[float, float, float] = (0.5, 0.5, 0.5)
QWEN3VL_IMAGE_STD: tuple[float, float, float] = (0.5, 0.5, 0.5)


class PreprocessedRefImage(NamedTuple):
    """Output of :func:`preprocess_ref_image`.

    Attributes:
        pixel_values: ``(grid_h * grid_w, 3 * temporal_patch_size * patch_size^2)``
            float32 flattened patch array in Qwen3-VL spatial-merge block order.
        image_grid_thw: ``(1, 3)`` int32 array containing ``[[1, grid_h, grid_w]]``.
        ori_size: Original image ``(width, height)`` prior to resizing.
        resized_size: Resized image ``(width, height)`` passed to patchification.
    """

    pixel_values: np.ndarray
    image_grid_thw: np.ndarray
    ori_size: tuple[int, int]
    resized_size: tuple[int, int]


def round_by_factor(number: float, factor: int) -> int:
    """Return the integer multiple of ``factor`` closest to ``number``."""
    return round(number / factor) * factor


def ceil_by_factor(number: float, factor: int) -> int:
    """Return the smallest integer multiple of ``factor`` >= ``number``."""
    return math.ceil(number / factor) * factor


def floor_by_factor(number: float, factor: int) -> int:
    """Return the largest integer multiple of ``factor`` <= ``number``."""
    return math.floor(number / factor) * factor


def smart_resize(
    height: int,
    width: int,
    *,
    factor: int = 32,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
) -> tuple[int, int]:
    """Compute Qwen3-VL / WeDetect-Ref target ``(resized_height, resized_width)``.

    Ensures both dimensions are divisible by ``factor`` (``patch_size * merge_size = 32``),
    total pixels stay within ``[min_pixels, max_pixels]``, and aspect ratio is preserved.

    Args:
        height: Original image height in pixels.
        width: Original image width in pixels.
        factor: Spatial divisibility factor (default ``32`` for patch 16, merge 2).
        min_pixels: Minimum pixel budget (defaults to ``900 * factor^2``).
        max_pixels: Maximum pixel budget (defaults to ``1600 * factor^2``).

    Returns:
        Tuple ``(resized_height, resized_width)``.

    Raises:
        ValueError: If inputs are non-positive, ``max_pixels < min_pixels``, or
            aspect ratio exceeds ``200``.
    """
    if height <= 0 or width <= 0 or factor <= 0:
        msg = f"height ({height}), width ({width}), and factor ({factor}) must be positive."
        raise ValueError(msg)

    max_px = max_pixels if max_pixels is not None else IMAGE_MAX_TOKEN_NUM * (factor**2)
    min_px = min_pixels if min_pixels is not None else IMAGE_MIN_TOKEN_NUM * (factor**2)
    if max_px < min_px:
        msg = f"max_pixels ({max_px}) must be >= min_pixels ({min_px})."
        raise ValueError(msg)

    aspect_ratio = max(height, width) / min(height, width)
    if aspect_ratio > MAX_ASPECT_RATIO:
        msg = f"Absolute aspect ratio must be <= {MAX_ASPECT_RATIO}, got {aspect_ratio:.2f}."
        raise ValueError(msg)

    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))
    if h_bar * w_bar > max_px:
        beta = math.sqrt((height * width) / max_px)
        h_bar = max(factor, floor_by_factor(height / beta, factor))
        w_bar = max(factor, floor_by_factor(width / beta, factor))
    elif h_bar * w_bar < min_px:
        beta = math.sqrt(min_px / (height * width))
        h_bar = ceil_by_factor(height * beta, factor)
        w_bar = ceil_by_factor(width * beta, factor)
    return h_bar, w_bar


def to_rgb(image: Image.Image | np.ndarray) -> Image.Image:
    """Convert a PIL image or HWC NumPy array to an RGB ``PIL.Image.Image``.

    Matches upstream ``vision_process.to_rgb`` by compositing RGBA over white.
    """
    if isinstance(image, np.ndarray):
        arr = image
        if arr.dtype != np.uint8:
            scale = 255.0 if np.max(arr) <= 1.0 else 1.0
            arr = np.clip(np.round(arr * scale), 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(arr)
    else:
        pil_img = image

    if pil_img.mode == "RGBA":
        white_bg = Image.new("RGB", pil_img.size, (255, 255, 255))
        white_bg.paste(pil_img, mask=pil_img.split()[3])
        return white_bg
    return pil_img.convert("RGB")


def patchify_image(
    image_hwc: np.ndarray,
    *,
    patch_size: int = 16,
    merge_size: int = 2,
    temporal_patch_size: int = 2,
) -> tuple[np.ndarray, int, int]:
    """Patchify a normalized ``(H, W, C)`` float32 image into Qwen3-VL packed patches.

    Produces the exact spatial-merge block ordering of HuggingFace
    ``Qwen2VLImageProcessorPil.patchify``:
    ``(grid_h // merge, grid_w // merge, merge, merge, C, T_p, patch_size, patch_size)``
    flattened to ``(grid_h * grid_w, C * T_p * patch_size^2)``.
    """
    if image_hwc.ndim != 3:
        msg = f"Expected 3D HWC image array, got shape {image_hwc.shape}."
        raise ValueError(msg)
    height, width, channels = image_hwc.shape
    factor = patch_size * merge_size
    if height % factor != 0 or width % factor != 0:
        msg = (
            f"Image dimensions {(height, width)} must be divisible by "
            f"patch_size * merge_size ({factor})."
        )
        raise ValueError(msg)

    image_chw = np.transpose(np.asarray(image_hwc, dtype=np.float32), (2, 0, 1))
    grid_h = height // patch_size
    grid_w = width // patch_size

    patches = image_chw.reshape(
        channels,
        grid_h // merge_size,
        merge_size,
        patch_size,
        grid_w // merge_size,
        merge_size,
        patch_size,
    )
    # (gh_m, gw_m, mh, mw, C, ph, pw)
    patches = np.transpose(patches, (1, 4, 2, 5, 0, 3, 6))
    # Broadcast single image frame across temporal_patch_size tubelet axis.
    patches = np.broadcast_to(
        patches[:, :, :, :, :, None, :, :],
        (*patches.shape[:5], temporal_patch_size, *patches.shape[5:]),
    )
    flat = np.ascontiguousarray(
        patches.reshape(
            grid_h * grid_w,
            channels * temporal_patch_size * patch_size * patch_size,
        ),
        dtype=np.float32,
    )
    return flat, grid_h, grid_w


def preprocess_ref_image(
    image: Image.Image | np.ndarray,
    *,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    do_resize: bool = True,
    image_mean: tuple[float, float, float] = QWEN3VL_IMAGE_MEAN,
    image_std: tuple[float, float, float] = QWEN3VL_IMAGE_STD,
) -> PreprocessedRefImage:
    """Resize, normalize, and patchify an image for WeDetect-Ref.

    Uses Qwen3-VL's ``mean=(0.5, 0.5, 0.5)``, ``std=(0.5, 0.5, 0.5)`` normalization
    (mapping ``[0, 255]`` to ``[-1, 1]``) and BICUBIC resampling (PIL ``resample=3``).
    """
    pil_rgb = to_rgb(image)
    ori_w, ori_h = pil_rgb.size
    factor = patch_size * merge_size

    if do_resize:
        resized_h, resized_w = smart_resize(
            ori_h,
            ori_w,
            factor=factor,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        if (resized_w, resized_h) != (ori_w, ori_h):
            pil_rgb = pil_rgb.resize((resized_w, resized_h), resample=Image.Resampling.BICUBIC)
    else:
        resized_w, resized_h = ori_w, ori_h

    arr = np.asarray(pil_rgb, dtype=np.float32) * (1.0 / 255.0)
    mean = np.asarray(image_mean, dtype=np.float32)[None, None, :]
    std = np.asarray(image_std, dtype=np.float32)[None, None, :]
    arr = (arr - mean) / std

    pixel_values, grid_h, grid_w = patchify_image(
        arr,
        patch_size=patch_size,
        merge_size=merge_size,
        temporal_patch_size=temporal_patch_size,
    )
    image_grid_thw = np.array([[1, grid_h, grid_w]], dtype=np.int32)
    return PreprocessedRefImage(
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        ori_size=(ori_w, ori_h),
        resized_size=(resized_w, resized_h),
    )


def build_referring_messages(query: str, num_proposals: int) -> list[dict[str, Any]]:
    """Build the upstream two-turn chat message list used by ``infer_wedetect_ref.py``."""
    if num_proposals < 0:
        msg = f"num_proposals must be non-negative, got {num_proposals}."
        raise ValueError(msg)
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": f'Please detect the "{query}" in the image'},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "<object>" * num_proposals},
            ],
        },
    ]


def build_referring_prompt(
    query: str,
    num_proposals: int,
    num_image_tokens: int,
    *,
    image_token: str = "<|image_pad|>",
    vision_start_token: str = "<|vision_start|>",
    vision_end_token: str = "<|vision_end|>",
    object_token: str = "<object>",
) -> str:
    """Format the exact Qwen3-VL ChatML referring prompt with expanded placeholder tokens.

    Matches the template applied in ``infer_wedetect_ref.py``:
    user turn with ``<|vision_start|><|image_pad|>...<|vision_end|>Please detect the
    "<query>" in the image`` followed by assistant turn ``<object> * num_proposals``.
    """
    if num_proposals < 0 or num_image_tokens < 0:
        msg = "num_proposals and num_image_tokens must be non-negative."
        raise ValueError(msg)
    vision_span = f"{vision_start_token}{image_token * num_image_tokens}{vision_end_token}"
    proposal_span = object_token * num_proposals
    return (
        f"<|im_start|>user\n"
        f'{vision_span}Please detect the "{query}" in the image<|im_end|>\n'
        f"<|im_start|>assistant\n"
        f"{proposal_span}<|im_end|>\n"
    )


def rescale_boxes_to_feature_space(
    bboxes: np.ndarray,
    ori_size: tuple[int, int],
    image_grid_thw: np.ndarray | tuple[int, int, int],
    *,
    patch_size: int = 16,
    spatial_merge_size: int = 2,
) -> np.ndarray:
    """Rescale ``(M, 4)`` XYXY boxes from original image coords to ViT feature-aligned pixels.

    Maps ``[0, ori_w] x [0, ori_h]`` to ``[0, W' * 32] x [0, H' * 32]``, where
    ``W' = grid_w // merge_size`` and ``H' = grid_h // merge_size``.
    """
    ori_w, ori_h = ori_size
    if ori_w <= 0 or ori_h <= 0:
        msg = f"ori_size must be positive (width, height), got {ori_size}."
        raise ValueError(msg)
    grid = np.asarray(image_grid_thw, dtype=np.int64).reshape(-1, 3)[0]
    stride = patch_size * spatial_merge_size
    feat_h = (int(grid[1]) // spatial_merge_size) * stride
    feat_w = (int(grid[2]) // spatial_merge_size) * stride
    scale = np.array(
        [
            feat_w / float(ori_w),
            feat_h / float(ori_h),
            feat_w / float(ori_w),
            feat_h / float(ori_h),
        ],
        dtype=np.float32,
    )
    return np.asarray(bboxes, dtype=np.float32) * scale


def rescale_boxes_to_original_image(
    bboxes: np.ndarray,
    ori_size: tuple[int, int],
    image_grid_thw: np.ndarray | tuple[int, int, int],
    *,
    patch_size: int = 16,
    spatial_merge_size: int = 2,
    clip: bool = True,
) -> np.ndarray:
    """Inverse of :func:`rescale_boxes_to_feature_space`, optionally clipping to image bounds."""
    ori_w, ori_h = ori_size
    if ori_w <= 0 or ori_h <= 0:
        msg = f"ori_size must be positive (width, height), got {ori_size}."
        raise ValueError(msg)
    grid = np.asarray(image_grid_thw, dtype=np.int64).reshape(-1, 3)[0]
    stride = patch_size * spatial_merge_size
    feat_h = (int(grid[1]) // spatial_merge_size) * stride
    feat_w = (int(grid[2]) // spatial_merge_size) * stride
    inv_scale = np.array(
        [
            float(ori_w) / feat_w,
            float(ori_h) / feat_h,
            float(ori_w) / feat_w,
            float(ori_h) / feat_h,
        ],
        dtype=np.float32,
    )
    rescaled = np.asarray(bboxes, dtype=np.float32) * inv_scale
    if clip:
        rescaled = rescaled.copy()
        rescaled[..., 0::2] = np.clip(rescaled[..., 0::2], 0.0, float(ori_w))
        rescaled[..., 1::2] = np.clip(rescaled[..., 1::2], 0.0, float(ori_h))
    return rescaled
