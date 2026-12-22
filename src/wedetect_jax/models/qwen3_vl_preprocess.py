"""Pure Python + NumPy Qwen3-VL / WeDetect-Ref preprocessor and static-shape bucketing.

Replaces ``transformers.AutoProcessor``, ``Qwen2VLImageProcessorFast``, ``Qwen3VLVideoProcessor``,
and ``wedetect_ref.models.vision_process`` with zero ``torch``, ``torchvision``, or ``transformers``
runtime dependencies.

Implements:
- ``smart_resize`` + RGBA white-background composite + Bicubic resize
- ``patchify_image_np`` and ``patchify_video_np`` (2x2 spatial merge + T=2 temporal patches)
- ``precompute_vision_grid_arrays`` and 3D M-RoPE ``compute_mrope_position_ids`` (image + video)
- Rust ``tokenizers.Tokenizer`` ChatML prompt builders (Referring, Caption-Referring, Generative)
- Static-bucketed ``prepare_ref_inputs`` eliminating XLA recompilation across proposal counts
  (including ``R == 0`` empty proposals) and prompt lengths.
"""

import itertools
import math
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image
from tokenizers import Tokenizer

MAX_RATIO: int = 200
PATCH_SIZE: int = 16
SPATIAL_MERGE_SIZE: int = 2
TEMPORAL_PATCH_SIZE: int = 2
PATCH_FACTOR: int = PATCH_SIZE * SPATIAL_MERGE_SIZE  # 32

IMAGE_MIN_TOKEN_NUM: int = 900
IMAGE_MAX_TOKEN_NUM: int = 1600
VIDEO_MIN_TOKEN_NUM: int = 128
VIDEO_MAX_TOKEN_NUM: int = 768

PAD_TOKEN_ID: int = 151643
ENDOFTEXT_TOKEN_ID: int = 151643
IM_START_TOKEN_ID: int = 151644
IM_END_TOKEN_ID: int = 151645
VISION_START_TOKEN_ID: int = 151652
VISION_END_TOKEN_ID: int = 151653
IMAGE_TOKEN_ID: int = 151655
VIDEO_TOKEN_ID: int = 151656
OBJECT_TOKEN_ID: int = 151669
EOS_TOKEN_IDS: tuple[int, int] = (IM_END_TOKEN_ID, ENDOFTEXT_TOKEN_ID)

PROPOSAL_BUCKETS: tuple[int, ...] = (64, 100, 128, 256, 300)
SEQ_BUCKETS: tuple[int, ...] = (512, 768, 1024, 1280, 1536, 2048, 3072, 4096, 5120)

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_QWEN3_VL_TOKENIZER_PATH = (
    _REPO_ROOT / "assets" / "tokenizers" / "qwen3-vl" / "tokenizer.json"
)


@lru_cache(maxsize=4)
def load_qwen3_vl_tokenizer(tokenizer_path: str | None = None) -> Any:
    """Load the bundled Qwen3-VL Rust BPE tokenizer without ``transformers``."""
    p = Path(tokenizer_path) if tokenizer_path is not None else DEFAULT_QWEN3_VL_TOKENIZER_PATH
    if p.is_dir():
        p = p / "tokenizer.json"
    if not p.is_file():
        raise FileNotFoundError(f"Qwen3-VL tokenizer.json not found at {p}")
    tok: Any = Tokenizer.from_file(str(p))
    return tok.compile() if hasattr(tok, "compile") and not hasattr(tok, "encode") else tok


def round_by_factor(number: int | float, factor: int) -> int:
    return round(number / factor) * factor


def ceil_by_factor(number: int | float, factor: int) -> int:
    return math.ceil(number / factor) * factor


def floor_by_factor(number: int | float, factor: int) -> int:
    return math.floor(number / factor) * factor


def smart_resize(
    height: int,
    width: int,
    factor: int = PATCH_FACTOR,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
) -> tuple[int, int]:
    """Aspect-ratio-preserving Qwen3-VL ``smart_resize`` matching ``vision_process.py``."""
    max_px = max_pixels if max_pixels is not None else (IMAGE_MAX_TOKEN_NUM * factor * factor)
    min_px = min_pixels if min_pixels is not None else (IMAGE_MIN_TOKEN_NUM * factor * factor)
    if max_px < min_px:
        raise ValueError(f"max_pixels ({max_px}) must be >= min_pixels ({min_px})")
    if min(height, width) <= 0:
        raise ValueError(f"Invalid image dimensions: height={height}, width={width}")
    if max(height, width) / min(height, width) > MAX_RATIO:
        raise ValueError(
            f"Absolute aspect ratio must be <= {MAX_RATIO}, got {max(height, width) / min(height, width):.1f}"
        )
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


def to_rgb_pil(pil_image: Image.Image) -> Image.Image:
    """Convert PIL image to RGB, alpha-compositing RGBA onto white ``(255, 255, 255)``."""
    if pil_image.mode == "RGBA":
        white_bg = Image.new("RGB", pil_image.size, (255, 255, 255))
        white_bg.paste(pil_image, mask=pil_image.split()[3])
        return white_bg
    if pil_image.mode == "RGB":
        return pil_image
    return pil_image.convert("RGB")


def open_rgb_image(image: Image.Image | np.ndarray | str | Path) -> Image.Image:
    """Open or wrap an image source as an RGB ``PIL.Image.Image``."""
    if isinstance(image, Image.Image):
        return to_rgb_pil(image)
    if isinstance(image, np.ndarray):
        arr = image
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return to_rgb_pil(Image.fromarray(arr))
    path_str = str(image)
    if path_str.startswith("file://"):
        path_str = path_str[7:]
    with Image.open(path_str) as img_obj:
        return to_rgb_pil(img_obj.copy())


def patchify_image_np(
    resized_rgb: Image.Image | np.ndarray,
    patch_size: int = PATCH_SIZE,
    merge_size: int = SPATIAL_MERGE_SIZE,
    temporal_patch_size: int = TEMPORAL_PATCH_SIZE,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Patchify a resized RGB image into ``(grid_h * grid_w, 1536)`` float32 tokens.

    Matches ``Qwen2VLImageProcessorFast`` to float32 machine epsilon.
    """
    arr = np.asarray(resized_rgb, dtype=np.float32)
    h_bar, w_bar, c = arr.shape
    if c != 3:
        raise ValueError(f"Expected 3 RGB channels, got shape {arr.shape}")
    factor = patch_size * merge_size
    if h_bar % factor != 0 or w_bar % factor != 0:
        raise ValueError(f"Resized image {(h_bar, w_bar)} must be divisible by {factor}")

    # (x / 255 - 0.5) / 0.5
    norm = (arr * np.float32(1.0 / 255.0) - np.float32(0.5)) / np.float32(0.5)
    chw = norm.transpose(2, 0, 1)  # (3, H, W)
    grid_h = h_bar // patch_size
    grid_w = w_bar // patch_size

    patches = chw.reshape(
        3,
        grid_h // merge_size,
        merge_size,
        patch_size,
        grid_w // merge_size,
        merge_size,
        patch_size,
    ).transpose(1, 4, 2, 5, 0, 3, 6)
    patches_t = np.repeat(patches[:, :, :, :, :, None, :, :], temporal_patch_size, axis=5)
    flat = patches_t.reshape(grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size)
    return np.ascontiguousarray(flat, dtype=np.float32), (1, grid_h, grid_w)


def preprocess_image_pil(
    image: Image.Image | np.ndarray | str | Path,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    resized_hw: tuple[int, int] | None = None,
) -> tuple[np.ndarray, tuple[int, int, int], tuple[int, int]]:
    """Resize and patchify one image, returning ``(pixel_values, (1, grid_h, grid_w), (ori_w, ori_h))``."""
    rgb = open_rgb_image(image)
    ori_w, ori_h = rgb.size
    if resized_hw is not None:
        h_bar, w_bar = smart_resize(
            resized_hw[0], resized_hw[1], factor=PATCH_FACTOR, min_pixels=PATCH_FACTOR**2
        )
    else:
        h_bar, w_bar = smart_resize(
            ori_h, ori_w, factor=PATCH_FACTOR, min_pixels=min_pixels, max_pixels=max_pixels
        )
    if (w_bar, h_bar) != rgb.size:
        resized = rgb.resize((w_bar, h_bar), resample=Image.Resampling.BICUBIC)
    else:
        resized = rgb
    pixel_values, grid_thw = patchify_image_np(resized)
    return pixel_values, grid_thw, (ori_w, ori_h)


def calculate_video_timestamps(
    num_frames: int,
    fps: float = 2.0,
    frame_indices: Sequence[int] | None = None,
    temporal_patch_size: int = TEMPORAL_PATCH_SIZE,
) -> list[float]:
    """Compute per-temporal-patch timestamps matching ``Qwen3VLProcessor._calculate_timestamps``."""
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    indices = list(frame_indices) if frame_indices is not None else list(range(num_frames))
    if not indices:
        raise ValueError("Video must contain at least 1 frame")
    rem = len(indices) % temporal_patch_size
    if rem != 0:
        indices.extend([indices[-1]] * (temporal_patch_size - rem))
    raw_ts = [idx / float(fps) for idx in indices]
    return [
        (raw_ts[i] + raw_ts[i + temporal_patch_size - 1]) * 0.5
        for i in range(0, len(raw_ts), temporal_patch_size)
    ]


def patchify_video_np(
    frames: Sequence[Image.Image | np.ndarray | str | Path],
    fps: float = 2.0,
    frame_indices: Sequence[int] | None = None,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    resized_hw: tuple[int, int] | None = None,
    patch_size: int = PATCH_SIZE,
    merge_size: int = SPATIAL_MERGE_SIZE,
    temporal_patch_size: int = TEMPORAL_PATCH_SIZE,
) -> tuple[np.ndarray, tuple[int, int, int], list[float], tuple[int, int]]:
    """Resize and patchify video frames into ``(grid_t, grid_h * grid_w, 1536)`` float32 tokens.

    Returns:
        ``(video_pixel_values, (grid_t, grid_h, grid_w), timestamps, (ori_w, ori_h))`` where
        ``video_pixel_values`` has shape ``(grid_t, grid_h * grid_w, 1536)`` so each temporal
        pair is attended independently inside ``Qwen3VLVisionEncoder`` (matching Qwen3-VL ``cu_seqlens``).
    """
    if len(frames) == 0:
        raise ValueError("frames must be non-empty")
    pil_frames = [open_rgb_image(f) for f in frames]
    ori_w, ori_h = pil_frames[0].size

    factor = patch_size * merge_size
    vid_min_px = min_pixels if min_pixels is not None else (VIDEO_MIN_TOKEN_NUM * factor * factor)
    vid_max_px = max_pixels if max_pixels is not None else (VIDEO_MAX_TOKEN_NUM * factor * factor)
    if resized_hw is not None:
        h_bar, w_bar = smart_resize(
            resized_hw[0], resized_hw[1], factor=factor, min_pixels=factor**2
        )
    else:
        h_bar, w_bar = smart_resize(
            ori_h, ori_w, factor=factor, min_pixels=vid_min_px, max_pixels=vid_max_px
        )

    resized_list = [
        f.resize((w_bar, h_bar), resample=Image.Resampling.BICUBIC)
        if f.size != (w_bar, h_bar)
        else f
        for f in pil_frames
    ]
    num_raw = len(resized_list)
    pad = (-num_raw) % temporal_patch_size
    if pad:
        resized_list.extend([resized_list[-1]] * pad)

    num_frames = len(resized_list)
    grid_t = num_frames // temporal_patch_size
    grid_h = h_bar // patch_size
    grid_w = w_bar // patch_size

    # Stack to (T, 3, H, W) normalized in [-1, 1]
    stacked = np.stack([np.asarray(im, dtype=np.float32) for im in resized_list], axis=0)
    norm = (stacked * np.float32(1.0 / 255.0) - np.float32(0.5)) / np.float32(0.5)
    tchw = norm.transpose(0, 3, 1, 2)

    patches = tchw.reshape(
        grid_t,
        temporal_patch_size,
        3,
        grid_h // merge_size,
        merge_size,
        patch_size,
        grid_w // merge_size,
        merge_size,
        patch_size,
    ).transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    flat = patches.reshape(
        grid_t, grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size
    )
    timestamps = calculate_video_timestamps(
        num_raw, fps=fps, frame_indices=frame_indices, temporal_patch_size=temporal_patch_size
    )
    return (
        np.ascontiguousarray(flat, dtype=np.float32),
        (grid_t, grid_h, grid_w),
        timestamps,
        (ori_w, ori_h),
    )


def _interp_axis_taps_np(index: np.ndarray, size: int, side: int) -> tuple[np.ndarray, np.ndarray]:
    """NumPy equivalent of HF bilinear ``align_corners=True`` axis taps."""
    src = index.astype(np.float32) * (side - 1) / max(size - 1, 1)
    floor = np.floor(src)
    offsets = np.array([0, 1], dtype=np.int32)
    taps = np.clip(floor.astype(np.int32)[:, None] + offsets[None, :], 0, side - 1)
    dist = np.abs(src[:, None] - floor[:, None] - offsets[None, :].astype(np.float32))
    weights = np.clip(1.0 - dist, 0.0, None)
    return taps, weights


def precompute_vision_grid_arrays(
    grid_h: int,
    grid_w: int,
    num_position_embeddings: int = 2304,
    spatial_merge_size: int = SPATIAL_MERGE_SIZE,
) -> dict[str, np.ndarray]:
    """Precompute bilinear pos-embed gather tables and 2D RoPE coords for ``(grid_h, grid_w)``."""
    side = round(math.sqrt(num_position_embeddings))
    merge = spatial_merge_size
    n_patches = grid_h * grid_w
    within = np.arange(n_patches, dtype=np.int32)

    blocks_w = grid_w // merge
    in_col = within % merge
    in_row = (within // merge) % merge
    block_col = (within // (merge * merge)) % blocks_w
    block_row = within // (merge * merge * blocks_w)
    row = block_row * merge + in_row
    col = block_col * merge + in_col

    h_taps, h_w = _interp_axis_taps_np(row, grid_h, side)
    w_taps, w_w = _interp_axis_taps_np(col, grid_w, side)
    interp_indices = (
        (h_taps[:, :, None] * side + w_taps[:, None, :]).reshape(-1, 4).astype(np.int32)
    )
    interp_weights = (h_w[:, :, None] * w_w[:, None, :]).reshape(-1, 4).astype(np.float32)
    vision_pos_ids = np.stack([row, col], axis=-1).astype(np.int32)
    return {
        "interp_indices": interp_indices,
        "interp_weights": interp_weights,
        "vision_pos_ids": vision_pos_ids,
    }


def compute_mrope_position_ids(
    input_ids: np.ndarray,
    attention_mask: np.ndarray | None = None,
    image_grid_thw: Sequence[tuple[int, int, int]] | np.ndarray | None = None,
    video_grid_thw: Sequence[tuple[int, int, int]] | np.ndarray | None = None,
    image_token_id: int = IMAGE_TOKEN_ID,
    video_token_id: int = VIDEO_TOKEN_ID,
    spatial_merge_size: int = SPATIAL_MERGE_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy Qwen3-VL 3D M-RoPE ``position_ids`` ``(3, B, S)`` and ``rope_deltas`` ``(B,)``.

    Bit-for-bit identical to ``Qwen3VLModel.get_rope_index`` across arbitrary mixtures of
    text, ``<object>``, image, and timestamp-separated video blocks, with right-padding support.
    """
    ids_2d = input_ids[None, :] if input_ids.ndim == 1 else input_ids
    bsz, seq_len = ids_2d.shape
    mask_2d = (
        np.ones((bsz, seq_len), dtype=bool)
        if attention_mask is None
        else (attention_mask[None, :] if attention_mask.ndim == 1 else attention_mask).astype(bool)
    )

    img_grids: list[tuple[int, int, int]] = []
    if image_grid_thw is not None:
        arr_img = np.asarray(image_grid_thw, dtype=np.int32).reshape(-1, 3)
        img_grids = [(int(r[0]), int(r[1]), int(r[2])) for r in arr_img]

    vid_grids: list[tuple[int, int, int]] = []
    if video_grid_thw is not None:
        arr_vid = np.asarray(video_grid_thw, dtype=np.int32).reshape(-1, 3)
        # Qwen3-VL splits each video (T, H, W) into T timestamp-separated (1, H, W) blocks.
        for r in arr_vid:
            for _ in range(int(r[0])):
                vid_grids.append((1, int(r[1]), int(r[2])))

    img_iter = iter(img_grids)
    vid_iter = iter(vid_grids)

    position_ids = np.zeros((3, bsz, seq_len), dtype=np.int32)
    rope_deltas = np.zeros((bsz,), dtype=np.int32)

    for b in range(bsz):
        valid_mask = mask_2d[b]
        cur_ids = ids_2d[b, valid_mask]
        if cur_ids.size == 0:
            continue

        # Modality types: 0 = text / <object>, 1 = image, 2 = video
        mod_types = np.zeros(cur_ids.shape[0], dtype=np.int32)
        mod_types[cur_ids == image_token_id] = 1
        mod_types[cur_ids == video_token_id] = 2

        current_pos = 0
        pos_chunks: list[np.ndarray] = []
        for modality, grp in itertools.groupby(enumerate(mod_types.tolist()), key=lambda x: x[1]):
            grp_list = list(grp)
            seg_len = grp_list[-1][0] - grp_list[0][0] + 1
            if modality == 0:
                t_pos = np.arange(seg_len, dtype=np.int32) + current_pos
                pos_chunks.append(np.broadcast_to(t_pos[None, :], (3, seg_len)))
                current_pos += seg_len
            else:
                g_t, g_h, g_w = next(img_iter if modality == 1 else vid_iter)
                llm_t = g_t
                llm_h = g_h // spatial_merge_size
                llm_w = g_w // spatial_merge_size
                expected = llm_t * llm_h * llm_w
                if seg_len != expected:
                    raise ValueError(
                        f"Vision token count mismatch for modality={modality}: got {seg_len}, expected {expected}"
                    )
                t_axis = np.arange(llm_t, dtype=np.int32) + current_pos
                h_axis = np.arange(llm_h, dtype=np.int32) + current_pos
                w_axis = np.arange(llm_w, dtype=np.int32) + current_pos
                tg, hg, wg = np.meshgrid(t_axis, h_axis, w_axis, indexing="ij")
                pos_chunks.append(np.stack([tg, hg, wg], axis=0).reshape(3, -1))
                current_pos += max(llm_h, llm_w)

        llm_pos = np.concatenate(pos_chunks, axis=1)
        position_ids[:, b, valid_mask] = llm_pos
        rope_deltas[b] = int(llm_pos.max()) + 1 - int(cur_ids.shape[0])

    return position_ids, rope_deltas


def format_referring_prompt(
    query: str,
    num_image_tokens: int,
    num_proposals: int,
    caption: str | None = None,
    system_prompt: str | None = None,
) -> str:
    """Build exact Qwen3-VL ChatML prompt for ``WeDetect-Ref`` Stage 3 referring detection."""
    if caption is not None:
        user_text = f'Please detect the "{query}" described in the caption "{caption}" in the image'
    else:
        user_text = f'Please detect the "{query}" in the image'
    parts: list[str] = []
    if system_prompt:
        parts.append(f"<|im_start|>system\n{system_prompt}<|im_end|>\n")
    vision_str = "<|vision_start|>" + ("<|image_pad|>" * num_image_tokens) + "<|vision_end|>"
    proposal_str = "<object>" * num_proposals
    parts.append(
        f"<|im_start|>user\n{vision_str}{user_text}<|im_end|>\n"
        f"<|im_start|>assistant\n{proposal_str}<|im_end|>\n"
    )
    return "".join(parts)


def format_generative_prompt(
    user_prompt: str,
    num_image_tokens: int = 0,
    video_frame_tokens: int = 0,
    video_timestamps: Sequence[int | float] | None = None,
    assistant_response: str | None = None,
    system_prompt: str | None = None,
) -> str:
    """Build Qwen3-VL ChatML prompt for generative region VLM (``qwen3vl_grounding.py`` / Stage 1-2 SFT)."""
    clean_user = user_prompt.replace("<image>\n", "").replace("<video>\n", "")
    vision_prefix = ""
    if num_image_tokens > 0:
        vision_prefix += (
            "<|vision_start|>" + ("<|image_pad|>" * num_image_tokens) + "<|vision_end|>"
        )
    if video_frame_tokens > 0 and video_timestamps:
        for ts in video_timestamps:
            vision_prefix += (
                f"<{ts:.1f} seconds><|vision_start|>"
                + ("<|video_pad|>" * video_frame_tokens)
                + "<|vision_end|>"
            )
    parts: list[str] = []
    if system_prompt:
        parts.append(f"<|im_start|>system\n{system_prompt}<|im_end|>\n")
    parts.append(
        f"<|im_start|>user\n{vision_prefix}{clean_user}<|im_end|>\n<|im_start|>assistant\n"
    )
    if assistant_response is not None:
        parts.append(f"{assistant_response}<|im_end|>\n")
    return "".join(parts)


def _select_bucket(required: int, buckets: Sequence[int], align: int = 32) -> int:
    for b in buckets:
        if b >= required:
            return b
    return math.ceil(required / align) * align


def prepare_ref_inputs(
    image: Image.Image | np.ndarray | str | Path | None = None,
    proposals_xyxy: np.ndarray | Sequence[Sequence[int | float]] | None = None,
    query: str = "",
    *,
    caption: str | None = None,
    mode: Literal["referring", "generative"] = "referring",
    assistant_response: str | None = None,
    system_prompt: str | None = None,
    video_frames: Sequence[Image.Image | np.ndarray | str | Path] | None = None,
    video_fps: float = 2.0,
    pixel_values: np.ndarray | None = None,
    grid_thw: tuple[int, int, int] | None = None,
    ori_wh: tuple[int, int] | None = None,
    resized_hw: tuple[int, int] | None = None,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    pad_proposals_to: int | Literal["auto"] | None = "auto",
    pad_seq_to: int | Literal["auto"] | None = "auto",
    tokenizer_path: str | None = None,
) -> dict[str, Any]:
    """Prepare static-bucketed NumPy inputs for ``WeDetectRefModel`` (Referring & Generative, Image & Video).

    Invariants guaranteed:
    1. Zero ``torch`` / ``transformers`` dependencies.
    2. Empty proposals (``R == 0``) use a dummy full-image box ``[0, 0, ori_w, ori_h]`` with
       ``proposal_valid_mask[:] = False`` matching upstream ``qwen3vl_referring.py:213-216``.
    3. Dummy padded proposal indices ``R .. R_pad - 1`` are routed to reserved right-padding
       token slots where ``attention_mask == False`` (and strictly after all active tokens),
       so real token hidden states ``0 .. valid_seq_len - 1`` are 100% invariant to ``R_pad``
       and ``S_pad`` while compiling to a single XLA trace per bucket!
    """
    tok = load_qwen3_vl_tokenizer(tokenizer_path)

    # 1. Image and/or Video vision preprocessing
    has_image = image is not None or pixel_values is not None
    has_video = video_frames is not None
    if not has_image and not has_video:
        raise ValueError("Provide at least one of `image`, `pixel_values`, or `video_frames`.")

    img_pv: np.ndarray | None = None
    img_thw: tuple[int, int, int] | None = None
    img_vg: dict[str, np.ndarray] | None = None
    num_image_tokens = 0
    grid_hm = 0
    grid_wm = 0
    resolved_ori_wh = (1, 1)

    if has_image:
        if pixel_values is not None:
            if grid_thw is None or ori_wh is None:
                raise ValueError(
                    "`grid_thw` and `ori_wh` are required when `pixel_values` is provided."
                )
            img_pv = np.asarray(pixel_values, dtype=np.float32)
            img_thw = grid_thw
            resolved_ori_wh = ori_wh
        else:
            assert image is not None
            img_pv, img_thw, resolved_ori_wh = preprocess_image_pil(
                image, min_pixels=min_pixels, max_pixels=max_pixels, resized_hw=resized_hw
            )
        grid_hm = img_thw[1] // SPATIAL_MERGE_SIZE
        grid_wm = img_thw[2] // SPATIAL_MERGE_SIZE
        num_image_tokens = grid_hm * grid_wm
        img_vg = precompute_vision_grid_arrays(img_thw[1], img_thw[2])

    vid_pv: np.ndarray | None = None
    vid_thw: tuple[int, int, int] | None = None
    vid_vg: dict[str, np.ndarray] | None = None
    vid_timestamps: list[float] | None = None
    video_frame_tokens = 0
    if has_video:
        assert video_frames is not None
        vid_pv, vid_thw, vid_timestamps, vid_ori_wh = patchify_video_np(
            video_frames,
            fps=video_fps,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            resized_hw=resized_hw,
        )
        if not has_image:
            resolved_ori_wh = vid_ori_wh
        video_frame_tokens = (vid_thw[1] // SPATIAL_MERGE_SIZE) * (vid_thw[2] // SPATIAL_MERGE_SIZE)
        vid_vg = precompute_vision_grid_arrays(vid_thw[1], vid_thw[2])

    # 2. Proposals & proposal bucket padding
    if proposals_xyxy is None:
        raw_boxes = np.zeros((0, 4), dtype=np.float32)
    else:
        raw_boxes = np.asarray(proposals_xyxy, dtype=np.float32).reshape(-1, 4)
    num_valid_proposals = raw_boxes.shape[0]

    if pad_proposals_to is None:
        r_pad = max(1, num_valid_proposals)
    elif pad_proposals_to == "auto":
        r_pad = _select_bucket(max(1, num_valid_proposals), PROPOSAL_BUCKETS, align=32)
    else:
        if pad_proposals_to < max(1, num_valid_proposals):
            raise ValueError(
                f"pad_proposals_to={pad_proposals_to} < num_valid_proposals={num_valid_proposals}"
            )
        r_pad = pad_proposals_to

    full_box = np.array(
        [0.0, 0.0, float(resolved_ori_wh[0]), float(resolved_ori_wh[1])], dtype=np.float32
    )
    bboxes_padded = np.broadcast_to(full_box[None, :], (r_pad, 4)).copy()
    proposal_valid_mask = np.zeros((r_pad,), dtype=bool)
    if num_valid_proposals > 0:
        bboxes_padded[:num_valid_proposals] = raw_boxes
        proposal_valid_mask[:num_valid_proposals] = True

    # 3. Prompt construction & tokenization
    if mode == "referring":
        if not has_image:
            raise ValueError("Referring grounding mode requires an image input.")
        prompt_text = format_referring_prompt(
            query=query,
            num_image_tokens=num_image_tokens,
            num_proposals=num_valid_proposals,
            caption=caption,
            system_prompt=system_prompt,
        )
    elif mode == "generative":
        prompt_text = format_generative_prompt(
            user_prompt=query,
            num_image_tokens=num_image_tokens,
            video_frame_tokens=video_frame_tokens,
            video_timestamps=vid_timestamps,
            assistant_response=assistant_response,
            system_prompt=system_prompt,
        )
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    raw_ids = np.asarray(tok.encode(prompt_text, add_special_tokens=False).ids, dtype=np.int32)
    valid_seq_len = raw_ids.shape[0]

    real_obj_locs = np.nonzero(raw_ids == OBJECT_TOKEN_ID)[0].astype(np.int32)
    if real_obj_locs.shape[0] != num_valid_proposals:
        raise ValueError(
            f"Prompt contains {real_obj_locs.shape[0]} `<object>` tokens, "
            f"but `proposals_xyxy` has {num_valid_proposals} boxes."
        )

    num_dummy_obj = r_pad - num_valid_proposals
    min_seq_needed = valid_seq_len + num_dummy_obj
    if pad_seq_to is None:
        s_pad = min_seq_needed
    elif pad_seq_to == "auto":
        s_pad = _select_bucket(min_seq_needed, SEQ_BUCKETS, align=128)
    else:
        if pad_seq_to < min_seq_needed:
            raise ValueError(
                f"pad_seq_to={pad_seq_to} < valid_seq_len ({valid_seq_len}) + dummy_proposals ({num_dummy_obj})"
            )
        s_pad = pad_seq_to

    input_ids = np.full((1, s_pad), PAD_TOKEN_ID, dtype=np.int32)
    input_ids[0, :valid_seq_len] = raw_ids
    attention_mask = np.zeros((1, s_pad), dtype=bool)
    attention_mask[0, :valid_seq_len] = True

    # Dummy proposal scatter targets live exclusively in the right-padded tail [s_pad - num_dummy_obj : s_pad]
    # where attention_mask == False and position >= valid_seq_len.
    object_token_indices = np.empty((r_pad,), dtype=np.int32)
    if num_valid_proposals > 0:
        object_token_indices[:num_valid_proposals] = real_obj_locs
    if num_dummy_obj > 0:
        object_token_indices[num_valid_proposals:] = np.arange(
            s_pad - num_dummy_obj, s_pad, dtype=np.int32
        )

    image_token_indices = (
        np.nonzero(raw_ids == IMAGE_TOKEN_ID)[0].astype(np.int32)
        if has_image
        else np.zeros((0,), dtype=np.int32)
    )
    video_token_indices = (
        np.nonzero(raw_ids == VIDEO_TOKEN_ID)[0].astype(np.int32)
        if has_video
        else np.zeros((0,), dtype=np.int32)
    )

    text_pos_ids, rope_deltas = compute_mrope_position_ids(
        input_ids,
        attention_mask=attention_mask,
        image_grid_thw=[img_thw] if img_thw is not None else None,
        video_grid_thw=[vid_thw] if vid_thw is not None else None,
    )

    out: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "text_pos_ids": text_pos_ids,
        "rope_delta": np.asarray(rope_deltas[0], dtype=np.int32),
        "valid_seq_len": np.asarray(valid_seq_len, dtype=np.int32),
        "bboxes": bboxes_padded,
        "proposal_valid_mask": proposal_valid_mask,
        "ori_wh": np.asarray(
            [float(resolved_ori_wh[0]), float(resolved_ori_wh[1])], dtype=np.float32
        ),
        "image_token_indices": image_token_indices,
        "video_token_indices": video_token_indices,
        "object_token_indices": object_token_indices,
        "grid_hm": grid_hm,
        "grid_wm": grid_wm,
        "num_valid_proposals": num_valid_proposals,
    }
    if img_pv is not None and img_vg is not None and img_thw is not None:
        out["pixel_values"] = img_pv
        out["image_grid_thw"] = np.asarray(img_thw, dtype=np.int32)
        out["interp_indices"] = img_vg["interp_indices"]
        out["interp_weights"] = img_vg["interp_weights"]
        out["vision_pos_ids"] = img_vg["vision_pos_ids"]
    if vid_pv is not None and vid_vg is not None and vid_thw is not None:
        out["video_pixel_values"] = vid_pv
        out["video_grid_thw"] = np.asarray(vid_thw, dtype=np.int32)
        out["video_interp_indices"] = vid_vg["interp_indices"]
        out["video_interp_weights"] = vid_vg["interp_weights"]
        out["video_pos_ids"] = vid_vg["vision_pos_ids"]
        out["video_timestamps"] = vid_timestamps
    return out
