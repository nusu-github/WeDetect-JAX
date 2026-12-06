"""WeDetect-Ref models (Qwen3-VL + multi-scale DeepStack RoIAlign + REC head) in Flax NNX.

Implements both:
- :class:`WeDetectRef` (Stage 3 / Inference REC classifier with ``out_proj: Linear(D, 1)``),
  matching ``wedetect_ref/models/qwen3vl_referring.py``.
- :class:`WeDetectRefGrounding` (Stage 1 & 2 autoregressive SFT model with ``lm_head``),
  matching ``wedetect_ref/models/qwen3vl_grounding.py``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.core import Tracer

from wedetect_jax.ref._llm import (
    Qwen3VLTextModel,
    compute_mrope_position_ids,
    masked_scatter_tokens,
)
from wedetect_jax.ref._roi_align import roi_align
from wedetect_jax.ref._vision import Qwen3VLVisionModel

if TYPE_CHECKING:
    from collections.abc import Sequence

    from wedetect_jax.ref._config import WeDetectRefConfig

_DEFAULT_DTYPE: jnp.dtype = jnp.dtype(jnp.float32)

# Upstream Qwen3VLModelGrounding switches object_vision_projector from flattened 7x7*D
# projection to spatial mean pooling only when hidden_size > 4000 (so 2B and 4B flatten).
_SPATIAL_MEAN_HIDDEN_THRESHOLD = 4000


class WeDetectRefOutput(NamedTuple):
    """Output bundle of :class:`WeDetectRef` (Stage 3 / inference REC classifier).

    Attributes:
        logits: Per-token referring classification logits of shape ``(B, S, 1)``.
        probs: Sigmoid probabilities ``sigmoid(logits)`` of shape ``(B, S, 1)``.
        hidden_states: Final LLM hidden states of shape ``(B, S, D)``.
    """

    logits: jax.Array
    probs: jax.Array
    hidden_states: jax.Array


class WeDetectRefGroundingOutput(NamedTuple):
    """Output bundle of :class:`WeDetectRefGrounding` (Stage 1 / 2 SFT model).

    Attributes:
        logits: Vocabulary logits of shape ``(B, S, vocab_size)``.
        hidden_states: Final LLM hidden states of shape ``(B, S, D)``.
    """

    logits: jax.Array
    hidden_states: jax.Array


def box_xyxy_to_cxcywh(boxes: jax.Array) -> jax.Array:
    """Convert ``(..., 4)`` ``[x1, y1, x2, y2]`` boxes to ``[cx, cy, w, h]``."""
    x0 = boxes[..., 0]
    y0 = boxes[..., 1]
    x1 = boxes[..., 2]
    y1 = boxes[..., 3]
    return jnp.stack(((x0 + x1) * 0.5, (y0 + y1) * 0.5, x1 - x0, y1 - y0), axis=-1)


def gen_sineembed_for_position(
    pos_tensor: jax.Array,
    num_pos_feats: int,
    *,
    temperature: float = 10_000.0,
) -> jax.Array:
    """Generate 2D or 4D sinusoidal positional embeddings matching ``qwen3vl_referring.py``.

    Uses ``scale = 2 * pi`` and ``temperature = 10000``, concatenating coordinates in
    upstream's exact order:
    - 2D ``(N, 2)`` ``[x, y]`` -> ``cat(pos_y, pos_x)`` of shape ``(N, num_pos_feats)``.
    - 4D ``(N, 4)`` ``[cx, cy, w, h]`` -> ``cat(pos_y, pos_x, pos_w, pos_h)`` of shape
      ``(N, num_pos_feats)``.

    Args:
        pos_tensor: ``(N, 2)`` or ``(N, 4)`` float coordinates.
        num_pos_feats: Total output embedding dimension ``D`` (must be divisible by
            ``pos_tensor.shape[-1]`` and produce an even per-axis dimension).
        temperature: Sinusoidal base temperature (``10000.0``).

    Returns:
        Sinusoidal embeddings of shape ``(N, num_pos_feats)`` matching ``pos_tensor.dtype``.

    Raises:
        ValueError: If ``pos_tensor.ndim != 2``, last dim is not 2 or 4, or ``num_pos_feats``
            is not cleanly divisible into even per-axis bands.
    """
    if pos_tensor.ndim != 2:
        msg = f"pos_tensor must be 2D (N, 2) or (N, 4), got shape {pos_tensor.shape}."
        raise ValueError(msg)
    num_coords = pos_tensor.shape[-1]
    if num_coords not in (2, 4):
        msg = f"Unknown pos_tensor shape(-1): {num_coords}; expected 2 or 4."
        raise ValueError(msg)
    if num_pos_feats % num_coords != 0:
        msg = (
            f"num_pos_feats ({num_pos_feats}) must be divisible by "
            f"pos_tensor.shape[-1] ({num_coords})."
        )
        raise ValueError(msg)

    dim = num_pos_feats // num_coords
    if dim % 2 != 0:
        msg = f"Per-coordinate embedding dim ({dim}) must be even."
        raise ValueError(msg)

    orig_dtype = pos_tensor.dtype
    pos_f32 = pos_tensor.astype(jnp.float32)
    scale = 2.0 * math.pi
    dim_idx = jnp.arange(dim, dtype=jnp.float32)
    dim_t = temperature ** (2.0 * jnp.floor(dim_idx / 2.0) / float(dim))

    def _encode_axis(coord: jax.Array) -> jax.Array:
        angles = (coord * scale)[:, None] / dim_t[None, :]
        interleaved = jnp.stack((jnp.sin(angles[:, 0::2]), jnp.cos(angles[:, 1::2])), axis=2)
        return interleaved.reshape(coord.shape[0], dim)

    pos_x = _encode_axis(pos_f32[:, 0])
    pos_y = _encode_axis(pos_f32[:, 1])
    if num_coords == 2:
        out = jnp.concatenate((pos_y, pos_x), axis=1)
    else:
        pos_w = _encode_axis(pos_f32[:, 2])
        pos_h = _encode_axis(pos_f32[:, 3])
        out = jnp.concatenate((pos_y, pos_x, pos_w, pos_h), axis=1)
    return out.astype(orig_dtype)


def _generate_image_grid_coordinates(height: int, width: int) -> jax.Array:
    """Generate ``(H * W, 2)`` ``[x, y]`` coords matching ``generate_coordinate(...) + 0.5``."""
    x_range = jnp.arange(width, dtype=jnp.float32) / float(width)
    y_range = jnp.arange(height, dtype=jnp.float32) / float(height)
    y_grid, x_grid = jnp.meshgrid(y_range, x_range, indexing="ij")
    coords = jnp.stack((x_grid, y_grid), axis=-1) + 0.5
    return coords.reshape(height * width, 2)


def _extract_static_grid_thw(
    image_grid_thw: tuple[int, int, int] | Sequence[tuple[int, int, int]] | np.ndarray | jax.Array,
    batch_size: int,
) -> tuple[tuple[int, int, int], jax.Array]:
    """Extract uniform static ``(T, H_grid, W_grid)`` ints and ``(B, 3)`` int32 array.

    Raises:
        ValueError: If ``image_grid_thw`` is a traced JAX array inside JIT or has
            non-uniform grids across a single batched forward call.
    """
    if isinstance(image_grid_thw, Tracer):
        msg = (
            "image_grid_thw determines static spatial feature-map shapes for DeepStack "
            "upsampling and RoIAlign; pass it as a static tuple (e.g. (1, H_grid, W_grid)) "
            "or mark image_grid_thw in static_argnames under jit."
        )
        raise ValueError(msg)

    arr = np.asarray(image_grid_thw, dtype=np.int32)
    if arr.ndim == 1:
        if arr.shape != (3,):
            msg = f"1D image_grid_thw must have shape (3,), got {arr.shape}."
            raise ValueError(msg)
        thw = (int(arr[0]), int(arr[1]), int(arr[2]))
        grid_b3 = jnp.broadcast_to(jnp.asarray(thw, dtype=jnp.int32)[None, :], (batch_size, 3))
        return thw, grid_b3

    if arr.ndim == 2 and arr.shape[1] == 3:
        if arr.shape[0] not in (1, batch_size):
            msg = (
                f"image_grid_thw first dim ({arr.shape[0]}) must be 1 or match "
                f"batch_size ({batch_size})."
            )
            raise ValueError(msg)
        if not np.all(arr == arr[0:1]):
            msg = (
                "Batched WeDetect-Ref forward requires uniform image_grid_thw across the batch "
                f"for static-shape JIT execution; got {arr.tolist()}."
            )
            raise ValueError(msg)
        thw = (int(arr[0, 0]), int(arr[0, 1]), int(arr[0, 2]))
        grid_b3 = jnp.broadcast_to(jnp.asarray(thw, dtype=jnp.int32)[None, :], (batch_size, 3))
        return thw, grid_b3

    msg = f"Expected image_grid_thw of shape (3,) or (B, 3), got {arr.shape}."
    raise ValueError(msg)


class MLP2xGELU(nnx.Module):
    """Two-layer exact-GELU MLP (``mlp2x_gelu``) used for position and RoI projectors."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        zero_init_last: bool = False,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        param_dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        self.fc1 = nnx.Linear(
            in_features,
            out_features,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        if zero_init_last:
            self.fc2 = nnx.Linear(
                out_features,
                out_features,
                use_bias=True,
                kernel_init=nnx.initializers.zeros,
                bias_init=nnx.initializers.zeros,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
        else:
            self.fc2 = nnx.Linear(
                out_features,
                out_features,
                use_bias=True,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.fc2(jax.nn.gelu(self.fc1(x), approximate=False))


class WeDetectRefBackbone(nnx.Module):
    """Core Qwen3-VL + DeepStack multi-scale RoIAlign backbone (``Qwen3VLModelGrounding``).

    Attribute names mirror the HuggingFace checkpoint hierarchy under ``model.*``
    (``visual``, ``language_model``, ``first_scale_conv1``, ``first_scale_norm``,
    ``first_scale_conv2``, ``second_scale_conv``, ``merge``, ``image_pos_projector``,
    ``object_vision_projector``, ``object_pos_projector``).
    """

    def __init__(self, config: WeDetectRefConfig, *, rngs: nnx.Rngs) -> None:
        self.config = config
        hidden_size = config.text_config.hidden_size
        roi_size = config.roi_output_size
        dtype = jnp.dtype(config.dtype)
        param_dtype = jnp.dtype(config.param_dtype)

        self.visual = Qwen3VLVisionModel(config.vision_config, rngs=rngs)
        self.language_model = Qwen3VLTextModel(config.text_config, rngs=rngs)

        # Zero-initialized residual projectors match upstream Qwen3VLModelGrounding init.
        self.image_pos_projector = MLP2xGELU(
            hidden_size,
            hidden_size,
            zero_init_last=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.object_pos_projector = MLP2xGELU(
            hidden_size,
            hidden_size,
            zero_init_last=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

        self.use_spatial_mean = hidden_size > _SPATIAL_MEAN_HIDDEN_THRESHOLD
        obj_in_dim = hidden_size if self.use_spatial_mean else hidden_size * roi_size * roi_size
        self.object_vision_projector = MLP2xGELU(
            obj_in_dim,
            hidden_size,
            zero_init_last=False,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

        # transpose_kernel=True + padding="VALID" matches PyTorch ConvTranspose2d(k=2, s=2)
        # bit-for-bit when loading PyTorch weight (in_c, out_c, 2, 2) via transpose(2, 3, 1, 0).
        self.second_scale_conv = nnx.ConvTranspose(
            in_features=hidden_size,
            out_features=hidden_size // 2,
            kernel_size=(2, 2),
            strides=(2, 2),
            padding="VALID",
            transpose_kernel=True,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.first_scale_conv1 = nnx.ConvTranspose(
            in_features=hidden_size,
            out_features=hidden_size // 2,
            kernel_size=(2, 2),
            strides=(2, 2),
            padding="VALID",
            transpose_kernel=True,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        # PyTorch nn.LayerNorm default epsilon is 1e-5 (unlike Qwen3-VL ViT's 1e-6).
        self.first_scale_norm = nnx.LayerNorm(
            hidden_size // 2,
            epsilon=1e-5,
            use_fast_variance=False,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.first_scale_conv2 = nnx.ConvTranspose(
            in_features=hidden_size // 2,
            out_features=hidden_size // 4,
            kernel_size=(2, 2),
            strides=(2, 2),
            padding="VALID",
            transpose_kernel=True,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        merged_roi_channels = (hidden_size // 4) + (hidden_size // 2) + hidden_size
        self.merge = nnx.Linear(
            merged_roi_channels,
            hidden_size,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def extract_visual_and_object_features(
        self,
        pixel_values: jax.Array,
        image_grid_thw: tuple[int, int, int]
        | Sequence[tuple[int, int, int]]
        | np.ndarray
        | jax.Array,
        bboxes: jax.Array | None,
        ori_shapes: jax.Array | None,
        *,
        batch_size: int,
    ) -> tuple[jax.Array, tuple[jax.Array, ...], jax.Array | None, jax.Array]:
        """Run ViT, upsample DeepStack scales, pool multi-scale RoIs, and add sine pos embeds.

        Args:
            pixel_values: ``(B * T * H_grid * W_grid, patch_dim)`` packed patch tensor.
            image_grid_thw: Static ``(T, H_grid, W_grid)`` or ``(B, 3)`` uniform grid.
            bboxes: Optional ``(B, M, 4)`` or ``(M, 4)`` proposal boxes in original image
                ``[x1, y1, x2, y2]`` coordinates.
            ori_shapes: Optional ``(B, 2)`` or ``(2,)`` original image ``(width, height)``.
            batch_size: Static batch size ``B``.

        Returns:
            Tuple ``(image_features, deepstack_embeds, object_features, grid_thw_b3)`` where:
            - ``image_features``: ``(B * T * H' * W', D)`` with 2D sine position embedding added.
            - ``deepstack_embeds``: tuple of raw DeepStack visual arrays for LLM injection.
            - ``object_features``: ``(B, M, D)`` RoI + 4D sine box embeddings (or ``None``).
            - ``grid_thw_b3``: ``(B, 3)`` int32 array for 3D M-RoPE computation.
        """
        thw, grid_b3 = _extract_static_grid_thw(image_grid_thw, batch_size)
        grid_t, grid_h, grid_w = thw
        merge_size = self.config.vision_config.spatial_merge_size
        if grid_h % merge_size != 0 or grid_w % merge_size != 0:
            msg = (
                f"image_grid_thw spatial dims {(grid_h, grid_w)} must be divisible by "
                f"spatial_merge_size ({merge_size})."
            )
            raise ValueError(msg)

        h_merged = grid_h // merge_size
        w_merged = grid_w // merge_size
        hidden_size = self.config.text_config.hidden_size
        stride = self.config.vision_config.patch_stride

        image_embeds, deepstack_embeds = self.visual(pixel_values, grid_b3)
        feat_dtype = image_embeds.dtype

        # Reshape into NHWC feature maps (B*T, H', W', D).
        scale3 = image_embeds.reshape(batch_size * grid_t, h_merged, w_merged, hidden_size)
        scale2_in = deepstack_embeds[-1].reshape(
            batch_size * grid_t, h_merged, w_merged, hidden_size
        )
        scale1_in = deepstack_embeds[-2].reshape(
            batch_size * grid_t, h_merged, w_merged, hidden_size
        )

        # 2D sinusoidal position embedding on stride-32 image grid (added to image_embeds).
        coords_2d = _generate_image_grid_coordinates(h_merged, w_merged)
        if grid_t > 1:
            coords_2d = jnp.tile(coords_2d, (grid_t, 1))
        img_pos = self.image_pos_projector(
            gen_sineembed_for_position(coords_2d.astype(feat_dtype), hidden_size)
        )
        img_pos_batched = jnp.tile(img_pos, (batch_size, 1))
        image_features = image_embeds + img_pos_batched

        if bboxes is None:
            return image_features, deepstack_embeds, None, grid_b3

        # Multi-scale DeepStack upsampling: stride 16 (scale2) and stride 8 (scale1).
        scale2 = self.second_scale_conv(scale2_in)
        scale1_mid = self.first_scale_conv1(scale1_in)
        scale1_mid = jax.nn.gelu(self.first_scale_norm(scale1_mid), approximate=False)
        scale1 = self.first_scale_conv2(scale1_mid)

        # Normalize proposal tensor shapes to (B, M, 4) and ori_shapes to (B, 2).
        boxes_bm4 = bboxes[None, :, :] if bboxes.ndim == 2 else bboxes
        if boxes_bm4.shape[0] != batch_size:
            msg = f"bboxes batch dim ({boxes_bm4.shape[0]}) must match batch_size ({batch_size})."
            raise ValueError(msg)
        num_proposals = boxes_bm4.shape[1]

        feat_w = float(w_merged * stride)
        feat_h = float(h_merged * stride)
        if ori_shapes is None:
            ori_b2 = jnp.broadcast_to(
                jnp.array([[feat_w, feat_h]], dtype=jnp.float32), (batch_size, 2)
            )
        else:
            ori_arr = jnp.asarray(ori_shapes, dtype=jnp.float32)
            ori_b2 = ori_arr[None, :] if ori_arr.ndim == 1 else ori_arr
            if ori_b2.shape != (batch_size, 2):
                msg = f"ori_shapes must have shape (B, 2) or (2,), got {ori_b2.shape}."
                raise ValueError(msg)

        # Match upstream: gt_bbox = bbox / ([ori_w, ori_h, ori_w, ori_h] / [W'*32, H'*32, ...])
        feat_whwh = jnp.array([feat_w, feat_h, feat_w, feat_h], dtype=jnp.float32)
        ori_whwh = jnp.stack((ori_b2[:, 0], ori_b2[:, 1], ori_b2[:, 0], ori_b2[:, 1]), axis=-1)
        scale_ratio = ori_whwh[:, None, :] / feat_whwh[None, None, :]
        gt_bboxes = boxes_bm4.astype(jnp.float32) / scale_ratio

        # Group temporal frames per image (images have T == 1; take first frame if T > 1).
        s1_b = scale1.reshape(batch_size, grid_t, 4 * h_merged, 4 * w_merged, hidden_size // 4)[
            :, 0
        ]
        s2_b = scale2.reshape(batch_size, grid_t, 2 * h_merged, 2 * w_merged, hidden_size // 2)[
            :, 0
        ]
        s3_b = scale3.reshape(batch_size, grid_t, h_merged, w_merged, hidden_size)[:, 0]

        roi_size = self.config.roi_output_size
        sr = self.config.roi_sampling_ratio
        aligned = self.config.roi_aligned

        # Scale factors relative to feature-aligned pixels (stride/4=8, stride/2=16, stride=32).
        scale_1 = 4.0 / float(stride)
        scale_2 = 2.0 / float(stride)
        scale_3 = 1.0 / float(stride)

        def _pool_image_rois(
            f1: jax.Array,
            f2: jax.Array,
            f3: jax.Array,
            boxes_m4: jax.Array,
        ) -> jax.Array:
            r1 = roi_align(
                f1[None].astype(jnp.float32),
                boxes_m4,
                output_size=roi_size,
                spatial_scale=scale_1,
                sampling_ratio=sr,
                aligned=aligned,
            ).astype(feat_dtype)
            r2 = roi_align(
                f2[None].astype(jnp.float32),
                boxes_m4,
                output_size=roi_size,
                spatial_scale=scale_2,
                sampling_ratio=sr,
                aligned=aligned,
            ).astype(feat_dtype)
            r3 = roi_align(
                f3[None].astype(jnp.float32),
                boxes_m4,
                output_size=roi_size,
                spatial_scale=scale_3,
                sampling_ratio=sr,
                aligned=aligned,
            ).astype(feat_dtype)
            # Concatenate along channel axis: (M, P, P, 1.75 * D) -> merge -> (M, P, P, D).
            return jnp.concatenate((r1, r2, r3), axis=-1)

        roi_concat = jax.vmap(_pool_image_rois)(s1_b, s2_b, s3_b, gt_bboxes)
        roi_merged = self.merge(roi_concat)  # (B, M, P, P, D)

        if self.use_spatial_mean:
            roi_vis = self.object_vision_projector(jnp.mean(roi_merged, axis=(2, 3)))
        else:
            roi_vis = self.object_vision_projector(
                roi_merged.reshape(batch_size, num_proposals, roi_size * roi_size * hidden_size)
            )

        # 4D sinusoidal box positional embedding added to pooled RoI features.
        box_cxcywh = box_xyxy_to_cxcywh(gt_bboxes) / feat_whwh[None, None, :]
        box_pos = self.object_pos_projector(
            gen_sineembed_for_position(
                box_cxcywh.reshape(batch_size * num_proposals, 4).astype(feat_dtype),
                hidden_size,
            )
        ).reshape(batch_size, num_proposals, hidden_size)

        object_features = roi_vis + box_pos
        return image_features, deepstack_embeds, object_features, grid_b3

    def __call__(
        self,
        input_ids: jax.Array,
        *,
        pixel_values: jax.Array | None = None,
        image_grid_thw: tuple[int, int, int]
        | Sequence[tuple[int, int, int]]
        | np.ndarray
        | jax.Array
        | None = None,
        bboxes: jax.Array | None = None,
        ori_shapes: jax.Array | None = None,
        attention_mask: jax.Array | None = None,
        position_ids: jax.Array | None = None,
    ) -> jax.Array:
        """Run multimodal Qwen3-VL + DeepStack RoIAlign forward pass.

        Args:
            input_ids: ``(B, S)`` token IDs containing ``image_token_id`` and ``object_token_id``
                placeholders.
            pixel_values: Optional packed image patches ``(N_patches, patch_dim)``.
            image_grid_thw: Static ``(T, H_grid, W_grid)`` or ``(B, 3)`` grid metadata.
            bboxes: Optional ``(B, M, 4)`` or ``(M, 4)`` proposal boxes in original image coords.
            ori_shapes: Optional ``(B, 2)`` or ``(2,)`` original ``(width, height)`` sizes.
            attention_mask: Optional ``(B, S)`` padding mask (1 = valid, 0 = pad).
            position_ids: Optional precomputed ``(3, B, S)`` or ``(B, S)`` M-RoPE positions.

        Returns:
            Final LLM hidden states of shape ``(B, S, D)``.
        """
        batch_size = input_ids.shape[0]
        inputs_embeds = self.language_model.embed_tokens(input_ids)

        visual_pos_masks: jax.Array | None = None
        deepstack_visual_embeds: tuple[jax.Array, ...] | None = None
        grid_b3: jax.Array | None = None

        if pixel_values is not None:
            if image_grid_thw is None:
                msg = "image_grid_thw must be provided whenever pixel_values is supplied."
                raise ValueError(msg)
            image_features, deepstack_embeds, object_features, grid_b3 = (
                self.extract_visual_and_object_features(
                    pixel_values,
                    image_grid_thw,
                    bboxes,
                    ori_shapes,
                    batch_size=batch_size,
                )
            )
            image_mask = input_ids == self.config.image_token_id
            inputs_embeds = masked_scatter_tokens(inputs_embeds, image_mask, image_features)
            visual_pos_masks = image_mask
            deepstack_visual_embeds = deepstack_embeds

            if object_features is not None:
                object_mask = input_ids == self.config.object_token_id
                inputs_embeds = masked_scatter_tokens(inputs_embeds, object_mask, object_features)

        if position_ids is None and grid_b3 is not None:
            position_ids, _ = compute_mrope_position_ids(
                input_ids,
                grid_b3,
                image_token_id=self.config.image_token_id,
                spatial_merge_size=self.config.vision_config.spatial_merge_size,
                attention_mask=attention_mask,
            )

        return self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
        )


class WeDetectRef(nnx.Module):
    """WeDetect-Ref Stage 3 / Inference Referring Expression Comprehension model.

    Runs a single non-autoregressive Qwen3-VL forward pass over visual tokens,
    query text, and ``<object>`` RoI tokens, classifying every proposal in parallel
    via ``out_proj: Linear(D, 1)`` (bias initialized to ``-log((1 - 0.01) / 0.01)``).

    Args:
        config: :class:`WeDetectRefConfig` (e.g. from :func:`wedetect_ref_2b_config`).
        rngs: Flax NNX random number generator state.
    """

    def __init__(self, config: WeDetectRefConfig, *, rngs: nnx.Rngs) -> None:
        self.config = config
        self.model = WeDetectRefBackbone(config, rngs=rngs)

        prior_prob = config.out_proj_prior_prob
        bias_value = -math.log((1.0 - prior_prob) / prior_prob)
        self.out_proj = nnx.Linear(
            config.text_config.hidden_size,
            1,
            use_bias=True,
            bias_init=nnx.initializers.constant(bias_value),
            dtype=jnp.dtype(config.dtype),
            param_dtype=jnp.dtype(config.param_dtype),
            rngs=rngs,
        )

    def __call__(
        self,
        input_ids: jax.Array,
        *,
        pixel_values: jax.Array | None = None,
        image_grid_thw: tuple[int, int, int]
        | Sequence[tuple[int, int, int]]
        | np.ndarray
        | jax.Array
        | None = None,
        bboxes: jax.Array | None = None,
        ori_shapes: jax.Array | None = None,
        attention_mask: jax.Array | None = None,
        position_ids: jax.Array | None = None,
    ) -> WeDetectRefOutput:
        """Compute per-token referring logits, sigmoid probabilities, and hidden states."""
        hidden_states = self.model(
            input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            bboxes=bboxes,
            ori_shapes=ori_shapes,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        logits = self.out_proj(hidden_states)
        probs = jax.nn.sigmoid(logits.astype(jnp.float32)).astype(logits.dtype)
        return WeDetectRefOutput(logits=logits, probs=probs, hidden_states=hidden_states)


class WeDetectRefGrounding(nnx.Module):
    """WeDetect-Ref Stage 1 & 2 autoregressive SFT grounding model with ``lm_head``.

    Shares the identical :class:`WeDetectRefBackbone` (ViT + DeepStack + RoIAlign +
    Qwen3-VL LLM) with :class:`WeDetectRef`, topped by a bias-free vocabulary projection
    ``lm_head: Linear(D, vocab_size, use_bias=False)``.

    Args:
        config: :class:`WeDetectRefConfig`.
        rngs: Flax NNX random number generator state.
    """

    def __init__(self, config: WeDetectRefConfig, *, rngs: nnx.Rngs) -> None:
        self.config = config
        self.model = WeDetectRefBackbone(config, rngs=rngs)
        self.lm_head = nnx.Linear(
            config.text_config.hidden_size,
            config.text_config.vocab_size,
            use_bias=False,
            dtype=jnp.dtype(config.dtype),
            param_dtype=jnp.dtype(config.param_dtype),
            rngs=rngs,
        )

    def __call__(
        self,
        input_ids: jax.Array,
        *,
        pixel_values: jax.Array | None = None,
        image_grid_thw: tuple[int, int, int]
        | Sequence[tuple[int, int, int]]
        | np.ndarray
        | jax.Array
        | None = None,
        bboxes: jax.Array | None = None,
        ori_shapes: jax.Array | None = None,
        attention_mask: jax.Array | None = None,
        position_ids: jax.Array | None = None,
    ) -> WeDetectRefGroundingOutput:
        """Compute autoregressive vocabulary logits and hidden states."""
        hidden_states = self.model(
            input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            bboxes=bboxes,
            ori_shapes=ori_shapes,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        logits = self.lm_head(hidden_states)
        return WeDetectRefGroundingOutput(logits=logits, hidden_states=hidden_states)
