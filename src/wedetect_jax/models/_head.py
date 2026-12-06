"""Decoupled open-vocabulary detection head, contrastive heads, and anchor coders.

Implements ``MlvlPointGenerator``, ``distance2bbox`` / ``bbox2distance``,
``BNContrastiveHead``, ``ContrastiveHead``, ``RepBNContrastiveHead``, and
``YOLOWorldHeadModule`` natively in Flax NNX (NHWC layout).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from flax import nnx

from wedetect_jax.backbones._xlm_roberta import l2_normalize
from wedetect_jax.models._neck import ConvBNAct

if TYPE_CHECKING:
    from collections.abc import Sequence

_DEFAULT_DTYPE: jnp.dtype = jnp.dtype(jnp.float32)

# Detection-head BatchNorm constants matching MMCV/YOLOv8/YOLO-World defaults:
#   - PyTorch/MMCV uses momentum=0.03, eps=1e-3.
#   - Flax momentum = 1 - 0.03 = 0.97 (decay on running stats).
#   - Changing epsilon from 1e-3 to 1e-5 breaks pretrained checkpoint parity!
#   - use_fast_variance=False preserves exact fp32 variance matching PyTorch.
HEAD_BN_MOMENTUM: float = 0.97
HEAD_BN_EPSILON: float = 1e-3


@dataclass(frozen=True, slots=True)
class HeadConfig:
    """Configuration for :class:`YOLOWorldHeadModule`.

    Attributes:
        in_channels: Input channel widths for ``(P3, P4, P5)``.
        embed_dims: Region-text contrastive embedding dimension (``768``).
        reg_max: Number of Distribution Focal Loss (DFL) bins per box edge (``16``).
        reg_out_channels: Hidden width of the regression tower (``64`` for all standard presets).
        cls_out_channels: Hidden width of the classification tower (``256`` for standard presets).
        featmap_strides: Spatial strides corresponding to ``in_channels`` (``(8, 16, 32)``).
        use_bn_head: Use :class:`BNContrastiveHead` when ``True``, else :class:`ContrastiveHead`.
        num_classes: Reference class count used for focal-prior bias initialization.
        prior_img_size: Reference image size used for focal-prior bias initialization (``640``).
        bn_momentum: Flax BatchNorm decay (``0.97`` == MMCV ``0.03``).
        bn_epsilon: BatchNorm epsilon (``1e-3`` matching MMCV).
        dtype: Compute dtype for activations.
        param_dtype: Storage dtype for learnable parameters.
    """

    in_channels: tuple[int, ...] = (128, 256, 512)
    embed_dims: int = 768
    reg_max: int = 16
    reg_out_channels: int = 64
    cls_out_channels: int = 256
    featmap_strides: tuple[int, ...] = (8, 16, 32)
    use_bn_head: bool = True
    num_classes: int = 80
    prior_img_size: int = 640
    bn_momentum: float = HEAD_BN_MOMENTUM
    bn_epsilon: float = HEAD_BN_EPSILON
    dtype: jnp.dtype = _DEFAULT_DTYPE
    param_dtype: jnp.dtype = _DEFAULT_DTYPE

    def __post_init__(self) -> None:
        if len(self.in_channels) != len(self.featmap_strides) or len(self.in_channels) == 0:
            msg = (
                f"in_channels ({self.in_channels}) and featmap_strides "
                f"({self.featmap_strides}) must be non-empty tuples of equal length."
            )
            raise ValueError(msg)
        if self.embed_dims <= 0 or self.reg_max <= 0:
            msg = "embed_dims and reg_max must be positive."
            raise ValueError(msg)
        if self.reg_out_channels <= 0 or self.cls_out_channels <= 0:
            msg = "reg_out_channels and cls_out_channels must be positive."
            raise ValueError(msg)


class MlvlPointGenerator:
    """Multi-level 2D anchor point generator matching MMDetection ``MlvlPointGenerator``.

    Args:
        strides: Feature-map strides per pyramid level (default ``(8, 16, 32)``).
        offset: Sub-pixel cell center offset (default ``0.5``).
    """

    def __init__(
        self,
        strides: Sequence[int] = (8, 16, 32),
        offset: float = 0.5,
    ) -> None:
        self.strides: tuple[int, ...] = tuple(strides)
        self.offset: float = float(offset)

    @property
    def num_levels(self) -> int:
        """Number of feature pyramid levels."""
        return len(self.strides)

    def single_level_grid_priors(
        self,
        featmap_size: tuple[int, int],
        level_idx: int,
        *,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        with_stride: bool = False,
    ) -> jax.Array:
        """Generate row-major anchor centers for one feature map level.

        Args:
            featmap_size: ``(H, W)`` spatial size of the feature map.
            level_idx: Pyramid level index into ``self.strides``.
            dtype: Floating dtype for coordinates.
            with_stride: If ``True``, append ``(stride, stride)`` to return shape
                ``(H * W, 4)`` instead of ``(H * W, 2)``.

        Returns:
            Anchor points ``(x, y)`` (or ``(x, y, stride_w, stride_h)``) flattened
            in row-major order ``(H * W, 2 | 4)``.
        """
        feat_h, feat_w = featmap_size
        stride = self.strides[level_idx]
        shift_x = (jnp.arange(feat_w, dtype=dtype) + self.offset) * stride
        shift_y = (jnp.arange(feat_h, dtype=dtype) + self.offset) * stride
        yy, xx = jnp.meshgrid(shift_y, shift_x, indexing="ij")
        shift_xx = xx.reshape(-1)
        shift_yy = yy.reshape(-1)
        if not with_stride:
            return jnp.stack([shift_xx, shift_yy], axis=-1)
        stride_vec = jnp.full(shift_xx.shape, stride, dtype=dtype)
        return jnp.stack([shift_xx, shift_yy, stride_vec, stride_vec], axis=-1)

    def grid_priors(
        self,
        featmap_sizes: Sequence[tuple[int, int]],
        *,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        with_stride: bool = False,
    ) -> list[jax.Array]:
        """Generate anchor centers for all pyramid levels."""
        if len(featmap_sizes) != self.num_levels:
            msg = f"Expected {self.num_levels} featmap_sizes, got {len(featmap_sizes)}."
            raise ValueError(msg)
        return [
            self.single_level_grid_priors(
                featmap_sizes[i],
                level_idx=i,
                dtype=dtype,
                with_stride=with_stride,
            )
            for i in range(self.num_levels)
        ]

    def flatten_priors_and_strides(
        self,
        featmap_sizes: Sequence[tuple[int, int]],
        *,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
    ) -> tuple[jax.Array, jax.Array]:
        """Return concatenated ``(priors [N, 2], strides [N])`` across all levels."""
        mlvl_priors = self.grid_priors(featmap_sizes, dtype=dtype, with_stride=False)
        priors = jnp.concatenate(mlvl_priors, axis=0)
        strides = jnp.concatenate(
            [
                jnp.full((h * w,), s, dtype=dtype)
                for (h, w), s in zip(featmap_sizes, self.strides, strict=True)
            ],
            axis=0,
        )
        return priors, strides


def distance2bbox(
    points: jax.Array,
    distance: jax.Array,
    max_shape: tuple[int, int] | None = None,
) -> jax.Array:
    """Decode ``(left, top, right, bottom)`` distances from anchor ``(cx, cy)`` to ``xyxy``.

    Args:
        points: Anchor centers ``(..., 2)`` in ``(x, y)`` order.
        distance: Predicted edge distances ``(..., 4)`` in ``(l, t, r, b)`` order.
        max_shape: Optional ``(H, W)`` image bounds for clipping.

    Returns:
        Decoded bounding boxes ``(..., 4)`` in ``(x1, y1, x2, y2)`` format.
    """
    x1 = points[..., 0] - distance[..., 0]
    y1 = points[..., 1] - distance[..., 1]
    x2 = points[..., 0] + distance[..., 2]
    y2 = points[..., 1] + distance[..., 3]
    if max_shape is not None:
        max_h, max_w = float(max_shape[0]), float(max_shape[1])
        x1 = jnp.clip(x1, 0.0, max_w)
        y1 = jnp.clip(y1, 0.0, max_h)
        x2 = jnp.clip(x2, 0.0, max_w)
        y2 = jnp.clip(y2, 0.0, max_h)
    return jnp.stack([x1, y1, x2, y2], axis=-1)


def bbox2distance(
    points: jax.Array,
    bboxes: jax.Array,
    max_dis: float | None = None,
    eps: float = 0.01,
) -> jax.Array:
    """Encode ``xyxy`` boxes to ``(left, top, right, bottom)`` distances from ``points``.

    Args:
        points: Anchor centers ``(..., 2)`` (typically stride-normalized during DFL training).
        bboxes: Ground-truth boxes ``(..., 4)`` in ``(x1, y1, x2, y2)`` format.
        max_dis: Optional upper clamp ``reg_max - 1`` (clipped to ``[0, max_dis - eps]``).
        eps: Margin keeping encoded distances strictly below ``max_dis`` for DFL indexing.

    Returns:
        Encoded distances ``(..., 4)`` in ``(l, t, r, b)`` order.
    """
    left = points[..., 0] - bboxes[..., 0]
    top = points[..., 1] - bboxes[..., 1]
    right = bboxes[..., 2] - points[..., 0]
    bottom = bboxes[..., 3] - points[..., 1]
    if max_dis is not None:
        upper = max_dis - eps
        left = jnp.clip(left, 0.0, upper)
        top = jnp.clip(top, 0.0, upper)
        right = jnp.clip(right, 0.0, upper)
        bottom = jnp.clip(bottom, 0.0, upper)
    return jnp.stack([left, top, right, bottom], axis=-1)


def _dot_region_text(region_embeds: jax.Array, text_embeddings: jax.Array) -> jax.Array:
    """Compute region-text inner product for shared ``(K, C)`` or batched ``(B, K, C)`` prompts."""
    if text_embeddings.ndim == 2:
        return jnp.einsum("bhwc,kc->bhwk", region_embeds, text_embeddings)
    if text_embeddings.ndim == 3:
        return jnp.einsum("bhwc,bkc->bhwk", region_embeds, text_embeddings)
    msg = (
        f"text_embeddings must have rank 2 (K, C) or 3 (B, K, C), "
        f"got shape {text_embeddings.shape}."
    )
    raise ValueError(msg)


class BNContrastiveHead(nnx.Module):
    """Batch-Norm contrastive head used by WeDetect and WeDetect-Uni.

    Applies BatchNorm (NOT L2 normalization) to dense image region embeddings,
    optionally L2-normalizes text embeddings, computes inner product, and scales
    by ``exp(logit_scale)`` plus ``bias``.

    Args:
        embed_dims: Shared vision-language embedding dimension (``768``).
        bn_momentum: Flax BatchNorm decay (``0.97`` == PyTorch/MMCV ``0.03``).
        bn_epsilon: BatchNorm epsilon (``1e-3`` matching MMCV).
        bias_init: Initial scalar bias value (default ``0.0``).
        dtype: Compute dtype.
        param_dtype: Parameter storage dtype.
        rngs: NNX RNG collection.
    """

    def __init__(
        self,
        embed_dims: int,
        *,
        bn_momentum: float = HEAD_BN_MOMENTUM,
        bn_epsilon: float = HEAD_BN_EPSILON,
        bias_init: float = 0.0,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        param_dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        self.embed_dims = embed_dims
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.bn_momentum = bn_momentum
        self.bn_epsilon = bn_epsilon
        self.norm: nnx.BatchNorm | None = nnx.BatchNorm(
            num_features=embed_dims,
            momentum=bn_momentum,
            epsilon=bn_epsilon,
            use_fast_variance=False,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        # Upstream initializes logit_scale to -1.0 (exp(-1) ~= 0.3679) for training stability.
        self.logit_scale = nnx.Param(jnp.asarray(-1.0, dtype=param_dtype))
        self.bias = nnx.Param(jnp.asarray(bias_init, dtype=param_dtype))

    def fold_bn_into_conv(self, conv: nnx.Conv) -> None:
        """Fold ``self.norm`` into the immediately preceding ``1x1`` projection ``conv``.

        Because ``conv`` outputs ``y = h @ W + b`` and ``self.norm`` applies per-channel
        affine ``embed = (y - mean) / sqrt(var + eps) * gamma + beta``, folding produces
        identical BN-normalized region embeddings ``embed`` (preserving retrieval and
        ``WeDetect-Anything`` exactness) while removing the BatchNorm op entirely.
        """
        if self.norm is None:
            return
        bn = self.norm
        kernel_f32 = conv.kernel[...].astype(jnp.float32)  # (1, 1, in_c, embed_dims)
        param_dtype = conv.kernel[...].dtype
        out_c = kernel_f32.shape[-1]
        conv_bias_f32 = (
            conv.bias[...].astype(jnp.float32)
            if conv.bias is not None
            else jnp.zeros((out_c,), dtype=jnp.float32)
        )
        mean_f32 = bn.mean[...].astype(jnp.float32)
        var_f32 = bn.var[...].astype(jnp.float32)
        inv_std = jax.lax.rsqrt(var_f32 + jnp.asarray(bn.epsilon, dtype=jnp.float32))
        gamma = (
            bn.scale[...].astype(jnp.float32)
            if bn.scale is not None
            else jnp.ones((out_c,), dtype=jnp.float32)
        )
        beta = (
            bn.bias[...].astype(jnp.float32)
            if bn.bias is not None
            else jnp.zeros((out_c,), dtype=jnp.float32)
        )
        scale_eff = gamma * inv_std
        fused_kernel = kernel_f32 * scale_eff[None, None, None, :]
        fused_bias = (conv_bias_f32 - mean_f32) * scale_eff + beta
        conv.kernel = nnx.Param(fused_kernel.astype(param_dtype))
        conv.use_bias = True
        conv.bias = nnx.Param(fused_bias.astype(param_dtype))
        self.norm = None

    def forward_with_embed(
        self,
        x: jax.Array,
        text_embeddings: jax.Array,
        *,
        train: bool = False,
        normalize_text: bool = True,
    ) -> tuple[jax.Array, jax.Array]:
        """Compute ``(cls_logits, bn_normalized_embeds)`` from NHWC region embeddings."""
        if self.norm is None:
            if train:
                msg = "Cannot run BNContrastiveHead with train=True after BatchNorm folding."
                raise RuntimeError(msg)
            norm_x = x
        else:
            norm_x = self.norm(x, use_running_average=not train)
        w = text_embeddings.astype(norm_x.dtype)
        if normalize_text:
            w = l2_normalize(w, axis=-1, eps=1e-12)
        logits = _dot_region_text(norm_x, w)
        scale = jnp.exp(self.logit_scale[...].astype(logits.dtype))
        logits = logits * scale + self.bias[...].astype(logits.dtype)
        return logits, norm_x

    def __call__(
        self,
        x: jax.Array,
        text_embeddings: jax.Array,
        *,
        train: bool = False,
        normalize_text: bool = True,
    ) -> jax.Array:
        logits, _ = self.forward_with_embed(
            x, text_embeddings, train=train, normalize_text=normalize_text
        )
        return logits


class ContrastiveHead(nnx.Module):
    """Cosine-similarity contrastive head (L2-normalizes both region and text embeddings)."""

    def __init__(
        self,
        embed_dims: int,
        *,
        bias_init: float = 0.0,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        param_dtype: jnp.dtype = _DEFAULT_DTYPE,
    ) -> None:
        self.embed_dims = embed_dims
        self.dtype = dtype
        self.param_dtype = param_dtype
        # CLIP-style logit scale initialization: log(1 / 0.07).
        self.logit_scale = nnx.Param(jnp.asarray(math.log(1.0 / 0.07), dtype=param_dtype))
        self.bias = nnx.Param(jnp.asarray(bias_init, dtype=param_dtype))

    def forward_with_embed(
        self,
        x: jax.Array,
        text_embeddings: jax.Array,
        *,
        train: bool = False,
        normalize_text: bool = True,
    ) -> tuple[jax.Array, jax.Array]:
        """Compute ``(cls_logits, l2_normalized_embeds)`` from NHWC region embeddings."""
        del train
        norm_x = l2_normalize(x, axis=-1, eps=1e-12)
        w = text_embeddings.astype(norm_x.dtype)
        if normalize_text:
            w = l2_normalize(w, axis=-1, eps=1e-12)
        logits = _dot_region_text(norm_x, w)
        scale = jnp.exp(self.logit_scale[...].astype(logits.dtype))
        logits = logits * scale + self.bias[...].astype(logits.dtype)
        return logits, norm_x

    def __call__(
        self,
        x: jax.Array,
        text_embeddings: jax.Array,
        *,
        train: bool = False,
        normalize_text: bool = True,
    ) -> jax.Array:
        logits, _ = self.forward_with_embed(
            x, text_embeddings, train=train, normalize_text=normalize_text
        )
        return logits


class RepBNContrastiveHead(nnx.Module):
    """Reparameterized fixed-vocabulary head: ``BatchNorm -> 1x1 Conv``.

    Fuses a fixed class embedding matrix ``W`` of shape ``(K, C)``,
    ``exp(logit_scale)``, and ``bias`` into a single ``1x1`` convolution for
    fast closed-set inference and PJRT/StableHLO export without a text encoder.
    """

    def __init__(
        self,
        embed_dims: int,
        num_classes: int,
        *,
        bn_momentum: float = HEAD_BN_MOMENTUM,
        bn_epsilon: float = HEAD_BN_EPSILON,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        param_dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        self.embed_dims = embed_dims
        self.num_classes = num_classes
        self.norm: nnx.BatchNorm | None = nnx.BatchNorm(
            num_features=embed_dims,
            momentum=bn_momentum,
            epsilon=bn_epsilon,
            use_fast_variance=False,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.conv: nnx.Conv | None = nnx.Conv(
            in_features=embed_dims,
            out_features=num_classes,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding="VALID",
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    @classmethod
    def reparameterize_from_text_embeddings(
        cls,
        bn_head: BNContrastiveHead,
        text_embeddings: jax.Array,
        *,
        normalize_text: bool = True,
        rngs: nnx.Rngs | None = None,
    ) -> RepBNContrastiveHead:
        """Convert a :class:`BNContrastiveHead` + fixed ``text_embeddings`` to ``1x1 Conv``.

        Args:
            bn_head: Trained :class:`BNContrastiveHead` to reparameterize.
            text_embeddings: Fixed vocabulary embeddings of shape ``(K, C)`` or ``(1, K, C)``.
            normalize_text: Whether to L2-normalize ``text_embeddings`` before fusing.
            rngs: Optional RNGs for module construction.

        Returns:
            Numerically equivalent :class:`RepBNContrastiveHead`.
        """
        w = text_embeddings
        if w.ndim == 3:
            if w.shape[0] != 1:
                msg = (
                    "Reparameterization requires unbatched (K, C) or single-batch (1, K, C) "
                    f"text_embeddings, got shape {w.shape}."
                )
                raise ValueError(msg)
            w = w[0]
        if w.ndim != 2 or w.shape[1] != bn_head.embed_dims:
            msg = f"Expected text_embeddings shape (K, {bn_head.embed_dims}), got {w.shape}."
            raise ValueError(msg)

        num_classes = w.shape[0]
        init_rngs = rngs if rngs is not None else nnx.Rngs(0)
        rep = cls(
            embed_dims=bn_head.embed_dims,
            num_classes=num_classes,
            bn_momentum=bn_head.bn_momentum,
            bn_epsilon=bn_head.bn_epsilon,
            dtype=bn_head.dtype,
            param_dtype=bn_head.param_dtype,
            rngs=init_rngs,
        )

        # Copy BatchNorm learned affine parameters and running statistics (if not yet folded).
        assert rep.norm is not None
        if bn_head.norm is None:
            rep.norm = None
        else:
            if bn_head.norm.scale is not None and rep.norm.scale is not None:
                rep.norm.scale[...] = bn_head.norm.scale[...].copy()
            if bn_head.norm.bias is not None and rep.norm.bias is not None:
                rep.norm.bias[...] = bn_head.norm.bias[...].copy()
            rep.norm.mean[...] = bn_head.norm.mean[...].copy()
            rep.norm.var[...] = bn_head.norm.var[...].copy()

        # Fuse W (K, C), exp(logit_scale), and scalar bias into 1x1 Conv kernel (1, 1, C, K).
        assert rep.conv is not None
        w_f32 = w.astype(jnp.float32)
        if normalize_text:
            w_f32 = l2_normalize(w_f32, axis=-1, eps=1e-12)
        scale = jnp.exp(bn_head.logit_scale[...].astype(jnp.float32))
        fused_kernel = jnp.transpose(w_f32 * scale, (1, 0))[None, None, :, :]
        rep.conv.kernel[...] = fused_kernel.astype(bn_head.param_dtype)
        if rep.conv.bias is not None:
            rep.conv.bias[...] = jnp.full(
                (num_classes,),
                bn_head.bias[...],
                dtype=bn_head.param_dtype,
            )
        return rep

    def fold_bn(self) -> None:
        """Algebraically fold preceding BatchNorm into the ``1x1`` Conv for inference.

        Maps ``Conv(BN(x)) = (x * s + t) @ W + b`` to ``x @ (s * W) + (t @ W + b)``
        in float32 and removes ``self.norm``.
        """
        if self.norm is None or self.conv is None:
            return
        bn = self.norm
        kernel_f32 = self.conv.kernel[...].astype(jnp.float32)  # (1, 1, C, K)
        param_dtype = self.conv.kernel[...].dtype
        in_c, out_k = kernel_f32.shape[2], kernel_f32.shape[3]
        conv_bias_f32 = (
            self.conv.bias[...].astype(jnp.float32)
            if self.conv.bias is not None
            else jnp.zeros((out_k,), dtype=jnp.float32)
        )

        mean_f32 = bn.mean[...].astype(jnp.float32)
        var_f32 = bn.var[...].astype(jnp.float32)
        inv_std = jax.lax.rsqrt(var_f32 + jnp.asarray(bn.epsilon, dtype=jnp.float32))
        gamma = (
            bn.scale[...].astype(jnp.float32)
            if bn.scale is not None
            else jnp.ones((in_c,), dtype=jnp.float32)
        )
        beta = (
            bn.bias[...].astype(jnp.float32)
            if bn.bias is not None
            else jnp.zeros((in_c,), dtype=jnp.float32)
        )

        scale_eff = gamma * inv_std  # (C,)
        shift_eff = beta - mean_f32 * scale_eff  # (C,)
        w_ck = kernel_f32[0, 0]  # (C, K)
        fused_kernel = (w_ck * scale_eff[:, None])[None, None, :, :]
        fused_bias = conv_bias_f32 + jnp.einsum(
            "c,ck->k", shift_eff, w_ck, precision=jax.lax.Precision.HIGHEST
        )

        self.conv.kernel = nnx.Param(fused_kernel.astype(param_dtype))
        self.conv.use_bias = True
        self.conv.bias = nnx.Param(fused_bias.astype(param_dtype))
        self.norm = None

    def fuse_into_conv(self, prev_conv: nnx.Conv) -> None:
        """Fuse ``prev_conv (C_h -> D) -> BN -> self.conv (D -> K)`` into one ``1x1`` Conv.

        Eliminates the intermediate ``(B, H, W, 768)`` embedding tensor and collapses both
        consecutive ``1x1`` convolutions into ``prev_conv (C_h -> K)`` for closed-set
        reparameterized inference and StableHLO/PJRT export. Sets ``self.norm = None``
        and ``self.conv = None`` (identity pass-through).
        """
        if self.conv is None:
            return
        self.fold_bn()
        assert self.conv is not None

        w_a = prev_conv.kernel[...].astype(jnp.float32)  # (1, 1, C_h, D)
        b_a = (
            prev_conv.bias[...].astype(jnp.float32)
            if prev_conv.bias is not None
            else jnp.zeros((w_a.shape[3],), dtype=jnp.float32)
        )
        w_b = self.conv.kernel[...].astype(jnp.float32)  # (1, 1, D, K)
        b_b = (
            self.conv.bias[...].astype(jnp.float32)
            if self.conv.bias is not None
            else jnp.zeros((w_b.shape[3],), dtype=jnp.float32)
        )
        param_dtype = prev_conv.kernel[...].dtype

        fused_w = jnp.einsum(
            "cd,dk->ck", w_a[0, 0], w_b[0, 0], precision=jax.lax.Precision.HIGHEST
        )[None, None, :, :]
        fused_b = b_b + jnp.einsum("d,dk->k", b_a, w_b[0, 0], precision=jax.lax.Precision.HIGHEST)

        prev_conv.out_features = self.num_classes
        prev_conv.kernel = nnx.Param(fused_w.astype(param_dtype))
        prev_conv.use_bias = True
        prev_conv.bias = nnx.Param(fused_b.astype(param_dtype))
        self.conv = None

    def forward_with_embed(
        self,
        x: jax.Array,
        text_embeddings: jax.Array | None = None,
        *,
        train: bool = False,
        normalize_text: bool = True,
    ) -> tuple[jax.Array, jax.Array]:
        """Compute ``(cls_logits, bn_normalized_embeds)`` without requiring text inputs."""
        del text_embeddings, normalize_text
        if self.conv is None:
            if train:
                msg = (
                    "Cannot run RepBNContrastiveHead with train=True after fusing into "
                    "cls_preds.conv2."
                )
                raise RuntimeError(msg)
            return x, x
        if self.norm is None:
            if train:
                msg = (
                    "Cannot run RepBNContrastiveHead with train=True after BatchNorm has "
                    "been folded."
                )
                raise RuntimeError(msg)
            return self.conv(x), x
        norm_x = self.norm(x, use_running_average=not train)
        return self.conv(norm_x), norm_x

    def __call__(
        self,
        x: jax.Array,
        text_embeddings: jax.Array | None = None,
        *,
        train: bool = False,
        normalize_text: bool = True,
    ) -> jax.Array:
        logits, _ = self.forward_with_embed(
            x, text_embeddings, train=train, normalize_text=normalize_text
        )
        return logits


class HeadBranch(nnx.Module):
    """Three-layer decoupled detection head branch (``3x3 -> 3x3 -> 1x1``).

    Maps 1-to-1 to upstream MMDet head keys ``{0, 1, 2}`` (``conv0``, ``conv1``, ``conv2``).
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        *,
        bn_momentum: float = HEAD_BN_MOMENTUM,
        bn_epsilon: float = HEAD_BN_EPSILON,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        param_dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        self.conv0 = ConvBNAct(
            in_channels,
            hidden_channels,
            kernel_size=3,
            stride=1,
            activation="silu",
            bn_momentum=bn_momentum,
            bn_epsilon=bn_epsilon,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.conv1 = ConvBNAct(
            hidden_channels,
            hidden_channels,
            kernel_size=3,
            stride=1,
            activation="silu",
            bn_momentum=bn_momentum,
            bn_epsilon=bn_epsilon,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.conv2 = nnx.Conv(
            in_features=hidden_channels,
            out_features=out_channels,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding="VALID",
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array, *, train: bool = False) -> jax.Array:
        x = self.conv0(x, train=train)
        x = self.conv1(x, train=train)
        return self.conv2(x)


type ContrastiveHeadType = BNContrastiveHead | ContrastiveHead | RepBNContrastiveHead


class YOLOWorldHeadModule(nnx.Module):
    """Multi-level decoupled detection head with DFL regression and contrastive classification.

    Produces both:
    - Per-level training predictions via :meth:`forward_train`:
      ``(cls_scores, bbox_preds, bbox_dist_preds)``
    - Flattened decoded inference outputs via :meth:`forward_infer`:
      ``(scores, bboxes, cls_embeds)``

    Args:
        config: Frozen :class:`HeadConfig`.
        rngs: NNX RNG collection.
    """

    def __init__(self, config: HeadConfig, *, rngs: nnx.Rngs) -> None:
        self.config = config
        self.num_levels = len(config.in_channels)
        self.reg_max = config.reg_max
        self.embed_dims = config.embed_dims
        self.featmap_strides = config.featmap_strides
        self.prior_generator = MlvlPointGenerator(strides=config.featmap_strides, offset=0.5)

        reg_preds: list[HeadBranch] = []
        cls_preds: list[HeadBranch] = []
        cls_contrasts: list[ContrastiveHeadType] = []

        for i in range(self.num_levels):
            in_c = config.in_channels[i]
            stride = config.featmap_strides[i]
            reg_preds.append(
                HeadBranch(
                    in_c,
                    config.reg_out_channels,
                    4 * config.reg_max,
                    bn_momentum=config.bn_momentum,
                    bn_epsilon=config.bn_epsilon,
                    dtype=config.dtype,
                    param_dtype=config.param_dtype,
                    rngs=rngs,
                )
            )
            cls_preds.append(
                HeadBranch(
                    in_c,
                    config.cls_out_channels,
                    config.embed_dims,
                    bn_momentum=config.bn_momentum,
                    bn_epsilon=config.bn_epsilon,
                    dtype=config.dtype,
                    param_dtype=config.param_dtype,
                    rngs=rngs,
                )
            )
            # Upstream PPYOLOE/YOLOWorld focal-prior bias init: log(5 / C / (640 / stride)^2).
            bias_init = math.log(
                5.0 / max(config.num_classes, 1) / ((config.prior_img_size / stride) ** 2)
            )
            if config.use_bn_head:
                cls_contrasts.append(
                    BNContrastiveHead(
                        config.embed_dims,
                        bn_momentum=config.bn_momentum,
                        bn_epsilon=config.bn_epsilon,
                        bias_init=bias_init,
                        dtype=config.dtype,
                        param_dtype=config.param_dtype,
                        rngs=rngs,
                    )
                )
            else:
                cls_contrasts.append(
                    ContrastiveHead(
                        config.embed_dims,
                        bias_init=bias_init,
                        dtype=config.dtype,
                        param_dtype=config.param_dtype,
                    )
                )

        self.reg_preds = nnx.List(reg_preds)
        self.cls_preds = nnx.List(cls_preds)
        self.cls_contrasts = nnx.List(cls_contrasts)

    def _dfl_decode(self, reg_raw: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Decode NHWC DFL logits ``(B, H, W, 4*reg_max)`` into distances ``(B, H, W, 4)``.

        Returns:
            ``(bbox_preds_nhwc, bbox_dist_flat)`` where ``bbox_preds_nhwc`` has shape
            ``(B, H, W, 4)`` in stride units and ``bbox_dist_flat`` has shape
            ``(B, H*W, 4, reg_max)``.
        """
        b, h, w, _ = reg_raw.shape
        if self.reg_max > 1:
            dist_flat = reg_raw.reshape(b, h * w, 4, self.reg_max)
            proj = jnp.arange(self.reg_max, dtype=jnp.float32)
            probs = jax.nn.softmax(dist_flat.astype(jnp.float32), axis=-1)
            bbox_flat = jnp.einsum("bnsr,r->bns", probs, proj).astype(reg_raw.dtype)
            return bbox_flat.reshape(b, h, w, 4), dist_flat
        return reg_raw, reg_raw.reshape(b, h * w, 4, 1)

    def forward_single(
        self,
        img_feat: jax.Array,
        level_idx: int,
        text_embeddings: jax.Array | None = None,
        *,
        train: bool = False,
        normalize_text: bool = True,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Forward a single pyramid level.

        Returns:
            ``(cls_logits [B, H, W, K], bbox_preds [B, H, W, 4],
            bbox_dist_preds [B, H*W, 4, reg_max], cls_embed [B, H, W, C])``.
        """
        cls_raw = self.cls_preds[level_idx](img_feat, train=train)
        contrast = self.cls_contrasts[level_idx]
        if isinstance(contrast, RepBNContrastiveHead):
            cls_logits, cls_embed = contrast.forward_with_embed(cls_raw, train=train)
        else:
            if text_embeddings is None:
                msg = (
                    "text_embeddings is required unless the head has been reparameterized "
                    "to RepBNContrastiveHead."
                )
                raise ValueError(msg)
            cls_logits, cls_embed = contrast.forward_with_embed(
                cls_raw,
                text_embeddings,
                train=train,
                normalize_text=normalize_text,
            )

        reg_raw = self.reg_preds[level_idx](img_feat, train=train)
        bbox_preds, bbox_dist_preds = self._dfl_decode(reg_raw)
        return cls_logits, bbox_preds, bbox_dist_preds, cls_embed

    def forward_train(
        self,
        img_feats: Sequence[jax.Array],
        text_embeddings: jax.Array | None = None,
        *,
        train: bool = True,
        normalize_text: bool = True,
    ) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...], tuple[jax.Array, ...]]:
        """Run all pyramid levels and return per-level training tensors.

        Returns:
            3-tuple ``(cls_scores, bbox_preds, bbox_dist_preds)``, each a tuple of
            length ``num_levels``:
            - ``cls_scores[l]``: ``(B, H_l, W_l, K)`` raw pre-sigmoid logits.
            - ``bbox_preds[l]``: ``(B, H_l, W_l, 4)`` stride-unit ``(l, t, r, b)``.
            - ``bbox_dist_preds[l]``: ``(B, H_l * W_l, 4, reg_max)`` raw DFL logits.
        """
        if len(img_feats) != self.num_levels:
            msg = f"Expected {self.num_levels} feature maps, got {len(img_feats)}."
            raise ValueError(msg)

        cls_scores: list[jax.Array] = []
        bbox_preds: list[jax.Array] = []
        bbox_dist_preds: list[jax.Array] = []
        for i in range(self.num_levels):
            cls_l, box_l, dist_l, _ = self.forward_single(
                img_feats[i],
                i,
                text_embeddings,
                train=train,
                normalize_text=normalize_text,
            )
            cls_scores.append(cls_l)
            bbox_preds.append(box_l)
            bbox_dist_preds.append(dist_l)
        return tuple(cls_scores), tuple(bbox_preds), tuple(bbox_dist_preds)

    def forward_infer(
        self,
        img_feats: Sequence[jax.Array],
        text_embeddings: jax.Array | None = None,
        *,
        train: bool = False,
        normalize_text: bool = True,
        return_embeds: bool = True,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Run all pyramid levels and decode flattened inference predictions.

        Returns:
            3-tuple ``(scores, bboxes, cls_embeds)``:
            - ``scores``: ``(B, N, K)`` post-sigmoid class/objectness probabilities.
            - ``bboxes``: ``(B, N, 4)`` decoded ``xyxy`` boxes in input pixel space.
            - ``cls_embeds``: ``(B, N, embed_dims)`` normalized region embeddings (or an
              empty ``(B, 0, 0)`` placeholder when ``return_embeds=False``).
        """
        if len(img_feats) != self.num_levels:
            msg = f"Expected {self.num_levels} feature maps, got {len(img_feats)}."
            raise ValueError(msg)

        cls_list: list[jax.Array] = []
        box_list: list[jax.Array] = []
        embed_list: list[jax.Array] = []
        featmap_sizes: list[tuple[int, int]] = []

        for i in range(self.num_levels):
            feat = img_feats[i]
            b, h, w, _ = feat.shape
            featmap_sizes.append((h, w))
            cls_l, box_l, _, emb_l = self.forward_single(
                feat,
                i,
                text_embeddings,
                train=train,
                normalize_text=normalize_text,
            )
            cls_list.append(cls_l.reshape(b, h * w, -1))
            box_list.append(box_l.reshape(b, h * w, 4))
            if return_embeds:
                contrast = self.cls_contrasts[i]
                if isinstance(contrast, RepBNContrastiveHead) and contrast.conv is None:
                    msg = (
                        "Cannot return region embeddings from a fused RepBNContrastiveHead. "
                        "Pass fuse_rep_head=False to optimize_for_inference() if embeddings "
                        "are required."
                    )
                    raise RuntimeError(msg)
                embed_list.append(emb_l.reshape(b, h * w, self.embed_dims))

        logits = jnp.concatenate(cls_list, axis=1)
        scores = jax.nn.sigmoid(logits)
        cls_embeds = (
            jnp.concatenate(embed_list, axis=1)
            if return_embeds
            else jnp.zeros((logits.shape[0], 0, 0), dtype=logits.dtype)
        )
        dist = jnp.concatenate(box_list, axis=1)

        priors, strides = self.prior_generator.flatten_priors_and_strides(
            featmap_sizes, dtype=dist.dtype
        )
        bboxes = distance2bbox(priors[None, :, :], dist * strides[None, :, None])
        return scores, bboxes, cls_embeds

    def get_scale_bias(self) -> tuple[jax.Array, jax.Array]:
        """Return per-level ``(exp(logit_scale), bias)`` arrays of shape ``(num_levels,)``.

        Used by :class:`WeDetectUni` and :class:`WeDetectAnything` for offline
        proposal-to-text retrieval scoring.
        """
        scales: list[jax.Array] = []
        biases: list[jax.Array] = []
        for contrast in self.cls_contrasts:
            if isinstance(contrast, RepBNContrastiveHead):
                msg = "get_scale_bias() is not available on RepBNContrastiveHead."
                raise TypeError(msg)
            scales.append(jnp.exp(contrast.logit_scale[...].astype(jnp.float32)))
            biases.append(contrast.bias[...].astype(jnp.float32))
        return jnp.stack(scales, axis=0), jnp.stack(biases, axis=0)


__all__ = [
    "HEAD_BN_EPSILON",
    "HEAD_BN_MOMENTUM",
    "BNContrastiveHead",
    "ContrastiveHead",
    "ContrastiveHeadType",
    "HeadBranch",
    "HeadConfig",
    "MlvlPointGenerator",
    "RepBNContrastiveHead",
    "YOLOWorldHeadModule",
    "bbox2distance",
    "distance2bbox",
]
