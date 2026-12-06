"""Frozen model configurations, presets, and typed output containers for WeDetect-JAX."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from wedetect_jax.backbones._convnext import (
    ConvNeXtConfig,
    convnext_base_config,
    convnext_large_config,
    convnext_micro_config,
    convnext_tiny_config,
)
from wedetect_jax.backbones._xlm_roberta import (
    XLMRobertaConfig,
    xlm_roberta_base_config,
    xlm_roberta_large_config,
    xlm_roberta_micro_config,
)
from wedetect_jax.models._head import HeadConfig
from wedetect_jax.models._neck import NeckConfig

_DEFAULT_DTYPE: jnp.dtype = jnp.dtype(jnp.float32)


class WeDetectOutput(NamedTuple):
    """Inference outputs of :class:`WeDetect`.

    Attributes:
        scores: Post-sigmoid class probabilities of shape ``(B, N, K)``.
        bboxes: Decoded bounding boxes of shape ``(B, N, 4)`` in ``xyxy`` pixel coordinates.
        cls_embeds: Optional normalized region embeddings of shape ``(B, N, embed_dims)``.
    """

    scores: jax.Array
    bboxes: jax.Array
    cls_embeds: jax.Array | None = None


class WeDetectTrainOutput(NamedTuple):
    """Per-level training outputs of :class:`WeDetect` and :class:`WeDetectUni`.

    Attributes:
        cls_scores: Tuple of per-level raw class logits ``(B, H_l, W_l, K)``.
        bbox_preds: Tuple of per-level stride-unit DFL distances ``(B, H_l, W_l, 4)``.
        bbox_dist_preds: Tuple of per-level raw DFL logits ``(B, H_l * W_l, 4, reg_max)``.
        priors: Flattened multi-level anchor centers of shape ``(N, 2)``.
        strides: Flattened multi-level anchor strides of shape ``(N,)``.
    """

    cls_scores: tuple[jax.Array, ...]
    bbox_preds: tuple[jax.Array, ...]
    bbox_dist_preds: tuple[jax.Array, ...]
    priors: jax.Array
    strides: jax.Array


class WeDetectUniOutput(NamedTuple):
    """Proposal and retrieval outputs of :class:`WeDetectUni`.

    Attributes:
        scores: Post-sigmoid objectness probabilities of shape ``(B, N, num_prompts)``.
        bboxes: Decoded proposal boxes of shape ``(B, N, 4)`` in ``xyxy`` pixel coordinates.
        cls_embeds: BN-normalized region embeddings of shape ``(B, N, embed_dims)``.
        logit_scale_exp: Per-level ``exp(logit_scale)`` vector of shape ``(num_levels,)``.
        bias: Per-level contrastive bias vector of shape ``(num_levels,)``.
    """

    scores: jax.Array
    bboxes: jax.Array
    cls_embeds: jax.Array
    logit_scale_exp: jax.Array
    bias: jax.Array


class WeDetectAnythingResult(NamedTuple):
    """Vocabulary-matched detection result produced by :mod:`wedetect_jax.models._anything`.

    Attributes:
        scores: Top-1 matched sigmoid confidence per proposal, shape ``(..., M)``.
        labels: Top-1 vocabulary index per proposal, shape ``(..., M)`` (``int32``).
        bboxes: Proposal boxes ``(..., M, 4)`` in ``xyxy`` format.
        keep_mask: Boolean mask ``(..., M)`` where ``scores >= match_thr``.
        all_probs: Optional full vocabulary probability matrix ``(..., M, V)``.
    """

    scores: jax.Array
    labels: jax.Array
    bboxes: jax.Array
    keep_mask: jax.Array
    all_probs: jax.Array | None = None


@dataclass(frozen=True, slots=True)
class WeDetectConfig:
    """Frozen top-level configuration for :class:`WeDetect`.

    Attributes:
        variant: Preset name (``"tiny"``, ``"base"``, ``"large"``, ``"micro"``).
        backbone: Vision backbone :class:`ConvNeXtConfig`.
        neck: Multi-scale FPN :class:`NeckConfig`.
        head: Detection head :class:`HeadConfig`.
        text: Optional language encoder :class:`XLMRobertaConfig`; ``None`` creates
            a vision-only / closed-set detector.
        img_size: Canonical letterbox input resolution ``(H, W)`` divisible by 32.
        dtype: Default compute dtype.
        param_dtype: Default parameter storage dtype.
        remat: Whether activation checkpointing is enabled on backbone/text layers.
    """

    variant: str
    backbone: ConvNeXtConfig
    neck: NeckConfig
    head: HeadConfig
    text: XLMRobertaConfig | None = None
    img_size: tuple[int, int] = (640, 640)
    dtype: jnp.dtype = _DEFAULT_DTYPE
    param_dtype: jnp.dtype = _DEFAULT_DTYPE
    remat: bool = False

    def __post_init__(self) -> None:
        if self.backbone.out_channels != self.neck.in_channels:
            msg = (
                f"Backbone out_channels {self.backbone.out_channels} must match "
                f"neck in_channels {self.neck.in_channels}."
            )
            raise ValueError(msg)
        if self.neck.out_channels != self.head.in_channels:
            msg = (
                f"Neck out_channels {self.neck.out_channels} must match "
                f"head in_channels {self.head.in_channels}."
            )
            raise ValueError(msg)
        h, w = self.img_size
        if h <= 0 or w <= 0 or h % 32 != 0 or w % 32 != 0:
            msg = f"img_size must be positive multiples of 32, got {self.img_size}."
            raise ValueError(msg)

    @property
    def embed_dims(self) -> int:
        """Shared vision-language contrastive embedding dimension."""
        return self.head.embed_dims


@dataclass(frozen=True, slots=True)
class WeDetectUniConfig:
    """Frozen top-level configuration for :class:`WeDetectUni`.

    Attributes:
        variant: Preset name (``"base-uni"``, ``"large-uni"``, ``"micro-uni"``).
        backbone: Vision backbone :class:`ConvNeXtConfig`.
        neck: Multi-scale FPN :class:`NeckConfig`.
        head: Detection head :class:`HeadConfig`.
        num_prompts: Number of learnable objectness prompt embeddings (``256`` upstream).
        normalize_prompts: Whether to L2-normalize ``self.embeddings`` during inference.
            Defaults to ``False`` to match standalone ``generate_proposal.py`` and
            ``wedetect_anything/models.py``; set ``True`` during MMDet-style training.
        img_size: Canonical letterbox input resolution ``(H, W)`` divisible by 32.
        dtype: Default compute dtype.
        param_dtype: Default parameter storage dtype.
        remat: Whether activation checkpointing is enabled on backbone blocks.
    """

    variant: str
    backbone: ConvNeXtConfig
    neck: NeckConfig
    head: HeadConfig
    num_prompts: int = 256
    normalize_prompts: bool = False
    img_size: tuple[int, int] = (640, 640)
    dtype: jnp.dtype = _DEFAULT_DTYPE
    param_dtype: jnp.dtype = _DEFAULT_DTYPE
    remat: bool = False

    def __post_init__(self) -> None:
        if self.backbone.out_channels != self.neck.in_channels:
            msg = (
                f"Backbone out_channels {self.backbone.out_channels} must match "
                f"neck in_channels {self.neck.in_channels}."
            )
            raise ValueError(msg)
        if self.neck.out_channels != self.head.in_channels:
            msg = (
                f"Neck out_channels {self.neck.out_channels} must match "
                f"head in_channels {self.head.in_channels}."
            )
            raise ValueError(msg)
        if self.num_prompts <= 0:
            msg = f"num_prompts must be positive, got {self.num_prompts}."
            raise ValueError(msg)
        h, w = self.img_size
        if h <= 0 or w <= 0 or h % 32 != 0 or w % 32 != 0:
            msg = f"img_size must be positive multiples of 32, got {self.img_size}."
            raise ValueError(msg)

    @property
    def embed_dims(self) -> int:
        """Proposal embedding dimension."""
        return self.head.embed_dims


def wedetect_tiny_config(
    *,
    include_text: bool = True,
    drop_path_rate: float = 0.0,
    remat: bool = False,
    dtype: jnp.dtype = _DEFAULT_DTYPE,
    param_dtype: jnp.dtype = _DEFAULT_DTYPE,
) -> WeDetectConfig:
    """Create the ``WeDetect-Tiny`` configuration (640x640, ConvNeXt-T + XLM-R-Base)."""
    backbone = convnext_tiny_config(
        drop_path_rate=drop_path_rate,
        remat=remat,
        dtype=dtype,
        param_dtype=param_dtype,
    )
    neck = NeckConfig(
        scale_factor=0.75,
        num_repeats=(6, 6, 6, 6),
        dtype=dtype,
        param_dtype=param_dtype,
    )
    head = HeadConfig(
        in_channels=neck.out_channels,
        embed_dims=768,
        reg_max=16,
        reg_out_channels=64,
        cls_out_channels=256,
        dtype=dtype,
        param_dtype=param_dtype,
    )
    text = (
        xlm_roberta_base_config(remat=remat, dtype=dtype, param_dtype=param_dtype)
        if include_text
        else None
    )
    return WeDetectConfig(
        variant="tiny",
        backbone=backbone,
        neck=neck,
        head=head,
        text=text,
        img_size=(640, 640),
        dtype=dtype,
        param_dtype=param_dtype,
        remat=remat,
    )


def wedetect_base_config(
    *,
    include_text: bool = True,
    drop_path_rate: float = 0.0,
    remat: bool = False,
    dtype: jnp.dtype = _DEFAULT_DTYPE,
    param_dtype: jnp.dtype = _DEFAULT_DTYPE,
) -> WeDetectConfig:
    """Create the ``WeDetect-Base`` configuration (640x640, ConvNeXt-B + XLM-R-Base)."""
    backbone = convnext_base_config(
        drop_path_rate=drop_path_rate,
        remat=remat,
        dtype=dtype,
        param_dtype=param_dtype,
    )
    neck = NeckConfig(
        scale_factor=1.0,
        num_repeats=(12, 12, 12, 12),
        dtype=dtype,
        param_dtype=param_dtype,
    )
    head = HeadConfig(
        in_channels=neck.out_channels,
        embed_dims=768,
        reg_max=16,
        reg_out_channels=64,
        cls_out_channels=256,
        dtype=dtype,
        param_dtype=param_dtype,
    )
    text = (
        xlm_roberta_base_config(remat=remat, dtype=dtype, param_dtype=param_dtype)
        if include_text
        else None
    )
    return WeDetectConfig(
        variant="base",
        backbone=backbone,
        neck=neck,
        head=head,
        text=text,
        img_size=(640, 640),
        dtype=dtype,
        param_dtype=param_dtype,
        remat=remat,
    )


def wedetect_large_config(
    *,
    include_text: bool = True,
    drop_path_rate: float = 0.0,
    remat: bool = False,
    dtype: jnp.dtype = _DEFAULT_DTYPE,
    param_dtype: jnp.dtype = _DEFAULT_DTYPE,
) -> WeDetectConfig:
    """Create the ``WeDetect-Large`` configuration (1280x1280, ConvNeXt-L + XLM-R-Large)."""
    backbone = convnext_large_config(
        drop_path_rate=drop_path_rate,
        remat=remat,
        dtype=dtype,
        param_dtype=param_dtype,
    )
    neck = NeckConfig(
        scale_factor=1.5,
        num_repeats=(12, 12, 12, 12),
        dtype=dtype,
        param_dtype=param_dtype,
    )
    head = HeadConfig(
        in_channels=neck.out_channels,
        embed_dims=768,
        reg_max=16,
        reg_out_channels=64,
        cls_out_channels=256,
        dtype=dtype,
        param_dtype=param_dtype,
    )
    text = (
        xlm_roberta_large_config(remat=remat, dtype=dtype, param_dtype=param_dtype)
        if include_text
        else None
    )
    return WeDetectConfig(
        variant="large",
        backbone=backbone,
        neck=neck,
        head=head,
        text=text,
        img_size=(1280, 1280),
        dtype=dtype,
        param_dtype=param_dtype,
        remat=remat,
    )


def wedetect_micro_config(
    *,
    include_text: bool = True,
    drop_path_rate: float = 0.0,
    remat: bool = False,
    dtype: jnp.dtype = _DEFAULT_DTYPE,
    param_dtype: jnp.dtype = _DEFAULT_DTYPE,
) -> WeDetectConfig:
    """Create a tiny ``WeDetect-Micro`` configuration for fast CPU unit tests."""
    backbone = convnext_micro_config(
        drop_path_rate=drop_path_rate,
        remat=remat,
        dtype=dtype,
        param_dtype=param_dtype,
    )
    neck = NeckConfig(
        scale_factor=0.125,
        num_repeats=(2, 2, 2, 2),
        dtype=dtype,
        param_dtype=param_dtype,
    )
    head = HeadConfig(
        in_channels=neck.out_channels,
        embed_dims=32,
        reg_max=16,
        reg_out_channels=64,
        cls_out_channels=32,
        dtype=dtype,
        param_dtype=param_dtype,
    )
    text = (
        xlm_roberta_micro_config(remat=remat, dtype=dtype, param_dtype=param_dtype)
        if include_text
        else None
    )
    return WeDetectConfig(
        variant="micro",
        backbone=backbone,
        neck=neck,
        head=head,
        text=text,
        img_size=(64, 64),
        dtype=dtype,
        param_dtype=param_dtype,
        remat=remat,
    )


def wedetect_base_uni_config(
    *,
    num_prompts: int = 256,
    normalize_prompts: bool = False,
    drop_path_rate: float = 0.0,
    remat: bool = False,
    dtype: jnp.dtype = _DEFAULT_DTYPE,
    param_dtype: jnp.dtype = _DEFAULT_DTYPE,
) -> WeDetectUniConfig:
    """Create the ``WeDetect-Base-Uni`` proposal generator configuration (640x640)."""
    backbone = convnext_base_config(
        drop_path_rate=drop_path_rate,
        remat=remat,
        dtype=dtype,
        param_dtype=param_dtype,
    )
    neck = NeckConfig(
        scale_factor=1.0,
        num_repeats=(12, 12, 12, 12),
        dtype=dtype,
        param_dtype=param_dtype,
    )
    head = HeadConfig(
        in_channels=neck.out_channels,
        embed_dims=768,
        reg_max=16,
        reg_out_channels=64,
        cls_out_channels=256,
        dtype=dtype,
        param_dtype=param_dtype,
    )
    return WeDetectUniConfig(
        variant="base-uni",
        backbone=backbone,
        neck=neck,
        head=head,
        num_prompts=num_prompts,
        normalize_prompts=normalize_prompts,
        img_size=(640, 640),
        dtype=dtype,
        param_dtype=param_dtype,
        remat=remat,
    )


def wedetect_large_uni_config(
    *,
    num_prompts: int = 256,
    normalize_prompts: bool = False,
    drop_path_rate: float = 0.0,
    remat: bool = False,
    dtype: jnp.dtype = _DEFAULT_DTYPE,
    param_dtype: jnp.dtype = _DEFAULT_DTYPE,
) -> WeDetectUniConfig:
    """Create the ``WeDetect-Large-Uni`` proposal generator configuration (1280x1280)."""
    backbone = convnext_large_config(
        drop_path_rate=drop_path_rate,
        remat=remat,
        dtype=dtype,
        param_dtype=param_dtype,
    )
    neck = NeckConfig(
        scale_factor=1.5,
        num_repeats=(12, 12, 12, 12),
        dtype=dtype,
        param_dtype=param_dtype,
    )
    head = HeadConfig(
        in_channels=neck.out_channels,
        embed_dims=768,
        reg_max=16,
        reg_out_channels=64,
        cls_out_channels=256,
        dtype=dtype,
        param_dtype=param_dtype,
    )
    return WeDetectUniConfig(
        variant="large-uni",
        backbone=backbone,
        neck=neck,
        head=head,
        num_prompts=num_prompts,
        normalize_prompts=normalize_prompts,
        img_size=(1280, 1280),
        dtype=dtype,
        param_dtype=param_dtype,
        remat=remat,
    )


def wedetect_micro_uni_config(
    *,
    num_prompts: int = 8,
    normalize_prompts: bool = False,
    drop_path_rate: float = 0.0,
    remat: bool = False,
    dtype: jnp.dtype = _DEFAULT_DTYPE,
    param_dtype: jnp.dtype = _DEFAULT_DTYPE,
) -> WeDetectUniConfig:
    """Create a tiny ``WeDetect-Micro-Uni`` configuration for fast CPU unit tests."""
    backbone = convnext_micro_config(
        drop_path_rate=drop_path_rate,
        remat=remat,
        dtype=dtype,
        param_dtype=param_dtype,
    )
    neck = NeckConfig(
        scale_factor=0.125,
        num_repeats=(2, 2, 2, 2),
        dtype=dtype,
        param_dtype=param_dtype,
    )
    head = HeadConfig(
        in_channels=neck.out_channels,
        embed_dims=32,
        reg_max=16,
        reg_out_channels=64,
        cls_out_channels=32,
        dtype=dtype,
        param_dtype=param_dtype,
    )
    return WeDetectUniConfig(
        variant="micro-uni",
        backbone=backbone,
        neck=neck,
        head=head,
        num_prompts=num_prompts,
        normalize_prompts=normalize_prompts,
        img_size=(64, 64),
        dtype=dtype,
        param_dtype=param_dtype,
        remat=remat,
    )


__all__ = [
    "WeDetectAnythingResult",
    "WeDetectConfig",
    "WeDetectOutput",
    "WeDetectTrainOutput",
    "WeDetectUniConfig",
    "WeDetectUniOutput",
    "wedetect_base_config",
    "wedetect_base_uni_config",
    "wedetect_large_config",
    "wedetect_large_uni_config",
    "wedetect_micro_config",
    "wedetect_micro_uni_config",
    "wedetect_tiny_config",
]
