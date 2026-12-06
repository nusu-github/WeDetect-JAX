"""Portable, export-safe inference graph optimizations for WeDetect models.

All transforms in this module are strictly algebraic, hardware-agnostic, and lower to
100% standard StableHLO ops (CPU, GPU, TPU, Orbax, and raw Rust PJRT bundles) with zero
hardware-specific custom calls:

- :func:`fold_batch_norm`: Folds ``ConvBNAct`` (and optionally ``RepBNContrastiveHead``)
  BatchNorm layers into adjacent convolutions.
- :func:`optimize_for_inference`: Applies all portable inference-time algebraic fusions:
  1. ``ConvBNAct`` BatchNorm folding (84 layers in Base/Base-Uni).
  2. ``BNContrastiveHead`` BatchNorm folding into ``cls_preds.*.conv2`` (exact 768-d
     region embeddings preserved for retrieval and ``WeDetect-Anything``).
  3. ``RepBNContrastiveHead`` double ``1x1`` convolution fusion (collapsing
     ``256 -> 768 -> K`` + BN into a single ``256 -> K`` ``1x1`` convolution).
  4. ``ConvNeXtBlock`` LayerScale ``gamma`` folding into ``pwconv2``.
  5. ``ConvNeXtBlock`` and ``downsample_layers[1..3]`` LayerNorm affine folding into
     ``pwconv1`` and ``VALID``-padded ``2x2`` downsampling convolutions.
"""

from __future__ import annotations

from typing import Any

import jax
from flax import nnx

from wedetect_jax.backbones._convnext import ConvNeXt
from wedetect_jax.models._head import (
    BNContrastiveHead,
    RepBNContrastiveHead,
    YOLOWorldHeadModule,
)
from wedetect_jax.models._neck import ConvBNAct


def _is_dense_array_param(param: nnx.Param[Any] | None) -> bool:
    """Return True when ``param`` holds a plain ``jax.Array`` (not a Qwix QArray wrapper)."""
    return param is not None and isinstance(param[...], jax.Array)


def fold_batch_norm[M: nnx.Module](
    model: M,
    *,
    fold_rep_head: bool = True,
    fold_contrastive_bn: bool = False,
) -> M:
    """Return an inference copy of ``model`` with BatchNorm layers folded into convolutions.

    Folds every :class:`ConvBNAct` (84 layers in ``WeDetect-Base`` / ``WeDetect-Base-Uni``)
    and, when ``fold_rep_head=True``, every :class:`RepBNContrastiveHead` (3 levels in
    reparameterized ``WeDetect``) into its adjacent convolution's kernel and bias. When
    ``fold_contrastive_bn=True``, also folds :class:`BNContrastiveHead` BatchNorm into the
    immediately preceding ``cls_preds[i].conv2`` projection while keeping region embeddings
    numerically identical.

    Args:
        model: Source Flax NNX model (never mutated in-place).
        fold_rep_head: Whether to also fold ``RepBNContrastiveHead.norm`` into its ``1x1``
            classification convolution.
        fold_contrastive_bn: Whether to fold ``BNContrastiveHead.norm`` into
            ``YOLOWorldHeadModule.cls_preds[i].conv2``.

    Returns:
        Independent cloned module with BatchNorm layers algebraically folded for eval mode.
    """
    cloned = nnx.clone(model)
    for _, module in nnx.iter_modules(cloned):
        if isinstance(module, ConvBNAct) or (
            fold_rep_head and isinstance(module, RepBNContrastiveHead)
        ):
            module.fold_bn()
        elif fold_contrastive_bn and isinstance(module, YOLOWorldHeadModule):
            for cls_pred, contrast in zip(module.cls_preds, module.cls_contrasts, strict=True):
                if isinstance(contrast, BNContrastiveHead):
                    contrast.fold_bn_into_conv(cls_pred.conv2)
    return cloned


def optimize_for_inference[M: nnx.Module](
    model: M,
    *,
    fold_bn: bool = True,
    fold_contrastive_bn: bool = True,
    fold_rep_head: bool = True,
    fuse_rep_head: bool = True,
    fold_layer_scale: bool = True,
    fold_layernorm_affine: bool = True,
) -> M:
    """Return a portable, export-safe inference copy with algebraic graph fusions applied.

    Never mutates ``model`` in-place and never emits hardware-specific custom kernels; the
    returned module lowers identically across CPU, GPU, TPU, StableHLO, Orbax serving
    bundles, and raw PJRT AOT executables. All passes are idempotent.

    Args:
        model: Source Flax NNX model (``WeDetect``, ``WeDetectUni``, ``ConvNeXt``, etc.).
        fold_bn: Fold ``ConvBNAct`` BatchNorm layers into their preceding convolutions.
        fold_contrastive_bn: Fold ``BNContrastiveHead`` BatchNorm into ``cls_preds.*.conv2``
            (preserves exact normalized 768-d region embeddings for retrieval).
        fold_rep_head: Fold ``RepBNContrastiveHead`` BatchNorm into its ``1x1`` conv.
        fuse_rep_head: Collapse ``cls_preds.*.conv2 (256 -> 768) -> BN -> RepBNContrastiveHead
            (768 -> K)`` into a single ``256 -> K`` ``1x1`` convolution. Set ``False`` if
            ``return_embeds=True`` will be requested on a reparameterized detector.
        fold_layer_scale: Fold ``ConvNeXtBlock.gamma`` into ``pwconv2``.
        fold_layernorm_affine: Fold ``ConvNeXtBlock`` and ``downsample_layers[1..3]``
            ``LayerNorm`` affine parameters into ``pwconv1`` / ``2x2`` convs.

    Returns:
        Optimized inference clone of ``model``.
    """
    cloned = nnx.clone(model)
    for _, module in nnx.iter_modules(cloned):
        if fold_bn and isinstance(module, ConvBNAct):
            if _is_dense_array_param(module.conv.kernel):
                module.fold_bn()
        elif isinstance(module, YOLOWorldHeadModule):
            for cls_pred, contrast in zip(module.cls_preds, module.cls_contrasts, strict=True):
                if (
                    isinstance(contrast, BNContrastiveHead)
                    and fold_contrastive_bn
                    and _is_dense_array_param(cls_pred.conv2.kernel)
                ):
                    contrast.fold_bn_into_conv(cls_pred.conv2)
                elif isinstance(contrast, RepBNContrastiveHead):
                    if (
                        fuse_rep_head
                        and contrast.conv is not None
                        and _is_dense_array_param(cls_pred.conv2.kernel)
                        and _is_dense_array_param(contrast.conv.kernel)
                    ):
                        contrast.fuse_into_conv(cls_pred.conv2)
                    elif (
                        fold_rep_head
                        and contrast.conv is not None
                        and _is_dense_array_param(contrast.conv.kernel)
                    ):
                        contrast.fold_bn()
        elif isinstance(module, ConvNeXt) and (fold_layer_scale or fold_layernorm_affine):
            # Only fold ConvNeXt affines when dense float kernels are present (skip Qwix QArrays).
            all_dense = all(
                _is_dense_array_param(blk.pwconv1.kernel)
                and _is_dense_array_param(blk.pwconv2.kernel)
                for stage in module.stages
                for blk in stage
            )
            if all_dense:
                module.fold_inference_affines(
                    fold_layer_scale=fold_layer_scale,
                    fold_layernorm_affine=fold_layernorm_affine,
                )
    return cloned


__all__ = ["fold_batch_norm", "optimize_for_inference"]
