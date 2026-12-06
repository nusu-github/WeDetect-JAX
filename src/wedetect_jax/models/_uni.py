"""WeDetect-Uni universal class-agnostic proposal generator and retrieval encoder."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx

from wedetect_jax.backbones._convnext import ConvNeXt
from wedetect_jax.backbones._xlm_roberta import l2_normalize
from wedetect_jax.models._config import (
    WeDetectTrainOutput,
    WeDetectUniConfig,
    WeDetectUniOutput,
    wedetect_base_uni_config,
    wedetect_large_uni_config,
    wedetect_micro_uni_config,
)
from wedetect_jax.models._head import YOLOWorldHeadModule
from wedetect_jax.models._neck import CSPRepBiFPANNeck


class WeDetectUni(nnx.Module):
    """WeDetect-Uni class-agnostic proposal generator & object retrieval encoder (NHWC).

    Shares the exact ``ConvNeXt -> CSPRepBiFPANNeck -> YOLOWorldHeadModule`` vision
    tower with :class:`WeDetect`, replacing the text encoder with a learnable
    objectness prompt bank ``embeddings`` of shape ``(num_prompts, embed_dims)``
    (``(256, 768)`` in official checkpoints).

    Args:
        config: Frozen :class:`WeDetectUniConfig`.
        rngs: NNX RNG collection for parameter initialization.
    """

    def __init__(self, config: WeDetectUniConfig, *, rngs: nnx.Rngs) -> None:
        self.config = config
        self.image_model = ConvNeXt(config.backbone, rngs=rngs)
        self.neck = CSPRepBiFPANNeck(config.neck, rngs=rngs)
        self.bbox_head = YOLOWorldHeadModule(config.head, rngs=rngs)

        # Match upstream SimpleYOLOWorldProposalDetector: L2-normalized Gaussian init.
        prompt_key = rngs.params()
        raw_prompts = jax.random.normal(
            prompt_key,
            (config.num_prompts, config.head.embed_dims),
            dtype=config.param_dtype,
        )
        self.embeddings = nnx.Param(l2_normalize(raw_prompts, axis=-1, eps=1e-12))

    def extract_feat(
        self,
        images: jax.Array,
        *,
        train: bool = False,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Run ``ConvNeXt -> CSPRepBiFPANNeck`` to produce ``(p3, p4, p5)``."""
        backbone_feats = self.image_model(images, train=train)
        return self.neck(backbone_feats, train=train)

    def get_level_grid_sizes(
        self,
        img_size: tuple[int, int] | None = None,
    ) -> tuple[int, ...]:
        """Return anchor count ``H_l * W_l`` per pyramid level for ``img_size``."""
        h, w = self.config.img_size if img_size is None else img_size
        return tuple((h // s) * (w // s) for s in self.config.head.featmap_strides)

    def get_anchor_scale_bias(
        self,
        img_size: tuple[int, int] | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Broadcast per-level ``(exp(logit_scale), bias)`` across all ``N`` anchors."""
        scales_lvl, biases_lvl = self.bbox_head.get_scale_bias()
        grid_sizes = self.get_level_grid_sizes(img_size)
        scales = jnp.concatenate(
            [jnp.full((n,), scales_lvl[i], dtype=jnp.float32) for i, n in enumerate(grid_sizes)],
            axis=0,
        )
        biases = jnp.concatenate(
            [jnp.full((n,), biases_lvl[i], dtype=jnp.float32) for i, n in enumerate(grid_sizes)],
            axis=0,
        )
        return scales, biases

    def forward_train(
        self,
        images: jax.Array,
        *,
        train: bool = True,
        normalize_prompts: bool = True,
    ) -> WeDetectTrainOutput:
        """Run the proposal vision tower and return per-level training tensors.

        Note:
            Defaults ``normalize_prompts=True`` during training to match MMDet's
            ``BNContrastiveHead.forward``; inference via :meth:`__call__` uses
            ``config.normalize_prompts`` (default ``False``).
        """
        feats = self.extract_feat(images, train=train)
        cls_scores, bbox_preds, bbox_dist_preds = self.bbox_head.forward_train(
            feats,
            self.embeddings[...],
            train=train,
            normalize_text=normalize_prompts,
        )
        featmap_sizes = [(f.shape[1], f.shape[2]) for f in feats]
        priors, strides = self.bbox_head.prior_generator.flatten_priors_and_strides(
            featmap_sizes, dtype=bbox_preds[0].dtype
        )
        return WeDetectTrainOutput(
            cls_scores=cls_scores,
            bbox_preds=bbox_preds,
            bbox_dist_preds=bbox_dist_preds,
            priors=priors,
            strides=strides,
        )

    def __call__(
        self,
        images: jax.Array,
        *,
        train: bool = False,
        normalize_prompts: bool | None = None,
    ) -> WeDetectUniOutput:
        """Generate class-agnostic proposals, region embeddings, and retrieval constants.

        Args:
            images: RGB NHWC images of shape ``(B, H, W, 3)`` scaled to ``[0, 1]``.
            train: Enables training mode (BN batch statistics, DropPath, remat).
            normalize_prompts: Optional override for L2-normalizing ``self.embeddings``.
                Defaults to ``self.config.normalize_prompts`` (``False`` matching
                ``generate_proposal.py`` and ``wedetect_anything/models.py``).

        Returns:
            :class:`WeDetectUniOutput` containing ``(scores, bboxes, cls_embeds,
            logit_scale_exp, bias)``.
        """
        feats = self.extract_feat(images, train=train)
        norm_flag = (
            self.config.normalize_prompts if normalize_prompts is None else normalize_prompts
        )
        scores, bboxes, cls_embeds = self.bbox_head.forward_infer(
            feats,
            self.embeddings[...],
            train=train,
            normalize_text=norm_flag,
        )
        logit_scale_exp, bias = self.bbox_head.get_scale_bias()
        return WeDetectUniOutput(
            scores=scores,
            bboxes=bboxes,
            cls_embeds=cls_embeds,
            logit_scale_exp=logit_scale_exp,
            bias=bias,
        )


def build_wedetect_uni(
    config: WeDetectUniConfig | str = "base-uni",
    *,
    rngs: nnx.Rngs | None = None,
    **kwargs: Any,
) -> WeDetectUni:
    """Build a :class:`WeDetectUni` proposal generator from a preset or config.

    Args:
        config: Either a :class:`WeDetectUniConfig` or one of
            ``"base-uni"`` (or ``"base"``), ``"large-uni"`` (or ``"large"``),
            ``"micro-uni"`` (or ``"micro"``).
        rngs: Optional NNX RNG collection (defaults to ``nnx.Rngs(0)``).
        **kwargs: Forwarded to the preset config factory when ``config`` is a string.

    Returns:
        Instantiated :class:`WeDetectUni` Flax NNX module.
    """
    if isinstance(config, str):
        presets = {
            "base": wedetect_base_uni_config,
            "base-uni": wedetect_base_uni_config,
            "large": wedetect_large_uni_config,
            "large-uni": wedetect_large_uni_config,
            "micro": wedetect_micro_uni_config,
            "micro-uni": wedetect_micro_uni_config,
        }
        if config not in presets:
            msg = f"Unknown WeDetect-Uni preset {config!r}; expected one of {tuple(presets)}."
            raise ValueError(msg)
        resolved = presets[config](**kwargs)
    else:
        if kwargs:
            msg = "Keyword arguments are only accepted when config is a preset name string."
            raise ValueError(msg)
        resolved = config

    init_rngs = rngs if rngs is not None else nnx.Rngs(0)
    return WeDetectUni(resolved, rngs=init_rngs)


__all__ = [
    "WeDetectUni",
    "build_wedetect_uni",
]
