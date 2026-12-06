"""Dual-tower WeDetect open-vocabulary detector implemented in Flax NNX (NHWC)."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

from flax import nnx

if TYPE_CHECKING:
    import jax

from wedetect_jax.backbones._convnext import ConvNeXt
from wedetect_jax.backbones._xlm_roberta import XLMRobertaLanguageBackbone
from wedetect_jax.models._config import (
    WeDetectConfig,
    WeDetectOutput,
    WeDetectTrainOutput,
    wedetect_base_config,
    wedetect_large_config,
    wedetect_micro_config,
    wedetect_tiny_config,
)
from wedetect_jax.models._head import (
    BNContrastiveHead,
    ContrastiveHeadType,
    RepBNContrastiveHead,
    YOLOWorldHeadModule,
)
from wedetect_jax.models._neck import CSPRepBiFPANNeck


class WeDetect(nnx.Module):
    """WeDetect dual-tower open-vocabulary object detector (NHWC).

    Vision tower: ``ConvNeXt -> CSPRepBiFPANNeck -> YOLOWorldHeadModule``.
    Language tower: ``XLMRobertaLanguageBackbone`` (optional; ``None`` for
    vision-only or reparameterized closed-set inference).

    Args:
        config: Frozen :class:`WeDetectConfig`.
        rngs: NNX RNG collection for parameter initialization and dropout.
    """

    def __init__(
        self,
        config: WeDetectConfig,
        *,
        rngs: nnx.Rngs,
        _vision_components: tuple[ConvNeXt, CSPRepBiFPANNeck, YOLOWorldHeadModule] | None = None,
    ) -> None:
        self.config = config
        if _vision_components is not None:
            self.image_model, self.neck, self.bbox_head = _vision_components
        else:
            self.image_model = ConvNeXt(config.backbone, rngs=rngs)
            self.neck = CSPRepBiFPANNeck(config.neck, rngs=rngs)
            self.bbox_head = YOLOWorldHeadModule(config.head, rngs=rngs)

        self.text_model: XLMRobertaLanguageBackbone | None = (
            XLMRobertaLanguageBackbone(
                config.text,
                embed_dims=config.head.embed_dims,
                normalize=True,
                rngs=rngs,
            )
            if config.text is not None
            else None
        )

    def encode_text(
        self,
        input_ids: jax.Array,
        attention_mask: jax.Array | None = None,
        *,
        train: bool = False,
        normalize: bool | None = None,
    ) -> jax.Array:
        """Encode tokenized class prompts into ``(K, embed_dims)`` text embeddings.

        Args:
            input_ids: Integer token IDs of shape ``(K, L)``.
            attention_mask: Optional binary mask of shape ``(K, L)``.
            train: Enables language encoder dropout/remat when ``True``.
            normalize: Optional override for L2 normalization.

        Returns:
            Text embeddings of shape ``(K, embed_dims)``.
        """
        if self.text_model is None:
            msg = (
                "Cannot call encode_text() because this WeDetect instance has no text_model "
                "(constructed with include_text=False or reparameterized for closed-set inference)."
            )
            raise RuntimeError(msg)
        return self.text_model(
            input_ids,
            attention_mask,
            train=train,
            normalize=normalize,
        )

    def extract_feat(
        self,
        images: jax.Array,
        *,
        train: bool = False,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Run ``ConvNeXt -> CSPRepBiFPANNeck`` to produce ``(p3, p4, p5)``."""
        backbone_feats = self.image_model(images, train=train)
        return self.neck(backbone_feats, train=train)

    def forward_vision(
        self,
        images: jax.Array,
        text_embeddings: jax.Array | None = None,
        *,
        return_embeds: bool = False,
        train: bool = False,
        normalize_text: bool = True,
    ) -> WeDetectOutput:
        """Run the vision tower and contrastive head to produce decoded detections.

        Args:
            images: RGB NHWC images of shape ``(B, H, W, 3)`` scaled to ``[0, 1]``.
            text_embeddings: Class embeddings ``(K, C)`` or ``(B, K, C)``; may be
                ``None`` when the head has been reparameterized via :meth:`reparameterize`.
            return_embeds: Include per-anchor normalized region embeddings in the output.
            train: Use batch statistics for BatchNorm and enable stochastic depth.
            normalize_text: Whether to L2-normalize ``text_embeddings``.

        Returns:
            :class:`WeDetectOutput` with ``scores [B, N, K]``, ``bboxes [B, N, 4]``,
            and optional ``cls_embeds [B, N, C]``.
        """
        feats = self.extract_feat(images, train=train)
        scores, bboxes, cls_embeds = self.bbox_head.forward_infer(
            feats,
            text_embeddings,
            train=train,
            normalize_text=normalize_text,
            return_embeds=return_embeds,
        )
        return WeDetectOutput(
            scores=scores,
            bboxes=bboxes,
            cls_embeds=cls_embeds if return_embeds else None,
        )

    def forward_train(
        self,
        images: jax.Array,
        text_embeddings: jax.Array | None = None,
        *,
        train: bool = True,
        normalize_text: bool = True,
    ) -> WeDetectTrainOutput:
        """Run the vision tower and return per-level raw tensors for detection losses.

        Args:
            images: RGB NHWC images of shape ``(B, H, W, 3)`` scaled to ``[0, 1]``.
            text_embeddings: Class embeddings ``(K, C)`` or ``(B, K, C)``.
            train: Enables training mode (BN batch stats, DropPath, remat).
            normalize_text: Whether to L2-normalize ``text_embeddings``.

        Returns:
            :class:`WeDetectTrainOutput` containing per-level ``cls_scores``,
            ``bbox_preds``, ``bbox_dist_preds``, and flattened ``priors``/``strides``.
        """
        feats = self.extract_feat(images, train=train)
        cls_scores, bbox_preds, bbox_dist_preds = self.bbox_head.forward_train(
            feats,
            text_embeddings,
            train=train,
            normalize_text=normalize_text,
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
        text_embeddings: jax.Array | None = None,
        *,
        return_embeds: bool = False,
        train: bool = False,
        normalize_text: bool = True,
    ) -> WeDetectOutput:
        """Alias for :meth:`forward_vision`."""
        return self.forward_vision(
            images,
            text_embeddings,
            return_embeds=return_embeds,
            train=train,
            normalize_text=normalize_text,
        )

    def reparameterize(
        self,
        text_embeddings: jax.Array,
        *,
        normalize_text: bool = True,
        rngs: nnx.Rngs | None = None,
    ) -> WeDetect:
        """Return a closed-set ``WeDetect`` with ``RepBNContrastiveHead`` and ``text_model=None``.

        Fuses fixed ``text_embeddings`` of shape ``(K, embed_dims)`` (or ``(1, K, embed_dims)``)
        into each pyramid level's ``1x1`` convolution so inference requires only
        ``rep_model(images)`` with zero text-encoder overhead — ideal for PJRT/StableHLO
        export and fixed-vocabulary production deployment.

        Args:
            text_embeddings: Fixed vocabulary embeddings ``(K, embed_dims)`` or
                ``(1, K, embed_dims)``.
            normalize_text: Whether to L2-normalize ``text_embeddings`` before fusing.
            rngs: Optional RNGs used during module construction.

        Returns:
            Independent reparameterized :class:`WeDetect` copy (does not mutate ``self``).
        """
        init_rngs = rngs if rngs is not None else nnx.Rngs(0)
        cloned_image = nnx.clone(self.image_model)
        cloned_neck = nnx.clone(self.neck)
        cloned_head = nnx.clone(self.bbox_head)

        rep_contrasts: list[ContrastiveHeadType] = []
        for idx, contrast in enumerate(cloned_head.cls_contrasts):
            if not isinstance(contrast, BNContrastiveHead):
                msg = (
                    f"reparameterize() requires BNContrastiveHead at level {idx}, "
                    f"got {type(contrast).__name__}."
                )
                raise TypeError(msg)
            rep_contrasts.append(
                RepBNContrastiveHead.reparameterize_from_text_embeddings(
                    contrast,
                    text_embeddings,
                    normalize_text=normalize_text,
                    rngs=init_rngs,
                )
            )
        cloned_head.cls_contrasts = nnx.List(rep_contrasts)

        rep_config = replace(self.config, text=None)
        return WeDetect(
            rep_config,
            rngs=init_rngs,
            _vision_components=(cloned_image, cloned_neck, cloned_head),
        )


def build_wedetect(
    config: WeDetectConfig | str = "base",
    *,
    rngs: nnx.Rngs | None = None,
    **kwargs: Any,
) -> WeDetect:
    """Build a :class:`WeDetect` detector from a preset name or :class:`WeDetectConfig`.

    Args:
        config: Either a :class:`WeDetectConfig` instance or one of
            ``"tiny"``, ``"base"``, ``"large"``, ``"micro"``.
        rngs: Optional NNX RNG collection (defaults to ``nnx.Rngs(0)``).
        **kwargs: Forwarded to the preset config factory when ``config`` is a string.

    Returns:
        Instantiated :class:`WeDetect` Flax NNX module.
    """
    if isinstance(config, str):
        presets = {
            "tiny": wedetect_tiny_config,
            "base": wedetect_base_config,
            "large": wedetect_large_config,
            "micro": wedetect_micro_config,
        }
        if config not in presets:
            msg = f"Unknown WeDetect preset {config!r}; expected one of {tuple(presets)}."
            raise ValueError(msg)
        resolved = presets[config](**kwargs)
    else:
        if kwargs:
            msg = "Keyword arguments are only accepted when config is a preset name string."
            raise ValueError(msg)
        resolved = config

    init_rngs = rngs if rngs is not None else nnx.Rngs(0)
    return WeDetect(resolved, rngs=init_rngs)


__all__ = [
    "WeDetect",
    "build_wedetect",
]
