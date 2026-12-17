"""Top-level Flax NNX WeDetect, WeDetect-Uni, and WeDetect-Anything detectors."""

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

from wedetect_jax.config import WeDetectConfig
from wedetect_jax.models.convnext import ConvNeXtBackbone
from wedetect_jax.models.head import YOLOWorldHead
from wedetect_jax.models.neck import CSPRepBiFPANNeck


class WeDetectVisionTower(nnx.Module):
    """Open-vocabulary WeDetect vision tower (ConvNeXt + CSPRepBiFPAN + YOLO-World Head).

    Input contract:
      - ``image``: ``(B, H, W, 3)`` RGB normalized to ``[0, 1]`` (``H == W == cfg.img_size``).
      - ``txt_feats``: ``(K, 768)`` or ``(B, K, 768)`` text embeddings.
    Output contract:
      - ``bboxes``: ``(B, N, 4)`` float32 xyxy in letterbox coordinates.
      - ``scores``: ``(B, N, K)`` float32 sigmoid confidences.
    """

    def __init__(
        self,
        cfg: WeDetectConfig,
        dtype: DTypeLike = jnp.float32,
        param_dtype: DTypeLike = jnp.float32,
        fused: bool = False,
        *,
        rngs: nnx.Rngs,
    ):
        self.cfg = cfg
        self.fused = fused
        self.backbone = ConvNeXtBackbone(
            cfg, fused_gamma=fused, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.neck = CSPRepBiFPANNeck(
            cfg, fused_bn=fused, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.bbox_head = YOLOWorldHead(
            cfg, fused_bn=fused, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )

    def __call__(
        self,
        image: jax.Array,
        txt_feats: jax.Array,
        normalize_text: bool = True,
    ) -> tuple[jax.Array, jax.Array]:
        img_feats = self.backbone(image)
        neck_feats = self.neck(img_feats)
        bboxes, scores = self.bbox_head(
            neck_feats,
            txt_feats,
            img_size=self.cfg.img_size,
            normalize_text=normalize_text,
            return_embeds=False,
        )
        return bboxes, scores


class WeDetectProposalTower(nnx.Module):
    """WeDetect-Uni / WeDetect-Anything class-agnostic proposal detector.

    Carries learnable objectness prompt embeddings ``(num_prompts, embed_dims)`` so
    no text input is needed at proposal extraction time.

    Input contract:
      - ``image``: ``(B, H, W, 3)`` RGB normalized to ``[0, 1]``.
    Output contract:
      - ``scores``: ``(B, N, num_prompts)`` float32 objectness confidences.
      - ``bboxes``: ``(B, N, 4)`` float32 xyxy in letterbox coordinates.
      - ``embeds``: ``(B, N, embed_dims)`` BN-normalized per-anchor visual embeddings.
    """

    def __init__(
        self,
        cfg: WeDetectConfig,
        dtype: DTypeLike = jnp.float32,
        param_dtype: DTypeLike = jnp.float32,
        fused: bool = False,
        *,
        rngs: nnx.Rngs,
    ):
        self.cfg = cfg
        self.fused = fused
        self.backbone = ConvNeXtBackbone(
            cfg, fused_gamma=fused, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.neck = CSPRepBiFPANNeck(
            cfg, fused_bn=fused, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.bbox_head = YOLOWorldHead(
            cfg, fused_bn=fused, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.embeddings = nnx.Param(jnp.zeros((cfg.num_prompts, cfg.embed_dims), dtype=param_dtype))

    def __call__(self, image: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        img_feats = self.backbone(image)
        neck_feats = self.neck(img_feats)
        # Note: upstream VisionProposalDeployModel uses raw self.embeddings without extra L2 norm
        # because the checkpoint already stores normalized embeddings (matches models.py:650).
        bboxes, scores, embeds = self.bbox_head(
            neck_feats,
            self.embeddings[...],
            img_size=self.cfg.img_size,
            normalize_text=False,
            return_embeds=True,
        )
        return scores, bboxes, embeds

    def get_level_scale_bias(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Return per-level ``(exp(logit_scale), bias)`` for WeDetect-Anything matching."""
        scales = tuple(
            float(jnp.exp(c.logit_scale[...]).reshape(())) for c in self.bbox_head.cls_contrasts
        )
        biases = tuple(float(c.bias[...].reshape(())) for c in self.bbox_head.cls_contrasts)
        return scales, biases
