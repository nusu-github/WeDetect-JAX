"""Top-level Flax NNX WeDetect, WeDetect-Uni, and WeDetect-Anything detectors (train & infer)."""

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

from wedetect_jax.config import WeDetectConfig
from wedetect_jax.models.convnext import ConvNeXtBackbone
from wedetect_jax.models.head import YOLOWorldHead
from wedetect_jax.models.neck import CSPRepBiFPANNeck
from wedetect_jax.types import DetectorTrainPreds


class PromptMLPAdapter(nnx.Module):
    """Optional 2-layer residual MLP adapter matching ``SimpleYOLOWorldDetector.adapter``."""

    def __init__(
        self,
        prompt_dim: int,
        dtype: DTypeLike = jnp.float32,
        param_dtype: DTypeLike = jnp.float32,
        *,
        rngs: nnx.Rngs,
    ):
        self.fc1 = nnx.Linear(
            prompt_dim, prompt_dim * 2, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.fc2 = nnx.Linear(
            prompt_dim * 2, prompt_dim, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        y = self.fc2(jax.nn.relu(self.fc1(x))) + x
        yf = y.astype(jnp.float32)
        inv_norm = jax.lax.rsqrt(jnp.sum(yf * yf, axis=-1, keepdims=True) + 1e-12)
        return (yf * inv_norm).astype(x.dtype)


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
        neck_feats = self.neck(img_feats, use_running_average=True)
        bboxes, scores = self.bbox_head(
            neck_feats,
            txt_feats,
            img_size=self.cfg.img_size,
            normalize_text=normalize_text,
            return_embeds=False,
        )
        return bboxes, scores

    def forward_train(
        self,
        image: jax.Array,
        txt_feats: jax.Array,
        *,
        normalize_text: bool = True,
        freeze_backbone: bool = False,
        freeze_neck: bool = False,
        freeze_head: bool = False,
    ) -> DetectorTrainPreds:
        """Training forward pass supporting per-component gradient stop and BN eval freeze."""
        assert not self.fused, "Training requires unfused BatchNorm layers (fused=False)."
        img_feats = self.backbone(image)
        if freeze_backbone:
            img_feats = (
                jax.lax.stop_gradient(img_feats[0]),
                jax.lax.stop_gradient(img_feats[1]),
                jax.lax.stop_gradient(img_feats[2]),
                jax.lax.stop_gradient(img_feats[3]),
            )
        neck_feats = self.neck(img_feats, use_running_average=freeze_neck)
        if freeze_neck:
            neck_feats = [jax.lax.stop_gradient(f) for f in neck_feats]
        return self.bbox_head.forward_train(
            neck_feats,
            txt_feats,
            img_size=self.cfg.img_size,
            normalize_text=normalize_text,
            use_running_average=freeze_head,
        )


class WeDetectProposalTower(nnx.Module):
    """WeDetect-Uni / WeDetect-Anything / Closed-Set ``SimpleYOLOWorldDetector``.

    Carries learnable prompt embeddings ``(num_prompts, embed_dims)`` (``256`` for
    ``WeDetect-Uni`` universal proposals, or ``K`` for Closed-Set fine-tuning initialized
    from pre-extracted ``.npy`` text embeddings).

    Input contract:
      - ``image``: ``(B, H, W, 3)`` RGB normalized to ``[0, 1]``.
    Output contract:
      - ``scores``: ``(B, N, num_prompts)`` float32 objectness/class confidences.
      - ``bboxes``: ``(B, N, 4)`` float32 xyxy in letterbox coordinates.
      - ``embeds``: ``(B, N, embed_dims)`` BN-normalized per-anchor visual embeddings.
    """

    def __init__(
        self,
        cfg: WeDetectConfig,
        dtype: DTypeLike = jnp.float32,
        param_dtype: DTypeLike = jnp.float32,
        fused: bool = False,
        num_prompts: int | None = None,
        use_mlp_adapter: bool = False,
        *,
        rngs: nnx.Rngs,
    ):
        self.cfg = cfg
        self.fused = fused
        n_prompts = cfg.num_prompts if num_prompts is None else num_prompts
        self.num_prompts = n_prompts
        self.backbone = ConvNeXtBackbone(
            cfg, fused_gamma=fused, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.neck = CSPRepBiFPANNeck(
            cfg, fused_bn=fused, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.bbox_head = YOLOWorldHead(
            cfg, fused_bn=fused, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.embeddings = nnx.Param(
            jax.random.normal(rngs.params(), (n_prompts, cfg.embed_dims), dtype=param_dtype) * 0.02
        )
        self.adapter = (
            PromptMLPAdapter(cfg.embed_dims, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
            if use_mlp_adapter
            else None
        )

    def _effective_prompts(self) -> jax.Array:
        emb = self.embeddings[...]
        if self.adapter is not None:
            emb = self.adapter(emb)
        return emb

    def __call__(
        self,
        image: jax.Array,
        *,
        normalize_prompts: bool = False,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        img_feats = self.backbone(image)
        neck_feats = self.neck(img_feats, use_running_average=True)
        # Upstream standalone inference scripts (generate_proposal.py, eval_recall.py,
        # extract_embedding.py, wedetect_anything/models.py) pass raw self.embeddings
        # without extra L2 normalization (norms ~0.70..1.07); set normalize_prompts=True
        # only when matching mmdet's dynamic BNContrastiveHead.forward normalization.
        bboxes, scores, embeds = self.bbox_head(
            neck_feats,
            self._effective_prompts(),
            img_size=self.cfg.img_size,
            normalize_text=normalize_prompts,
            return_embeds=True,
        )
        return scores, bboxes, embeds

    def forward_train(
        self,
        image: jax.Array,
        *,
        normalize_prompts: bool = True,
        freeze_backbone: bool = True,
        freeze_neck: bool = False,
        freeze_head: bool = False,
        freeze_prompt: bool = False,
    ) -> DetectorTrainPreds:
        """Training forward pass for Closed-Set or WeDetect-Uni fine-tuning.

        Matches mmdet ``SimpleYOLOWorldDetector`` where ``BNContrastiveHead.forward``
        applies ``F.normalize(w, dim=-1)`` (``normalize_prompts=True``) and frozen
        submodules keep ``BatchNorm`` running statistics fixed in eval mode.
        """
        assert not self.fused, "Training requires unfused BatchNorm layers (fused=False)."
        img_feats = self.backbone(image)
        if freeze_backbone:
            img_feats = (
                jax.lax.stop_gradient(img_feats[0]),
                jax.lax.stop_gradient(img_feats[1]),
                jax.lax.stop_gradient(img_feats[2]),
                jax.lax.stop_gradient(img_feats[3]),
            )
        neck_feats = self.neck(img_feats, use_running_average=freeze_neck)
        if freeze_neck:
            neck_feats = [jax.lax.stop_gradient(f) for f in neck_feats]
        prompts = self._effective_prompts()
        if freeze_prompt:
            prompts = jax.lax.stop_gradient(prompts)
        return self.bbox_head.forward_train(
            neck_feats,
            prompts,
            img_size=self.cfg.img_size,
            normalize_text=normalize_prompts,
            use_running_average=freeze_head,
        )

    def get_level_scale_bias_arrays(self) -> tuple[jax.Array, jax.Array]:
        """Return pure on-device ``(3,)`` float32 ``(exp(logit_scale), bias)`` arrays (zero D2H sync)."""
        scales = jnp.stack(
            [
                jnp.exp(c.logit_scale[...].astype(jnp.float32)).reshape(())
                for c in self.bbox_head.cls_contrasts
            ]
        )
        biases = jnp.stack(
            [c.bias[...].astype(jnp.float32).reshape(()) for c in self.bbox_head.cls_contrasts]
        )
        return scales, biases

    def get_level_scale_bias(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Host convenience tuple ``(scales, biases)`` for NumPy/JSON export outside ``@jax.jit``."""
        s_arr, b_arr = self.get_level_scale_bias_arrays()
        return tuple(float(v) for v in s_arr.tolist()), tuple(float(v) for v in b_arr.tolist())
