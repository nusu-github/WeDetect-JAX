"""Pure Flax NNX YOLO-World detection head, BNContrastiveHead, and DFL box decoding."""

from collections.abc import Sequence

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

from wedetect_jax.config import WeDetectConfig
from wedetect_jax.models.neck import ConvBNAct


def make_grid_priors(
    img_size: int,
    strides: Sequence[int] = (8, 16, 32),
    offset: float = 0.5,
    dtype: DTypeLike = jnp.float32,
) -> tuple[jax.Array, jax.Array]:
    """Generate concatenated anchor center points ``(N, 2)`` and strides ``(N, 1)``.

    Matches ``MlvlPointGenerator.grid_priors`` in ``deploy/test_coco_pytorch.py``.
    For ``img_size=640``, ``N = 80^2 + 40^2 + 20^2 = 8400``.
    For ``img_size=1280``, ``N = 160^2 + 80^2 + 40^2 = 33600``.
    """
    points_list = []
    strides_list = []
    for s in strides:
        h = img_size // s
        w = img_size // s
        shift_x = (jnp.arange(w, dtype=dtype) + offset) * float(s)
        shift_y = (jnp.arange(h, dtype=dtype) + offset) * float(s)
        yy, xx = jnp.meshgrid(shift_y, shift_x, indexing="ij")
        pts = jnp.stack([xx.reshape(-1), yy.reshape(-1)], axis=-1)
        st = jnp.full((h * w, 1), float(s), dtype=dtype)
        points_list.append(pts)
        strides_list.append(st)
    return jnp.concatenate(points_list, axis=0), jnp.concatenate(strides_list, axis=0)


class BNContrastiveHead(nnx.Module):
    """Batch-norm contrastive head matching PyTorch ``BNContrastiveHead``.

    PyTorch ``nn.BatchNorm2d(embed_dims, momentum=0.03, eps=0.001)`` maps to
    Flax ``nnx.BatchNorm(momentum=0.97, epsilon=1e-3)``.
    """

    def __init__(
        self,
        embed_dims: int,
        fused_bn: bool = False,
        dtype: DTypeLike = jnp.float32,
        param_dtype: DTypeLike = jnp.float32,
        *,
        rngs: nnx.Rngs,
    ):
        self.fused_bn = fused_bn
        self.norm = (
            None
            if fused_bn
            else nnx.BatchNorm(
                num_features=embed_dims,
                use_running_average=True,
                momentum=0.97,
                epsilon=1e-3,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
        )
        self.bias = nnx.Param(jnp.zeros((), dtype=param_dtype))
        self.logit_scale = nnx.Param(jnp.full((), -1.0, dtype=param_dtype))

    def normalize_visual(self, x: jax.Array) -> jax.Array:
        if self.norm is None:
            return x
        return self.norm(x)

    def score_from_visual(
        self,
        vis_normed: jax.Array,
        txt_feats: jax.Array,
        normalize_text: bool = True,
    ) -> jax.Array:
        """Compute per-class logits from BN-normalized visual features.

        Args:
            vis_normed: ``(B, H, W, C)`` BN-normalized visual embeddings.
            txt_feats: ``(K, C)`` or ``(B, K, C)`` text/prompt embeddings.
            normalize_text: Whether to L2-normalize ``txt_feats`` along ``-1``.

        Returns:
            Logits of shape ``(B, H, W, K)``.
        """
        if normalize_text:
            wf = txt_feats.astype(jnp.float32)
            norm = jnp.linalg.norm(wf, axis=-1, keepdims=True)
            w = (wf / jnp.maximum(norm, 1e-12)).astype(vis_normed.dtype)
        else:
            w = txt_feats.astype(vis_normed.dtype)

        if w.ndim == 2:
            logits = jnp.einsum("bhwc,kc->bhwk", vis_normed, w)
        else:
            logits = jnp.einsum("bhwc,bkc->bhwk", vis_normed, w)

        scale = jnp.exp(self.logit_scale[...].astype(jnp.float32)).astype(logits.dtype)
        bias = self.bias[...].astype(logits.dtype)
        return logits * scale + bias


class HeadBranch(nnx.Module):
    """Two 3x3 Conv-BN(eps=1e-3)-SiLU blocks followed by a 1x1 Conv projection."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        fused_bn: bool = False,
        dtype: DTypeLike = jnp.float32,
        param_dtype: DTypeLike = jnp.float32,
        *,
        rngs: nnx.Rngs,
    ):
        self.conv0 = ConvBNAct(
            in_channels,
            hidden_channels,
            kernel_size=3,
            stride=1,
            activation_type="silu",
            bn_eps=1e-3,
            bn_momentum=0.97,
            fused_bn=fused_bn,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.conv1 = ConvBNAct(
            hidden_channels,
            hidden_channels,
            kernel_size=3,
            stride=1,
            activation_type="silu",
            bn_eps=1e-3,
            bn_momentum=0.97,
            fused_bn=fused_bn,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.proj = nnx.Conv(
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

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.proj(self.conv1(self.conv0(x)))


class YOLOWorldHead(nnx.Module):
    """Multi-level YOLO-World head performing contrastive scoring and DFL decoding."""

    def __init__(
        self,
        cfg: WeDetectConfig,
        fused_bn: bool = False,
        dtype: DTypeLike = jnp.float32,
        param_dtype: DTypeLike = jnp.float32,
        *,
        rngs: nnx.Rngs,
    ):
        self.embed_dims = cfg.embed_dims
        self.reg_max = cfg.reg_max
        self.strides = cfg.strides
        self.num_levels = len(cfg.head_in_channels)

        cls_out_channels = 256
        reg_out_channels = max(16, cfg.head_in_channels[0] // 4, cfg.reg_max * 4)

        self.reg_preds = nnx.List(
            [
                HeadBranch(
                    in_ch,
                    reg_out_channels,
                    4 * cfg.reg_max,
                    fused_bn=fused_bn,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    rngs=rngs,
                )
                for in_ch in cfg.head_in_channels
            ]
        )
        self.cls_preds = nnx.List(
            [
                HeadBranch(
                    in_ch,
                    cls_out_channels,
                    cfg.embed_dims,
                    fused_bn=fused_bn,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    rngs=rngs,
                )
                for in_ch in cfg.head_in_channels
            ]
        )
        self.cls_contrasts = nnx.List(
            [
                BNContrastiveHead(
                    cfg.embed_dims,
                    fused_bn=fused_bn,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    rngs=rngs,
                )
                for _ in range(self.num_levels)
            ]
        )

    def __call__(
        self,
        neck_feats: list[jax.Array],
        txt_feats: jax.Array,
        img_size: int,
        normalize_text: bool = True,
        return_embeds: bool = False,
    ) -> tuple[jax.Array, ...]:
        """Decode multi-level neck features into xyxy boxes and sigmoid scores.

        Args:
            neck_feats: List of 3 NHWC arrays from ``CSPRepBiFPANNeck``.
            txt_feats: ``(K, C)`` or ``(B, K, C)`` class/prompt embeddings.
            img_size: Square letterbox input resolution (e.g. 640 or 1280).
            normalize_text: Whether to L2-normalize ``txt_feats`` inside the head.
            return_embeds: Also return per-anchor BN-normalized visual embeddings
                ``(B, N, C)`` (used by WeDetect-Uni / WeDetect-Anything).

        Returns:
            ``(bboxes, scores)`` or ``(bboxes, scores, embeds)`` where:
            - ``bboxes``: ``(B, N, 4)`` float32 xyxy in letterbox pixel coordinates.
            - ``scores``: ``(B, N, K)`` float32 sigmoid confidences.
            - ``embeds``: ``(B, N, C)`` visual embeddings (if ``return_embeds=True``).
        """
        proj = jnp.arange(self.reg_max, dtype=jnp.float32)
        cls_list = []
        dist_list = []
        embed_list = []

        for i in range(self.num_levels):
            feat = neck_feats[i]
            b, h, w, _ = feat.shape

            cls_raw = self.cls_preds[i](feat)
            cls_embed = self.cls_contrasts[i].normalize_visual(cls_raw)
            cls_logit = self.cls_contrasts[i].score_from_visual(
                cls_embed, txt_feats, normalize_text=normalize_text
            )
            cls_list.append(cls_logit.reshape(b, h * w, -1))
            if return_embeds:
                embed_list.append(cls_embed.reshape(b, h * w, self.embed_dims))

            # DFL distribution decoding in float32 for geometric precision.
            reg = self.reg_preds[i](feat).astype(jnp.float32)
            reg = reg.reshape(b, h * w, 4, self.reg_max)
            reg_dist = jnp.einsum("bnfr,r->bnf", jax.nn.softmax(reg, axis=-1), proj)
            dist_list.append(reg_dist)

        scores = jax.nn.sigmoid(jnp.concatenate(cls_list, axis=1).astype(jnp.float32))
        dist = jnp.concatenate(dist_list, axis=1)  # (B, N, 4)

        points, strides = make_grid_priors(img_size, self.strides, dtype=jnp.float32)
        lt = dist[..., :2] * strides[None, :, :]
        rb = dist[..., 2:] * strides[None, :, :]
        x1y1 = points[None, :, :] - lt
        x2y2 = points[None, :, :] + rb
        bboxes = jnp.concatenate([x1y1, x2y2], axis=-1)

        if return_embeds:
            embeds = jnp.concatenate(embed_list, axis=1)
            return bboxes, scores, embeds
        return bboxes, scores
