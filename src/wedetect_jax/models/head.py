"""Pure Flax NNX YOLO-World detection head, BNContrastiveHead, and DFL box decoding."""

import math
from collections.abc import Sequence

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

from wedetect_jax.config import WeDetectConfig
from wedetect_jax.models.neck import ConvBNAct
from wedetect_jax.types import DetectorTrainPreds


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
        bn_compute_dtype = jnp.float32 if jnp.dtype(dtype) == jnp.float16 else dtype
        self.norm = (
            None
            if fused_bn
            else nnx.BatchNorm(
                num_features=embed_dims,
                use_running_average=True,
                momentum=0.97,
                epsilon=1e-3,
                dtype=bn_compute_dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
        )
        self.bias = nnx.Param(jnp.full((), -math.log((1.0 - 0.01) / 0.01), dtype=param_dtype))
        self.logit_scale = nnx.Param(jnp.full((), -1.0, dtype=param_dtype))

    def normalize_visual(self, x: jax.Array, *, use_running_average: bool = True) -> jax.Array:
        if self.norm is None:
            return x
        in_dt = x.dtype
        bn_in = x.astype(jnp.float32) if in_dt == jnp.float16 else x
        return self.norm(bn_in, use_running_average=use_running_average).astype(in_dt)

    def score_from_visual(
        self,
        vis_normed: jax.Array,
        txt_feats: jax.Array,
        normalize_text: bool = True,
    ) -> jax.Array:
        """Compute per-class logits from BN-normalized visual features."""
        if normalize_text:
            wf = txt_feats.astype(jnp.float32)
            inv_norm = jax.lax.rsqrt(jnp.sum(wf * wf, axis=-1, keepdims=True) + 1e-12)
            w = (wf * inv_norm).astype(vis_normed.dtype)
        else:
            w = txt_feats.astype(vis_normed.dtype)

        if w.ndim == 3 and w.shape[0] == 1:
            w = w[0]

        if w.ndim == 2:
            logits = jnp.einsum(
                "bhwc,kc->bhwk", vis_normed, w, preferred_element_type=jnp.float32
            ).astype(vis_normed.dtype)
        elif w.shape[1] == 1:
            # Workaround OpenXLA `cublas-gemm-rewriter` bug: on batched dot `(B>=2, M, C) x (B, 1, C)`
            # + scalar bias (`f16[]` / `f32[]`), XLA bitcasts away `N=1` and binds the 0-D scalar bias
            # buffer as `__cublas$lt$matmul` `"epilogue":"BIAS"`, causing cuBLASLt to read `M` elements
            # out-of-bounds past the 1-element scalar (silent corruption or CUDA_ERROR_ILLEGAL_ADDRESS).
            logits = jnp.sum(
                vis_normed.astype(jnp.float32) * w.astype(jnp.float32)[:, None, None, 0, :],
                axis=-1,
                keepdims=True,
            ).astype(vis_normed.dtype)
        else:
            logits = jnp.einsum(
                "bhwc,bkc->bhwk", vis_normed, w, preferred_element_type=jnp.float32
            ).astype(vis_normed.dtype)

        scale = jnp.exp(jnp.squeeze(self.logit_scale[...]).astype(jnp.float32)).astype(logits.dtype)
        bias = jnp.squeeze(self.bias[...]).astype(logits.dtype)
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

    def __call__(self, x: jax.Array, *, use_running_average: bool = True) -> jax.Array:
        h = self.conv0(x, use_running_average=use_running_average)
        h = self.conv1(h, use_running_average=use_running_average)
        return self.proj(h)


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
        """Decode multi-level neck features into xyxy boxes and sigmoid scores."""
        proj = jnp.arange(self.reg_max, dtype=jnp.float32)
        cls_list = []
        dist_list = []
        embed_list = []

        for i in range(self.num_levels):
            feat = neck_feats[i]
            b, h, w, _ = feat.shape

            cls_raw = self.cls_preds[i](feat, use_running_average=True)
            cls_embed = self.cls_contrasts[i].normalize_visual(cls_raw, use_running_average=True)
            cls_logit = self.cls_contrasts[i].score_from_visual(
                cls_embed, txt_feats, normalize_text=normalize_text
            )
            cls_list.append(cls_logit.reshape(b, h * w, -1))
            if return_embeds:
                embed_list.append(cls_embed.reshape(b, h * w, self.embed_dims))

            reg = self.reg_preds[i](feat, use_running_average=True).astype(jnp.float32)
            reg = reg.reshape(b, h, w, 4, self.reg_max).reshape(b, h * w, 4, self.reg_max)
            reg_dist = jnp.einsum("bnfr,r->bnf", jax.nn.softmax(reg, axis=-1), proj)
            dist_list.append(reg_dist)

        scores = jax.nn.sigmoid(jnp.concatenate(cls_list, axis=1).astype(jnp.float32))
        dist = jnp.concatenate(dist_list, axis=1)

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

    def forward_train(
        self,
        neck_feats: list[jax.Array],
        txt_feats: jax.Array,
        img_size: int,
        *,
        normalize_text: bool = True,
        use_running_average: bool = False,
    ) -> DetectorTrainPreds:
        """Training forward pass returning raw logits, decoded xyxy boxes, and DFL logits."""
        proj = jnp.arange(self.reg_max, dtype=jnp.float32)
        cls_list = []
        dist_list = []
        dfl_list = []

        for i in range(self.num_levels):
            feat = neck_feats[i]
            b, h, w, _ = feat.shape

            cls_raw = self.cls_preds[i](feat, use_running_average=use_running_average)
            cls_embed = self.cls_contrasts[i].normalize_visual(
                cls_raw, use_running_average=use_running_average
            )
            cls_logit = self.cls_contrasts[i].score_from_visual(
                cls_embed, txt_feats, normalize_text=normalize_text
            )
            cls_list.append(cls_logit.reshape(b, h * w, -1).astype(jnp.float32))

            reg = self.reg_preds[i](feat, use_running_average=use_running_average).astype(
                jnp.float32
            )
            reg = reg.reshape(b, h, w, 4, self.reg_max).reshape(b, h * w, 4, self.reg_max)
            dfl_list.append(reg)
            reg_dist = jnp.einsum("bnfr,r->bnf", jax.nn.softmax(reg, axis=-1), proj)
            dist_list.append(reg_dist)

        cls_logits = jnp.concatenate(cls_list, axis=1)
        dist = jnp.concatenate(dist_list, axis=1)
        dfl_logits = jnp.concatenate(dfl_list, axis=1)

        points, strides = make_grid_priors(img_size, self.strides, dtype=jnp.float32)
        lt = dist[..., :2] * strides[None, :, :]
        rb = dist[..., 2:] * strides[None, :, :]
        pred_bboxes = jnp.concatenate([points[None, :, :] - lt, points[None, :, :] + rb], axis=-1)
        return DetectorTrainPreds(
            cls_logits=cls_logits,
            pred_bboxes=pred_bboxes,
            dfl_logits=dfl_logits,
            priors_xy=points,
            strides=strides,
        )
