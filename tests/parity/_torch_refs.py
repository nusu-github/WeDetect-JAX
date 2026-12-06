"""Upstream PyTorch reference loaders, standalone mirrors, and weight-transfer helpers.

Imports mmcv-free modules directly from the upstream ``WeChatCV/WeDetect`` checkout
(``wedetect_anything/models.py``, ``deploy/test_coco_pytorch.py``,
``wedetect/models/assigner/utils.py``) and uses real HuggingFace ``transformers``
``XLMRobertaModel`` and ``Qwen3VLModel`` for language / referring parity.
For mmdet-registered losses and assigner classes whose files import ``mmdet``,
provides line-for-line pure-PyTorch mirrors matching upstream math identically.
"""

from __future__ import annotations

import gc
import importlib.util
import math
import sys
import types
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as torch_f
import torchvision

from tests.parity.conftest import get_upstream_root

if TYPE_CHECKING:
    from pathlib import Path

    from flax import nnx

    from wedetect_jax.backbones._convnext import ConvNeXt, ConvNeXtBlock
    from wedetect_jax.backbones._xlm_roberta import (
        XLMRobertaLanguageBackbone,
        XLMRobertaModel,
    )
    from wedetect_jax.models._detector import WeDetect
    from wedetect_jax.models._head import (
        BNContrastiveHead,
        ContrastiveHead,
        HeadBranch,
        RepBNContrastiveHead,
        YOLOWorldHeadModule,
    )
    from wedetect_jax.models._neck import (
        BepC3,
        BiFusion,
        BottleRep,
        ConvBNAct,
        CSPRepBiFPANNeck,
        RepBlock,
        TransposeBlock,
    )
    from wedetect_jax.models._uni import WeDetectUni
    from wedetect_jax.ref._llm import Qwen3VLRMSNorm, Qwen3VLTextModel
    from wedetect_jax.ref._model import MLP2xGELU, WeDetectRef, WeDetectRefBackbone
    from wedetect_jax.ref._vision import Qwen3VLVisionModel

_MODULE_CACHE: dict[str, types.ModuleType] = {}


def _load_py_module(cache_key: str, file_path: Path) -> types.ModuleType:
    """Dynamically load a Python file by path with caching."""
    if cache_key in _MODULE_CACHE:
        return _MODULE_CACHE[cache_key]
    if not file_path.is_file():
        pytest.skip(
            f"Upstream WeDetect checkout not found at {file_path}; set WEDETECT_UPSTREAM_DIR."
        )
    spec = importlib.util.spec_from_file_location(cache_key, str(file_path))
    if spec is None or spec.loader is None:
        msg = f"Could not create module spec for {file_path}"
        raise ImportError(msg)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[cache_key] = mod
    spec.loader.exec_module(mod)
    _MODULE_CACHE[cache_key] = mod
    return mod


def load_upstream_anything_models() -> types.ModuleType:
    """Load upstream ``wedetect_anything/models.py`` (zero mmcv/mmdet dependencies)."""
    return _load_py_module(
        "_upstream_wedetect_anything_models",
        get_upstream_root() / "wedetect_anything" / "models.py",
    )


def load_upstream_coco_pytorch() -> types.ModuleType:
    """Load upstream ``deploy/test_coco_pytorch.py`` (shimming optional pycocotools/tqdm)."""
    if "tqdm" not in sys.modules and importlib.util.find_spec("tqdm") is None:
        tqdm_mod = types.ModuleType("tqdm")
        tqdm_mod.tqdm = lambda it, *a, **kw: it  # type: ignore[attr-defined]
        sys.modules["tqdm"] = tqdm_mod
    if "pycocotools" not in sys.modules and importlib.util.find_spec("pycocotools") is None:
        pycoco_mod = types.ModuleType("pycocotools")
        coco_mod = types.ModuleType("pycocotools.coco")
        cocoeval_mod = types.ModuleType("pycocotools.cocoeval")
        coco_mod.COCO = object  # type: ignore[attr-defined]
        cocoeval_mod.COCOeval = object  # type: ignore[attr-defined]
        pycoco_mod.coco = coco_mod  # type: ignore[attr-defined]
        pycoco_mod.cocoeval = cocoeval_mod  # type: ignore[attr-defined]
        sys.modules["pycocotools"] = pycoco_mod
        sys.modules["pycocotools.coco"] = coco_mod
        sys.modules["pycocotools.cocoeval"] = cocoeval_mod

    return _load_py_module(
        "_upstream_deploy_test_coco_pytorch",
        get_upstream_root() / "deploy" / "test_coco_pytorch.py",
    )


def load_upstream_assigner_utils() -> types.ModuleType:
    """Load pure-PyTorch upstream ``wedetect/models/assigner/utils.py``."""
    return _load_py_module(
        "_upstream_assigner_utils",
        get_upstream_root() / "wedetect" / "models" / "assigner" / "utils.py",
    )


# --------------------------------------------------------------------------- #
#  Array layout, tolerance, randomization, and memory helpers                 #
# --------------------------------------------------------------------------- #
def nchw_to_nhwc(x: np.ndarray) -> np.ndarray:
    """Transpose 4D array from NCHW to NHWC."""
    return np.ascontiguousarray(np.transpose(x, (0, 2, 3, 1)))


def nhwc_to_nchw(x: np.ndarray) -> np.ndarray:
    """Transpose 4D array from NHWC to NCHW."""
    return np.ascontiguousarray(np.transpose(x, (0, 3, 1, 2)))


def max_abs_diff(a: np.ndarray | jax.Array, b: np.ndarray | jax.Array) -> float:
    """Return the maximum absolute element-wise difference between two arrays."""
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def cleanup_memory() -> None:
    """Clear JAX compilation caches and collect Python/PyTorch garbage."""
    jax.clear_caches()
    gc.collect()


def randomize_module_params(module: nn.Module, *, seed: int = 0) -> None:
    """Populate non-trivial BatchNorm stats, LayerScale gammas, alpha gates, and logit_scale.

    Ensures parity tests exercise non-identity normalization, non-trivial LayerScale
    and BottleRep residual gating, and non-zero contrastive biases.
    """
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, sub in module.named_modules():
            if isinstance(sub, nn.BatchNorm2d):
                if sub.weight is not None:
                    sub.weight.copy_(torch.empty_like(sub.weight).uniform_(0.5, 1.5, generator=gen))
                if sub.bias is not None:
                    sub.bias.copy_(torch.empty_like(sub.bias).uniform_(-0.3, 0.3, generator=gen))
                if sub.running_mean is not None:
                    sub.running_mean.copy_(
                        torch.empty_like(sub.running_mean).uniform_(-0.5, 0.5, generator=gen)
                    )
                if sub.running_var is not None:
                    sub.running_var.copy_(
                        torch.empty_like(sub.running_var).uniform_(0.5, 2.0, generator=gen)
                    )
            elif isinstance(sub, nn.LayerNorm):
                if sub.weight is not None:
                    sub.weight.copy_(torch.empty_like(sub.weight).uniform_(0.7, 1.3, generator=gen))
                if sub.bias is not None:
                    sub.bias.copy_(torch.empty_like(sub.bias).uniform_(-0.2, 0.2, generator=gen))
            elif type(sub).__name__ == "LayerNorm":
                sub_any: Any = sub
                if getattr(sub_any, "weight", None) is not None:
                    sub_any.weight.copy_(
                        torch.empty_like(sub_any.weight).uniform_(0.7, 1.3, generator=gen)
                    )
                if getattr(sub_any, "bias", None) is not None:
                    sub_any.bias.copy_(
                        torch.empty_like(sub_any.bias).uniform_(-0.2, 0.2, generator=gen)
                    )
            # Non-trivial LayerScale gamma, BottleRep alpha, contrastive logit_scale & bias.
            if hasattr(sub, "gamma") and isinstance(sub.gamma, nn.Parameter):
                sub.gamma.copy_(torch.empty_like(sub.gamma).uniform_(0.2, 1.2, generator=gen))
            if hasattr(sub, "alpha") and isinstance(sub.alpha, nn.Parameter):
                sub.alpha.copy_(torch.empty_like(sub.alpha).uniform_(0.3, 1.5, generator=gen))
            if hasattr(sub, "logit_scale") and isinstance(sub.logit_scale, nn.Parameter):
                sub.logit_scale.copy_(
                    torch.empty_like(sub.logit_scale).uniform_(-1.5, 0.5, generator=gen)
                )
            if (
                hasattr(sub, "bias")
                and isinstance(sub.bias, nn.Parameter)
                and sub.bias.ndim == 0
                and ("contrast" in name or type(sub).__name__.endswith("ContrastiveHead"))
            ):
                sub.bias.copy_(torch.empty_like(sub.bias).uniform_(-2.0, 1.0, generator=gen))


# --------------------------------------------------------------------------- #
#  Upstream-exact configurable PyTorch builders (ConvNeXt, Neck, Head)        #
# --------------------------------------------------------------------------- #
class TorchConvNeXtCustom(nn.Module):
    """Configurable ConvNeXt using exact upstream ``LayerNorm`` and ``Block`` classes."""

    def __init__(self, depths: tuple[int, int, int, int], dims: tuple[int, int, int, int]) -> None:
        super().__init__()
        up = load_upstream_anything_models()
        self.downsample_layers = nn.ModuleList()
        self.downsample_layers.append(
            nn.Sequential(
                nn.Conv2d(3, dims[0], kernel_size=4, stride=4),
                up.LayerNorm(dims[0], eps=1e-6, data_format="channels_first"),
            )
        )
        for i in range(3):
            self.downsample_layers.append(
                nn.Sequential(
                    up.LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                    nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
                )
            )
        self.stages = nn.ModuleList()
        for i in range(4):
            self.stages.append(
                nn.Sequential(
                    *[
                        up.Block(dim=dims[i], drop_path=0.0, layer_scale_init_value=1e-6)
                        for _ in range(depths[i])
                    ]
                )
            )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        outs = []
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
            outs.append(x)
        return tuple(outs)


class TorchNeckCustom(nn.Module):
    """Configurable CSPRepBiFPANNeck using upstream ConvBNReLU, BiFusion, BepC3."""

    def __init__(
        self,
        scale_factor: float = 0.125,
        num_repeats: tuple[int, int, int, int] = (2, 2, 2, 2),
        csp_e: float = 0.5,
    ) -> None:
        super().__init__()
        up = load_upstream_anything_models()
        channels_list = [64, 128, 256, 512, 1024, 256, 128, 128, 256, 256, 512]

        def c(i: int) -> int:
            return int(channels_list[i] * scale_factor)

        self.reduce_layer0 = up.ConvBNReLU(c(4), c(5), kernel_size=1, stride=1)
        self.Bifusion0 = up.BiFusion(in_channels=[c(3), c(2)], out_channels=c(5))
        self.Rep_p4 = up.BepC3(c(5), c(5), n=num_repeats[0], e=csp_e)

        self.reduce_layer1 = up.ConvBNReLU(c(5), c(6), kernel_size=1, stride=1)
        self.Bifusion1 = up.BiFusion(in_channels=[c(2), c(1)], out_channels=c(6))
        self.Rep_p3 = up.BepC3(c(6), c(6), n=num_repeats[1], e=csp_e)

        self.downsample2 = up.ConvBNReLU(c(6), c(7), kernel_size=3, stride=2)
        self.Rep_n3 = up.BepC3(c(6) + c(7), c(8), n=num_repeats[2], e=csp_e)

        self.downsample1 = up.ConvBNReLU(c(8), c(9), kernel_size=3, stride=2)
        self.Rep_n4 = up.BepC3(c(5) + c(9), c(10), n=num_repeats[3], e=csp_e)

    def forward(self, inputs: tuple[torch.Tensor, ...]) -> list[torch.Tensor]:
        x3, x2, x1, x0 = inputs
        fpn_out0 = self.reduce_layer0(x0)
        f_concat_layer0 = self.Bifusion0([fpn_out0, x1, x2])
        f_out0 = self.Rep_p4(f_concat_layer0)

        fpn_out1 = self.reduce_layer1(f_out0)
        f_concat_layer1 = self.Bifusion1([fpn_out1, x2, x3])
        pan_out2 = self.Rep_p3(f_concat_layer1)

        down_feat1 = self.downsample2(pan_out2)
        p_concat_layer1 = torch.cat([down_feat1, fpn_out1], 1)
        pan_out1 = self.Rep_n3(p_concat_layer1)

        down_feat0 = self.downsample1(pan_out1)
        p_concat_layer2 = torch.cat([down_feat0, fpn_out0], 1)
        pan_out0 = self.Rep_n4(p_concat_layer2)
        return [pan_out2, pan_out1, pan_out0]


class TorchRepBNContrastiveHead(nn.Module):
    """Exact mirror of upstream ``yolo_world_head.py::RepBNContrastiveHead``."""

    def __init__(self, embed_dims: int, num_guide_embeds: int) -> None:
        super().__init__()
        self.norm = nn.BatchNorm2d(embed_dims, momentum=0.03, eps=0.001)
        self.conv = nn.Conv2d(embed_dims, num_guide_embeds, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.norm(x))


class TorchContrastiveHead(nn.Module):
    """Exact mirror of upstream ``yolo_world_head.py::ContrastiveHead``."""

    def __init__(self, embed_dims: int) -> None:
        super().__init__()
        self.embed_dims = embed_dims
        self.bias = nn.Parameter(torch.zeros([]))
        self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1.0 / 0.07))

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        x = torch_f.normalize(x, dim=1, p=2)
        w = torch_f.normalize(w, dim=-1, p=2)
        x = torch.einsum("bchw,bkc->bkhw", x, w)
        return x * self.logit_scale.exp() + self.bias


class TorchYOLOWorldHeadCustom(nn.Module):
    """Configurable mirror of upstream ``YOLOWorldHeadModule`` supporting custom widths."""

    def __init__(
        self,
        in_channels: list[int],
        embed_dims: int,
        reg_max: int = 16,
        reg_out_channels: int = 64,
        cls_out_channels: int = 256,
        use_bn_head: bool = True,
    ) -> None:
        super().__init__()
        up = load_upstream_coco_pytorch()
        self.in_channels = in_channels
        self.embed_dims = embed_dims
        self.reg_max = reg_max
        self.featmap_strides = [8, 16, 32]
        self.num_levels = len(in_channels)
        self.reg_preds = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.cls_contrasts = nn.ModuleList()
        for c_in in in_channels:
            self.reg_preds.append(
                nn.Sequential(
                    nn.Conv2d(c_in, reg_out_channels, 3, 1, 1, bias=False),
                    nn.BatchNorm2d(reg_out_channels, momentum=0.03, eps=0.001),
                    nn.SiLU(),
                    nn.Conv2d(reg_out_channels, reg_out_channels, 3, 1, 1, bias=False),
                    nn.BatchNorm2d(reg_out_channels, momentum=0.03, eps=0.001),
                    nn.SiLU(),
                    nn.Conv2d(reg_out_channels, 4 * reg_max, 1),
                )
            )
            self.cls_preds.append(
                nn.Sequential(
                    nn.Conv2d(c_in, cls_out_channels, 3, 1, 1, bias=False),
                    nn.BatchNorm2d(cls_out_channels, momentum=0.03, eps=0.001),
                    nn.SiLU(),
                    nn.Conv2d(cls_out_channels, cls_out_channels, 3, 1, 1, bias=False),
                    nn.BatchNorm2d(cls_out_channels, momentum=0.03, eps=0.001),
                    nn.SiLU(),
                    nn.Conv2d(cls_out_channels, embed_dims, 1),
                )
            )
            if use_bn_head:
                self.cls_contrasts.append(up.BNContrastiveHead(embed_dims, use_einsum=True))
            else:
                self.cls_contrasts.append(TorchContrastiveHead(embed_dims))
        self.register_buffer("proj", torch.arange(reg_max, dtype=torch.float32), persistent=False)

    def forward_single(
        self,
        img_feat: torch.Tensor,
        level_idx: int,
        txt_feats: torch.Tensor,
        *,
        normalize_text: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, _, h, w = img_feat.shape
        cls_raw = self.cls_preds[level_idx](img_feat)
        contrast = self.cls_contrasts[level_idx]
        if isinstance(contrast, TorchContrastiveHead):
            cls_embed = torch_f.normalize(cls_raw, dim=1, p=2)
        else:
            cls_embed = contrast.norm(cls_raw)
        w_txt = torch_f.normalize(txt_feats, dim=-1, p=2) if normalize_text else txt_feats
        if w_txt.ndim == 2:
            cls_logit = torch.einsum("bchw,kc->bkhw", cls_embed, w_txt)
        else:
            cls_logit = torch.einsum("bchw,bkc->bkhw", cls_embed, w_txt)
        cls_logit = cls_logit * contrast.logit_scale.exp() + contrast.bias

        bbox_dist_preds = self.reg_preds[level_idx](img_feat)
        bbox_dist_flat = bbox_dist_preds.reshape(-1, 4, self.reg_max, h * w).permute(0, 3, 1, 2)
        proj: torch.Tensor = self.proj  # type: ignore[assignment]
        bbox_preds = bbox_dist_flat.softmax(3).matmul(proj.view(-1, 1)).squeeze(-1)
        bbox_preds = bbox_preds.transpose(1, 2).reshape(b, -1, h, w)
        return cls_logit, bbox_preds, bbox_dist_flat, cls_embed


# --------------------------------------------------------------------------- #
#  Pure-PyTorch mirrors of upstream assigner & losses                         #
# --------------------------------------------------------------------------- #
def torch_bbox_overlaps(
    pred: torch.Tensor,
    target: torch.Tensor,
    iou_mode: str = "ciou",
    eps: float = 1e-7,
) -> torch.Tensor:
    """Line-for-line mirror of upstream ``wedetect/models/losses/iou_loss.py::bbox_overlaps``."""
    bbox1_x1, bbox1_y1 = pred[..., 0], pred[..., 1]
    bbox1_x2, bbox1_y2 = pred[..., 2], pred[..., 3]
    bbox2_x1, bbox2_y1 = target[..., 0], target[..., 1]
    bbox2_x2, bbox2_y2 = target[..., 2], target[..., 3]

    overlap = (torch.min(bbox1_x2, bbox2_x2) - torch.max(bbox1_x1, bbox2_x1)).clamp(0) * (
        torch.min(bbox1_y2, bbox2_y2) - torch.max(bbox1_y1, bbox2_y1)
    ).clamp(0)
    w1, h1 = bbox1_x2 - bbox1_x1, bbox1_y2 - bbox1_y1
    w2, h2 = bbox2_x2 - bbox2_x1, bbox2_y2 - bbox2_y1
    union = (w1 * h1) + (w2 * h2) - overlap + eps
    h1 = bbox1_y2 - bbox1_y1 + eps
    h2 = bbox2_y2 - bbox2_y1 + eps
    ious = overlap / union

    if iou_mode == "ciou":
        enclose_x1y1 = torch.min(pred[..., :2], target[..., :2])
        enclose_x2y2 = torch.max(pred[..., 2:], target[..., 2:])
        enclose_wh = (enclose_x2y2 - enclose_x1y1).clamp(min=0)
        enclose_area = enclose_wh[..., 0] ** 2 + enclose_wh[..., 1] ** 2 + eps
        rho2 = ((bbox2_x1 + bbox2_x2) - (bbox1_x1 + bbox1_x2)) ** 2 / 4 + (
            (bbox2_y1 + bbox2_y2) - (bbox1_y1 + bbox1_y2)
        ) ** 2 / 4
        wh_ratio = (4 / (math.pi**2)) * torch.pow(
            torch.atan(w2 / h2) - torch.atan(w1 / h1),
            2,
        )
        with torch.no_grad():
            alpha = wh_ratio / (wh_ratio - ious + (1 + eps))
        ious = ious - ((rho2 / enclose_area) + (alpha * wh_ratio))

    return ious.clamp(min=-1.0, max=1.0)


class TorchBatchTaskAlignedAssigner(nn.Module):
    """Line-for-line mirror of upstream ``BatchTaskAlignedAssigner`` using upstream ``utils.py``."""

    def __init__(
        self,
        num_classes: int,
        topk: int = 10,
        alpha: float = 0.5,
        beta: float = 6.0,
        eps: float = 1e-9,
        use_ciou: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.topk = topk
        self.alpha = alpha
        self.beta = beta
        self.eps = eps
        self.use_ciou = use_ciou

    @torch.no_grad()
    def forward(
        self,
        pred_bboxes: torch.Tensor,
        pred_scores: torch.Tensor,
        priors: torch.Tensor,
        gt_labels: torch.Tensor,
        gt_bboxes: torch.Tensor,
        pad_bbox_flag: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        utils = load_upstream_assigner_utils()
        priors_xy = priors[:, :2]
        batch_size = pred_scores.size(0)
        num_gt = gt_bboxes.size(1)

        if num_gt == 0:
            return {
                "assigned_labels": gt_bboxes.new_full(
                    pred_scores[..., 0].shape, self.num_classes, dtype=torch.long
                ),
                "assigned_bboxes": gt_bboxes.new_zeros(pred_bboxes.shape),
                "assigned_scores": gt_bboxes.new_zeros(pred_scores.shape),
                "fg_mask_pre_prior": torch.zeros(pred_scores[..., 0].shape, dtype=torch.bool),
            }

        pred_scores_t = pred_scores.permute(0, 2, 1)
        gt_labels_l = gt_labels.to(torch.long)
        idx0 = torch.arange(end=batch_size).view(-1, 1).repeat(1, num_gt)
        idx1 = gt_labels_l.squeeze(-1).clamp(min=0)
        bbox_scores = pred_scores_t[idx0, idx1]
        if self.use_ciou:
            overlaps = torch_bbox_overlaps(
                pred_bboxes.unsqueeze(1),
                gt_bboxes.unsqueeze(2),
                iou_mode="ciou",
            ).clamp(0)
        else:
            overlaps = utils.yolov6_iou_calculator(gt_bboxes, pred_bboxes)

        alignment_metrics = bbox_scores.pow(self.alpha) * overlaps.pow(self.beta)
        is_in_gts = utils.select_candidates_in_gts(priors_xy, gt_bboxes, eps=self.eps)

        num_priors = alignment_metrics.shape[-1]
        k = min(self.topk, num_priors)
        _, topk_idxs = torch.topk(alignment_metrics * is_in_gts, k, dim=-1, largest=True)
        topk_mask = pad_bbox_flag.repeat([1, 1, k]).bool()
        topk_idxs = torch.where(topk_mask, topk_idxs, torch.zeros_like(topk_idxs))
        is_in_topk = torch_f.one_hot(topk_idxs, num_priors).sum(dim=-2)
        is_in_topk = torch.where(is_in_topk > 1, torch.zeros_like(is_in_topk), is_in_topk)
        is_in_topk = is_in_topk.to(alignment_metrics.dtype)

        pos_mask = is_in_topk * is_in_gts * pad_bbox_flag
        assigned_gt_idxs, fg_mask_pre_prior, pos_mask = utils.select_highest_overlaps(
            pos_mask, overlaps, num_gt
        )

        batch_ind = torch.arange(end=batch_size, dtype=torch.int64)[..., None]
        flat_gt_idxs = assigned_gt_idxs + batch_ind * num_gt
        assigned_labels = gt_labels.long().flatten()[flat_gt_idxs]
        assigned_bboxes = gt_bboxes.reshape([-1, 4])[flat_gt_idxs]
        assigned_labels = torch.where(assigned_labels < 0, 0, assigned_labels)
        assigned_scores = torch_f.one_hot(assigned_labels, self.num_classes).to(pred_scores.dtype)
        force_gt_scores_mask = fg_mask_pre_prior[:, :, None].repeat(1, 1, self.num_classes)
        assigned_scores = torch.where(
            force_gt_scores_mask > 0,
            assigned_scores,
            torch.zeros_like(assigned_scores),
        )

        alignment_metrics_pos = alignment_metrics * pos_mask
        pos_align_metrics = alignment_metrics_pos.max(dim=-1, keepdim=True)[0]
        pos_overlaps = (overlaps * pos_mask).max(dim=-1, keepdim=True)[0]
        norm_align_metric = (
            (alignment_metrics_pos * pos_overlaps / (pos_align_metrics + self.eps))
            .max(dim=-2)[0]
            .unsqueeze(-1)
        )
        assigned_scores = assigned_scores * norm_align_metric

        return {
            "assigned_labels": assigned_labels,
            "assigned_bboxes": assigned_bboxes,
            "assigned_scores": assigned_scores,
            "fg_mask_pre_prior": fg_mask_pre_prior.bool(),
        }


def torch_dfl_loss(pred: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """Line-for-line mirror of MMDet ``DistributionFocalLoss`` (unreduced elementwise)."""
    dis_left = label.long()
    dis_right = dis_left + 1
    weight_left = dis_right.float() - label
    weight_right = label - dis_left.float()
    return (
        torch_f.cross_entropy(pred, dis_left, reduction="none") * weight_left
        + torch_f.cross_entropy(pred, dis_right, reduction="none") * weight_right
    )


def torch_bbox2distance(
    points: torch.Tensor,
    bboxes: torch.Tensor,
    max_dis: float = 15.0,
    eps: float = 0.01,
) -> torch.Tensor:
    """Mirror of MMDet ``bbox2distance`` used in ``YOLOWorldHead.loss_by_feat``."""
    left = (points[..., 0] - bboxes[..., 0]).clamp(min=0.0, max=max_dis - eps)
    top = (points[..., 1] - bboxes[..., 1]).clamp(min=0.0, max=max_dis - eps)
    right = (bboxes[..., 2] - points[..., 0]).clamp(min=0.0, max=max_dis - eps)
    bottom = (bboxes[..., 3] - points[..., 1]).clamp(min=0.0, max=max_dis - eps)
    return torch.stack([left, top, right, bottom], dim=-1)


def torch_wedetect_detection_loss(
    cls_scores: torch.Tensor,
    bbox_preds: torch.Tensor,
    bbox_dist_preds: torch.Tensor,
    gt_bboxes: torch.Tensor,
    gt_labels: torch.Tensor,
    gt_mask: torch.Tensor,
    priors: torch.Tensor,
    strides: torch.Tensor,
    *,
    cls_weight: float = 0.5,
    bbox_weight: float = 7.5,
    dfl_weight: float = 0.375,
    reg_max: int = 16,
    topk: int = 10,
    alpha: float = 0.5,
    beta: float = 6.0,
    use_ciou: bool = True,
    scale_by_batch_size: bool = False,
) -> dict[str, torch.Tensor]:
    """Pure-PyTorch mirror of upstream ``YOLOWorldHead.loss_by_feat``."""
    batch_size, _, num_classes = cls_scores.shape
    assigner = TorchBatchTaskAlignedAssigner(
        num_classes=num_classes,
        topk=topk,
        alpha=alpha,
        beta=beta,
        use_ciou=use_ciou,
    )
    gt_labels_3d = gt_labels.unsqueeze(-1) if gt_labels.ndim == 2 else gt_labels
    pad_flag = (gt_mask.unsqueeze(-1) if gt_mask.ndim == 2 else gt_mask).float()
    gt_bboxes_clean = gt_bboxes * pad_flag

    assigned = assigner(
        bbox_preds.detach().float(),
        cls_scores.detach().float().sigmoid(),
        priors.float(),
        gt_labels_3d,
        gt_bboxes_clean.float(),
        pad_flag,
    )
    assigned_bboxes = assigned["assigned_bboxes"]
    assigned_scores = assigned["assigned_scores"]
    fg_mask = assigned["fg_mask_pre_prior"]

    assigned_scores_sum = assigned_scores.sum().clamp(min=1.0)
    loss_cls = (
        torch_f.binary_cross_entropy_with_logits(cls_scores, assigned_scores, reduction="sum")
        / assigned_scores_sum
    )

    stride_t = strides.reshape(1, -1, 1).float()
    pred_scaled = bbox_preds / stride_t
    assigned_scaled = assigned_bboxes / stride_t

    if fg_mask.sum() > 0:
        pred_pos = pred_scaled[fg_mask]
        assigned_pos = assigned_scaled[fg_mask]
        w_pos = assigned_scores.sum(-1)[fg_mask]
        ciou = torch_bbox_overlaps(pred_pos, assigned_pos, iou_mode="ciou")
        loss_bbox = ((1.0 - ciou) * w_pos).sum() / assigned_scores_sum

        pred_dist_pos = bbox_dist_preds.reshape(batch_size, -1, 4, reg_max)[fg_mask]
        target_ltrb = torch_bbox2distance(
            priors[:, :2] / strides.reshape(-1, 1),
            assigned_scaled,
            max_dis=float(reg_max - 1),
            eps=0.01,
        )
        target_ltrb_pos = target_ltrb[fg_mask]
        dfl_vals = torch_dfl_loss(
            pred_dist_pos.reshape(-1, reg_max),
            target_ltrb_pos.reshape(-1),
        )
        loss_dfl = (dfl_vals * w_pos.unsqueeze(-1).expand(-1, 4).reshape(-1)).sum() / (
            assigned_scores_sum
        )
    else:
        loss_bbox = bbox_preds.sum() * 0.0
        loss_dfl = bbox_dist_preds.sum() * 0.0

    batch_scale = float(batch_size) if scale_by_batch_size else 1.0
    l_cls = loss_cls * cls_weight * batch_scale
    l_bbox = loss_bbox * bbox_weight * batch_scale
    l_dfl = loss_dfl * dfl_weight * batch_scale
    return {
        "total_loss": l_cls + l_bbox + l_dfl,
        "loss_cls": l_cls,
        "loss_bbox": l_bbox,
        "loss_dfl": l_dfl,
        "num_positives": fg_mask.float().sum(),
    }


def torch_sigmoid_focal_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Line-for-line mirror of upstream ``qwen3vl_referring.py::sigmoid_focal_loss``."""
    prob = inputs.sigmoid()
    ce_loss = torch_f.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)
    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss
    return loss.mean()


# --------------------------------------------------------------------------- #
#  WeDetect-Ref PyTorch reference (real HF Qwen3VLModel + upstream referring) #
# --------------------------------------------------------------------------- #
def torch_gen_sineembed_for_position(pos_tensor: torch.Tensor, embedding_dim: int) -> torch.Tensor:
    """Line-for-line mirror of upstream ``qwen3vl_referring.py::gen_sineembed_for_position``."""
    dim = embedding_dim // pos_tensor.size(-1)
    scale = 2 * math.pi
    dim_t = torch.arange(dim, dtype=pos_tensor.dtype, device=pos_tensor.device)
    dim_t = 10000 ** (2 * (dim_t // 2) / dim)
    x_embed = pos_tensor[:, 0] * scale
    y_embed = pos_tensor[:, 1] * scale
    pos_x = x_embed[:, None] / dim_t
    pos_y = y_embed[:, None] / dim_t
    pos_x = torch.stack((pos_x[:, 0::2].sin(), pos_x[:, 1::2].cos()), dim=2).flatten(1)
    pos_y = torch.stack((pos_y[:, 0::2].sin(), pos_y[:, 1::2].cos()), dim=2).flatten(1)
    if pos_tensor.size(-1) == 2:
        return torch.cat((pos_y, pos_x), dim=1)
    if pos_tensor.size(-1) == 4:
        w_embed = pos_tensor[:, 2] * scale
        pos_w = w_embed[:, None] / dim_t
        pos_w = torch.stack((pos_w[:, 0::2].sin(), pos_w[:, 1::2].cos()), dim=2).flatten(1)
        h_embed = pos_tensor[:, 3] * scale
        pos_h = h_embed[:, None] / dim_t
        pos_h = torch.stack((pos_h[:, 0::2].sin(), pos_h[:, 1::2].cos()), dim=2).flatten(1)
        return torch.cat((pos_y, pos_x, pos_w, pos_h), dim=1)
    msg = f"Unknown pos_tensor shape(-1): {pos_tensor.size(-1)}"
    raise ValueError(msg)


def torch_box_xyxy_to_cxcywh(x: torch.Tensor) -> torch.Tensor:
    """Line-for-line mirror of upstream ``qwen3vl_referring.py::box_xyxy_to_cxcywh``."""
    x0, y0, x1, y1 = x.unbind(-1)
    return torch.stack([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0], dim=-1)


class TorchWeDetectRef(nn.Module):
    """HuggingFace Qwen3VLModel + upstream Qwen3VLGroundingForConditionalGeneration."""

    def __init__(self, hf_config: Any, object_token_id: int) -> None:
        super().__init__()
        from transformers import Qwen3VLModel

        self.config = hf_config
        self.object_token_id = object_token_id
        self.qwen3vl = Qwen3VLModel(hf_config)
        hidden = hf_config.text_config.hidden_size

        self.image_pos_projector = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        if hidden > 4000:
            self.object_vision_projector = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
            )
        else:
            self.object_vision_projector = nn.Sequential(
                nn.Linear(hidden * 7 * 7, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
            )
        self.object_pos_projector = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )

        self.second_scale_conv = nn.ConvTranspose2d(hidden, hidden // 2, kernel_size=2, stride=2)
        self.first_scale_conv1 = nn.ConvTranspose2d(hidden, hidden // 2, kernel_size=2, stride=2)
        self.first_scale_norm = nn.LayerNorm(hidden // 2)
        self.first_scale_act = nn.GELU()
        self.first_scale_conv2 = nn.ConvTranspose2d(
            hidden // 2, hidden // 4, kernel_size=2, stride=2
        )
        self.merge = nn.Linear(hidden // 4 + hidden // 2 + hidden, hidden)
        self.out_proj = nn.Linear(hidden, 1)

    @staticmethod
    def _generate_coordinate(featmap: torch.Tensor) -> torch.Tensor:
        h, w = featmap.shape[-2:]
        x_range = torch.linspace(0, int(w) - 1, int(w), device=featmap.device) / int(w)
        y_range = torch.linspace(0, int(h) - 1, int(h), device=featmap.device) / int(h)
        y, x = torch.meshgrid(y_range, x_range, indexing="ij")
        return torch.cat([x.unsqueeze(-1), y.unsqueeze(-1)], dim=-1)

    def forward(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        bboxes: list[list[list[float]]] | torch.Tensor,
        ori_shapes: list[tuple[int, int]] | torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.config.text_config.hidden_size
        merge_size = self.qwen3vl.visual.spatial_merge_size
        inputs_embeds = self.qwen3vl.get_input_embeddings()(input_ids)

        vis_out = self.qwen3vl.get_image_features(pixel_values, image_grid_thw, return_dict=True)
        image_embeds_tuple = vis_out.pooler_output
        raw_deepstack = vis_out.deepstack_features

        split_sizes = (image_grid_thw.prod(-1) // (merge_size**2)).tolist()
        scale3_feats = [feat.clone() for feat in image_embeds_tuple]
        if isinstance(raw_deepstack[-1], (tuple, list)):
            scale2_feats = raw_deepstack[-1]
            scale1_feats = raw_deepstack[-2]
            deepstack_for_lm = [torch.cat(feat, dim=0) for feat in raw_deepstack]
        else:
            scale2_feats = torch.split(raw_deepstack[-1], split_sizes)
            scale1_feats = torch.split(raw_deepstack[-2], split_sizes)
            deepstack_for_lm = raw_deepstack

        image_features = []
        object_features = []
        for i, (s1, s2, s3, ori_shape, feat_shape, bbox) in enumerate(
            zip(
                scale1_feats,
                scale2_feats,
                scale3_feats,
                ori_shapes,
                image_grid_thw,
                bboxes,
                strict=True,
            )
        ):
            t_g, h_g, w_g = [int(v) for v in feat_shape.tolist()]
            h_m = h_g // merge_size
            w_m = w_g // merge_size

            s1 = s1.reshape(t_g, h_m, w_m, hidden).permute(0, 3, 1, 2).contiguous()
            s1 = self.first_scale_conv1(s1).permute(0, 2, 3, 1)
            s1 = self.first_scale_act(self.first_scale_norm(s1)).permute(0, 3, 1, 2)
            s1 = self.first_scale_conv2(s1)

            s2 = s2.reshape(t_g, h_m, w_m, hidden).permute(0, 3, 1, 2).contiguous()
            s2 = self.second_scale_conv(s2)

            s3 = s3.reshape(t_g, h_m, w_m, hidden).permute(0, 3, 1, 2).contiguous()

            ori_w, ori_h = float(ori_shape[0]), float(ori_shape[1])
            bbox_t = torch.as_tensor(bbox, dtype=s3.dtype, device=s3.device)
            gt_bbox = bbox_t / (
                torch.tensor([ori_w, ori_h, ori_w, ori_h], dtype=s3.dtype, device=s3.device)
                / torch.tensor(
                    [w_m * 32, h_m * 32, w_m * 32, h_m * 32], dtype=s3.dtype, device=s3.device
                )
            )

            r1 = torchvision.ops.roi_align(s1.float(), [gt_bbox.float()], 7, 1 / 8).to(s3.dtype)
            r2 = torchvision.ops.roi_align(s2.float(), [gt_bbox.float()], 7, 1 / 16).to(s3.dtype)
            r3 = torchvision.ops.roi_align(s3.float(), [gt_bbox.float()], 7, 1 / 32).to(s3.dtype)

            img_coor = (self._generate_coordinate(s3) + 0.5).to(s3.dtype)
            img_coor = self.image_pos_projector(
                torch_gen_sineembed_for_position(img_coor.flatten(0, 1), hidden)
            )
            image_features.append(image_embeds_tuple[i] + img_coor)

            roi_feats = torch.cat([r1, r2, r3], dim=1).permute(0, 2, 3, 1)
            roi_feats = self.merge(roi_feats)
            roi_feats = self.object_vision_projector(roi_feats.flatten(1))
            box_coor = torch_box_xyxy_to_cxcywh(gt_bbox) / torch.tensor(
                [w_m * 32, h_m * 32, w_m * 32, h_m * 32], dtype=gt_bbox.dtype, device=gt_bbox.device
            )
            box_coor = self.object_pos_projector(torch_gen_sineembed_for_position(box_coor, hidden))
            object_features.append(roi_feats + box_coor)

        image_embeds_cat = torch.cat(image_features, dim=0)
        image_mask = (
            (input_ids == self.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
        )
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds_cat)

        object_mask = (input_ids == self.object_token_id).unsqueeze(-1).expand_as(inputs_embeds)
        inputs_embeds = inputs_embeds.masked_scatter(object_mask, torch.cat(object_features, dim=0))

        visual_pos_masks = image_mask[..., 0]
        mm_token_type_ids = (input_ids == self.config.image_token_id).to(torch.int32)
        position_ids, _ = self.qwen3vl.get_rope_index(
            input_ids,
            mm_token_type_ids=mm_token_type_ids,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
        )
        lm_out = self.qwen3vl.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_for_lm,
            use_cache=False,
        )
        hidden_states = lm_out.last_hidden_state
        logits = self.out_proj(hidden_states)
        probs = torch.sigmoid(logits)
        return logits, probs, hidden_states


# --------------------------------------------------------------------------- #
#  Weight-copy helpers: PyTorch nn.Module -> JAX Flax NNX                     #
# --------------------------------------------------------------------------- #
def _np(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()


def copy_conv2d(pt: nn.Conv2d, jx: nnx.Conv) -> None:
    """Copy ``nn.Conv2d`` (O, I/g, kH, kW) -> ``nnx.Conv`` (kH, kW, I/g, O)."""
    jx.kernel[...] = jnp.asarray(np.transpose(_np(pt.weight), (2, 3, 1, 0)))
    if pt.bias is not None and jx.bias is not None:
        jx.bias[...] = jnp.asarray(_np(pt.bias))


def copy_conv3d(pt: nn.Conv3d, jx: nnx.Conv) -> None:
    """Copy ``nn.Conv3d`` (O, I, kT, kH, kW) -> ``nnx.Conv`` (kT, kH, kW, I, O)."""
    jx.kernel[...] = jnp.asarray(np.transpose(_np(pt.weight), (2, 3, 4, 1, 0)))
    if pt.bias is not None and jx.bias is not None:
        jx.bias[...] = jnp.asarray(_np(pt.bias))


def copy_conv_transpose2d(pt: nn.ConvTranspose2d, jx: nnx.ConvTranspose) -> None:
    """Copy ``ConvTranspose2d`` (I, O, kH, kW) -> ``ConvTranspose(transpose_kernel=True)``."""
    jx.kernel[...] = jnp.asarray(np.transpose(_np(pt.weight), (2, 3, 1, 0)))
    if pt.bias is not None and jx.bias is not None:
        jx.bias[...] = jnp.asarray(_np(pt.bias))


def copy_linear(pt: nn.Linear, jx: nnx.Linear) -> None:
    """Copy ``nn.Linear`` (O, I) -> ``nnx.Linear`` (I, O)."""
    jx.kernel[...] = jnp.asarray(_np(pt.weight).T)
    if pt.bias is not None and jx.bias is not None:
        jx.bias[...] = jnp.asarray(_np(pt.bias))


def copy_layernorm(pt: Any, jx: nnx.LayerNorm) -> None:
    """Copy PyTorch ``nn.LayerNorm`` or upstream ConvNeXt ``LayerNorm`` -> ``nnx.LayerNorm``."""
    if jx.scale is not None:
        jx.scale[...] = jnp.asarray(_np(pt.weight))
    if jx.bias is not None:
        jx.bias[...] = jnp.asarray(_np(pt.bias))


def copy_batchnorm(pt: nn.BatchNorm2d, jx: nnx.BatchNorm) -> None:
    """Copy PyTorch ``nn.BatchNorm2d`` affine params and running stats -> ``nnx.BatchNorm``."""
    if pt.weight is not None and jx.scale is not None:
        jx.scale[...] = jnp.asarray(_np(pt.weight))
    if pt.bias is not None and jx.bias is not None:
        jx.bias[...] = jnp.asarray(_np(pt.bias))
    if pt.running_mean is not None:
        jx.mean[...] = jnp.asarray(_np(pt.running_mean))
    if pt.running_var is not None:
        jx.var[...] = jnp.asarray(_np(pt.running_var))


def copy_embed(pt: nn.Embedding, jx: nnx.Embed) -> None:
    """Copy ``nn.Embedding`` -> ``nnx.Embed``."""
    jx.embedding[...] = jnp.asarray(_np(pt.weight))


def copy_rmsnorm(pt: Any, jx: Qwen3VLRMSNorm) -> None:
    """Copy PyTorch ``RMSNorm`` weight -> ``Qwen3VLRMSNorm.scale``."""
    jx.scale[...] = jnp.asarray(_np(pt.weight))


def copy_convnext_block(pt: Any, jx: ConvNeXtBlock) -> None:
    """Copy upstream ConvNeXt ``Block`` -> ``ConvNeXtBlock``."""
    copy_conv2d(pt.dwconv, jx.dwconv)
    copy_layernorm(pt.norm, jx.norm)
    copy_linear(pt.pwconv1, jx.pwconv1)
    copy_linear(pt.pwconv2, jx.pwconv2)
    if pt.gamma is not None and jx.gamma is not None:
        jx.gamma[...] = jnp.asarray(_np(pt.gamma))


def copy_convnext(pt: Any, jx: ConvNeXt) -> None:
    """Copy upstream ``ConvNeXt`` -> JAX ``ConvNeXt``."""
    # Stem: [Conv2d, LayerNorm]
    copy_conv2d(pt.downsample_layers[0][0], jx.downsample_layers[0].layers[0])
    copy_layernorm(pt.downsample_layers[0][1], jx.downsample_layers[0].layers[1])
    # Intermediate downsamples: [LayerNorm, Conv2d]
    for i in range(1, 4):
        copy_layernorm(pt.downsample_layers[i][0], jx.downsample_layers[i].layers[0])
        copy_conv2d(pt.downsample_layers[i][1], jx.downsample_layers[i].layers[1])
    for i in range(4):
        for pt_blk, jx_blk in zip(pt.stages[i], jx.stages[i], strict=True):
            copy_convnext_block(pt_blk, jx_blk)


def copy_conv_bn_act(pt: Any, jx: ConvBNAct) -> None:
    """Copy upstream ``ConvBNReLU`` / ``ConvBNSiLU`` / ``ConvModule_torch`` -> ``ConvBNAct``."""
    mod = pt.block if hasattr(pt, "block") else pt
    copy_conv2d(mod.conv, jx.conv)
    copy_batchnorm(mod.bn, jx.bn)


def copy_transpose_block(pt: Any, jx: TransposeBlock) -> None:
    """Copy upstream ``Transpose`` -> ``TransposeBlock``."""
    copy_conv_transpose2d(pt.upsample_transpose, jx.upsample_transpose)


def copy_bottlerep(pt: Any, jx: BottleRep) -> None:
    """Copy upstream ``BottleRep`` -> JAX ``BottleRep``."""
    copy_conv_bn_act(pt.conv1, jx.conv1)
    copy_conv_bn_act(pt.conv2, jx.conv2)
    if isinstance(pt.alpha, nn.Parameter) and jx.alpha is not None:
        jx.alpha[...] = jnp.asarray(_np(pt.alpha))


def copy_repblock(pt: Any, jx: RepBlock) -> None:
    """Copy upstream ``RepBlock`` -> JAX ``RepBlock``."""
    copy_bottlerep(pt.conv1, jx.conv1)
    if pt.block is not None:
        for pt_blk, jx_blk in zip(pt.block, jx.block, strict=True):
            copy_bottlerep(pt_blk, jx_blk)


def copy_bepc3(pt: Any, jx: BepC3) -> None:
    """Copy upstream ``BepC3`` -> JAX ``BepC3``."""
    copy_conv_bn_act(pt.cv1, jx.cv1)
    copy_conv_bn_act(pt.cv2, jx.cv2)
    copy_conv_bn_act(pt.cv3, jx.cv3)
    copy_repblock(pt.m, jx.m)


def copy_bifusion(pt: Any, jx: BiFusion) -> None:
    """Copy upstream ``BiFusion`` -> JAX ``BiFusion``."""
    copy_conv_bn_act(pt.cv1, jx.cv1)
    copy_conv_bn_act(pt.cv2, jx.cv2)
    copy_conv_bn_act(pt.cv3, jx.cv3)
    copy_transpose_block(pt.upsample, jx.upsample)
    copy_conv_bn_act(pt.downsample, jx.downsample)


def copy_neck(pt: Any, jx: CSPRepBiFPANNeck) -> None:
    """Copy upstream ``CSPRepBiFPANNeck`` -> JAX ``CSPRepBiFPANNeck``."""
    copy_conv_bn_act(pt.reduce_layer0, jx.reduce_layer0)
    copy_bifusion(pt.Bifusion0, jx.bifusion0)
    copy_bepc3(pt.Rep_p4, jx.rep_p4)

    copy_conv_bn_act(pt.reduce_layer1, jx.reduce_layer1)
    copy_bifusion(pt.Bifusion1, jx.bifusion1)
    copy_bepc3(pt.Rep_p3, jx.rep_p3)

    copy_conv_bn_act(pt.downsample2, jx.downsample2)
    copy_bepc3(pt.Rep_n3, jx.rep_n3)

    copy_conv_bn_act(pt.downsample1, jx.downsample1)
    copy_bepc3(pt.Rep_n4, jx.rep_n4)


def copy_head_branch(pt_seq: nn.Sequential, jx: HeadBranch) -> None:
    """Copy upstream head branch ``Sequential(conv, bn, silu, ...)`` -> ``HeadBranch``."""
    copy_conv2d(pt_seq[0], jx.conv0.conv)  # type: ignore[arg-type]
    copy_batchnorm(pt_seq[1], jx.conv0.bn)  # type: ignore[arg-type]
    copy_conv2d(pt_seq[3], jx.conv1.conv)  # type: ignore[arg-type]
    copy_batchnorm(pt_seq[4], jx.conv1.bn)  # type: ignore[arg-type]
    copy_conv2d(pt_seq[6], jx.conv2)  # type: ignore[arg-type]


def copy_bn_contrastive_head(pt: Any, jx: BNContrastiveHead) -> None:
    """Copy upstream ``BNContrastiveHead`` -> JAX ``BNContrastiveHead``."""
    copy_batchnorm(pt.norm, jx.norm)
    jx.logit_scale[...] = jnp.asarray(_np(pt.logit_scale))
    jx.bias[...] = jnp.asarray(_np(pt.bias))


def copy_contrastive_head(pt: Any, jx: ContrastiveHead) -> None:
    """Copy ``TorchContrastiveHead`` -> JAX ``ContrastiveHead``."""
    jx.logit_scale[...] = jnp.asarray(_np(pt.logit_scale))
    jx.bias[...] = jnp.asarray(_np(pt.bias))


def copy_rep_bn_contrastive_head(pt: Any, jx: RepBNContrastiveHead) -> None:
    """Copy ``TorchRepBNContrastiveHead`` -> JAX ``RepBNContrastiveHead``."""
    copy_batchnorm(pt.norm, jx.norm)
    copy_conv2d(pt.conv, jx.conv)


def copy_head(pt: Any, jx: YOLOWorldHeadModule) -> None:
    """Copy upstream ``YOLOWorldHeadModule`` -> JAX ``YOLOWorldHeadModule``."""
    for i in range(jx.num_levels):
        copy_head_branch(pt.reg_preds[i], jx.reg_preds[i])
        copy_head_branch(pt.cls_preds[i], jx.cls_preds[i])
        pt_c = pt.cls_contrasts[i]
        jx_c: Any = jx.cls_contrasts[i]
        if hasattr(jx_c, "norm") and hasattr(jx_c, "logit_scale"):
            copy_bn_contrastive_head(pt_c, jx_c)
        elif hasattr(jx_c, "conv"):
            copy_rep_bn_contrastive_head(pt_c, jx_c)
        else:
            copy_contrastive_head(pt_c, jx_c)


def copy_xlm_roberta_model(pt: Any, jx: XLMRobertaModel) -> None:
    """Copy HuggingFace ``transformers.XLMRobertaModel`` -> JAX ``XLMRobertaModel``."""
    copy_embed(pt.embeddings.word_embeddings, jx.embeddings.word_embeddings)
    copy_embed(pt.embeddings.position_embeddings, jx.embeddings.position_embeddings)
    copy_embed(pt.embeddings.token_type_embeddings, jx.embeddings.token_type_embeddings)
    copy_layernorm(pt.embeddings.LayerNorm, jx.embeddings.layer_norm)

    for pt_layer, jx_layer in zip(pt.encoder.layer, jx.encoder.layers, strict=True):
        copy_linear(pt_layer.attention.self.query, jx_layer.attention.self_attn.query)
        copy_linear(pt_layer.attention.self.key, jx_layer.attention.self_attn.key)
        copy_linear(pt_layer.attention.self.value, jx_layer.attention.self_attn.value)
        copy_linear(pt_layer.attention.output.dense, jx_layer.attention.output.dense)
        copy_layernorm(pt_layer.attention.output.LayerNorm, jx_layer.attention.output.layer_norm)
        copy_linear(pt_layer.intermediate.dense, jx_layer.intermediate.dense)
        copy_linear(pt_layer.output.dense, jx_layer.output.dense)
        copy_layernorm(pt_layer.output.LayerNorm, jx_layer.output.layer_norm)

    if pt.pooler is not None and jx.pooler is not None:
        copy_linear(pt.pooler.dense, jx.pooler.dense)


def copy_xlm_roberta_language_backbone(
    pt_model: Any,
    pt_head: nn.Linear,
    jx: XLMRobertaLanguageBackbone,
) -> None:
    """Copy HF ``XLMRobertaModel`` + projection ``nn.Linear`` -> ``XLMRobertaLanguageBackbone``."""
    copy_xlm_roberta_model(pt_model, jx.model)
    copy_linear(pt_head, jx.head)


def copy_wedetect_vision(pt_backbone: Any, pt_neck: Any, pt_head: Any, jx: WeDetect) -> None:
    """Copy PyTorch vision tower (ConvNeXt + Neck + Head) into JAX ``WeDetect``."""
    copy_convnext(pt_backbone, jx.image_model)
    copy_neck(pt_neck, jx.neck)
    copy_head(pt_head, jx.bbox_head)


def copy_wedetect_uni(
    pt_backbone: Any,
    pt_neck: Any,
    pt_head: Any,
    pt_embeddings: torch.Tensor,
    jx: WeDetectUni,
) -> None:
    """Copy PyTorch proposal detector weights + learnable prompts into JAX ``WeDetectUni``."""
    copy_convnext(pt_backbone, jx.image_model)
    copy_neck(pt_neck, jx.neck)
    copy_head(pt_head, jx.bbox_head)
    jx.embeddings[...] = jnp.asarray(_np(pt_embeddings))


def copy_qwen3vl_vision(pt_vis: Any, jx_vis: Qwen3VLVisionModel) -> None:
    """Copy HuggingFace ``Qwen3VLVisionModel`` -> JAX ``Qwen3VLVisionModel``."""
    copy_conv3d(pt_vis.patch_embed.proj, jx_vis.patch_embed.proj)
    copy_embed(pt_vis.pos_embed, jx_vis.pos_embed)
    for pt_blk, jx_blk in zip(pt_vis.blocks, jx_vis.blocks, strict=True):
        copy_layernorm(pt_blk.norm1, jx_blk.norm1)
        copy_layernorm(pt_blk.norm2, jx_blk.norm2)
        copy_linear(pt_blk.attn.qkv, jx_blk.attn.qkv)
        copy_linear(pt_blk.attn.proj, jx_blk.attn.proj)
        copy_linear(pt_blk.mlp.linear_fc1, jx_blk.mlp.linear_fc1)
        copy_linear(pt_blk.mlp.linear_fc2, jx_blk.mlp.linear_fc2)
    copy_layernorm(pt_vis.merger.norm, jx_vis.merger.norm)
    copy_linear(pt_vis.merger.linear_fc1, jx_vis.merger.linear_fc1)
    copy_linear(pt_vis.merger.linear_fc2, jx_vis.merger.linear_fc2)
    for pt_m, jx_m in zip(pt_vis.deepstack_merger_list, jx_vis.deepstack_merger_list, strict=True):
        copy_layernorm(pt_m.norm, jx_m.norm)
        copy_linear(pt_m.linear_fc1, jx_m.linear_fc1)
        copy_linear(pt_m.linear_fc2, jx_m.linear_fc2)


def copy_qwen3vl_text(pt_lm: Any, jx_lm: Qwen3VLTextModel) -> None:
    """Copy HuggingFace ``Qwen3VLTextModel`` -> JAX ``Qwen3VLTextModel``."""
    copy_embed(pt_lm.embed_tokens, jx_lm.embed_tokens)
    for pt_l, jx_l in zip(pt_lm.layers, jx_lm.layers, strict=True):
        copy_linear(pt_l.self_attn.q_proj, jx_l.self_attn.q_proj)
        copy_linear(pt_l.self_attn.k_proj, jx_l.self_attn.k_proj)
        copy_linear(pt_l.self_attn.v_proj, jx_l.self_attn.v_proj)
        copy_linear(pt_l.self_attn.o_proj, jx_l.self_attn.o_proj)
        copy_rmsnorm(pt_l.self_attn.q_norm, jx_l.self_attn.q_norm)
        copy_rmsnorm(pt_l.self_attn.k_norm, jx_l.self_attn.k_norm)
        copy_linear(pt_l.mlp.gate_proj, jx_l.mlp.gate_proj)
        copy_linear(pt_l.mlp.up_proj, jx_l.mlp.up_proj)
        copy_linear(pt_l.mlp.down_proj, jx_l.mlp.down_proj)
        copy_rmsnorm(pt_l.input_layernorm, jx_l.input_layernorm)
        copy_rmsnorm(pt_l.post_attention_layernorm, jx_l.post_attention_layernorm)
    copy_rmsnorm(pt_lm.norm, jx_lm.norm)


def _copy_mlp2x(pt_seq: nn.Sequential, jx_mlp: MLP2xGELU) -> None:
    copy_linear(pt_seq[0], jx_mlp.fc1)  # type: ignore[arg-type]
    copy_linear(pt_seq[2], jx_mlp.fc2)  # type: ignore[arg-type]


def copy_wedetect_ref_backbone(pt_ref: TorchWeDetectRef, jx_bb: WeDetectRefBackbone) -> None:
    """Copy ``TorchWeDetectRef`` backbone weights into JAX ``WeDetectRefBackbone``."""
    copy_qwen3vl_vision(pt_ref.qwen3vl.visual, jx_bb.visual)
    copy_qwen3vl_text(pt_ref.qwen3vl.language_model, jx_bb.language_model)
    _copy_mlp2x(pt_ref.image_pos_projector, jx_bb.image_pos_projector)
    _copy_mlp2x(pt_ref.object_vision_projector, jx_bb.object_vision_projector)
    _copy_mlp2x(pt_ref.object_pos_projector, jx_bb.object_pos_projector)
    copy_conv_transpose2d(pt_ref.second_scale_conv, jx_bb.second_scale_conv)
    copy_conv_transpose2d(pt_ref.first_scale_conv1, jx_bb.first_scale_conv1)
    copy_layernorm(pt_ref.first_scale_norm, jx_bb.first_scale_norm)
    copy_conv_transpose2d(pt_ref.first_scale_conv2, jx_bb.first_scale_conv2)
    copy_linear(pt_ref.merge, jx_bb.merge)


def copy_wedetect_ref(pt_ref: TorchWeDetectRef, jx_ref: WeDetectRef) -> None:
    """Copy ``TorchWeDetectRef`` into JAX ``WeDetectRef``."""
    copy_wedetect_ref_backbone(pt_ref, jx_ref.model)
    copy_linear(pt_ref.out_proj, jx_ref.out_proj)
