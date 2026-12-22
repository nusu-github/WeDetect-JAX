"""Exact JAX port of WeDetect ``bbox_overlaps`` / ``mmyoloIoULoss`` (IoU / CIoU / GIoU / SIoU)."""

import math
from typing import Literal

import jax
import jax.numpy as jnp


def _cxcywh_to_xyxy(boxes: jax.Array) -> jax.Array:
    cx, cy, w, h = boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3]
    return jnp.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], axis=-1)


def bbox_overlaps(
    pred: jax.Array,
    target: jax.Array,
    iou_mode: Literal["iou", "ciou", "giou", "siou"] = "ciou",
    bbox_format: Literal["xyxy", "xywh"] = "xyxy",
    siou_theta: float = 4.0,
    eps: float = 1e-7,
) -> jax.Array:
    """Elementwise/broadcastable overlap matching ``wedetect/models/losses/iou_loss.py``.

    Faithfully preserves two YOLOv5 / WeDetect specifics:
      1. ``eps`` is added to ``h1`` and ``h2`` *after* computing ``union`` and *before* ``arctan``.
      2. ``alpha = stop_gradient(v / (v - ious + (1 + eps)))`` in CIoU mode.
    """
    work_dtype = (
        jnp.float64 if (pred.dtype == jnp.float64 or target.dtype == jnp.float64) else jnp.float32
    )
    pred_f = pred.astype(work_dtype)
    target_f = target.astype(work_dtype)
    if bbox_format == "xywh":
        pred_f = _cxcywh_to_xyxy(pred_f)
        target_f = _cxcywh_to_xyxy(target_f)
    elif bbox_format != "xyxy":
        raise ValueError(f"Unsupported bbox_format: {bbox_format!r}")

    b1_x1, b1_y1, b1_x2, b1_y2 = pred_f[..., 0], pred_f[..., 1], pred_f[..., 2], pred_f[..., 3]
    b2_x1, b2_y1, b2_x2, b2_y2 = (
        target_f[..., 0],
        target_f[..., 1],
        target_f[..., 2],
        target_f[..., 3],
    )

    inter_w = jnp.maximum(jnp.minimum(b1_x2, b2_x2) - jnp.maximum(b1_x1, b2_x1), 0.0)
    inter_h = jnp.maximum(jnp.minimum(b1_y2, b2_y2) - jnp.maximum(b1_y1, b2_y1), 0.0)
    overlap = inter_w * inter_h

    w1 = jnp.maximum(b1_x2 - b1_x1, 0.0)
    h1 = jnp.maximum(b1_y2 - b1_y1, 0.0)
    w2 = jnp.maximum(b2_x2 - b2_x1, 0.0)
    h2 = jnp.maximum(b2_y2 - b2_y1, 0.0)
    union = (w1 * h1) + (w2 * h2) - overlap + eps

    h1_eps = h1 + eps
    h2_eps = h2 + eps
    ious = overlap / union

    if iou_mode == "iou":
        return jnp.clip(ious, -1.0, 1.0)

    enc_x1 = jnp.minimum(b1_x1, b2_x1)
    enc_y1 = jnp.minimum(b1_y1, b2_y1)
    enc_x2 = jnp.maximum(b1_x2, b2_x2)
    enc_y2 = jnp.maximum(b1_y2, b2_y2)
    enclose_w = jnp.maximum(enc_x2 - enc_x1, 0.0)
    enclose_h = jnp.maximum(enc_y2 - enc_y1, 0.0)

    if iou_mode == "ciou":
        enclose_area = enclose_w * enclose_w + enclose_h * enclose_h + eps
        rho2 = (((b2_x1 + b2_x2) - (b1_x1 + b1_x2)) ** 2) * 0.25 + (
            ((b2_y1 + b2_y2) - (b1_y1 + b1_y2)) ** 2
        ) * 0.25
        wh_ratio = (4.0 / (math.pi * math.pi)) * (
            (jnp.arctan(w2 / h2_eps) - jnp.arctan(w1 / h1_eps)) ** 2
        )
        alpha = jax.lax.stop_gradient(wh_ratio / (wh_ratio - ious + (1.0 + eps)))
        ciou = ious - ((rho2 / enclose_area) + alpha * wh_ratio)
        return jnp.clip(ciou, -1.0, 1.0)

    if iou_mode == "giou":
        convex_area = enclose_w * enclose_h + eps
        giou = ious - (convex_area - union) / convex_area
        return jnp.clip(giou, -1.0, 1.0)

    if iou_mode == "siou":
        sigma_cw = (b2_x1 + b2_x2) * 0.5 - (b1_x1 + b1_x2) * 0.5 + eps
        sigma_ch = (b2_y1 + b2_y2) * 0.5 - (b1_y1 + b1_y2) * 0.5 + eps
        sigma = jnp.sqrt(sigma_cw * sigma_cw + sigma_ch * sigma_ch)
        sin_alpha = jnp.abs(sigma_ch) / jnp.maximum(sigma, eps)
        sin_beta = jnp.abs(sigma_cw) / jnp.maximum(sigma, eps)
        sin_alpha = jnp.where(sin_alpha <= math.sin(math.pi / 4.0), sin_alpha, sin_beta)
        angle_cost = jnp.cos(jnp.arcsin(jnp.clip(sin_alpha, -1.0, 1.0)) * 2.0 - math.pi / 2.0)
        rho_x = (sigma_cw / jnp.maximum(enclose_w, eps)) ** 2
        rho_y = (sigma_ch / jnp.maximum(enclose_h, eps)) ** 2
        gamma = 2.0 - angle_cost
        distance_cost = (1.0 - jnp.exp(-gamma * rho_x)) + (1.0 - jnp.exp(-gamma * rho_y))
        omiga_w = jnp.abs(w1 - w2) / jnp.maximum(jnp.maximum(w1, w2), eps)
        omiga_h = jnp.abs(h1_eps - h2_eps) / jnp.maximum(jnp.maximum(h1_eps, h2_eps), eps)
        shape_cost = ((1.0 - jnp.exp(-omiga_w)) ** siou_theta) + (
            (1.0 - jnp.exp(-omiga_h)) ** siou_theta
        )
        return jnp.clip(ious - (distance_cost + shape_cost) * 0.5, -1.0, 1.0)

    raise ValueError(f"Unsupported iou_mode: {iou_mode!r}")
