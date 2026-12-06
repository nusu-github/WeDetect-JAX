"""Pure JAX losses and soft-target builders for WeDetect-Ref Stage 1/2/3 training.

Matches ``wedetect_ref/models/qwen3vl_referring.py`` (soft-IoU sigmoid focal loss) and
``wedetect_ref/sft_referring.py`` (proposal-to-GT soft IoU label assignment), plus masked
autoregressive language modeling cross-entropy for Stage 1/2 SFT.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import optax


def compute_referring_targets(
    proposals: jax.Array,
    gt_boxes: jax.Array,
    *,
    iou_thr: float = 0.5,
    gt_mask: jax.Array | None = None,
) -> jax.Array:
    """Compute soft referring IoU targets for proposal boxes against ground-truth boxes.

    Matches ``wedetect_ref/sft_referring.py``: for each proposal ``p``, computes
    ``max_iou = max_g IoU(p, g)`` and assigns ``max_iou`` if ``max_iou > iou_thr`` else ``0.0``.
    Supports unbatched ``(P, 4), (G, 4) -> (P,)`` and batched
    ``(B, P, 4), (B, G, 4) -> (B, P)`` inputs with static shapes.

    Args:
        proposals: Proposal ``xyxy`` boxes of shape ``(..., P, 4)``.
        gt_boxes: Ground-truth ``xyxy`` boxes of shape ``(..., G, 4)``.
        iou_thr: Strict IoU threshold above which proposals receive soft IoU targets
            (default ``0.5``).
        gt_mask: Optional boolean/float valid-GT mask of shape ``(..., G)`` for padded batches.

    Returns:
        ``float32`` soft targets of shape ``(..., P)`` in ``{0.0} U (iou_thr, 1.0]``.
    """
    props = proposals.astype(jnp.float32)
    gts = gt_boxes.astype(jnp.float32)

    if gts.shape[-2] == 0:
        return jnp.zeros(props.shape[:-1], dtype=jnp.float32)

    inter_lt = jnp.maximum(props[..., :, None, :2], gts[..., None, :, :2])
    inter_rb = jnp.minimum(props[..., :, None, 2:], gts[..., None, :, 2:])
    inter_wh = jnp.maximum(inter_rb - inter_lt, 0.0)
    inter = inter_wh[..., 0] * inter_wh[..., 1]

    area_p = jnp.maximum(props[..., 2] - props[..., 0], 0.0) * jnp.maximum(
        props[..., 3] - props[..., 1], 0.0
    )
    area_g = jnp.maximum(gts[..., 2] - gts[..., 0], 0.0) * jnp.maximum(
        gts[..., 3] - gts[..., 1], 0.0
    )
    union = area_p[..., :, None] + area_g[..., None, :] - inter
    ious = jnp.where(union > 0.0, inter / jnp.maximum(union, 1e-12), 0.0)

    if gt_mask is not None:
        ious = ious * (gt_mask[..., None, :] > 0).astype(jnp.float32)

    max_iou = jnp.max(ious, axis=-1)
    return jnp.where(max_iou > iou_thr, max_iou, 0.0)


def sigmoid_focal_loss(
    logits: jax.Array,
    targets: jax.Array,
    *,
    alpha: float = 0.25,
    gamma: float = 2.0,
    mask: jax.Array | None = None,
) -> jax.Array:
    """Compute RetinaNet / WeDetect-Ref sigmoid focal loss supporting continuous soft IoU targets.

    Matches ``wedetect_ref/models/qwen3vl_referring.py::sigmoid_focal_loss`` exactly:
    ``loss = alpha_t * (1 - p_t)^gamma * BCEWithLogits(logits, targets)``, averaged over all
    valid elements.

    Args:
        logits: Raw classifier logits of arbitrary shape (e.g. ``(B, P)`` or ``(P,)``).
        targets: Binary or continuous soft targets in ``[0, 1]`` matching ``logits.shape``.
        alpha: Positive-class balance factor in ``[0, 1]``; pass ``alpha < 0`` to disable alpha
            weighting.
        gamma: Focusing exponent ``>= 0`` (default ``2.0``).
        mask: Optional boolean/float mask of shape ``logits.shape`` restricting the mean to valid
            (unpadded) proposals.

    Returns:
        Scalar ``float32`` mean focal loss.
    """
    logits_f32 = logits.astype(jnp.float32)
    targets_f32 = targets.astype(jnp.float32)

    prob = jax.nn.sigmoid(logits_f32)
    ce_loss = optax.sigmoid_binary_cross_entropy(logits_f32, targets_f32)
    p_t = prob * targets_f32 + (1.0 - prob) * (1.0 - targets_f32)
    # Clamp base to non-negative; add tiny floor only when 0 < gamma < 1 to avoid inf derivative.
    base = jnp.maximum(1.0 - p_t, 1e-7 if 0.0 < gamma < 1.0 else 0.0)
    loss = ce_loss * jnp.power(base, gamma)

    if alpha >= 0.0:
        alpha_t = alpha * targets_f32 + (1.0 - alpha) * (1.0 - targets_f32)
        loss = alpha_t * loss

    if mask is None:
        return jnp.mean(loss)

    mask_f32 = (mask > 0).astype(jnp.float32)
    return jnp.sum(loss * mask_f32) / jnp.maximum(jnp.sum(mask_f32), 1.0)


def lm_cross_entropy_loss(
    logits: jax.Array,
    labels: jax.Array,
    *,
    ignore_index: int = -100,
    shift_labels: bool = False,
) -> jax.Array:
    """Compute masked autoregressive language modeling cross-entropy for WeDetect-Ref SFT.

    Args:
        logits: Vocabulary logits of shape ``(..., T, V)``.
        labels: Integer token IDs of shape ``(..., T)``, with non-supervised positions set to
            ``ignore_index`` (default ``-100``).
        ignore_index: Label value ignored when averaging the loss.
        shift_labels: When ``True``, shifts ``logits[..., :-1, :]`` against ``labels[..., 1:]``
            for causal next-token prediction.

    Returns:
        Scalar ``float32`` mean token cross-entropy loss (``0.0`` when all tokens are ignored).
    """
    if shift_labels:
        logits = logits[..., :-1, :]
        labels = labels[..., 1:]

    valid = labels != ignore_index
    safe_labels = jnp.where(valid, labels, 0).astype(jnp.int32)
    per_token = optax.softmax_cross_entropy_with_integer_labels(
        logits.astype(jnp.float32),
        safe_labels,
    )
    valid_f32 = valid.astype(jnp.float32)
    return jnp.sum(per_token * valid_f32) / jnp.maximum(jnp.sum(valid_f32), 1.0)
