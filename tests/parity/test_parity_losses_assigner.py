"""Numerical parity tests for BatchTaskAlignedAssigner, CIoU, DFL, BCE, and referring focal loss."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from wedetect_jax.losses import (
    DetectionLossConfig,
    TaskAlignedAssignerConfig,
    batch_task_aligned_assign,
    bbox_overlaps_ciou,
    bce_with_logits_loss,
    ciou_loss,
    dfl_loss,
    sigmoid_focal_loss,
    wedetect_detection_loss,
)
from wedetect_jax.models import MlvlPointGenerator

torch = pytest.importorskip("torch")

from tests.parity._torch_refs import (  # noqa: E402
    TorchBatchTaskAlignedAssigner,
    cleanup_memory,
    max_abs_diff,
    torch_bbox_overlaps,
    torch_dfl_loss,
    torch_sigmoid_focal_loss,
    torch_wedetect_detection_loss,
)

pytestmark = pytest.mark.parity


def _make_synthetic_detection_batch(
    seed: int = 0,
    batch_size: int = 2,
    num_classes: int = 5,
    max_gt: int = 4,
    reg_max: int = 16,
) -> dict[str, np.ndarray]:
    """Generate realistic multi-level predictions and overlapping/padded GT boxes."""
    rng = np.random.default_rng(seed)
    gen = MlvlPointGenerator(strides=(8, 16, 32), offset=0.5)
    priors, strides = gen.flatten_priors_and_strides([(8, 8), (4, 4), (2, 2)])
    priors_np = np.array(priors, dtype=np.float32, copy=True)  # (84, 2)
    strides_np = np.array(strides, dtype=np.float32, copy=True)  # (84,)
    num_priors = priors_np.shape[0]

    # Build decoded pred boxes around priors with positive widths/heights
    ltrb = rng.uniform(4.0, 24.0, size=(batch_size, num_priors, 4)).astype(np.float32)
    pred_bboxes = np.stack(
        [
            priors_np[None, :, 0] - ltrb[..., 0],
            priors_np[None, :, 1] - ltrb[..., 1],
            priors_np[None, :, 0] + ltrb[..., 2],
            priors_np[None, :, 1] + ltrb[..., 3],
        ],
        axis=-1,
    ).astype(np.float32)
    cls_logits = rng.standard_normal((batch_size, num_priors, num_classes), dtype=np.float32)
    bbox_dist = rng.standard_normal((batch_size, num_priors, 4, reg_max), dtype=np.float32)

    # Create overlapping GTs (to trigger multi-GT conflict resolution!) + padded slots
    gt_bboxes = np.zeros((batch_size, max_gt, 4), dtype=np.float32)
    gt_labels = np.zeros((batch_size, max_gt), dtype=np.int32)
    gt_mask = np.zeros((batch_size, max_gt), dtype=np.float32)

    # Image 0: 3 GTs (first two overlap heavily to test select_highest_overlaps) + 1 padded
    gt_bboxes[0, 0] = [6.0, 6.0, 38.0, 38.0]
    gt_bboxes[0, 1] = [10.0, 10.0, 42.0, 42.0]
    gt_bboxes[0, 2] = [32.0, 28.0, 60.0, 60.0]
    gt_labels[0, :3] = [1, 3, 0]
    gt_mask[0, :3] = 1.0

    # Image 1: 2 GTs + 2 padded
    gt_bboxes[1, 0] = [4.0, 20.0, 44.0, 56.0]
    gt_bboxes[1, 1] = [20.0, 4.0, 58.0, 40.0]
    gt_labels[1, :2] = [4, 2]
    gt_mask[1, :2] = 1.0

    return {
        "priors": priors_np,
        "strides": strides_np,
        "pred_bboxes": pred_bboxes,
        "cls_logits": cls_logits,
        "bbox_dist": bbox_dist,
        "gt_bboxes": gt_bboxes,
        "gt_labels": gt_labels,
        "gt_mask": gt_mask,
    }


@pytest.mark.parametrize("use_ciou", [True, False])
def test_batch_task_aligned_assigner_parity(use_ciou: bool) -> None:
    """Verify BatchTaskAlignedAssigner matches upstream PyTorch exactly (CIoU and IoU modes)."""
    batch = _make_synthetic_detection_batch(seed=10)
    num_classes = batch["cls_logits"].shape[-1]
    pred_scores = 1.0 / (1.0 + np.exp(-batch["cls_logits"]))

    pt_assigner = TorchBatchTaskAlignedAssigner(
        num_classes=num_classes, topk=10, alpha=0.5, beta=6.0, eps=1e-9, use_ciou=use_ciou
    )
    pt_res = pt_assigner(
        torch.from_numpy(batch["pred_bboxes"]),
        torch.from_numpy(pred_scores.astype(np.float32)),
        torch.from_numpy(batch["priors"]),
        torch.from_numpy(batch["gt_labels"][..., None]),
        torch.from_numpy(batch["gt_bboxes"]),
        torch.from_numpy(batch["gt_mask"][..., None]),
    )

    jx_cfg = TaskAlignedAssignerConfig(topk=10, alpha=0.5, beta=6.0, eps=1e-9, use_ciou=use_ciou)
    jx_res = batch_task_aligned_assign(
        jnp.asarray(batch["pred_bboxes"]),
        jnp.asarray(pred_scores.astype(np.float32)),
        jnp.asarray(batch["priors"]),
        jnp.asarray(batch["gt_labels"]),
        jnp.asarray(batch["gt_bboxes"]),
        jnp.asarray(batch["gt_mask"]),
        config=jx_cfg,
    )

    fg_pt = pt_res["fg_mask_pre_prior"].numpy()
    fg_jx = np.asarray(jx_res.fg_mask)
    np.testing.assert_array_equal(fg_jx, fg_pt)
    assert fg_jx.sum() > 0

    # Compare foreground labels and bboxes (JAX marks background as num_classes & 0 boxes)
    np.testing.assert_array_equal(
        np.asarray(jx_res.assigned_labels)[fg_jx], pt_res["assigned_labels"].numpy()[fg_pt]
    )
    box_diff = max_abs_diff(
        np.asarray(jx_res.assigned_bboxes)[fg_jx], pt_res["assigned_bboxes"].numpy()[fg_pt]
    )
    score_diff = max_abs_diff(jx_res.assigned_scores, pt_res["assigned_scores"].numpy())

    mode = "ciou" if use_ciou else "iou"
    print(
        f"[parity] BatchTaskAlignedAssigner ({mode}): fg_match=100% ({int(fg_jx.sum())} pos), "
        f"fg_bboxes={box_diff:.3e}, assigned_scores={score_diff:.3e}"
    )
    assert box_diff == 0.0
    assert score_diff < 1e-6
    cleanup_memory()


def test_ciou_dfl_bce_loss_and_gradient_parity() -> None:
    """Verify CIoU, DFL, and BCE losses and their gradients against upstream PyTorch."""
    rng = np.random.default_rng(20)

    # 1. CIoU loss & gradients (verifying stop_gradient on alpha!)
    b1 = rng.uniform(0.0, 20.0, size=(32, 4)).astype(np.float32)
    b1[:, 2:] = b1[:, :2] + rng.uniform(2.0, 25.0, size=(32, 2)).astype(np.float32)
    b2 = rng.uniform(0.0, 20.0, size=(32, 4)).astype(np.float32)
    b2[:, 2:] = b2[:, :2] + rng.uniform(2.0, 25.0, size=(32, 2)).astype(np.float32)

    b1_pt = torch.from_numpy(b1).requires_grad_(True)
    b2_pt = torch.from_numpy(b2)
    pt_ciou = torch_bbox_overlaps(b1_pt, b2_pt, iou_mode="ciou")
    pt_ciou_loss = (1.0 - pt_ciou).mean()
    pt_ciou_loss.backward()

    jx_ciou = bbox_overlaps_ciou(jnp.asarray(b1), jnp.asarray(b2))
    jx_ciou_val, jx_ciou_grad = jax.value_and_grad(
        lambda p: jnp.mean(ciou_loss(p, jnp.asarray(b2)))
    )(jnp.asarray(b1))

    ciou_val_diff = max_abs_diff(jx_ciou, pt_ciou.detach().numpy())
    ciou_grad_diff = max_abs_diff(jx_ciou_grad, b1_pt.grad.detach().numpy())  # type: ignore[union-attr]
    assert ciou_val_diff < 1e-5
    assert ciou_grad_diff < 1e-5
    assert abs(float(jx_ciou_val) - float(pt_ciou_loss.item())) < 1e-5

    # 2. DFL loss & gradients
    logits_dfl = rng.standard_normal((40, 16), dtype=np.float32)
    targets_dfl = rng.uniform(0.0, 14.99, size=(40,)).astype(np.float32)

    ld_pt = torch.from_numpy(logits_dfl).requires_grad_(True)
    td_pt = torch.from_numpy(targets_dfl)
    pt_dfl = torch_dfl_loss(ld_pt, td_pt)
    pt_dfl.mean().backward()

    jx_dfl_per = dfl_loss(jnp.asarray(logits_dfl), jnp.asarray(targets_dfl))
    _, jx_dfl_grad = jax.value_and_grad(lambda x: jnp.mean(dfl_loss(x, jnp.asarray(targets_dfl))))(
        jnp.asarray(logits_dfl)
    )
    dfl_val_diff = max_abs_diff(jx_dfl_per, pt_dfl.detach().numpy())
    dfl_grad_diff = max_abs_diff(jx_dfl_grad, ld_pt.grad.detach().numpy())  # type: ignore[union-attr]
    assert dfl_val_diff < 1e-5
    assert dfl_grad_diff < 1e-5

    # 3. BCE with logits loss & gradients
    cls_logits = rng.standard_normal((2, 20, 5), dtype=np.float32)
    cls_targets = rng.uniform(0.0, 1.0, size=(2, 20, 5)).astype(np.float32)

    lc_pt = torch.from_numpy(cls_logits).requires_grad_(True)
    tc_pt = torch.from_numpy(cls_targets)
    pt_bce = torch.nn.functional.binary_cross_entropy_with_logits(lc_pt, tc_pt, reduction="sum")
    pt_bce.backward()

    jx_bce, jx_bce_grad = jax.value_and_grad(
        lambda x: bce_with_logits_loss(x, jnp.asarray(cls_targets), reduction="sum")
    )(jnp.asarray(cls_logits))
    bce_val_diff = abs(float(jx_bce) - float(pt_bce.item()))
    bce_grad_diff = max_abs_diff(jx_bce_grad, lc_pt.grad.detach().numpy())  # type: ignore[union-attr]

    print(
        f"[parity] Losses: CIoU(val={ciou_val_diff:.3e}, grad={ciou_grad_diff:.3e}), "
        f"DFL(val={dfl_val_diff:.3e}, grad={dfl_grad_diff:.3e}), "
        f"BCE(val={bce_val_diff:.3e}, grad={bce_grad_diff:.3e})"
    )
    assert bce_val_diff < 1e-4
    assert bce_grad_diff < 1e-5
    cleanup_memory()


def test_full_wedetect_detection_loss_and_gradients_parity() -> None:
    """Verify full wedetect_detection_loss (TAL + BCE + CIoU + DFL) values and gradients."""
    batch = _make_synthetic_detection_batch(seed=30)

    cls_pt = torch.from_numpy(batch["cls_logits"]).requires_grad_(True)
    box_pt = torch.from_numpy(batch["pred_bboxes"]).requires_grad_(True)
    dist_pt = torch.from_numpy(batch["bbox_dist"]).requires_grad_(True)

    pt_losses = torch_wedetect_detection_loss(
        cls_pt,
        box_pt,
        dist_pt,
        torch.from_numpy(batch["gt_bboxes"]),
        torch.from_numpy(batch["gt_labels"]),
        torch.from_numpy(batch["gt_mask"]),
        torch.from_numpy(batch["priors"]),
        torch.from_numpy(batch["strides"]),
        scale_by_batch_size=True,
    )
    pt_losses["total_loss"].backward()

    cfg = DetectionLossConfig(scale_by_batch_size=True)

    def jx_loss_fn(
        c: jax.Array, b: jax.Array, d: jax.Array
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
        out = wedetect_detection_loss(
            c,
            b,
            d,
            jnp.asarray(batch["gt_bboxes"]),
            jnp.asarray(batch["gt_labels"]),
            jnp.asarray(batch["gt_mask"]),
            jnp.asarray(batch["priors"]),
            jnp.asarray(batch["strides"]),
            config=cfg,
        )
        return out.total_loss, (out.loss_cls, out.loss_bbox, out.loss_dfl, out.num_positives)

    (jx_total, (jx_cls, jx_bbox, jx_dfl, jx_pos)), (gc, gb, gd) = jax.value_and_grad(
        jx_loss_fn, argnums=(0, 1, 2), has_aux=True
    )(
        jnp.asarray(batch["cls_logits"]),
        jnp.asarray(batch["pred_bboxes"]),
        jnp.asarray(batch["bbox_dist"]),
    )

    total_diff = abs(float(jx_total) - float(pt_losses["total_loss"].item()))
    cls_diff = abs(float(jx_cls) - float(pt_losses["loss_cls"].item()))
    bbox_diff = abs(float(jx_bbox) - float(pt_losses["loss_bbox"].item()))
    dfl_diff = abs(float(jx_dfl) - float(pt_losses["loss_dfl"].item()))
    assert float(jx_pos) == float(pt_losses["num_positives"].item())

    gc_diff = max_abs_diff(gc, cls_pt.grad.detach().numpy())  # type: ignore[union-attr]
    gb_diff = max_abs_diff(gb, box_pt.grad.detach().numpy())  # type: ignore[union-attr]
    gd_diff = max_abs_diff(gd, dist_pt.grad.detach().numpy())  # type: ignore[union-attr]

    print(
        f"[parity] wedetect_detection_loss: total={total_diff:.3e}, cls={cls_diff:.3e}, "
        f"bbox={bbox_diff:.3e}, dfl={dfl_diff:.3e}, "
        f"grad_cls={gc_diff:.3e}, grad_box={gb_diff:.3e}, grad_dist={gd_diff:.3e}"
    )
    assert total_diff < 1e-4
    assert cls_diff < 1e-4
    assert bbox_diff < 1e-4
    assert dfl_diff < 1e-4
    assert gc_diff < 1e-4
    assert gb_diff < 1e-4
    assert gd_diff < 1e-4
    cleanup_memory()


def test_referring_sigmoid_focal_loss_parity() -> None:
    """Verify sigmoid_focal_loss values & gradients (hard & soft IoU targets) vs upstream."""
    rng = np.random.default_rng(40)
    logits = rng.standard_normal((3, 25), dtype=np.float32)
    # Soft IoU targets: zeros and values in (0.5, 1.0]
    raw_t = rng.uniform(0.0, 1.0, size=(3, 25)).astype(np.float32)
    targets = np.where(raw_t > 0.5, raw_t, 0.0).astype(np.float32)

    l_pt = torch.from_numpy(logits).requires_grad_(True)
    t_pt = torch.from_numpy(targets)
    pt_loss = torch_sigmoid_focal_loss(l_pt, t_pt, alpha=0.25, gamma=2.0)
    pt_loss.backward()

    jx_loss, jx_grad = jax.value_and_grad(
        lambda x: sigmoid_focal_loss(x, jnp.asarray(targets), alpha=0.25, gamma=2.0)
    )(jnp.asarray(logits))

    val_diff = abs(float(jx_loss) - float(pt_loss.item()))
    grad_diff = max_abs_diff(jx_grad, l_pt.grad.detach().numpy())  # type: ignore[union-attr]
    print(f"[parity] sigmoid_focal_loss (soft IoU): val={val_diff:.3e}, grad={grad_diff:.3e}")
    assert val_diff < 1e-6
    assert grad_diff < 1e-6
    cleanup_memory()
