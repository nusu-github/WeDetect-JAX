"""Unit, gradient, trace-count, and exactness tests for ``wedetect_jax.losses``."""

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from wedetect_jax.losses import (
    DetectionLossConfig,
    TaskAlignedAssignerConfig,
    batch_task_aligned_assign,
    bbox2distance,
    bbox_overlaps_ciou,
    bbox_overlaps_iou,
    bce_with_logits_loss,
    ciou_loss,
    compute_detection_ap,
    compute_proposal_recall,
    compute_referring_accuracy,
    compute_referring_targets,
    compute_retrieval_metrics,
    dfl_loss,
    distance2bbox,
    evaluate_retrieval_sets,
    lm_cross_entropy_loss,
    select_candidates_in_gts,
    sigmoid_focal_loss,
    wedetect_detection_loss,
)


def _make_grid_priors(grid_size: int = 8, stride: float = 8.0) -> tuple[jax.Array, jax.Array]:
    coords = (jnp.arange(grid_size, dtype=jnp.float32) + 0.5) * stride
    yy, xx = jnp.meshgrid(coords, coords, indexing="ij")
    priors = jnp.stack([xx.reshape(-1), yy.reshape(-1)], axis=-1)
    strides = jnp.full((priors.shape[0],), stride, dtype=jnp.float32)
    return priors, strides


def test_ciou_and_iou_exactness_and_bounds() -> None:
    box = jnp.array([[10.0, 20.0, 50.0, 80.0]], dtype=jnp.float32)
    np.testing.assert_allclose(bbox_overlaps_iou(box, box), [1.0], atol=1e-6)
    np.testing.assert_allclose(bbox_overlaps_ciou(box, box), [1.0], atol=1e-6)
    np.testing.assert_allclose(ciou_loss(box, box), [0.0], atol=1e-6)

    # Disjoint boxes: IoU == 0, CIoU < 0 (penalizes center distance + aspect ratio).
    disjoint = jnp.array([[100.0, 100.0, 120.0, 110.0]], dtype=jnp.float32)
    iou_val = float(bbox_overlaps_iou(box, disjoint)[0])
    ciou_val = float(bbox_overlaps_ciou(box, disjoint)[0])
    assert iou_val == pytest.approx(0.0, abs=1e-6)
    assert -1.0 <= ciou_val < 0.0
    assert float(ciou_loss(box, disjoint)[0]) > 1.0

    # Partial overlap: IoU of [0,0,10,10] vs [5,0,15,10] is 50 / 150 = 1/3.
    b1 = jnp.array([[0.0, 0.0, 10.0, 10.0]], dtype=jnp.float32)
    b2 = jnp.array([[5.0, 0.0, 15.0, 10.0]], dtype=jnp.float32)
    np.testing.assert_allclose(bbox_overlaps_iou(b1, b2), [1.0 / 3.0], atol=1e-6)
    # Same aspect ratio -> v == 0; rho^2 = 25, c^2 = 15^2 + 10^2 = 325.
    expected_ciou = (1.0 / 3.0) - (25.0 / 325.0)
    np.testing.assert_allclose(bbox_overlaps_ciou(b1, b2), [expected_ciou], atol=1e-5)


def test_distance_coder_round_trip() -> None:
    priors = jnp.array([[12.0, 12.0], [28.0, 36.0]], dtype=jnp.float32)
    strides = jnp.array([8.0, 8.0], dtype=jnp.float32)
    gt_boxes = jnp.array([[4.0, 8.0, 28.0, 24.0], [16.0, 20.0, 44.0, 52.0]], dtype=jnp.float32)

    dists = bbox2distance(priors / strides[:, None], gt_boxes / strides[:, None], max_dis=15.0)
    decoded = distance2bbox(priors, dists, strides)
    np.testing.assert_allclose(decoded, gt_boxes, atol=1e-5)


def test_task_aligned_assigner_topk_conflict_and_soft_scores() -> None:
    # 4 priors on a line at x = 10, 20, 30, 40, y = 20.
    priors = jnp.array(
        [[10.0, 20.0], [20.0, 20.0], [30.0, 20.0], [40.0, 20.0]],
        dtype=jnp.float32,
    )
    # Two overlapping GT boxes: GT0 covers priors 0, 1, 2; GT1 covers priors 1, 2, 3.
    gt_bboxes = jnp.array(
        [[[0.0, 0.0, 35.0, 40.0], [15.0, 0.0, 50.0, 40.0], [99.0, 99.0, 120.0, 120.0]]],
        dtype=jnp.float32,
    )
    gt_labels = jnp.array([[0, 2, 1]], dtype=jnp.int32)
    # Third GT slot is padded (False) with non-zero junk coordinates to verify full masking.
    pad_flag = jnp.array([[True, True, False]])

    # Prior 0 closely matches GT0; prior 1 overlaps GT0 better than GT1;
    # prior 2 overlaps GT1 better than GT0; prior 3 closely matches GT1.
    pred_bboxes = jnp.array(
        [
            [
                [0.0, 0.0, 34.0, 40.0],
                [2.0, 0.0, 35.0, 40.0],
                [15.0, 0.0, 48.0, 40.0],
                [16.0, 0.0, 50.0, 40.0],
            ]
        ],
        dtype=jnp.float32,
    )
    pred_scores = jnp.array(
        [
            [
                [0.9, 0.1, 0.1],
                [0.8, 0.1, 0.7],
                [0.7, 0.1, 0.8],
                [0.1, 0.1, 0.9],
            ]
        ],
        dtype=jnp.float32,
    )

    cfg = TaskAlignedAssignerConfig(topk=2, alpha=0.5, beta=6.0, use_ciou=True)
    result = batch_task_aligned_assign(
        pred_bboxes, pred_scores, priors, gt_labels, gt_bboxes, pad_flag, config=cfg
    )

    assert result.fg_mask.shape == (1, 4)
    assert result.fg_mask.dtype == jnp.bool_
    assert result.assigned_scores.shape == (1, 4, 3)
    # Conflict resolution: prior 1 goes to GT0 (label 0), prior 2 goes to GT1 (label 2).
    assert int(result.assigned_labels[0, 0]) == 0
    assert int(result.assigned_labels[0, 1]) == 0
    assert int(result.assigned_labels[0, 2]) == 2
    assert int(result.assigned_labels[0, 3]) == 2
    assert bool(jnp.all(result.fg_mask))

    # Non-assigned class slots must be exact zero; assigned class scores must lie in (0, 1].
    for p_idx in range(4):
        lbl = int(result.assigned_labels[0, p_idx])
        score = float(result.assigned_scores[0, p_idx, lbl])
        assert 0.0 < score <= 1.0 + 1e-6
        for other_cls in range(3):
            if other_cls != lbl:
                assert float(result.assigned_scores[0, p_idx, other_cls]) == 0.0

    # Top-k check: with topk=1, at most 1 prior can be assigned per GT (total <= 2 positives).
    cfg_top1 = TaskAlignedAssignerConfig(topk=1, alpha=0.5, beta=6.0, use_ciou=True)
    res_top1 = batch_task_aligned_assign(
        pred_bboxes, pred_scores, priors, gt_labels, gt_bboxes, pad_flag, config=cfg_top1
    )
    assert int(jnp.sum(res_top1.fg_mask)) == 2
    # Background priors receive label == num_classes and zero assigned_scores/bboxes.
    bg_mask = ~res_top1.fg_mask
    assert bool(jnp.all(res_top1.assigned_labels[bg_mask] == 3))
    np.testing.assert_array_equal(res_top1.assigned_scores[bg_mask], 0.0)
    np.testing.assert_array_equal(res_top1.assigned_bboxes[bg_mask], 0.0)


def test_assigner_empty_gt_and_use_ciou_false_and_select_in_gts() -> None:
    priors, _ = _make_grid_priors(4, stride=8.0)
    num_priors = priors.shape[0]
    pred_bboxes = jnp.zeros((2, num_priors, 4), dtype=jnp.float32)
    pred_scores = jnp.full((2, num_priors, 3), 0.5, dtype=jnp.float32)

    # Zero-sized GT dimension.
    empty_res = batch_task_aligned_assign(
        pred_bboxes,
        pred_scores,
        priors,
        jnp.zeros((2, 0), dtype=jnp.int32),
        jnp.zeros((2, 0, 4), dtype=jnp.float32),
        jnp.zeros((2, 0), dtype=jnp.bool_),
    )
    assert not bool(jnp.any(empty_res.fg_mask))
    assert bool(jnp.all(empty_res.assigned_labels == 3))

    # Strict interior check in select_candidates_in_gts.
    gt = jnp.array([[[4.0, 4.0, 20.0, 20.0]]], dtype=jnp.float32)
    in_mask = select_candidates_in_gts(priors, gt)
    # Priors at (4, 4) lie on boundary (delta == 0, NOT > eps); (12, 12) is strictly inside.
    assert int(jnp.sum(in_mask)) == 1

    # use_ciou=False path executes cleanly.
    res_iou = batch_task_aligned_assign(
        jnp.broadcast_to(jnp.array([4.0, 4.0, 20.0, 20.0]), (1, num_priors, 4)),
        jnp.full((1, num_priors, 3), 0.5, dtype=jnp.float32),
        priors,
        jnp.array([[1]], dtype=jnp.int32),
        gt,
        jnp.array([[True]]),
        config=TaskAlignedAssignerConfig(use_ciou=False),
    )
    assert int(jnp.sum(res_iou.fg_mask)) == 1


def test_smooth_losses_gradients_via_check_grads() -> None:
    key = jax.random.key(0)
    k1, k2, k3, k4 = jax.random.split(key, 4)

    # 1. DFL loss gradient check.
    pred_dist = jax.random.normal(k1, (3, 4, 16), dtype=jnp.float32)
    target_ltrb = jax.random.uniform(k2, (3, 4), minval=0.2, maxval=14.5, dtype=jnp.float32)
    check_grads(lambda x: jnp.sum(dfl_loss(x, target_ltrb)), (pred_dist,), order=1, modes=("rev",))

    # Exact DFL analytical check for y = 2.25 -> 0.75 * CE(2) + 0.25 * CE(3).
    logits_1d = jnp.array([0.2, -0.5, 1.3, 0.7, -1.0], dtype=jnp.float32)
    log_p = jax.nn.log_softmax(logits_1d)
    expected_dfl = -0.75 * log_p[2] - 0.25 * log_p[3]
    np.testing.assert_allclose(
        dfl_loss(logits_1d, jnp.array(2.25, dtype=jnp.float32)), expected_dfl, atol=1e-6
    )

    # 2. BCE with logits gradient check + extreme-logit stability.
    cls_logits = jax.random.normal(k3, (2, 5, 4), dtype=jnp.float32)
    cls_targets = jax.random.uniform(k4, (2, 5, 4), dtype=jnp.float32)
    check_grads(
        lambda x: bce_with_logits_loss(x, cls_targets, reduction="mean"),
        (cls_logits,),
        order=1,
        modes=("rev",),
    )
    extreme = jnp.array([50.0, -50.0], dtype=jnp.float32)
    assert bool(jnp.all(jnp.isfinite(bce_with_logits_loss(extreme, jnp.array([1.0, 0.0])))))

    # 3. Referring sigmoid focal loss gradient check with soft IoU targets.
    ref_logits = jnp.array([-1.2, 0.3, 1.5, -0.4], dtype=jnp.float32)
    ref_targets = jnp.array([0.0, 0.65, 0.88, 0.0], dtype=jnp.float32)
    ref_mask = jnp.array([True, True, True, False])
    check_grads(
        lambda x: sigmoid_focal_loss(x, ref_targets, alpha=0.25, gamma=2.0, mask=ref_mask),
        (ref_logits,),
        order=1,
        modes=("rev",),
    )

    # 4. LM cross-entropy loss gradient check with ignore_index=-100.
    lm_logits = jax.random.normal(k1, (2, 5, 11), dtype=jnp.float32)
    lm_labels = jnp.array([[-100, 3, 7, 1, -100], [2, 0, -100, 9, 4]], dtype=jnp.int32)
    check_grads(
        lambda x: lm_cross_entropy_loss(x, lm_labels, ignore_index=-100),
        (lm_logits,),
        order=1,
        modes=("rev",),
    )


def test_wedetect_detection_loss_jit_max_traces_grad_and_batch_scaling() -> None:
    priors, strides = _make_grid_priors(8, stride=8.0)
    num_priors = priors.shape[0]
    batch_size, num_classes, reg_max = 2, 4, 16

    key = jax.random.key(42)
    k_cls, k_dist = jax.random.split(key)
    cls_scores = jax.random.normal(k_cls, (batch_size, num_priors, num_classes), dtype=jnp.float32)
    bbox_dist_preds = jax.random.normal(
        k_dist, (batch_size, num_priors, 4 * reg_max), dtype=jnp.float32
    )
    proj = jnp.arange(reg_max, dtype=jnp.float32)
    dists = jnp.sum(
        jax.nn.softmax(bbox_dist_preds.reshape(batch_size, num_priors, 4, reg_max), axis=-1) * proj,
        axis=-1,
    )
    bbox_preds_xyxy = distance2bbox(priors[None, :, :], dists, strides[None, :, None])

    gt_bboxes = jnp.array(
        [
            [[8.0, 8.0, 40.0, 40.0], [20.0, 24.0, 56.0, 56.0], [0.0, 0.0, 0.0, 0.0]],
            [[12.0, 12.0, 48.0, 44.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
        ],
        dtype=jnp.float32,
    )
    gt_labels = jnp.array([[0, 2, 0], [3, 0, 0]], dtype=jnp.int32)
    gt_mask = jnp.array([[True, True, False], [True, False, False]])

    cfg = DetectionLossConfig(reg_max=reg_max, scale_by_batch_size=False)

    # Single-trace guard under @jax.jit.
    @jax.jit
    @chex.assert_max_traces(n=1)
    def _loss_step(
        c_scores: jax.Array,
        b_preds: jax.Array,
        d_preds: jax.Array,
        g_boxes: jax.Array,
        g_labels: jax.Array,
        g_mask: jax.Array,
    ):
        return wedetect_detection_loss(
            c_scores, b_preds, d_preds, g_boxes, g_labels, g_mask, priors, strides, cfg
        )

    out1 = _loss_step(cls_scores, bbox_preds_xyxy, bbox_dist_preds, gt_bboxes, gt_labels, gt_mask)
    out2 = _loss_step(
        cls_scores * 0.9, bbox_preds_xyxy, bbox_dist_preds, gt_bboxes, gt_labels, gt_mask
    )
    assert float(out1.num_positives) > 0.0
    assert bool(jnp.isfinite(out1.total_loss))
    assert bool(jnp.isfinite(out2.total_loss))
    np.testing.assert_allclose(
        out1.total_loss, out1.loss_cls + out1.loss_bbox + out1.loss_dfl, atol=1e-5
    )

    # Distance-input flag must match pre-decoded xyxy bit-for-bit.
    out_from_dist = wedetect_detection_loss(
        cls_scores,
        dists,
        bbox_dist_preds,
        gt_bboxes,
        gt_labels,
        gt_mask,
        priors,
        strides,
        cfg,
        bbox_preds_are_distances=True,
    )
    np.testing.assert_allclose(out_from_dist.total_loss, out1.total_loss, rtol=1e-5, atol=1e-4)

    # scale_by_batch_size=True scales all loss components by exact batch_size.
    cfg_scaled = DetectionLossConfig(reg_max=reg_max, scale_by_batch_size=True)
    out_scaled = wedetect_detection_loss(
        cls_scores,
        bbox_preds_xyxy,
        bbox_dist_preds,
        gt_bboxes,
        gt_labels,
        gt_mask,
        priors,
        strides,
        cfg_scaled,
    )
    np.testing.assert_allclose(
        out_scaled.total_loss, out1.total_loss * batch_size, rtol=1e-5, atol=1e-4
    )

    # Gradient finiteness and descent check.
    def _scalar_loss(c_s: jax.Array, d_p: jax.Array) -> jax.Array:
        d_int = jnp.sum(
            jax.nn.softmax(d_p.reshape(batch_size, num_priors, 4, reg_max), axis=-1) * proj,
            axis=-1,
        )
        b_xyxy = distance2bbox(priors[None, :, :], d_int, strides[None, :, None])
        return wedetect_detection_loss(
            c_s, b_xyxy, d_p, gt_bboxes, gt_labels, gt_mask, priors, strides, cfg
        ).total_loss

    val0, (g_cls, g_dist) = jax.value_and_grad(_scalar_loss, argnums=(0, 1))(
        cls_scores, bbox_dist_preds
    )
    assert bool(jnp.all(jnp.isfinite(g_cls)))
    assert bool(jnp.all(jnp.isfinite(g_dist)))
    assert float(jnp.linalg.norm(g_cls)) > 0.0
    assert float(jnp.linalg.norm(g_dist)) > 0.0
    val1 = _scalar_loss(cls_scores - 0.05 * g_cls, bbox_dist_preds - 0.05 * g_dist)
    assert float(val1) < float(val0)

    # All-masked (zero-GT) batch must yield 0 bbox/DFL loss and zero NaN gradients.
    zero_mask = jnp.zeros_like(gt_mask)

    def _zero_gt_loss(c_s: jax.Array, b_p: jax.Array, d_p: jax.Array) -> jax.Array:
        return wedetect_detection_loss(
            c_s, b_p, d_p, gt_bboxes, gt_labels, zero_mask, priors, strides, cfg
        ).total_loss

    zero_out = wedetect_detection_loss(
        cls_scores,
        bbox_preds_xyxy,
        bbox_dist_preds,
        gt_bboxes,
        gt_labels,
        zero_mask,
        priors,
        strides,
        cfg,
    )
    assert float(zero_out.num_positives) == 0.0
    assert float(zero_out.loss_bbox) == 0.0
    assert float(zero_out.loss_dfl) == 0.0
    grads_zero = jax.grad(_zero_gt_loss, argnums=(0, 1, 2))(
        cls_scores, bbox_preds_xyxy, bbox_dist_preds
    )
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads_zero)


def test_referring_targets_focal_and_lm_loss_exactness() -> None:
    proposals = jnp.array(
        [
            [0.0, 0.0, 10.0, 10.0],  # exact match -> IoU 1.0
            [2.0, 0.0, 12.0, 10.0],  # inter=80, union=120 -> IoU 0.6667 > 0.5
            [5.0, 0.0, 15.0, 10.0],  # inter=50, union=150 -> IoU 0.3333 <= 0.5 -> 0.0
            [20.0, 20.0, 30.0, 30.0],  # disjoint -> 0.0
        ],
        dtype=jnp.float32,
    )
    gt_boxes = jnp.array([[0.0, 0.0, 10.0, 10.0]], dtype=jnp.float32)
    targets = compute_referring_targets(proposals, gt_boxes, iou_thr=0.5)
    np.testing.assert_allclose(targets, [1.0, 80.0 / 120.0, 0.0, 0.0], atol=1e-6)

    # Batched with masked GT slot.
    gt_batched = jnp.array([[[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]]], dtype=jnp.float32)
    gt_mask = jnp.array([[True, False]])
    targets_b = compute_referring_targets(proposals[None], gt_batched, iou_thr=0.5, gt_mask=gt_mask)
    np.testing.assert_allclose(targets_b[0], targets, atol=1e-6)

    # Exact focal loss formula check.
    logits = jnp.array([2.0, 0.5, -1.0, -2.0], dtype=jnp.float32)
    p = jax.nn.sigmoid(logits)
    bce = -targets * jnp.log(p) - (1.0 - targets) * jnp.log(1.0 - p)
    p_t = p * targets + (1.0 - p) * (1.0 - targets)
    alpha_t = 0.25 * targets + 0.75 * (1.0 - targets)
    expected_focal = jnp.mean(alpha_t * ((1.0 - p_t) ** 2.0) * bce)
    np.testing.assert_allclose(sigmoid_focal_loss(logits, targets), expected_focal, atol=1e-6)

    # LM loss shift_labels equivalence + all-ignored stability.
    seq_logits = jax.random.normal(jax.random.key(7), (2, 4, 8), dtype=jnp.float32)
    seq_labels = jnp.array([[1, 2, -100, 3], [0, -100, 5, 6]], dtype=jnp.int32)
    shifted = lm_cross_entropy_loss(seq_logits, seq_labels, shift_labels=True)
    manual = lm_cross_entropy_loss(seq_logits[:, :-1, :], seq_labels[:, 1:], shift_labels=False)
    np.testing.assert_allclose(shifted, manual, atol=1e-6)
    all_ignored = jnp.full((2, 4), -100, dtype=jnp.int32)
    assert float(lm_cross_entropy_loss(seq_logits, all_ignored)) == 0.0


def test_metrics_detection_ap_recall_retrieval_and_referring_acc() -> None:
    # 1. COCO Detection AP: perfect match vs IoU=0.6 shift vs duplicate FP.
    gt = [
        {
            "boxes": np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]]),
            "labels": np.array([0, 1]),
        },
    ]
    perfect_pred = [
        {
            "boxes": np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]]),
            "scores": np.array([0.95, 0.90]),
            "labels": np.array([0, 1]),
        }
    ]
    res_perfect = compute_detection_ap(perfect_pred, gt)
    assert res_perfect.ap == pytest.approx(1.0, abs=1e-6)
    assert res_perfect.ap50 == pytest.approx(1.0, abs=1e-6)
    assert res_perfect.ap75 == pytest.approx(1.0, abs=1e-6)

    # Box shifted by 2.5px on width 10 -> IoU = 75/125 = 0.60 (passes 0.50..0.60, fails >= 0.65).
    shifted_gt = [{"boxes": np.array([[0.0, 0.0, 10.0, 10.0]]), "labels": np.array([0])}]
    shifted_pred = [
        {
            "boxes": np.array([[2.5, 0.0, 12.5, 10.0]]),
            "scores": np.array([0.9]),
            "labels": np.array([0]),
        }
    ]
    res_shifted = compute_detection_ap(shifted_pred, shifted_gt)
    assert res_shifted.ap50 == pytest.approx(1.0, abs=1e-6)
    assert res_shifted.ap75 == pytest.approx(0.0, abs=1e-6)
    assert res_shifted.ap == pytest.approx(0.3, abs=1e-6)

    # 2. Proposal Recall (AR@100, AR@300).
    props = [
        np.array(
            [
                [0.0, 0.0, 10.0, 10.0, 0.9],  # exact GT 0
                [2.5, 20.0, 12.5, 30.0, 0.5],  # IoU 0.6 with GT 1
                [50.0, 50.0, 60.0, 60.0, 0.99],  # false alarm (higher score!)
            ]
        )
    ]
    gts_rec = [np.array([[0.0, 0.0, 10.0, 10.0], [0.0, 20.0, 10.0, 30.0]])]
    rec = compute_proposal_recall(props, gts_rec, proposal_nums=(2, 100, 300))
    # Top-2 includes false alarm (0.99) + exact GT0 (0.90) -> 1/2 GTs matched -> AR=0.5.
    assert rec.ar_by_num[2] == pytest.approx(0.5, abs=1e-6)
    # Top-100/300 include both: GT0 matches 10/10 thrs, GT1 matches 3/10 -> (10+3)/20 = 0.65.
    assert rec.ar_by_num[100] == pytest.approx(0.65, abs=1e-6)
    assert rec.ar_by_num[300] == pytest.approx(0.65, abs=1e-6)

    # 3. Object Retrieval Precision/Recall/F1 across thresholds.
    scores = np.array(
        [
            [0.9, 0.1],
            [0.4, 0.8],
            [0.2, 0.2],
        ],
        dtype=np.float32,
    )
    targets = np.array(
        [
            [1, 0],
            [0, 1],
            [0, 0],
        ],
        dtype=np.int32,
    )
    ret = compute_retrieval_metrics(
        scores, targets, thresholds=(0.3, 0.5), class_names=("cat", "dog")
    )
    # At thr=0.5: perfect predictions -> P=1, R=1, F1=1.
    assert ret.best_threshold == pytest.approx(0.5)
    assert ret.macro_f1 == pytest.approx(1.0, abs=1e-6)
    # At thr=0.3: cat predicts {0, 1} vs GT {0} -> P=0.5, R=1.0, F1=2/3; dog P=1, R=1, F1=1.
    assert ret.per_threshold[0.3]["precision"] == pytest.approx(0.75, abs=1e-6)
    assert ret.per_threshold[0.3]["recall"] == pytest.approx(1.0, abs=1e-6)
    assert ret.per_threshold[0.3]["f1"] == pytest.approx((2.0 / 3.0 + 1.0) / 2.0, abs=1e-6)

    direct_sets = evaluate_retrieval_sets({"cat": [0, 1], "dog": [1]}, {"cat": {0}, "dog": {1}})
    assert direct_sets["cat"]["precision"] == pytest.approx(0.5, abs=1e-6)

    # 4. Referring Accuracy (Acc@0.5).
    pred_rec = np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 15.0, 10.0], [1.0, 0.0, 11.0, 10.0]])
    gt_rec = np.array([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]])
    # IoUs: 1.0 (hit), 1/3 (miss), 90/110 (hit) -> 2/3.
    assert compute_referring_accuracy(pred_rec, gt_rec, iou_thr=0.5) == pytest.approx(
        2.0 / 3.0, abs=1e-6
    )
    assert compute_referring_accuracy(np.zeros((0, 4)), np.zeros((0, 4))) == 0.0
