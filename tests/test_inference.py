"""Unit and integration tests for wedetect_jax.inference."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from PIL import Image

from wedetect_jax.inference import (
    DetectionResult,
    ProposalResult,
    ReferringResult,
    WeDetectAnythingPredictor,
    WeDetectPredictor,
    WeDetectRefPredictor,
    WeDetectUniPredictor,
    batched_nms_numpy,
    draw_detections,
    filter_scores_and_topk,
    letterbox_image,
    letterbox_image_jax,
    nms_numpy,
    postprocess_detections,
    proposal_nms,
    rescale_bboxes,
)
from wedetect_jax.models import (
    WeDetect,
    WeDetectUni,
    wedetect_micro_config,
    wedetect_micro_uni_config,
)
from wedetect_jax.ref import WeDetectRef, wedetect_ref_micro_config

if TYPE_CHECKING:
    from pathlib import Path


def _synthetic_image(width: int = 80, height: int = 60) -> Image.Image:
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_letterbox_and_rescale_roundtrip(tmp_path: Path) -> None:
    """Letterbox pads with 114/255 and rescales boxes back to exact original coordinates."""
    img = _synthetic_image(width=100, height=50)
    img_path = tmp_path / "sample.png"
    img.save(img_path)

    lb = letterbox_image(img_path, target_size=(64, 64), pad_value=114, scale_up=True)
    assert lb.image.shape == (1, 64, 64, 3)
    assert lb.image.dtype == np.float32
    assert lb.ori_size == (100, 50)
    assert np.isclose(lb.ratio, 64.0 / 100.0)
    assert np.isclose(lb.offset_x, 0.0)
    assert np.isclose(lb.offset_y, (64.0 - 32.0) / 2.0)

    # Top pad row should equal exact 114 / 255.0.
    np.testing.assert_allclose(lb.image[0, 0, 0], np.full((3,), 114.0 / 255.0), atol=1e-6)

    # Round-trip a box from original space -> letterbox space -> rescale_bboxes.
    orig_box = np.array([[10.0, 5.0, 90.0, 45.0]], dtype=np.float32)
    lb_box = orig_box * lb.ratio + np.array(
        [lb.offset_x, lb.offset_y, lb.offset_x, lb.offset_y], dtype=np.float32
    )
    recovered = rescale_bboxes(lb_box, lb.ratio, lb.offset_x, lb.offset_y, lb.ori_size, clip=True)
    np.testing.assert_allclose(recovered, orig_box, atol=1e-4)

    # scale_up=False keeps ratio <= 1.0 on tiny images.
    small = _synthetic_image(width=32, height=16)
    lb_no_up = letterbox_image(small, target_size=(64, 64), scale_up=False)
    assert lb_no_up.ratio == pytest.approx(1.0)


def test_nms_and_batched_nms_class_isolation() -> None:
    """Class-agnostic NMS suppresses overlapping boxes; batched NMS isolates distinct classes."""
    boxes = np.array(
        [
            [10.0, 10.0, 50.0, 50.0],
            [11.0, 11.0, 51.0, 51.0],  # High IoU with box 0, same class 0
            [10.0, 10.0, 50.0, 50.0],  # Identical coords to box 0, different class 1
            [100.0, 100.0, 140.0, 140.0],  # Disjoint box, class 0
        ],
        dtype=np.float32,
    )
    scores = np.array([0.9, 0.8, 0.85, 0.7], dtype=np.float32)
    labels = np.array([0, 0, 1, 0], dtype=np.int32)

    kept_agnostic = nms_numpy(boxes, scores, iou_threshold=0.5)
    np.testing.assert_array_equal(kept_agnostic, np.array([0, 3], dtype=np.int64))

    kept_batched = batched_nms_numpy(boxes, scores, labels, iou_threshold=0.5)
    np.testing.assert_array_equal(kept_batched, np.array([0, 2, 3], dtype=np.int64))


def test_filter_scores_postprocess_and_proposal_nms() -> None:
    """filter_scores_and_topk, postprocess_detections, and proposal_nms work on edge cases."""
    scores = np.array(
        [
            [0.9, 0.2],
            [0.85, 0.1],
            [0.05, 0.75],
            [0.01, 0.02],
        ],
        dtype=np.float32,
    )
    bboxes = np.array(
        [
            [0.0, 0.0, 20.0, 20.0],
            [1.0, 1.0, 21.0, 21.0],  # Overlaps box 0
            [0.0, 0.0, 20.0, 20.0],  # Class 1 overlaps box 0 spatially -> kept by batched NMS
            [50.0, 50.0, 60.0, 60.0],
        ],
        dtype=np.float32,
    )

    f_scores, f_idx, f_labels = filter_scores_and_topk(scores, score_thr=0.5, pre_nms_topk=10)
    np.testing.assert_allclose(f_scores, np.array([0.9, 0.85, 0.75], dtype=np.float32))
    np.testing.assert_array_equal(f_idx, np.array([0, 1, 2], dtype=np.int64))
    np.testing.assert_array_equal(f_labels, np.array([0, 0, 1], dtype=np.int32))

    det_boxes, det_scores, det_labels = postprocess_detections(
        scores[None, ...], bboxes[None, ...], score_thr=0.5, iou_thr=0.5, post_nms_topk=10
    )
    assert det_boxes.shape == (2, 4)
    np.testing.assert_allclose(det_scores, np.array([0.9, 0.75], dtype=np.float32))
    np.testing.assert_array_equal(det_labels, np.array([0, 1], dtype=np.int32))

    # Proposal NMS is class-agnostic -> box 2 is suppressed by box 0.
    prop_boxes, prop_scores, prop_idx = proposal_nms(
        scores[None, ...], bboxes[None, ...], score_thr=0.5, iou_thr=0.5, keep_top_k=10
    )
    assert prop_boxes.shape == (1, 4)
    np.testing.assert_allclose(prop_scores, np.array([0.9], dtype=np.float32))
    np.testing.assert_array_equal(prop_idx, np.array([0], dtype=np.int64))


def test_draw_detections_pure_pil() -> None:
    """draw_detections renders boxes onto a new RGB copy without mutating input."""
    img = _synthetic_image(width=120, height=90)
    before = np.asarray(img).copy()
    boxes = np.array([[10.0, 10.0, 60.0, 50.0], [70.0, 20.0, 110.0, 80.0]], dtype=np.float32)
    scores = np.array([0.91, 0.42], dtype=np.float32)
    labels = np.array([0, 1], dtype=np.int32)

    drawn = draw_detections(img, boxes, scores, labels, class_names=("cat", "dog"), score_thr=0.3)
    assert drawn.size == img.size
    assert drawn.mode == "RGB"
    # Original unchanged, rendered copy modified.
    np.testing.assert_array_equal(np.asarray(img), before)
    assert not np.array_equal(np.asarray(drawn), before)


def test_wedetect_predictor_ov_and_reparameterize() -> None:
    """WeDetectPredictor runs OV and reparameterized closed-set inference identically."""
    cfg = wedetect_micro_config(include_text=False)
    model = WeDetect(cfg, rngs=nnx.Rngs(0))
    predictor = WeDetectPredictor(model, score_thr=0.0, iou_thr=0.7, post_nms_topk=20)

    img = _synthetic_image(width=80, height=60)
    txt_emb = jax.random.normal(jax.random.key(7), (4, cfg.embed_dims), dtype=jnp.float32)
    class_names = ("person", "car", "dog", "bicycle")

    ov_res = predictor.predict(img, text_embeddings=txt_emb, class_names=class_names)
    assert isinstance(ov_res, DetectionResult)
    assert ov_res.boxes.ndim == 2
    assert ov_res.boxes.shape[1] == 4
    assert ov_res.scores.shape == (ov_res.boxes.shape[0],)
    assert ov_res.labels.shape == (ov_res.boxes.shape[0],)
    assert ov_res.class_names == class_names
    assert len(ov_res.label_names) == ov_res.boxes.shape[0]

    # Reparameterized closed-set predictor matches OV predictions closely without text input.
    rep_predictor = predictor.reparameterize(txt_emb, class_names=class_names)
    assert rep_predictor.is_reparameterized
    rep_res = rep_predictor.predict(img)
    assert rep_res.class_names == class_names
    assert rep_res.boxes.shape == ov_res.boxes.shape
    np.testing.assert_allclose(rep_res.scores, ov_res.scores, atol=1e-4)
    np.testing.assert_allclose(rep_res.boxes, ov_res.boxes, atol=1e-3)
    np.testing.assert_array_equal(rep_res.labels, ov_res.labels)


def test_wedetect_uni_historical_retrieval_and_anything() -> None:
    """WeDetectUniPredictor extracts proposals/embeds for historical retrieval and Anything."""
    cfg = wedetect_micro_uni_config(num_prompts=8)
    uni_model = WeDetectUni(cfg, rngs=nnx.Rngs(1))
    uni_pred = WeDetectUniPredictor(uni_model, score_thr=0.0, iou_thr=0.7, keep_top_k=15)

    img = _synthetic_image(width=96, height=64)
    proposals = uni_pred.extract_proposals(img)
    assert isinstance(proposals, ProposalResult)
    assert 0 < proposals.boxes.shape[0] <= 15
    assert proposals.embeddings.shape == (proposals.boxes.shape[0], cfg.embed_dims)
    assert proposals.scales.shape == (proposals.boxes.shape[0],)
    assert proposals.biases.shape == (proposals.boxes.shape[0],)
    assert np.all(proposals.boxes[:, 0] >= 0.0)
    assert np.all(proposals.boxes[:, 2] <= 96.0)
    assert np.all(proposals.boxes[:, 1] >= 0.0)
    assert np.all(proposals.boxes[:, 3] <= 64.0)

    # Historical retrieval against arbitrary new query embeddings without re-running vision.
    query_emb = jax.random.normal(jax.random.key(11), (6, cfg.embed_dims), dtype=jnp.float32)
    query_emb = query_emb / jnp.maximum(jnp.linalg.norm(query_emb, axis=-1, keepdims=True), 1e-12)
    vocab_names = tuple(f"cat_{i}" for i in range(6))

    hist_det = WeDetectUniPredictor.score_historical_proposals(
        proposals, query_emb, class_names=vocab_names, match_thr=0.0
    )
    assert hist_det.boxes.shape[0] == proposals.boxes.shape[0]
    assert hist_det.class_names == vocab_names

    img_scores = WeDetectUniPredictor.compute_retrieval_scores(proposals, query_emb)
    assert img_scores.shape == (6,)
    assert np.all((img_scores >= 0.0) & (img_scores <= 1.0))

    # WeDetectAnythingPredictor produces identical matches end-to-end.
    anything = WeDetectAnythingPredictor(
        uni_pred,
        query_emb,
        class_names=vocab_names,
        proposal_thr=0.0,
        keep_top_k=15,
        match_thr=0.0,
    )
    any_det = anything.predict(img)
    np.testing.assert_allclose(any_det.boxes, hist_det.boxes, atol=1e-5)
    np.testing.assert_allclose(any_det.scores, hist_det.scores, atol=1e-5)
    np.testing.assert_array_equal(any_det.labels, hist_det.labels)


def test_wedetect_ref_predictor_direct_and_end_to_end() -> None:
    """WeDetectRefPredictor scores explicit proposals and runs WeDetectUni -> WeDetectRef."""
    ref_cfg = wedetect_ref_micro_config()
    ref_model = WeDetectRef(ref_cfg, rngs=nnx.Rngs(2))
    uni_cfg = wedetect_micro_uni_config(num_prompts=4)
    uni_model = WeDetectUni(uni_cfg, rngs=nnx.Rngs(3))

    uni_pred = WeDetectUniPredictor(uni_model, score_thr=0.0, iou_thr=0.7, keep_top_k=5)
    # Image size (32, 32) matches micro patch_size=4 * merge_size=2 = 8 cleanly.
    img = _synthetic_image(width=32, height=32)

    ref_pred = WeDetectRefPredictor(
        ref_model,
        proposal_predictor=uni_pred,
        min_pixels=16 * 16,
        max_pixels=32 * 32,
    )

    explicit_boxes = np.array(
        [[2.0, 2.0, 14.0, 14.0], [10.0, 8.0, 30.0, 28.0], [4.0, 12.0, 20.0, 30.0]],
        dtype=np.float32,
    )
    direct = ref_pred.score_proposals(
        img,
        "red box on the left",
        explicit_boxes,
        score_thr=0.0,
        do_resize=False,
    )
    assert isinstance(direct, ReferringResult)
    assert direct.boxes.shape == (3, 4)
    assert direct.scores.shape == (3,)
    assert np.all((direct.scores >= 0.0) & (direct.scores <= 1.0))
    assert np.all(direct.scores[:-1] >= direct.scores[1:])

    e2e = ref_pred.predict(
        img,
        "object in center",
        proposal_thr=0.0,
        max_proposals=4,
        score_thr=0.0,
        top_k=2,
        do_resize=False,
    )
    assert isinstance(e2e, ReferringResult)
    assert 0 < e2e.boxes.shape[0] <= 2
    assert e2e.proposal_scores is not None
    assert e2e.proposal_scores.shape == e2e.scores.shape


def test_predictor_bn_folding_and_ref_bucketing_parity() -> None:
    """Folded Uni predictor and bucketed Ref predictor match unfolded/unbucketed outputs."""
    img = _synthetic_image(width=64, height=64)
    uni_model = WeDetectUni(wedetect_micro_uni_config(num_prompts=4), rngs=nnx.Rngs(31))
    pred_unfolded = WeDetectUniPredictor(uni_model, score_thr=0.0, keep_top_k=8, fold_bn=False)
    pred_folded = WeDetectUniPredictor(uni_model, score_thr=0.0, keep_top_k=8, fold_bn=True)
    with jax.default_matmul_precision("highest"):
        res_u = pred_unfolded.extract_proposals(img)
        res_f = pred_folded.extract_proposals(img)
    np.testing.assert_allclose(res_f.scores, res_u.scores, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(res_f.boxes, res_u.boxes, atol=1e-3, rtol=1e-3)
    np.testing.assert_allclose(res_f.embeddings, res_u.embeddings, atol=1e-4, rtol=1e-4)

    ref_img = _synthetic_image(width=32, height=32)
    ref_model = WeDetectRef(wedetect_ref_micro_config(), rngs=nnx.Rngs(32))
    ref_unbucketed = WeDetectRefPredictor(
        ref_model, min_pixels=16 * 16, max_pixels=32 * 32, bucket_shapes=False
    )
    ref_bucketed = WeDetectRefPredictor(
        ref_model, min_pixels=16 * 16, max_pixels=32 * 32, bucket_shapes=True
    )
    boxes = np.array(
        [[2.0, 2.0, 14.0, 14.0], [10.0, 8.0, 30.0, 28.0], [4.0, 12.0, 20.0, 30.0]],
        dtype=np.float32,
    )
    with jax.default_matmul_precision("highest"):
        out_unb = ref_unbucketed.score_proposals(
            ref_img, "red box on the left", boxes, score_thr=0.0, do_resize=False
        )
        out_bkt = ref_bucketed.score_proposals(
            ref_img, "red box on the left", boxes, score_thr=0.0, do_resize=False
        )
    np.testing.assert_allclose(out_bkt.scores, out_unb.scores, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(out_bkt.boxes, out_unb.boxes, atol=1e-4, rtol=1e-4)


def test_batch_predictors_and_device_letterbox_parity() -> None:
    """Portable on-device letterbox and static-padded batch predictors match single-image calls."""
    img_arr = np.random.default_rng(40).integers(0, 255, (48, 80, 3), dtype=np.uint8)
    lb_cpu = letterbox_image(img_arr, target_size=(32, 32), normalize=False)
    lb_jax_u8, ratio, ox, oy, ori = letterbox_image_jax(
        img_arr, target_size=(32, 32), normalize=False
    )
    assert lb_jax_u8.shape == (1, 32, 32, 3)
    assert lb_jax_u8.dtype == jnp.uint8
    assert ratio == pytest.approx(lb_cpu.ratio)
    assert ox == pytest.approx(lb_cpu.offset_x)
    assert oy == pytest.approx(lb_cpu.offset_y)
    assert ori == lb_cpu.ori_size
    # Padding bands match constant gray 114 exactly.
    top_pad = int(oy)
    assert np.all(np.asarray(lb_jax_u8[0, :top_pad, :, :]) == 114)

    # Test 5 images with batch_size=4 (exercises both full chunk and padded tail chunk).
    images = [
        np.random.default_rng(50 + i).integers(0, 255, (32, 32, 3), dtype=np.uint8)
        for i in range(5)
    ]

    det_cfg = wedetect_micro_config(include_text=False)
    det_model = WeDetect(det_cfg, rngs=nnx.Rngs(41))
    txt_emb = jax.random.normal(jax.random.key(42), (4, det_cfg.embed_dims), dtype=jnp.float32)
    rep_pred = WeDetectPredictor(
        det_model.reparameterize(txt_emb),
        input_size=(32, 32),
        score_thr=0.0,
        device_preprocess=True,
    )
    single_dets = [rep_pred.predict(im) for im in images]
    batch_dets = rep_pred.predict_batch(images, batch_size=4)
    assert len(batch_dets) == len(images)
    assert rep_pred.predict_batch([], batch_size=4) == []
    for s_res, b_res in zip(single_dets, batch_dets, strict=True):
        np.testing.assert_allclose(b_res.scores, s_res.scores, atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(b_res.boxes, s_res.boxes, atol=1e-3, rtol=1e-3)
        np.testing.assert_array_equal(b_res.labels, s_res.labels)

    uni_model = WeDetectUni(wedetect_micro_uni_config(num_prompts=4), rngs=nnx.Rngs(43))
    uni_pred = WeDetectUniPredictor(
        uni_model, input_size=(32, 32), score_thr=0.0, keep_top_k=8, device_preprocess=True
    )
    single_props = [uni_pred.extract_proposals(im) for im in images]
    batch_props = uni_pred.extract_proposals_batch(images, batch_size=4)
    assert len(batch_props) == len(images)
    assert uni_pred.extract_proposals_batch([], batch_size=4) == []
    for s_p, b_p in zip(single_props, batch_props, strict=True):
        np.testing.assert_allclose(b_p.scores, s_p.scores, atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(b_p.boxes, s_p.boxes, atol=1e-3, rtol=1e-3)
        np.testing.assert_allclose(b_p.embeddings, s_p.embeddings, atol=1e-4, rtol=1e-4)
