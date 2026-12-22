"""Comprehensive tests for WeDetect & WeDetect-Ref training (Shardy, Orbax v1, Grain) and all 7+3 benchmarks."""

import json
from pathlib import Path

import chex
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from wedetect_jax.config import (
    Qwen3VLRefConfig,
    Qwen3VLTextConfig,
    Qwen3VLVisionConfig,
    WeDetectConfig,
)
from wedetect_jax.data.vocab import COCO_ID_MAP
from wedetect_jax.eval import (
    compute_d3_metrics,
    compute_grefcoco_metrics,
    compute_humanref_metrics,
    compute_refcoco_metrics,
    eval_recalls,
    evaluate_coco_predictions,
    evaluate_retrieval_per_class,
    get_retrieval_vocab,
    xyxy_to_xywh_list,
)
from wedetect_jax.models.qwen3_vl_preprocess import prepare_ref_inputs
from wedetect_jax.models.qwen3_vl_ref import WeDetectRefModel
from wedetect_jax.models.wedetect import WeDetectProposalTower
from wedetect_jax.training import (
    WeDetectTrainPair,
    apply_wedetect_random_affine,
    batch_task_aligned_assign,
    bbox_overlaps,
    build_ref_optimizer,
    build_stage3_proposals_and_targets,
    build_wedetect_optimizer,
    distribution_focal_loss,
    make_data_mesh,
    make_ref_train_step,
    make_wedetect_train_step,
    merge_multi_segment,
    ref_causal_lm_loss,
    ref_stage3_focal_loss,
    replicate_nnx_on_mesh,
    restore_orbax_v1_checkpoint,
    rle_to_polygons,
    save_orbax_v1_checkpoint,
    shard_batch_on_mesh,
)


def _make_small_proposal_cfg(num_prompts: int = 4) -> WeDetectConfig:
    base = WeDetectConfig.from_variant("tiny")
    return WeDetectConfig(
        variant="tiny",
        depths=(1, 1, 1, 1),
        dims=base.dims,
        neck_scale_factor=base.neck_scale_factor,
        neck_num_repeats=(1, 1, 1, 1),
        head_in_channels=base.head_in_channels,
        embed_dims=64,
        img_size=128,
        num_prompts=num_prompts,
    )


def test_iou_assigner_and_dfl_contracts() -> None:
    """Verify CIoU/GIoU/DIoU bounds, BatchTaskAlignedAssigner foreground matches, and DFL loss."""
    b1 = jnp.array([[10.0, 10.0, 50.0, 50.0], [20.0, 20.0, 60.0, 60.0]], dtype=jnp.float32)
    b2 = jnp.array([[10.0, 10.0, 50.0, 50.0], [100.0, 100.0, 140.0, 140.0]], dtype=jnp.float32)
    for mode in ("iou", "giou", "ciou", "siou"):
        ov = bbox_overlaps(b1, b2, iou_mode=mode)
        chex.assert_shape(ov, (2,))
        chex.assert_tree_all_finite(ov)
        assert abs(float(ov[0]) - 1.0) < 1e-5
        assert float(ov[1]) < 0.1

    priors = jnp.array(
        [[20.0, 20.0], [30.0, 30.0], [90.0, 90.0], [110.0, 110.0]], dtype=jnp.float32
    )
    pred_boxes = jnp.array(
        [
            [
                [10.0, 10.0, 40.0, 40.0],
                [12.0, 12.0, 42.0, 42.0],
                [80.0, 80.0, 120.0, 120.0],
                [85.0, 85.0, 125.0, 125.0],
            ]
        ],
        dtype=jnp.float32,
    )
    pred_scores = jnp.full((1, 4, 3), 0.7, dtype=jnp.float32)
    gt_bboxes = jnp.array([[[10.0, 10.0, 42.0, 42.0], [0.0, 0.0, 0.0, 0.0]]], dtype=jnp.float32)
    gt_labels = jnp.array([[1, 0]], dtype=jnp.int32)
    gt_valid = jnp.array([[True, False]])

    res = batch_task_aligned_assign(
        pred_bboxes=pred_boxes,
        pred_scores=pred_scores,
        priors_xy=priors,
        gt_labels=gt_labels,
        gt_bboxes=gt_bboxes,
        gt_valid_mask=gt_valid,
        num_classes=3,
        topk=2,
    )
    assert int(jnp.sum(res.fg_mask)) == 2
    assert float(jnp.sum(res.assigned_scores[:, :, 1])) > 0.0
    assert float(jnp.sum(res.assigned_scores[:, :, 0])) == 0.0

    dfl = distribution_focal_loss(
        jnp.zeros((4, 16), jnp.float32), jnp.array([2.3, 5.0, 0.0, 14.9], jnp.float32)
    )
    chex.assert_shape(dfl, (4,))
    chex.assert_tree_all_finite(dfl)


def test_wedetect_multistep_loss_decrease_shardy_mesh_and_orbax_v1(tmp_path: Path) -> None:
    """Verify multi-step loss decrease, freeze levels, Shardy 4-CPU parity, and Orbax v1 checkpointing."""
    cfg = _make_small_proposal_cfg(num_prompts=4)
    # 1. Exact single-device vs 4-CPU Shardy AxisType.Explicit parity (with eval-mode BN in uni_prompt)
    rng_b = np.random.default_rng(7)
    batch_np = {
        "images": rng_b.uniform(0.1, 0.9, size=(8, 128, 128, 3)).astype(np.float32),
        "gt_bboxes": np.tile(
            np.array([[[20.0, 20.0, 80.0, 80.0], [0.0, 0.0, 0.0, 0.0]]], np.float32), (8, 1, 1)
        ),
        "gt_labels": np.tile(np.array([[2, 0]], np.int32), (8, 1)),
        "gt_valid_mask": np.tile(np.array([[True, False]]), (8, 1)),
    }

    m_s_uni = WeDetectProposalTower(cfg, fused=False, use_mlp_adapter=True, rngs=nnx.Rngs(11))
    pair_s_uni = WeDetectTrainPair(vision=m_s_uni, text=None)
    opt_s_uni, _, _ = build_wedetect_optimizer(
        pair_s_uni,
        mode="uni_prompt",
        base_lr=1e-3,
        total_steps=20,
        global_batch_size=8,
        warmup_steps=0,
    )
    step_s_uni = make_wedetect_train_step(mode="uni_prompt", num_classes=4, global_batch_size=8)
    metrics_s1 = step_s_uni(pair_s_uni, opt_s_uni, {k: jnp.asarray(v) for k, v in batch_np.items()})

    assert jax.device_count() == 8
    mesh = make_data_mesh()
    assert len(mesh.devices) == 8
    m_m_uni = WeDetectProposalTower(cfg, fused=False, use_mlp_adapter=True, rngs=nnx.Rngs(11))
    pair_m_uni = WeDetectTrainPair(vision=m_m_uni, text=None)
    opt_m_uni, _, _ = build_wedetect_optimizer(
        pair_m_uni,
        mode="uni_prompt",
        base_lr=1e-3,
        total_steps=20,
        global_batch_size=8,
        warmup_steps=0,
    )
    replicate_nnx_on_mesh(pair_m_uni, mesh)
    replicate_nnx_on_mesh(opt_m_uni, mesh)
    sharded_batch = shard_batch_on_mesh(batch_np, mesh)
    metrics_m1 = step_s_uni(pair_m_uni, opt_m_uni, sharded_batch)
    chex.assert_trees_all_close(metrics_s1.loss_total, metrics_m1.loss_total, atol=1e-4, rtol=1e-4)
    chex.assert_trees_all_close(
        m_s_uni.embeddings[...], m_m_uni.embeddings[...], atol=1e-5, rtol=1e-5
    )

    # Multi-step closed_set training on 4-CPU Shardy mesh (warmup_steps=0 so active LR updates on step 0)
    m_mesh = WeDetectProposalTower(cfg, fused=False, use_mlp_adapter=True, rngs=nnx.Rngs(11))
    pair_mesh = WeDetectTrainPair(vision=m_mesh, text=None)
    opt_mesh, _, _ = build_wedetect_optimizer(
        pair_mesh,
        mode="closed_set",
        base_lr=2e-4,
        weight_decay=1e-4,
        total_steps=20,
        global_batch_size=8,
        warmup_steps=0,
    )
    replicate_nnx_on_mesh(pair_mesh, mesh)
    replicate_nnx_on_mesh(opt_mesh, mesh)
    step_mesh = make_wedetect_train_step(mode="closed_set", num_classes=4, global_batch_size=8)
    losses = [float(step_mesh(pair_mesh, opt_mesh, sharded_batch).loss_total) for _ in range(5)]
    assert losses[-1] < losses[0], f"Expected loss decrease, got {losses}"

    # 2. WeDetect-Uni Stage 2 freeze check (backbone & neck frozen, head & prompt updated)
    m_uni = WeDetectProposalTower(cfg, fused=False, rngs=nnx.Rngs(3))
    bb_before = np.asarray(m_uni.backbone.stem_conv.kernel[...]).copy()
    emb_before = np.asarray(m_uni.embeddings[...]).copy()
    pair_uni = WeDetectTrainPair(vision=m_uni, text=None)
    opt_uni, _, _ = build_wedetect_optimizer(
        pair_uni,
        mode="uni_prompt_head",
        base_lr=1e-3,
        weight_decay=0.0,
        total_steps=10,
        global_batch_size=4,
        warmup_steps=0,
    )
    step_uni = make_wedetect_train_step(mode="uni_prompt_head", num_classes=4, global_batch_size=4)
    step_uni(pair_uni, opt_uni, {k: jnp.asarray(v) for k, v in batch_np.items()})
    np.testing.assert_array_equal(bb_before, np.asarray(m_uni.backbone.stem_conv.kernel[...]))
    assert not np.allclose(emb_before, np.asarray(m_uni.embeddings[...]))

    # 3. Orbax v1 atomic checkpoint save & restore
    ckpt_dir = tmp_path / "orbax_ckpt"
    save_orbax_v1_checkpoint(ckpt_dir, 5, pair_mesh, opt_mesh)
    fresh_vis = WeDetectProposalTower(cfg, fused=False, use_mlp_adapter=True, rngs=nnx.Rngs(99))
    fresh_pair = WeDetectTrainPair(vision=fresh_vis, text=None)
    fresh_opt, _, _ = build_wedetect_optimizer(
        fresh_pair,
        mode="closed_set",
        base_lr=1e-4,
        weight_decay=1e-4,
        total_steps=20,
        global_batch_size=4,
    )
    restored_step = restore_orbax_v1_checkpoint(ckpt_dir, fresh_pair, fresh_opt)
    assert restored_step == 5
    chex.assert_trees_all_close(
        fresh_vis.embeddings[...],
        m_mesh.embeddings[...],
        atol=1e-6,
    )


def test_ref_stage2_lm_and_stage3_referring_training() -> None:
    """Verify Ref Stage 1/2 visual-masked causal LM loss and Stage 3 proposal-injection focal SFT."""
    rcfg = Qwen3VLRefConfig(
        variant="tiny",
        vision=Qwen3VLVisionConfig(
            depth=1,
            hidden_size=64,
            intermediate_size=128,
            num_heads=4,
            out_hidden_size=64,
            num_position_embeddings=2304,
            deepstack_visual_indexes=(0, 0),
        ),
        text=Qwen3VLTextConfig(
            vocab_size=152000,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            mrope_section=(2, 3, 3),
        ),
        roi_output_size=2,
    )
    model = WeDetectRefModel(
        rcfg, dtype=jnp.float32, param_dtype=jnp.float32, attn_impl="xla", rngs=nnx.Rngs(0)
    )

    # Verify visual/pad/object token masking in ref_causal_lm_loss
    fake_logits = jnp.zeros((1, 6, 152000), dtype=jnp.float32)
    only_masked_targets = jnp.array(
        [[100, 151652, 151655, 151669, 151653, 151643]], dtype=jnp.int32
    )
    assert float(ref_causal_lm_loss(fake_logits, only_masked_targets)) == 0.0

    # Verify missed-GT injection in build_stage3_proposals_and_targets
    props = np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32)
    missed_gt = np.array([[30.0, 30.0, 50.0, 50.0]], dtype=np.float32)
    mixed_props, targets = build_stage3_proposals_and_targets(
        props, missed_gt, np.random.default_rng(0)
    )
    assert mixed_props.shape == (2, 4)
    assert float(np.max(targets)) == 1.0 and float(np.min(targets)) == 0.0
    assert (
        float(ref_stage3_focal_loss(jnp.array([[4.0, -4.0]]), jnp.asarray(targets)[None, :])) > 0.0
    )

    # Run Stage 3 SFT train step and verify loss decreases
    img = Image.new("RGB", (64, 64), (100, 120, 140))
    prep = prepare_ref_inputs(
        img, mixed_props, "target box", resized_hw=(64, 64), pad_proposals_to=4, pad_seq_to=64
    )
    tgt_padded = np.zeros((4,), dtype=np.float32)
    tgt_padded[:2] = targets
    batch_s3 = {
        "input_ids": jnp.asarray(prep["input_ids"]),
        "attention_mask": jnp.asarray(prep["attention_mask"]),
        "pixel_values": jnp.asarray(prep["pixel_values"])[None, ...],
        "interp_indices": jnp.asarray(prep["interp_indices"])[None, ...],
        "interp_weights": jnp.asarray(prep["interp_weights"])[None, ...],
        "vision_pos_ids": jnp.asarray(prep["vision_pos_ids"])[None, ...],
        "text_pos_ids": jnp.asarray(prep["text_pos_ids"][:, 0, :])[None, ...],
        "bboxes": jnp.asarray(prep["bboxes"])[None, ...],
        "proposal_valid_mask": jnp.asarray(prep["proposal_valid_mask"])[None, ...],
        "ori_wh": jnp.asarray(prep["ori_wh"])[None, ...],
        "image_token_indices": jnp.asarray(prep["image_token_indices"])[None, ...],
        "object_token_indices": jnp.asarray(prep["object_token_indices"])[None, ...],
        "target_scores": jnp.asarray(tgt_padded)[None, ...],
    }
    opt_ref, _ = build_ref_optimizer(model, stage=3, base_lr=5e-5, total_steps=10, warmup_ratio=0.0)
    step_s3 = make_ref_train_step(
        stage=3, grid_hm=int(prep["grid_hm"]), grid_wm=int(prep["grid_wm"])
    )
    m0 = step_s3(model, opt_ref, batch_s3)
    m1 = step_s3(model, opt_ref, batch_s3)
    chex.assert_tree_all_finite((m0.loss_total, m1.loss_total, m0.grad_norm))
    assert float(m1.loss_total) < float(m0.loss_total)


def test_mask_refine_polygon_bridging_and_affine() -> None:
    """Verify merge_multi_segment, uncompressed RLE contour decode, and 1000-vertex mask-refine."""
    p1 = np.array([10.0, 10.0, 20.0, 10.0, 20.0, 20.0, 10.0, 20.0], dtype=np.float32)
    p2 = np.array([40.0, 40.0, 50.0, 40.0, 50.0, 50.0, 40.0, 50.0], dtype=np.float32)
    merged = merge_multi_segment([p1, p2])
    assert merged.ndim == 1 and merged.size >= 16
    pts = merged.reshape(-1, 2)
    np.testing.assert_allclose(pts.min(axis=0), [10.0, 10.0])
    np.testing.assert_allclose(pts.max(axis=0), [50.0, 50.0])

    # Uncompressed RLE square [2:6, 2:6] in 8x8 column-major image
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:6, 2:6] = 1
    flat_f = mask.reshape(-1, order="F")
    counts: list[int] = []
    cur = 0
    run = 0
    for v in flat_f.tolist():
        if v == cur:
            run += 1
        else:
            counts.append(run)
            cur = v
            run = 1
    counts.append(run)
    polys = rle_to_polygons({"counts": counts, "size": [8, 8]}, 8, 8)
    assert len(polys) == 1

    img = np.full((64, 64, 3), 114, dtype=np.uint8)
    boxes = np.array([[10.0, 10.0, 50.0, 50.0]], dtype=np.float32)
    labels = np.array([0], dtype=np.int32)
    warped_img, warped_boxes, warped_labels, _ = apply_wedetect_random_affine(
        img,
        boxes,
        labels,
        [merged],
        np.random.default_rng(0),
        max_rotate_degree=0.0,
        max_shear_degree=0.0,
        scaling_ratio_range=(1.0, 1.0),
        max_translate_ratio=0.0,
        use_mask_refine=True,
    )
    assert warped_img.shape == (64, 64, 3)
    assert len(warped_labels) == 1
    np.testing.assert_allclose(warped_boxes[0], [10.0, 10.0, 50.0, 50.0], atol=1e-4)


def test_all_evaluation_suites_mock(tmp_path: Path) -> None:
    """Verify COCO mAP, Proposal AR@100, LVIS 1,203 Retrieval, RefCOCO, gRefCOCO, D3, and HumanRef."""
    # 1. COCO mAP & D3 DODCocoMetric
    coco_dict = {
        "info": {"description": "mock"},
        "licenses": [],
        "images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 100}],
        "categories": [
            {"id": COCO_ID_MAP[0], "name": "short red chair"},
            {"id": COCO_ID_MAP[1], "name": "a medium length five word query"},
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": COCO_ID_MAP[0],
                "bbox": [10, 10, 40, 40],
                "area": 1600,
                "iscrowd": 0,
            },
            {
                "id": 2,
                "image_id": 1,
                "category_id": COCO_ID_MAP[1],
                "bbox": [50, 50, 30, 30],
                "area": 900,
                "iscrowd": 0,
            },
        ],
    }
    ann_p = tmp_path / "mock_coco.json"
    ann_p.write_text(json.dumps(coco_dict), encoding="utf-8")
    dets_json = [
        {
            "image_id": 1,
            "category_id": COCO_ID_MAP[0],
            "bbox": xyxy_to_xywh_list([10, 10, 50, 50]),
            "score": 0.99,
        },
        {
            "image_id": 1,
            "category_id": COCO_ID_MAP[1],
            "bbox": xyxy_to_xywh_list([50, 50, 80, 80]),
            "score": 0.95,
        },
    ]
    coco_m = evaluate_coco_predictions(ann_p, dets_json)
    assert abs(coco_m["mAP"] - 1.0) < 1e-4
    d3_m = compute_d3_metrics(ann_p, dets_json)
    assert abs(d3_m["mAP"] - 1.0) < 1e-4
    assert abs(d3_m["mAP_short"] - 1.0) < 1e-4 and abs(d3_m["mAP_mid"] - 1.0) < 1e-4

    # 2. Proposal AR@100 / AR@300
    rec = eval_recalls(
        [np.array([[10.0, 10.0, 50.0, 50.0]], np.float32)],
        [np.array([[10.0, 10.0, 50.0, 50.0, 0.95]], np.float32)],
        proposal_nums=(100, 300),
    )
    assert abs(float(rec["AR@100"]) - 1.0) < 1e-5

    # 3. Retrieval P/R/F1 & Canonical 1,203-class LVIS vocab
    lvis_en, lvis_zh = get_retrieval_vocab("lvis")
    assert len(lvis_en) == 1203 and len(lvis_zh) == 1203
    assert "aerosol_can" in lvis_en
    ret_m = evaluate_retrieval_per_class(
        {"cat_a": [1, 2], "cat_b": [2]}, {"cat_a": {1, 2}, "cat_b": {2, 3}}
    )
    assert abs(ret_m["per_class"]["cat_a"]["f1"] - 1.0) < 1e-4
    assert abs(ret_m["per_class"]["cat_b"]["recall"] - 0.5) < 1e-4

    # 4. RefCOCO P@1/5/10
    rc_m = compute_refcoco_metrics(
        [
            {
                "gt_bbox": [10, 10, 50, 50],
                "pred_bboxes": [[0, 0, 5, 5], [10, 10, 50, 50]],
                "pred_scores": [0.4, 0.9],
            }
        ]
    )
    assert rc_m["P@1"] == 1.0

    # 5. gRefCOCO F1_score / N_acc / T_acc (including empty-target sample)
    gr_m = compute_grefcoco_metrics(
        [
            {
                "pred_bboxes": [[10, 10, 50, 50]],
                "gt_bboxes": [[10, 10, 50, 50]],
                "no_target": False,
            },
            {"pred_bboxes": np.zeros((0, 4)), "gt_bboxes": np.zeros((0, 4)), "no_target": True},
        ]
    )
    assert gr_m["F1_score"] == 1.0 and gr_m["N_acc"] == 1.0 and gr_m["T_acc"] == 1.0

    # 6. HumanRef DensityF1 + rejection domain
    hr_gt = [
        {
            "id": "1",
            "domain": "attribute",
            "answer_boxes": [[10, 10, 40, 40]],
            "candidate_boxes": [[10, 10, 40, 40], [50, 50, 80, 80]],
        },
        {
            "id": "2",
            "domain": "rejection",
            "answer_boxes": [],
            "candidate_boxes": [[10, 10, 40, 40]],
        },
    ]
    hr_m = compute_humanref_metrics(hr_gt, {"1": [[10, 10, 40, 40]], "2": []})
    assert abs(hr_m["overall"]["density_f1_50"] - 1.0) < 1e-5
    assert abs(hr_m["rejection_score"] - 1.0) < 1e-5


def test_postprocess_multiquery_grounding_no_fake_zero_detections() -> None:
    """Verify single_box=True + apply_nms=True emits only winning-class boxes (no 0.0 fakes)."""
    from wedetect_jax.eval import postprocess_multiquery_grounding

    props = np.array([[10.0, 10.0, 50.0, 50.0], [100.0, 100.0, 160.0, 160.0]], dtype=np.float32)
    per_q = [
        np.array([0.9, 0.1], dtype=np.float32),
        np.array([0.2, 0.8], dtype=np.float32),
        np.array([0.1, 0.2], dtype=np.float32),
    ]
    boxes, scores, labels = postprocess_multiquery_grounding(
        props, per_q, single_box=True, apply_nms=True, score_thre=-1.0
    )
    assert boxes.shape[0] == 2
    assert np.all(scores > 0.5)
    assert labels.tolist() == [0, 1]


def test_yolo_world_loss_rejects_class_mismatch_and_inverted_ciou_finite() -> None:
    """Verify yolo_world_loss checks cls_logits.shape[-1] == num_classes and inverted CIoU stays finite."""
    import pytest

    from wedetect_jax.training import bbox_overlaps, yolo_world_loss
    from wedetect_jax.types import DetectorTrainPreds

    preds = DetectorTrainPreds(
        cls_logits=jnp.zeros((1, 4, 3), dtype=jnp.float32),
        dfl_logits=jnp.zeros((1, 4, 4, 16), dtype=jnp.float32),
        pred_bboxes=jnp.tile(jnp.array([[0.0, 0.0, 32.0, 32.0]], dtype=jnp.float32), (1, 4, 1)),
        priors_xy=jnp.array([[16.0, 16.0], [48.0, 16.0], [16.0, 48.0], [48.0, 48.0]]),
        strides=jnp.full((4, 1), 8.0, dtype=jnp.float32),
    )
    with pytest.raises(ValueError, match="num_classes"):
        yolo_world_loss(
            preds,
            gt_bboxes=jnp.zeros((1, 2, 4), dtype=jnp.float32),
            gt_labels=jnp.zeros((1, 2), dtype=jnp.int32),
            gt_valid_mask=jnp.zeros((1, 2), dtype=bool),
            num_classes=1,
        )

    eps = 1e-7
    inv_box = jnp.array([[0.0, 10.0, 20.0, 10.0 - eps]], dtype=jnp.float32)
    tgt_box = jnp.array([[0.0, 0.0, 20.0, 20.0]], dtype=jnp.float32)
    ciou = bbox_overlaps(inv_box, tgt_box, iou_mode="ciou", bbox_format="xyxy", eps=eps)
    chex.assert_tree_all_finite(ciou)


def test_frozen_grads_do_not_shrink_trainable_clipping() -> None:
    """Verify frozen params receiving large gradients do not trigger global norm clipping on trainable params."""
    from wedetect_jax.training import build_ref_optimizer

    cfg = Qwen3VLRefConfig(
        variant="tiny-clip",
        vision=Qwen3VLVisionConfig(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=2,
            out_hidden_size=32,
            deepstack_visual_indexes=(0,),
        ),
        text=Qwen3VLTextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            mrope_section=(4, 2, 2),
        ),
    )

    def _run_update(frozen_grad_scale: float) -> np.ndarray:
        model = WeDetectRefModel(cfg, dtype=jnp.float32, attn_impl="xla", rngs=nnx.Rngs(0))
        opt, _ = build_ref_optimizer(
            model, stage=1, base_lr=1e-3, total_steps=10, warmup_ratio=0.0, max_grad_norm=5.0
        )

        def _dummy_loss(m: WeDetectRefModel) -> jax.Array:
            trainable = jnp.sum(m.out_proj.kernel[...]) * 1e-2
            frozen = jnp.sum(m.layers[0].q_proj.kernel[...]) * frozen_grad_scale  # type: ignore[union-attr]
            return trainable + frozen

        _, grads = nnx.value_and_grad(_dummy_loss)(model)
        before = np.asarray(model.out_proj.kernel[...]).copy()
        opt.update(model, grads)
        return np.asarray(model.out_proj.kernel[...]) - before

    delta_small = _run_update(0.0)
    delta_huge = _run_update(1000.0)
    assert np.allclose(delta_small, delta_huge, atol=1e-7)


def test_grain_multiepoch_random_map_and_orbax_bytes_restore(tmp_path: Path, monkeypatch) -> None:
    """Verify Grain random_map varies per epoch and restore_orbax_v1_checkpoint handles relative paths & bytes state."""
    from wedetect_jax.training import (
        COCOGrainSource,
        build_wedetect_grain_iterator,
        build_wedetect_optimizer,
        restore_orbax_v1_checkpoint,
        save_orbax_v1_checkpoint,
    )

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for i in range(4):
        arr = np.full((64, 64, 3), 40 + i * 40, dtype=np.uint8)
        Image.fromarray(arr).save(img_dir / f"{i}.jpg")

    ann_path = tmp_path / "ann.json"
    ann_path.write_text(
        json.dumps(
            {
                "categories": [{"id": 1, "name": "person"}],
                "images": [
                    {"id": i + 1, "file_name": f"{i}.jpg", "width": 64, "height": 64}
                    for i in range(4)
                ],
                "annotations": [
                    {"id": i + 1, "image_id": i + 1, "category_id": 1, "bbox": [8, 8, 24, 24]}
                    for i in range(4)
                ],
            }
        ),
        encoding="utf-8",
    )

    src = COCOGrainSource(ann_path, img_dir, img_scale=(64, 64), max_num_samples=1, seed=7)
    it = build_wedetect_grain_iterator(src, batch_size=2, seed=7, num_epochs=2, shuffle=False)
    e1_b0 = next(it)
    _ = next(it)
    e2_b0 = next(it)
    assert not np.allclose(e1_b0["images"], e2_b0["images"])

    # Verify relative ckpt_dir + zero-worker bytes-state Grain DatasetIterator atomic roundtrip
    from dataclasses import replace

    monkeypatch.chdir(tmp_path)
    cfg = WeDetectConfig.from_variant("tiny")
    cfg_s = replace(
        cfg,
        depths=(1, 1, 1, 1),
        img_size=64,
        num_prompts=1,
        language_variant="base",
    )
    prop = WeDetectProposalTower(cfg_s, fused=False, num_prompts=1, rngs=nnx.Rngs(0))
    pair = WeDetectTrainPair(vision=prop, text=None)
    opt, _, _ = build_wedetect_optimizer(pair, mode="closed_set", total_steps=4, warmup_steps=1)

    it_save = build_wedetect_grain_iterator(
        src, batch_size=2, seed=7, num_epochs=2, shuffle=False, num_workers=0, num_threads=0
    )
    assert isinstance(it_save.get_state(), dict)
    _ = next(it_save)
    save_orbax_v1_checkpoint(Path("rel_orbax"), 1, pair, opt, grain_iterator=it_save)
    assert (Path("rel_orbax") / "1" / "data").exists()
    assert not list(Path("rel_orbax").glob("grain_state_step_*.json"))
    expected_next = next(it_save)

    it_load = build_wedetect_grain_iterator(
        src, batch_size=2, seed=7, num_epochs=2, shuffle=False, num_workers=0, num_threads=0
    )
    step = restore_orbax_v1_checkpoint(
        Path("rel_orbax"),
        pair,
        opt,
        grain_iterator=it_load,
    )
    assert step == 1
    restored_next = next(it_load)
    np.testing.assert_allclose(restored_next["images"], expected_next["images"], rtol=0, atol=0)


def test_tpu_serialization_uint8_step_remat_stages_and_profile(tmp_path: Path) -> None:
    """Guard Safetensors layout order, uint8 step parity, selective remat, and TPU profile."""
    from safetensors import safe_open

    from wedetect_jax.runtime import detect_gpu_profile
    from wedetect_jax.training import (
        COCOGrainSource,
        build_wedetect_grain_iterator,
        make_wedetect_pure_train_step,
    )
    from wedetect_jax.weights import save_jax_safetensors, save_nnx_safetensors

    # 1. Non-contiguous / Fortran-order tensor must serialize in exact logical C-order
    f_arr = np.asfortranarray(np.arange(2 * 3 * 4 * 5, dtype=np.float32).reshape(2, 3, 4, 5))
    bf_arr = jnp.asarray(f_arr, dtype=jnp.bfloat16)
    sf_path = save_jax_safetensors(
        {"k_f32": f_arr, "k_bf16": bf_arr}, tmp_path / "layout.safetensors"
    )
    with safe_open(str(sf_path), framework="numpy") as fp:
        np.testing.assert_allclose(fp.get_tensor("k_f32"), f_arr, rtol=0, atol=0)
        np.testing.assert_allclose(
            fp.get_tensor("k_bf16").astype(np.float32),
            np.asarray(bf_arr, dtype=np.float32),
            rtol=0,
            atol=0,
        )

    # 2. Selective stage remat + uint8 train step + pure step exact parity vs float32 normalized inputs
    from dataclasses import replace

    cfg = replace(_make_small_proposal_cfg(num_prompts=1), img_size=64)
    rng = np.random.default_rng(13)
    img_u8 = rng.integers(0, 256, size=(2, 64, 64, 3), dtype=np.uint8)
    common: dict[str, jax.Array] = {
        "gt_bboxes": jnp.asarray(
            np.tile(np.array([[[10.0, 10.0, 50.0, 50.0]]], np.float32), (2, 1, 1))
        ),
        "gt_labels": jnp.zeros((2, 1), dtype=jnp.int32),
        "gt_valid_mask": jnp.ones((2, 1), dtype=jnp.bool_),
    }

    m_f32 = WeDetectProposalTower(cfg, fused=False, num_prompts=1, rngs=nnx.Rngs(5))
    m_u8 = WeDetectProposalTower(cfg, fused=False, num_prompts=1, rngs=nnx.Rngs(5))
    m_pure = WeDetectProposalTower(cfg, fused=False, num_prompts=1, rngs=nnx.Rngs(5))
    m_u8.backbone.use_remat = (0, 1)
    m_pure.backbone.use_remat = (0, 1)
    pair_f32 = WeDetectTrainPair(vision=m_f32, text=None)
    pair_u8 = WeDetectTrainPair(vision=m_u8, text=None)
    pair_pure = WeDetectTrainPair(vision=m_pure, text=None)
    opt_f32, _, _ = build_wedetect_optimizer(
        pair_f32, mode="closed_set", total_steps=4, warmup_steps=0
    )
    opt_u8, _, _ = build_wedetect_optimizer(
        pair_u8, mode="closed_set", total_steps=4, warmup_steps=0
    )
    opt_pure, _, _ = build_wedetect_optimizer(
        pair_pure, mode="closed_set", total_steps=4, warmup_steps=0
    )
    step_fn = make_wedetect_train_step(mode="closed_set", num_classes=1, global_batch_size=2)
    pure_st, pure_fn, sync_fn = make_wedetect_pure_train_step(
        pair_pure, opt_pure, mode="closed_set", num_classes=1, global_batch_size=2
    )

    met_f32 = step_fn(
        pair_f32, opt_f32, {**common, "images": jnp.asarray(img_u8, dtype=jnp.float32) / 255.0}
    )
    met_u8 = step_fn(pair_u8, opt_u8, {**common, "images": jnp.asarray(img_u8, dtype=jnp.uint8)})
    pure_st, met_pure = pure_fn(pure_st, {**common, "images": jnp.asarray(img_u8, dtype=jnp.uint8)})
    sync_fn(pure_st)
    chex.assert_trees_all_close(met_f32.loss_total, met_u8.loss_total, atol=1e-5, rtol=1e-5)
    chex.assert_trees_all_close(met_u8.loss_total, met_pure.loss_total, atol=1e-6, rtol=1e-6)
    chex.assert_trees_all_close(
        m_u8.backbone.stem_conv.kernel[...], m_pure.backbone.stem_conv.kernel[...], atol=1e-6
    )
    sf_mod = save_nnx_safetensors(m_pure, tmp_path / "m_pure.safetensors")
    assert sf_mod.exists()

    # 3. Assigner num_classes=1 fast path matches general path properties
    priors = jnp.array([[20.0, 20.0], [30.0, 30.0], [90.0, 90.0]], dtype=jnp.float32)
    pboxes = jnp.array(
        [[[10.0, 10.0, 40.0, 40.0], [15.0, 15.0, 45.0, 45.0], [80.0, 80.0, 110.0, 110.0]]]
    )
    pscores = jnp.full((1, 3, 1), 0.6, dtype=jnp.float32)
    a1 = batch_task_aligned_assign(
        pboxes,
        pscores,
        priors,
        jnp.array([[0, 0]], dtype=jnp.int32),
        jnp.array([[[10.0, 10.0, 45.0, 45.0], [0.0, 0.0, 0.0, 0.0]]], dtype=jnp.float32),
        jnp.array([[True, False]]),
        num_classes=1,
        topk=2,
    )
    assert int(jnp.sum(a1.fg_mask)) == 2
    assert jnp.all(a1.assigned_labels[~a1.fg_mask] == 1)
    assert jnp.all(a1.assigned_labels[a1.fg_mask] == 0)

    # 4. COCOGrainSource as_uint8 + bounded ReadOptions prefetching & TPU profile contract
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for i in range(4):
        Image.new("RGB", (64, 64), (30 * i + 10, 40, 80)).save(img_dir / f"{i}.jpg")
    ann_path = tmp_path / "ann.json"
    ann_path.write_text(
        json.dumps(
            {
                "categories": [{"id": 1, "name": "obj"}],
                "images": [
                    {"id": i + 1, "file_name": f"{i}.jpg", "width": 64, "height": 64}
                    for i in range(4)
                ],
                "annotations": [
                    {"id": i + 1, "image_id": i + 1, "category_id": 1, "bbox": [8, 8, 24, 24]}
                    for i in range(4)
                ],
            }
        ),
        encoding="utf-8",
    )
    src_u8 = COCOGrainSource(
        ann_path, img_dir, img_scale=(64, 64), max_gt=8, max_num_samples=1, as_uint8=True, seed=3
    )
    it_u8 = build_wedetect_grain_iterator(
        src_u8,
        batch_size=2,
        seed=3,
        num_epochs=1,
        shuffle=False,
        num_threads=2,
        prefetch_buffer_size=4,
    )
    b0 = next(it_u8)
    assert b0["images"].dtype == np.uint8
    assert b0["images"].shape == (2, 64, 64, 3)

    tpu_prof = detect_gpu_profile("tpu")
    assert tpu_prof.detector_dtype == jnp.bfloat16
    assert tpu_prof.ref_attn_impl == "xla"


def test_orbax_v1_and_grain_resharded_resume_parity(tmp_path: Path) -> None:
    """Verify 2+2-step atomic Orbax v1 + Grain resume across 4-device -> 8-device resharding matches 4 uninterrupted steps."""
    from wedetect_jax.training import build_wedetect_grain_iterator

    cfg = _make_small_proposal_cfg(num_prompts=2)
    rng = np.random.default_rng(101)
    records = [
        {
            "images": rng.uniform(0.0, 1.0, size=(128, 128, 3)).astype(np.float32),
            "gt_bboxes": np.array([[16.0, 16.0, 80.0, 80.0]], dtype=np.float32),
            "gt_labels": np.array([i % 2], dtype=np.int32),
            "gt_valid_mask": np.array([True], dtype=bool),
        }
        for i in range(32)
    ]

    mesh_a = make_data_mesh(num_devices=4)
    mesh_b = make_data_mesh(num_devices=8)
    assert len(mesh_a.devices) == 4 and len(mesh_b.devices) == 8
    global_bs = 8

    def _build_pair_and_opt() -> tuple[WeDetectTrainPair, nnx.Optimizer]:
        vis = WeDetectProposalTower(
            cfg, fused=False, num_prompts=2, use_mlp_adapter=True, rngs=nnx.Rngs(17)
        )
        pair = WeDetectTrainPair(vision=vis, text=None)
        opt, _, _ = build_wedetect_optimizer(
            pair,
            mode="uni_prompt",
            base_lr=3e-4,
            total_steps=8,
            global_batch_size=global_bs,
            warmup_steps=0,
        )
        return pair, opt

    step_fn = make_wedetect_train_step(
        mode="uni_prompt", num_classes=2, global_batch_size=global_bs
    )

    # 1. Uninterrupted 4-step baseline on 4-device mesh_a
    pair_full, opt_full = _build_pair_and_opt()
    replicate_nnx_on_mesh(pair_full, mesh_a)
    replicate_nnx_on_mesh(opt_full, mesh_a)
    it_full = build_wedetect_grain_iterator(
        records, batch_size=global_bs, seed=99, shuffle=True, num_workers=0, num_threads=0
    )
    losses_full = [
        float(step_fn(pair_full, opt_full, shard_batch_on_mesh(next(it_full), mesh_a)).loss_total)
        for _ in range(4)
    ]

    # 2. Run 2 steps on 4-device mesh_a -> atomic checkpoint save -> restore onto 8-device mesh_b -> 2 more steps
    pair_a, opt_a = _build_pair_and_opt()
    replicate_nnx_on_mesh(pair_a, mesh_a)
    replicate_nnx_on_mesh(opt_a, mesh_a)
    it_a = build_wedetect_grain_iterator(
        records, batch_size=global_bs, seed=99, shuffle=True, num_workers=0, num_threads=0
    )
    losses_resumed = [
        float(step_fn(pair_a, opt_a, shard_batch_on_mesh(next(it_a), mesh_a)).loss_total)
        for _ in range(2)
    ]
    ckpt_dir = tmp_path / "reshard_orbax"
    save_orbax_v1_checkpoint(ckpt_dir, 2, pair_a, opt_a, grain_iterator=it_a)
    assert not list(ckpt_dir.glob("grain_state_step_*.json"))

    vis_b = WeDetectProposalTower(
        cfg, fused=False, num_prompts=2, use_mlp_adapter=True, rngs=nnx.Rngs(999)
    )
    pair_b = WeDetectTrainPair(vision=vis_b, text=None)
    opt_b, _, _ = build_wedetect_optimizer(
        pair_b,
        mode="uni_prompt",
        base_lr=3e-4,
        total_steps=8,
        global_batch_size=global_bs,
        warmup_steps=0,
    )
    replicate_nnx_on_mesh(pair_b, mesh_b)
    replicate_nnx_on_mesh(opt_b, mesh_b)
    it_b = build_wedetect_grain_iterator(
        records, batch_size=global_bs, seed=99, shuffle=True, num_workers=0, num_threads=0
    )
    restored_step = restore_orbax_v1_checkpoint(ckpt_dir, pair_b, opt_b, grain_iterator=it_b)
    assert restored_step == 2
    assert len(vis_b.embeddings[...].sharding.device_set) == 8

    for _ in range(2):
        met_b = step_fn(pair_b, opt_b, shard_batch_on_mesh(next(it_b), mesh_b))
        losses_resumed.append(float(met_b.loss_total))

    np.testing.assert_allclose(losses_resumed, losses_full, rtol=1e-5, atol=1e-5)
    chex.assert_trees_all_close(
        jax.device_get(nnx.state(pair_b, nnx.Param)),
        jax.device_get(nnx.state(pair_full, nnx.Param)),
        rtol=1e-5,
        atol=1e-5,
    )


def test_optax_fp16_params_safe_eps() -> None:
    """Verify build_wedetect_optimizer and build_ref_optimizer guard Optax 0.2.9 against subnormal FP16 eps."""
    from wedetect_jax.training import build_ref_optimizer

    # 1. WeDetectProposalTower with float16 trainable parameters
    cfg = _make_small_proposal_cfg(num_prompts=2)
    vis_fp16 = WeDetectProposalTower(
        cfg,
        fused=False,
        num_prompts=2,
        dtype=jnp.float16,
        param_dtype=jnp.float16,
        rngs=nnx.Rngs(3),
    )
    pair_fp16 = WeDetectTrainPair(vision=vis_fp16, text=None)
    opt_det, _, _ = build_wedetect_optimizer(
        pair_fp16,
        mode="closed_set",
        base_lr=1e-4,
        total_steps=4,
        global_batch_size=2,
        warmup_steps=0,
    )
    step_det = make_wedetect_train_step(mode="closed_set", num_classes=2, global_batch_size=2)
    det_batch = {
        "images": jax.random.uniform(jax.random.key(31), (2, 128, 128, 3), dtype=jnp.float16),
        "gt_bboxes": jnp.tile(
            jnp.array([[[20.0, 20.0, 80.0, 80.0]]], dtype=jnp.float32), (2, 1, 1)
        ),
        "gt_labels": jnp.zeros((2, 1), dtype=jnp.int32),
        "gt_valid_mask": jnp.ones((2, 1), dtype=bool),
    }
    met_det = step_det(pair_fp16, opt_det, det_batch)
    chex.assert_tree_all_finite((met_det.loss_total, met_det.grad_norm, vis_fp16.embeddings[...]))

    # 2. WeDetectRefModel with float16 trainable parameters
    rcfg = Qwen3VLRefConfig(
        variant="tiny-fp16",
        vision=Qwen3VLVisionConfig(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=2,
            out_hidden_size=32,
            num_position_embeddings=2304,
            deepstack_visual_indexes=(0, 0),
        ),
        text=Qwen3VLTextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            mrope_section=(4, 2, 2),
        ),
        roi_output_size=2,
    )
    ref_fp16 = WeDetectRefModel(
        rcfg,
        dtype=jnp.float16,
        param_dtype=jnp.float16,
        attn_impl="xla",
        prune_last_layer=True,
        rngs=nnx.Rngs(4),
    )
    opt_ref, _ = build_ref_optimizer(
        ref_fp16, stage=3, base_lr=1e-4, total_steps=4, warmup_ratio=0.0, freeze_vision=False
    )
    step_ref = make_ref_train_step(stage=3, grid_hm=2, grid_wm=2)
    ref_batch = {
        "input_ids": jnp.ones((1, 16), dtype=jnp.int32),
        "attention_mask": jnp.ones((1, 16), dtype=bool),
        "pixel_values": jax.random.normal(jax.random.key(32), (1, 16, 1536), dtype=jnp.float32)
        * 0.1,
        "interp_indices": jnp.zeros((1, 16, 4), dtype=jnp.int32),
        "interp_weights": jnp.full((1, 16, 4), 0.25, dtype=jnp.float32),
        "vision_pos_ids": jnp.zeros((1, 16, 2), dtype=jnp.int32),
        "text_pos_ids": jnp.zeros((1, 3, 16), dtype=jnp.int32),
        "bboxes": jnp.array(
            [[[10.0, 10.0, 50.0, 50.0], [20.0, 20.0, 80.0, 80.0]]], dtype=jnp.float32
        ),
        "proposal_valid_mask": jnp.ones((1, 2), dtype=bool),
        "ori_wh": jnp.array([[100.0, 100.0]], dtype=jnp.float32),
        "image_token_indices": jnp.array([[1, 2, 3, 4]], dtype=jnp.int32),
        "object_token_indices": jnp.array([[8, 10]], dtype=jnp.int32),
        "target_scores": jnp.array([[1.0, 0.0]], dtype=jnp.float32),
    }
    met_ref = step_ref(ref_fp16, opt_ref, ref_batch)
    chex.assert_tree_all_finite(
        (met_ref.loss_total, met_ref.grad_norm, ref_fp16.out_proj.kernel[...])
    )
