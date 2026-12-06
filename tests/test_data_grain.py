"""Determinism, transform invariants, COCO/referring sources, and Orbax v1 resume tests."""

import json
import pickle
from pathlib import Path

import grain
import numpy as np
from etils import epath
from orbax.checkpoint.experimental import v1 as ocp_v1
from PIL import Image

from wedetect_jax.data import (
    WEDETECT_PAD_VALUE,
    CocoDetectionDataSource,
    DetectionAugmentConfig,
    DetectionDatasetConfig,
    GrainIteratorCheckpointable,
    LetterboxConfig,
    LetterboxTransform,
    MixUpTransform,
    MosaicTransform,
    MultiGranularityLabelSampler,
    RandomAffineTransform,
    RandomHorizontalFlip,
    RandomHSVAug,
    ReferringDatasetConfig,
    ReferringDataSource,
    ReferringPipelineTransform,
    ReferringTransformConfig,
    SyntheticDetectionDataSource,
    SyntheticReferringDataSource,
    build_detection_dataset,
    build_referring_dataset,
)
from wedetect_jax.data._sources import _normalize_path


def _write_coco_fixture(root: Path, num_images: int = 8) -> tuple[Path, Path]:
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    images = []
    annotations = []
    ann_id = 1

    for idx in range(num_images):
        rng = np.random.default_rng(500 + idx)
        height, width = 48, 64
        arr = rng.integers(10, 80, size=(height, width, 3), dtype=np.uint8)
        arr[8:28, 12:36] = np.array([220, 40, 40], dtype=np.uint8)
        file_name = f"img_{idx:03d}.png"
        Image.fromarray(arr, mode="RGB").save(img_dir / file_name)
        images.append({"id": idx + 1, "file_name": file_name, "height": height, "width": width})

        if idx < num_images - 1:
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": idx + 1,
                    "category_id": 10 if idx % 2 == 0 else 20,
                    "candidate_category_ids": [10, 20, 30],
                    "bbox": [12.0, 8.0, 24.0, 20.0],
                    "iscrowd": 0,
                }
            )
            ann_id += 1
        # Add an iscrowd annotation and a degenerate zero-width annotation to verify filtering.
        annotations.append(
            {
                "id": ann_id,
                "image_id": idx + 1,
                "category_id": 10,
                "bbox": [0.0, 0.0, 10.0, 10.0],
                "iscrowd": 1,
            }
        )
        ann_id += 1
        annotations.append(
            {
                "id": ann_id,
                "image_id": idx + 1,
                "category_id": 10,
                "bbox": [4.0, 4.0, 0.0, 10.0],
                "iscrowd": 0,
            }
        )
        ann_id += 1

    coco_payload = {
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": 10, "name": "person"},
            {"id": 20, "name": "bicycle"},
            {"id": 30, "name": "vehicle"},
        ],
    }
    ann_file = root / "instances.json"
    ann_file.write_text(json.dumps(coco_payload), encoding="utf-8")
    return img_dir, ann_file


def test_coco_source_round_trip_multi_granularity_and_epath(tmp_path: Path) -> None:
    img_dir, ann_file = _write_coco_fixture(tmp_path / "coco", num_images=6)

    src = CocoDetectionDataSource(img_dir, ann_file, filter_empty_gt=False)
    assert isinstance(src, grain.sources.RandomAccessDataSource)
    assert len(src) == 6
    assert src.num_classes == 3
    assert src.class_names == ("person", "bicycle", "vehicle")

    rec0 = src[0]
    assert rec0["image"].shape == (48, 64, 3)
    assert rec0["image"].dtype == np.uint8
    np.testing.assert_allclose(rec0["gt_bboxes"], [[12.0, 8.0, 36.0, 28.0]], atol=1e-6)
    np.testing.assert_array_equal(rec0["gt_labels"], [0])
    assert rec0["candidate_labels"] == [[0, 1, 2]]

    # Last image has no valid annotations -> empty arrays when filter_empty_gt=False.
    rec_empty = src[5]
    assert rec_empty["gt_bboxes"].shape == (0, 4)
    assert rec_empty["gt_labels"].shape == (0,)

    filtered = CocoDetectionDataSource(img_dir, ann_file, filter_empty_gt=True)
    assert len(filtered) == 5

    # Pickling works for Grain multiprocessing.
    restored = pickle.loads(pickle.dumps(src))
    assert repr(restored) == repr(src)
    np.testing.assert_array_equal(restored[1]["image"], src[1]["image"])

    # Cloud URIs are preserved without local .resolve().
    gcs = _normalize_path("gs://wedetect-bucket/coco/val2017")
    assert isinstance(gcs, epath.Path)
    assert str(gcs) == "gs://wedetect-bucket/coco/val2017"


def test_referring_source_json_and_jsonl_and_synthetic_sources(tmp_path: Path) -> None:
    img_dir = tmp_path / "ref_imgs"
    img_dir.mkdir()
    img = np.full((32, 48, 3), 120, dtype=np.uint8)
    Image.fromarray(img, mode="RGB").save(img_dir / "a.png")

    # External proposals + JSON list format (matching sft_referring.py).
    proposals_file = tmp_path / "proposals.json"
    proposals_file.write_text(
        json.dumps({"a.png": [[4.0, 4.0, 20.0, 20.0], [25.0, 10.0, 40.0, 25.0]]}),
        encoding="utf-8",
    )
    ann_json = tmp_path / "ref.json"
    ann_json.write_text(
        json.dumps(
            [
                {
                    "image": "a.png",
                    "class_name": "red cup",
                    "bounding_boxes": [[4.0, 4.0, 20.0, 20.0]],
                }
            ]
        ),
        encoding="utf-8",
    )
    src_json = ReferringDataSource(ann_json, image_dir=img_dir, proposals_file=proposals_file)
    assert len(src_json) == 1
    sample = src_json[0]
    assert sample["query"] == "red cup"
    assert sample["proposals"].shape == (2, 4)
    assert sample["gt_boxes"].shape == (1, 4)

    # JSONL inline proposals format.
    ann_jsonl = tmp_path / "ref.jsonl"
    ann_jsonl.write_text(
        json.dumps(
            {
                "image": "a.png",
                "query": "blue mug",
                "proposals": [[0.0, 0.0, 10.0, 10.0]],
                "gt_boxes": [[0.0, 0.0, 10.0, 10.0]],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    src_jsonl = ReferringDataSource(ann_jsonl, image_dir=img_dir)
    assert src_jsonl[0]["query"] == "blue mug"

    # Synthetic sources determinism and pickling.
    syn_det = SyntheticDetectionDataSource(num_samples=6, image_size=(48, 64), seed=11)
    syn_ref = SyntheticReferringDataSource(num_samples=6, image_size=(48, 48), seed=13)
    np.testing.assert_array_equal(
        syn_det[2]["image"], pickle.loads(pickle.dumps(syn_det))[2]["image"]
    )
    np.testing.assert_array_equal(
        syn_ref[2]["proposals"], pickle.loads(pickle.dumps(syn_ref))[2]["proposals"]
    )


def test_letterbox_flip_hsv_affine_label_sampler_mosaic_and_mixup() -> None:
    # Create image with distinctive bright red box at [10, 8, 30, 24] in a 32x64 image.
    img = np.zeros((32, 64, 3), dtype=np.uint8)
    img[8:24, 10:30] = np.array([255, 0, 0], dtype=np.uint8)
    rec = {
        "image": img,
        "gt_bboxes": np.array([[10.0, 8.0, 30.0, 24.0]], dtype=np.float32),
        "gt_labels": np.array([0], dtype=np.int32),
        "candidate_labels": [[0, 2, 4]],
    }

    # 1. Letterbox: 32x64 -> 64x64 has ratio=1.0, pad_left=0, pad_top=16, pad=(114,114,114)/255.
    lb = LetterboxTransform(LetterboxConfig(image_size=(64, 64), max_num_boxes=8))
    lb_out = lb.map(rec)
    assert lb_out["image"].shape == (64, 64, 3)
    assert lb_out["image"].dtype == np.float32
    assert lb_out["gt_bboxes"].shape == (8, 4)
    assert lb_out["gt_mask"].shape == (8,)
    assert int(lb_out["gt_mask"].sum()) == 1
    np.testing.assert_allclose(lb_out["gt_bboxes"][0], [10.0, 24.0, 30.0, 40.0], atol=1e-5)
    # Top padding region must equal exactly 114 / 255.0 (no ImageNet mean/std).
    expected_pad = np.array(WEDETECT_PAD_VALUE, dtype=np.float32) / 255.0
    np.testing.assert_allclose(lb_out["image"][2, 2], expected_pad, atol=1e-6)
    # Red box interior pixel must equal [1.0, 0.0, 0.0].
    np.testing.assert_allclose(lb_out["image"][32, 20], [1.0, 0.0, 0.0], atol=1e-6)

    # 2. Forced horizontal flip keeps red pixels strictly inside flipped box [34, 8, 54, 24].
    flip = RandomHorizontalFlip(prob=1.0)
    flipped = flip.random_map(rec, np.random.default_rng(0))
    np.testing.assert_allclose(flipped["gt_bboxes"], [[34.0, 8.0, 54.0, 24.0]], atol=1e-6)
    np.testing.assert_array_equal(flipped["image"][16, 44], [255, 0, 0])
    np.testing.assert_array_equal(flipped["image"][16, 20], [0, 0, 0])
    # Double flip restores exact original image and boxes.
    double_flipped = flip.random_map(flipped, np.random.default_rng(1))
    np.testing.assert_array_equal(double_flipped["image"], rec["image"])
    np.testing.assert_allclose(double_flipped["gt_bboxes"], rec["gt_bboxes"], atol=1e-6)

    # 3. HSV jitter: deterministic with rng and leaves boxes unchanged.
    hsv = RandomHSVAug(hue_delta=0.05, saturation_delta=0.5, value_delta=0.4)
    hsv_a = hsv.random_map(rec, np.random.default_rng(9))
    hsv_b = hsv.random_map(rec, np.random.default_rng(9))
    np.testing.assert_array_equal(hsv_a["image"], hsv_b["image"])
    np.testing.assert_array_equal(hsv_a["gt_bboxes"], rec["gt_bboxes"])
    assert not np.array_equal(hsv_a["image"], rec["image"])

    # 4. RandomAffineTransform: deterministic and keeps boxes in bounds.
    affine = RandomAffineTransform(scale_range=(0.75, 1.25), translate_ratio=0.1)
    aff_a = affine.random_map(rec, np.random.default_rng(5))
    aff_b = affine.random_map(rec, np.random.default_rng(5))
    np.testing.assert_array_equal(aff_a["image"], aff_b["image"])
    np.testing.assert_allclose(aff_a["gt_bboxes"], aff_b["gt_bboxes"], atol=1e-6)
    if aff_a["gt_bboxes"].shape[0] > 0:
        assert float(aff_a["gt_bboxes"][:, 0].min()) >= 0.0
        assert float(aff_a["gt_bboxes"][:, 2].max()) <= 64.0
        assert float(aff_a["gt_bboxes"][:, 3].max()) <= 32.0

    # 5. MultiGranularityLabelSampler samples from candidate_labels deterministically.
    sampler = MultiGranularityLabelSampler()
    seen = {
        int(sampler.random_map(rec, np.random.default_rng(seed))["gt_labels"][0])
        for seed in range(25)
    }
    assert seen.issubset({0, 2, 4})
    assert len(seen) >= 2

    # 6. Mosaic & MixUp helpers.
    syn = SyntheticDetectionDataSource(num_samples=4, image_size=(48, 48), seed=3)
    records = [syn[i] for i in range(4)]
    mosaic = MosaicTransform(output_size=(64, 64))
    m_a = mosaic(records, np.random.default_rng(12))
    m_b = mosaic(records, np.random.default_rng(12))
    assert m_a["image"].shape == (64, 64, 3)
    np.testing.assert_array_equal(m_a["image"], m_b["image"])
    np.testing.assert_allclose(m_a["gt_bboxes"], m_b["gt_bboxes"], atol=1e-6)
    assert m_a["gt_bboxes"].shape[0] >= 1
    assert float(m_a["gt_bboxes"][:, 2].max()) <= 64.0
    assert float(m_a["gt_bboxes"][:, 3].max()) <= 64.0

    mixup = MixUpTransform(beta=32.0)
    mu = mixup(records[0], records[1], np.random.default_rng(15))
    assert mu["image"].shape == records[0]["image"].shape
    assert (
        mu["gt_bboxes"].shape[0]
        == records[0]["gt_bboxes"].shape[0] + records[1]["gt_bboxes"].shape[0]
    )


def test_referring_pipeline_transform_injects_gt_and_pads() -> None:
    syn = SyntheticReferringDataSource(
        num_samples=4, image_size=(48, 48), num_proposals=5, num_gt=2
    )
    xform = ReferringPipelineTransform(
        ReferringTransformConfig(
            image_size=(64, 64),
            max_num_proposals=12,
            max_num_gt=4,
            iou_thr=0.5,
            inject_uncovered_gt=True,
            shuffle_proposals=True,
        )
    )
    out_a = xform.random_map(syn[0], np.random.default_rng(42))
    out_b = xform.random_map(syn[0], np.random.default_rng(42))
    assert out_a["image"].shape == (64, 64, 3)
    assert out_a["proposals"].shape == (12, 4)
    assert out_a["proposal_targets"].shape == (12,)
    assert out_a["proposal_mask"].shape == (12,)
    assert out_a["gt_boxes"].shape == (4, 4)
    assert int(out_a["gt_mask"].sum()) == 2
    # Every GT must be covered by at least one proposal with target > 0.5 after GT injection.
    valid_targets = out_a["proposal_targets"][out_a["proposal_mask"]]
    assert float(valid_targets.max()) > 0.5
    np.testing.assert_array_equal(out_a["proposals"], out_b["proposals"])
    np.testing.assert_array_equal(out_a["proposal_targets"], out_b["proposal_targets"])


def test_detection_and_referring_grain_builders_and_process_sharding() -> None:
    src = SyntheticDetectionDataSource(num_samples=12, image_size=(40, 48), seed=7)
    aug = DetectionAugmentConfig(image_size=(32, 32), max_num_boxes=8, enable_augment=False)

    cfg = DetectionDatasetConfig(
        batch_size=1,
        seed=42,
        shuffle=True,
        num_epochs=1,
        drop_remainder=False,
        augment=aug,
        num_threads=0,
        prefetch_buffer_size=0,
    )
    full = [b["image"].tobytes() for b in build_detection_dataset(cfg, source=src)]
    shard0 = [
        b["image"].tobytes()
        for b in build_detection_dataset(
            DetectionDatasetConfig(
                batch_size=1,
                seed=42,
                shuffle=True,
                num_epochs=1,
                drop_remainder=False,
                augment=aug,
                num_threads=0,
                prefetch_buffer_size=0,
                shard_index=0,
                shard_count=2,
            ),
            source=src,
        )
    ]
    shard1 = [
        b["image"].tobytes()
        for b in build_detection_dataset(
            DetectionDatasetConfig(
                batch_size=1,
                seed=42,
                shuffle=True,
                num_epochs=1,
                drop_remainder=False,
                augment=aug,
                num_threads=0,
                prefetch_buffer_size=0,
                shard_index=1,
                shard_count=2,
            ),
            source=src,
        )
    ]
    assert len(full) == 12
    assert len(shard0) == 6
    assert len(shard1) == 6
    assert set(shard0).isdisjoint(set(shard1))
    assert set(shard0) | set(shard1) == set(full)

    # Referring iterator smoke check.
    ref_src = SyntheticReferringDataSource(num_samples=8, image_size=(32, 32), seed=19)
    ref_cfg = ReferringDatasetConfig(
        batch_size=4,
        seed=5,
        shuffle=True,
        num_epochs=1,
        drop_remainder=True,
        transform=ReferringTransformConfig(image_size=(32, 32), max_num_proposals=10, max_num_gt=4),
        num_threads=0,
        prefetch_buffer_size=0,
    )
    ref_iter = build_referring_dataset(ref_cfg, source=ref_src)
    assert isinstance(ref_iter, grain.DatasetIterator)
    ref_batches = list(ref_iter)
    assert len(ref_batches) == 2
    assert ref_batches[0]["image"].shape == (4, 32, 32, 3)
    assert ref_batches[0]["proposals"].shape == (4, 10, 4)


def test_grain_iterator_orbax_v1_checkpoint_bit_exact_resume(tmp_path: Path) -> None:
    src = SyntheticDetectionDataSource(num_samples=12, image_size=(40, 48), seed=99)
    cfg = DetectionDatasetConfig(
        batch_size=3,
        seed=77,
        shuffle=True,
        num_epochs=None,  # Infinite stream crossing epoch boundaries (12 / 3 = 4 batches/epoch).
        drop_remainder=True,
        augment=DetectionAugmentConfig(
            image_size=(32, 32),
            max_num_boxes=8,
            enable_augment=True,
            enable_multi_granularity=True,
            enable_affine=True,
            enable_hsv=True,
            enable_flip=True,
        ),
        num_threads=2,
        prefetch_buffer_size=4,
    )

    ref_iter = build_detection_dataset(cfg, source=src)
    assert isinstance(ref_iter, grain.DatasetIterator)
    # Advance 5 steps (past first epoch boundary).
    for _ in range(5):
        _ = next(ref_iter)

    ckpt_dir = epath.Path(tmp_path / "orbax_v1_ckpt")
    with ocp_v1.training.Checkpointer(ckpt_dir) as checkpointer:
        saved = checkpointer.save_checkpointables(
            step=5,
            checkpointables={"data_iter": GrainIteratorCheckpointable(ref_iter)},
            force=True,
        )
        assert saved

    resumed_iter = build_detection_dataset(cfg, source=src)
    with ocp_v1.training.Checkpointer(ckpt_dir) as checkpointer:
        checkpointer.load_checkpointables(
            step=5,
            abstract_checkpointables={"data_iter": GrainIteratorCheckpointable(resumed_iter)},
        )

    # Next 6 batches (spanning a second epoch boundary) must match bit-for-bit.
    for _ in range(6):
        expected = next(ref_iter)
        actual = next(resumed_iter)
        for key in ("image", "gt_bboxes", "gt_labels", "gt_mask", "ratio", "pad"):
            np.testing.assert_array_equal(actual[key], expected[key])
