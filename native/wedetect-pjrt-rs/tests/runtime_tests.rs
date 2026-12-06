//! Unit and integration tests for the `WeDetect` native Rust PJRT runtime.
//!
//! Covers:
//! - `wedetect_pjrt_v1` bundle metadata parsing, validation, and AOT/VHLO classification
//! - Pure-Rust `.npy` v1/v2/v3 float32 2D reader/writer round-trip (little/big-endian, C/Fortran)
//! - Letterbox RGB/255.0 preprocessing, dtype packing (f32/f16/bf16), and box rescale round-trip
//! - Exact hand-computed parity for `filter_scores_and_topk`, class-aware `batched_nms`,
//!   and class-agnostic `proposal_nms`
//! - WeDetect-Anything per-FPN-level vocabulary matching math
//! - Bounding-box visualization and PNG/JPEG export
//! - `OpenXLA` PJRT C API FFI struct size/alignment/offset invariants
//! - Optional live PJRT plugin execution when `WEDETECT_PJRT_PLUGIN` and `WEDETECT_PJRT_BUNDLE` are set

use std::env;
use std::fs;

use image::{Rgb, RgbImage};
use tempfile::tempdir;

use wedetect_pjrt::bundle::{
    BUNDLE_FORMAT_V1, BundleError, BundleMetadata, BundleMode, Dtype, ExecutableKind, PjrtBundle,
    TensorSpec, classify_executable,
};
use wedetect_pjrt::pjrt::{ClientOptions, PjrtBuffer, PjrtPlugin, abi_snapshot};
use wedetect_pjrt::postprocess::{
    DetectPostprocessConfig, Proposal, batched_nms, bbox_iou, filter_scores_and_topk,
    postprocess_detections, proposal_nms, rescale_bbox,
};
use wedetect_pjrt::preprocess::{
    LETTERBOX_PAD_F32, PreprocessError, dtype_bytes_to_f32, f32_to_dtype_bytes, letterbox_rgb,
    load_rgb_image,
};
use wedetect_pjrt::visualize::{draw_detections, save_rgb_image};
use wedetect_pjrt::vocab::{
    LevelScaleBias, NpyArray2D, VocabError, encode_npy_f32_2d, load_class_names,
    match_proposals_to_vocab, parse_npy_f32_2d, read_npy_f32_2d, sigmoid, write_npy_f32_2d,
};

fn sample_reparam_metadata() -> BundleMetadata {
    BundleMetadata {
        format: BUNDLE_FORMAT_V1.to_owned(),
        mode: BundleMode::WedetectReparam,
        model_name: "wedetect_base".to_owned(),
        platform: "cpu".to_owned(),
        device_kind: "cpu".to_owned(),
        jax_version: "0.12.1".to_owned(),
        jaxlib_version: "0.12.1".to_owned(),
        executable_file: "executable.pjrt".to_owned(),
        const_args: 0,
        stripped_ifrt_header_bytes: 28,
        input_size: Some([640, 640]),
        inputs: vec![TensorSpec {
            name: "images".to_owned(),
            shape: vec![1, 640, 640, 3],
            dtype: Dtype::Float32,
        }],
        outputs: vec![
            TensorSpec {
                name: "scores".to_owned(),
                shape: vec![1, 8400, 80],
                dtype: Dtype::Float32,
            },
            TensorSpec {
                name: "bboxes".to_owned(),
                shape: vec![1, 8400, 4],
                dtype: Dtype::Float32,
            },
        ],
        grid_sizes: Some(vec![6400, 1600, 400]),
        logit_scale_exp: Some(vec![0.060_884_383, 0.199_663_04, 0.279_370_73]),
        bias: Some(vec![-12.315_344, -10.9335, -9.573_644]),
        class_names: Some(vec!["person".to_owned()]),
    }
}

#[test]
fn bundle_metadata_parses_all_modes_and_validates_invariants() {
    let dir = tempdir().expect("tempdir");
    let meta = sample_reparam_metadata();
    fs::write(
        dir.path().join("metadata.json"),
        serde_json::to_string_pretty(&meta).expect("serialize metadata"),
    )
    .expect("write metadata");
    fs::write(dir.path().join("executable.pjrt"), b"dummy-pjrt-payload").expect("write exe");

    let loaded = PjrtBundle::load(dir.path()).expect("valid bundle loads");
    assert_eq!(loaded.metadata, meta);
    assert_eq!(loaded.executable_kind(), ExecutableKind::PjrtSerialized);

    // OV mode with 2 inputs
    let mut ov = meta.clone();
    ov.mode = BundleMode::WedetectOv;
    ov.inputs.push(TensorSpec {
        name: "text_embeddings".to_owned(),
        shape: vec![1, 80, 768],
        dtype: Dtype::Float32,
    });
    ov.validate().expect("valid wedetect_ov metadata");

    // Uni mode with 3 outputs
    let mut uni = meta.clone();
    uni.mode = BundleMode::WedetectUni;
    uni.outputs[0].shape = vec![1, 8400, 256];
    uni.outputs.push(TensorSpec {
        name: "embeds".to_owned(),
        shape: vec![1, 8400, 768],
        dtype: Dtype::Float32,
    });
    uni.validate().expect("valid wedetect_uni metadata");

    // Text mode with integer inputs
    let text_meta = BundleMetadata {
        format: BUNDLE_FORMAT_V1.to_owned(),
        mode: BundleMode::WedetectText,
        model_name: "xlm_roberta_base".to_owned(),
        platform: "cpu".to_owned(),
        device_kind: "cpu".to_owned(),
        jax_version: "0.12.1".to_owned(),
        jaxlib_version: "0.12.1".to_owned(),
        executable_file: "model.mlirbc".to_owned(),
        const_args: 0,
        stripped_ifrt_header_bytes: 0,
        input_size: None,
        inputs: vec![
            TensorSpec {
                name: "input_ids".to_owned(),
                shape: vec![80, 32],
                dtype: Dtype::Int32,
            },
            TensorSpec {
                name: "attention_mask".to_owned(),
                shape: vec![80, 32],
                dtype: Dtype::Int32,
            },
        ],
        outputs: vec![TensorSpec {
            name: "text_embeddings".to_owned(),
            shape: vec![80, 768],
            dtype: Dtype::Float32,
        }],
        grid_sizes: None,
        logit_scale_exp: None,
        bias: None,
        class_names: None,
    };
    text_meta.validate().expect("valid wedetect_text metadata");

    // Reject path traversal
    let mut bad_path = meta.clone();
    bad_path.executable_file = "../escape.pjrt".to_owned();
    assert!(matches!(
        bad_path.validate(),
        Err(BundleError::InvalidMetadata(_))
    ));

    // Reject non-zero const_args
    let mut bad_const = meta.clone();
    bad_const.const_args = 1;
    assert!(matches!(
        bad_const.validate(),
        Err(BundleError::InvalidMetadata(_))
    ));

    // Reject wrong format string
    let mut bad_fmt = meta.clone();
    bad_fmt.format = "unknown_v0".to_owned();
    assert!(matches!(
        bad_fmt.validate(),
        Err(BundleError::InvalidMetadata(_))
    ));

    // Reject partial level constants
    let mut bad_levels = meta.clone();
    bad_levels.bias = None;
    assert!(matches!(
        bad_levels.validate(),
        Err(BundleError::InvalidMetadata(_))
    ));

    // Reject empty executable file
    fs::write(dir.path().join("executable.pjrt"), b"").expect("truncate exe");
    assert!(matches!(
        PjrtBundle::load(dir.path()),
        Err(BundleError::EmptyExecutable(_))
    ));
}

#[test]
fn executable_classifier_distinguishes_pjrt_aot_and_vhlo_mlir() {
    assert_eq!(
        classify_executable("executable.pjrt", b"\x08\x01binary-aot"),
        ExecutableKind::PjrtSerialized
    );
    assert_eq!(
        classify_executable("executable.pjrt", b"ML\xefR\x01\x02bytecode"),
        ExecutableKind::StableHloMlir
    );
    assert_eq!(
        classify_executable("model.vhlo", b"anything"),
        ExecutableKind::StableHloMlir
    );
    assert_eq!(
        classify_executable("model.mlir", b"module @jit_fn {}"),
        ExecutableKind::StableHloMlir
    );
}

#[test]
fn npy_reader_writer_round_trip_v1_v2_v3_endian_and_fortran() {
    let dir = tempdir().expect("tempdir");
    let data = vec![1.0_f32, -2.5, 3.25, 0.0, 42.5, -0.125];
    let path = dir.path().join("emb.npy");
    write_npy_f32_2d(&path, 2, 3, &data).expect("write npy v1");

    let loaded = read_npy_f32_2d(&path).expect("read npy v1");
    assert_eq!(loaded.rows, 2);
    assert_eq!(loaded.cols, 3);
    assert_eq!(loaded.data, data);

    // Manually build v2.0 big-endian >f4 and v3.0 Fortran-order <f4 buffers
    for (major, descr, fortran, payload_vals) in [
        (2u8, ">f4", false, vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0]),
        // Column-major for [[1, 2, 3], [4, 5, 6]] is [1, 4, 2, 5, 3, 6]
        (3u8, "<f4", true, vec![1.0_f32, 4.0, 2.0, 5.0, 3.0, 6.0]),
    ] {
        let header = format!(
            "{{'descr': '{descr}', 'fortran_order': {}, 'shape': (2, 3), }}\n",
            if fortran { "True" } else { "False" }
        );
        let mut buf = Vec::new();
        buf.extend_from_slice(b"\x93NUMPY");
        buf.extend_from_slice(&[major, 0]);
        buf.extend_from_slice(&(header.len() as u32).to_le_bytes());
        buf.extend_from_slice(header.as_bytes());
        for v in payload_vals {
            if descr == ">f4" {
                buf.extend_from_slice(&v.to_be_bytes());
            } else {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        let parsed = parse_npy_f32_2d(&buf).expect("parse v2/v3 npy");
        assert_eq!(parsed.rows, 2);
        assert_eq!(parsed.cols, 3);
        assert_eq!(parsed.data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    // Reject bad magic, unsupported dtype, and 1D shape
    assert!(matches!(
        parse_npy_f32_2d(b"NOT_NPY_HEADER"),
        Err(VocabError::InvalidNpy(_))
    ));
    let mut bad_dtype = encode_npy_f32_2d(1, 2, &[1.0, 2.0]).expect("encode");
    let hdr_bytes = String::from_utf8_lossy(&bad_dtype[10..64]).replace("<f4", "<f8");
    bad_dtype[10..10 + hdr_bytes.len()].copy_from_slice(hdr_bytes.as_bytes());
    assert!(matches!(
        parse_npy_f32_2d(&bad_dtype),
        Err(VocabError::UnsupportedNpyDtype(_))
    ));
}

#[test]
fn class_names_loader_supports_flat_and_nested_mmdet_json() {
    let dir = tempdir().expect("tempdir");
    let flat_path = dir.path().join("flat.json");
    fs::write(&flat_path, r#"["person", "bicycle", "car"]"#).expect("write flat");
    assert_eq!(
        load_class_names(&flat_path).expect("load flat"),
        vec!["person", "bicycle", "car"]
    );

    let nested_path = dir.path().join("nested.json");
    fs::write(&nested_path, r#"[["person"], ["bicycle"], ["car"]]"#).expect("write nested");
    assert_eq!(
        load_class_names(&nested_path).expect("load nested"),
        vec!["person", "bicycle", "car"]
    );
}

#[test]
fn letterbox_and_box_rescale_round_trip_and_dtype_packing() {
    // Landscape 320x160 -> 640x640: ratio=2.0, resized=640x320, pad top/bottom=160px
    let img = RgbImage::from_pixel(320, 160, Rgb([255, 128, 0]));
    let lb = letterbox_rgb(&img, 640, 640).expect("letterbox succeeds");
    assert_eq!((lb.height, lb.width), (640, 640));
    assert!((lb.info.ratio - 2.0).abs() < 1e-6);
    assert!((lb.info.offset_x - 0.0).abs() < 1e-6);
    assert!((lb.info.offset_y - 160.0).abs() < 1e-6);

    // Top border pixel (0, 0) must be exact pad 114/255
    for &channel in &lb.data[..3] {
        assert!((channel - LETTERBOX_PAD_F32).abs() < 1e-6);
    }
    // Center pixel (320, 320) must be RGB [255, 128, 0] / 255.0
    let center_off = (320 * 640 + 320) * 3;
    assert!((lb.data[center_off] - 1.0).abs() < 1e-6);
    assert!((lb.data[center_off + 1] - (128.0 / 255.0)).abs() < 1e-6);
    assert!((lb.data[center_off + 2] - 0.0).abs() < 1e-6);

    // Box round-trip: original [10, 20, 110, 120] -> letterbox [20, 200, 220, 400] -> original
    let orig_box = [10.0_f32, 20.0, 110.0, 120.0];
    let lb_box = [
        orig_box[0] * lb.info.ratio + lb.info.offset_x,
        orig_box[1] * lb.info.ratio + lb.info.offset_y,
        orig_box[2] * lb.info.ratio + lb.info.offset_x,
        orig_box[3] * lb.info.ratio + lb.info.offset_y,
    ];
    let recovered = rescale_bbox(lb_box, &lb.info);
    for (a, b) in orig_box.iter().zip(recovered.iter()) {
        assert!((a - b).abs() < 1e-5, "{a} vs {b}");
    }

    // Out-of-bounds box clamps cleanly to [0, orig_w] x [0, orig_h]
    let clamped = rescale_bbox([-50.0, -50.0, 900.0, 900.0], &lb.info);
    assert_eq!(clamped, [0.0, 0.0, 320.0, 160.0]);

    // NHWC packing round-trip for f32, f16, bf16
    let small = RgbImage::from_pixel(4, 4, Rgb([64, 128, 192]));
    let small_lb = letterbox_rgb(&small, 4, 4).expect("4x4 letterbox");
    for dtype in [Dtype::Float32, Dtype::Float16, Dtype::BFloat16] {
        let packed = small_lb.pack_nhwc_bytes(dtype).expect("pack bytes");
        assert_eq!(packed.len(), 4 * 4 * 3 * dtype.byte_size());
        let decoded = dtype_bytes_to_f32(&packed, dtype).expect("decode bytes");
        for (a, b) in small_lb.data.iter().zip(decoded.iter()) {
            assert!((a - b).abs() < 1e-2, "dtype {dtype}: {a} vs {b}");
        }
    }

    // Reject non-float dtype in float packing helper
    assert!(matches!(
        f32_to_dtype_bytes(&[1.0], Dtype::Int32),
        Err(PreprocessError::UnsupportedFloatDtype(Dtype::Int32))
    ));
}

#[test]
fn filter_scores_and_class_aware_batched_nms_match_hand_computed_cases() {
    // 3 boxes, 2 classes:
    // box 0: [0, 0, 10, 10], scores = [0.9, 0.8] (multi-label: BOTH classes survive!)
    // box 1: [1, 0, 11, 10], scores = [0.7, 0.2] (IoU with box 0 = 90/110 = 0.818 > 0.7)
    // box 2: [5, 0, 15, 10], scores = [0.6, 0.85] (IoU with box 0 = 50/150 = 0.333 <= 0.7)
    let bboxes = [
        [0.0_f32, 0.0, 10.0, 10.0],
        [1.0, 0.0, 11.0, 10.0],
        [5.0, 0.0, 15.0, 10.0],
    ];
    let scores = [0.9_f32, 0.8, 0.7, 0.2, 0.6, 0.85];

    let iou_01 = bbox_iou(bboxes[0], bboxes[1]);
    assert!((iou_01 - (90.0 / 110.0)).abs() < 1e-6);
    let iou_02 = bbox_iou(bboxes[0], bboxes[2]);
    assert!((iou_02 - (50.0 / 150.0)).abs() < 1e-6);

    let cands = filter_scores_and_topk(&scores, 3, 2, 0.5, 10).expect("filter succeeds");
    // Expected descending: (b0,c0,0.9), (b2,c1,0.85), (b0,c1,0.8), (b1,c0,0.7), (b2,c0,0.6)
    let summary: Vec<(usize, usize)> = cands.iter().map(|c| (c.box_index, c.label)).collect();
    assert_eq!(summary, vec![(0, 0), (2, 1), (0, 1), (1, 0), (2, 0)]);

    // Class-aware NMS at iou_thr=0.7:
    // - (b0, c0, 0.9) kept
    // - (b2, c1, 0.85) kept (class 1)
    // - (b0, c1, 0.8) kept (class 1, IoU with b2 is 0.333 <= 0.7)
    // - (b1, c0, 0.7) SUPPRESSED by (b0, c0) because IoU=0.818 > 0.7
    // - (b2, c0, 0.6) kept (IoU with b0 is 0.333 <= 0.7)
    let lb_identity = wedetect_pjrt::preprocess::LetterboxInfo {
        orig_width: 100,
        orig_height: 100,
        target_width: 100,
        target_height: 100,
        ratio: 1.0,
        offset_x: 0.0,
        offset_y: 0.0,
    };
    let names = vec!["cat".to_owned(), "dog".to_owned()];
    let dets = postprocess_detections(
        &scores,
        &bboxes,
        2,
        2,
        &lb_identity,
        DetectPostprocessConfig {
            score_thr: 0.5,
            iou_thr: 0.7,
            pre_nms_topk: 10,
            post_nms_topk: 10,
        },
        Some(&names),
    )
    .expect("postprocess succeeds");

    assert_eq!(dets.len(), 4);
    assert_eq!(dets[0].class_id, 0);
    assert_eq!(dets[0].label.as_deref(), Some("cat"));
    assert_eq!(dets[0].bbox, bboxes[0]);
    assert_eq!(dets[1].class_id, 1);
    assert_eq!(dets[1].label.as_deref(), Some("dog"));
    assert_eq!(dets[1].bbox, bboxes[2]);
    assert_eq!(dets[2].class_id, 1);
    assert_eq!(dets[2].bbox, bboxes[0]);
    assert_eq!(dets[3].class_id, 0);
    assert_eq!(dets[3].bbox, bboxes[2]);

    // Boundary check: exact iou == iou_thr is NOT suppressed (strict `>` matching torchvision)
    let exact_kept = batched_nms(
        &[[0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 15.0, 10.0]],
        &[0.9, 0.8],
        &[0, 0],
        50.0 / 150.0,
        10,
    )
    .expect("exact threshold nms");
    assert_eq!(exact_kept, vec![0, 1]);
}

#[test]
fn class_agnostic_proposal_nms_matches_hand_computed_case() {
    // 4 anchors x 3 prompts
    // anchor 0: max=0.90, box [0, 0, 10, 10] -> kept #1
    // anchor 1: max=0.85, box [1, 0, 11, 10] -> suppressed by anchor 0 (IoU=0.818 > 0.7)
    // anchor 2: max=0.05, box [50, 50, 60, 60] -> below score_thr=0.1
    // anchor 3: max=0.40, box [20, 20, 30, 30] -> kept #2
    let scores = [
        0.10_f32, 0.90, 0.20, // anchor 0
        0.85, 0.10, 0.05, // anchor 1
        0.01, 0.05, 0.02, // anchor 2
        0.40, 0.30, 0.20, // anchor 3
    ];
    let bboxes = [
        [0.0_f32, 0.0, 10.0, 10.0],
        [1.0, 0.0, 11.0, 10.0],
        [50.0, 50.0, 60.0, 60.0],
        [20.0, 20.0, 30.0, 30.0],
    ];

    let props = proposal_nms(&scores, 4, 3, &bboxes, 0.1, 0.7, 10).expect("proposal_nms");
    assert_eq!(props.len(), 2);
    assert_eq!(props[0].prior_index, 0);
    assert!((props[0].score - 0.90).abs() < 1e-6);
    assert_eq!(props[1].prior_index, 3);
    assert!((props[1].score - 0.40).abs() < 1e-6);

    // keep_top_k=1 truncates to top proposal only
    let top1 = proposal_nms(&scores, 4, 3, &bboxes, 0.1, 0.7, 1).expect("proposal_nms top1");
    assert_eq!(top1.len(), 1);
    assert_eq!(top1[0].prior_index, 0);
}

#[test]
fn wedetect_anything_per_level_vocab_matching_is_numerically_exact() {
    // 3 FPN levels with grid_sizes = [2, 2, 1] (5 total priors), embed_dim = 3
    let level_params =
        LevelScaleBias::new(vec![2, 2, 1], vec![0.5, 1.0, 2.0], vec![-1.0, -0.5, 0.0])
            .expect("valid level params");

    assert_eq!(level_params.lookup(0).expect("lvl0"), (0.5, -1.0));
    assert_eq!(level_params.lookup(1).expect("lvl0"), (0.5, -1.0));
    assert_eq!(level_params.lookup(2).expect("lvl1"), (1.0, -0.5));
    assert_eq!(level_params.lookup(4).expect("lvl2"), (2.0, 0.0));
    assert!(level_params.lookup(5).is_err());

    // 5 proposal embeddings [5, 3]
    let all_embeds = vec![
        1.0_f32, 0.0, 0.0, // prior 0 (level 0: scale=0.5, bias=-1.0)
        0.0, 1.0, 0.0, // prior 1
        0.0, 2.0, 0.0, // prior 2 (level 1: scale=1.0, bias=-0.5)
        0.0, 0.0, 1.0, // prior 3
        0.0, 0.0, 1.5, // prior 4 (level 2: scale=2.0, bias=0.0)
    ];

    // 3 unit-norm vocabulary embeddings [3, 3]
    let vocab = NpyArray2D::new(
        3,
        3,
        vec![
            1.0, 0.0, 0.0, // class 0: "apple"
            0.0, 1.0, 0.0, // class 1: "banana"
            0.0, 0.0, 1.0, // class 2: "cherry"
        ],
    )
    .expect("valid vocab");
    let vocab_names = vec!["apple".to_owned(), "banana".to_owned(), "cherry".to_owned()];

    let proposals = vec![
        // prior 0: max dot = 1.0 (cls 0) -> logit = 1.0*0.5 - 1.0 = -0.5 -> sigmoid(-0.5) ≈ 0.3775 < 0.4 (filtered!)
        Proposal {
            bbox: [0.0, 0.0, 10.0, 10.0],
            score: 0.9,
            prior_index: 0,
        },
        // prior 2: max dot = 2.0 (cls 1) -> logit = 2.0*1.0 - 0.5 = 1.5 -> sigmoid(1.5) ≈ 0.8176 >= 0.4 (kept!)
        Proposal {
            bbox: [20.0, 40.0, 60.0, 80.0],
            score: 0.8,
            prior_index: 2,
        },
        // prior 4: max dot = 1.5 (cls 2) -> logit = 1.5*2.0 + 0.0 = 3.0 -> sigmoid(3.0) ≈ 0.9526 >= 0.4 (kept!)
        Proposal {
            bbox: [10.0, 10.0, 30.0, 30.0],
            score: 0.7,
            prior_index: 4,
        },
    ];

    let lb_info = wedetect_pjrt::preprocess::LetterboxInfo {
        orig_width: 50,
        orig_height: 50,
        target_width: 100,
        target_height: 100,
        ratio: 2.0,
        offset_x: 0.0,
        offset_y: 0.0,
    };

    let dets = match_proposals_to_vocab(
        &proposals,
        &all_embeds,
        3,
        &level_params,
        &vocab,
        Some(&vocab_names),
        &lb_info,
        0.4,
    )
    .expect("vocab matching succeeds");

    assert_eq!(dets.len(), 2);

    assert_eq!(dets[0].class_id, 1);
    assert_eq!(dets[0].label.as_deref(), Some("banana"));
    assert!((dets[0].score - sigmoid(1.5)).abs() < 1e-6);
    assert_eq!(dets[0].bbox, [10.0, 20.0, 30.0, 40.0]);

    assert_eq!(dets[1].class_id, 2);
    assert_eq!(dets[1].label.as_deref(), Some("cherry"));
    assert!((dets[1].score - sigmoid(3.0)).abs() < 1e-6);
    assert_eq!(dets[1].bbox, [5.0, 5.0, 15.0, 15.0]);
}

#[test]
fn visualization_draws_boxes_and_saves_png_safely() {
    let dir = tempdir().expect("tempdir");
    let out_path = dir.path().join("nested/annotated.png");
    let mut img = RgbImage::from_pixel(64, 64, Rgb([0, 0, 0]));
    let dets = vec![
        wedetect_pjrt::postprocess::Detection {
            bbox: [8.0, 12.0, 40.0, 48.0],
            score: 0.91,
            class_id: 0,
            label: Some("person".to_owned()),
        },
        wedetect_pjrt::postprocess::Detection {
            bbox: [30.0, 20.0, 70.0, 70.0], // extends past edge -> clamped
            score: 0.77,
            class_id: 1,
            label: Some("汽车".to_owned()), // non-ASCII -> falls back cleanly to #1 0.77
        },
    ];

    draw_detections(&mut img, &dets, 2);
    save_rgb_image(&img, &out_path).expect("save png");

    let reloaded = load_rgb_image(&out_path).expect("reload png");
    assert_eq!((reloaded.width(), reloaded.height()), (64, 64));
    assert!(reloaded.as_raw().iter().any(|&v| v > 0));
}

#[test]
fn ffi_abi_invariants_match_openxla_c_api_layout() {
    let snap = abi_snapshot();
    assert_eq!(snap.pjrt_api_align, std::mem::align_of::<usize>());
    assert_eq!(snap.client_compile_offset, 200);
    assert_eq!(snap.executable_destroy_offset, 360);
    assert_eq!(snap.executable_num_outputs_offset, 392);
    assert_eq!(snap.loaded_executable_get_executable_offset, 448);
    assert_eq!(snap.loaded_executable_execute_offset, 480);
    assert_eq!(snap.deserialize_and_load_offset, 488);
    assert_eq!(snap.buffer_to_host_offset, 600);
    assert!(snap.pjrt_api_size >= 608);
    assert_eq!(snap.program_struct_size, 48);
    assert_eq!(snap.client_compile_args_struct_size, 56);
    assert_eq!(snap.executable_num_outputs_args_struct_size, 32);
    assert_eq!(snap.loaded_executable_get_executable_args_struct_size, 32);
    assert_eq!(snap.execute_options_struct_size, 112);
    assert_eq!(snap.execute_args_struct_size, 80);
}

#[test]
fn optional_live_pjrt_plugin_execution_smoke_test() {
    let (Ok(plugin_path), Ok(bundle_dir)) = (
        env::var("WEDETECT_PJRT_PLUGIN"),
        env::var("WEDETECT_PJRT_BUNDLE"),
    ) else {
        // Skipped when live PJRT plugin/bundle env vars are not configured.
        return;
    };

    let bundle = PjrtBundle::load(&bundle_dir).expect("load live bundle");
    let plugin = PjrtPlugin::load(&plugin_path).expect("load live PJRT plugin");
    let client = plugin
        .create_client(&ClientOptions::for_platform(&bundle.metadata.platform))
        .expect("create live PJRT client");
    let executable = bundle
        .load_executable(&client)
        .expect("deserialize or compile live executable");

    let mut dev_inputs = Vec::with_capacity(bundle.metadata.inputs.len());
    for spec in &bundle.metadata.inputs {
        let zeros = vec![0u8; spec.byte_size().expect("valid byte_size")];
        dev_inputs.push(
            client
                .buffer_from_host_bytes(&zeros, spec.dtype.to_buffer_type(), &spec.dims_i64())
                .expect("transfer dummy input"),
        );
    }
    let refs: Vec<&PjrtBuffer> = dev_inputs.iter().collect();
    let outputs = executable
        .execute(&refs, Some(bundle.metadata.outputs.len()))
        .expect("execute live PJRT bundle");
    assert_eq!(outputs.len(), bundle.metadata.outputs.len());
    for (out_buf, spec) in outputs.iter().zip(&bundle.metadata.outputs) {
        let host = out_buf.to_host_bytes().expect("read output to host");
        assert_eq!(host.len(), spec.byte_size().expect("valid byte_size"));
    }
}

#[test]
fn cli_inspect_prints_bundle_diagnostics_without_pjrt_plugin() {
    let dir = tempdir().expect("tempdir");
    let meta = sample_reparam_metadata();
    fs::write(
        dir.path().join("metadata.json"),
        serde_json::to_string_pretty(&meta).expect("serialize metadata"),
    )
    .expect("write metadata");
    fs::write(dir.path().join("executable.pjrt"), b"ML\xefRdummy-vhlo").expect("write exe");

    let exe = env!("CARGO_BIN_EXE_wedetect-pjrt");
    let out = std::process::Command::new(exe)
        .args(["inspect", "--bundle"])
        .arg(dir.path())
        .output()
        .expect("run wedetect-pjrt inspect");
    assert!(
        out.status.success(),
        "inspect failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("wedetect_pjrt_v1"));
    assert!(stdout.contains("wedetect_reparam"));
    assert!(stdout.contains("StableHLO/VHLO MLIR bytecode"));
    assert!(stdout.contains("640x640"));

    let out_json = std::process::Command::new(exe)
        .args(["inspect", "--json", "--bundle"])
        .arg(dir.path())
        .output()
        .expect("run wedetect-pjrt inspect --json");
    assert!(out_json.status.success());
    let parsed: BundleMetadata =
        serde_json::from_slice(&out_json.stdout).expect("valid inspect JSON");
    assert_eq!(parsed, meta);
}
