//! CLI binary for Python-free `WeDetect`, WeDetect-Uni, and WeDetect-Anything inference on XLA PJRT.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use clap::{Args, Parser, Subcommand};
use serde::Serialize;
use thiserror::Error;

use wedetect_pjrt::bundle::{BundleError, BundleMode, PjrtBundle, TensorSpec, classify_executable};
use wedetect_pjrt::pjrt::{
    ClientOptions, PjrtBuffer, PjrtClient, PjrtError, PjrtExecutable, PjrtPlugin,
    discover_plugin_path,
};
use wedetect_pjrt::postprocess::{
    DetectPostprocessConfig, Detection, PostprocessError, Proposal, flat_f32_to_bboxes,
    postprocess_detections, proposal_nms, rescale_bbox,
};
use wedetect_pjrt::preprocess::{
    PreprocessError, dtype_bytes_to_f32, f32_to_dtype_bytes, letterbox_rgb, load_rgb_image,
};
use wedetect_pjrt::visualize::{VisualizeError, draw_detections, draw_proposals, save_rgb_image};
use wedetect_pjrt::vocab::{
    LevelScaleBias, VocabError, load_class_names, match_proposals_to_vocab, read_npy_f32_2d,
    write_npy_f32_2d,
};

#[derive(Debug, Parser)]
#[command(
    name = "wedetect-pjrt",
    version,
    about = "Python-free native Rust inference runtime for WeDetect XLA PJRT bundles"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Args)]
struct RuntimeArgs {
    /// Directory containing `metadata.json` and the serialized PJRT executable (or VHLO bytecode).
    #[arg(long)]
    bundle: PathBuf,

    /// Path to the PJRT plugin shared library (CPU, CUDA, or TPU).
    #[arg(long, env = "WEDETECT_PJRT_PLUGIN")]
    plugin: Option<PathBuf>,

    /// Optional GPU allocator strategy (`default`, `bfc`, `cuda_async`, or `platform`).
    #[arg(long)]
    allocator: Option<String>,

    /// Optional GPU VRAM preallocation toggle.
    #[arg(long)]
    preallocate: Option<bool>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run `WeDetect` closed-vocabulary (`wedetect_reparam`) or open-vocabulary (`wedetect_ov`) detection.
    Detect {
        #[command(flatten)]
        runtime: RuntimeArgs,

        /// Input PNG/JPEG image path.
        #[arg(short, long)]
        image: PathBuf,

        /// Precomputed `[K, 768]` float32 text embeddings `.npy` (required for `wedetect_ov`).
        #[arg(long)]
        text_embeddings: Option<PathBuf>,

        /// Optional JSON file of class names (`["person", ...]` or `[["person"], ...]`).
        #[arg(long)]
        class_names: Option<PathBuf>,

        /// Confidence score threshold before NMS.
        #[arg(long, default_value_t = 0.25)]
        score_thr: f32,

        /// Class-aware NMS `IoU` threshold.
        #[arg(long, default_value_t = 0.7)]
        iou_thr: f32,

        /// Maximum candidate count kept before NMS.
        #[arg(long, default_value_t = 30_000)]
        pre_nms_topk: usize,

        /// Maximum detections kept after NMS.
        #[arg(long, default_value_t = 300)]
        max_dets: usize,

        /// Optional path to write detections JSON (prints to stdout if neither `--json` nor `--output` is set).
        #[arg(long)]
        json: Option<PathBuf>,

        /// Optional path to save an annotated PNG/JPEG visualization.
        #[arg(short, long)]
        output: Option<PathBuf>,
    },

    /// Run WeDetect-Uni (`wedetect_uni`) class-agnostic proposal generation.
    Propose {
        #[command(flatten)]
        runtime: RuntimeArgs,

        /// Input PNG/JPEG image path.
        #[arg(short, long)]
        image: PathBuf,

        /// Objectness score threshold before class-agnostic NMS.
        #[arg(long, default_value_t = 0.1)]
        score_thr: f32,

        /// Class-agnostic NMS `IoU` threshold.
        #[arg(long, default_value_t = 0.7)]
        iou_thr: f32,

        /// Maximum proposals kept after NMS.
        #[arg(long, default_value_t = 100)]
        keep_top_k: usize,

        /// Optional path to write proposals JSON (prints to stdout if neither `--json` nor `--output` is set).
        #[arg(long)]
        json: Option<PathBuf>,

        /// Optional `.npy` path to save kept `[M, 768]` float32 proposal embeddings.
        #[arg(long)]
        embeddings_output: Option<PathBuf>,

        /// Optional path to save an annotated PNG/JPEG visualization.
        #[arg(short, long)]
        output: Option<PathBuf>,
    },

    /// Run WeDetect-Anything (`wedetect_uni` proposals matched against an open-world vocabulary).
    Anything {
        #[command(flatten)]
        runtime: RuntimeArgs,

        /// Input PNG/JPEG image path.
        #[arg(short, long)]
        image: PathBuf,

        /// Precomputed `[K, 768]` L2-normalized vocabulary text embeddings `.npy` (e.g. `prompt_free.npy`).
        #[arg(long)]
        vocab_embeddings: PathBuf,

        /// Optional JSON file of vocabulary class names matching `vocab_embeddings` rows.
        #[arg(long)]
        vocab_names: Option<PathBuf>,

        /// Objectness score threshold before class-agnostic proposal NMS.
        #[arg(long, default_value_t = 0.1)]
        score_thr: f32,

        /// Class-agnostic proposal NMS `IoU` threshold.
        #[arg(long, default_value_t = 0.7)]
        iou_thr: f32,

        /// Maximum proposals kept before vocabulary matching.
        #[arg(long, default_value_t = 100)]
        keep_top_k: usize,

        /// Minimum vocabulary matching sigmoid probability to retain a labeled detection.
        #[arg(long, default_value_t = 0.4)]
        match_thr: f32,

        /// Optional path to write detections JSON (prints to stdout if neither `--json` nor `--output` is set).
        #[arg(long)]
        json: Option<PathBuf>,

        /// Optional path to save an annotated PNG/JPEG visualization.
        #[arg(short, long)]
        output: Option<PathBuf>,
    },

    /// Benchmark warmup + timed PJRT executable iterations (mean/median/p95 latency and FPS).
    Benchmark {
        #[command(flatten)]
        runtime: RuntimeArgs,

        /// Number of unmeasured warmup iterations.
        #[arg(long, default_value_t = 3)]
        warmup: usize,

        /// Number of timed benchmark iterations.
        #[arg(long, default_value_t = 20)]
        iterations: usize,
    },

    /// Inspect `metadata.json` and bundle diagnostics without requiring a PJRT plugin.
    Inspect {
        /// Directory containing `metadata.json` and executable payload.
        #[arg(long)]
        bundle: PathBuf,

        /// Output parsed `metadata.json` as pretty-printed JSON.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

#[derive(Debug, Error)]
enum AppError {
    #[error("{0}")]
    Usage(String),

    #[error("I/O error for `{path}`: {source}")]
    Io {
        path: String,
        source: std::io::Error,
    },

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error(transparent)]
    Bundle(#[from] BundleError),

    #[error(transparent)]
    Pjrt(#[from] PjrtError),

    #[error(transparent)]
    Preprocess(#[from] PreprocessError),

    #[error(transparent)]
    Postprocess(#[from] PostprocessError),

    #[error(transparent)]
    Vocab(#[from] VocabError),

    #[error(transparent)]
    Visualize(#[from] VisualizeError),
}

#[derive(Debug, Serialize)]
struct DetectionOutput {
    model_name: String,
    mode: String,
    image_size: [usize; 2],
    detections: Vec<Detection>,
}

#[derive(Debug, Serialize)]
struct ProposalOutput {
    model_name: String,
    mode: String,
    image_size: [usize; 2],
    proposals: Vec<Proposal>,
}

struct LoadedSession {
    bundle: PjrtBundle,
    plugin: PjrtPlugin,
    client: PjrtClient,
    executable: PjrtExecutable,
    plugin_ms: f64,
    client_ms: f64,
    load_ms: f64,
}

fn load_session(args: &RuntimeArgs) -> Result<LoadedSession, AppError> {
    let bundle = PjrtBundle::load(&args.bundle)?;
    let plugin_path = discover_plugin_path(args.plugin.as_deref(), Some(&bundle.metadata.platform))
        .ok_or_else(|| {
            AppError::Usage(format!(
                "PJRT plugin not found for platform `{}`; pass --plugin <path> or set WEDETECT_PJRT_PLUGIN",
                bundle.metadata.platform
            ))
        })?;

    let t0 = Instant::now();
    let plugin = PjrtPlugin::load(&plugin_path)?;
    let plugin_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut client_opts = ClientOptions::for_platform(&bundle.metadata.platform);
    if let Some(allocator) = &args.allocator {
        client_opts.allocator = Some(allocator.clone());
    }
    if let Some(preallocate) = args.preallocate {
        client_opts.preallocate = Some(preallocate);
    }

    let t1 = Instant::now();
    let client = plugin.create_client(&client_opts)?;
    let client_ms = t1.elapsed().as_secs_f64() * 1e3;

    let t2 = Instant::now();
    let executable = bundle.load_executable(&client)?;
    let load_ms = t2.elapsed().as_secs_f64() * 1e3;

    Ok(LoadedSession {
        bundle,
        plugin,
        client,
        executable,
        plugin_ms,
        client_ms,
        load_ms,
    })
}

fn write_json_output<T: Serialize>(
    value: &T,
    json_path: Option<&Path>,
    print_stdout_if_none: bool,
) -> Result<(), AppError> {
    let text = serde_json::to_string_pretty(value)?;
    if let Some(path) = json_path {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|source| AppError::Io {
                path: parent.display().to_string(),
                source,
            })?;
        }
        fs::write(path, format!("{text}\n")).map_err(|source| AppError::Io {
            path: path.display().to_string(),
            source,
        })?;
    } else if print_stdout_if_none {
        println!("{text}");
    }
    Ok(())
}

fn read_output_f32(buf: &PjrtBuffer, spec: &TensorSpec) -> Result<Vec<f32>, AppError> {
    let raw = buf.to_host_bytes()?;
    let expected = spec.byte_size()?;
    if raw.len() != expected {
        return Err(AppError::Usage(format!(
            "output `{}` byte size mismatch: metadata expects {expected} bytes, device produced {}",
            spec.name,
            raw.len()
        )));
    }
    Ok(dtype_bytes_to_f32(&raw, spec.dtype)?)
}

fn parse_3d_shape(spec: &TensorSpec) -> Result<(usize, usize, usize), AppError> {
    if spec.shape.len() != 3 {
        return Err(AppError::Usage(format!(
            "expected 3D tensor `[1, N, C]` for `{}`, got {:?}",
            spec.name, spec.shape
        )));
    }
    Ok((spec.shape[0], spec.shape[1], spec.shape[2]))
}

fn prepare_ov_text_buffer(
    client: &PjrtClient,
    txt_spec: &TensorSpec,
    text_embeddings_path: Option<&Path>,
) -> Result<(PjrtBuffer, usize), AppError> {
    let emb_path = text_embeddings_path.ok_or_else(|| {
        AppError::Usage("`wedetect_ov` bundle requires `--text-embeddings <path.npy>`".to_owned())
    })?;
    let arr = read_npy_f32_2d(emb_path)?;
    let (k_bundle, dim_bundle) = match txt_spec.shape.as_slice() {
        [1, k, d] | [k, d] => (*k, *d),
        other => {
            return Err(AppError::Usage(format!(
                "unsupported `text_embeddings` input shape {other:?} (expected [1, K, D] or [K, D])"
            )));
        }
    };
    if arr.cols != dim_bundle {
        return Err(AppError::Usage(format!(
            "text embeddings dim {} does not match bundle dim {dim_bundle}",
            arr.cols
        )));
    }
    if arr.rows == 0 || arr.rows > k_bundle {
        return Err(AppError::Usage(format!(
            "text embeddings row count {} must be in 1..={k_bundle}",
            arr.rows
        )));
    }
    let mut padded = vec![0.0_f32; k_bundle * dim_bundle];
    padded[..arr.data.len()].copy_from_slice(&arr.data);
    let txt_bytes = f32_to_dtype_bytes(&padded, txt_spec.dtype)?;
    let buf = client.buffer_from_host_bytes(
        &txt_bytes,
        txt_spec.dtype.to_buffer_type(),
        &txt_spec.dims_i64(),
    )?;
    Ok((buf, arr.rows))
}

#[allow(clippy::too_many_arguments)]
fn cmd_detect(
    runtime: &RuntimeArgs,
    image_path: &Path,
    text_embeddings_path: Option<&Path>,
    class_names_path: Option<&Path>,
    score_thr: f32,
    iou_thr: f32,
    pre_nms_topk: usize,
    max_dets: usize,
    json_path: Option<&Path>,
    output_path: Option<&Path>,
) -> Result<(), AppError> {
    let session = load_session(runtime)?;
    let meta = &session.bundle.metadata;
    if !matches!(
        meta.mode,
        BundleMode::WedetectReparam | BundleMode::WedetectOv
    ) {
        return Err(AppError::Usage(format!(
            "`detect` requires a `wedetect_reparam` or `wedetect_ov` bundle, got `{}`",
            meta.mode
        )));
    }

    let [target_h, target_w] = meta
        .input_size
        .ok_or_else(|| AppError::Usage("vision bundle metadata missing `input_size`".to_owned()))?;

    let mut orig_img = load_rgb_image(image_path)?;
    let lb = letterbox_rgb(&orig_img, target_h, target_w)?;
    let img_spec = &meta.inputs[0];
    let img_bytes = lb.pack_nhwc_bytes(img_spec.dtype)?;
    let img_buf = session.client.buffer_from_host_bytes(
        &img_bytes,
        img_spec.dtype.to_buffer_type(),
        &img_spec.dims_i64(),
    )?;

    let ov_text = if meta.mode == BundleMode::WedetectOv {
        Some(prepare_ov_text_buffer(
            &session.client,
            &meta.inputs[1],
            text_embeddings_path,
        )?)
    } else {
        None
    };

    let (input_refs, active_classes): (Vec<&PjrtBuffer>, Option<usize>) = match ov_text.as_ref() {
        Some((txt_buf, active)) => (vec![&img_buf, txt_buf], Some(*active)),
        None => (vec![&img_buf], None),
    };

    let t_infer = Instant::now();
    let outputs = session
        .executable
        .execute(&input_refs, Some(meta.outputs.len()))?;
    let infer_ms = t_infer.elapsed().as_secs_f64() * 1e3;

    let (scores_idx, scores_spec) = meta
        .find_output("scores", 0)
        .ok_or_else(|| AppError::Usage("bundle missing `scores` output".to_owned()))?;
    let (bboxes_idx, bboxes_spec) = meta
        .find_output("bboxes", 1)
        .ok_or_else(|| AppError::Usage("bundle missing `bboxes` output".to_owned()))?;

    let (_, num_boxes, num_classes) = parse_3d_shape(scores_spec)?;
    let (_, bbox_n, bbox_d) = parse_3d_shape(bboxes_spec)?;
    if bbox_n != num_boxes || bbox_d != 4 {
        return Err(AppError::Usage(format!(
            "bboxes output shape {:?} incompatible with scores [1, {num_boxes}, {num_classes}]",
            bboxes_spec.shape
        )));
    }

    let scores_f32 = read_output_f32(&outputs[scores_idx], scores_spec)?;
    let bboxes_f32 = read_output_f32(&outputs[bboxes_idx], bboxes_spec)?;
    let bboxes = flat_f32_to_bboxes(&bboxes_f32, num_boxes)?;

    let class_names: Option<Vec<String>> = match class_names_path {
        Some(p) => Some(load_class_names(p)?),
        None => meta.class_names.clone(),
    };

    let detections = postprocess_detections(
        &scores_f32,
        &bboxes,
        num_classes,
        active_classes.unwrap_or(num_classes),
        &lb.info,
        DetectPostprocessConfig {
            score_thr,
            iou_thr,
            pre_nms_topk,
            post_nms_topk: max_dets,
        },
        class_names.as_deref(),
    )?;

    if let Some(out_img_path) = output_path {
        draw_detections(&mut orig_img, &detections, 2);
        save_rgb_image(&orig_img, out_img_path)?;
    }

    eprintln!(
        "WeDetect ({}, {}): {} detections in {infer_ms:.2} ms (startup: plugin {:.1} ms, client {:.1} ms, load {:.1} ms)",
        meta.model_name,
        meta.mode,
        detections.len(),
        session.plugin_ms,
        session.client_ms,
        session.load_ms
    );

    let payload = DetectionOutput {
        model_name: meta.model_name.clone(),
        mode: meta.mode.to_string(),
        image_size: [lb.info.orig_height, lb.info.orig_width],
        detections,
    };
    write_json_output(&payload, json_path, output_path.is_none())
}

struct UniForwardOutput {
    orig_img: image::RgbImage,
    lb_info: wedetect_pjrt::preprocess::LetterboxInfo,
    proposals: Vec<Proposal>,
    all_embeds: Vec<f32>,
    embed_dim: usize,
    infer_ms: f64,
}

fn run_uni_forward(
    session: &LoadedSession,
    image_path: &Path,
    score_thr: f32,
    iou_thr: f32,
    keep_top_k: usize,
) -> Result<UniForwardOutput, AppError> {
    let meta = &session.bundle.metadata;
    if meta.mode != BundleMode::WedetectUni {
        return Err(AppError::Usage(format!(
            "command requires a `wedetect_uni` bundle, got `{}`",
            meta.mode
        )));
    }
    let [target_h, target_w] = meta
        .input_size
        .ok_or_else(|| AppError::Usage("vision bundle metadata missing `input_size`".to_owned()))?;

    let orig_img = load_rgb_image(image_path)?;
    let lb = letterbox_rgb(&orig_img, target_h, target_w)?;
    let img_spec = &meta.inputs[0];
    let img_bytes = lb.pack_nhwc_bytes(img_spec.dtype)?;
    let img_buf = session.client.buffer_from_host_bytes(
        &img_bytes,
        img_spec.dtype.to_buffer_type(),
        &img_spec.dims_i64(),
    )?;

    let t_infer = Instant::now();
    let outputs = session
        .executable
        .execute(&[&img_buf], Some(meta.outputs.len()))?;
    let infer_ms = t_infer.elapsed().as_secs_f64() * 1e3;

    let (scores_idx, scores_spec) = meta
        .find_output("scores", 0)
        .ok_or_else(|| AppError::Usage("bundle missing `scores` output".to_owned()))?;
    let (bboxes_idx, bboxes_spec) = meta
        .find_output("bboxes", 1)
        .ok_or_else(|| AppError::Usage("bundle missing `bboxes` output".to_owned()))?;
    let (embeds_idx, embeds_spec) = meta
        .find_output("embeds", 2)
        .ok_or_else(|| AppError::Usage("bundle missing `embeds` output".to_owned()))?;

    let (_, num_boxes, num_prompts) = parse_3d_shape(scores_spec)?;
    let (_, bbox_n, bbox_d) = parse_3d_shape(bboxes_spec)?;
    let (_, emb_n, embed_dim) = parse_3d_shape(embeds_spec)?;
    if bbox_n != num_boxes || bbox_d != 4 || emb_n != num_boxes {
        return Err(AppError::Usage(format!(
            "inconsistent wedetect_uni output shapes: scores={:?}, bboxes={:?}, embeds={:?}",
            scores_spec.shape, bboxes_spec.shape, embeds_spec.shape
        )));
    }

    let scores_f32 = read_output_f32(&outputs[scores_idx], scores_spec)?;
    let bboxes_f32 = read_output_f32(&outputs[bboxes_idx], bboxes_spec)?;
    let all_embeds = read_output_f32(&outputs[embeds_idx], embeds_spec)?;
    let bboxes = flat_f32_to_bboxes(&bboxes_f32, num_boxes)?;

    let proposals = proposal_nms(
        &scores_f32,
        num_boxes,
        num_prompts,
        &bboxes,
        score_thr,
        iou_thr,
        keep_top_k,
    )?;

    Ok(UniForwardOutput {
        orig_img,
        lb_info: lb.info,
        proposals,
        all_embeds,
        embed_dim,
        infer_ms,
    })
}

#[allow(clippy::too_many_arguments)]
fn cmd_propose(
    runtime: &RuntimeArgs,
    image_path: &Path,
    score_thr: f32,
    iou_thr: f32,
    keep_top_k: usize,
    json_path: Option<&Path>,
    embeddings_output: Option<&Path>,
    output_path: Option<&Path>,
) -> Result<(), AppError> {
    let session = load_session(runtime)?;
    let meta = &session.bundle.metadata;
    let mut uni = run_uni_forward(&session, image_path, score_thr, iou_thr, keep_top_k)?;

    if let Some(emb_out_path) = embeddings_output {
        let mut kept_embeds = Vec::with_capacity(uni.proposals.len() * uni.embed_dim);
        for p in &uni.proposals {
            let start = p.prior_index * uni.embed_dim;
            kept_embeds.extend_from_slice(&uni.all_embeds[start..start + uni.embed_dim]);
        }
        write_npy_f32_2d(
            emb_out_path,
            uni.proposals.len(),
            uni.embed_dim,
            &kept_embeds,
        )?;
    }

    let rescaled: Vec<Proposal> = uni
        .proposals
        .iter()
        .map(|p| Proposal {
            bbox: rescale_bbox(p.bbox, &uni.lb_info),
            score: p.score,
            prior_index: p.prior_index,
        })
        .collect();

    if let Some(out_img_path) = output_path {
        draw_proposals(&mut uni.orig_img, &rescaled, 2);
        save_rgb_image(&uni.orig_img, out_img_path)?;
    }

    eprintln!(
        "WeDetect-Uni ({}): {} proposals in {:.2} ms",
        meta.model_name,
        rescaled.len(),
        uni.infer_ms
    );

    let payload = ProposalOutput {
        model_name: meta.model_name.clone(),
        mode: meta.mode.to_string(),
        image_size: [uni.lb_info.orig_height, uni.lb_info.orig_width],
        proposals: rescaled,
    };
    write_json_output(&payload, json_path, output_path.is_none())
}

#[allow(clippy::too_many_arguments)]
fn cmd_anything(
    runtime: &RuntimeArgs,
    image_path: &Path,
    vocab_embeddings_path: &Path,
    vocab_names_path: Option<&Path>,
    score_thr: f32,
    iou_thr: f32,
    keep_top_k: usize,
    match_thr: f32,
    json_path: Option<&Path>,
    output_path: Option<&Path>,
) -> Result<(), AppError> {
    let session = load_session(runtime)?;
    let meta = &session.bundle.metadata;
    let level_params = LevelScaleBias::from_metadata(meta)?;
    let vocab_embeddings = read_npy_f32_2d(vocab_embeddings_path)?;
    let vocab_names = match vocab_names_path {
        Some(p) => Some(load_class_names(p)?),
        None => meta.class_names.clone(),
    };

    let mut uni = run_uni_forward(&session, image_path, score_thr, iou_thr, keep_top_k)?;
    let t_match = Instant::now();
    let detections = match_proposals_to_vocab(
        &uni.proposals,
        &uni.all_embeds,
        uni.embed_dim,
        &level_params,
        &vocab_embeddings,
        vocab_names.as_deref(),
        &uni.lb_info,
        match_thr,
    )?;
    let match_ms = t_match.elapsed().as_secs_f64() * 1e3;

    if let Some(out_img_path) = output_path {
        draw_detections(&mut uni.orig_img, &detections, 2);
        save_rgb_image(&uni.orig_img, out_img_path)?;
    }

    eprintln!(
        "WeDetect-Anything ({}): {} proposals -> {} matched (vocab={}) in {:.2} ms infer + {match_ms:.2} ms match",
        meta.model_name,
        uni.proposals.len(),
        detections.len(),
        vocab_embeddings.rows,
        uni.infer_ms
    );

    let payload = DetectionOutput {
        model_name: meta.model_name.clone(),
        mode: meta.mode.to_string(),
        image_size: [uni.lb_info.orig_height, uni.lb_info.orig_width],
        detections,
    };
    write_json_output(&payload, json_path, output_path.is_none())
}

fn print_benchmark_summary(session: &LoadedSession, warmup: usize, latencies: &mut [Duration]) {
    let iterations = latencies.len();
    latencies.sort_unstable();
    let total: Duration = latencies.iter().copied().sum();
    let mean_s = total.as_secs_f64() / (iterations as f64);
    let median_s = if iterations % 2 == 1 {
        latencies[iterations / 2].as_secs_f64()
    } else {
        f64::midpoint(
            latencies[iterations / 2 - 1].as_secs_f64(),
            latencies[iterations / 2].as_secs_f64(),
        )
    };
    let p95_idx = ((iterations as f64 * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(iterations - 1);
    let p95_s = latencies[p95_idx].as_secs_f64();
    let min_s = latencies[0].as_secs_f64();
    let max_s = latencies[iterations - 1].as_secs_f64();

    let meta = &session.bundle.metadata;
    let device_desc = session
        .client
        .default_device_description()
        .unwrap_or_else(|_| "<unknown>".to_owned());

    println!(
        "Model: {} (mode={}, platform={}, kind={}, bundle={:.2} MiB)",
        meta.model_name,
        meta.mode,
        meta.platform,
        session.bundle.executable_kind(),
        session.bundle.executable_bytes.len() as f64 / (1024.0 * 1024.0),
    );
    println!(
        "PJRT: v{} (struct_size={}), device={device_desc}",
        session.plugin.api_version(),
        session.plugin.reported_struct_size()
    );
    println!(
        "Startup: plugin {:.2} ms | client {:.2} ms | executable load {:.2} ms",
        session.plugin_ms, session.client_ms, session.load_ms
    );
    println!("Benchmark ({warmup} warmup + {iterations} timed iterations):");
    println!(
        "  mean latency   : {:.2} ms ({:.2} FPS)",
        mean_s * 1e3,
        1.0 / mean_s
    );
    println!(
        "  median latency : {:.2} ms ({:.2} FPS)",
        median_s * 1e3,
        1.0 / median_s
    );
    println!("  p95 latency    : {:.2} ms", p95_s * 1e3);
    println!(
        "  min / max      : {:.2} ms / {:.2} ms",
        min_s * 1e3,
        max_s * 1e3
    );
}

fn cmd_benchmark(runtime: &RuntimeArgs, warmup: usize, iterations: usize) -> Result<(), AppError> {
    if iterations == 0 {
        return Err(AppError::Usage("--iterations must be >= 1".to_owned()));
    }
    let session = load_session(runtime)?;
    let meta = &session.bundle.metadata;

    let dummy_inputs: Vec<Vec<u8>> = meta
        .inputs
        .iter()
        .map(|spec| Ok(vec![0u8; spec.byte_size()?]))
        .collect::<Result<_, BundleError>>()?;

    let mut out_host_bufs: Vec<Vec<u8>> = meta
        .outputs
        .iter()
        .map(|spec| Ok(vec![0u8; spec.byte_size()?]))
        .collect::<Result<_, BundleError>>()?;

    let run_once = |out_bufs: &mut [Vec<u8>]| -> Result<(), AppError> {
        let mut dev_inputs = Vec::with_capacity(meta.inputs.len());
        for (spec, bytes) in meta.inputs.iter().zip(&dummy_inputs) {
            dev_inputs.push(session.client.buffer_from_host_bytes(
                bytes,
                spec.dtype.to_buffer_type(),
                &spec.dims_i64(),
            )?);
        }
        let refs: Vec<&PjrtBuffer> = dev_inputs.iter().collect();
        let dev_outputs = session
            .executable
            .execute(&refs, Some(meta.outputs.len()))?;
        for (dev_out, host_out) in dev_outputs.iter().zip(out_bufs.iter_mut()) {
            dev_out.to_host_into(host_out)?;
        }
        Ok(())
    };

    for _ in 0..warmup {
        run_once(&mut out_host_bufs)?;
    }

    let mut latencies: Vec<Duration> = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let t0 = Instant::now();
        run_once(&mut out_host_bufs)?;
        latencies.push(t0.elapsed());
    }

    print_benchmark_summary(&session, warmup, &mut latencies);
    Ok(())
}

fn cmd_inspect(bundle_dir: &Path, raw_json: bool) -> Result<(), AppError> {
    let meta = PjrtBundle::load_metadata(bundle_dir)?;
    if raw_json {
        println!("{}", serde_json::to_string_pretty(&meta)?);
        return Ok(());
    }

    let exe_path = bundle_dir.join(&meta.executable_file);
    let exe_status = match fs::read(&exe_path) {
        Ok(bytes) => {
            let kind = classify_executable(&meta.executable_file, &bytes);
            format!(
                "{:.2} MiB ({} bytes, {kind})",
                bytes.len() as f64 / (1024.0 * 1024.0),
                bytes.len()
            )
        }
        Err(err) => format!("MISSING ({err})"),
    };

    println!("WeDetect PJRT Bundle: {}", bundle_dir.display());
    println!("  format          : {}", meta.format);
    println!("  mode            : {}", meta.mode);
    println!("  model_name      : {}", meta.model_name);
    println!("  platform        : {}", meta.platform);
    if !meta.device_kind.is_empty() {
        println!("  device_kind     : {}", meta.device_kind);
    }
    if !meta.jax_version.is_empty() || !meta.jaxlib_version.is_empty() {
        println!(
            "  jax / jaxlib    : {} / {}",
            meta.jax_version, meta.jaxlib_version
        );
    }
    println!(
        "  executable_file : {} [{exe_status}]",
        meta.executable_file
    );
    println!(
        "  const_args      : {} (stripped IFRT header: {} bytes)",
        meta.const_args, meta.stripped_ifrt_header_bytes
    );
    if let Some([h, w]) = meta.input_size {
        println!("  input_size      : {h}x{w}");
    }

    println!("  inputs ({}):", meta.inputs.len());
    for spec in &meta.inputs {
        let bytes = spec.byte_size()?;
        println!(
            "    - {}: shape={:?}, dtype={} ({bytes} bytes)",
            spec.name, spec.shape, spec.dtype
        );
    }
    println!("  outputs ({}):", meta.outputs.len());
    for spec in &meta.outputs {
        let bytes = spec.byte_size()?;
        println!(
            "    - {}: shape={:?}, dtype={} ({bytes} bytes)",
            spec.name, spec.shape, spec.dtype
        );
    }
    if let Some(grids) = &meta.grid_sizes {
        println!("  grid_sizes      : {grids:?}");
    }
    if let Some(scales) = &meta.logit_scale_exp {
        println!("  logit_scale_exp : {scales:?}");
    }
    if let Some(bias) = &meta.bias {
        println!("  bias            : {bias:?}");
    }
    if let Some(names) = &meta.class_names {
        println!("  class_names     : {} entries", names.len());
    }
    Ok(())
}

fn run(cli: Cli) -> Result<(), AppError> {
    match cli.command {
        Commands::Detect {
            runtime,
            image,
            text_embeddings,
            class_names,
            score_thr,
            iou_thr,
            pre_nms_topk,
            max_dets,
            json,
            output,
        } => cmd_detect(
            &runtime,
            &image,
            text_embeddings.as_deref(),
            class_names.as_deref(),
            score_thr,
            iou_thr,
            pre_nms_topk,
            max_dets,
            json.as_deref(),
            output.as_deref(),
        ),
        Commands::Propose {
            runtime,
            image,
            score_thr,
            iou_thr,
            keep_top_k,
            json,
            embeddings_output,
            output,
        } => cmd_propose(
            &runtime,
            &image,
            score_thr,
            iou_thr,
            keep_top_k,
            json.as_deref(),
            embeddings_output.as_deref(),
            output.as_deref(),
        ),
        Commands::Anything {
            runtime,
            image,
            vocab_embeddings,
            vocab_names,
            score_thr,
            iou_thr,
            keep_top_k,
            match_thr,
            json,
            output,
        } => cmd_anything(
            &runtime,
            &image,
            &vocab_embeddings,
            vocab_names.as_deref(),
            score_thr,
            iou_thr,
            keep_top_k,
            match_thr,
            json.as_deref(),
            output.as_deref(),
        ),
        Commands::Benchmark {
            runtime,
            warmup,
            iterations,
        } => cmd_benchmark(&runtime, warmup, iterations),
        Commands::Inspect { bundle, json } => cmd_inspect(&bundle, json),
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
