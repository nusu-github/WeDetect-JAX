//! `WeDetect` post-processing: multi-label score filtering, class-aware & class-agnostic NMS,
//! and letterbox coordinate rescaling.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::preprocess::LetterboxInfo;

/// Errors returned by post-processing routines when tensor dimensions are inconsistent.
#[derive(Debug, Error)]
pub enum PostprocessError {
    /// Flattened score buffer length did not match `num_boxes * num_classes`.
    #[error(
        "scores buffer length mismatch: expected {expected} ({num_boxes}x{num_classes}), got {actual}"
    )]
    ScoresShapeMismatch {
        num_boxes: usize,
        num_classes: usize,
        expected: usize,
        actual: usize,
    },

    /// Flattened bounding box buffer length did not match `num_boxes * 4`.
    #[error("bboxes buffer length mismatch: expected {expected}, got {actual}")]
    BboxesShapeMismatch { expected: usize, actual: usize },

    /// Parallel slice arguments (`bboxes`, `scores`, `labels`) had different lengths.
    #[error("NMS input slice lengths differ: bboxes={bboxes}, scores={scores}, labels={labels}")]
    NmsLengthMismatch {
        bboxes: usize,
        scores: usize,
        labels: usize,
    },

    /// Invalid threshold parameter (NaN or out of valid range).
    #[error("invalid threshold `{name}`: {value}")]
    InvalidThreshold { name: &'static str, value: f32 },
}

/// Final object detection in original image `[x1, y1, x2, y2]` coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Detection {
    /// Bounding box `[x1, y1, x2, y2]` in original image pixel coordinates.
    pub bbox: [f32; 4],
    /// Confidence probability in `[0.0, 1.0]`.
    pub score: f32,
    /// Zero-based predicted class index.
    pub class_id: usize,
    /// Optional human-readable class label.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

/// Class-agnostic object proposal produced by WeDetect-Uni.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Proposal {
    /// Bounding box `[x1, y1, x2, y2]` (in letterbox space before rescaling, or original space after).
    pub bbox: [f32; 4],
    /// Objectness confidence (`max` over prompt bank).
    pub score: f32,
    /// Originating anchor/prior index in `[0, N)`, used to index `embeds` and FPN level constants.
    pub prior_index: usize,
}

/// Single `(box_index, label, score)` candidate surviving multi-label score thresholding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// Confidence score (`> score_thr`).
    pub score: f32,
    /// Predicted class index in `[0, num_classes)`.
    pub label: usize,
    /// Originating anchor/box index in `[0, num_boxes)`.
    pub box_index: usize,
}

/// Multi-label score thresholding and top-K candidate selection matching `WeDetect`'s
/// `filter_scores_and_topk`.
///
/// Finds every `(box_idx, class_idx)` pair where `scores[box_idx * num_classes + class_idx] > score_thr`,
/// sorts candidates in descending score order (deterministic tie-break by `(box_index, label)`),
/// and truncates to at most `pre_nms_topk` entries.
///
/// # Errors
///
/// Returns [`PostprocessError`] if `scores.len() != num_boxes * num_classes` or `score_thr` is NaN.
pub fn filter_scores_and_topk(
    scores: &[f32],
    num_boxes: usize,
    num_classes: usize,
    score_thr: f32,
    pre_nms_topk: usize,
) -> Result<Vec<Candidate>, PostprocessError> {
    if score_thr.is_nan() {
        return Err(PostprocessError::InvalidThreshold {
            name: "score_thr",
            value: score_thr,
        });
    }
    let expected = num_boxes.saturating_mul(num_classes);
    if scores.len() != expected {
        return Err(PostprocessError::ScoresShapeMismatch {
            num_boxes,
            num_classes,
            expected,
            actual: scores.len(),
        });
    }
    if pre_nms_topk == 0 || num_boxes == 0 || num_classes == 0 {
        return Ok(Vec::new());
    }

    let mut candidates = Vec::new();
    for (box_index, row) in scores.chunks_exact(num_classes).enumerate() {
        for (label, &score) in row.iter().enumerate() {
            if score > score_thr {
                candidates.push(Candidate {
                    score,
                    label,
                    box_index,
                });
            }
        }
    }

    candidates.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.box_index.cmp(&b.box_index))
            .then_with(|| a.label.cmp(&b.label))
    });
    candidates.truncate(pre_nms_topk);
    Ok(candidates)
}

/// Computes Intersection-over-Union (`IoU`) between two `[x1, y1, x2, y2]` bounding boxes.
#[must_use]
pub fn bbox_iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let left = a[0].max(b[0]);
    let top = a[1].max(b[1]);
    let right = a[2].min(b[2]);
    let bottom = a[3].min(b[3]);

    let inter_w = (right - left).max(0.0);
    let inter_h = (bottom - top).max(0.0);
    let inter = inter_w * inter_h;
    if inter <= 0.0 {
        return 0.0;
    }

    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

/// Class-aware greedy Non-Maximum Suppression matching `torchvision.ops.batched_nms`.
///
/// Boxes are ranked in descending `scores` order (deterministic tie-break by original index).
/// A lower-scoring box `j` is suppressed if and only if `labels[j] == labels[i]` and
/// `bbox_iou(bboxes[i], bboxes[j]) > iou_thr` (strict inequality matching `torchvision`).
/// Returns at most `max_dets` indices into the input slices.
///
/// # Errors
///
/// Returns [`PostprocessError`] if slice lengths differ or `iou_thr` is NaN.
pub fn batched_nms(
    bboxes: &[[f32; 4]],
    scores: &[f32],
    labels: &[usize],
    iou_thr: f32,
    max_dets: usize,
) -> Result<Vec<usize>, PostprocessError> {
    if iou_thr.is_nan() {
        return Err(PostprocessError::InvalidThreshold {
            name: "iou_thr",
            value: iou_thr,
        });
    }
    let n = bboxes.len();
    if scores.len() != n || labels.len() != n {
        return Err(PostprocessError::NmsLengthMismatch {
            bboxes: n,
            scores: scores.len(),
            labels: labels.len(),
        });
    }
    if n == 0 || max_dets == 0 {
        return Ok(Vec::new());
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| match scores[b].total_cmp(&scores[a]) {
        Ordering::Equal => a.cmp(&b),
        other => other,
    });

    let mut suppressed = vec![false; n];
    let mut kept = Vec::with_capacity(n.min(max_dets));

    for idx_pos in 0..n {
        let i = order[idx_pos];
        if suppressed[i] {
            continue;
        }
        kept.push(i);
        if kept.len() >= max_dets {
            break;
        }
        let box_i = bboxes[i];
        let label_i = labels[i];
        for &j in &order[idx_pos + 1..] {
            if !suppressed[j] && labels[j] == label_i && bbox_iou(box_i, bboxes[j]) > iou_thr {
                suppressed[j] = true;
            }
        }
    }

    Ok(kept)
}

/// Class-agnostic objectness proposal NMS matching `wedetect_anything/infer_anything.py:proposal_nms`.
///
/// Takes `scores` of flattened shape `[num_boxes, num_prompts]` (already sigmoid probabilities)
/// and `bboxes` of length `num_boxes` in letterbox coordinates, computes per-box objectness
/// `obj = max_p scores[b, p]`, keeps entries with `obj > score_thr`, and runs class-agnostic
/// greedy NMS with `iou_thr`, returning at most `keep_top_k` [`Proposal`]s in descending score
/// order.
///
/// # Errors
///
/// Returns [`PostprocessError`] if buffer lengths are inconsistent or thresholds are NaN.
pub fn proposal_nms(
    scores: &[f32],
    num_boxes: usize,
    num_prompts: usize,
    bboxes: &[[f32; 4]],
    score_thr: f32,
    iou_thr: f32,
    keep_top_k: usize,
) -> Result<Vec<Proposal>, PostprocessError> {
    if score_thr.is_nan() {
        return Err(PostprocessError::InvalidThreshold {
            name: "score_thr",
            value: score_thr,
        });
    }
    if iou_thr.is_nan() {
        return Err(PostprocessError::InvalidThreshold {
            name: "iou_thr",
            value: iou_thr,
        });
    }
    let expected = num_boxes.saturating_mul(num_prompts);
    if scores.len() != expected {
        return Err(PostprocessError::ScoresShapeMismatch {
            num_boxes,
            num_classes: num_prompts,
            expected,
            actual: scores.len(),
        });
    }
    if bboxes.len() != num_boxes {
        return Err(PostprocessError::BboxesShapeMismatch {
            expected: num_boxes,
            actual: bboxes.len(),
        });
    }
    if num_boxes == 0 || num_prompts == 0 || keep_top_k == 0 {
        return Ok(Vec::new());
    }

    let mut valid_indices = Vec::new();
    let mut valid_scores = Vec::new();
    let mut valid_boxes = Vec::new();

    for (box_idx, row) in scores.chunks_exact(num_prompts).enumerate() {
        let mut obj = f32::NEG_INFINITY;
        for &s in row {
            if s > obj {
                obj = s;
            }
        }
        if obj > score_thr {
            valid_indices.push(box_idx);
            valid_scores.push(obj);
            valid_boxes.push(bboxes[box_idx]);
        }
    }

    if valid_indices.is_empty() {
        return Ok(Vec::new());
    }

    let zero_labels = vec![0usize; valid_indices.len()];
    let kept = batched_nms(
        &valid_boxes,
        &valid_scores,
        &zero_labels,
        iou_thr,
        keep_top_k,
    )?;

    Ok(kept
        .into_iter()
        .map(|k| Proposal {
            bbox: valid_boxes[k],
            score: valid_scores[k],
            prior_index: valid_indices[k],
        })
        .collect())
}

/// Rescales a single `[x1, y1, x2, y2]` box from letterbox canvas space back to
/// original image pixel coordinates `[0, orig_width] x [0, orig_height]`.
#[must_use]
pub fn rescale_bbox(bbox: [f32; 4], info: &LetterboxInfo) -> [f32; 4] {
    let max_x = info.orig_width as f32;
    let max_y = info.orig_height as f32;
    let inv_ratio = 1.0_f32 / info.ratio;
    [
        ((bbox[0] - info.offset_x) * inv_ratio).clamp(0.0, max_x),
        ((bbox[1] - info.offset_y) * inv_ratio).clamp(0.0, max_y),
        ((bbox[2] - info.offset_x) * inv_ratio).clamp(0.0, max_x),
        ((bbox[3] - info.offset_y) * inv_ratio).clamp(0.0, max_y),
    ]
}

/// Rescales a slice of `[x1, y1, x2, y2]` boxes in place from letterbox space to
/// original image coordinates.
pub fn rescale_bboxes_in_place(bboxes: &mut [[f32; 4]], info: &LetterboxInfo) {
    for bbox in bboxes {
        *bbox = rescale_bbox(*bbox, info);
    }
}

/// Converts a flattened `[num_boxes * 4]` `f32` slice into `Vec<[f32; 4]>`.
///
/// # Errors
///
/// Returns [`PostprocessError::BboxesShapeMismatch`] if `flat.len() != num_boxes * 4`.
pub fn flat_f32_to_bboxes(
    flat: &[f32],
    num_boxes: usize,
) -> Result<Vec<[f32; 4]>, PostprocessError> {
    let expected = num_boxes.saturating_mul(4);
    if flat.len() != expected {
        return Err(PostprocessError::BboxesShapeMismatch {
            expected,
            actual: flat.len(),
        });
    }
    Ok(flat
        .chunks_exact(4)
        .map(|c| [c[0], c[1], c[2], c[3]])
        .collect())
}

/// Configuration for `WeDetect` open-vocabulary or closed-vocabulary detection post-processing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetectPostprocessConfig {
    /// Minimum score threshold before NMS (e.g. `0.25` for demo, `0.001` for COCO eval).
    pub score_thr: f32,
    /// Class-aware NMS `IoU` threshold (default `0.7`).
    pub iou_thr: f32,
    /// Maximum number of candidates kept before NMS (default `30000`).
    pub pre_nms_topk: usize,
    /// Maximum number of detections returned after NMS (default `300`).
    pub post_nms_topk: usize,
}

impl Default for DetectPostprocessConfig {
    fn default() -> Self {
        Self {
            score_thr: 0.25,
            iou_thr: 0.7,
            pre_nms_topk: 30_000,
            post_nms_topk: 300,
        }
    }
}

/// Runs full `WeDetect` detection post-processing: `filter_scores_and_topk` ->
/// class-aware `batched_nms` -> letterbox box rescaling -> optional label lookup.
///
/// When `active_classes < num_classes` (for example, when fewer text embeddings than the
/// compiled static `K` were supplied), only columns `0..active_classes` are considered.
///
/// # Errors
///
/// Returns [`PostprocessError`] if input shapes or thresholds are invalid.
pub fn postprocess_detections(
    scores: &[f32],
    bboxes: &[[f32; 4]],
    num_classes: usize,
    active_classes: usize,
    letterbox: &LetterboxInfo,
    config: DetectPostprocessConfig,
    class_names: Option<&[String]>,
) -> Result<Vec<Detection>, PostprocessError> {
    let num_boxes = bboxes.len();
    let expected = num_boxes.saturating_mul(num_classes);
    if scores.len() != expected {
        return Err(PostprocessError::ScoresShapeMismatch {
            num_boxes,
            num_classes,
            expected,
            actual: scores.len(),
        });
    }

    let valid_classes = active_classes.min(num_classes);
    let candidates = if valid_classes == num_classes {
        filter_scores_and_topk(
            scores,
            num_boxes,
            num_classes,
            config.score_thr,
            config.pre_nms_topk,
        )?
    } else {
        let mut sliced = Vec::with_capacity(num_boxes * valid_classes);
        for row in scores.chunks_exact(num_classes) {
            sliced.extend_from_slice(&row[..valid_classes]);
        }
        filter_scores_and_topk(
            &sliced,
            num_boxes,
            valid_classes,
            config.score_thr,
            config.pre_nms_topk,
        )?
    };

    if candidates.is_empty() {
        return Ok(Vec::new());
    }

    let cand_boxes: Vec<[f32; 4]> = candidates.iter().map(|c| bboxes[c.box_index]).collect();
    let cand_scores: Vec<f32> = candidates.iter().map(|c| c.score).collect();
    let cand_labels: Vec<usize> = candidates.iter().map(|c| c.label).collect();

    let kept = batched_nms(
        &cand_boxes,
        &cand_scores,
        &cand_labels,
        config.iou_thr,
        config.post_nms_topk,
    )?;

    Ok(kept
        .into_iter()
        .map(|idx| {
            let class_id = cand_labels[idx];
            Detection {
                bbox: rescale_bbox(cand_boxes[idx], letterbox),
                score: cand_scores[idx],
                class_id,
                label: class_names.and_then(|names| names.get(class_id).cloned()),
            }
        })
        .collect())
}
