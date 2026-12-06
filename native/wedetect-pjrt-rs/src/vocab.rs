//! Pure-Rust `NumPy` `.npy` v1/v2/v3 float32 2D array I/O and WeDetect-Anything / Object
//! Retrieval vocabulary matching.

use std::fs;
use std::path::Path;

use serde::Deserialize;
use thiserror::Error;

use crate::bundle::BundleMetadata;
use crate::postprocess::{Detection, Proposal, rescale_bbox};
use crate::preprocess::LetterboxInfo;

/// `NumPy` `.npy` 6-byte magic prefix (`\x93NUMPY`).
const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";

/// Default `WeDetect-Base-Uni` per-FPN-level anchor counts (`80^2, 40^2, 20^2`).
pub const DEFAULT_BASE_UNI_GRID_SIZES: [usize; 3] = [6400, 1600, 400];

/// Default `WeDetect-Base-Uni` per-FPN-level `exp(logit_scale)` constants.
pub const DEFAULT_BASE_UNI_LOGIT_SCALE_EXP: [f32; 3] = [0.060_884_383, 0.199_663_04, 0.279_370_73];

/// Default `WeDetect-Base-Uni` per-FPN-level contrastive head bias constants.
pub const DEFAULT_BASE_UNI_BIAS: [f32; 3] = [-12.315_344, -10.9335, -9.573_644];

/// Errors encountered while reading `.npy` arrays, class name files, or matching vocabularies.
#[derive(Debug, Error)]
pub enum VocabError {
    /// File I/O failure.
    #[error("failed to access `{path}`: {source}")]
    Io {
        path: String,
        source: std::io::Error,
    },

    /// JSON parsing error for class/vocabulary names.
    #[error("failed to parse class names JSON `{path}`: {source}")]
    Json {
        path: String,
        source: serde_json::Error,
    },

    /// Invalid or truncated `.npy` file header or magic prefix.
    #[error("invalid .npy file: {0}")]
    InvalidNpy(String),

    /// Unsupported `.npy` format version (only v1.0, v2.0, v3.0 are supported).
    #[error("unsupported .npy version {major}.{minor} (expected 1.0, 2.0, or 3.0)")]
    UnsupportedNpyVersion { major: u8, minor: u8 },

    /// Unsupported `.npy` dtype descriptor (expected float32 `<f4`, `=f4`, `|f4`, or `>f4`).
    #[error("unsupported .npy dtype {0:?} (expected float32)")]
    UnsupportedNpyDtype(String),

    /// `.npy` shape was not a valid 2D `(rows, cols)` tuple.
    #[error("expected 2D .npy array shape (rows, cols), got {0:?}")]
    InvalidNpyShape(String),

    /// Proposal or vocabulary embedding dimensions did not match.
    #[error("embedding dimension mismatch: {0}")]
    DimensionMismatch(String),

    /// Invalid FPN level scale/bias metadata or out-of-range prior index.
    #[error("invalid FPN level parameters: {0}")]
    InvalidLevelParams(String),
}

/// Dense row-major 2D `float32` array loaded from or serialized to a `.npy` file.
#[derive(Debug, Clone, PartialEq)]
pub struct NpyArray2D {
    /// Number of rows (`K` classes or `M` proposals).
    pub rows: usize,
    /// Number of columns (embedding dimension, e.g. `768`).
    pub cols: usize,
    /// Row-major `float32` payload of length `rows * cols`.
    pub data: Vec<f32>,
}

impl NpyArray2D {
    /// Constructs a validated 2D `float32` array.
    ///
    /// # Errors
    ///
    /// Returns [`VocabError::DimensionMismatch`] if `data.len() != rows * cols`.
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self, VocabError> {
        let expected = rows.checked_mul(cols).ok_or_else(|| {
            VocabError::DimensionMismatch(format!("shape ({rows}, {cols}) overflows usize"))
        })?;
        if data.len() != expected {
            return Err(VocabError::DimensionMismatch(format!(
                "expected {expected} elements for shape ({rows}, {cols}), got {}",
                data.len()
            )));
        }
        Ok(Self { rows, cols, data })
    }

    /// Returns row `idx` as a slice of length `self.cols`.
    #[must_use]
    pub fn row(&self, idx: usize) -> &[f32] {
        let start = idx * self.cols;
        &self.data[start..start + self.cols]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Float32Endian {
    Little,
    Big,
    Native,
}

/// Parses a `NumPy` `.npy` (v1.0, v2.0, or v3.0) byte slice containing a 2D `float32` array.
///
/// Supports both C-order (`fortran_order: False`) and Fortran-order (`fortran_order: True`,
/// automatically transposed into row-major layout), as well as `<f4`, `=f4`, and `>f4` dtypes.
///
/// # Errors
///
/// Returns [`VocabError`] if the header is malformed, version/dtype is unsupported,
/// shape is not 2D, or payload size does not match `rows * cols * 4`.
pub fn parse_npy_f32_2d(bytes: &[u8]) -> Result<NpyArray2D, VocabError> {
    if bytes.len() < 10 || &bytes[..6] != NPY_MAGIC {
        return Err(VocabError::InvalidNpy(
            "missing \\x93NUMPY magic header".to_owned(),
        ));
    }

    let major = bytes[6];
    let minor = bytes[7];
    let (header_len, header_start) = match (major, minor) {
        (1, 0) => {
            let len = usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
            (len, 10usize)
        }
        (2 | 3, 0) => {
            if bytes.len() < 12 {
                return Err(VocabError::InvalidNpy(
                    "truncated v2/v3 header length".to_owned(),
                ));
            }
            let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            (len, 12usize)
        }
        _ => return Err(VocabError::UnsupportedNpyVersion { major, minor }),
    };

    let data_start = header_start
        .checked_add(header_len)
        .ok_or_else(|| VocabError::InvalidNpy("header length overflow".to_owned()))?;
    if bytes.len() < data_start {
        return Err(VocabError::InvalidNpy(format!(
            "truncated header: need {data_start} bytes, file has {}",
            bytes.len()
        )));
    }

    let header_str = std::str::from_utf8(&bytes[header_start..data_start])
        .map_err(|e| VocabError::InvalidNpy(format!("non-UTF-8 header: {e}")))?;

    let descr = extract_dict_string(header_str, "descr")?;
    let endian = match descr.as_str() {
        "<f4" => Float32Endian::Little,
        ">f4" => Float32Endian::Big,
        "=f4" | "|f4" | "f4" => Float32Endian::Native,
        other => return Err(VocabError::UnsupportedNpyDtype(other.to_owned())),
    };

    let fortran_order = extract_dict_bool(header_str, "fortran_order")?;
    let (rows, cols) = extract_dict_shape_2d(header_str)?;

    let expected_elems = rows
        .checked_mul(cols)
        .ok_or_else(|| VocabError::InvalidNpy(format!("shape ({rows}, {cols}) overflows usize")))?;
    let expected_bytes = expected_elems
        .checked_mul(4)
        .ok_or_else(|| VocabError::InvalidNpy("payload byte size overflows usize".to_owned()))?;

    let payload = &bytes[data_start..];
    if payload.len() != expected_bytes {
        return Err(VocabError::InvalidNpy(format!(
            "payload length mismatch for shape ({rows}, {cols}): expected {expected_bytes} bytes, got {}",
            payload.len()
        )));
    }

    let mut raw_values = Vec::with_capacity(expected_elems);
    for chunk in payload.chunks_exact(4) {
        let arr = [chunk[0], chunk[1], chunk[2], chunk[3]];
        let val = match endian {
            Float32Endian::Little => f32::from_le_bytes(arr),
            Float32Endian::Big => f32::from_be_bytes(arr),
            Float32Endian::Native => f32::from_ne_bytes(arr),
        };
        raw_values.push(val);
    }

    let data = if fortran_order && rows > 0 && cols > 0 {
        // Transpose column-major [cols, rows] layout to row-major [rows, cols].
        let mut transposed = vec![0.0_f32; expected_elems];
        for c in 0..cols {
            for r in 0..rows {
                transposed[r * cols + c] = raw_values[c * rows + r];
            }
        }
        transposed
    } else {
        raw_values
    };

    Ok(NpyArray2D { rows, cols, data })
}

/// Reads a 2D `float32` `NumPy` `.npy` file from disk.
///
/// # Errors
///
/// Returns [`VocabError`] if the file cannot be read or fails `.npy` parsing.
pub fn read_npy_f32_2d(path: impl AsRef<Path>) -> Result<NpyArray2D, VocabError> {
    let path = path.as_ref();
    let bytes = fs::read(path).map_err(|source| VocabError::Io {
        path: path.display().to_string(),
        source,
    })?;
    parse_npy_f32_2d(&bytes)
}

/// Encodes a row-major 2D `float32` array into standard `NumPy` `.npy` v1.0 (or v2.0 if needed)
/// little-endian `<f4` bytes aligned to 64 bytes.
///
/// # Errors
///
/// Returns [`VocabError::DimensionMismatch`] if `data.len() != rows * cols`.
pub fn encode_npy_f32_2d(rows: usize, cols: usize, data: &[f32]) -> Result<Vec<u8>, VocabError> {
    let expected = rows.checked_mul(cols).ok_or_else(|| {
        VocabError::DimensionMismatch(format!("shape ({rows}, {cols}) overflows usize"))
    })?;
    if data.len() != expected {
        return Err(VocabError::DimensionMismatch(format!(
            "expected {expected} elements for shape ({rows}, {cols}), got {}",
            data.len()
        )));
    }

    let mut header =
        format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {cols}), }}");
    // Pad header so (preamble + header + '\n') is a multiple of 64 bytes.
    let use_v2 = header.len() + 1 > usize::from(u16::MAX);
    let preamble_len = if use_v2 { 12usize } else { 10usize };
    let unpadded = preamble_len + header.len() + 1;
    let pad = (64 - (unpadded % 64)) % 64;
    for _ in 0..pad {
        header.push(' ');
    }
    header.push('\n');

    let mut out = Vec::with_capacity(preamble_len + header.len() + data.len() * 4);
    out.extend_from_slice(NPY_MAGIC);
    if use_v2 {
        out.extend_from_slice(&[2, 0]);
        out.extend_from_slice(&(header.len() as u32).to_le_bytes());
    } else {
        out.extend_from_slice(&[1, 0]);
        out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    }
    out.extend_from_slice(header.as_bytes());
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

/// Writes a row-major 2D `float32` array to a `.npy` file on disk, creating parent directories
/// as needed.
///
/// # Errors
///
/// Returns [`VocabError`] if dimensions mismatch or writing fails.
pub fn write_npy_f32_2d(
    path: impl AsRef<Path>,
    rows: usize,
    cols: usize,
    data: &[f32],
) -> Result<(), VocabError> {
    let bytes = encode_npy_f32_2d(rows, cols, data)?;
    let path = path.as_ref();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| VocabError::Io {
            path: parent.display().to_string(),
            source,
        })?;
    }
    fs::write(path, bytes).map_err(|source| VocabError::Io {
        path: path.display().to_string(),
        source,
    })
}

fn find_dict_value<'a>(header: &'a str, key: &str) -> Result<&'a str, VocabError> {
    let single = format!("'{key}'");
    let double = format!("\"{key}\"");
    let key_pos = header
        .find(&single)
        .or_else(|| header.find(&double))
        .ok_or_else(|| VocabError::InvalidNpy(format!("missing header key `{key}`")))?;
    let after_key = &header[key_pos + key.len() + 2..];
    let colon_pos = after_key
        .find(':')
        .ok_or_else(|| VocabError::InvalidNpy(format!("missing `:` after key `{key}`")))?;
    Ok(after_key[colon_pos + 1..].trim_start())
}

fn extract_dict_string(header: &str, key: &str) -> Result<String, VocabError> {
    let rest = find_dict_value(header, key)?;
    let mut chars = rest.chars();
    let quote = chars
        .next()
        .filter(|&c| c == '\'' || c == '"')
        .ok_or_else(|| VocabError::InvalidNpy(format!("expected quoted string for `{key}`")))?;
    let body = chars.as_str();
    let end = body
        .find(quote)
        .ok_or_else(|| VocabError::InvalidNpy(format!("unterminated string for `{key}`")))?;
    Ok(body[..end].to_owned())
}

fn extract_dict_bool(header: &str, key: &str) -> Result<bool, VocabError> {
    let rest = find_dict_value(header, key)?;
    if rest.starts_with("False") {
        Ok(false)
    } else if rest.starts_with("True") {
        Ok(true)
    } else {
        Err(VocabError::InvalidNpy(format!(
            "expected boolean for `{key}`"
        )))
    }
}

fn extract_dict_shape_2d(header: &str) -> Result<(usize, usize), VocabError> {
    let rest = find_dict_value(header, "shape")?;
    let inner = rest
        .strip_prefix('(')
        .ok_or_else(|| VocabError::InvalidNpy("missing `(` for `shape`".to_owned()))?;
    let close = inner
        .find(')')
        .ok_or_else(|| VocabError::InvalidNpy("missing `)` for `shape`".to_owned()))?;
    let tuple_body = &inner[..close];
    let dims: Vec<&str> = tuple_body
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if dims.len() != 2 {
        return Err(VocabError::InvalidNpyShape(format!("({tuple_body})")));
    }
    let rows = dims[0]
        .parse::<usize>()
        .map_err(|_| VocabError::InvalidNpyShape(format!("({tuple_body})")))?;
    let cols = dims[1]
        .parse::<usize>()
        .map_err(|_| VocabError::InvalidNpyShape(format!("({tuple_body})")))?;
    Ok((rows, cols))
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ClassNamesJson {
    Flat(Vec<String>),
    Nested(Vec<Vec<String>>),
}

/// Loads a JSON list of class or vocabulary names.
///
/// Accepts both flat arrays (`["person", "car"]`) and WeDetect/MMDet nested prompt lists
/// (`[["person"], ["car"]]`, taking the first entry of each inner list).
///
/// # Errors
///
/// Returns [`VocabError`] if the file cannot be read or does not contain a valid JSON list.
pub fn load_class_names(path: impl AsRef<Path>) -> Result<Vec<String>, VocabError> {
    let path = path.as_ref();
    let text = fs::read_to_string(path).map_err(|source| VocabError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let parsed: ClassNamesJson =
        serde_json::from_str(&text).map_err(|source| VocabError::Json {
            path: path.display().to_string(),
            source,
        })?;
    match parsed {
        ClassNamesJson::Flat(names) => Ok(names),
        ClassNamesJson::Nested(groups) => Ok(groups
            .into_iter()
            .map(|mut g| {
                if g.is_empty() {
                    String::new()
                } else {
                    g.swap_remove(0)
                }
            })
            .collect()),
    }
}

/// Per-FPN-level `(logit_scale_exp, bias)` calibration constants for WeDetect-Uni retrieval
/// and WeDetect-Anything prompt-free vocabulary matching.
#[derive(Debug, Clone, PartialEq)]
pub struct LevelScaleBias {
    /// Number of anchors per FPN level (e.g. `[6400, 1600, 400]` for `640x640`).
    pub grid_sizes: Vec<usize>,
    /// `exp(logit_scale)` per FPN level.
    pub logit_scale_exp: Vec<f32>,
    /// Contrastive head `bias` per FPN level.
    pub bias: Vec<f32>,
}

impl LevelScaleBias {
    /// Constructs and validates per-level scale/bias calibration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`VocabError::InvalidLevelParams`] if lengths mismatch, are empty, or contain
    /// non-finite floats.
    pub fn new(
        grid_sizes: Vec<usize>,
        logit_scale_exp: Vec<f32>,
        bias: Vec<f32>,
    ) -> Result<Self, VocabError> {
        if grid_sizes.is_empty()
            || grid_sizes.len() != logit_scale_exp.len()
            || grid_sizes.len() != bias.len()
        {
            return Err(VocabError::InvalidLevelParams(format!(
                "mismatched lengths: grid_sizes={}, logit_scale_exp={}, bias={}",
                grid_sizes.len(),
                logit_scale_exp.len(),
                bias.len()
            )));
        }
        if logit_scale_exp.iter().any(|v| !v.is_finite()) || bias.iter().any(|v| !v.is_finite()) {
            return Err(VocabError::InvalidLevelParams(
                "logit_scale_exp and bias must be finite".to_owned(),
            ));
        }
        Ok(Self {
            grid_sizes,
            logit_scale_exp,
            bias,
        })
    }

    /// Returns the reference `WeDetect-Base-Uni` (`640x640`) per-level constants.
    #[must_use]
    pub fn default_base_uni() -> Self {
        Self {
            grid_sizes: DEFAULT_BASE_UNI_GRID_SIZES.to_vec(),
            logit_scale_exp: DEFAULT_BASE_UNI_LOGIT_SCALE_EXP.to_vec(),
            bias: DEFAULT_BASE_UNI_BIAS.to_vec(),
        }
    }

    /// Extracts per-level constants from [`BundleMetadata`], falling back to
    /// [`Self::default_base_uni`] when the metadata omits them.
    ///
    /// # Errors
    ///
    /// Returns [`VocabError::InvalidLevelParams`] if the metadata provides partial or invalid fields.
    pub fn from_metadata(meta: &BundleMetadata) -> Result<Self, VocabError> {
        match (
            meta.grid_sizes.as_ref(),
            meta.logit_scale_exp.as_ref(),
            meta.bias.as_ref(),
        ) {
            (Some(g), Some(s), Some(b)) => Self::new(g.clone(), s.clone(), b.clone()),
            (None, None, None) => Ok(Self::default_base_uni()),
            _ => Err(VocabError::InvalidLevelParams(
                "metadata must specify all of grid_sizes, logit_scale_exp, and bias".to_owned(),
            )),
        }
    }

    /// Total number of anchors across all FPN levels.
    #[must_use]
    pub fn total_priors(&self) -> usize {
        self.grid_sizes.iter().sum()
    }

    /// Looks up `(logit_scale_exp, bias)` for a given flat anchor/prior index `prior_index`.
    ///
    /// # Errors
    ///
    /// Returns [`VocabError::InvalidLevelParams`] if `prior_index >= self.total_priors()`.
    pub fn lookup(&self, prior_index: usize) -> Result<(f32, f32), VocabError> {
        let mut offset = 0usize;
        for ((&count, &scale), &bias) in self
            .grid_sizes
            .iter()
            .zip(&self.logit_scale_exp)
            .zip(&self.bias)
        {
            if prior_index < offset + count {
                return Ok((scale, bias));
            }
            offset += count;
        }
        Err(VocabError::InvalidLevelParams(format!(
            "prior_index {prior_index} out of range for total_priors {}",
            self.total_priors()
        )))
    }
}

/// Numerically stable logistic sigmoid `1 / (1 + exp(-x))`.
#[inline]
#[must_use]
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

/// Matches WeDetect-Uni proposals against a precomputed `[K, D]` L2-normalized text
/// embedding table (`prompt_free.npy` or custom open-world vocabulary).
///
/// For each proposal `p`:
/// 1. Looks up per-level `(scale, bias)` from `level_params` via `p.prior_index`.
/// 2. Computes `prob[k] = sigmoid((emb @ txt[k]) * scale + bias)` for every vocabulary entry `k`.
/// 3. Takes `(cls_id, conf) = argmax_k prob[k]` and keeps the detection if `conf >= match_thr`.
/// 4. Rescales `p.bbox` back to original image pixel coordinates using `letterbox`.
///
/// # Errors
///
/// Returns [`VocabError`] if embedding dimensions mismatch, `all_embeds` is too small for a
/// proposal's `prior_index`, `vocab_embeddings` is empty, or `prior_index` is outside `grid_sizes`.
#[allow(clippy::too_many_arguments)]
pub fn match_proposals_to_vocab(
    proposals: &[Proposal],
    all_embeds: &[f32],
    embed_dim: usize,
    level_params: &LevelScaleBias,
    vocab_embeddings: &NpyArray2D,
    vocab_names: Option<&[String]>,
    letterbox: &LetterboxInfo,
    match_thr: f32,
) -> Result<Vec<Detection>, VocabError> {
    if embed_dim == 0 {
        return Err(VocabError::DimensionMismatch(
            "embed_dim must be positive".to_owned(),
        ));
    }
    if vocab_embeddings.cols != embed_dim {
        return Err(VocabError::DimensionMismatch(format!(
            "vocab embedding dim {} does not match model embed_dim {embed_dim}",
            vocab_embeddings.cols
        )));
    }
    if vocab_embeddings.rows == 0 {
        return Err(VocabError::DimensionMismatch(
            "vocab_embeddings must contain at least 1 class row".to_owned(),
        ));
    }
    if all_embeds.len() % embed_dim != 0 {
        return Err(VocabError::DimensionMismatch(format!(
            "all_embeds length {} is not divisible by embed_dim {embed_dim}",
            all_embeds.len()
        )));
    }
    let total_boxes = all_embeds.len() / embed_dim;

    let mut detections = Vec::new();
    for prop in proposals {
        if prop.prior_index >= total_boxes {
            return Err(VocabError::DimensionMismatch(format!(
                "proposal prior_index {} out of range for {total_boxes} embeddings",
                prop.prior_index
            )));
        }
        let (scale, bias) = level_params.lookup(prop.prior_index)?;
        let emb = &all_embeds[prop.prior_index * embed_dim..(prop.prior_index + 1) * embed_dim];

        let mut best_cls = 0usize;
        let mut best_prob = f32::NEG_INFINITY;
        for k in 0..vocab_embeddings.rows {
            let txt = vocab_embeddings.row(k);
            let sim = dot_product(emb, txt);
            let prob = sigmoid(sim * scale + bias);
            if prob > best_prob {
                best_prob = prob;
                best_cls = k;
            }
        }

        if best_prob >= match_thr {
            detections.push(Detection {
                bbox: rescale_bbox(prop.bbox, letterbox),
                score: best_prob,
                class_id: best_cls,
                label: vocab_names.and_then(|names| names.get(best_cls).cloned()),
            });
        }
    }

    Ok(detections)
}
