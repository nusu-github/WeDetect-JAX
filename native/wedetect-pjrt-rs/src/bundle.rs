//! `WeDetect` PJRT bundle metadata (`wedetect_pjrt_v1`) and executable loader.

use std::fmt;
use std::fs;
use std::path::{Component, Path};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::pjrt::{BufferType, PjrtClient, PjrtError, PjrtExecutable, ProgramFormat};

/// Expected `metadata.json` schema format string.
pub const BUNDLE_FORMAT_V1: &str = "wedetect_pjrt_v1";

/// MLIR bytecode magic header (`ML\xefR`) emitted by `jax.export` VHLO serialization.
const MLIR_BYTECODE_MAGIC: &[u8; 4] = b"ML\xefR";

/// Element dtype recorded in a PJRT bundle's `metadata.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Dtype {
    /// IEEE 754 binary16 (`"float16"`).
    #[serde(alias = "f16")]
    Float16,
    /// IEEE 754 binary32 (`"float32"`).
    #[serde(alias = "f32")]
    Float32,
    /// Brain floating-point 16 (`"bfloat16"`).
    #[serde(alias = "bf16")]
    BFloat16,
    /// Signed 32-bit integer (`"int32"`).
    #[serde(alias = "i32")]
    Int32,
    /// Signed 64-bit integer (`"int64"`).
    #[serde(alias = "i64")]
    Int64,
    /// Unsigned 8-bit integer (`"uint8"`).
    #[serde(alias = "u8")]
    UInt8,
    /// Boolean (`"bool"`).
    Bool,
}

impl Dtype {
    /// Converts this bundle dtype into the corresponding [`BufferType`].
    #[must_use]
    pub const fn to_buffer_type(self) -> BufferType {
        match self {
            Self::Float16 => BufferType::F16,
            Self::Float32 => BufferType::F32,
            Self::BFloat16 => BufferType::BF16,
            Self::Int32 => BufferType::S32,
            Self::Int64 => BufferType::S64,
            Self::UInt8 => BufferType::U8,
            Self::Bool => BufferType::Pred,
        }
    }

    /// Size of one scalar element in bytes.
    #[must_use]
    pub const fn byte_size(self) -> usize {
        self.to_buffer_type().byte_size()
    }

    /// Returns `true` if this dtype is a floating-point type supported for vision/embedding tensors.
    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::Float16 | Self::Float32 | Self::BFloat16)
    }
}

impl fmt::Display for Dtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Float16 => f.write_str("float16"),
            Self::Float32 => f.write_str("float32"),
            Self::BFloat16 => f.write_str("bfloat16"),
            Self::Int32 => f.write_str("int32"),
            Self::Int64 => f.write_str("int64"),
            Self::UInt8 => f.write_str("uint8"),
            Self::Bool => f.write_str("bool"),
        }
    }
}

/// Export mode of a `WeDetect` PJRT bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BundleMode {
    /// Reparameterized closed-vocabulary `WeDetect` (`images -> scores, bboxes`).
    WedetectReparam,
    /// Open-vocabulary `WeDetect` vision tower (`images, text_embeddings -> scores, bboxes`).
    WedetectOv,
    /// Universal class-agnostic proposal & retrieval model (`images -> scores, bboxes, embeds`).
    WedetectUni,
    /// XLM-RoBERTa text tower (`input_ids, attention_mask -> text_embeddings`).
    WedetectText,
}

impl fmt::Display for BundleMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WedetectReparam => f.write_str("wedetect_reparam"),
            Self::WedetectOv => f.write_str("wedetect_ov"),
            Self::WedetectUni => f.write_str("wedetect_uni"),
            Self::WedetectText => f.write_str("wedetect_text"),
        }
    }
}

/// Static shape and dtype specification for one executable input or output tensor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorSpec {
    /// Logical tensor name (e.g. `"images"`, `"scores"`, `"bboxes"`, `"embeds"`).
    pub name: String,
    /// Static tensor dimensions.
    pub shape: Vec<usize>,
    /// Tensor element dtype.
    pub dtype: Dtype,
}

impl TensorSpec {
    /// Total number of scalar elements in this tensor.
    ///
    /// # Errors
    ///
    /// Returns [`BundleError::InvalidMetadata`] if the shape is empty, contains a zero
    /// dimension, or overflows `usize`.
    pub fn element_count(&self) -> Result<usize, BundleError> {
        if self.shape.is_empty() {
            return Err(BundleError::InvalidMetadata(format!(
                "tensor `{}` has empty shape",
                self.name
            )));
        }
        let mut total = 1usize;
        for &d in &self.shape {
            if d == 0 {
                return Err(BundleError::InvalidMetadata(format!(
                    "tensor `{}` has zero dimension in shape {:?}",
                    self.name, self.shape
                )));
            }
            total = total.checked_mul(d).ok_or_else(|| {
                BundleError::InvalidMetadata(format!(
                    "tensor `{}` shape {:?} overflows usize",
                    self.name, self.shape
                ))
            })?;
        }
        Ok(total)
    }

    /// Total dense host byte length (`element_count * dtype.byte_size()`).
    ///
    /// # Errors
    ///
    /// Returns [`BundleError::InvalidMetadata`] if element count or byte size overflows `usize`.
    pub fn byte_size(&self) -> Result<usize, BundleError> {
        let elems = self.element_count()?;
        elems.checked_mul(self.dtype.byte_size()).ok_or_else(|| {
            BundleError::InvalidMetadata(format!(
                "tensor `{}` byte size overflows usize",
                self.name
            ))
        })
    }

    /// Returns tensor dimensions as `Vec<i64>` for PJRT buffer creation.
    #[must_use]
    pub fn dims_i64(&self) -> Vec<i64> {
        self.shape.iter().map(|&d| d as i64).collect()
    }
}

fn default_executable_file() -> String {
    "executable.pjrt".to_owned()
}

/// Schema of `metadata.json` produced by `wedetect-jax export --format pjrt`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BundleMetadata {
    /// Format identifier (must be `"wedetect_pjrt_v1"`).
    pub format: String,
    /// Model export mode (`wedetect_reparam`, `wedetect_ov`, `wedetect_uni`, or `wedetect_text`).
    pub mode: BundleMode,
    /// Human-readable model identifier (e.g. `"wedetect_base"`).
    pub model_name: String,
    /// Target PJRT platform name (`"cpu"`, `"cuda"`, or `"tpu"`).
    pub platform: String,
    /// Hardware device kind reported at export time.
    #[serde(default)]
    pub device_kind: String,
    /// JAX version used to export the bundle.
    #[serde(default)]
    pub jax_version: String,
    /// `jaxlib` version used to export the bundle.
    #[serde(default)]
    pub jaxlib_version: String,
    /// Filename of the serialized PJRT executable (or VHLO `StableHLO` bytecode) inside the bundle.
    #[serde(default = "default_executable_file")]
    pub executable_file: String,
    /// Number of external constant arguments required (must be 0 for self-contained AOT bundles).
    #[serde(default)]
    pub const_args: usize,
    /// Bytes stripped from JAX's leading `pjrt_ifrt` serialized metadata envelope.
    #[serde(default)]
    pub stripped_ifrt_header_bytes: usize,
    /// Static `[height, width]` image input resolution for vision modes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_size: Option<[usize; 2]>,
    /// Ordered executable input tensor specifications.
    pub inputs: Vec<TensorSpec>,
    /// Ordered executable output tensor specifications.
    pub outputs: Vec<TensorSpec>,
    /// Optional per-FPN-level anchor counts (e.g. `[6400, 1600, 400]` for 640x640).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_sizes: Option<Vec<usize>>,
    /// Optional per-FPN-level `exp(logit_scale)` constants for WeDetect-Uni retrieval/matching.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logit_scale_exp: Option<Vec<f32>>,
    /// Optional per-FPN-level contrastive head biases for WeDetect-Uni retrieval/matching.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bias: Option<Vec<f32>>,
    /// Optional baked-in class names for `wedetect_reparam` or default vocabulary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class_names: Option<Vec<String>>,
}

impl BundleMetadata {
    /// Validates internal consistency of the bundle metadata.
    ///
    /// # Errors
    ///
    /// Returns [`BundleError::InvalidMetadata`] if format, filenames, shapes, modes,
    /// or optional level constants are invalid or inconsistent.
    pub fn validate(&self) -> Result<(), BundleError> {
        if self.format != BUNDLE_FORMAT_V1 {
            return Err(BundleError::InvalidMetadata(format!(
                "unsupported bundle format {:?} (expected {:?})",
                self.format, BUNDLE_FORMAT_V1
            )));
        }
        if self.const_args != 0 {
            return Err(BundleError::InvalidMetadata(format!(
                "bundle requires {} external const_args (expected 0 for self-contained PJRT execution)",
                self.const_args
            )));
        }

        let exe_path = Path::new(&self.executable_file);
        if self.executable_file.is_empty()
            || exe_path
                .components()
                .any(|c| !matches!(c, Component::Normal(_)))
        {
            return Err(BundleError::InvalidMetadata(format!(
                "invalid executable_file {:?}",
                self.executable_file
            )));
        }

        if self.inputs.is_empty() {
            return Err(BundleError::InvalidMetadata(
                "bundle must declare at least one input tensor".to_owned(),
            ));
        }
        if self.outputs.is_empty() {
            return Err(BundleError::InvalidMetadata(
                "bundle must declare at least one output tensor".to_owned(),
            ));
        }
        for spec in self.inputs.iter().chain(self.outputs.iter()) {
            let _ = spec.byte_size()?;
        }

        self.validate_mode_tensors()?;
        self.validate_level_constants()?;
        Ok(())
    }

    fn validate_mode_tensors(&self) -> Result<(), BundleError> {
        match self.mode {
            BundleMode::WedetectReparam => {
                self.validate_vision_input()?;
                if self.inputs.len() != 1 {
                    return Err(BundleError::InvalidMetadata(format!(
                        "wedetect_reparam expects 1 input (images), got {}",
                        self.inputs.len()
                    )));
                }
                if self.outputs.len() < 2 {
                    return Err(BundleError::InvalidMetadata(format!(
                        "wedetect_reparam expects at least 2 outputs (scores, bboxes), got {}",
                        self.outputs.len()
                    )));
                }
            }
            BundleMode::WedetectOv => {
                self.validate_vision_input()?;
                if self.inputs.len() != 2 {
                    return Err(BundleError::InvalidMetadata(format!(
                        "wedetect_ov expects 2 inputs (images, text_embeddings), got {}",
                        self.inputs.len()
                    )));
                }
                if self.outputs.len() < 2 {
                    return Err(BundleError::InvalidMetadata(format!(
                        "wedetect_ov expects at least 2 outputs (scores, bboxes), got {}",
                        self.outputs.len()
                    )));
                }
            }
            BundleMode::WedetectUni => {
                self.validate_vision_input()?;
                if self.inputs.len() != 1 {
                    return Err(BundleError::InvalidMetadata(format!(
                        "wedetect_uni expects 1 input (images), got {}",
                        self.inputs.len()
                    )));
                }
                if self.outputs.len() < 3 {
                    return Err(BundleError::InvalidMetadata(format!(
                        "wedetect_uni expects 3 outputs (scores, bboxes, embeds), got {}",
                        self.outputs.len()
                    )));
                }
            }
            BundleMode::WedetectText => {}
        }
        Ok(())
    }

    fn validate_level_constants(&self) -> Result<(), BundleError> {
        if let (Some(grids), Some(scales), Some(biases)) = (
            self.grid_sizes.as_ref(),
            self.logit_scale_exp.as_ref(),
            self.bias.as_ref(),
        ) {
            if grids.is_empty() || grids.len() != scales.len() || grids.len() != biases.len() {
                return Err(BundleError::InvalidMetadata(format!(
                    "grid_sizes ({}), logit_scale_exp ({}), and bias ({}) must be non-empty and have matching lengths",
                    grids.len(),
                    scales.len(),
                    biases.len()
                )));
            }
            if scales.iter().any(|v| !v.is_finite()) || biases.iter().any(|v| !v.is_finite()) {
                return Err(BundleError::InvalidMetadata(
                    "logit_scale_exp and bias must contain finite values".to_owned(),
                ));
            }
        } else if self.grid_sizes.is_some() || self.logit_scale_exp.is_some() || self.bias.is_some()
        {
            return Err(BundleError::InvalidMetadata(
                "grid_sizes, logit_scale_exp, and bias must either all be present or all omitted"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    fn validate_vision_input(&self) -> Result<(), BundleError> {
        let [h, w] = self.input_size.ok_or_else(|| {
            BundleError::InvalidMetadata(format!(
                "mode `{}` requires `input_size: [height, width]`",
                self.mode
            ))
        })?;
        if h == 0 || w == 0 {
            return Err(BundleError::InvalidMetadata(format!(
                "input_size dimensions must be positive, got [{h}, {w}]"
            )));
        }
        let img = &self.inputs[0];
        if img.shape != [1, h, w, 3] {
            return Err(BundleError::InvalidMetadata(format!(
                "first input `{}` shape {:?} does not match expected NHWC [1, {h}, {w}, 3]",
                img.name, img.shape
            )));
        }
        if !img.dtype.is_float() {
            return Err(BundleError::InvalidMetadata(format!(
                "image input `{}` must use a floating-point dtype, got {}",
                img.name, img.dtype
            )));
        }
        Ok(())
    }

    /// Finds an output tensor specification and its index by logical name, falling back to
    /// `fallback_index` if no exact name matches.
    #[must_use]
    pub fn find_output(&self, name: &str, fallback_index: usize) -> Option<(usize, &TensorSpec)> {
        if let Some((idx, spec)) = self
            .outputs
            .iter()
            .enumerate()
            .find(|(_, s)| s.name == name)
        {
            return Some((idx, spec));
        }
        self.outputs
            .get(fallback_index)
            .map(|s| (fallback_index, s))
    }
}

/// Format of the executable payload stored in a bundle directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutableKind {
    /// Pre-compiled AOT PJRT executable loaded via `PJRT_Executable_DeserializeAndLoad`.
    PjrtSerialized,
    /// Raw VHLO / `StableHLO` MLIR bytecode or text compiled via `PJRT_Client_Compile`.
    StableHloMlir,
}

impl fmt::Display for ExecutableKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PjrtSerialized => f.write_str("PJRT AOT serialized executable"),
            Self::StableHloMlir => f.write_str("StableHLO/VHLO MLIR bytecode"),
        }
    }
}

/// Errors encountered when loading or validating a PJRT bundle directory.
#[derive(Debug, Error)]
pub enum BundleError {
    /// I/O error reading `metadata.json` or the serialized executable.
    #[error("failed to read bundle file `{path}`: {source}")]
    Io {
        /// Path that failed to read.
        path: String,
        /// Underlying I/O error.
        source: std::io::Error,
    },

    /// `metadata.json` could not be parsed as JSON matching [`BundleMetadata`].
    #[error("failed to parse metadata.json: {0}")]
    Json(#[from] serde_json::Error),

    /// Metadata fields failed consistency checks.
    #[error("invalid bundle metadata: {0}")]
    InvalidMetadata(String),

    /// The executable file was empty.
    #[error("executable file `{0}` is empty")]
    EmptyExecutable(String),
}

/// Loaded PJRT bundle containing validated metadata and raw executable/bytecode payload.
#[derive(Debug, Clone)]
pub struct PjrtBundle {
    /// Validated bundle metadata.
    pub metadata: BundleMetadata,
    /// Raw executable bytes (`executable.pjrt` or VHLO `StableHLO` MLIR bytecode).
    pub executable_bytes: Vec<u8>,
}

impl PjrtBundle {
    /// Reads and validates only `metadata.json` from `dir` without reading the executable blob.
    ///
    /// # Errors
    ///
    /// Returns [`BundleError`] if `metadata.json` is missing, unreadable, malformed, or invalid.
    pub fn load_metadata(dir: impl AsRef<Path>) -> Result<BundleMetadata, BundleError> {
        let dir = dir.as_ref();
        let meta_path = dir.join("metadata.json");
        let meta_text = fs::read_to_string(&meta_path).map_err(|source| BundleError::Io {
            path: meta_path.display().to_string(),
            source,
        })?;
        let metadata: BundleMetadata = serde_json::from_str(&meta_text)?;
        metadata.validate()?;
        Ok(metadata)
    }

    /// Loads `metadata.json` and the referenced executable payload from `dir`.
    ///
    /// # Errors
    ///
    /// Returns [`BundleError`] if either file is missing, unreadable, malformed, or empty.
    pub fn load(dir: impl AsRef<Path>) -> Result<Self, BundleError> {
        let dir = dir.as_ref();
        let metadata = Self::load_metadata(dir)?;

        let exe_path = dir.join(&metadata.executable_file);
        let executable_bytes = fs::read(&exe_path).map_err(|source| BundleError::Io {
            path: exe_path.display().to_string(),
            source,
        })?;
        if executable_bytes.is_empty() {
            return Err(BundleError::EmptyExecutable(exe_path.display().to_string()));
        }

        Ok(Self {
            metadata,
            executable_bytes,
        })
    }

    /// Classifies the loaded payload as a pre-compiled PJRT executable or raw `StableHLO` MLIR.
    #[must_use]
    pub fn executable_kind(&self) -> ExecutableKind {
        classify_executable(&self.metadata.executable_file, &self.executable_bytes)
    }

    /// Loads or compiles the bundle's executable onto `client`.
    ///
    /// Uses `PJRT_Executable_DeserializeAndLoad` for pre-compiled `.pjrt` blobs and falls
    /// back to `PJRT_Client_Compile` (`format = "mlir"`) for raw VHLO `StableHLO` bytecode.
    ///
    /// # Errors
    ///
    /// Returns [`PjrtError`] if deserialization or compilation fails.
    pub fn load_executable(&self, client: &PjrtClient) -> Result<PjrtExecutable, PjrtError> {
        match self.executable_kind() {
            ExecutableKind::PjrtSerialized => client.deserialize_and_load(&self.executable_bytes),
            ExecutableKind::StableHloMlir => {
                client.compile(&self.executable_bytes, ProgramFormat::Mlir)
            }
        }
    }
}

/// Classifies an executable payload by filename extension and magic header bytes.
#[must_use]
pub fn classify_executable(filename: &str, bytes: &[u8]) -> ExecutableKind {
    if bytes.starts_with(MLIR_BYTECODE_MAGIC) {
        return ExecutableKind::StableHloMlir;
    }
    let ext = Path::new(filename)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    if matches!(ext.as_deref(), Some("mlir" | "mlirbc" | "vhlo")) {
        return ExecutableKind::StableHloMlir;
    }
    if bytes.starts_with(b"module ") || bytes.starts_with(b"module{") {
        return ExecutableKind::StableHloMlir;
    }
    ExecutableKind::PjrtSerialized
}
