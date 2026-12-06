//! Python-free native Rust inference runtime for `WeDetect` XLA PJRT bundles.
//!
//! This crate dynamically loads an `OpenXLA` PJRT plugin shared library (CPU, CUDA, or TPU),
//! deserializes pre-compiled `executable.pjrt` bundles or compiles raw VHLO `StableHLO` bytecode
//! directly via the PJRT C API, and executes `WeDetect`, WeDetect-Uni, and WeDetect-Anything
//! detection pipelines without a Python interpreter or JAX runtime.

pub mod bundle;
mod ffi;
pub mod pjrt;
pub mod postprocess;
pub mod preprocess;
pub mod visualize;
pub mod vocab;
