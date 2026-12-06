//! `WeDetect` image loading, RGB/255.0 letterboxing, and float dtype byte conversion.

use std::path::Path;

use half::slice::HalfFloatSliceExt;
use half::{bf16, f16};
use image::RgbImage;
use image::imageops::FilterType;
use thiserror::Error;

use crate::bundle::Dtype;

/// Constant RGB pad value (`114`) used by `WeDetect` / YOLO-World letterbox resizing.
pub const LETTERBOX_PAD_U8: u8 = 114;

/// Normalized RGB/255.0 pad value (`114.0 / 255.0`) for `WeDetect` letterbox canvas fill.
pub const LETTERBOX_PAD_F32: f32 = (LETTERBOX_PAD_U8 as f32) / 255.0;

const SIMD_CHUNK: usize = 1024;

/// Errors returned by image decoding, letterboxing, or tensor dtype conversion.
#[derive(Debug, Error)]
pub enum PreprocessError {
    /// Failed to open or decode an input image file.
    #[error("image I/O error for `{path}`: {source}")]
    Image {
        /// Path of the image file.
        path: String,
        /// Underlying `image` crate error.
        source: image::ImageError,
    },

    /// Input or target dimensions were zero.
    #[error(
        "invalid image or target dimensions: orig={orig_w}x{orig_h}, target={target_w}x{target_h}"
    )]
    InvalidDimensions {
        orig_w: usize,
        orig_h: usize,
        target_w: usize,
        target_h: usize,
    },

    /// Dtype conversion was requested for a non-floating-point tensor dtype.
    #[error("expected floating-point dtype (float16, bfloat16, or float32), got {0}")]
    UnsupportedFloatDtype(Dtype),

    /// Byte buffer length was not divisible by the element byte width.
    #[error("byte buffer length {len} is not a multiple of {elem_size} bytes for {dtype}")]
    UnalignedByteBuffer {
        dtype: Dtype,
        elem_size: usize,
        len: usize,
    },

    /// Destination slice length did not match the expected element or byte count.
    #[error("buffer length mismatch: expected {expected}, got {actual}")]
    BufferLengthMismatch { expected: usize, actual: usize },
}

/// Geometric mapping recorded during letterboxing for exact box rescaling back to
/// original image coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LetterboxInfo {
    /// Original image width in pixels.
    pub orig_width: usize,
    /// Original image height in pixels.
    pub orig_height: usize,
    /// Target letterbox canvas width in pixels.
    pub target_width: usize,
    /// Target letterbox canvas height in pixels.
    pub target_height: usize,
    /// Uniform resize scale factor `min(target_w / orig_w, target_h / orig_h)`.
    pub ratio: f32,
    /// Horizontal letterbox padding offset `(target_w - resized_w) / 2.0`.
    pub offset_x: f32,
    /// Vertical letterbox padding offset `(target_h - resized_h) / 2.0`.
    pub offset_y: f32,
}

/// Preprocessed NHWC RGB `f32` image tensor normalized to `[0.0, 1.0]` (`RGB / 255.0`).
#[derive(Debug, Clone, PartialEq)]
pub struct LetterboxedImage {
    /// Target canvas height in pixels.
    pub height: usize,
    /// Target canvas width in pixels.
    pub width: usize,
    /// Dense NHWC `[1, height, width, 3]` normalized `f32` data.
    pub data: Vec<f32>,
    /// Geometric parameters needed to map predicted boxes back to original coordinates.
    pub info: LetterboxInfo,
}

impl LetterboxedImage {
    /// Packs the NHWC `f32` image data into native-endian bytes for `dtype`
    /// (`float32`, `float16`, or `bfloat16`).
    ///
    /// # Errors
    ///
    /// Returns [`PreprocessError::UnsupportedFloatDtype`] if `dtype` is not floating-point.
    pub fn pack_nhwc_bytes(&self, dtype: Dtype) -> Result<Vec<u8>, PreprocessError> {
        f32_to_dtype_bytes(&self.data, dtype)
    }
}

/// Loads a PNG or JPEG image from disk as an 8-bit RGB image.
///
/// # Errors
///
/// Returns [`PreprocessError::Image`] if the file cannot be opened or decoded.
pub fn load_rgb_image(path: impl AsRef<Path>) -> Result<RgbImage, PreprocessError> {
    let path = path.as_ref();
    let img = image::open(path)
        .map_err(|source| PreprocessError::Image {
            path: path.display().to_string(),
            source,
        })?
        .to_rgb8();
    Ok(img)
}

/// Applies `WeDetect` aspect-ratio-preserving bilinear letterbox resizing with
/// constant RGB `(114, 114, 114)` padding and normalizes pixels to `RGB / 255.0`.
///
/// Matches `deploy/test_coco_pytorch.py` and `wedetect_anything/infer_anything.py`
/// (`scale_up = true`, no `ImageNet` mean/std subtraction).
///
/// # Errors
///
/// Returns [`PreprocessError::InvalidDimensions`] if either the source image or target
/// dimensions are zero.
pub fn letterbox_rgb(
    img: &RgbImage,
    target_height: usize,
    target_width: usize,
) -> Result<LetterboxedImage, PreprocessError> {
    let orig_w = img.width() as usize;
    let orig_h = img.height() as usize;
    if orig_w == 0 || orig_h == 0 || target_width == 0 || target_height == 0 {
        return Err(PreprocessError::InvalidDimensions {
            orig_w,
            orig_h,
            target_w: target_width,
            target_h: target_height,
        });
    }

    let ratio = (target_width as f32 / orig_w as f32).min(target_height as f32 / orig_h as f32);
    let new_w = ((orig_w as f32) * ratio)
        .round()
        .clamp(1.0, target_width as f32) as usize;
    let new_h = ((orig_h as f32) * ratio)
        .round()
        .clamp(1.0, target_height as f32) as usize;

    let dw = target_width - new_w;
    let dh = target_height - new_h;
    let left = dw / 2;
    let top = dh / 2;
    let offset_x = (dw as f32) / 2.0;
    let offset_y = (dh as f32) / 2.0;

    let resized_owned;
    let src: &RgbImage = if new_w == orig_w && new_h == orig_h {
        img
    } else {
        resized_owned =
            image::imageops::resize(img, new_w as u32, new_h as u32, FilterType::Triangle);
        &resized_owned
    };

    let mut data = vec![LETTERBOX_PAD_F32; target_height * target_width * 3];
    let raw_pixels = src.as_raw();
    let inv_255 = 1.0_f32 / 255.0_f32;
    for y in 0..new_h {
        let src_row = &raw_pixels[y * new_w * 3..(y + 1) * new_w * 3];
        let dst_start = ((top + y) * target_width + left) * 3;
        let dst_row = &mut data[dst_start..dst_start + new_w * 3];
        for (dst_val, &src_u8) in dst_row.iter_mut().zip(src_row.iter()) {
            *dst_val = f32::from(src_u8) * inv_255;
        }
    }

    Ok(LetterboxedImage {
        height: target_height,
        width: target_width,
        data,
        info: LetterboxInfo {
            orig_width: orig_w,
            orig_height: orig_h,
            target_width,
            target_height,
            ratio,
            offset_x,
            offset_y,
        },
    })
}

/// Converts `f32` values into native-endian bytes for floating-point `dtype`,
/// writing directly into caller-supplied `dst` without allocating.
///
/// # Errors
///
/// Returns [`PreprocessError::UnsupportedFloatDtype`] if `dtype` is not `float16`,
/// `bfloat16`, or `float32`, or [`PreprocessError::BufferLengthMismatch`] if `dst.len()`
/// does not equal `src.len() * dtype.byte_size()`.
pub fn f32_to_dtype_bytes_into(
    src: &[f32],
    dtype: Dtype,
    dst: &mut [u8],
) -> Result<(), PreprocessError> {
    if !dtype.is_float() {
        return Err(PreprocessError::UnsupportedFloatDtype(dtype));
    }
    let expected = src.len() * dtype.byte_size();
    if dst.len() != expected {
        return Err(PreprocessError::BufferLengthMismatch {
            expected,
            actual: dst.len(),
        });
    }
    match dtype {
        Dtype::Float16 => {
            let mut tmp = [f16::ZERO; SIMD_CHUNK];
            for (src_chunk, dst_chunk) in src.chunks(SIMD_CHUNK).zip(dst.chunks_mut(SIMD_CHUNK * 2))
            {
                let halfs = &mut tmp[..src_chunk.len()];
                halfs.convert_from_f32_slice(src_chunk);
                for (&h, out) in halfs.iter().zip(dst_chunk.chunks_exact_mut(2)) {
                    out.copy_from_slice(&h.to_ne_bytes());
                }
            }
        }
        Dtype::BFloat16 => {
            let mut tmp = [bf16::ZERO; SIMD_CHUNK];
            for (src_chunk, dst_chunk) in src.chunks(SIMD_CHUNK).zip(dst.chunks_mut(SIMD_CHUNK * 2))
            {
                let halfs = &mut tmp[..src_chunk.len()];
                halfs.convert_from_f32_slice(src_chunk);
                for (&h, out) in halfs.iter().zip(dst_chunk.chunks_exact_mut(2)) {
                    out.copy_from_slice(&h.to_ne_bytes());
                }
            }
        }
        Dtype::Float32 => {
            for (&v, chunk) in src.iter().zip(dst.chunks_exact_mut(4)) {
                chunk.copy_from_slice(&v.to_ne_bytes());
            }
        }
        _ => return Err(PreprocessError::UnsupportedFloatDtype(dtype)),
    }
    Ok(())
}

/// Converts `f32` values into native-endian bytes for floating-point `dtype`.
///
/// # Errors
///
/// Returns [`PreprocessError::UnsupportedFloatDtype`] if `dtype` is not floating-point.
pub fn f32_to_dtype_bytes(src: &[f32], dtype: Dtype) -> Result<Vec<u8>, PreprocessError> {
    if !dtype.is_float() {
        return Err(PreprocessError::UnsupportedFloatDtype(dtype));
    }
    let mut out = vec![0u8; src.len() * dtype.byte_size()];
    f32_to_dtype_bytes_into(src, dtype, &mut out)?;
    Ok(out)
}

/// Converts native-endian bytes of floating-point `dtype` into `f32` values,
/// writing directly into caller-supplied `dst` without allocating.
///
/// # Errors
///
/// Returns [`PreprocessError`] if `dtype` is not floating-point, `src.len()` is not
/// divisible by `dtype.byte_size()`, or `dst.len()` mismatches `src.len() / dtype.byte_size()`.
pub fn dtype_bytes_to_f32_into(
    src: &[u8],
    dtype: Dtype,
    dst: &mut [f32],
) -> Result<(), PreprocessError> {
    if !dtype.is_float() {
        return Err(PreprocessError::UnsupportedFloatDtype(dtype));
    }
    let elem_size = dtype.byte_size();
    if src.len() % elem_size != 0 {
        return Err(PreprocessError::UnalignedByteBuffer {
            dtype,
            elem_size,
            len: src.len(),
        });
    }
    let expected = src.len() / elem_size;
    if dst.len() != expected {
        return Err(PreprocessError::BufferLengthMismatch {
            expected,
            actual: dst.len(),
        });
    }

    match dtype {
        Dtype::Float16 => {
            let mut tmp = [f16::ZERO; SIMD_CHUNK];
            for (src_chunk, dst_chunk) in src.chunks(SIMD_CHUNK * 2).zip(dst.chunks_mut(SIMD_CHUNK))
            {
                let halfs = &mut tmp[..dst_chunk.len()];
                for (bytes, h) in src_chunk.chunks_exact(2).zip(halfs.iter_mut()) {
                    *h = f16::from_ne_bytes([bytes[0], bytes[1]]);
                }
                halfs.convert_to_f32_slice(dst_chunk);
            }
        }
        Dtype::BFloat16 => {
            let mut tmp = [bf16::ZERO; SIMD_CHUNK];
            for (src_chunk, dst_chunk) in src.chunks(SIMD_CHUNK * 2).zip(dst.chunks_mut(SIMD_CHUNK))
            {
                let halfs = &mut tmp[..dst_chunk.len()];
                for (bytes, h) in src_chunk.chunks_exact(2).zip(halfs.iter_mut()) {
                    *h = bf16::from_ne_bytes([bytes[0], bytes[1]]);
                }
                halfs.convert_to_f32_slice(dst_chunk);
            }
        }
        Dtype::Float32 => {
            for (chunk, out) in src.chunks_exact(4).zip(dst.iter_mut()) {
                *out = f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        _ => return Err(PreprocessError::UnsupportedFloatDtype(dtype)),
    }
    Ok(())
}

/// Converts native-endian bytes of floating-point `dtype` into a `Vec<f32>`.
///
/// # Errors
///
/// Returns [`PreprocessError`] if `dtype` is not floating-point or `src.len()` is unaligned.
pub fn dtype_bytes_to_f32(src: &[u8], dtype: Dtype) -> Result<Vec<f32>, PreprocessError> {
    if !dtype.is_float() {
        return Err(PreprocessError::UnsupportedFloatDtype(dtype));
    }
    let elem_size = dtype.byte_size();
    if src.len() % elem_size != 0 {
        return Err(PreprocessError::UnalignedByteBuffer {
            dtype,
            elem_size,
            len: src.len(),
        });
    }
    let mut out = vec![0.0_f32; src.len() / elem_size];
    dtype_bytes_to_f32_into(src, dtype, &mut out)?;
    Ok(out)
}
