//! Bounding-box visualization and PNG/JPEG image saving with zero external font dependencies.

use std::fs;
use std::path::Path;

use image::{Rgb, RgbImage};
use thiserror::Error;

use crate::postprocess::{Detection, Proposal};

/// High-contrast 16-color RGB palette for class-indexed bounding boxes.
const PALETTE: [[u8; 3]; 16] = [
    [230, 57, 70],
    [29, 132, 181],
    [42, 157, 143],
    [233, 196, 106],
    [244, 162, 97],
    [131, 56, 236],
    [255, 0, 110],
    [58, 134, 255],
    [6, 214, 160],
    [255, 190, 11],
    [251, 86, 7],
    [17, 138, 178],
    [155, 93, 229],
    [241, 91, 181],
    [0, 187, 249],
    [0, 245, 212],
];

/// Errors encountered when saving annotated visualization images.
#[derive(Debug, Error)]
pub enum VisualizeError {
    /// Failed to create output parent directory.
    #[error("failed to create output directory `{path}`: {source}")]
    Io {
        path: String,
        source: std::io::Error,
    },

    /// Failed to encode and write output PNG/JPEG image.
    #[error("failed to save image `{path}`: {source}")]
    Image {
        path: String,
        source: image::ImageError,
    },
}

/// Deterministic color lookup for a class or proposal index.
#[must_use]
pub fn class_color(class_id: usize) -> Rgb<u8> {
    Rgb(PALETTE[class_id % PALETTE.len()])
}

/// Draws a clamped hollow rectangle of border thickness `line_width` onto `img`.
pub fn draw_rect(img: &mut RgbImage, bbox: [f32; 4], color: Rgb<u8>, line_width: u32) {
    let w = img.width();
    let h = img.height();
    if w == 0 || h == 0 || line_width == 0 {
        return;
    }

    let x1 = (bbox[0].round().clamp(0.0, (w - 1) as f32)) as u32;
    let y1 = (bbox[1].round().clamp(0.0, (h - 1) as f32)) as u32;
    let x2 = (bbox[2].round().clamp(0.0, (w - 1) as f32)) as u32;
    let y2 = (bbox[3].round().clamp(0.0, (h - 1) as f32)) as u32;
    if x2 <= x1 || y2 <= y1 {
        return;
    }

    let lw = line_width.min((x2 - x1) / 2 + 1).min((y2 - y1) / 2 + 1);
    for t in 0..lw {
        let top_y = (y1 + t).min(h - 1);
        let bot_y = y2.saturating_sub(t).min(h - 1);
        for x in x1..=x2 {
            img.put_pixel(x, top_y, color);
            img.put_pixel(x, bot_y, color);
        }
        let left_x = (x1 + t).min(w - 1);
        let right_x = x2.saturating_sub(t).min(w - 1);
        for y in y1..=y2 {
            img.put_pixel(left_x, y, color);
            img.put_pixel(right_x, y, color);
        }
    }
}

fn fill_rect(img: &mut RgbImage, x1: u32, y1: u32, x2: u32, y2: u32, color: Rgb<u8>) {
    let w = img.width();
    let h = img.height();
    if w == 0 || h == 0 {
        return;
    }
    let rx1 = x1.min(w - 1);
    let ry1 = y1.min(h - 1);
    let rx2 = x2.min(w - 1);
    let ry2 = y2.min(h - 1);
    for y in ry1..=ry2 {
        for x in rx1..=rx2 {
            img.put_pixel(x, y, color);
        }
    }
}

/// Minimal 5x7 ASCII bitmap glyph lookup (uppercase/digits/punctuation) for crisp label tags
/// without external font files.
fn ascii_glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x06, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '#' => [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        _ => [0x00; 7],
    }
}

fn draw_ascii_tag(img: &mut RgbImage, origin_x: u32, origin_y: u32, text: &str, bg: Rgb<u8>) {
    let w = img.width();
    let h = img.height();
    if w == 0 || h == 0 || text.is_empty() {
        return;
    }

    let char_count = text.chars().count() as u32;
    let pad = 2u32;
    let tag_w = char_count.saturating_mul(6).saturating_add(pad * 2);
    let tag_h = 7 + pad * 2;
    let tag_y = origin_y.saturating_sub(tag_h);
    let tag_x = origin_x.min(w.saturating_sub(1));

    fill_rect(
        img,
        tag_x,
        tag_y,
        tag_x.saturating_add(tag_w),
        tag_y.saturating_add(tag_h),
        bg,
    );

    let fg = Rgb([255, 255, 255]);
    for (idx, ch) in text.chars().enumerate() {
        let glyph = ascii_glyph_5x7(ch);
        let gx = tag_x + pad + (idx as u32) * 6;
        let gy = tag_y + pad;
        for (row, &bits) in glyph.iter().enumerate() {
            let py = gy + row as u32;
            if py >= h {
                continue;
            }
            for col in 0..5u32 {
                if (bits >> (4 - col)) & 1 != 0 {
                    let px = gx + col;
                    if px < w {
                        img.put_pixel(px, py, fg);
                    }
                }
            }
        }
    }
}

/// Draws detection boxes and ASCII label tags onto `img`.
///
/// If a detection's label contains non-ASCII characters (for example Chinese open-world labels),
/// the rendered pixel tag gracefully falls back to `#<class_id> <score>` while JSON output
/// preserves the full UTF-8 label.
pub fn draw_detections(img: &mut RgbImage, detections: &[Detection], line_width: u32) {
    let w = img.width();
    let h = img.height();
    if w == 0 || h == 0 {
        return;
    }
    for det in detections {
        let color = class_color(det.class_id);
        draw_rect(img, det.bbox, color, line_width);
        let tag = match det.label.as_deref() {
            Some(lbl) if !lbl.is_empty() && lbl.is_ascii() => {
                format!("{lbl} {:.2}", det.score)
            }
            _ => format!("#{} {:.2}", det.class_id, det.score),
        };
        let x1 = det.bbox[0].round().clamp(0.0, (w - 1) as f32) as u32;
        let y1 = det.bbox[1].round().clamp(0.0, (h - 1) as f32) as u32;
        draw_ascii_tag(img, x1, y1, &tag, color);
    }
}

/// Draws class-agnostic proposal boxes and objectness scores onto `img`.
pub fn draw_proposals(img: &mut RgbImage, proposals: &[Proposal], line_width: u32) {
    let w = img.width();
    let h = img.height();
    if w == 0 || h == 0 {
        return;
    }
    for (idx, prop) in proposals.iter().enumerate() {
        let color = class_color(idx);
        draw_rect(img, prop.bbox, color, line_width);
        let tag = format!("P{idx} {:.2}", prop.score);
        let x1 = prop.bbox[0].round().clamp(0.0, (w - 1) as f32) as u32;
        let y1 = prop.bbox[1].round().clamp(0.0, (h - 1) as f32) as u32;
        draw_ascii_tag(img, x1, y1, &tag, color);
    }
}

/// Saves an RGB image to disk as PNG or JPEG (inferred from extension), creating parent
/// directories if needed.
///
/// # Errors
///
/// Returns [`VisualizeError`] if creating parent directories or encoding the image fails.
pub fn save_rgb_image(img: &RgbImage, path: impl AsRef<Path>) -> Result<(), VisualizeError> {
    let path = path.as_ref();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| VisualizeError::Io {
            path: parent.display().to_string(),
            source,
        })?;
    }
    img.save(path).map_err(|source| VisualizeError::Image {
        path: path.display().to_string(),
        source,
    })
}
