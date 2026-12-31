pub mod align;
pub mod quality;
pub mod tracker;

use anyhow::{Result, anyhow};
use jpeg_encoder::{ColorType, Encoder};

/// Letterbox an RGB24 frame into a square `target x target` NCHW tensor normalized for SCRFD:
/// `(pixel - 127.5) / 128.0`. Returns the uniform scale factor applied (`dst / src`).
pub fn letterbox_rgb_to_scrfd_nchw(
    src_rgb: &[u8],
    src_w: usize,
    src_h: usize,
    target: usize,
    out_nchw: &mut [f32],
) -> f32 {
    let plane = target * target;
    debug_assert!(out_nchw.len() >= plane * 3);
    // Fill letterbox padding with 0.0 (equivalent to pixel value 127.5).
    out_nchw[..plane * 3].fill(0.0);

    let scale = (target as f32 / src_w as f32).min(target as f32 / src_h as f32);
    let new_w = ((src_w as f32 * scale).round() as usize).clamp(1, target);
    let new_h = ((src_h as f32 * scale).round() as usize).clamp(1, target);
    let inv_scale = 1.0 / scale;
    let inv_norm = 1.0 / 128.0;

    for dy in 0..new_h {
        let sy = ((dy as f32 + 0.5) * inv_scale - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let fy = sy - y0 as f32;

        for dx in 0..new_w {
            let sx = ((dx as f32 + 0.5) * inv_scale - 0.5).clamp(0.0, (src_w - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let fx = sx - x0 as f32;

            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;

            let i00 = (y0 * src_w + x0) * 3;
            let i10 = (y0 * src_w + x1) * 3;
            let i01 = (y1 * src_w + x0) * 3;
            let i11 = (y1 * src_w + x1) * 3;

            let dst_idx = dy * target + dx;
            for c in 0..3 {
                let px = w00 * src_rgb[i00 + c] as f32
                    + w10 * src_rgb[i10 + c] as f32
                    + w01 * src_rgb[i01 + c] as f32
                    + w11 * src_rgb[i11 + c] as f32;
                out_nchw[c * plane + dst_idx] = (px - 127.5) * inv_norm;
            }
        }
    }

    scale
}

/// Crop a square, symmetrically padded region around `bbox` from an RGB24 frame and bilinearly
/// resize it into a `[3, target, target]` NCHW float tensor with ImageNet normalization
/// (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`) for HSEmotion EfficientNet-B0.
pub fn crop_padded_rgb_to_imagenet_nchw(
    src_rgb: &[u8],
    src_w: usize,
    src_h: usize,
    bbox: [f32; 4],
    padding: f32,
    target: usize,
    out_nchw: &mut [f32],
) {
    let plane = target * target;
    debug_assert!(out_nchw.len() >= plane * 3);
    if src_w == 0 || src_h == 0 || target == 0 {
        out_nchw[..plane * 3].fill(0.0);
        return;
    }

    let bw = (bbox[2] - bbox[0]).max(1.0);
    let bh = (bbox[3] - bbox[1]).max(1.0);
    let cx = (bbox[0] + bbox[2]) * 0.5;
    let cy = (bbox[1] + bbox[3]) * 0.5;
    let side = bw.max(bh) * (1.0 + padding.max(0.0) * 2.0);
    let half = side * 0.5;

    let x_start = cx - half;
    let y_start = cy - half;
    let step = side / target as f32;
    let max_x = (src_w - 1) as f32;
    let max_y = (src_h - 1) as f32;

    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const INV_STD: [f32; 3] = [1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225];
    let inv_255 = 1.0 / 255.0;

    for dy in 0..target {
        let sy = (y_start + (dy as f32 + 0.5) * step).clamp(0.0, max_y);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let fy = sy - y0 as f32;
        let dy_off = dy * target;

        for dx in 0..target {
            let sx = (x_start + (dx as f32 + 0.5) * step).clamp(0.0, max_x);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let fx = sx - x0 as f32;

            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;

            let i00 = (y0 * src_w + x0) * 3;
            let i10 = (y0 * src_w + x1) * 3;
            let i01 = (y1 * src_w + x0) * 3;
            let i11 = (y1 * src_w + x1) * 3;

            let dst = dy_off + dx;
            for c in 0..3 {
                let px = w00 * src_rgb[i00 + c] as f32
                    + w10 * src_rgb[i10 + c] as f32
                    + w01 * src_rgb[i01 + c] as f32
                    + w11 * src_rgb[i11 + c] as f32;
                out_nchw[c * plane + dst] = (px * inv_255 - MEAN[c]) * INV_STD[c];
            }
        }
    }
}

/// Encode an RGB24 buffer to JPEG bytes in memory (pure Rust, zero C deps).
pub fn encode_rgb_jpeg(rgb: &[u8], width: u16, height: u16, quality: u8) -> Result<Vec<u8>> {
    let mut buf = Vec::with_capacity((width as usize * height as usize) / 6);
    let encoder = Encoder::new(&mut buf, quality);
    encoder
        .encode(rgb, width, height, ColorType::Rgb)
        .map_err(|e| anyhow!("JPEG encode failed: {e}"))?;
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padded_imagenet_crop_clamps_and_normalizes() {
        let (w, h) = (64usize, 64usize);
        // Constant pixel value 255 -> (1.0 - mean) / std
        let rgb = vec![255u8; w * h * 3];
        let mut out = vec![0.0f32; 3 * 32 * 32];
        crop_padded_rgb_to_imagenet_nchw(&rgb, w, h, [-5.0, -5.0, 20.0, 20.0], 0.15, 32, &mut out);
        let plane = 32 * 32;
        assert!((out[0] - (1.0 - 0.485) / 0.229).abs() < 1e-4);
        assert!((out[plane] - (1.0 - 0.456) / 0.224).abs() < 1e-4);
        assert!((out[2 * plane] - (1.0 - 0.406) / 0.225).abs() < 1e-4);
        assert!(out.iter().all(|v| v.is_finite()));
    }
}
