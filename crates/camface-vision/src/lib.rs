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

/// Encode an RGB24 buffer to JPEG bytes in memory (pure Rust, zero C deps).
pub fn encode_rgb_jpeg(rgb: &[u8], width: u16, height: u16, quality: u8) -> Result<Vec<u8>> {
    let mut buf = Vec::with_capacity((width as usize * height as usize) / 6);
    let encoder = Encoder::new(&mut buf, quality);
    encoder
        .encode(rgb, width, height, ColorType::Rgb)
        .map_err(|e| anyhow!("JPEG encode failed: {e}"))?;
    Ok(buf)
}
