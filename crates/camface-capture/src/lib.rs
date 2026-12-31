use anyhow::{Context, Result, anyhow};
use camface_core::CameraConfig;
use log::{info, warn};
use std::fs;
use std::path::{Path, PathBuf};
use v4l::buffer::Type;
use v4l::io::mmap::Stream;
use v4l::io::traits::CaptureStream;
use v4l::video::Capture;
use v4l::{Device, Format, FourCC};
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

pub const GATE_W: usize = 80;
pub const GATE_H: usize = 60;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    Yuyv,
    Mjpg,
}

impl PixelFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            PixelFormat::Yuyv => "YUYV",
            PixelFormat::Mjpg => "MJPG",
        }
    }
}

#[derive(Debug, Clone)]
pub struct CameraCandidate {
    pub path: PathBuf,
    pub card_name: String,
    pub is_primary: bool,
}

#[derive(Debug, Clone)]
pub struct ActiveCameraInfo {
    pub path: PathBuf,
    pub card_name: String,
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    pub is_fallback: bool,
}

pub struct RawFrame<'a> {
    pub data: &'a [u8],
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
}

pub struct CameraSession {
    stream: Stream<'static>,
    pub info: ActiveCameraInfo,
}

impl CameraSession {
    /// Open the primary camera (W100) if available, otherwise fall back in order.
    pub fn open_preferred(cfg: &CameraConfig) -> Result<Self> {
        let candidates = discover_candidates(cfg);
        if candidates.is_empty() {
            return Err(anyhow!("no V4L2 video capture devices found"));
        }

        let mut last_err = None;
        for cand in candidates {
            match open_device(&cand, cfg) {
                Ok(sess) => {
                    info!(
                        "opened camera '{}' ({}) format={} {}x{} fallback={}",
                        sess.info.card_name,
                        sess.info.path.display(),
                        sess.info.format.as_str(),
                        sess.info.width,
                        sess.info.height,
                        sess.info.is_fallback
                    );
                    return Ok(sess);
                }
                Err(e) => {
                    warn!(
                        "could not open camera '{}' ({}): {e:#}",
                        cand.card_name,
                        cand.path.display()
                    );
                    last_err = Some(e);
                }
            }
        }

        Err(last_err.unwrap_or_else(|| anyhow!("failed to open any V4L2 camera")))
    }

    /// Check if the primary camera is now present on disk and can be opened.
    pub fn primary_available(cfg: &CameraConfig) -> bool {
        let candidates = discover_candidates(cfg);
        for cand in candidates.into_iter().filter(|c| c.is_primary) {
            if let Ok(dev) = Device::with_path(&cand.path)
                && let Ok(caps) = dev.query_caps()
                && caps
                    .capabilities
                    .contains(v4l::capability::Flags::VIDEO_CAPTURE)
            {
                return true;
            }
        }
        false
    }

    /// Drain stale queued frames? V4L2 mmap keeps 3 buffers; `next()` returns the oldest
    /// ready buffer. Reading and dropping ensures low latency when waking from sleep.
    pub fn next_frame(&mut self) -> Result<RawFrame<'_>> {
        let (data, _meta) = self
            .stream
            .next()
            .context("failed to capture frame from V4L2 stream")?;
        Ok(RawFrame {
            data,
            width: self.info.width,
            height: self.info.height,
            format: self.info.format,
        })
    }
}

fn open_device(cand: &CameraCandidate, cfg: &CameraConfig) -> Result<CameraSession> {
    let dev = Device::with_path(&cand.path)
        .with_context(|| format!("open {}", cand.path.display()))?;
    let caps = dev.query_caps().context("VIDIOC_QUERYCAP failed")?;
    anyhow::ensure!(
        caps.capabilities
            .contains(v4l::capability::Flags::VIDEO_CAPTURE),
        "device is not a video capture node"
    );

    // Prefer YUYV first (zero-decode motion gate), then MJPG (used by HP HD Camera fallback).
    let (fmt, pixel_format) = try_negotiate_format(&dev, cfg.width, cfg.height)?;
    anyhow::ensure!(
        fmt.width == cfg.width && fmt.height == cfg.height,
        "camera negotiated {}x{}, expected {}x{}",
        fmt.width,
        fmt.height,
        cfg.width,
        cfg.height
    );

    // Best-effort frame rate hint (do not fail if camera rejects exact interval).
    let _ = dev.set_params(&v4l::video::capture::Parameters::with_fps(cfg.fps));

    let mut stream = Stream::with_buffers(&dev, Type::VideoCapture, 2)
        .context("failed to start V4L2 mmap stream")?;
    stream.set_timeout(std::time::Duration::from_secs(3));

    Ok(CameraSession {
        stream,
        info: ActiveCameraInfo {
            path: cand.path.clone(),
            card_name: caps.card,
            width: fmt.width,
            height: fmt.height,
            format: pixel_format,
            is_fallback: !cand.is_primary,
        },
    })
}

fn try_negotiate_format(dev: &Device, width: u32, height: u32) -> Result<(Format, PixelFormat)> {
    // If device is already configured to the exact target format (e.g., W100 YUYV 640x480), reuse it.
    if let Ok(cur) = dev.format()
        && cur.width == width
        && cur.height == height
    {
        if &cur.fourcc.repr == b"YUYV" {
            return Ok((cur, PixelFormat::Yuyv));
        }
        if &cur.fourcc.repr == b"MJPG" {
            return Ok((cur, PixelFormat::Mjpg));
        }
    }

    let yuyv = Format::new(width, height, FourCC::new(b"YUYV"));
    let yuyv_err = match dev.set_format(&yuyv) {
        Ok(actual)
            if &actual.fourcc.repr == b"YUYV"
                && actual.width == width
                && actual.height == height =>
        {
            return Ok((actual, PixelFormat::Yuyv));
        }
        Ok(actual) => format!("got {:?} {}x{}", actual.fourcc, actual.width, actual.height),
        Err(e) => e.to_string(),
    };

    let mjpg = Format::new(width, height, FourCC::new(b"MJPG"));
    let mjpg_err = match dev.set_format(&mjpg) {
        Ok(actual)
            if &actual.fourcc.repr == b"MJPG"
                && actual.width == width
                && actual.height == height =>
        {
            return Ok((actual, PixelFormat::Mjpg));
        }
        Ok(actual) => format!("got {:?} {}x{}", actual.fourcc, actual.width, actual.height),
        Err(e) => e.to_string(),
    };

    Err(anyhow!(
        "camera cannot provide {width}x{height} (YUYV: {yuyv_err}; MJPG: {mjpg_err})"
    ))
}

/// Ordered candidate discovery: primary first (by-id path, then card name),
/// followed by configured fallbacks, then any other capture node if allowed.
pub fn discover_candidates(cfg: &CameraConfig) -> Vec<CameraCandidate> {
    let probed = probe_all_video_nodes();
    order_candidates(cfg, probed)
}

fn probe_all_video_nodes() -> Vec<(PathBuf, PathBuf, String)> {
    let mut results = Vec::new();
    let Ok(entries) = fs::read_dir("/dev") else {
        return results;
    };
    let mut video_paths: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("video"))
        })
        .collect();
    video_paths.sort();

    for path in video_paths {
        let Ok(dev) = Device::with_path(&path) else {
            continue;
        };
        let Ok(caps) = dev.query_caps() else {
            continue;
        };
        if !caps
            .capabilities
            .contains(v4l::capability::Flags::VIDEO_CAPTURE)
        {
            continue;
        }
        // Skip metadata-only nodes when driver exposes device_caps (e.g., index1 nodes).
        if !caps.capabilities.contains(v4l::capability::Flags::DEVICE_CAPS)
            || dev_has_capture_format(&dev)
        {
            let canonical = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            results.push((path, canonical, caps.card));
        }
    }
    results
}

fn dev_has_capture_format(dev: &Device) -> bool {
    dev.enum_formats()
        .map(|fmts| !fmts.is_empty())
        .unwrap_or(false)
}

pub fn order_candidates(
    cfg: &CameraConfig,
    probed: Vec<(PathBuf, PathBuf, String)>,
) -> Vec<CameraCandidate> {
    let mut out = Vec::new();
    let mut seen_canon = Vec::<PathBuf>::new();

    let push_unique = |out: &mut Vec<CameraCandidate>,
                       seen: &mut Vec<PathBuf>,
                       path: PathBuf,
                       canon: PathBuf,
                       card_name: String,
                       is_primary: bool| {
        if !seen.contains(&canon) {
            seen.push(canon);
            out.push(CameraCandidate {
                path,
                card_name,
                is_primary,
            });
        }
    };

    let primary_canon = cfg
        .primary_device
        .as_deref()
        .and_then(|p| fs::canonicalize(p).ok());

    // 1. Primary by exact device path (or symlink target).
    if let Some(ref pdev) = cfg.primary_device {
        let ppath = Path::new(pdev);
        if let Some((_, canon, card)) = probed
            .iter()
            .find(|(p, c, _)| p == ppath || primary_canon.as_ref() == Some(c))
        {
            push_unique(
                &mut out,
                &mut seen_canon,
                ppath.to_path_buf(),
                canon.clone(),
                card.clone(),
                true,
            );
        }
    }

    // 2. Primary by card name substring match.
    let pname_lc = cfg.primary_name.to_lowercase();
    for (p, canon, card) in &probed {
        if card.to_lowercase().contains(&pname_lc) {
            push_unique(
                &mut out,
                &mut seen_canon,
                p.clone(),
                canon.clone(),
                card.clone(),
                true,
            );
        }
    }

    // 3. Configured fallback device paths.
    for fdev in &cfg.fallback_devices {
        let fpath = Path::new(fdev);
        let fcanon = fs::canonicalize(fpath).ok();
        if let Some((_, canon, card)) = probed
            .iter()
            .find(|(p, c, _)| p == fpath || fcanon.as_ref() == Some(c))
        {
            push_unique(
                &mut out,
                &mut seen_canon,
                fpath.to_path_buf(),
                canon.clone(),
                card.clone(),
                false,
            );
        }
    }

    // 4. Configured fallback card names.
    for fname in &cfg.fallback_names {
        let flc = fname.to_lowercase();
        for (p, canon, card) in &probed {
            if card.to_lowercase().contains(&flc) {
                push_unique(
                    &mut out,
                    &mut seen_canon,
                    p.clone(),
                    canon.clone(),
                    card.clone(),
                    false,
                );
            }
        }
    }

    // 5. Any remaining capture device.
    if cfg.auto_fallback_any {
        for (p, canon, card) in &probed {
            push_unique(
                &mut out,
                &mut seen_canon,
                p.clone(),
                canon.clone(),
                card.clone(),
                false,
            );
        }
    }

    out
}

/// Reusable, allocation-free frame scratch buffers for a 640x480 stream.
pub struct FrameScratch {
    pub rgb: Vec<u8>,
    pub prev_luma: [u8; GATE_W * GATE_H],
    pub curr_luma: [u8; GATE_W * GATE_H],
    has_prev_luma: bool,
}

impl FrameScratch {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            rgb: vec![0u8; (width as usize) * (height as usize) * 3],
            prev_luma: [0u8; GATE_W * GATE_H],
            curr_luma: [0u8; GATE_W * GATE_H],
            has_prev_luma: false,
        }
    }

    /// Compute 80x60 luma thumbnail directly from YUYV (zero decode) and return MAD vs previous.
    pub fn yuyv_motion_score(&mut self, yuyv: &[u8], width: usize, height: usize) -> f32 {
        sample_yuyv_luma_thumb(yuyv, width, height, &mut self.curr_luma);
        let mad = self.diff_and_swap();
        mad
    }

    /// Compute MAD against previous luma thumbnail from `self.rgb` (used on fallback MJPG).
    pub fn rgb_motion_score(&mut self, width: usize, height: usize) -> f32 {
        sample_rgb_luma_thumb(&self.rgb, width, height, &mut self.curr_luma);
        self.diff_and_swap()
    }

    fn diff_and_swap(&mut self) -> f32 {
        if !self.has_prev_luma {
            self.prev_luma.copy_from_slice(&self.curr_luma);
            self.has_prev_luma = true;
            return f32::MAX; // Always trigger first frame.
        }
        let mut sum: u64 = 0;
        for (&a, &b) in self.curr_luma.iter().zip(self.prev_luma.iter()) {
            sum += a.abs_diff(b) as u64;
        }
        self.prev_luma.copy_from_slice(&self.curr_luma);
        sum as f32 / (GATE_W * GATE_H) as f32
    }

    pub fn reset_motion(&mut self) {
        self.has_prev_luma = false;
    }

    /// Decode a raw frame (YUYV or MJPG) into `self.rgb` (width * height * 3).
    pub fn decode_to_rgb(&mut self, frame: &RawFrame<'_>) -> Result<()> {
        let w = frame.width as usize;
        let h = frame.height as usize;
        let expected = w * h * 3;
        if self.rgb.len() != expected {
            self.rgb.resize(expected, 0);
        }

        match frame.format {
            PixelFormat::Yuyv => {
                yuyv_to_rgb(frame.data, w, h, &mut self.rgb)?;
            }
            PixelFormat::Mjpg => {
                decode_mjpg_to_rgb(frame.data, &mut self.rgb)?;
            }
        }
        Ok(())
    }
}

pub fn sample_yuyv_luma_thumb(
    yuyv: &[u8],
    width: usize,
    height: usize,
    out: &mut [u8; GATE_W * GATE_H],
) {
    let row_bytes = width * 2;
    for gy in 0..GATE_H {
        let sy = (gy * height) / GATE_H;
        let row = &yuyv[sy * row_bytes..(sy + 1) * row_bytes];
        for gx in 0..GATE_W {
            let sx = (gx * width) / GATE_W;
            // In YUYV, pixel sx's luminance byte sits at offset sx * 2.
            out[gy * GATE_W + gx] = row[sx * 2];
        }
    }
}

pub fn sample_rgb_luma_thumb(
    rgb: &[u8],
    width: usize,
    height: usize,
    out: &mut [u8; GATE_W * GATE_H],
) {
    let row_bytes = width * 3;
    for gy in 0..GATE_H {
        let sy = (gy * height) / GATE_H;
        let row = &rgb[sy * row_bytes..(sy + 1) * row_bytes];
        for gx in 0..GATE_W {
            let sx = (gx * width) / GATE_W;
            let o = sx * 3;
            let r = row[o] as u32;
            let g = row[o + 1] as u32;
            let b = row[o + 2] as u32;
            out[gy * GATE_W + gx] = ((77 * r + 150 * g + 29 * b) >> 8) as u8;
        }
    }
}

/// Fast integer BT.601 YUYV 4:2:2 -> RGB24 conversion.
pub fn yuyv_to_rgb(yuyv: &[u8], width: usize, height: usize, out_rgb: &mut [u8]) -> Result<()> {
    let need_in = width * height * 2;
    let need_out = width * height * 3;
    anyhow::ensure!(
        yuyv.len() >= need_in,
        "YUYV buffer too short: {} < {}",
        yuyv.len(),
        need_in
    );
    anyhow::ensure!(
        out_rgb.len() >= need_out,
        "RGB buffer too short: {} < {}",
        out_rgb.len(),
        need_out
    );

    let mut out_idx = 0;
    for chunk in yuyv[..need_in].chunks_exact(4) {
        let y0 = chunk[0] as i32;
        let u = chunk[1] as i32 - 128;
        let y1 = chunk[2] as i32;
        let v = chunk[3] as i32 - 128;

        let r_add = (359 * v) >> 8;
        let g_sub = (88 * u + 183 * v) >> 8;
        let b_add = (454 * u) >> 8;

        out_rgb[out_idx] = (y0 + r_add).clamp(0, 255) as u8;
        out_rgb[out_idx + 1] = (y0 - g_sub).clamp(0, 255) as u8;
        out_rgb[out_idx + 2] = (y0 + b_add).clamp(0, 255) as u8;

        out_rgb[out_idx + 3] = (y1 + r_add).clamp(0, 255) as u8;
        out_rgb[out_idx + 4] = (y1 - g_sub).clamp(0, 255) as u8;
        out_rgb[out_idx + 5] = (y1 + b_add).clamp(0, 255) as u8;

        out_idx += 6;
    }
    Ok(())
}

/// Fast direct fused YUYV 4:2:2 -> letterboxed square SCRFD NCHW tensor normalized to
/// `(pixel - 127.5) / 128.0`. Avoids converting all 640x480 pixels to RGB when no face is found.
/// Returns uniform scale factor (`dst / src`).
pub fn yuyv_to_scrfd_nchw(
    yuyv: &[u8],
    src_w: usize,
    src_h: usize,
    target: usize,
    out_nchw: &mut [f32],
) -> f32 {
    let plane = target * target;
    debug_assert!(out_nchw.len() >= plane * 3);
    out_nchw[..plane * 3].fill(0.0);

    let scale = (target as f32 / src_w as f32).min(target as f32 / src_h as f32);
    let new_w = ((src_w as f32 * scale).round() as usize).clamp(1, target);
    let new_h = ((src_h as f32 * scale).round() as usize).clamp(1, target);
    let inv_scale = 1.0 / scale;
    let inv_norm = 1.0 / 128.0;
    let row_bytes = src_w * 2;

    for dy in 0..new_h {
        let sy = (((dy as f32 + 0.5) * inv_scale) as usize).min(src_h - 1);
        let row = &yuyv[sy * row_bytes..(sy + 1) * row_bytes];
        let dy_off = dy * target;

        for dx in 0..new_w {
            let sx = (((dx as f32 + 0.5) * inv_scale) as usize).min(src_w - 1);
            let pair = (sx & !1) * 2;
            let y = row[sx * 2] as i32;
            let u = row[pair + 1] as i32 - 128;
            let v = row[pair + 3] as i32 - 128;

            let r = (y + ((359 * v) >> 8)).clamp(0, 255) as f32;
            let g = (y - ((88 * u + 183 * v) >> 8)).clamp(0, 255) as f32;
            let b = (y + ((454 * u) >> 8)).clamp(0, 255) as f32;

            let idx = dy_off + dx;
            out_nchw[idx] = (r - 127.5) * inv_norm;
            out_nchw[plane + idx] = (g - 127.5) * inv_norm;
            out_nchw[2 * plane + idx] = (b - 127.5) * inv_norm;
        }
    }

    scale
}

/// Pure-Rust SIMD MJPG decode used only on fallback MJPG cameras (e.g., HP HD Camera).
pub fn decode_mjpg_to_rgb(mjpg: &[u8], out_rgb: &mut [u8]) -> Result<()> {
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(mjpg, options);
    decoder
        .decode_into(out_rgb)
        .map_err(|e| anyhow!("MJPG decode failed: {e:?}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordering_prefers_w100_then_hp_fallback() {
        let mut cfg = CameraConfig::default();
        cfg.primary_device = None;
        cfg.fallback_devices.clear();
        let probed = vec![
            (
                PathBuf::from("/dev/video0"),
                PathBuf::from("/dev/video0"),
                "HP HD Camera: HP HD Camera".into(),
            ),
            (
                PathBuf::from("/dev/video2"),
                PathBuf::from("/dev/video2"),
                "W100: W100".into(),
            ),
            (
                PathBuf::from("/dev/video4"),
                PathBuf::from("/dev/video4"),
                "Other Cam".into(),
            ),
        ];

        let ordered = order_candidates(&cfg, probed);
        assert_eq!(ordered.len(), 3);
        assert!(ordered[0].is_primary);
        assert!(ordered[0].card_name.contains("W100"));
        assert!(!ordered[1].is_primary);
        assert!(ordered[1].card_name.contains("HP HD Camera"));
        assert!(!ordered[2].is_primary);
        assert_eq!(ordered[2].card_name, "Other Cam");
    }

    #[test]
    fn ordering_falls_back_when_w100_missing() {
        let mut cfg = CameraConfig::default();
        cfg.primary_device = None;
        cfg.fallback_devices.clear();
        let probed = vec![(
            PathBuf::from("/dev/video0"),
            PathBuf::from("/dev/video0"),
            "HP HD Camera: HP HD Camera".into(),
        )];
        let ordered = order_candidates(&cfg, probed);
        assert_eq!(ordered.len(), 1);
        assert!(!ordered[0].is_primary);
        assert!(ordered[0].card_name.contains("HP HD Camera"));
    }

    #[test]
    fn yuyv_conversion_and_motion_gate() {
        let (w, h) = (640usize, 480usize);
        // Neutral gray Y=128, U=128, V=128 -> RGB(128, 128, 128)
        let mut yuyv = vec![128u8; w * h * 2];
        let mut scratch = FrameScratch::new(w as u32, h as u32);
        let first = scratch.yuyv_motion_score(&yuyv, w, h);
        assert_eq!(first, f32::MAX);
        let static_score = scratch.yuyv_motion_score(&yuyv, w, h);
        assert_eq!(static_score, 0.0);

        // Brighten all Y pixels by 20 -> MAD == 20
        for i in (0..yuyv.len()).step_by(2) {
            yuyv[i] = 148;
        }
        let moved = scratch.yuyv_motion_score(&yuyv, w, h);
        assert!((moved - 20.0).abs() < 1e-4);

        let mut rgb = vec![0u8; w * h * 3];
        yuyv_to_rgb(&yuyv, w, h, &mut rgb).unwrap();
        assert_eq!(&rgb[..3], &[148, 148, 148]);
    }
}
