use anyhow::{Context, Result, anyhow};
use camface_core::{EmotionConfig, FaceDetection, InferenceConfig, l2_normalize};
use log::info;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;

const SCRFD_STRIDES: [usize; 3] = [8, 16, 32];
const SCRFD_ANCHORS_PER_CELL: usize = 2;

/// Initialize the dynamic ONNX Runtime shared library once per process.
pub fn init_ort(dylib_path: &Path) -> Result<()> {
    anyhow::ensure!(
        dylib_path.exists(),
        "ONNX Runtime library not found at {}",
        dylib_path.display()
    );
    let _ = ort::init_from(dylib_path)
        .with_context(|| format!("failed to load {}", dylib_path.display()))?
        .with_name("camface")
        .commit();
    Ok(())
}

pub fn file_sha256_hex(path: &Path) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

fn build_session(model_path: &Path, threads: usize, mem_arena: bool) -> Result<Session> {
    anyhow::ensure!(
        model_path.exists(),
        "model file not found: {}",
        model_path.display()
    );
    // Debian/Kali's packaged libonnxruntime1.23 prints ~125 KB of harmless duplicate
    // "Schema error: Trying to register schema..." lines directly to fd 2 on first session init.
    let _silence = StderrSilencer::new();
    let builder = Session::builder()
        .context("failed to create ORT SessionBuilder")?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .context("failed to set optimization level")?
        .with_intra_threads(threads)
        .context("failed to set intra-op threads")?
        .with_inter_threads(1)
        .context("failed to set inter-op threads")?
        .with_memory_pattern(mem_arena)
        .context("failed to set memory pattern")?
        .with_config_entry("session.intra_op.allow_spinning", "0")
        .context("failed to disable intra-op spinning")?
        .with_config_entry("session.inter_op.allow_spinning", "0")
        .context("failed to disable inter-op spinning")?;
    let session = builder
        .commit_from_file(model_path)
        .with_context(|| format!("failed to load ONNX model {}", model_path.display()))?;
    Ok(session)
}

#[cfg(unix)]
struct StderrSilencer {
    saved_fd: i32,
}

#[cfg(unix)]
impl StderrSilencer {
    fn new() -> Option<Self> {
        use std::io::Write;
        use std::os::unix::io::AsRawFd;

        unsafe extern "C" {
            fn dup(oldfd: i32) -> i32;
            fn dup2(oldfd: i32, newfd: i32) -> i32;
            fn close(fd: i32) -> i32;
        }

        let _ = std::io::stderr().flush();
        let dev_null = fs::OpenOptions::new().write(true).open("/dev/null").ok()?;
        unsafe {
            let saved = dup(2);
            if saved < 0 {
                return None;
            }
            if dup2(dev_null.as_raw_fd(), 2) < 0 {
                close(saved);
                return None;
            }
            Some(Self { saved_fd: saved })
        }
    }
}

#[cfg(unix)]
impl Drop for StderrSilencer {
    fn drop(&mut self) {
        use std::io::Write;
        unsafe extern "C" {
            fn dup2(oldfd: i32, newfd: i32) -> i32;
            fn close(fd: i32) -> i32;
        }
        let _ = std::io::stderr().flush();
        unsafe {
            dup2(self.saved_fd, 2);
            close(self.saved_fd);
        }
    }
}

#[cfg(not(unix))]
struct StderrSilencer;

#[cfg(not(unix))]
impl StderrSilencer {
    fn new() -> Option<Self> {
        None
    }
}

pub struct ScrfdDetector {
    session: Session,
    input_name: String,
    pub input_size: usize,
    pub score_threshold: f32,
    pub nms_threshold: f32,
}

impl ScrfdDetector {
    pub fn load(cfg: &InferenceConfig) -> Result<Self> {
        let session = build_session(&cfg.detector_model, cfg.threads, cfg.mem_arena)?;
        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .ok_or_else(|| anyhow!("detector model has no inputs"))?;
        anyhow::ensure!(
            cfg.detector_input_size % 32 == 0,
            "detector_input_size must be a multiple of 32"
        );
        info!(
            "loaded SCRFD detector {} (input={}, size={}, outputs={})",
            cfg.detector_model.display(),
            input_name,
            cfg.detector_input_size,
            session.outputs().len()
        );
        Ok(Self {
            session,
            input_name,
            input_size: cfg.detector_input_size as usize,
            score_threshold: cfg.det_score_threshold,
            nms_threshold: cfg.det_nms_threshold,
        })
    }

    /// Run detection on a `[1, 3, input_size, input_size]` NCHW float tensor normalized
    /// with `(x - 127.5) / 128.0`. Coordinates are mapped back using `scale` and clipped
    /// to `[src_w, src_h]`.
    pub fn detect(
        &mut self,
        nchw: &[f32],
        scale: f32,
        src_w: u32,
        src_h: u32,
    ) -> Result<Vec<FaceDetection>> {
        let s = self.input_size;
        let shape = [1usize, 3, s, s];
        let tensor = TensorRef::from_array_view((shape, nchw))
            .context("failed to build SCRFD input tensor")?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => tensor])
            .context("SCRFD inference failed")?;

        // Extract raw flat (rows, cols, data) triples for stride-agnostic matching.
        let mut owned: Vec<(usize, usize, Vec<f32>)> = Vec::with_capacity(outputs.len());
        for (_name, val) in outputs.iter() {
            let (dims, data) = val
                .try_extract_tensor::<f32>()
                .context("unexpected non-f32 SCRFD output tensor")?;
            let (rows, cols) = match dims.len() {
                2 => (dims[0].max(0) as usize, dims[1].max(0) as usize),
                3 => (dims[1].max(0) as usize, dims[2].max(0) as usize),
                _ => continue,
            };
            owned.push((rows, cols, data.to_vec()));
        }
        let blobs: Vec<(usize, usize, &[f32])> = owned
            .iter()
            .map(|(r, c, d)| (*r, *c, d.as_slice()))
            .collect();

        let dets = decode_scrfd_outputs(
            &blobs,
            s,
            scale,
            src_w as f32,
            src_h as f32,
            self.score_threshold,
            self.nms_threshold,
        )?;
        Ok(dets)
    }
}

/// Pure-Rust SCRFD decoder + greedy NMS (matches output heads by `(rows, cols)` so both
/// `det_2.5g.onnx` and `det_500m.onnx` work identically).
pub fn decode_scrfd_outputs(
    blobs: &[(usize, usize, &[f32])],
    input_size: usize,
    scale: f32,
    src_w: f32,
    src_h: f32,
    score_threshold: f32,
    nms_threshold: f32,
) -> Result<Vec<FaceDetection>> {
    let inv_scale = 1.0 / scale.max(1e-6);
    let mut candidates = Vec::new();

    for &stride in &SCRFD_STRIDES {
        let fh = input_size / stride;
        let fw = input_size / stride;
        let expected_rows = fh * fw * SCRFD_ANCHORS_PER_CELL;

        let scores = blobs
            .iter()
            .find(|(r, c, _)| *r == expected_rows && *c == 1)
            .map(|b| b.2)
            .ok_or_else(|| anyhow!("missing SCRFD score tensor for stride {stride} ({expected_rows}x1)"))?;
        let bboxes = blobs
            .iter()
            .find(|(r, c, _)| *r == expected_rows && *c == 4)
            .map(|b| b.2)
            .ok_or_else(|| anyhow!("missing SCRFD bbox tensor for stride {stride} ({expected_rows}x4)"))?;
        let kpss = blobs
            .iter()
            .find(|(r, c, _)| *r == expected_rows && *c == 10)
            .map(|b| b.2)
            .ok_or_else(|| anyhow!("missing SCRFD kps tensor for stride {stride} ({expected_rows}x10)"))?;

        let stride_f = stride as f32;
        for row in 0..fh {
            let cy = row as f32 * stride_f;
            for col in 0..fw {
                let cx = col as f32 * stride_f;
                for a in 0..SCRFD_ANCHORS_PER_CELL {
                    let idx = (row * fw + col) * SCRFD_ANCHORS_PER_CELL + a;
                    let score = scores[idx];
                    if score < score_threshold {
                        continue;
                    }
                    let b = idx * 4;
                    let x1 = ((cx - bboxes[b] * stride_f) * inv_scale).clamp(0.0, src_w);
                    let y1 = ((cy - bboxes[b + 1] * stride_f) * inv_scale).clamp(0.0, src_h);
                    let x2 = ((cx + bboxes[b + 2] * stride_f) * inv_scale).clamp(0.0, src_w);
                    let y2 = ((cy + bboxes[b + 3] * stride_f) * inv_scale).clamp(0.0, src_h);
                    if x2 <= x1 + 1.0 || y2 <= y1 + 1.0 {
                        continue;
                    }
                    let k = idx * 10;
                    let mut landmarks = [[0.0f32; 2]; 5];
                    for p in 0..5 {
                        landmarks[p] = [
                            ((cx + kpss[k + p * 2] * stride_f) * inv_scale).clamp(0.0, src_w),
                            ((cy + kpss[k + p * 2 + 1] * stride_f) * inv_scale).clamp(0.0, src_h),
                        ];
                    }
                    candidates.push(FaceDetection {
                        bbox: [x1, y1, x2, y2],
                        landmarks,
                        score,
                    });
                }
            }
        }
    }

    Ok(nms(candidates, nms_threshold))
}

fn nms(mut dets: Vec<FaceDetection>, iou_threshold: f32) -> Vec<FaceDetection> {
    dets.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
    let mut keep = Vec::with_capacity(dets.len().min(8));
    for cand in dets {
        let suppressed = keep
            .iter()
            .any(|k: &FaceDetection| iou(k.bbox, cand.bbox) > iou_threshold);
        if !suppressed {
            keep.push(cand);
        }
    }
    keep
}

fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = a[2].min(b[2]);
    let y2 = a[3].min(b[3]);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 1e-6 { 0.0 } else { inter / union }
}

pub struct EdgeFaceEmbedder {
    session: Session,
    input_name: String,
    pub input_size: usize,
    pub dim: usize,
    pub model_id: String,
    pub sha256: String,
}

impl EdgeFaceEmbedder {
    pub fn load(cfg: &InferenceConfig) -> Result<Self> {
        let sha256 = file_sha256_hex(&cfg.embedder_model)?;
        let session = build_session(&cfg.embedder_model, cfg.threads, cfg.mem_arena)?;
        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .ok_or_else(|| anyhow!("embedder model has no inputs"))?;
        let dim = session
            .outputs()
            .first()
            .and_then(|o| o.dtype().tensor_shape())
            .and_then(|s| s.last().copied())
            .filter(|&d| d > 0)
            .unwrap_or(512) as usize;
        let fname = cfg
            .embedder_model
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("edgeface");
        let model_id = format!("{fname}:{dim}");

        info!(
            "loaded embedder {} (model_id={}, input={}, input_size={}, sha256={}..)",
            cfg.embedder_model.display(),
            model_id,
            input_name,
            cfg.embedder_input_size,
            &sha256[..12]
        );
        Ok(Self {
            session,
            input_name,
            input_size: cfg.embedder_input_size as usize,
            dim,
            model_id,
            sha256,
        })
    }

    /// Run embedding inference on `[1, 3, input_size, input_size]` NCHW float tensor normalized
    /// to `[-1, 1]`. Returns an L2-normalized vector of length `self.dim`.
    pub fn embed(&mut self, nchw: &[f32]) -> Result<Vec<f32>> {
        let s = self.input_size;
        let shape = [1usize, 3, s, s];
        let tensor = TensorRef::from_array_view((shape, nchw))
            .context("failed to build embedder input tensor")?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => tensor])
            .context("embedder inference failed")?;
        let (_name, val) = outputs
            .iter()
            .next()
            .ok_or_else(|| anyhow!("embedder returned no outputs"))?;
        let (_dims, data) = val
            .try_extract_tensor::<f32>()
            .context("unexpected non-f32 embedder output")?;
        anyhow::ensure!(
            data.len() == self.dim,
            "embedder output len {} != expected dim {}",
            data.len(),
            self.dim
        );
        let mut out = data.to_vec();
        l2_normalize(&mut out);
        Ok(out)
    }
}

pub struct EmotionClassifier {
    session: Session,
    input_name: String,
    pub input_size: usize,
}

impl EmotionClassifier {
    pub fn load(cfg: &EmotionConfig, infer_cfg: &InferenceConfig) -> Result<Self> {
        let session = build_session(&cfg.model_path, infer_cfg.threads, infer_cfg.mem_arena)?;
        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .ok_or_else(|| anyhow!("emotion model has no inputs"))?;
        info!(
            "loaded emotion classifier {} (input={}, size={})",
            cfg.model_path.display(),
            input_name,
            cfg.input_size
        );
        Ok(Self {
            session,
            input_name,
            input_size: cfg.input_size as usize,
        })
    }

    /// Run 8-class discrete emotion classification on a `[1, 3, input_size, input_size]`
    /// ImageNet-normalized RGB NCHW tensor. Returns softmax probabilities.
    pub fn classify(&mut self, nchw: &[f32]) -> Result<[f32; 8]> {
        let s = self.input_size;
        let shape = [1usize, 3, s, s];
        let tensor = TensorRef::from_array_view((shape, nchw))
            .context("failed to build emotion input tensor")?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => tensor])
            .context("emotion inference failed")?;
        let (_name, val) = outputs
            .iter()
            .next()
            .ok_or_else(|| anyhow!("emotion model returned no outputs"))?;
        let (_dims, data) = val
            .try_extract_tensor::<f32>()
            .context("unexpected non-f32 emotion output")?;
        anyhow::ensure!(
            data.len() == 8,
            "emotion output len {} != expected 8 classes",
            data.len()
        );
        let logits: [f32; 8] = data.try_into().unwrap();
        Ok(softmax8(logits))
    }
}

pub fn softmax8(logits: [f32; 8]) -> [f32; 8] {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut out = [0.0f32; 8];
    let mut sum = 0.0f32;
    for i in 0..8 {
        let e = (logits[i] - max).exp();
        out[i] = e;
        sum += e;
    }
    if sum > 1e-12 {
        let inv = 1.0 / sum;
        for v in &mut out {
            *v *= inv;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scrfd_decoder_recovers_box_landmarks_and_applies_nms() {
        let s = 32usize; // tiny 32x32 input: strides 8->4x4x2=32, 16->2x2x2=8, 32->1x1x2=2
        let mut s8 = vec![0.0f32; 32];
        let mut b8 = vec![0.0f32; 32 * 4];
        let mut k8 = vec![0.0f32; 32 * 10];
        let s16 = vec![0.0f32; 8];
        let b16 = vec![0.0f32; 8 * 4];
        let k16 = vec![0.0f32; 8 * 10];
        let s32 = vec![0.0f32; 2];
        let b32 = vec![0.0f32; 2 * 4];
        let k32 = vec![0.0f32; 2 * 10];

        // Put two overlapping detections at cell (row=2, col=2) anchor 0 & 1
        let idx0 = (2 * 4 + 2) * 2;
        s8[idx0] = 0.90;
        b8[idx0 * 4..idx0 * 4 + 4].copy_from_slice(&[1.0, 1.0, 1.0, 1.0]);
        k8[idx0 * 10..idx0 * 10 + 2].copy_from_slice(&[-0.5, -0.5]);

        s8[idx0 + 1] = 0.70;
        b8[(idx0 + 1) * 4..(idx0 + 1) * 4 + 4].copy_from_slice(&[1.0, 1.0, 1.0, 1.0]);

        let blobs = vec![
            (32, 1, s8.as_slice()),
            (32, 4, b8.as_slice()),
            (32, 10, k8.as_slice()),
            (8, 1, s16.as_slice()),
            (8, 4, b16.as_slice()),
            (8, 10, k16.as_slice()),
            (2, 1, s32.as_slice()),
            (2, 4, b32.as_slice()),
            (2, 10, k32.as_slice()),
        ];

        let dets = decode_scrfd_outputs(&blobs, s, 0.5, 64.0, 64.0, 0.5, 0.4).unwrap();
        assert_eq!(dets.len(), 1);
        // cx=16, cy=16, ltrb=8 -> [8..24] / 0.5 = [16..48]
        assert!((dets[0].bbox[0] - 16.0).abs() < 1e-4);
        assert!((dets[0].bbox[2] - 48.0).abs() < 1e-4);
        assert!((dets[0].landmarks[0][0] - 24.0).abs() < 1e-4);
    }

    #[test]
    fn softmax8_is_stable_and_sums_to_one() {
        let probs = softmax8([1000.0, 999.0, 998.0, 0.0, 1001.0, 997.0, 996.0, 995.0]);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(probs.iter().all(|p| p.is_finite() && *p >= 0.0));
        assert!(probs[4] > probs[0]);
    }
}
