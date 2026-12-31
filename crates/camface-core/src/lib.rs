use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub camera: CameraConfig,
    pub sampling: SamplingConfig,
    pub inference: InferenceConfig,
    pub emotion: EmotionConfig,
    pub quality: QualityConfig,
    pub clustering: ClusteringConfig,
    pub notifications: NotificationConfig,
    pub server: ServerConfig,
    pub storage: StorageConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            camera: CameraConfig::default(),
            sampling: SamplingConfig::default(),
            inference: InferenceConfig::default(),
            emotion: EmotionConfig::default(),
            quality: QualityConfig::default(),
            clustering: ClusteringConfig::default(),
            notifications: NotificationConfig::default(),
            server: ServerConfig::default(),
            storage: StorageConfig::default(),
        }
    }
}

impl AppConfig {
    pub fn load(path: Option<&Path>) -> Result<Self> {
        let Some(p) = path else {
            return Ok(Self::default());
        };
        if !p.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(p)
            .with_context(|| format!("failed to read config file {}", p.display()))?;
        let cfg: Self = toml::from_str(&raw)
            .with_context(|| format!("failed to parse config file {}", p.display()))?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        anyhow::ensure!(
            self.clustering.t_low < self.clustering.t_high,
            "clustering.t_low ({}) must be < clustering.t_high ({})",
            self.clustering.t_low,
            self.clustering.t_high
        );
        anyhow::ensure!(
            self.inference.threads >= 1,
            "inference.threads must be >= 1"
        );
        anyhow::ensure!(
            self.camera.width > 0 && self.camera.height > 0,
            "camera dimensions must be positive"
        );
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CameraConfig {
    pub primary_name: String,
    pub primary_device: Option<String>,
    pub fallback_names: Vec<String>,
    pub fallback_devices: Vec<String>,
    pub auto_fallback_any: bool,
    pub reprobe_primary_secs: u64,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self {
            primary_name: "W100".into(),
            primary_device: Some("/dev/v4l/by-id/usb-HP_Crgp._W100-video-index0".into()),
            fallback_names: vec!["HP HD Camera".into()],
            fallback_devices: vec![
                "/dev/v4l/by-id/usb-SunplusIT_Inc_HP_HD_Camera-video-index0".into(),
            ],
            auto_fallback_any: true,
            reprobe_primary_secs: 10,
            width: 640,
            height: 480,
            fps: 15,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SamplingConfig {
    pub motion_threshold: f32,
    pub idle_heartbeat_secs: f32,
    pub motion_fps: f32,
    pub track_fps: f32,
    pub track_refresh_secs: f32,
    pub track_ttl_secs: f32,
    pub preview_fps: f32,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            motion_threshold: 2.5,
            idle_heartbeat_secs: 1.0,
            motion_fps: 6.0,
            track_fps: 8.0,
            track_refresh_secs: 1.0,
            track_ttl_secs: 1.5,
            preview_fps: 12.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct InferenceConfig {
    pub ort_dylib_path: PathBuf,
    pub threads: usize,
    pub mem_arena: bool,
    pub detector_model: PathBuf,
    pub detector_input_size: u32,
    pub det_score_threshold: f32,
    pub det_nms_threshold: f32,
    pub embedder_model: PathBuf,
    pub embedder_input_size: u32,
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            ort_dylib_path: PathBuf::from("/usr/lib/x86_64-linux-gnu/libonnxruntime.so.1.23"),
            threads: 2,
            mem_arena: false,
            detector_model: PathBuf::from("models/det_2.5g.onnx"),
            detector_input_size: 256,
            det_score_threshold: 0.50,
            det_nms_threshold: 0.40,
            embedder_model: PathBuf::from("models/edgeface_s_gamma_05.onnx"),
            embedder_input_size: 112,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EmotionConfig {
    pub enabled: bool,
    pub model_path: PathBuf,
    pub input_size: u32,
    pub bbox_padding: f32,
    pub interval_ms: u64,
    pub ema_alpha: f32,
    pub include_in_notify: bool,
}

impl Default for EmotionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            model_path: PathBuf::from("models/enet_b0_8_best_vgaf.onnx"),
            input_size: 224,
            bbox_padding: 0.12,
            interval_ms: 400,
            ema_alpha: 0.45,
            include_in_notify: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveFace {
    pub track_id: u64,
    pub bbox: [f32; 4],
    pub frame_w: u32,
    pub frame_h: u32,
    pub label: String,
    pub cluster_id: Option<i64>,
    pub identified: bool,
    pub match_score: f32,
    pub quality: f32,
    pub emotion: Option<String>,
    pub emotion_score: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct QualityConfig {
    pub min_face_px: f32,
    pub min_laplacian_var: f32,
    pub max_roll_deg: f32,
    pub min_mean_luma: f32,
    pub max_mean_luma: f32,
    pub min_yaw_balance: f32,
}

impl Default for QualityConfig {
    fn default() -> Self {
        Self {
            min_face_px: 56.0,
            min_laplacian_var: 28.0,
            max_roll_deg: 35.0,
            min_mean_luma: 30.0,
            max_mean_luma: 230.0,
            min_yaw_balance: 0.18,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ClusteringConfig {
    pub t_high: f32,
    pub t_low: f32,
    pub t_cw: f32,
    pub min_track_confirm_hits: usize,
    pub min_track_agree_sim: f32,
    pub max_sub_centroids: usize,
    pub max_crops_per_cluster: usize,
    pub refine_interval_secs: u64,
    pub sighting_gap_secs: i64,
}

impl Default for ClusteringConfig {
    fn default() -> Self {
        Self {
            t_high: 0.52,
            t_low: 0.38,
            t_cw: 0.50,
            min_track_confirm_hits: 2,
            min_track_agree_sim: 0.48,
            max_sub_centroids: 4,
            max_crops_per_cluster: 24,
            refine_interval_secs: 900,
            sighting_gap_secs: 10,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct NotificationConfig {
    pub enabled: bool,
    pub cooldown_secs: u64,
    pub min_confidence: f32,
    pub notify_unknown: bool,
    pub expire_ms: u32,
}

impl Default for NotificationConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            cooldown_secs: 60,
            min_confidence: 0.52,
            notify_unknown: false,
            expire_ms: 5000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    pub bind: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1:8765".into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct StorageConfig {
    pub db_path: PathBuf,
    pub crops_dir: PathBuf,
    pub unlabeled_retention_days: u64,
    pub max_disk_mb: u64,
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            db_path: PathBuf::from("data/camface.db"),
            crops_dir: PathBuf::from("data/crops"),
            unlabeled_retention_days: 14,
            max_disk_mb: 250,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FaceDetection {
    /// [x1, y1, x2, y2] in source frame pixel coordinates.
    pub bbox: [f32; 4],
    /// [left_eye, right_eye, nose_tip, mouth_left, mouth_right] in source frame coordinates.
    pub landmarks: [[f32; 2]; 5],
    pub score: f32,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct ProcMemory {
    pub vm_rss_kb: u64,
    pub vm_hwm_kb: u64,
    pub vm_swap_kb: u64,
}

impl ProcMemory {
    pub fn read_self() -> Self {
        let Ok(content) = fs::read_to_string("/proc/self/status") else {
            return Self::default();
        };
        let mut mem = Self::default();
        for line in content.lines() {
            if let Some(v) = parse_kb_line(line, "VmRSS:") {
                mem.vm_rss_kb = v;
            } else if let Some(v) = parse_kb_line(line, "VmHWM:") {
                mem.vm_hwm_kb = v;
            } else if let Some(v) = parse_kb_line(line, "VmSwap:") {
                mem.vm_swap_kb = v;
            }
        }
        mem
    }

    pub fn rss_mb(self) -> f64 {
        self.vm_rss_kb as f64 / 1024.0
    }

    pub fn hwm_mb(self) -> f64 {
        self.vm_hwm_kb as f64 / 1024.0
    }
}

fn parse_kb_line(line: &str, prefix: &str) -> Option<u64> {
    line.strip_prefix(prefix)?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

pub fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

pub fn l2_normalize(vec: &mut [f32]) -> f32 {
    let sum_sq: f32 = vec.iter().map(|v| v * v).sum();
    let norm = sum_sq.sqrt();
    if norm > 1e-12 {
        let inv = 1.0 / norm;
        for v in vec.iter_mut() {
            *v *= inv;
        }
    }
    norm
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

pub fn f32_slice_to_bytes(slice: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(slice.len() * 4);
    for &v in slice {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn bytes_to_f32_vec(bytes: &[u8]) -> Result<Vec<f32>> {
    anyhow::ensure!(
        bytes.len() % 4 == 0,
        "embedding blob length {} is not a multiple of 4",
        bytes.len()
    );
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

pub fn pack_multi_embeddings(vecs: &[Vec<f32>]) -> Vec<u8> {
    let total = vecs.iter().map(|v| v.len() * 4).sum();
    let mut out = Vec::with_capacity(total);
    for vec in vecs {
        for &v in vec {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

pub fn unpack_multi_embeddings(bytes: &[u8], dim: usize) -> Result<Vec<Vec<f32>>> {
    if bytes.is_empty() || dim == 0 {
        return Ok(Vec::new());
    }
    let stride = dim * 4;
    anyhow::ensure!(
        bytes.len() % stride == 0,
        "sub-centroids blob length {} is not a multiple of {}",
        bytes.len(),
        stride
    );
    let mut out = Vec::with_capacity(bytes.len() / stride);
    for chunk in bytes.chunks_exact(stride) {
        out.push(bytes_to_f32_vec(chunk)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_valid() {
        let cfg = AppConfig::default();
        cfg.validate().unwrap();
        assert_eq!(cfg.camera.primary_name, "W100");
        assert!(cfg.camera.auto_fallback_any);
    }

    #[test]
    fn embedding_roundtrip_and_cosine() {
        let mut a = vec![3.0f32, 4.0, 0.0];
        let mut b = vec![6.0f32, 8.0, 0.0];
        l2_normalize(&mut a);
        l2_normalize(&mut b);
        assert!((cosine_similarity(&a, &b) - 1.0).abs() < 1e-6);

        let bytes = f32_slice_to_bytes(&a);
        let back = bytes_to_f32_vec(&bytes).unwrap();
        assert_eq!(a, back);

        let packed = pack_multi_embeddings(&[a.clone(), b.clone()]);
        let unpacked = unpack_multi_embeddings(&packed, 3).unwrap();
        assert_eq!(unpacked.len(), 2);
        assert_eq!(unpacked[1], b);
    }
}
