use camface_core::{FaceDetection, QualityConfig};

#[derive(Debug, Clone, Copy)]
pub struct QualityMetrics {
    pub accepted: bool,
    pub score: f32,
    pub laplacian_var: f32,
    pub mean_luma: f32,
    pub roll_deg: f32,
    pub yaw_balance: f32,
    pub min_side_px: f32,
    pub reject_reason: Option<&'static str>,
}

/// Evaluate face detection geometry + aligned crop sharpness/exposure.
pub fn assess_face(
    det: &FaceDetection,
    aligned_rgb: &[u8],
    size: usize,
    cfg: &QualityConfig,
) -> QualityMetrics {
    let bw = (det.bbox[2] - det.bbox[0]).max(0.0);
    let bh = (det.bbox[3] - det.bbox[1]).max(0.0);
    let min_side_px = bw.min(bh);

    let le = det.landmarks[0];
    let re = det.landmarks[1];
    let nose = det.landmarks[2];

    let dx = re[0] - le[0];
    let dy = re[1] - le[1];
    let roll_deg = dy.atan2(dx).to_degrees().abs();

    // Horizontal eye-to-nose balance proxy for yaw (1.0 = frontal, 0.0 = extreme side).
    let d_left = (nose[0] - le[0]).abs();
    let d_right = (re[0] - nose[0]).abs();
    let d_max = d_left.max(d_right).max(1e-3);
    let yaw_balance = d_left.min(d_right) / d_max;

    let (mean_luma, laplacian_var) = luma_and_laplacian_var(aligned_rgb, size);

    let reject_reason = if min_side_px < cfg.min_face_px {
        Some("too_small")
    } else if roll_deg > cfg.max_roll_deg {
        Some("excessive_roll")
    } else if yaw_balance < cfg.min_yaw_balance {
        Some("extreme_yaw")
    } else if mean_luma < cfg.min_mean_luma {
        Some("too_dark")
    } else if mean_luma > cfg.max_mean_luma {
        Some("overexposed")
    } else if laplacian_var < cfg.min_laplacian_var {
        Some("blurry")
    } else {
        None
    };

    // Normalized quality score in [0, 1] favoring crisp, frontal, well-sized faces.
    let size_s = ((min_side_px - 40.0) / 140.0).clamp(0.0, 1.0);
    let blur_s = (laplacian_var / 250.0).clamp(0.0, 1.0);
    let pose_s = ((1.0 - (roll_deg / 45.0).clamp(0.0, 1.0)) * 0.4 + yaw_balance * 0.6).clamp(0.0, 1.0);
    let det_s = det.score.clamp(0.0, 1.0);
    let score = (0.35 * blur_s + 0.30 * pose_s + 0.20 * size_s + 0.15 * det_s).clamp(0.0, 1.0);

    QualityMetrics {
        accepted: reject_reason.is_none(),
        score,
        laplacian_var,
        mean_luma,
        roll_deg,
        yaw_balance,
        min_side_px,
        reject_reason,
    }
}

pub fn luma_and_laplacian_var(rgb: &[u8], size: usize) -> (f32, f32) {
    let n = size * size;
    if n == 0 || rgb.len() < n * 3 {
        return (0.0, 0.0);
    }
    let mut gray = vec![0.0f32; n];
    let mut luma_sum = 0.0f64;
    for i in 0..n {
        let o = i * 3;
        let y = 0.299 * rgb[o] as f32 + 0.587 * rgb[o + 1] as f32 + 0.114 * rgb[o + 2] as f32;
        gray[i] = y;
        luma_sum += y as f64;
    }
    let mean_luma = (luma_sum / n as f64) as f32;

    if size < 3 {
        return (mean_luma, 0.0);
    }

    let mut lap_sum = 0.0f64;
    let mut lap_sq_sum = 0.0f64;
    let mut count = 0u64;
    for y in 1..size - 1 {
        let row = y * size;
        for x in 1..size - 1 {
            let c = gray[row + x];
            let lap = gray[row - size + x]
                + gray[row + size + x]
                + gray[row + x - 1]
                + gray[row + x + 1]
                - 4.0 * c;
            let lf = lap as f64;
            lap_sum += lf;
            lap_sq_sum += lf * lf;
            count += 1;
        }
    }
    let mean_lap = lap_sum / count as f64;
    let var = (lap_sq_sum / count as f64 - mean_lap * mean_lap).max(0.0) as f32;
    (mean_luma, var)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_det(box_size: f32, roll_px: f32) -> FaceDetection {
        FaceDetection {
            bbox: [100.0, 100.0, 100.0 + box_size, 100.0 + box_size],
            landmarks: [
                [120.0, 130.0],
                [160.0, 130.0 + roll_px],
                [140.0, 150.0],
                [125.0, 170.0],
                [155.0, 170.0],
            ],
            score: 0.9,
        }
    }

    #[test]
    fn rejects_flat_blurry_and_tiny_faces() {
        let cfg = QualityConfig::default();
        let flat = vec![128u8; 112 * 112 * 3];
        let m = assess_face(&sample_det(90.0, 0.0), &flat, 112, &cfg);
        assert!(!m.accepted);
        assert_eq!(m.reject_reason, Some("blurry"));

        let m_small = assess_face(&sample_det(32.0, 0.0), &flat, 112, &cfg);
        assert!(!m_small.accepted);
        assert_eq!(m_small.reject_reason, Some("too_small"));
    }

    #[test]
    fn accepts_sharp_frontal_face() {
        let cfg = QualityConfig::default();
        let mut checker = vec![0u8; 112 * 112 * 3];
        for y in 0..112 {
            for x in 0..112 {
                let v = if ((x / 2) + (y / 2)) % 2 == 0 {
                    90u8
                } else {
                    170u8
                };
                let o = (y * 112 + x) * 3;
                checker[o] = v;
                checker[o + 1] = v;
                checker[o + 2] = v;
            }
        }
        let m = assess_face(&sample_det(100.0, 1.0), &checker, 112, &cfg);
        assert!(m.accepted, "expected accepted, got {:?}", m.reject_reason);
        assert!(m.score > 0.5);
    }
}
