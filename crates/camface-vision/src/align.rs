//! Closed-form 2D similarity transform (Umeyama 5-point alignment) for ArcFace/EdgeFace 112x112.

/// Standard InsightFace/ArcFace 5-point reference landmarks for a 112x112 aligned face crop:
/// [left_eye, right_eye, nose_tip, mouth_left, mouth_right].
pub const ARCFACE_TEMPLATE_112: [[f32; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

/// Represents a 2D similarity transform mapping src (x, y) -> dst (u, v):
///   u = a * x - b * y + tx
///   v = b * x + a * y + ty
#[derive(Debug, Clone, Copy)]
pub struct Similarity2D {
    pub a: f32,
    pub b: f32,
    pub tx: f32,
    pub ty: f32,
}

impl Similarity2D {
    /// Fit similarity transform from `src` points to `dst` points using closed-form least squares.
    /// Returns `None` if `src` landmarks are degenerate (collapsed or non-finite).
    pub fn fit_5pt(src: &[[f32; 2]; 5], dst: &[[f32; 2]; 5]) -> Option<Self> {
        let n = 5.0f64;
        let (mut mx, mut my, mut mu, mut mv) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for i in 0..5 {
            let (x, y) = (src[i][0] as f64, src[i][1] as f64);
            let (u, v) = (dst[i][0] as f64, dst[i][1] as f64);
            if !x.is_finite() || !y.is_finite() || !u.is_finite() || !v.is_finite() {
                return None;
            }
            mx += x;
            my += y;
            mu += u;
            mv += v;
        }
        mx /= n;
        my /= n;
        mu /= n;
        mv /= n;

        let mut denom = 0.0f64;
        let mut num_a = 0.0f64;
        let mut num_b = 0.0f64;
        for i in 0..5 {
            let xs = src[i][0] as f64 - mx;
            let ys = src[i][1] as f64 - my;
            let us = dst[i][0] as f64 - mu;
            let vs = dst[i][1] as f64 - mv;
            denom += xs * xs + ys * ys;
            num_a += xs * us + ys * vs;
            num_b += xs * vs - ys * us;
        }

        if denom < 1e-6 {
            return None;
        }

        let a = num_a / denom;
        let b = num_b / denom;
        let scale_sq = a * a + b * b;
        if scale_sq < 1e-6 || !scale_sq.is_finite() {
            return None;
        }

        let tx = mu - (a * mx - b * my);
        let ty = mv - (b * mx + a * my);
        Some(Self {
            a: a as f32,
            b: b as f32,
            tx: tx as f32,
            ty: ty as f32,
        })
    }

    pub fn apply(self, x: f32, y: f32) -> [f32; 2] {
        [
            self.a * x - self.b * y + self.tx,
            self.b * x + self.a * y + self.ty,
        ]
    }

    /// Invert similarity transform (dst -> src) for backward bilinear warping.
    pub fn inverse(self) -> Option<Self> {
        let det = self.a * self.a + self.b * self.b;
        if det < 1e-12 {
            return None;
        }
        let inv = 1.0 / det;
        let ia = self.a * inv;
        let ib = -self.b * inv;
        let itx = -(ia * self.tx - ib * self.ty);
        let ity = -(ib * self.tx + ia * self.ty);
        Some(Self {
            a: ia,
            b: ib,
            tx: itx,
            ty: ity,
        })
    }
}

/// Align a face from an RGB24 frame into a `out_size x out_size` RGB24 buffer using the
/// 5-point ArcFace similarity template (scaled if `out_size != 112`).
pub fn align_face_rgb(
    src_rgb: &[u8],
    src_w: usize,
    src_h: usize,
    landmarks: &[[f32; 2]; 5],
    out_size: usize,
    out_rgb: &mut [u8],
) -> bool {
    if out_rgb.len() < out_size * out_size * 3 || src_w == 0 || src_h == 0 {
        return false;
    }

    let scale = out_size as f32 / 112.0;
    let mut dst_template = ARCFACE_TEMPLATE_112;
    if (scale - 1.0).abs() > 1e-5 {
        for p in &mut dst_template {
            p[0] *= scale;
            p[1] *= scale;
        }
    }

    let Some(fwd) = Similarity2D::fit_5pt(landmarks, &dst_template) else {
        return false;
    };
    let Some(inv) = fwd.inverse() else {
        return false;
    };

    let max_x = (src_w - 1) as f32;
    let max_y = (src_h - 1) as f32;

    for dy in 0..out_size {
        let vy = dy as f32;
        for dx in 0..out_size {
            let [sx, sy] = inv.apply(dx as f32, vy);
            let out_off = (dy * out_size + dx) * 3;
            if sx < 0.0 || sy < 0.0 || sx > max_x || sy > max_y {
                out_rgb[out_off] = 0;
                out_rgb[out_off + 1] = 0;
                out_rgb[out_off + 2] = 0;
                continue;
            }
            let x0 = sx.floor() as usize;
            let y0 = sy.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let y1 = (y0 + 1).min(src_h - 1);
            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;

            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;

            let i00 = (y0 * src_w + x0) * 3;
            let i10 = (y0 * src_w + x1) * 3;
            let i01 = (y1 * src_w + x0) * 3;
            let i11 = (y1 * src_w + x1) * 3;

            for c in 0..3 {
                let v = w00 * src_rgb[i00 + c] as f32
                    + w10 * src_rgb[i10 + c] as f32
                    + w01 * src_rgb[i01 + c] as f32
                    + w11 * src_rgb[i11 + c] as f32;
                out_rgb[out_off + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    true
}

/// Convert HWC u8 RGB crop into normalized NCHW f32 tensor: (x - 127.5) / 127.5 in [-1, 1].
pub fn rgb_hwc_to_nchw_norm(rgb: &[u8], size: usize, out_nchw: &mut [f32]) {
    let plane = size * size;
    debug_assert!(rgb.len() >= plane * 3);
    debug_assert!(out_nchw.len() >= plane * 3);
    let inv = 1.0 / 127.5;
    for i in 0..plane {
        let base = i * 3;
        out_nchw[i] = (rgb[base] as f32 - 127.5) * inv;
        out_nchw[plane + i] = (rgb[base + 1] as f32 - 127.5) * inv;
        out_nchw[2 * plane + i] = (rgb[base + 2] as f32 - 127.5) * inv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similarity_recovers_exact_transform() {
        let angle = 0.25f32;
        let scale = 2.1f32;
        let tx = 135.0f32;
        let ty = 80.0f32;
        let truth = Similarity2D {
            a: scale * angle.cos(),
            b: scale * angle.sin(),
            tx,
            ty,
        };
        let mut src = [[0.0f32; 2]; 5];
        for i in 0..5 {
            src[i] = truth.apply(ARCFACE_TEMPLATE_112[i][0], ARCFACE_TEMPLATE_112[i][1]);
        }

        let fit = Similarity2D::fit_5pt(&src, &ARCFACE_TEMPLATE_112).unwrap();
        for i in 0..5 {
            let p = fit.apply(src[i][0], src[i][1]);
            let dx = p[0] - ARCFACE_TEMPLATE_112[i][0];
            let dy = p[1] - ARCFACE_TEMPLATE_112[i][1];
            assert!((dx * dx + dy * dy).sqrt() < 0.01);
        }
    }

    #[test]
    fn degenerate_landmarks_return_none() {
        let flat = [[10.0, 10.0]; 5];
        assert!(Similarity2D::fit_5pt(&flat, &ARCFACE_TEMPLATE_112).is_none());
    }
}
