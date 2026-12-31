use camface_core::FaceDetection;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct PendingSeed {
    pub embedding: Vec<f32>,
    pub quality: f32,
    pub bbox_size: i32,
    pub crop_jpeg: Vec<u8>,
    pub captured_at: i64,
}

#[derive(Debug, Clone)]
pub struct Tracklet {
    pub id: u64,
    pub bbox: [f32; 4],
    pub last_seen: Instant,
    pub hits: usize,
    pub best_quality: f32,
    pub last_quality: f32,
    pub last_embed_at: Option<Instant>,
    pub assigned_cluster: Option<i64>,
    pub person_name: Option<String>,
    pub last_sim: f32,
    pub emotion_probs: Option<[f32; 8]>,
    pub emotion_label: Option<&'static str>,
    pub emotion_score: f32,
    pub last_emotion_at: Option<Instant>,
    pub pending_seeds: Vec<PendingSeed>,
}

pub const EMOTION_LABELS: [&str; 8] = [
    "Anger",
    "Contempt",
    "Disgust",
    "Fear",
    "Happiness",
    "Neutral",
    "Sadness",
    "Surprise",
];

impl Tracklet {
    /// Decide whether this frame deserves an embedding inference call.
    pub fn should_embed(&self, now: Instant, candidate_quality: f32, refresh_interval: Duration) -> bool {
        let Some(last) = self.last_embed_at else {
            return true;
        };
        if self.assigned_cluster.is_none() {
            return now.duration_since(last) >= Duration::from_millis(100);
        }
        if candidate_quality > self.best_quality + 0.08 {
            return true;
        }
        now.duration_since(last) >= refresh_interval
    }

    pub fn mark_embedded(&mut self, now: Instant, quality: f32) {
        self.last_embed_at = Some(now);
        if quality > self.best_quality {
            self.best_quality = quality;
        }
    }

    pub fn should_eval_emotion(&self, now: Instant, interval: Duration) -> bool {
        match self.last_emotion_at {
            None => true,
            Some(last) => now.duration_since(last) >= interval,
        }
    }

    /// Update smoothed emotion probabilities with EMA and cache the argmax label/score.
    pub fn update_emotion(&mut self, probs: [f32; 8], alpha: f32, now: Instant) {
        let a = alpha.clamp(0.05, 1.0);
        let smoothed = match self.emotion_probs {
            None => probs,
            Some(prev) => {
                let mut out = [0.0f32; 8];
                for i in 0..8 {
                    out[i] = prev[i] * (1.0 - a) + probs[i] * a;
                }
                out
            }
        };
        let (mut best_i, mut best_p) = (0usize, smoothed[0]);
        for (i, &p) in smoothed.iter().enumerate().skip(1) {
            if p > best_p {
                best_p = p;
                best_i = i;
            }
        }
        self.emotion_probs = Some(smoothed);
        self.emotion_label = Some(EMOTION_LABELS[best_i]);
        self.emotion_score = best_p;
        self.last_emotion_at = Some(now);
    }
}

pub struct Tracker {
    next_id: u64,
    tracks: Vec<Tracklet>,
    ttl: Duration,
    iou_threshold: f32,
}

impl Tracker {
    pub fn new(ttl: Duration) -> Self {
        Self {
            next_id: 1,
            tracks: Vec::new(),
            ttl,
            iou_threshold: 0.30,
        }
    }

    pub fn has_active(&self) -> bool {
        !self.tracks.is_empty()
    }

    /// Match current frame detections to existing tracklets; returns the track_id for each detection.
    pub fn update(&mut self, detections: &[FaceDetection], now: Instant) -> Vec<u64> {
        self.tracks.retain(|t| now.duration_since(t.last_seen) <= self.ttl);

        let mut used_tracks = vec![false; self.tracks.len()];
        let mut assigned = Vec::with_capacity(detections.len());

        for det in detections {
            let mut best_idx = None;
            let mut best_iou = self.iou_threshold;
            for (idx, trk) in self.tracks.iter().enumerate() {
                if used_tracks[idx] {
                    continue;
                }
                let score = bbox_iou(trk.bbox, det.bbox);
                if score >= best_iou {
                    best_iou = score;
                    best_idx = Some(idx);
                }
            }

            if let Some(idx) = best_idx {
                used_tracks[idx] = true;
                let trk = &mut self.tracks[idx];
                trk.bbox = det.bbox;
                trk.last_seen = now;
                trk.hits += 1;
                assigned.push(trk.id);
            } else {
                let id = self.next_id;
                self.next_id += 1;
                self.tracks.push(Tracklet {
                    id,
                    bbox: det.bbox,
                    last_seen: now,
                    hits: 1,
                    best_quality: 0.0,
                    last_quality: 0.0,
                    last_embed_at: None,
                    assigned_cluster: None,
                    person_name: None,
                    last_sim: 0.0,
                    emotion_probs: None,
                    emotion_label: None,
                    emotion_score: 0.0,
                    last_emotion_at: None,
                    pending_seeds: Vec::new(),
                });
                used_tracks.push(true);
                assigned.push(id);
            }
        }

        assigned
    }

    pub fn get_mut(&mut self, id: u64) -> Option<&mut Tracklet> {
        self.tracks.iter_mut().find(|t| t.id == id)
    }

    pub fn get(&self, id: u64) -> Option<&Tracklet> {
        self.tracks.iter().find(|t| t.id == id)
    }

    pub fn active_tracks(&self) -> &[Tracklet] {
        &self.tracks
    }

    pub fn clear_identity_cache(&mut self) {
        for trk in &mut self.tracks {
            trk.person_name = None;
            trk.last_embed_at = None;
        }
    }

    pub fn clear(&mut self) {
        self.tracks.clear();
    }
}

pub fn bbox_iou(a: [f32; 4], b: [f32; 4]) -> f32 {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn det(x: f32, y: f32, s: f32) -> FaceDetection {
        FaceDetection {
            bbox: [x, y, x + s, y + s],
            landmarks: [[0.0; 2]; 5],
            score: 0.9,
        }
    }

    #[test]
    fn tracks_persist_and_expire() {
        let mut tracker = Tracker::new(Duration::from_secs(1));
        let t0 = Instant::now();
        let ids1 = tracker.update(&[det(100.0, 100.0, 80.0)], t0);
        let ids2 = tracker.update(&[det(108.0, 104.0, 80.0)], t0 + Duration::from_millis(200));
        assert_eq!(ids1, ids2);
        assert_eq!(tracker.get_mut(ids1[0]).unwrap().hits, 2);

        let ids3 = tracker.update(&[det(108.0, 104.0, 80.0)], t0 + Duration::from_secs(3));
        assert_ne!(ids1, ids3);
    }

    #[test]
    fn emotion_ema_smooths_and_gates_by_interval() {
        let mut tracker = Tracker::new(Duration::from_secs(2));
        let t0 = Instant::now();
        let ids = tracker.update(&[det(100.0, 100.0, 80.0)], t0);
        let trk = tracker.get_mut(ids[0]).unwrap();
        assert!(trk.should_eval_emotion(t0, Duration::from_millis(400)));

        let mut happy = [0.0f32; 8];
        happy[4] = 1.0;
        trk.update_emotion(happy, 0.5, t0);
        assert_eq!(trk.emotion_label, Some("Happiness"));
        assert!(!trk.should_eval_emotion(t0 + Duration::from_millis(200), Duration::from_millis(400)));
        assert!(trk.should_eval_emotion(t0 + Duration::from_millis(450), Duration::from_millis(400)));

        // Single noisy Neutral spike should not flip label immediately with alpha=0.4.
        let mut neutral = [0.0f32; 8];
        neutral[5] = 1.0;
        trk.update_emotion(neutral, 0.4, t0 + Duration::from_millis(450));
        assert_eq!(trk.emotion_label, Some("Happiness"));
        assert!((trk.emotion_score - 0.6).abs() < 1e-5);
    }
}
