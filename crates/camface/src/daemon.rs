use crate::notify::Notifier;
use anyhow::Result;
use camface_capture::{CameraSession, FrameScratch, PixelFormat, yuyv_to_scrfd_nchw};
use camface_cluster::online::{MatchKind, OnlineClusterer};
use camface_cluster::refiner::run_refinement_pass;
use camface_core::{AppConfig, LiveFace, ProcMemory};
use camface_infer::{EdgeFaceEmbedder, EmotionClassifier, ScrfdDetector, init_ort};
use camface_store::Store;
use camface_vision::align::{align_face_rgb, rgb_hwc_to_nchw_norm};
use camface_vision::crop_padded_rgb_to_imagenet_nchw;
use camface_vision::encode_rgb_jpeg;
use camface_vision::letterbox_rgb_to_scrfd_nchw;
use camface_vision::quality::assess_face;
use camface_vision::tracker::Tracker;
use log::{error, info, warn};
use serde::Serialize;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Default, Serialize)]
pub struct RuntimeSnapshot {
    pub running: bool,
    pub camera_name: String,
    pub camera_path: String,
    pub camera_format: String,
    pub using_fallback: bool,
    pub camera_error: Option<String>,
    pub detect_fps: f32,
    pub det_ms: f32,
    pub emb_ms: f32,
    pub emo_ms: f32,
    pub emotion_enabled: bool,
    pub faces_in_view: usize,
    pub last_motion_mad: f32,
    pub rss_mb: f64,
    pub hwm_mb: f64,
    pub swap_mb: f64,
    pub embedder_model_id: String,
    pub embedder_dim: usize,
    pub uptime_secs: u64,
}

#[derive(Default)]
pub struct PreviewSlot {
    pub seq: u64,
    pub jpeg: Vec<u8>,
}

pub struct SharedState {
    pub cfg: AppConfig,
    pub shutdown: AtomicBool,
    pub reload_clusters: AtomicBool,
    pub refine_now: AtomicBool,
    pub preview_clients: AtomicUsize,
    pub status: Mutex<RuntimeSnapshot>,
    pub live_faces: Mutex<Vec<LiveFace>>,
    pub preview: (Mutex<PreviewSlot>, Condvar),
}

impl SharedState {
    pub fn new(cfg: AppConfig) -> Arc<Self> {
        Arc::new(Self {
            cfg,
            shutdown: AtomicBool::new(false),
            reload_clusters: AtomicBool::new(false),
            refine_now: AtomicBool::new(false),
            preview_clients: AtomicUsize::new(0),
            status: Mutex::new(RuntimeSnapshot::default()),
            live_faces: Mutex::new(Vec::new()),
            preview: (Mutex::new(PreviewSlot::default()), Condvar::new()),
        })
    }

    pub fn publish_preview(&self, jpeg: Vec<u8>) {
        let (lock, cvar) = &self.preview;
        if let Ok(mut slot) = lock.lock() {
            slot.seq = slot.seq.wrapping_add(1);
            slot.jpeg = jpeg;
            cvar.notify_all();
        }
    }

    pub fn wait_next_preview(&self, last_seq: u64, timeout: Duration) -> Option<(u64, Vec<u8>)> {
        let (lock, cvar) = &self.preview;
        let guard = lock.lock().ok()?;
        let (guard, _) = cvar
            .wait_timeout_while(guard, timeout, |slot| {
                slot.seq == last_seq && !self.shutdown.load(Ordering::Relaxed)
            })
            .ok()?;
        if guard.seq != last_seq && !guard.jpeg.is_empty() {
            Some((guard.seq, guard.jpeg.clone()))
        } else {
            None
        }
    }
}

pub fn run_capture_loop(shared: Arc<SharedState>) -> Result<()> {
    let cfg = shared.cfg.clone();
    let started_at = Instant::now();

    init_ort(&cfg.inference.ort_dylib_path)?;
    let mut detector = ScrfdDetector::load(&cfg.inference)?;
    let mut embedder = EdgeFaceEmbedder::load(&cfg.inference)?;
    let mut emotion_clf = if cfg.emotion.enabled {
        if cfg.emotion.model_path.exists() {
            match EmotionClassifier::load(&cfg.emotion, &cfg.inference) {
                Ok(c) => Some(c),
                Err(e) => {
                    warn!("failed to load emotion model (continuing without emotion): {e:#}");
                    None
                }
            }
        } else {
            warn!(
                "emotion model not found at {} (continuing without emotion)",
                cfg.emotion.model_path.display()
            );
            None
        }
    } else {
        None
    };

    let store = Store::open(&cfg.storage.db_path, &cfg.storage.crops_dir)?;
    store.ensure_model_meta(&embedder.model_id, embedder.dim, &embedder.sha256)?;
    let mut clusterer = OnlineClusterer::load(&store, embedder.dim)?;
    let mut notifier = Notifier::new(&cfg.notifications);

    let det_size = detector.input_size;
    let emb_size = embedder.input_size;
    let emo_size = emotion_clf.as_ref().map(|c| c.input_size).unwrap_or(224);
    let emo_interval = Duration::from_millis(cfg.emotion.interval_ms);
    let mut scratch = FrameScratch::new(cfg.camera.width, cfg.camera.height);
    let mut det_tensor = vec![0.0f32; 3 * det_size * det_size];
    let mut aligned_rgb = vec![0u8; 3 * emb_size * emb_size];
    let mut emb_tensor = vec![0.0f32; 3 * emb_size * emb_size];
    let mut emo_tensor = if emotion_clf.is_some() {
        vec![0.0f32; 3 * emo_size * emo_size]
    } else {
        Vec::new()
    };
    let mut tracker = Tracker::new(Duration::from_secs_f32(cfg.sampling.track_ttl_secs));

    let mut camera: Option<CameraSession> = None;
    let mut last_open_attempt = Instant::now() - Duration::from_secs(60);
    let mut last_reprobe = Instant::now();
    let mut last_detect = Instant::now() - Duration::from_secs(60);
    let mut last_refine = Instant::now();
    let mut last_preview_pub = Instant::now() - Duration::from_secs(10);
    let mut last_status_upd = Instant::now() - Duration::from_secs(10);
    let mut backoff_secs = 2u64;
    let mut detect_window_start = Instant::now();
    let mut detect_count = 0u32;
    let mut measured_fps = 0.0f32;
    let mut last_det_ms = 0.0f32;
    let mut last_emb_ms = 0.0f32;
    let mut last_emo_ms = 0.0f32;
    let mut last_faces = 0usize;
    let mut last_mad = 0.0f32;
    let preview_interval = Duration::from_secs_f32(1.0 / cfg.sampling.preview_fps.max(1.0));

    if let Ok(mut s) = shared.status.lock() {
        s.running = true;
        s.embedder_model_id = embedder.model_id.clone();
        s.embedder_dim = embedder.dim;
        s.emotion_enabled = emotion_clf.is_some();
    }

    while !shared.shutdown.load(Ordering::Relaxed) {
        if shared.reload_clusters.swap(false, Ordering::AcqRel) {
            if let Err(e) = clusterer.reload(&store) {
                warn!("cluster reload failed: {e:#}");
            }
            tracker.clear_identity_cache();
        }

        if shared.refine_now.swap(false, Ordering::AcqRel)
            || last_refine.elapsed() >= Duration::from_secs(cfg.clustering.refine_interval_secs)
        {
            if let Err(e) = run_refinement_pass(&store, embedder.dim, &cfg.clustering) {
                warn!("refinement pass failed: {e:#}");
            }
            let _ = store.purge_old_unlabeled(cfg.storage.unlabeled_retention_days);
            let _ = clusterer.reload(&store);
            last_refine = Instant::now();
        }

        // Open primary (W100) or fallback camera if not currently open.
        if camera.is_none() {
            if last_open_attempt.elapsed() < Duration::from_secs(backoff_secs) {
                thread::sleep(Duration::from_millis(200));
                continue;
            }
            last_open_attempt = Instant::now();
            match CameraSession::open_preferred(&cfg.camera) {
                Ok(sess) => {
                    backoff_secs = 2;
                    scratch.reset_motion();
                    tracker.clear();
                    last_reprobe = Instant::now();
                    camera = Some(sess);
                }
                Err(e) => {
                    error!("no camera available: {e:#}");
                    if let Ok(mut s) = shared.status.lock() {
                        s.camera_error = Some(e.to_string());
                        s.camera_name.clear();
                    }
                    backoff_secs = (backoff_secs * 2).min(30);
                    continue;
                }
            }
        }

        // When on fallback, periodically check if primary W100 has returned.
        let on_fallback = camera.as_ref().is_some_and(|c| c.info.is_fallback);
        if on_fallback
            && cfg.camera.reprobe_primary_secs > 0
            && last_reprobe.elapsed() >= Duration::from_secs(cfg.camera.reprobe_primary_secs)
        {
            last_reprobe = Instant::now();
            if CameraSession::primary_available(&cfg.camera) {
                info!("primary camera '{}' returned; switching back", cfg.camera.primary_name);
                // Drop fallback first so we never keep two streams open.
                camera = None;
                match CameraSession::open_preferred(&cfg.camera) {
                    Ok(sess) => {
                        scratch.reset_motion();
                        tracker.clear();
                        camera = Some(sess);
                    }
                    Err(e) => {
                        warn!("failed to switch back to primary: {e:#}");
                        continue;
                    }
                }
            }
        }

        let Some(sess) = camera.as_mut() else {
            continue;
        };
        let cam_label = if sess.info.is_fallback {
            format!("{} (fallback)", sess.info.card_name)
        } else {
            sess.info.card_name.clone()
        };
        let cam_w = sess.info.width;
        let cam_h = sess.info.height;
        let cam_fmt = sess.info.format;
        let cam_path = sess.info.path.display().to_string();
        let is_fallback = sess.info.is_fallback;

        let preview_active = shared.preview_clients.load(Ordering::Relaxed) > 0;
        let preview_needed = preview_active && last_preview_pub.elapsed() >= preview_interval;

        let now = Instant::now();
        let min_interval = if tracker.has_active() {
            Duration::from_secs_f32(1.0 / cfg.sampling.track_fps.max(0.5))
        } else {
            Duration::from_secs_f32(1.0 / cfg.sampling.motion_fps.max(0.5))
        };
        let heartbeat_due =
            now.duration_since(last_detect) >= Duration::from_secs_f32(cfg.sampling.idle_heartbeat_secs);
        let rate_ok = now.duration_since(last_detect) >= min_interval;

        // Capture next frame directly paced by V4L2 hardware (no artificial sleep backlog).
        let frame_result = sess.next_frame();
        let (should_detect, rgb_ready, det_scale, mad) = match &frame_result {
            Ok(frame) => match cam_fmt {
                PixelFormat::Yuyv => {
                    let m = scratch.yuyv_motion_score(frame.data, cam_w as usize, cam_h as usize);
                    let trigger = (rate_ok && (m >= cfg.sampling.motion_threshold || tracker.has_active()))
                        || heartbeat_due;
                    if preview_needed {
                        if let Err(e) = scratch.decode_to_rgb(frame) {
                            warn!("YUYV convert failed: {e:#}");
                            (false, false, 0.0, m)
                        } else {
                            (trigger, true, 0.0, m)
                        }
                    } else if trigger {
                        // Fast path: fused YUYV -> SCRFD NCHW tensor (skips 640x480 RGB convert!).
                        let s = yuyv_to_scrfd_nchw(
                            frame.data,
                            cam_w as usize,
                            cam_h as usize,
                            det_size,
                            &mut det_tensor,
                        );
                        (true, false, s, m)
                    } else {
                        (false, false, 0.0, m)
                    }
                }
                PixelFormat::Mjpg => {
                    if !rate_ok && !heartbeat_due && !preview_needed {
                        (false, false, 0.0, last_mad)
                    } else if let Err(e) = scratch.decode_to_rgb(frame) {
                        warn!("MJPG decode failed: {e:#}");
                        (false, false, 0.0, last_mad)
                    } else {
                        let m = scratch.rgb_motion_score(cam_w as usize, cam_h as usize);
                        let trigger = (rate_ok && (m >= cfg.sampling.motion_threshold || tracker.has_active()))
                            || heartbeat_due;
                        (trigger, true, 0.0, m)
                    }
                }
            },
            Err(e) => {
                warn!("camera '{}' disconnected/errored: {e:#}; re-selecting", cam_label);
                drop(frame_result);
                camera = None;
                backoff_secs = 0; // Immediate fallback switch attempt.
                last_open_attempt = Instant::now() - Duration::from_secs(60);
                continue;
            }
        };
        last_mad = mad;

        if should_detect {
            last_detect = now;
            detect_count += 1;

            let det_t0 = Instant::now();
            let scale = if det_scale > 0.0 {
                det_scale
            } else {
                letterbox_rgb_to_scrfd_nchw(
                    &scratch.rgb,
                    cam_w as usize,
                    cam_h as usize,
                    det_size,
                    &mut det_tensor,
                )
            };
            let dets = match detector.detect(&det_tensor, scale, cam_w, cam_h) {
                Ok(d) => d,
                Err(e) => {
                    warn!("detection failed: {e:#}");
                    Vec::new()
                }
            };
            last_det_ms = det_t0.elapsed().as_secs_f32() * 1000.0;
            last_faces = dets.len();

            // Decode full-res YUYV -> RGB only when at least one face was actually detected.
            if !dets.is_empty() && !rgb_ready
                && let Ok(ref frame) = frame_result
                && let Err(e) = scratch.decode_to_rgb(frame)
            {
                warn!("YUYV convert failed: {e:#}");
            }

            let track_ids = tracker.update(&dets, now);
            let refresh_dur = Duration::from_secs_f32(cfg.sampling.track_refresh_secs);

            for (det, tid) in dets.iter().zip(track_ids.iter().copied()) {
                let ok = align_face_rgb(
                    &scratch.rgb,
                    cam_w as usize,
                    cam_h as usize,
                    &det.landmarks,
                    emb_size,
                    &mut aligned_rgb,
                );
                if !ok {
                    continue;
                }
                let q = assess_face(det, &aligned_rgb, emb_size, &cfg.quality);
                let (want_embed, want_emotion_preview) = match tracker.get_mut(tid) {
                    Some(trk) => {
                        trk.last_quality = q.score;
                        (
                            q.accepted && trk.should_embed(now, q.score, refresh_dur),
                            preview_active
                                && emotion_clf.is_some()
                                && trk.should_eval_emotion(now, emo_interval),
                        )
                    }
                    None => continue,
                };

                // Run emotion inference only when preview is open (throttled) or when embedding/alerting.
                if let Some(ref mut emo) = emotion_clf
                    && (want_emotion_preview || (want_embed && cfg.emotion.include_in_notify))
                {
                    let emo_t0 = Instant::now();
                    crop_padded_rgb_to_imagenet_nchw(
                        &scratch.rgb,
                        cam_w as usize,
                        cam_h as usize,
                        det.bbox,
                        cfg.emotion.bbox_padding,
                        emo_size,
                        &mut emo_tensor,
                    );
                    match emo.classify(&emo_tensor) {
                        Ok(probs) => {
                            if let Some(trk) = tracker.get_mut(tid) {
                                trk.update_emotion(probs, cfg.emotion.ema_alpha, now);
                            }
                        }
                        Err(e) => warn!("emotion inference failed: {e:#}"),
                    }
                    last_emo_ms = emo_t0.elapsed().as_secs_f32() * 1000.0;
                }

                if !want_embed {
                    continue;
                }

                let emb_t0 = Instant::now();
                rgb_hwc_to_nchw_norm(&aligned_rgb, emb_size, &mut emb_tensor);
                let emb = match embedder.embed(&emb_tensor) {
                    Ok(v) => v,
                    Err(e) => {
                        warn!("embedding failed: {e:#}");
                        continue;
                    }
                };
                last_emb_ms = emb_t0.elapsed().as_secs_f32() * 1000.0;
                let crop_jpeg = match encode_rgb_jpeg(&aligned_rgb, emb_size as u16, emb_size as u16, 82) {
                    Ok(b) => b,
                    Err(e) => {
                        warn!("crop JPEG encode failed: {e:#}");
                        continue;
                    }
                };

                let Some(trk) = tracker.get_mut(tid) else {
                    continue;
                };
                trk.mark_embedded(now, q.score);
                let bbox_size = q.min_side_px.round() as i32;
                let trk_emotion = if cfg.emotion.include_in_notify {
                    trk.emotion_label.map(|l| (l, trk.emotion_score))
                } else {
                    None
                };
                match clusterer.ingest(
                    &store,
                    trk,
                    emb,
                    q.score,
                    bbox_size,
                    crop_jpeg,
                    &cam_label,
                    &cfg.clustering,
                ) {
                    Ok(outcome) => {
                        if matches!(outcome.kind, MatchKind::ConfidentMatch | MatchKind::NewCluster) {
                            trk.person_name = outcome.person_name.clone();
                            trk.last_sim = outcome.similarity;
                        }
                        let abs_crop = outcome
                            .crop_path
                            .as_deref()
                            .map(|rel| cfg.storage.crops_dir.join(rel));
                        match outcome.kind {
                            MatchKind::ConfidentMatch => {
                                if let Some(ref pname) = outcome.person_name
                                    && outcome.notify_enabled
                                {
                                    notifier.notify_person(
                                        pname,
                                        outcome.similarity,
                                        &cam_label,
                                        trk_emotion,
                                        abs_crop.as_deref(),
                                    );
                                }
                            }
                            MatchKind::NewCluster => {
                                info!("created new unlabeled cluster #{}", outcome.cluster_id);
                                notifier.notify_unknown(
                                    outcome.cluster_id,
                                    &cam_label,
                                    abs_crop.as_deref(),
                                );
                            }
                            MatchKind::AmbiguousReview | MatchKind::PendingSeed => {}
                        }
                    }
                    Err(e) => warn!("clustering ingest failed: {e:#}"),
                }
            }

            // Publish lightweight overlay snapshot only when someone is viewing the live preview.
            if preview_active {
                let mut faces_out = Vec::with_capacity(dets.len());
                for (det, tid) in dets.iter().zip(track_ids.iter().copied()) {
                    let (label, cluster_id, identified, match_score, quality, emotion, emotion_score) =
                        match tracker.get(tid) {
                            Some(trk) => {
                                let (lbl, ident) = if let Some(ref pname) = trk.person_name {
                                    (pname.clone(), true)
                                } else if let Some(cid) = trk.assigned_cluster {
                                    (format!("Cluster #{cid}"), false)
                                } else {
                                    ("Detecting…".to_string(), false)
                                };
                                (
                                    lbl,
                                    trk.assigned_cluster,
                                    ident,
                                    trk.last_sim,
                                    trk.last_quality,
                                    trk.emotion_label.map(|s| s.to_string()),
                                    trk.emotion_label.map(|_| trk.emotion_score),
                                )
                            }
                            None => ("Detecting…".to_string(), None, false, 0.0, 0.0, None, None),
                        };
                    faces_out.push(LiveFace {
                        track_id: tid,
                        bbox: det.bbox,
                        frame_w: cam_w,
                        frame_h: cam_h,
                        label,
                        cluster_id,
                        identified,
                        match_score,
                        quality,
                        emotion,
                        emotion_score,
                    });
                }
                if let Ok(mut lf) = shared.live_faces.lock() {
                    *lf = faces_out;
                }
            }
        }

        if !preview_active
            && let Ok(mut lf) = shared.live_faces.lock()
            && !lf.is_empty()
        {
            lf.clear();
        }

        // Lazy JPEG preview: ZERO encode cost unless a browser tab has live preview open.
        if preview_needed {
            last_preview_pub = Instant::now();
            if let Ok(jpeg) = encode_rgb_jpeg(&scratch.rgb, cam_w as u16, cam_h as u16, 65) {
                shared.publish_preview(jpeg);
            }
        }

        if detect_window_start.elapsed() >= Duration::from_secs(2) {
            measured_fps = detect_count as f32 / detect_window_start.elapsed().as_secs_f32();
            detect_window_start = Instant::now();
            detect_count = 0;
        }

        if last_status_upd.elapsed() >= Duration::from_millis(500) {
            last_status_upd = Instant::now();
            let mem = ProcMemory::read_self();
            if let Ok(mut s) = shared.status.lock() {
                s.camera_name = cam_label;
                s.camera_path = cam_path;
                s.camera_format = cam_fmt.as_str().into();
                s.using_fallback = is_fallback;
                s.camera_error = None;
                s.detect_fps = measured_fps;
                s.det_ms = last_det_ms;
                s.emb_ms = last_emb_ms;
                s.emo_ms = last_emo_ms;
                s.faces_in_view = last_faces;
                s.last_motion_mad = last_mad;
                s.rss_mb = mem.rss_mb();
                s.hwm_mb = mem.hwm_mb();
                s.swap_mb = mem.vm_swap_kb as f64 / 1024.0;
                s.uptime_secs = started_at.elapsed().as_secs();
            }
        }
    }

    if let Ok(mut s) = shared.status.lock() {
        s.running = false;
    }
    info!("capture loop exiting cleanly");
    Ok(())
}
