use anyhow::Result;
use camface_core::{AppConfig, ProcMemory};
use camface_infer::{EdgeFaceEmbedder, EmotionClassifier, ScrfdDetector, init_ort};
use std::time::Instant;

pub fn run_bench(cfg: &AppConfig, iters: usize) -> Result<()> {
    let mem0 = ProcMemory::read_self();
    println!(
        "Baseline RSS: {:.2} MB (HWM: {:.2} MB)",
        mem0.rss_mb(),
        mem0.hwm_mb()
    );

    init_ort(&cfg.inference.ort_dylib_path)?;
    let mut detector = ScrfdDetector::load(&cfg.inference)?;
    let mem1 = ProcMemory::read_self();
    println!(
        "After detector load ({}, threads={}, mem_arena={}): RSS {:.2} MB (HWM {:.2} MB)",
        cfg.inference.detector_model.display(),
        cfg.inference.threads,
        cfg.inference.mem_arena,
        mem1.rss_mb(),
        mem1.hwm_mb()
    );

    let mut embedder = EdgeFaceEmbedder::load(&cfg.inference)?;
    let mem2 = ProcMemory::read_self();
    println!(
        "After embedder load ({}, dim={}): RSS {:.2} MB (HWM {:.2} MB)",
        cfg.inference.embedder_model.display(),
        embedder.dim,
        mem2.rss_mb(),
        mem2.hwm_mb()
    );

    let mut emotion_clf = if cfg.emotion.enabled && cfg.emotion.model_path.exists() {
        let clf = EmotionClassifier::load(&cfg.emotion, &cfg.inference)?;
        let mem_e = ProcMemory::read_self();
        println!(
            "After emotion load ({}, {}x{}): RSS {:.2} MB (HWM {:.2} MB)",
            cfg.emotion.model_path.display(),
            clf.input_size,
            clf.input_size,
            mem_e.rss_mb(),
            mem_e.hwm_mb()
        );
        Some(clf)
    } else {
        None
    };

    let det_buf = vec![0.1f32; 3 * detector.input_size * detector.input_size];
    let emb_buf = vec![0.1f32; 3 * embedder.input_size * embedder.input_size];
    let emo_buf = emotion_clf
        .as_ref()
        .map(|c| vec![0.1f32; 3 * c.input_size * c.input_size]);

    // Warmup
    let _ = detector.detect(&det_buf, 0.5, cfg.camera.width, cfg.camera.height)?;
    let _ = embedder.embed(&emb_buf)?;
    if let (Some(clf), Some(buf)) = (&mut emotion_clf, &emo_buf) {
        let _ = clf.classify(buf)?;
    }

    let mut det_ms = Vec::with_capacity(iters);
    let mut emb_ms = Vec::with_capacity(iters);
    let mut emo_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let _ = detector.detect(&det_buf, 0.5, cfg.camera.width, cfg.camera.height)?;
        det_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        let t1 = Instant::now();
        let _ = embedder.embed(&emb_buf)?;
        emb_ms.push(t1.elapsed().as_secs_f64() * 1000.0);

        if let (Some(clf), Some(buf)) = (&mut emotion_clf, &emo_buf) {
            let t2 = Instant::now();
            let _ = clf.classify(buf)?;
            emo_ms.push(t2.elapsed().as_secs_f64() * 1000.0);
        }
    }

    det_ms.sort_by(|a, b| a.total_cmp(b));
    emb_ms.sort_by(|a, b| a.total_cmp(b));
    emo_ms.sort_by(|a, b| a.total_cmp(b));
    let p50 = |v: &[f64]| v[v.len() / 2];
    let p95 = |v: &[f64]| v[((v.len() as f64 * 0.95) as usize).min(v.len() - 1)];

    let mem3 = ProcMemory::read_self();
    println!(
        "SCRFD ({}x{}): p50={:.2} ms  p95={:.2} ms",
        detector.input_size,
        detector.input_size,
        p50(&det_ms),
        p95(&det_ms)
    );
    println!(
        "Embedder ({}x{}): p50={:.2} ms  p95={:.2} ms",
        embedder.input_size,
        embedder.input_size,
        p50(&emb_ms),
        p95(&emb_ms)
    );
    if !emo_ms.is_empty() {
        let s = emotion_clf.as_ref().unwrap().input_size;
        println!(
            "Emotion ({s}x{s}): p50={:.2} ms  p95={:.2} ms",
            p50(&emo_ms),
            p95(&emo_ms)
        );
    }
    println!(
        "Post-bench RSS: {:.2} MB (HWM: {:.2} MB, Swap: {:.2} MB)",
        mem3.rss_mb(),
        mem3.hwm_mb(),
        mem3.vm_swap_kb as f64 / 1024.0
    );
    Ok(())
}
