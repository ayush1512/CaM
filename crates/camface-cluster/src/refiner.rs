use anyhow::Result;
use camface_core::{ClusteringConfig, cosine_similarity, l2_normalize, now_unix_secs};
use camface_store::{ClusterRecord, Store};
use log::info;

/// Recompute a cluster's clean centroid and greedy farthest-point diverse sub-centroids
/// from its stored core/seed samples (instant CPU "training" after label/merge/split).
pub fn rebuild_cluster_vectors(
    store: &Store,
    cluster_id: i64,
    max_sub_centroids: usize,
) -> Result<()> {
    let samples = store.load_cluster_core_samples(cluster_id)?;
    if samples.is_empty() {
        return Ok(());
    }
    let dim = samples[0].embedding.len();
    let mut centroid = vec![0.0f32; dim];
    let mut last_seen = 0i64;
    for s in &samples {
        let w = 0.5 + s.quality;
        for (cv, ev) in centroid.iter_mut().zip(s.embedding.iter()) {
            *cv += *ev * w;
        }
        last_seen = last_seen.max(s.captured_at);
    }
    l2_normalize(&mut centroid);

    // Greedy farthest-point exemplar selection starting from highest-quality sample.
    let mut subs = vec![samples[0].embedding.clone()];
    while subs.len() < max_sub_centroids && subs.len() < samples.len() {
        let mut best_idx = None;
        let mut best_min_dist = f32::NEG_INFINITY;
        for (i, s) in samples.iter().enumerate() {
            let max_sim = subs
                .iter()
                .map(|ex| cosine_similarity(ex, &s.embedding))
                .fold(-1.0f32, f32::max);
            let min_dist = 1.0 - max_sim;
            let score = min_dist * 0.75 + s.quality * 0.25;
            if max_sim < 0.96 && score > best_min_dist {
                best_min_dist = score;
                best_idx = Some(i);
            }
        }
        let Some(idx) = best_idx else { break };
        subs.push(samples[idx].embedding.clone());
    }

    store.update_cluster_vectors(
        cluster_id,
        &centroid,
        &subs,
        samples.len() as i64,
        last_seen.max(now_unix_secs()),
    )?;
    Ok(())
}

/// Deterministic weighted Chinese Whispers graph clustering.
/// Returns a cluster label index per node (`0..nodes.len()`).
pub fn chinese_whispers(embeddings: &[Vec<f32>], edge_threshold: f32, max_iters: usize, seed: u64) -> Vec<usize> {
    let n = embeddings.len();
    if n == 0 {
        return Vec::new();
    }

    // Build weighted adjacency list using cosine similarity >= edge_threshold.
    let mut adj: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n];
    for i in 0..n {
        for j in (i + 1)..n {
            let sim = cosine_similarity(&embeddings[i], &embeddings[j]);
            if sim >= edge_threshold {
                adj[i].push((j, sim));
                adj[j].push((i, sim));
            }
        }
    }

    let mut labels: Vec<usize> = (0..n).collect();
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng_state = seed;

    for _iter in 0..max_iters {
        // Fisher-Yates shuffle with xorshift64 for zero-dependency deterministic randomness.
        for i in (1..n).rev() {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            let j = (rng_state as usize) % (i + 1);
            order.swap(i, j);
        }

        let mut changed = false;
        for &u in &order {
            if adj[u].is_empty() {
                continue;
            }
            let mut weights: Vec<(usize, f32)> = Vec::new();
            for &(v, w) in &adj[u] {
                let lbl = labels[v];
                if let Some(entry) = weights.iter_mut().find(|(l, _)| *l == lbl) {
                    entry.1 += w;
                } else {
                    weights.push((lbl, w));
                }
            }
            weights.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let best_lbl = weights[0].0;
            if best_lbl != labels[u] {
                labels[u] = best_lbl;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    labels
}

fn cluster_pair_similarity(a: &ClusterRecord, b: &ClusterRecord) -> f32 {
    let mut best = cosine_similarity(&a.centroid, &b.centroid);
    for sa in &a.sub_centroids {
        let s = cosine_similarity(sa, &b.centroid);
        if s > best {
            best = s;
        }
    }
    for sb in &b.sub_centroids {
        let s = cosine_similarity(&a.centroid, sb);
        if s > best {
            best = s;
        }
    }
    best
}

/// Run periodic Chinese Whispers refinement over active clusters and emit non-destructive
/// `merge_suggestions`. Never auto-merges labeled/locked persons.
pub fn run_refinement_pass(store: &Store, dim: usize, cfg: &ClusteringConfig) -> Result<usize> {
    let clusters = store.load_active_clusters(dim)?;
    if clusters.len() < 2 {
        return Ok(0);
    }

    let centroids: Vec<Vec<f32>> = clusters.iter().map(|c| c.centroid.clone()).collect();
    let groups = chinese_whispers(&centroids, cfg.t_cw, 20, 0xCA11_FACE_2026);
    let mut suggestions = 0usize;

    for i in 0..clusters.len() {
        for j in (i + 1)..clusters.len() {
            // Never suggest merging two differently labeled locked persons.
            if let (Some(pa), Some(pb)) = (clusters[i].person_id, clusters[j].person_id)
                && pa != pb
            {
                continue;
            }
            let sim = cluster_pair_similarity(&clusters[i], &clusters[j]);
            if groups[i] == groups[j] || sim >= cfg.t_cw {
                store.upsert_merge_suggestion(clusters[i].id, clusters[j].id, sim)?;
                suggestions += 1;
            }
        }
    }

    info!(
        "refinement pass evaluated {} active clusters -> {} merge suggestions",
        clusters.len(),
        suggestions
    );
    Ok(suggestions)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chinese_whispers_separates_two_clusters_and_outlier() {
        let mut a1 = vec![1.0, 0.05, 0.0];
        let mut a2 = vec![0.98, 0.12, 0.0];
        let mut b1 = vec![0.0, 1.0, 0.05];
        let mut b2 = vec![0.08, 0.99, 0.02];
        let mut out = vec![0.0, 0.0, 1.0];
        for v in [&mut a1, &mut a2, &mut b1, &mut b2, &mut out] {
            l2_normalize(v);
        }
        let labels = chinese_whispers(&[a1, a2, b1, b2, out], 0.65, 20, 42);
        assert_eq!(labels[0], labels[1]);
        assert_eq!(labels[2], labels[3]);
        assert_ne!(labels[0], labels[2]);
        assert_ne!(labels[4], labels[0]);
        assert_ne!(labels[4], labels[2]);
    }
}
