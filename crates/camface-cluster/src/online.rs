use anyhow::Result;
use camface_core::{ClusteringConfig, cosine_similarity, l2_normalize, now_unix_secs};
use camface_store::{ClusterRecord, Store};
use camface_vision::tracker::{PendingSeed, Tracklet};

#[derive(Debug, Clone)]
pub struct MatchOutcome {
    pub cluster_id: i64,
    pub person_id: Option<i64>,
    pub person_name: Option<String>,
    pub notify_enabled: bool,
    pub similarity: f32,
    pub crop_path: Option<String>,
    pub kind: MatchKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatchKind {
    ConfidentMatch,
    AmbiguousReview,
    NewCluster,
    PendingSeed,
}

pub struct OnlineClusterer {
    pub clusters: Vec<ClusterRecord>,
    pub dim: usize,
}

impl OnlineClusterer {
    pub fn load(store: &Store, dim: usize) -> Result<Self> {
        let clusters = store.load_active_clusters(dim)?;
        Ok(Self { clusters, dim })
    }

    pub fn reload(&mut self, store: &Store) -> Result<()> {
        self.clusters = store.load_active_clusters(self.dim)?;
        Ok(())
    }

    /// Find best active cluster matching `embedding` by max cosine similarity across centroid + sub-centroids.
    pub fn best_match(&self, embedding: &[f32]) -> Option<(usize, f32)> {
        let mut best_idx = None;
        let mut best_sim = f32::NEG_INFINITY;
        for (i, c) in self.clusters.iter().enumerate() {
            let mut sim = cosine_similarity(&c.centroid, embedding);
            for sub in &c.sub_centroids {
                let s = cosine_similarity(sub, embedding);
                if s > sim {
                    sim = s;
                }
            }
            if sim > best_sim {
                best_sim = sim;
                best_idx = Some(i);
            }
        }
        best_idx.map(|i| (i, best_sim))
    }

    /// Process a single high-quality aligned face embedding using 3-band hysteresis:
    /// - `sim >= t_high`: confident match, update sighting & optionally diverse sub-centroids.
    /// - `t_low <= sim < t_high`: ambiguous review queue (does NOT mutate centroid -> zero drift).
    /// - `sim < t_low`: buffer in tracklet until `min_track_confirm_hits` agree before creating a cluster.
    #[allow(clippy::too_many_arguments)]
    pub fn ingest(
        &mut self,
        store: &Store,
        tracklet: &mut Tracklet,
        embedding: Vec<f32>,
        quality: f32,
        bbox_size: i32,
        crop_jpeg: Vec<u8>,
        camera_name: &str,
        cfg: &ClusteringConfig,
    ) -> Result<MatchOutcome> {
        let now = now_unix_secs();

        if let Some((idx, sim)) = self.best_match(&embedding) {
            let cid = self.clusters[idx].id;
            let pid = self.clusters[idx].person_id;
            let pname = self.clusters[idx].person_name.clone();
            let notify_enabled = self.clusters[idx].notify_enabled;

            if sim >= cfg.t_high {
                let save_crop = should_save_crop(&self.clusters[idx], &embedding, quality);
                let crop_path = store.with_tx(|st| {
                    let (_sid, cp) = st.insert_sample(
                        Some(cid),
                        tracklet.id,
                        &embedding,
                        quality,
                        bbox_size,
                        sim,
                        "core",
                        now,
                        if save_crop { Some(&crop_jpeg) } else { None },
                    )?;
                    tracklet.assigned_cluster = Some(cid);
                    tracklet.pending_seeds.clear();

                    // Update cluster centroid only slightly if unlabeled (labeled people stay anchored via explicit refit).
                    let c = &mut self.clusters[idx];
                    c.sample_count += 1;
                    c.last_seen = now;
                    let novel_pose = max_sim_to_exemplars(&c.sub_centroids, &embedding) < 0.80;
                    if c.person_id.is_none() {
                        let w = 1.0 / (c.sample_count.min(40) as f32);
                        for (cv, ev) in c.centroid.iter_mut().zip(embedding.iter()) {
                            *cv = *cv * (1.0 - w) + *ev * w;
                        }
                        l2_normalize(&mut c.centroid);
                    }
                    if novel_pose && c.sub_centroids.len() < cfg.max_sub_centroids {
                        c.sub_centroids.push(embedding);
                    }
                    st.update_cluster_vectors(
                        c.id,
                        &c.centroid,
                        &c.sub_centroids,
                        c.sample_count,
                        now,
                    )?;
                    st.record_sighting(cid, pid, camera_name, now, sim, cfg.sighting_gap_secs)?;
                    if save_crop {
                        let _ = st.prune_cluster_crops(cid, cfg.max_crops_per_cluster);
                    }
                    Ok(cp)
                })?;

                return Ok(MatchOutcome {
                    cluster_id: cid,
                    person_id: pid,
                    person_name: pname,
                    notify_enabled,
                    similarity: sim,
                    crop_path,
                    kind: MatchKind::ConfidentMatch,
                });
            }

            if sim >= cfg.t_low {
                let (_sid, crop_path) = store.insert_sample(
                    Some(cid),
                    tracklet.id,
                    &embedding,
                    quality,
                    bbox_size,
                    sim,
                    "ambiguous",
                    now,
                    Some(&crop_jpeg),
                )?;
                return Ok(MatchOutcome {
                    cluster_id: cid,
                    person_id: pid,
                    person_name: pname,
                    notify_enabled: false,
                    similarity: sim,
                    crop_path,
                    kind: MatchKind::AmbiguousReview,
                });
            }
        }

        // Unknown: require mutually agreeing tracklet detections before spawning a new cluster.
        tracklet.pending_seeds.push(PendingSeed {
            embedding,
            quality,
            bbox_size,
            crop_jpeg,
            captured_at: now,
        });

        let need = cfg.min_track_confirm_hits.max(1);
        if tracklet.pending_seeds.len() < need {
            return Ok(MatchOutcome {
                cluster_id: 0,
                person_id: None,
                person_name: None,
                notify_enabled: false,
                similarity: 0.0,
                crop_path: None,
                kind: MatchKind::PendingSeed,
            });
        }

        // Verify that the newest seed agrees with at least `need - 1` earlier seeds.
        let latest = tracklet.pending_seeds.last().unwrap();
        let agreeing: Vec<usize> = tracklet
            .pending_seeds
            .iter()
            .enumerate()
            .filter(|(_, s)| cosine_similarity(&s.embedding, &latest.embedding) >= cfg.min_track_agree_sim)
            .map(|(i, _)| i)
            .collect();

        if agreeing.len() < need {
            // Bound seed buffer so memory never grows on noisy frames.
            if tracklet.pending_seeds.len() > 5 {
                tracklet.pending_seeds.remove(0);
            }
            return Ok(MatchOutcome {
                cluster_id: 0,
                person_id: None,
                person_name: None,
                notify_enabled: false,
                similarity: 0.0,
                crop_path: None,
                kind: MatchKind::PendingSeed,
            });
        }

        // Compute normalized centroid of agreeing seeds and spawn cluster.
        let mut centroid = vec![0.0f32; self.dim];
        for &i in &agreeing {
            for (cv, ev) in centroid.iter_mut().zip(tracklet.pending_seeds[i].embedding.iter()) {
                *cv += *ev;
            }
        }
        l2_normalize(&mut centroid);

        let (cid, first_crop, added, subs) = store.with_tx(|st| {
            let cid = st.create_cluster(&centroid, now)?;
            let seeds: Vec<PendingSeed> = std::mem::take(&mut tracklet.pending_seeds);
            let mut first_crop = None;
            let mut added = 0i64;
            let mut subs = Vec::new();
            for (i, s) in seeds.into_iter().enumerate() {
                if agreeing.contains(&i) {
                    let (_sid, cp) = st.insert_sample(
                        Some(cid),
                        tracklet.id,
                        &s.embedding,
                        s.quality,
                        s.bbox_size,
                        1.0,
                        "seed",
                        s.captured_at,
                        Some(&s.crop_jpeg),
                    )?;
                    if first_crop.is_none() {
                        first_crop = cp;
                    }
                    if subs.len() < cfg.max_sub_centroids {
                        subs.push(s.embedding);
                    }
                    added += 1;
                }
            }
            st.update_cluster_vectors(cid, &centroid, &subs, added, now)?;
            st.record_sighting(cid, None, camera_name, now, 1.0, cfg.sighting_gap_secs)?;
            Ok((cid, first_crop, added, subs))
        })?;
        tracklet.assigned_cluster = Some(cid);

        self.clusters.push(ClusterRecord {
            id: cid,
            person_id: None,
            person_name: None,
            notify_enabled: true,
            state: "active".into(),
            centroid,
            sub_centroids: subs,
            sample_count: added,
            first_seen: now,
            last_seen: now,
        });

        Ok(MatchOutcome {
            cluster_id: cid,
            person_id: None,
            person_name: None,
            notify_enabled: false,
            similarity: 1.0,
            crop_path: first_crop,
            kind: MatchKind::NewCluster,
        })
    }
}

fn max_sim_to_exemplars(exemplars: &[Vec<f32>], emb: &[f32]) -> f32 {
    exemplars
        .iter()
        .map(|e| cosine_similarity(e, emb))
        .fold(-1.0f32, f32::max)
}

fn should_save_crop(cluster: &ClusterRecord, emb: &[f32], quality: f32) -> bool {
    if cluster.sample_count < 8 {
        return true;
    }
    let max_sim = max_sim_to_exemplars(&cluster.sub_centroids, emb);
    // Always keep novel pose/lighting crops or exceptionally sharp captures.
    max_sim < 0.85 || quality > 0.72
}
