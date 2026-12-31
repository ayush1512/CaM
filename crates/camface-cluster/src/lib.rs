pub mod online;
pub mod refiner;

#[cfg(test)]
mod tests {
    use super::online::{MatchKind, OnlineClusterer};
    use camface_core::{ClusteringConfig, l2_normalize};
    use camface_store::Store;
    use camface_vision::tracker::Tracklet;
    use std::fs;
    use std::time::Instant;

    fn make_track(id: u64) -> Tracklet {
        Tracklet {
            id,
            bbox: [100.0, 100.0, 200.0, 200.0],
            last_seen: Instant::now(),
            hits: 1,
            best_quality: 0.8,
            last_quality: 0.8,
            last_embed_at: None,
            assigned_cluster: None,
            person_name: None,
            last_sim: 0.0,
            emotion_probs: None,
            emotion_label: None,
            emotion_score: 0.0,
            last_emotion_at: None,
            pending_seeds: Vec::new(),
        }
    }

    #[test]
    fn online_hysteresis_blocks_singleton_and_prevents_drift() {
        let dir = std::env::temp_dir().join(format!("camface_clu_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = Store::open(&dir.join("test.db"), &dir.join("crops")).unwrap();
        let cfg = ClusteringConfig {
            t_high: 0.70,
            t_low: 0.45,
            min_track_confirm_hits: 2,
            min_track_agree_sim: 0.65,
            ..Default::default()
        };
        let mut clusterer = OnlineClusterer::load(&store, 3).unwrap();

        let mut trk = make_track(1);
        let mut e1 = vec![1.0, 0.0, 0.0];
        l2_normalize(&mut e1);
        let r1 = clusterer
            .ingest(&store, &mut trk, e1.clone(), 0.9, 100, b"a".to_vec(), "W100", &cfg)
            .unwrap();
        assert_eq!(r1.kind, MatchKind::PendingSeed);

        let mut e2 = vec![0.98, 0.1, 0.0];
        l2_normalize(&mut e2);
        let r2 = clusterer
            .ingest(&store, &mut trk, e2, 0.9, 100, b"b".to_vec(), "W100", &cfg)
            .unwrap();
        assert_eq!(r2.kind, MatchKind::NewCluster);
        let orig_centroid = clusterer.clusters[0].centroid.clone();

        // Ambiguous vector: cos ~ 0.55 (between t_low=0.45 and t_high=0.70) must NOT move centroid.
        let mut amb = vec![0.55, 0.835, 0.0];
        l2_normalize(&mut amb);
        let mut trk2 = make_track(2);
        let r3 = clusterer
            .ingest(&store, &mut trk2, amb, 0.6, 90, b"c".to_vec(), "W100", &cfg)
            .unwrap();
        assert_eq!(r3.kind, MatchKind::AmbiguousReview);
        assert_eq!(clusterer.clusters[0].centroid, orig_centroid);

        let _ = fs::remove_dir_all(dir);
    }
}
