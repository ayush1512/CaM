use anyhow::{Context, Result, anyhow};
use camface_core::{
    bytes_to_f32_vec, cosine_similarity, f32_slice_to_bytes, now_unix_secs, pack_multi_embeddings,
    unpack_multi_embeddings,
};
use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize)]
pub struct PersonRow {
    pub id: i64,
    pub name: String,
    pub locked: bool,
    pub ignored: bool,
    pub notify_enabled: bool,
    pub notes: Option<String>,
    pub created_at: i64,
    pub cluster_count: i64,
    pub sample_count: i64,
    pub last_seen: Option<i64>,
    pub cover_crop: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ClusterRecord {
    pub id: i64,
    pub person_id: Option<i64>,
    pub person_name: Option<String>,
    pub notify_enabled: bool,
    pub state: String,
    pub centroid: Vec<f32>,
    pub sub_centroids: Vec<Vec<f32>>,
    pub sample_count: i64,
    pub first_seen: i64,
    pub last_seen: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ClusterSummary {
    pub id: i64,
    pub person_id: Option<i64>,
    pub person_name: Option<String>,
    pub notify_enabled: bool,
    pub state: String,
    pub sample_count: i64,
    pub first_seen: i64,
    pub last_seen: i64,
    pub crops: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SampleRow {
    pub id: i64,
    pub cluster_id: Option<i64>,
    pub crop_path: Option<String>,
    pub quality: f32,
    pub bbox_size: i32,
    pub confidence: f32,
    pub status: String,
    pub captured_at: i64,
}

#[derive(Debug, Clone)]
pub struct SampleWithEmbedding {
    pub id: i64,
    pub cluster_id: Option<i64>,
    pub embedding: Vec<f32>,
    pub crop_path: Option<String>,
    pub quality: f32,
    pub status: String,
    pub captured_at: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct SightingRow {
    pub id: i64,
    pub cluster_id: i64,
    pub person_id: Option<i64>,
    pub person_name: Option<String>,
    pub camera_name: String,
    pub started_at: i64,
    pub ended_at: i64,
    pub best_sim: f32,
    pub frames_seen: i64,
    pub cover_crop: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MergeSuggestionRow {
    pub id: i64,
    pub cluster_a: i64,
    pub cluster_b: i64,
    pub name_a: Option<String>,
    pub name_b: Option<String>,
    pub crop_a: Option<String>,
    pub crop_b: Option<String>,
    pub count_a: i64,
    pub count_b: i64,
    pub similarity: f32,
    pub status: String,
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct StorageStats {
    pub persons: i64,
    pub active_clusters: i64,
    pub unlabeled_clusters: i64,
    pub ambiguous_samples: i64,
    pub pending_suggestions: i64,
    pub total_samples: i64,
    pub disk_bytes: u64,
}

pub struct Store {
    conn: Connection,
    pub crops_dir: PathBuf,
}

impl Store {
    pub fn open(db_path: &Path, crops_dir: &Path) -> Result<Self> {
        if let Some(parent) = db_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create {}", parent.display()))?;
        }
        fs::create_dir_all(crops_dir)
            .with_context(|| format!("failed to create {}", crops_dir.display()))?;

        let conn = Connection::open(db_path)
            .with_context(|| format!("failed to open SQLite DB {}", db_path.display()))?;
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        conn.execute_batch(include_str!("schema.sql"))
            .context("failed to initialize SQLite schema")?;

        Ok(Self {
            conn,
            crops_dir: crops_dir.to_path_buf(),
        })
    }

    pub fn ensure_model_meta(&self, model_id: &str, dim: usize, sha256: &str) -> Result<()> {
        let existing: Option<(String, i64, String)> = self
            .conn
            .query_row(
                "SELECT model_id, dim, sha256 FROM model_meta WHERE id = 1",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;

        match existing {
            None => {
                self.conn.execute(
                    "INSERT INTO model_meta (id, model_id, dim, sha256, created_at) VALUES (1, ?1, ?2, ?3, ?4)",
                    params![model_id, dim as i64, sha256, now_unix_secs()],
                )?;
                Ok(())
            }
            Some((old_id, old_dim, _old_sha)) => {
                if old_id != model_id || old_dim != dim as i64 {
                    return Err(anyhow!(
                        "database was created with embedder '{old_id}' (dim={old_dim}), cannot mix with '{model_id}' (dim={dim}). Use a fresh db_path or delete the old database."
                    ));
                }
                Ok(())
            }
        }
    }

    pub fn save_crop(&self, cluster_id: i64, sample_id: i64, jpeg_bytes: &[u8]) -> Result<String> {
        let rel = format!("{cluster_id}/{sample_id}.jpg");
        let dir = self.crops_dir.join(cluster_id.to_string());
        fs::create_dir_all(&dir)?;
        let abs = dir.join(format!("{sample_id}.jpg"));
        fs::write(&abs, jpeg_bytes)?;
        Ok(rel)
    }

    pub fn delete_crop_file(&self, rel: &str) {
        let path = self.crops_dir.join(rel);
        let _ = fs::remove_file(path);
    }

    pub fn load_active_clusters(&self, dim: usize) -> Result<Vec<ClusterRecord>> {
        let mut stmt = self.conn.prepare(
            "SELECT c.id, c.person_id, p.name, COALESCE(p.notify_enabled, 1), c.state,
                    c.centroid, c.sub_centroids, c.sample_count, c.first_seen, c.last_seen
             FROM clusters c
             LEFT JOIN persons p ON p.id = c.person_id
             WHERE c.state = 'active'",
        )?;
        let rows = stmt.query_map([], |r| {
            let centroid_b: Vec<u8> = r.get(5)?;
            let subs_b: Vec<u8> = r.get(6)?;
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, Option<i64>>(1)?,
                r.get::<_, Option<String>>(2)?,
                r.get::<_, i64>(3)? != 0,
                r.get::<_, String>(4)?,
                centroid_b,
                subs_b,
                r.get::<_, i64>(7)?,
                r.get::<_, i64>(8)?,
                r.get::<_, i64>(9)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (id, pid, pname, notify, state, cb, sb, count, first, last) = row?;
            let centroid = bytes_to_f32_vec(&cb)?;
            if centroid.len() != dim {
                continue;
            }
            let sub_centroids = unpack_multi_embeddings(&sb, dim).unwrap_or_default();
            out.push(ClusterRecord {
                id,
                person_id: pid,
                person_name: pname,
                notify_enabled: notify,
                state,
                centroid,
                sub_centroids,
                sample_count: count,
                first_seen: first,
                last_seen: last,
            });
        }
        Ok(out)
    }

    pub fn create_cluster(&self, centroid: &[f32], now: i64) -> Result<i64> {
        let cb = f32_slice_to_bytes(centroid);
        let sb = f32_slice_to_bytes(centroid);
        self.conn.execute(
            "INSERT INTO clusters (state, centroid, sub_centroids, sample_count, first_seen, last_seen)
             VALUES ('active', ?1, ?2, 0, ?3, ?3)",
            params![cb, sb, now],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn insert_sample(
        &self,
        cluster_id: Option<i64>,
        track_id: u64,
        embedding: &[f32],
        quality: f32,
        bbox_size: i32,
        confidence: f32,
        status: &str,
        captured_at: i64,
        crop_jpeg: Option<&[u8]>,
    ) -> Result<(i64, Option<String>)> {
        let emb_bytes = f32_slice_to_bytes(embedding);
        self.conn.execute(
            "INSERT INTO face_samples (cluster_id, track_id, embedding, quality, bbox_size, confidence, status, captured_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                cluster_id,
                track_id as i64,
                emb_bytes,
                quality,
                bbox_size,
                confidence,
                status,
                captured_at
            ],
        )?;
        let sample_id = self.conn.last_insert_rowid();

        let crop_rel = match (crop_jpeg, cluster_id) {
            (Some(bytes), Some(cid)) => {
                let rel = self.save_crop(cid, sample_id, bytes)?;
                self.conn.execute(
                    "UPDATE face_samples SET crop_path = ?1 WHERE id = ?2",
                    params![rel, sample_id],
                )?;
                Some(rel)
            }
            (Some(bytes), None) => {
                let rel = self.save_crop(0, sample_id, bytes)?;
                self.conn.execute(
                    "UPDATE face_samples SET crop_path = ?1 WHERE id = ?2",
                    params![rel, sample_id],
                )?;
                Some(rel)
            }
            _ => None,
        };

        if let Some(cid) = cluster_id
            && (status == "core" || status == "seed")
        {
            self.conn.execute(
                "UPDATE clusters SET sample_count = sample_count + 1, last_seen = MAX(last_seen, ?1) WHERE id = ?2",
                params![captured_at, cid],
            )?;
        }

        Ok((sample_id, crop_rel))
    }

    pub fn update_cluster_vectors(
        &self,
        cluster_id: i64,
        centroid: &[f32],
        sub_centroids: &[Vec<f32>],
        sample_count: i64,
        last_seen: i64,
    ) -> Result<()> {
        let cb = f32_slice_to_bytes(centroid);
        let sb = pack_multi_embeddings(sub_centroids);
        self.conn.execute(
            "UPDATE clusters SET centroid = ?1, sub_centroids = ?2, sample_count = ?3, last_seen = MAX(last_seen, ?4)
             WHERE id = ?5",
            params![cb, sb, sample_count, last_seen, cluster_id],
        )?;
        Ok(())
    }

    pub fn record_sighting(
        &self,
        cluster_id: i64,
        person_id: Option<i64>,
        camera_name: &str,
        now: i64,
        sim: f32,
        gap_secs: i64,
    ) -> Result<()> {
        let recent: Option<(i64, f32)> = self
            .conn
            .query_row(
                "SELECT id, best_sim FROM sightings
                 WHERE cluster_id = ?1 AND ended_at >= ?2
                 ORDER BY ended_at DESC LIMIT 1",
                params![cluster_id, now - gap_secs],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;

        if let Some((sid, best_sim)) = recent {
            self.conn.execute(
                "UPDATE sightings SET ended_at = ?1, best_sim = ?2, frames_seen = frames_seen + 1, person_id = ?3
                 WHERE id = ?4",
                params![now, best_sim.max(sim), person_id, sid],
            )?;
        } else {
            self.conn.execute(
                "INSERT INTO sightings (cluster_id, person_id, camera_name, started_at, ended_at, best_sim, frames_seen)
                 VALUES (?1, ?2, ?3, ?4, ?4, ?5, 1)",
                params![cluster_id, person_id, camera_name, now, sim],
            )?;
        }
        Ok(())
    }

    /// Run `f` inside a single immediate SQLite transaction (drastically cuts fsync stalls on NTFS/fuseblk).
    pub fn with_tx<T, F: FnOnce(&Store) -> Result<T>>(&self, f: F) -> Result<T> {
        self.conn.execute_batch("BEGIN IMMEDIATE;")?;
        match f(self) {
            Ok(val) => {
                self.conn.execute_batch("COMMIT;")?;
                Ok(val)
            }
            Err(e) => {
                let _ = self.conn.execute_batch("ROLLBACK;");
                Err(e)
            }
        }
    }

    /// Prune crops for a cluster down to `max_crops`, preserving highest-quality + most-diverse crops.
    pub fn prune_cluster_crops(&self, cluster_id: i64, max_crops: usize) -> Result<usize> {
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM face_samples WHERE cluster_id = ?1 AND crop_path IS NOT NULL",
            params![cluster_id],
            |r| r.get(0),
        )?;
        if (count as usize) <= max_crops {
            return Ok(0);
        }

        let mut stmt = self.conn.prepare(
            "SELECT id, embedding, crop_path, quality
             FROM face_samples
             WHERE cluster_id = ?1 AND crop_path IS NOT NULL
             ORDER BY quality DESC",
        )?;
        let rows: Vec<(i64, Vec<f32>, String, f32)> = stmt
            .query_map(params![cluster_id], |r| {
                let emb_b: Vec<u8> = r.get(1)?;
                Ok((
                    r.get::<_, i64>(0)?,
                    bytes_to_f32_vec(&emb_b).unwrap_or_default(),
                    r.get::<_, String>(2)?,
                    r.get::<_, f32>(3)?,
                ))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;

        if rows.len() <= max_crops {
            return Ok(0);
        }

        // Greedy keep: always keep highest quality first, then maximize diversity.
        let mut keep = vec![false; rows.len()];
        keep[0] = true;
        let mut kept_indices = vec![0usize];
        while kept_indices.len() < max_crops {
            let mut best_i = None;
            let mut best_score = f32::NEG_INFINITY;
            for (i, r) in rows.iter().enumerate() {
                if keep[i] {
                    continue;
                }
                let max_sim = kept_indices
                    .iter()
                    .map(|&ki| {
                        if r.1.len() == rows[ki].1.len() && !r.1.is_empty() {
                            cosine_similarity(&r.1, &rows[ki].1)
                        } else {
                            1.0
                        }
                    })
                    .fold(-1.0f32, f32::max);
                let div_score = r.3 * 0.55 + (1.0 - max_sim) * 0.45;
                if div_score > best_score {
                    best_score = div_score;
                    best_i = Some(i);
                }
            }
            let Some(i) = best_i else { break };
            keep[i] = true;
            kept_indices.push(i);
        }

        let mut pruned = 0;
        for (i, (sid, _emb, path, _q)) in rows.into_iter().enumerate() {
            if !keep[i] {
                self.delete_crop_file(&path);
                self.conn.execute(
                    "UPDATE face_samples SET crop_path = NULL WHERE id = ?1",
                    params![sid],
                )?;
                pruned += 1;
            }
        }
        Ok(pruned)
    }

    pub fn load_cluster_core_samples(&self, cluster_id: i64) -> Result<Vec<SampleWithEmbedding>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, cluster_id, embedding, crop_path, quality, status, captured_at
             FROM face_samples
             WHERE cluster_id = ?1 AND status IN ('core', 'seed')
             ORDER BY quality DESC",
        )?;
        let rows = stmt.query_map(params![cluster_id], |r| {
            let emb_b: Vec<u8> = r.get(2)?;
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, Option<i64>>(1)?,
                emb_b,
                r.get::<_, Option<String>>(3)?,
                r.get::<_, f32>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, i64>(6)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (id, cid, emb_b, crop, q, st, ts) = row?;
            out.push(SampleWithEmbedding {
                id,
                cluster_id: cid,
                embedding: bytes_to_f32_vec(&emb_b)?,
                crop_path: crop,
                quality: q,
                status: st,
                captured_at: ts,
            });
        }
        Ok(out)
    }

    pub fn get_or_create_person(&self, name: &str) -> Result<i64> {
        let trimmed = name.trim();
        anyhow::ensure!(!trimmed.is_empty(), "person name cannot be empty");
        if let Some(id) = self
            .conn
            .query_row(
                "SELECT id FROM persons WHERE name = ?1 COLLATE NOCASE",
                params![trimmed],
                |r| r.get::<_, i64>(0),
            )
            .optional()?
        {
            return Ok(id);
        }
        self.conn.execute(
            "INSERT INTO persons (name, locked, ignored, notify_enabled, created_at) VALUES (?1, 1, 0, 1, ?2)",
            params![trimmed, now_unix_secs()],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn label_cluster(&self, cluster_id: i64, name: &str) -> Result<i64> {
        let person_id = self.get_or_create_person(name)?;
        let changed = self.conn.execute(
            "UPDATE clusters SET person_id = ?1, state = 'active' WHERE id = ?2",
            params![person_id, cluster_id],
        )?;
        anyhow::ensure!(changed > 0, "cluster {cluster_id} not found");
        self.conn.execute(
            "UPDATE sightings SET person_id = ?1 WHERE cluster_id = ?2",
            params![person_id, cluster_id],
        )?;
        // Dismiss stale suggestions involving this newly labeled cluster only if pointing elsewhere? Keep for user.
        Ok(person_id)
    }

    pub fn rename_person(&self, person_id: i64, new_name: &str) -> Result<()> {
        let trimmed = new_name.trim();
        anyhow::ensure!(!trimmed.is_empty(), "person name cannot be empty");
        self.conn.execute(
            "UPDATE persons SET name = ?1 WHERE id = ?2",
            params![trimmed, person_id],
        )?;
        Ok(())
    }

    pub fn set_person_notify(&self, person_id: i64, enabled: bool) -> Result<()> {
        self.conn.execute(
            "UPDATE persons SET notify_enabled = ?1 WHERE id = ?2",
            params![enabled as i64, person_id],
        )?;
        Ok(())
    }

    pub fn delete_person(&self, person_id: i64) -> Result<()> {
        self.conn.execute(
            "UPDATE sightings SET person_id = NULL WHERE person_id = ?1",
            params![person_id],
        )?;
        self.conn.execute(
            "UPDATE clusters SET person_id = NULL WHERE person_id = ?1",
            params![person_id],
        )?;
        self.conn
            .execute("DELETE FROM persons WHERE id = ?1", params![person_id])?;
        Ok(())
    }

    pub fn delete_person_by_name(&self, name: &str) -> Result<bool> {
        let id: Option<i64> = self
            .conn
            .query_row(
                "SELECT id FROM persons WHERE name = ?1 COLLATE NOCASE",
                params![name.trim()],
                |r| r.get(0),
            )
            .optional()?;
        match id {
            Some(pid) => {
                self.delete_person(pid)?;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    pub fn ignore_cluster(&self, cluster_id: i64) -> Result<()> {
        let changed = self.conn.execute(
            "UPDATE clusters SET state = 'ignored' WHERE id = ?1",
            params![cluster_id],
        )?;
        anyhow::ensure!(changed > 0, "cluster {cluster_id} not found");
        Ok(())
    }

    pub fn delete_cluster(&self, cluster_id: i64) -> Result<()> {
        let paths: Vec<String> = self
            .conn
            .prepare("SELECT crop_path FROM face_samples WHERE cluster_id = ?1 AND crop_path IS NOT NULL")?
            .query_map(params![cluster_id], |r| r.get(0))?
            .filter_map(|r| r.ok())
            .collect();
        for p in paths {
            self.delete_crop_file(&p);
        }
        let _ = fs::remove_dir_all(self.crops_dir.join(cluster_id.to_string()));
        self.conn.execute(
            "DELETE FROM face_samples WHERE cluster_id = ?1",
            params![cluster_id],
        )?;
        self.conn
            .execute("DELETE FROM clusters WHERE id = ?1", params![cluster_id])?;
        Ok(())
    }

    /// Merge `src_id` into `dst_id`, moving all samples and sightings.
    pub fn merge_clusters(&self, dst_id: i64, src_id: i64) -> Result<()> {
        anyhow::ensure!(dst_id != src_id, "cannot merge a cluster into itself");
        let dst_person: Option<i64> = self
            .conn
            .query_row(
                "SELECT person_id FROM clusters WHERE id = ?1",
                params![dst_id],
                |r| r.get(0),
            )
            .optional()?
            .ok_or_else(|| anyhow!("destination cluster {dst_id} not found"))?;
        let src_exists: Option<Option<i64>> = self
            .conn
            .query_row(
                "SELECT person_id FROM clusters WHERE id = ?1",
                params![src_id],
                |r| r.get(0),
            )
            .optional()?;
        let src_person = src_exists.ok_or_else(|| anyhow!("source cluster {src_id} not found"))?;
        let final_person = dst_person.or(src_person);

        self.conn.execute(
            "UPDATE face_samples SET cluster_id = ?1, status = CASE WHEN status = 'seed' THEN 'core' ELSE status END
             WHERE cluster_id = ?2",
            params![dst_id, src_id],
        )?;
        self.conn.execute(
            "UPDATE sightings SET cluster_id = ?1, person_id = COALESCE(?2, person_id) WHERE cluster_id = ?3",
            params![dst_id, final_person, src_id],
        )?;
        self.conn.execute(
            "UPDATE clusters SET person_id = ?1, state = 'active' WHERE id = ?2",
            params![final_person, dst_id],
        )?;
        self.conn.execute(
            "UPDATE clusters SET state = 'merged', merged_into = ?1 WHERE id = ?2",
            params![dst_id, src_id],
        )?;
        self.conn.execute(
            "UPDATE merge_suggestions SET status = 'accepted'
             WHERE (cluster_a = ?1 AND cluster_b = ?2) OR (cluster_a = ?2 AND cluster_b = ?1)",
            params![dst_id.min(src_id), dst_id.max(src_id)],
        )?;
        Ok(())
    }

    /// Split a sample into a brand-new unlabeled cluster (or reassign it to `target_cluster`).
    pub fn split_sample(&self, sample_id: i64, target_cluster: Option<i64>) -> Result<i64> {
        let (emb_b, captured_at): (Vec<u8>, i64) = self
            .conn
            .query_row(
                "SELECT embedding, captured_at FROM face_samples WHERE id = ?1",
                params![sample_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?
            .ok_or_else(|| anyhow!("sample {sample_id} not found"))?;
        let emb = bytes_to_f32_vec(&emb_b)?;
        let dst_id = match target_cluster {
            Some(cid) => cid,
            None => self.create_cluster(&emb, captured_at)?,
        };
        self.conn.execute(
            "UPDATE face_samples SET cluster_id = ?1, status = 'core' WHERE id = ?2",
            params![dst_id, sample_id],
        )?;
        Ok(dst_id)
    }

    pub fn discard_sample(&self, sample_id: i64) -> Result<()> {
        let crop: Option<String> = self
            .conn
            .query_row(
                "SELECT crop_path FROM face_samples WHERE id = ?1",
                params![sample_id],
                |r| r.get(0),
            )
            .optional()?
            .flatten();
        if let Some(p) = crop {
            self.delete_crop_file(&p);
        }
        self.conn
            .execute("DELETE FROM face_samples WHERE id = ?1", params![sample_id])?;
        Ok(())
    }

    pub fn upsert_merge_suggestion(&self, a: i64, b: i64, sim: f32) -> Result<()> {
        let (lo, hi) = (a.min(b), a.max(b));
        let existing: Option<String> = self
            .conn
            .query_row(
                "SELECT status FROM merge_suggestions WHERE cluster_a = ?1 AND cluster_b = ?2",
                params![lo, hi],
                |r| r.get(0),
            )
            .optional()?;
        if existing.as_deref() == Some("dismissed") || existing.as_deref() == Some("accepted") {
            return Ok(());
        }
        self.conn.execute(
            "INSERT INTO merge_suggestions (cluster_a, cluster_b, similarity, status, created_at)
             VALUES (?1, ?2, ?3, 'pending', ?4)
             ON CONFLICT(cluster_a, cluster_b) DO UPDATE SET similarity = excluded.similarity",
            params![lo, hi, sim, now_unix_secs()],
        )?;
        Ok(())
    }

    pub fn list_merge_suggestions(&self) -> Result<Vec<MergeSuggestionRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT m.id, m.cluster_a, m.cluster_b, pa.name, pb.name,
                    ca.sample_count, cb.sample_count, m.similarity, m.status, m.created_at
             FROM merge_suggestions m
             JOIN clusters ca ON ca.id = m.cluster_a
             JOIN clusters cb ON cb.id = m.cluster_b
             LEFT JOIN persons pa ON pa.id = ca.person_id
             LEFT JOIN persons pb ON pb.id = cb.person_id
             WHERE m.status = 'pending' AND ca.state = 'active' AND cb.state = 'active'
             ORDER BY m.similarity DESC",
        )?;
        let mut rows = Vec::new();
        let raw = stmt.query_map([], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, i64>(2)?,
                r.get::<_, Option<String>>(3)?,
                r.get::<_, Option<String>>(4)?,
                r.get::<_, i64>(5)?,
                r.get::<_, i64>(6)?,
                r.get::<_, f32>(7)?,
                r.get::<_, String>(8)?,
                r.get::<_, i64>(9)?,
            ))
        })?;
        for r in raw {
            let (id, ca, cb, na, nb, cnt_a, cnt_b, sim, st, ts) = r?;
            rows.push(MergeSuggestionRow {
                id,
                cluster_a: ca,
                cluster_b: cb,
                name_a: na,
                name_b: nb,
                crop_a: self.best_crop_for_cluster(ca)?,
                crop_b: self.best_crop_for_cluster(cb)?,
                count_a: cnt_a,
                count_b: cnt_b,
                similarity: sim,
                status: st,
                created_at: ts,
            });
        }
        Ok(rows)
    }

    pub fn resolve_suggestion(&self, suggestion_id: i64, accept: bool) -> Result<Option<(i64, i64)>> {
        let row: Option<(i64, i64)> = self
            .conn
            .query_row(
                "SELECT cluster_a, cluster_b FROM merge_suggestions WHERE id = ?1",
                params![suggestion_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let Some((a, b)) = row else {
            return Err(anyhow!("suggestion {suggestion_id} not found"));
        };
        if accept {
            self.merge_clusters(a, b)?;
            Ok(Some((a, b)))
        } else {
            self.conn.execute(
                "UPDATE merge_suggestions SET status = 'dismissed' WHERE id = ?1",
                params![suggestion_id],
            )?;
            Ok(None)
        }
    }

    pub fn best_crop_for_cluster(&self, cluster_id: i64) -> Result<Option<String>> {
        let crop = self
            .conn
            .query_row(
                "SELECT crop_path FROM face_samples
                 WHERE cluster_id = ?1 AND crop_path IS NOT NULL
                 ORDER BY quality DESC LIMIT 1",
                params![cluster_id],
                |r| r.get::<_, String>(0),
            )
            .optional()?;
        Ok(crop)
    }

    pub fn list_clusters(&self, unlabeled_only: bool) -> Result<Vec<ClusterSummary>> {
        let sql = if unlabeled_only {
            "SELECT c.id, c.person_id, p.name, COALESCE(p.notify_enabled, 1), c.state, c.sample_count, c.first_seen, c.last_seen
             FROM clusters c
             LEFT JOIN persons p ON p.id = c.person_id
             WHERE c.state = 'active' AND c.person_id IS NULL
             ORDER BY c.last_seen DESC"
        } else {
            "SELECT c.id, c.person_id, p.name, COALESCE(p.notify_enabled, 1), c.state, c.sample_count, c.first_seen, c.last_seen
             FROM clusters c
             LEFT JOIN persons p ON p.id = c.person_id
             WHERE c.state = 'active'
             ORDER BY (c.person_id IS NULL) ASC, c.last_seen DESC"
        };
        let mut stmt = self.conn.prepare(sql)?;
        let raw = stmt.query_map([], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, Option<i64>>(1)?,
                r.get::<_, Option<String>>(2)?,
                r.get::<_, i64>(3)? != 0,
                r.get::<_, String>(4)?,
                r.get::<_, i64>(5)?,
                r.get::<_, i64>(6)?,
                r.get::<_, i64>(7)?,
            ))
        })?;
        let mut out = Vec::new();
        for r in raw {
            let (id, pid, pname, notify, state, cnt, first, last) = r?;
            let crops = self.top_crops_for_cluster(id, 6)?;
            out.push(ClusterSummary {
                id,
                person_id: pid,
                person_name: pname,
                notify_enabled: notify,
                state,
                sample_count: cnt,
                first_seen: first,
                last_seen: last,
                crops,
            });
        }
        Ok(out)
    }

    pub fn top_crops_for_cluster(&self, cluster_id: i64, limit: i64) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare(
            "SELECT crop_path FROM face_samples
             WHERE cluster_id = ?1 AND crop_path IS NOT NULL
             ORDER BY quality DESC LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(params![cluster_id, limit], |r| r.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn list_cluster_samples(&self, cluster_id: i64) -> Result<Vec<SampleRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, cluster_id, crop_path, quality, bbox_size, confidence, status, captured_at
             FROM face_samples WHERE cluster_id = ?1 ORDER BY captured_at DESC LIMIT 100",
        )?;
        let rows = stmt
            .query_map(params![cluster_id], |r| {
                Ok(SampleRow {
                    id: r.get(0)?,
                    cluster_id: r.get(1)?,
                    crop_path: r.get(2)?,
                    quality: r.get(3)?,
                    bbox_size: r.get(4)?,
                    confidence: r.get(5)?,
                    status: r.get(6)?,
                    captured_at: r.get(7)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn list_ambiguous_samples(&self, limit: i64) -> Result<Vec<SampleRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, cluster_id, crop_path, quality, bbox_size, confidence, status, captured_at
             FROM face_samples WHERE status = 'ambiguous' ORDER BY captured_at DESC LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(params![limit], |r| {
                Ok(SampleRow {
                    id: r.get(0)?,
                    cluster_id: r.get(1)?,
                    crop_path: r.get(2)?,
                    quality: r.get(3)?,
                    bbox_size: r.get(4)?,
                    confidence: r.get(5)?,
                    status: r.get(6)?,
                    captured_at: r.get(7)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn list_persons(&self) -> Result<Vec<PersonRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT p.id, p.name, p.locked, p.ignored, p.notify_enabled, p.notes, p.created_at,
                    COUNT(DISTINCT c.id), COALESCE(SUM(c.sample_count), 0), MAX(c.last_seen),
                    (SELECT c2.id FROM clusters c2 WHERE c2.person_id = p.id AND c2.state = 'active'
                     ORDER BY c2.sample_count DESC LIMIT 1)
             FROM persons p
             LEFT JOIN clusters c ON c.person_id = p.id AND c.state = 'active'
             GROUP BY p.id
             ORDER BY p.name COLLATE NOCASE ASC",
        )?;
        let raw = stmt.query_map([], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)? != 0,
                r.get::<_, i64>(3)? != 0,
                r.get::<_, i64>(4)? != 0,
                r.get::<_, Option<String>>(5)?,
                r.get::<_, i64>(6)?,
                r.get::<_, i64>(7)?,
                r.get::<_, i64>(8)?,
                r.get::<_, Option<i64>>(9)?,
                r.get::<_, Option<i64>>(10)?,
            ))
        })?;
        let mut out = Vec::new();
        for r in raw {
            let (id, name, locked, ignored, notify, notes, created, cc, sc, last, cover_cid) = r?;
            let cover_crop = match cover_cid {
                Some(cid) => self.best_crop_for_cluster(cid)?,
                None => None,
            };
            out.push(PersonRow {
                id,
                name,
                locked,
                ignored,
                notify_enabled: notify,
                notes,
                created_at: created,
                cluster_count: cc,
                sample_count: sc,
                last_seen: last,
                cover_crop,
            });
        }
        Ok(out)
    }

    pub fn list_sightings(&self, limit: i64) -> Result<Vec<SightingRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT s.id, s.cluster_id, s.person_id, p.name, s.camera_name,
                    s.started_at, s.ended_at, s.best_sim, s.frames_seen
             FROM sightings s
             LEFT JOIN persons p ON p.id = s.person_id
             ORDER BY s.started_at DESC LIMIT ?1",
        )?;
        let raw = stmt.query_map(params![limit], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, Option<i64>>(2)?,
                r.get::<_, Option<String>>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, i64>(5)?,
                r.get::<_, i64>(6)?,
                r.get::<_, f32>(7)?,
                r.get::<_, i64>(8)?,
            ))
        })?;
        let mut out = Vec::new();
        for r in raw {
            let (id, cid, pid, pname, cam, start, end, sim, frames) = r?;
            out.push(SightingRow {
                id,
                cluster_id: cid,
                person_id: pid,
                person_name: pname,
                camera_name: cam,
                started_at: start,
                ended_at: end,
                best_sim: sim,
                frames_seen: frames,
                cover_crop: self.best_crop_for_cluster(cid)?,
            });
        }
        Ok(out)
    }

    pub fn purge_old_unlabeled(&self, older_than_days: u64) -> Result<usize> {
        let cutoff = now_unix_secs() - (older_than_days as i64) * 86_400;
        let ids: Vec<i64> = self
            .conn
            .prepare(
                "SELECT id FROM clusters WHERE person_id IS NULL AND state IN ('active', 'ignored') AND last_seen < ?1",
            )?
            .query_map(params![cutoff], |r| r.get(0))?
            .filter_map(|r| r.ok())
            .collect();
        let count = ids.len();
        for id in ids {
            self.delete_cluster(id)?;
        }
        Ok(count)
    }

    pub fn stats(&self) -> Result<StorageStats> {
        let persons = self
            .conn
            .query_row("SELECT COUNT(*) FROM persons", [], |r| r.get(0))?;
        let active_clusters = self.conn.query_row(
            "SELECT COUNT(*) FROM clusters WHERE state = 'active'",
            [],
            |r| r.get(0),
        )?;
        let unlabeled_clusters = self.conn.query_row(
            "SELECT COUNT(*) FROM clusters WHERE state = 'active' AND person_id IS NULL",
            [],
            |r| r.get(0),
        )?;
        let ambiguous_samples = self.conn.query_row(
            "SELECT COUNT(*) FROM face_samples WHERE status = 'ambiguous'",
            [],
            |r| r.get(0),
        )?;
        let pending_suggestions = self.conn.query_row(
            "SELECT COUNT(*) FROM merge_suggestions WHERE status = 'pending'",
            [],
            |r| r.get(0),
        )?;
        let total_samples = self
            .conn
            .query_row("SELECT COUNT(*) FROM face_samples", [], |r| r.get(0))?;
        let disk_bytes = dir_size_bytes(&self.crops_dir);

        Ok(StorageStats {
            persons,
            active_clusters,
            unlabeled_clusters,
            ambiguous_samples,
            pending_suggestions,
            total_samples,
            disk_bytes,
        })
    }
}

fn dir_size_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            total += dir_size_bytes(&path);
        } else if let Ok(meta) = entry.metadata() {
            total += meta.len();
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_store() -> (Store, PathBuf) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "camface_store_test_{}_{}_{}",
            std::process::id(),
            id,
            now_unix_secs()
        ));
        let _ = fs::remove_dir_all(&dir);
        let store = Store::open(&dir.join("test.db"), &dir.join("crops")).unwrap();
        (store, dir)
    }

    #[test]
    fn model_meta_guard_refuses_mismatch() {
        let (store, dir) = temp_store();
        store.ensure_model_meta("edgeface_s:512", 512, "abc").unwrap();
        store.ensure_model_meta("edgeface_s:512", 512, "abc").unwrap();
        assert!(store.ensure_model_meta("other:256", 256, "def").is_err());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn label_merge_split_and_sighting_coalesce() {
        let (store, dir) = temp_store();
        let e1 = vec![1.0, 0.0, 0.0];
        let e2 = vec![0.0, 1.0, 0.0];
        let c1 = store.create_cluster(&e1, 100).unwrap();
        let c2 = store.create_cluster(&e2, 105).unwrap();
        let (s1, _) = store
            .insert_sample(Some(c1), 1, &e1, 0.9, 90, 1.0, "core", 100, Some(b"jpg"))
            .unwrap();
        store
            .insert_sample(Some(c2), 2, &e2, 0.8, 85, 1.0, "core", 105, None)
            .unwrap();

        let pid = store.label_cluster(c1, "Alice").unwrap();
        store.record_sighting(c1, Some(pid), "W100", 100, 0.88, 10).unwrap();
        store.record_sighting(c1, Some(pid), "W100", 104, 0.93, 10).unwrap();
        let sightings = store.list_sightings(10).unwrap();
        assert_eq!(sightings.len(), 1);
        assert_eq!(sightings[0].frames_seen, 2);
        assert!((sightings[0].best_sim - 0.93).abs() < 1e-5);

        store.merge_clusters(c1, c2).unwrap();
        let c1_samples = store.list_cluster_samples(c1).unwrap();
        assert_eq!(c1_samples.len(), 2);

        let c3 = store.split_sample(s1, None).unwrap();
        assert_ne!(c3, c1);
        let _ = fs::remove_dir_all(dir);
    }
}
