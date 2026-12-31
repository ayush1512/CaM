PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;
PRAGMA temp_store = MEMORY;
PRAGMA wal_autocheckpoint = 1000;
PRAGMA cache_size = -2000;

CREATE TABLE IF NOT EXISTS model_meta (
    id          INTEGER PRIMARY KEY CHECK (id = 1),
    model_id    TEXT NOT NULL,
    dim         INTEGER NOT NULL,
    sha256      TEXT NOT NULL,
    created_at  INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS persons (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    name           TEXT NOT NULL UNIQUE,
    locked         INTEGER NOT NULL DEFAULT 1,
    ignored        INTEGER NOT NULL DEFAULT 0,
    notify_enabled INTEGER NOT NULL DEFAULT 1,
    notes          TEXT,
    created_at     INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS clusters (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id     INTEGER REFERENCES persons(id) ON DELETE SET NULL,
    state         TEXT NOT NULL CHECK (state IN ('active','review','ignored','merged')),
    merged_into   INTEGER REFERENCES clusters(id) ON DELETE SET NULL,
    centroid      BLOB NOT NULL,
    sub_centroids BLOB NOT NULL DEFAULT X'',
    sample_count  INTEGER NOT NULL DEFAULT 0,
    first_seen    INTEGER NOT NULL,
    last_seen     INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS face_samples (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    cluster_id  INTEGER REFERENCES clusters(id) ON DELETE SET NULL,
    track_id    INTEGER NOT NULL,
    embedding   BLOB NOT NULL,
    crop_path   TEXT,
    quality     REAL NOT NULL,
    bbox_size   INTEGER NOT NULL,
    confidence  REAL NOT NULL,
    status      TEXT NOT NULL CHECK (status IN ('core','ambiguous','seed','outlier')),
    captured_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_samples_cluster ON face_samples(cluster_id, status);
CREATE INDEX IF NOT EXISTS idx_samples_status ON face_samples(status, captured_at);

CREATE TABLE IF NOT EXISTS sightings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    cluster_id  INTEGER NOT NULL REFERENCES clusters(id) ON DELETE CASCADE,
    person_id   INTEGER REFERENCES persons(id) ON DELETE SET NULL,
    camera_name TEXT NOT NULL DEFAULT '',
    started_at  INTEGER NOT NULL,
    ended_at    INTEGER NOT NULL,
    best_sim    REAL NOT NULL,
    frames_seen INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sightings_started ON sightings(started_at DESC);

CREATE TABLE IF NOT EXISTS merge_suggestions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    cluster_a   INTEGER NOT NULL REFERENCES clusters(id) ON DELETE CASCADE,
    cluster_b   INTEGER NOT NULL REFERENCES clusters(id) ON DELETE CASCADE,
    similarity  REAL NOT NULL,
    status      TEXT NOT NULL CHECK (status IN ('pending','accepted','dismissed')),
    created_at  INTEGER NOT NULL,
    UNIQUE(cluster_a, cluster_b)
);
