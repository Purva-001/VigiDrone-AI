-- VigiDrone AI SQLite schema
-- All timestamps stored as ISO-8601 text unless noted as relative seconds.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS frames (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_number INTEGER NOT NULL,
    timestamp_relative_seconds REAL,
    timestamp_type TEXT NOT NULL DEFAULT 'relative',
    source TEXT NOT NULL,
    source_file TEXT,
    media_path TEXT,
    sequence_id TEXT,
    import_file TEXT,
    raw_json TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (source, source_file, frame_number)
);

CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id INTEGER NOT NULL,
    frame_number INTEGER NOT NULL,
    timestamp_relative_seconds REAL,
    timestamp_type TEXT NOT NULL DEFAULT 'relative',
    object_class TEXT NOT NULL,
    class_id INTEGER,
    confidence REAL,
    track_id INTEGER,
    bbox_x1 REAL NOT NULL,
    bbox_y1 REAL NOT NULL,
    bbox_x2 REAL NOT NULL,
    bbox_y2 REAL NOT NULL,
    source TEXT NOT NULL,
    import_hash TEXT NOT NULL,
    sequence_id TEXT,
    raw_json TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (frame_id) REFERENCES frames(id) ON DELETE CASCADE,
    UNIQUE (import_hash)
);

CREATE TABLE IF NOT EXISTS observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sequence_id TEXT,
    track_id INTEGER,
    object_class TEXT NOT NULL,
    first_frame INTEGER,
    last_frame INTEGER,
    first_seen_seconds REAL,
    last_seen_seconds REAL,
    observation_count INTEGER NOT NULL DEFAULT 1,
    frame_numbers_json TEXT,
    recent_bboxes_json TEXT,
    confidence_history_json TEXT,
    zone_membership_history_json TEXT,
    related_frame_ids_json TEXT,
    related_event_ids_json TEXT,
    status TEXT NOT NULL DEFAULT 'new',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS telemetry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    latitude REAL,
    longitude REAL,
    altitude_m REAL,
    speed_mps REAL,
    battery_percent REAL,
    drone_status TEXT,
    scenario TEXT,
    sequence_id TEXT,
    latency_seconds REAL,
    source TEXT NOT NULL,
    import_hash TEXT NOT NULL,
    raw_json TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (import_hash)
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    track_id INTEGER,
    object_class TEXT,
    start_seconds REAL,
    end_seconds REAL,
    status TEXT NOT NULL DEFAULT 'new',
    zone_id TEXT,
    related_frame_ids_json TEXT,
    related_detection_ids_json TEXT,
    related_telemetry_ids_json TEXT,
    data_source_classification TEXT NOT NULL,
    explanation TEXT,
    source_event_id TEXT,
    sequence_id TEXT,
    severity TEXT,
    first_frame INTEGER,
    last_frame INTEGER,
    observation_count INTEGER,
    confidence_values_json TEXT,
    zone_name TEXT,
    zone_is_simulated INTEGER,
    evidence_type TEXT,
    import_hash TEXT,
    raw_json TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS import_batches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    import_type TEXT NOT NULL,
    source_file TEXT NOT NULL,
    records_read INTEGER,
    records_imported INTEGER,
    records_skipped_duplicate INTEGER,
    records_rejected INTEGER,
    summary_json TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_id TEXT NOT NULL,
    event_id INTEGER,
    event_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    sequence_id TEXT,
    timestamp TEXT NOT NULL,
    explanation TEXT NOT NULL,
    supporting_frame_ids_json TEXT,
    related_track_id INTEGER,
    supporting_detection_ids_json TEXT,
    related_telemetry_ids_json TEXT,
    rule_id TEXT NOT NULL,
    data_source_classification TEXT NOT NULL,
    acknowledged_at TEXT,
    resolved_at TEXT,
    notes TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (event_id) REFERENCES events(id) ON DELETE SET NULL,
    UNIQUE (alert_id)
);

CREATE INDEX IF NOT EXISTS idx_frames_number ON frames(frame_number);
CREATE INDEX IF NOT EXISTS idx_frames_source ON frames(source);
CREATE INDEX IF NOT EXISTS idx_frames_sequence ON frames(sequence_id);

CREATE INDEX IF NOT EXISTS idx_detections_frame_id ON detections(frame_id);
CREATE INDEX IF NOT EXISTS idx_detections_class ON detections(object_class);
CREATE INDEX IF NOT EXISTS idx_detections_track ON detections(track_id);
CREATE INDEX IF NOT EXISTS idx_detections_time ON detections(timestamp_relative_seconds);
CREATE INDEX IF NOT EXISTS idx_detections_sequence ON detections(sequence_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_events_source_event_id ON events(source_event_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_events_import_hash ON events(import_hash);

CREATE INDEX IF NOT EXISTS idx_observations_track ON observations(track_id);
CREATE INDEX IF NOT EXISTS idx_observations_sequence ON observations(sequence_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_observations_seq_track ON observations(sequence_id, track_id);
CREATE INDEX IF NOT EXISTS idx_observations_class ON observations(object_class);
CREATE INDEX IF NOT EXISTS idx_observations_status ON observations(status);

CREATE INDEX IF NOT EXISTS idx_telemetry_timestamp ON telemetry(timestamp);
CREATE INDEX IF NOT EXISTS idx_telemetry_source ON telemetry(source);
CREATE INDEX IF NOT EXISTS idx_telemetry_scenario ON telemetry(scenario);

CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);
CREATE INDEX IF NOT EXISTS idx_events_track ON events(track_id);
CREATE INDEX IF NOT EXISTS idx_events_zone ON events(zone_id);
CREATE INDEX IF NOT EXISTS idx_events_status ON events(status);
CREATE INDEX IF NOT EXISTS idx_events_sequence ON events(sequence_id);

CREATE INDEX IF NOT EXISTS idx_alerts_type ON alerts(event_type);
CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts(severity);
CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts(status);
CREATE INDEX IF NOT EXISTS idx_alerts_sequence ON alerts(sequence_id);
CREATE INDEX IF NOT EXISTS idx_alerts_track ON alerts(related_track_id);
CREATE INDEX IF NOT EXISTS idx_alerts_rule ON alerts(rule_id);
CREATE INDEX IF NOT EXISTS idx_alerts_timestamp ON alerts(timestamp);
