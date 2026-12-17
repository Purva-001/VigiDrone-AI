"""SQLite initialization and connection helpers for VigiDrone AI."""

from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Generator, Optional

from config.settings import Settings, get_settings

LOGGER = logging.getLogger("vigidrone.database")


def get_connection(db_path: Optional[Path] = None, settings: Optional[Settings] = None) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled.

    Args:
        db_path: Optional override path. Defaults to Settings.database_path.
        settings: Optional settings instance.
    """
    resolved_settings = settings or get_settings()
    path = Path(db_path) if db_path is not None else resolved_settings.database_path
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), timeout=30.0)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON;")
    return connection


@contextmanager
def connection_scope(
    db_path: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> Generator[sqlite3.Connection, None, None]:
    """Yield a connection and close it afterwards."""
    connection = get_connection(db_path=db_path, settings=settings)
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database(db_path: Optional[Path] = None, settings: Optional[Settings] = None) -> Path:
    """Create tables and indexes from database/schema.sql if they do not exist.

    Returns:
        Path to the initialized SQLite file.
    """
    resolved_settings = settings or get_settings()
    resolved_settings.ensure_directories()
    schema_path = resolved_settings.schema_path
    if not schema_path.exists():
        raise FileNotFoundError(f"VigiDrone AI schema file not found: {schema_path}")

    schema_sql = schema_path.read_text(encoding="utf-8")
    path = Path(db_path) if db_path is not None else resolved_settings.database_path
    with connection_scope(db_path=path, settings=resolved_settings) as connection:
        if table_names(connection):
            apply_schema_extensions(connection)
        connection.executescript(schema_sql)
        apply_schema_extensions(connection)
    LOGGER.info("Initialized VigiDrone AI database at %s", path)
    return path


def _table_columns(connection: sqlite3.Connection, table: str) -> set[str]:
    rows = connection.execute(f"PRAGMA table_info({table});").fetchall()
    return {row["name"] for row in rows}


def _add_column_if_missing(
    connection: sqlite3.Connection,
    table: str,
    column: str,
    declaration: str,
) -> None:
    if column not in _table_columns(connection, table):
        connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration};")
        LOGGER.info("Added column %s.%s", table, column)


def apply_schema_extensions(connection: sqlite3.Connection) -> None:
    """Add later-stage columns to an existing database without dropping data."""
    names = set(table_names(connection))
    if "frames" in names:
        _add_column_if_missing(connection, "frames", "sequence_id", "TEXT")
        _add_column_if_missing(connection, "frames", "import_file", "TEXT")
        _add_column_if_missing(connection, "frames", "raw_json", "TEXT")
    if "detections" in names:
        _add_column_if_missing(connection, "detections", "sequence_id", "TEXT")
        _add_column_if_missing(connection, "detections", "raw_json", "TEXT")
    if "events" in names:
        _add_column_if_missing(connection, "events", "source_event_id", "TEXT")
        _add_column_if_missing(connection, "events", "sequence_id", "TEXT")
        _add_column_if_missing(connection, "events", "severity", "TEXT")
        _add_column_if_missing(connection, "events", "first_frame", "INTEGER")
        _add_column_if_missing(connection, "events", "last_frame", "INTEGER")
        _add_column_if_missing(connection, "events", "observation_count", "INTEGER")
        _add_column_if_missing(connection, "events", "confidence_values_json", "TEXT")
        _add_column_if_missing(connection, "events", "zone_name", "TEXT")
        _add_column_if_missing(connection, "events", "zone_is_simulated", "INTEGER")
        _add_column_if_missing(connection, "events", "evidence_type", "TEXT")
        _add_column_if_missing(connection, "events", "import_hash", "TEXT")
        _add_column_if_missing(connection, "events", "raw_json", "TEXT")
    if "observations" in names:
        _add_column_if_missing(connection, "observations", "sequence_id", "TEXT")
        _add_column_if_missing(connection, "observations", "first_frame", "INTEGER")
        _add_column_if_missing(connection, "observations", "last_frame", "INTEGER")
        _add_column_if_missing(connection, "observations", "frame_numbers_json", "TEXT")
    if "telemetry" in names:
        _add_column_if_missing(connection, "telemetry", "scenario", "TEXT")
        _add_column_if_missing(connection, "telemetry", "sequence_id", "TEXT")
        _add_column_if_missing(connection, "telemetry", "latency_seconds", "REAL")
        _add_column_if_missing(connection, "telemetry", "raw_json", "TEXT")
    if "alerts" in names:
        _add_column_if_missing(connection, "alerts", "status", "TEXT NOT NULL DEFAULT 'open'")
        _add_column_if_missing(connection, "alerts", "sequence_id", "TEXT")
        _add_column_if_missing(connection, "alerts", "acknowledged_at", "TEXT")
        _add_column_if_missing(connection, "alerts", "resolved_at", "TEXT")
        _add_column_if_missing(connection, "alerts", "notes", "TEXT")
        _add_column_if_missing(connection, "alerts", "updated_at", "TEXT")

    connection.execute(
        """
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
        """
    )
    connection.execute("CREATE INDEX IF NOT EXISTS idx_frames_sequence ON frames(sequence_id);")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_detections_sequence ON detections(sequence_id);")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_events_sequence ON events(sequence_id);")
    connection.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_events_source_event_id ON events(source_event_id);"
    )
    connection.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_events_import_hash ON events(import_hash);"
    )
    connection.execute("CREATE INDEX IF NOT EXISTS idx_observations_sequence ON observations(sequence_id);")
    connection.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_observations_seq_track ON observations(sequence_id, track_id);"
    )
    connection.execute("CREATE INDEX IF NOT EXISTS idx_telemetry_scenario ON telemetry(scenario);")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts(status);")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_alerts_sequence ON alerts(sequence_id);")


def table_names(connection: sqlite3.Connection) -> list[str]:
    """Return user table names in the current database."""
    rows = connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
    ).fetchall()
    return [row["name"] for row in rows]
