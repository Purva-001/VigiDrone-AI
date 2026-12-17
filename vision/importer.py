"""Transactional, idempotent data importers for VigiDrone AI."""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any, Optional, Union

from config.settings import Settings, get_settings
from database.db import connection_scope, initialize_database
from models.schemas import DetectionRecord, EventRecord, ImportSummary
from vision.detection_loader import iter_detection_csv, iter_detection_jsonl
from vision.event_loader import iter_event_json, iter_event_jsonl
from vision.hashes import detection_import_hash, event_import_hash

LOGGER = logging.getLogger("vigidrone.vision.importer")


def _record_import_batch(
    connection: sqlite3.Connection,
    summary: ImportSummary,
) -> None:
    connection.execute(
        """
        INSERT INTO import_batches (
            import_type, source_file, records_read, records_imported,
            records_skipped_duplicate, records_rejected, summary_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?);
        """,
        (
            summary.import_type,
            summary.source_file,
            summary.records_read,
            summary.records_imported,
            summary.records_skipped_duplicate,
            summary.records_rejected,
            summary.model_dump_json(),
        ),
    )


def _get_or_create_frame(
    connection: sqlite3.Connection,
    frame_cache: dict[tuple[str, str, int], int],
    *,
    source: str,
    source_file: str,
    frame_number: int,
    sequence_id: Optional[str],
    import_file: str,
    timestamp_relative_seconds: Optional[float] = None,
    timestamp_type: str = "relative",
) -> int:
    cache_key = (source, source_file, frame_number)
    if cache_key in frame_cache:
        return frame_cache[cache_key]

    row = connection.execute(
        """
        SELECT id FROM frames
        WHERE source = ? AND source_file = ? AND frame_number = ?;
        """,
        (source, source_file, frame_number),
    ).fetchone()
    if row is not None:
        frame_id = int(row["id"])
        frame_cache[cache_key] = frame_id
        return frame_id

    cursor = connection.execute(
        """
        INSERT INTO frames (
            frame_number, timestamp_relative_seconds, timestamp_type,
            source, source_file, sequence_id, import_file
        ) VALUES (?, ?, ?, ?, ?, ?, ?);
        """,
        (
            frame_number,
            timestamp_relative_seconds,
            timestamp_type or "relative",
            source,
            source_file,
            sequence_id,
            import_file,
        ),
    )
    frame_id = int(cursor.lastrowid)
    frame_cache[cache_key] = frame_id
    return frame_id


def import_processing_summary(
    path: Union[str, Path],
    *,
    db_path: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> dict[str, Any]:
    """Register sampled frames described in processing_summary.json idempotently."""
    resolved_settings = settings or get_settings()
    initialize_database(db_path=db_path, settings=resolved_settings)
    summary_path = Path(path)
    if not summary_path.exists():
        raise FileNotFoundError(f"Processing summary file not found: {summary_path}")

    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    completed = payload.get("completed_sequences", {})
    frame_step = int(payload.get("frame_step", 5))
    source_name = "yolo11n_pretrained_bytetrack_B2"

    frames_registered = 0
    sequences_seen = 0
    with connection_scope(db_path=db_path, settings=resolved_settings) as connection:
        frame_cache: dict[tuple[str, str, int], int] = {}
        for sequence_id, seq_meta in completed.items():
            sequences_seen += 1
            source_frames = int(seq_meta.get("source_frames", 0))
            sampled_numbers = list(range(1, source_frames + 1, frame_step))
            # Guard against mismatch if source_frames is absent
            if not sampled_numbers and seq_meta.get("frames_processed"):
                sampled_numbers = [1 + i * frame_step for i in range(int(seq_meta["frames_processed"]))]
            raw_meta = json.dumps({"sequence_id": sequence_id, **seq_meta}, ensure_ascii=True)
            for fn in sampled_numbers:
                before = len(frame_cache)
                row = connection.execute(
                    "SELECT id FROM frames WHERE source = ? AND source_file = ? AND frame_number = ?;",
                    (source_name, sequence_id, fn),
                ).fetchone()
                if row is None:
                    connection.execute(
                        """
                        INSERT INTO frames (
                            frame_number, timestamp_relative_seconds, timestamp_type,
                            source, source_file, sequence_id, import_file, raw_json
                        ) VALUES (?, NULL, 'relative', ?, ?, ?, ?, ?);
                        """,
                        (fn, source_name, sequence_id, sequence_id, summary_path.name, raw_meta),
                    )
                    frames_registered += 1
                else:
                    frame_cache[(source_name, sequence_id, fn)] = int(row["id"])
                    if len(frame_cache) == before:
                        pass

    LOGGER.info(
        "Processed %s: %s sequences, %s new sampled frames registered",
        summary_path.name,
        sequences_seen,
        frames_registered,
    )
    return {"sequences": sequences_seen, "frames_registered": frames_registered}


def import_detections(
    path: Union[str, Path],
    *,
    db_path: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> ImportSummary:
    """Import detections from JSONL or CSV into SQLite inside one transaction."""
    resolved_settings = settings or get_settings()
    initialize_database(db_path=db_path, settings=resolved_settings)
    source_path = Path(path)
    if not source_path.exists():
        raise FileNotFoundError(f"Detection import file not found: {source_path}")

    suffix = source_path.suffix.lower()
    if suffix == ".jsonl":
        iterator = iter_detection_jsonl(source_path)
        import_type = "detections_jsonl"
    elif suffix == ".csv":
        iterator = iter_detection_csv(source_path)
        import_type = "detections_csv"
    else:
        raise ValueError(f"Unsupported detection file format: {source_path.suffix}")

    summary = ImportSummary(source_file=source_path.name, import_type=import_type)
    with connection_scope(db_path=db_path, settings=resolved_settings) as connection:
        existing_hashes = {
            row["import_hash"]
            for row in connection.execute("SELECT import_hash FROM detections;").fetchall()
        }
        frame_cache: dict[tuple[str, str, int], int] = {}

        for record, issue in iterator:
            summary.records_read += 1
            if issue is not None or record is None:
                summary.records_rejected += 1
                if issue is not None and len(summary.issues) < 100:
                    summary.issues.append(issue)
                continue

            import_hash = detection_import_hash(record)
            if import_hash in existing_hashes:
                summary.records_skipped_duplicate += 1
                continue

            frame_source_file = record.sequence_id or source_path.name
            frame_id = _get_or_create_frame(
                connection,
                frame_cache,
                source=record.source,
                source_file=frame_source_file,
                frame_number=record.frame_number,
                sequence_id=record.sequence_id,
                import_file=source_path.name,
                timestamp_relative_seconds=record.timestamp_relative_seconds,
                timestamp_type=record.timestamp_type or "relative",
            )

            connection.execute(
                """
                INSERT INTO detections (
                    frame_id, frame_number, timestamp_relative_seconds, timestamp_type,
                    object_class, class_id, confidence, track_id,
                    bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                    source, import_hash, sequence_id, raw_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    frame_id,
                    record.frame_number,
                    record.timestamp_relative_seconds,
                    record.timestamp_type or "relative",
                    record.object_class,
                    record.class_id,
                    record.confidence,
                    record.track_id,
                    record.bbox.x1,
                    record.bbox.y1,
                    record.bbox.x2,
                    record.bbox.y2,
                    record.source,
                    import_hash,
                    record.sequence_id,
                    record.raw_json,
                ),
            )
            existing_hashes.add(import_hash)
            summary.records_imported += 1

        _record_import_batch(connection, summary)

    LOGGER.info(
        "Imported detections from %s: read=%s imported=%s duplicates=%s rejected=%s",
        source_path.name,
        summary.records_read,
        summary.records_imported,
        summary.records_skipped_duplicate,
        summary.records_rejected,
    )
    return summary


def import_events(
    path: Union[str, Path],
    *,
    db_path: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> ImportSummary:
    """Import events from JSON or JSONL into SQLite inside one transaction."""
    resolved_settings = settings or get_settings()
    initialize_database(db_path=db_path, settings=resolved_settings)
    source_path = Path(path)
    if not source_path.exists():
        raise FileNotFoundError(f"Event import file not found: {source_path}")

    suffix = source_path.suffix.lower()
    if suffix == ".jsonl":
        iterator = iter_event_jsonl(source_path)
        import_type = "events_jsonl"
    elif suffix == ".json":
        iterator = iter_event_json(source_path)
        import_type = "events_json"
    else:
        raise ValueError(f"Unsupported event file format: {source_path.suffix}")

    summary = ImportSummary(source_file=source_path.name, import_type=import_type)
    with connection_scope(db_path=db_path, settings=resolved_settings) as connection:
        existing_hashes = {
            row["import_hash"]
            for row in connection.execute(
                "SELECT import_hash FROM events WHERE import_hash IS NOT NULL;"
            ).fetchall()
        }
        existing_source_ids = {
            row["source_event_id"]
            for row in connection.execute(
                "SELECT source_event_id FROM events WHERE source_event_id IS NOT NULL;"
            ).fetchall()
        }

        for record, issue in iterator:
            summary.records_read += 1
            if issue is not None or record is None:
                summary.records_rejected += 1
                if issue is not None and len(summary.issues) < 100:
                    summary.issues.append(issue)
                continue

            import_hash = event_import_hash(record)
            if import_hash in existing_hashes or (
                record.event_id and record.event_id in existing_source_ids
            ):
                summary.records_skipped_duplicate += 1
                continue

            evidence_frames = record.evidence_frame_ids or record.related_frame_ids
            related_det_ids = list(record.related_detection_ids)
            if not related_det_ids and record.sequence_id and record.track_id is not None and evidence_frames:
                placeholders = ",".join("?" for _ in evidence_frames)
                det_rows = connection.execute(
                    f"""
                    SELECT id FROM detections
                    WHERE sequence_id = ? AND track_id = ? AND frame_number IN ({placeholders})
                    ORDER BY frame_number ASC;
                    """,
                    [record.sequence_id, record.track_id, *evidence_frames],
                ).fetchall()
                related_det_ids = [int(r["id"]) for r in det_rows]

            connection.execute(
                """
                INSERT INTO events (
                    event_type, track_id, object_class, start_seconds, end_seconds,
                    status, zone_id, related_frame_ids_json, related_detection_ids_json,
                    related_telemetry_ids_json, data_source_classification, explanation,
                    source_event_id, sequence_id, severity, first_frame, last_frame,
                    observation_count, confidence_values_json, zone_name, zone_is_simulated,
                    evidence_type, import_hash, raw_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    record.event_type,
                    record.track_id,
                    record.object_class,
                    record.start_seconds,
                    record.end_seconds,
                    record.status,
                    record.zone_id,
                    json.dumps(evidence_frames),
                    json.dumps(related_det_ids),
                    json.dumps(record.related_telemetry_ids),
                    record.data_source_classification,
                    record.explanation,
                    record.event_id,
                    record.sequence_id,
                    record.severity,
                    record.first_frame,
                    record.last_frame,
                    record.observation_count,
                    json.dumps(record.confidence_values),
                    record.zone_name,
                    1 if record.zone_is_simulated else (0 if record.zone_is_simulated is False else None),
                    record.evidence_type,
                    import_hash,
                    record.raw_json,
                ),
            )
            existing_hashes.add(import_hash)
            if record.event_id:
                existing_source_ids.add(record.event_id)
            summary.records_imported += 1

        _record_import_batch(connection, summary)

    LOGGER.info(
        "Imported events from %s: read=%s imported=%s duplicates=%s rejected=%s",
        source_path.name,
        summary.records_read,
        summary.records_imported,
        summary.records_skipped_duplicate,
        summary.records_rejected,
    )
    return summary


def import_all_defaults(
    *,
    db_path: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> dict[str, Any]:
    """Run idempotent imports for all expected data/imports files, reporting any missing files."""
    resolved_settings = settings or get_settings()
    imports_dir = resolved_settings.imports_directory
    report: dict[str, Any] = {"missing_files": [], "summary": None, "detections": None, "events": None}

    summary_file = imports_dir / "processing_summary.json"
    if summary_file.exists():
        report["summary"] = import_processing_summary(summary_file, db_path=db_path, settings=resolved_settings)
    else:
        report["missing_files"].append(str(summary_file))

    det_jsonl = imports_dir / "testdev_B2_detections.jsonl"
    det_csv = imports_dir / "testdev_B2_detections.csv"
    if det_jsonl.exists():
        report["detections"] = import_detections(det_jsonl, db_path=db_path, settings=resolved_settings)
    elif det_csv.exists():
        report["detections"] = import_detections(det_csv, db_path=db_path, settings=resolved_settings)
    else:
        report["missing_files"].append(str(det_jsonl))

    ev_jsonl = imports_dir / "events.jsonl"
    ev_json = imports_dir / "events.json"
    if ev_jsonl.exists():
        report["events"] = import_events(ev_jsonl, db_path=db_path, settings=resolved_settings)
    elif ev_json.exists():
        report["events"] = import_events(ev_json, db_path=db_path, settings=resolved_settings)
    else:
        report["missing_files"].append(str(ev_jsonl))

    return report
