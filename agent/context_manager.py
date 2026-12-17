"""Temporal object memory and sequence-scoped track history for VigiDrone AI."""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from config.settings import Settings, get_settings
from database.db import connection_scope, initialize_database

LOGGER = logging.getLogger("vigidrone.agent.context_manager")


def rebuild_temporal_context(
    *,
    db_path: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> dict[str, int]:
    """Build or refresh sequence-scoped track observations from stored detections and events."""
    resolved_settings = settings or get_settings()
    initialize_database(db_path=db_path, settings=resolved_settings)

    with connection_scope(db_path=db_path, settings=resolved_settings) as connection:
        det_rows = connection.execute(
            """
            SELECT id, sequence_id, frame_id, frame_number, timestamp_relative_seconds,
                   object_class, confidence, track_id,
                   bbox_x1, bbox_y1, bbox_x2, bbox_y2
            FROM detections
            WHERE track_id IS NOT NULL AND sequence_id IS NOT NULL
            ORDER BY sequence_id ASC, track_id ASC, frame_number ASC, id ASC;
            """
        ).fetchall()

        event_rows = connection.execute(
            """
            SELECT id, source_event_id, sequence_id, track_id, event_type,
                   zone_name, zone_id, zone_is_simulated
            FROM events
            WHERE track_id IS NOT NULL AND sequence_id IS NOT NULL;
            """
        ).fetchall()

        events_by_track: dict[tuple[str, int], list[dict[str, Any]]] = {}
        for er in event_rows:
            key = (str(er["sequence_id"]), int(er["track_id"]))
            events_by_track.setdefault(key, []).append(dict(er))

        grouped: dict[tuple[str, int], list[Any]] = {}
        for dr in det_rows:
            key = (str(dr["sequence_id"]), int(dr["track_id"]))
            grouped.setdefault(key, []).append(dr)

        # Replace observations derived from detections idempotently
        connection.execute("DELETE FROM observations;")

        tracks_total = 0
        tracks_ge_2 = 0
        tracks_ge_5 = 0

        for (sequence_id, track_id), rows in grouped.items():
            tracks_total += 1
            obs_count = len(rows)
            if obs_count >= 2:
                tracks_ge_2 += 1
            if obs_count >= 5:
                tracks_ge_5 += 1

            class_counts = Counter(str(r["object_class"]) for r in rows)
            dominant_class = class_counts.most_common(1)[0][0]

            frame_numbers = [int(r["frame_number"]) for r in rows]
            frame_ids = [int(r["frame_id"]) for r in rows]
            first_frame = min(frame_numbers)
            last_frame = max(frame_numbers)

            rel_times = [
                float(r["timestamp_relative_seconds"])
                for r in rows
                if r["timestamp_relative_seconds"] is not None
            ]
            first_seen_seconds = min(rel_times) if rel_times else None
            last_seen_seconds = max(rel_times) if rel_times else None

            bboxes = [
                {
                    "frame_number": int(r["frame_number"]),
                    "x1": float(r["bbox_x1"]),
                    "y1": float(r["bbox_y1"]),
                    "x2": float(r["bbox_x2"]),
                    "y2": float(r["bbox_y2"]),
                }
                for r in rows
            ]
            confidences = [
                float(r["confidence"]) if r["confidence"] is not None else 0.0
                for r in rows
            ]

            linked_events = events_by_track.get((sequence_id, track_id), [])
            related_event_ids = [int(ev["id"]) for ev in linked_events]
            zones = sorted(
                {
                    str(ev["zone_name"] or ev["zone_id"])
                    for ev in linked_events
                    if (ev["zone_name"] or ev["zone_id"])
                }
            )

            if obs_count >= 5:
                status = "completed"
            elif obs_count >= 2:
                status = "continuing"
            else:
                status = "new"

            connection.execute(
                """
                INSERT INTO observations (
                    sequence_id, track_id, object_class, first_frame, last_frame,
                    first_seen_seconds, last_seen_seconds, observation_count,
                    frame_numbers_json, recent_bboxes_json, confidence_history_json,
                    zone_membership_history_json, related_frame_ids_json,
                    related_event_ids_json, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    sequence_id,
                    track_id,
                    dominant_class,
                    first_frame,
                    last_frame,
                    first_seen_seconds,
                    last_seen_seconds,
                    obs_count,
                    json.dumps(frame_numbers),
                    json.dumps(bboxes),
                    json.dumps(confidences),
                    json.dumps(zones),
                    json.dumps(sorted(set(frame_ids))),
                    json.dumps(related_event_ids),
                    status,
                ),
            )

    LOGGER.info(
        "Built temporal context: total_tracks=%s (>=2 obs: %s, >=5 obs: %s)",
        tracks_total,
        tracks_ge_2,
        tracks_ge_5,
    )
    return {
        "sequence_track_pairs": tracks_total,
        "tracks_at_least_2_obs": tracks_ge_2,
        "tracks_at_least_5_obs": tracks_ge_5,
    }


def get_track_history(
    sequence_id: str,
    track_id: int,
    *,
    db_path: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> Optional[dict[str, Any]]:
    """Return full temporal history for a sequence-specific track ID."""
    resolved_settings = settings or get_settings()
    with connection_scope(db_path=db_path, settings=resolved_settings) as connection:
        det_rows = connection.execute(
            """
            SELECT id, frame_id, frame_number, timestamp_relative_seconds,
                   object_class, class_id, confidence, track_id,
                   bbox_x1, bbox_y1, bbox_x2, bbox_y2, source, sequence_id
            FROM detections
            WHERE sequence_id = ? AND track_id = ?
            ORDER BY frame_number ASC, id ASC;
            """,
            (sequence_id, track_id),
        ).fetchall()

        if not det_rows:
            return None

        obs_row = connection.execute(
            """
            SELECT * FROM observations
            WHERE sequence_id = ? AND track_id = ?;
            """,
            (sequence_id, track_id),
        ).fetchone()

        event_rows = connection.execute(
            """
            SELECT id, source_event_id, event_type, severity, status,
                   first_frame, last_frame, observation_count,
                   related_frame_ids_json, confidence_values_json,
                   zone_name, zone_is_simulated, evidence_type,
                   data_source_classification, explanation
            FROM events
            WHERE sequence_id = ? AND track_id = ?
            ORDER BY first_frame ASC, id ASC;
            """,
            (sequence_id, track_id),
        ).fetchall()

    detections = [dict(r) for r in det_rows]
    frame_numbers = [int(d["frame_number"]) for d in detections]
    confidences = [float(d["confidence"]) for d in detections if d["confidence"] is not None]
    classes = Counter(str(d["object_class"]) for d in detections)

    events = []
    evidence_frames: set[int] = set()
    for er in event_rows:
        item = dict(er)
        item["evidence_frame_ids"] = json.loads(item.get("related_frame_ids_json") or "[]")
        item["confidence_values"] = json.loads(item.get("confidence_values_json") or "[]")
        evidence_frames.update(int(f) for f in item["evidence_frame_ids"])
        events.append(item)

    return {
        "sequence_id": sequence_id,
        "track_id": track_id,
        "object_class": classes.most_common(1)[0][0],
        "class_distribution": dict(classes),
        "first_frame": min(frame_numbers),
        "last_frame": max(frame_numbers),
        "observation_count": len(detections),
        "frame_numbers": frame_numbers,
        "bboxes": [
            {
                "frame_number": int(d["frame_number"]),
                "x1": float(d["bbox_x1"]),
                "y1": float(d["bbox_y1"]),
                "x2": float(d["bbox_x2"]),
                "y2": float(d["bbox_y2"]),
            }
            for d in detections
        ],
        "confidence_history": confidences,
        "avg_confidence": round(sum(confidences) / len(confidences), 4) if confidences else None,
        "min_confidence": round(min(confidences), 4) if confidences else None,
        "max_confidence": round(max(confidences), 4) if confidences else None,
        "status": obs_row["status"] if obs_row is not None else ("completed" if len(detections) >= 5 else "continuing"),
        "related_events": events,
        "evidence_frame_ids": sorted(evidence_frames) if evidence_frames else frame_numbers,
        "detections": detections,
    }
