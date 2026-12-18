"""SQLite query engine and natural-language query router for VigiDrone AI."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from config.settings import Settings, get_settings
from database.db import connection_scope


@dataclass
class QueryBundle:
    """Structured database evidence retrieved for an analyst question."""

    question: str
    intent: str
    tool_calls: list[str] = field(default_factory=list)
    records: dict[str, Any] = field(default_factory=dict)
    evidence_refs: dict[str, list[Any]] = field(
        default_factory=lambda: {
            "event_ids": [],
            "alert_ids": [],
            "sequence_ids": [],
            "track_refs": [],
            "frame_numbers": [],
        }
    )
    missing_or_unsupported: Optional[str] = None


class QueryEngine:
    """Deterministic SQLite retrieval layer for dashboard pages and Ask VigiDrone AI."""

    def __init__(self, db_path: Optional[Path] = None, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.db_path = db_path or self.settings.database_path

    def get_overview_metrics(self, sequence_id: Optional[str] = None) -> dict[str, Any]:
        """Return live database counts and distributions for Command Centre."""
        with connection_scope(db_path=self.db_path, settings=self.settings) as conn:
            seq_filter = "WHERE sequence_id = ?" if sequence_id else ""
            params: tuple[Any, ...] = (sequence_id,) if sequence_id else ()

            total_frames = int(
                conn.execute(f"SELECT COUNT(*) AS n FROM frames {seq_filter};", params).fetchone()["n"]
            )
            total_detections = int(
                conn.execute(f"SELECT COUNT(*) AS n FROM detections {seq_filter};", params).fetchone()["n"]
            )
            total_tracks = int(
                conn.execute(f"SELECT COUNT(*) AS n FROM observations {seq_filter};", params).fetchone()["n"]
            )
            tracks_ge2 = int(
                conn.execute(
                    f"SELECT COUNT(*) AS n FROM observations {seq_filter} {'AND' if sequence_id else 'WHERE'} observation_count >= 2;",
                    params,
                ).fetchone()["n"]
            )
            tracks_ge5 = int(
                conn.execute(
                    f"SELECT COUNT(*) AS n FROM observations {seq_filter} {'AND' if sequence_id else 'WHERE'} observation_count >= 5;",
                    params,
                ).fetchone()["n"]
            )
            total_events = int(
                conn.execute(f"SELECT COUNT(*) AS n FROM events {seq_filter};", params).fetchone()["n"]
            )
            if sequence_id:
                open_alerts = int(
                    conn.execute(
                        "SELECT COUNT(*) AS n FROM alerts WHERE status = 'open' AND sequence_id = ?;",
                        (sequence_id,),
                    ).fetchone()["n"]
                )
                total_alerts = int(
                    conn.execute(
                        "SELECT COUNT(*) AS n FROM alerts WHERE sequence_id = ?;",
                        (sequence_id,),
                    ).fetchone()["n"]
                )
            else:
                open_alerts = int(
                    conn.execute("SELECT COUNT(*) AS n FROM alerts WHERE status = 'open';").fetchone()["n"]
                )
                total_alerts = int(
                    conn.execute("SELECT COUNT(*) AS n FROM alerts;").fetchone()["n"]
                )

            total_telemetry = int(conn.execute("SELECT COUNT(*) AS n FROM telemetry;").fetchone()["n"])
            sequences = [
                r["sequence_id"]
                for r in conn.execute(
                    "SELECT DISTINCT sequence_id FROM frames WHERE sequence_id IS NOT NULL ORDER BY sequence_id;"
                ).fetchall()
            ]
            class_dist = [
                {"object_class": r["object_class"], "count": int(r["n"])}
                for r in conn.execute(
                    f"SELECT object_class, COUNT(*) AS n FROM detections {seq_filter} GROUP BY object_class ORDER BY n DESC;",
                    params,
                ).fetchall()
            ]
            event_type_dist = [
                {"event_type": r["event_type"], "count": int(r["n"])}
                for r in conn.execute(
                    f"SELECT event_type, COUNT(*) AS n FROM events {seq_filter} GROUP BY event_type ORDER BY n DESC;",
                    params,
                ).fetchall()
            ]
            severity_dist = [
                {"severity": r["severity"] or "unknown", "count": int(r["n"])}
                for r in conn.execute(
                    f"SELECT severity, COUNT(*) AS n FROM events {seq_filter} GROUP BY severity ORDER BY n DESC;",
                    params,
                ).fetchall()
            ]
            recent_events = [
                dict(r)
                for r in conn.execute(
                    f"""
                    SELECT id, source_event_id, event_type, severity, status, sequence_id,
                           track_id, object_class, first_frame, last_frame, observation_count,
                           zone_name, zone_is_simulated, data_source_classification, explanation
                    FROM events {seq_filter}
                    ORDER BY id ASC
                    LIMIT 25;
                    """,
                    params,
                ).fetchall()
            ]
            telemetry_alerts_count = int(
                conn.execute(
                    "SELECT COUNT(*) AS n FROM alerts WHERE data_source_classification = 'simulated_telemetry';"
                ).fetchone()["n"]
            )

        return {
            "total_sequences": len(sequences),
            "sequences": sequences,
            "total_frames": total_frames,
            "total_detections": total_detections,
            "total_tracks": total_tracks,
            "tracks_ge2": tracks_ge2,
            "tracks_ge5": tracks_ge5,
            "total_events": total_events,
            "open_alerts": open_alerts,
            "total_alerts": total_alerts,
            "telemetry_alerts_count": telemetry_alerts_count,
            "total_telemetry": total_telemetry,
            "class_distribution": class_dist,
            "event_type_distribution": event_type_dist,
            "severity_distribution": severity_dist,
            "recent_events": recent_events,
        }

    def list_sequences(self) -> list[str]:
        with connection_scope(db_path=self.db_path, settings=self.settings) as conn:
            rows = conn.execute(
                "SELECT DISTINCT sequence_id FROM frames WHERE sequence_id IS NOT NULL ORDER BY sequence_id;"
            ).fetchall()
        return [str(r["sequence_id"]) for r in rows]

    def list_sequence_frames(self, sequence_id: str) -> list[int]:
        from vision.frame_processor import list_available_frame_images

        with connection_scope(db_path=self.db_path, settings=self.settings) as conn:
            rows = conn.execute(
                "SELECT DISTINCT frame_number FROM frames WHERE sequence_id = ? ORDER BY frame_number ASC;",
                (sequence_id,),
            ).fetchall()
        db_nums = {int(r["frame_number"]) for r in rows}
        disk_nums = set(list_available_frame_images(sequence_id, settings=self.settings))
        return sorted(db_nums | disk_nums)

    def query_detections(
        self,
        *,
        object_class: Optional[str] = None,
        sequence_id: Optional[str] = None,
        frame_number: Optional[int] = None,
        track_id: Optional[int] = None,
        min_confidence: Optional[float] = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if object_class:
            clauses.append("LOWER(object_class) = LOWER(?)")
            params.append(object_class)
        if sequence_id:
            clauses.append("sequence_id = ?")
            params.append(sequence_id)
        if frame_number is not None:
            clauses.append("frame_number = ?")
            params.append(frame_number)
        if track_id is not None:
            clauses.append("track_id = ?")
            params.append(track_id)
        if min_confidence is not None:
            clauses.append("confidence >= ?")
            params.append(min_confidence)

        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"""
            SELECT id, frame_id, frame_number, timestamp_relative_seconds, object_class,
                   class_id, confidence, track_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                   source, sequence_id
            FROM detections
            {where_sql}
            ORDER BY sequence_id ASC, frame_number ASC, confidence DESC
            LIMIT ?;
        """
        params.append(limit)
        with connection_scope(db_path=self.db_path, settings=self.settings) as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def count_detections(
        self,
        *,
        object_class: Optional[str] = None,
        sequence_id: Optional[str] = None,
    ) -> int:
        clauses: list[str] = []
        params: list[Any] = []
        if object_class:
            clauses.append("LOWER(object_class) = LOWER(?)")
            params.append(object_class)
        if sequence_id:
            clauses.append("sequence_id = ?")
            params.append(sequence_id)
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with connection_scope(db_path=self.db_path, settings=self.settings) as conn:
            row = conn.execute(f"SELECT COUNT(*) AS n FROM detections {where_sql};", params).fetchone()
        return int(row["n"])

    def query_events(
        self,
        *,
        event_type: Optional[str] = None,
        event_type_prefix: Optional[str] = None,
        object_class: Optional[str] = None,
        severity: Optional[str] = None,
        status: Optional[str] = None,
        sequence_id: Optional[str] = None,
        track_id: Optional[int] = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if event_type:
            clauses.append("event_type = ?")
            params.append(event_type)
        if event_type_prefix:
            clauses.append("event_type LIKE ?")
            params.append(f"{event_type_prefix}%")
        if object_class:
            clauses.append("LOWER(object_class) = LOWER(?)")
            params.append(object_class)
        if severity:
            clauses.append("LOWER(severity) = LOWER(?)")
            params.append(severity)
        if status:
            clauses.append("LOWER(status) = LOWER(?)")
            params.append(status)
        if sequence_id:
            clauses.append("sequence_id = ?")
            params.append(sequence_id)
        if track_id is not None:
            clauses.append("track_id = ?")
            params.append(track_id)

        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"""
            SELECT id, source_event_id, event_type, severity, status, sequence_id,
                   track_id, object_class, first_frame, last_frame, observation_count,
                   related_frame_ids_json, related_detection_ids_json, confidence_values_json,
                   zone_name, zone_id, zone_is_simulated, evidence_type,
                   data_source_classification, explanation
            FROM events
            {where_sql}
            ORDER BY id ASC
            LIMIT ?;
        """
        params.append(limit)
        with connection_scope(db_path=self.db_path, settings=self.settings) as conn:
            rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
        for r in rows:
            r["evidence_frame_ids"] = json.loads(r.get("related_frame_ids_json") or "[]")
            r["confidence_values"] = json.loads(r.get("confidence_values_json") or "[]")
        return rows

    def get_event_by_id(self, event_identifier: str) -> Optional[dict[str, Any]]:
        with connection_scope(db_path=self.db_path, settings=self.settings) as conn:
            row = conn.execute(
                """
                SELECT * FROM events
                WHERE UPPER(source_event_id) = UPPER(?) OR CAST(id AS TEXT) = ?;
                """,
                (event_identifier, event_identifier),
            ).fetchone()
            if row is None:
                return None
            ev = dict(row)
            ev["evidence_frame_ids"] = json.loads(ev.get("related_frame_ids_json") or "[]")
            ev["confidence_values"] = json.loads(ev.get("confidence_values_json") or "[]")
            ev["related_detection_ids"] = json.loads(ev.get("related_detection_ids_json") or "[]")

            det_rows = []
            if ev.get("sequence_id") and ev.get("track_id") is not None and ev["evidence_frame_ids"]:
                placeholders = ",".join("?" for _ in ev["evidence_frame_ids"])
                det_rows = [
                    dict(d)
                    for d in conn.execute(
                        f"""
                        SELECT id, frame_number, object_class, confidence, track_id,
                               bbox_x1, bbox_y1, bbox_x2, bbox_y2, source, sequence_id
                        FROM detections
                        WHERE sequence_id = ? AND track_id = ? AND frame_number IN ({placeholders})
                        ORDER BY frame_number ASC;
                        """,
                        [ev["sequence_id"], ev["track_id"], *ev["evidence_frame_ids"]],
                    ).fetchall()
                ]
            ev["evidence_detections"] = det_rows
            return ev

    def get_events_by_ids(self, event_identifiers: list[str]) -> dict[str, Any]:
        """Retrieve several event records and their sequence-local track context.

        Event IDs are deduplicated while preserving the order supplied by the user.
        Missing IDs are reported separately so valid evidence is still returned.
        """
        requested_ids = list(
            dict.fromkeys(
                str(event_id).strip().upper()
                for event_id in event_identifiers
                if str(event_id).strip()
            )
        )

        retrieved_events: list[dict[str, Any]] = []
        missing_ids: list[str] = []

        # Imported locally to keep the query engine's base imports lightweight.
        from agent.context_manager import get_track_history

        for event_id in requested_ids:
            event = self.get_event_by_id(event_id)
            if event is None:
                missing_ids.append(event_id)
                continue

            track_history = None
            sequence_id = event.get("sequence_id")
            track_id = event.get("track_id")
            if sequence_id and track_id is not None:
                history = get_track_history(
                    str(sequence_id),
                    int(track_id),
                    db_path=self.db_path,
                    settings=self.settings,
                )
                if history:
                    track_history = {
                        key: history[key]
                        for key in (
                            "first_frame",
                            "last_frame",
                            "observation_count",
                            "avg_confidence",
                            "status",
                        )
                        if key in history
                    }
                    track_history["sample_detections"] = (history.get("detections") or [])[:20]

            retrieved_events.append(
                {
                    "event": event,
                    "track_history": track_history,
                }
            )

        return {
            "requested_event_ids": requested_ids,
            "retrieved_event_count": len(retrieved_events),
            "missing_event_ids": missing_ids,
            "events": retrieved_events,
            "validation_passed": not missing_ids and len(retrieved_events) == len(requested_ids),
        }

    def query_alerts(
        self,
        *,
        severity: Optional[str] = None,
        status: Optional[str] = None,
        event_type: Optional[str] = None,
        category: Optional[str] = None,
        sequence_id: Optional[str] = None,
        limit: int = 300,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if severity and severity.lower() != "all":
            clauses.append("LOWER(a.severity) = LOWER(?)")
            params.append(severity)
        if status and status.lower() != "all":
            clauses.append("LOWER(a.status) = LOWER(?)")
            params.append(status)
        if event_type and event_type.lower() != "all":
            clauses.append("a.event_type = ?")
            params.append(event_type)
        if category == "telemetry":
            clauses.append("a.data_source_classification = 'simulated_telemetry'")
        elif category == "visual":
            clauses.append("a.data_source_classification != 'simulated_telemetry'")
        if sequence_id and sequence_id.lower() != "all":
            clauses.append("a.sequence_id = ?")
            params.append(sequence_id)

        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"""
            SELECT a.*, e.source_event_id, e.object_class, e.first_frame, e.last_frame,
                   e.zone_name, e.zone_is_simulated
            FROM alerts a
            LEFT JOIN events e ON a.event_id = e.id
            {where_sql}
            ORDER BY
                CASE LOWER(a.severity)
                    WHEN 'critical' THEN 0
                    WHEN 'high' THEN 1
                    WHEN 'medium' THEN 2
                    WHEN 'low' THEN 3
                    ELSE 4
                END,
                a.id ASC
            LIMIT ?;
        """
        params.append(limit)
        with connection_scope(db_path=self.db_path, settings=self.settings) as conn:
            rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
        for r in rows:
            r["supporting_frame_ids"] = json.loads(r.get("supporting_frame_ids_json") or "[]")
            r["supporting_detection_ids"] = json.loads(r.get("supporting_detection_ids_json") or "[]")
            r["related_telemetry_ids"] = json.loads(r.get("related_telemetry_ids_json") or "[]")
        return rows

    def get_alert_by_id(self, alert_id: str) -> Optional[dict[str, Any]]:
        with connection_scope(db_path=self.db_path, settings=self.settings) as conn:
            row = conn.execute(
                """
                SELECT a.*, e.source_event_id, e.object_class, e.first_frame, e.last_frame,
                       e.observation_count, e.confidence_values_json,
                       e.related_frame_ids_json AS event_frame_ids_json,
                       e.zone_name, e.zone_is_simulated, e.explanation AS event_explanation
                FROM alerts a
                LEFT JOIN events e ON a.event_id = e.id
                WHERE UPPER(a.alert_id) = UPPER(?);
                """,
                (alert_id,),
            ).fetchone()
            if row is None:
                return None
            alert = dict(row)
            supporting_frames = json.loads(alert.get("supporting_frame_ids_json") or "[]")
            if not supporting_frames and alert.get("event_frame_ids_json"):
                supporting_frames = json.loads(alert.get("event_frame_ids_json") or "[]")
            alert["supporting_frame_ids"] = [int(f) for f in supporting_frames]
            alert["supporting_detection_ids"] = json.loads(alert.get("supporting_detection_ids_json") or "[]")
            alert["related_telemetry_ids"] = json.loads(alert.get("related_telemetry_ids_json") or "[]")
            alert["confidence_values"] = json.loads(alert.get("confidence_values_json") or "[]")
            alert["is_telemetry_alert"] = alert.get("data_source_classification") == "simulated_telemetry"

            tel_samples: list[dict[str, Any]] = []
            if alert["related_telemetry_ids"]:
                placeholders = ",".join("?" for _ in alert["related_telemetry_ids"])
                tel_samples = [
                    dict(t)
                    for t in conn.execute(
                        f"SELECT * FROM telemetry WHERE id IN ({placeholders}) ORDER BY timestamp ASC;",
                        alert["related_telemetry_ids"],
                    ).fetchall()
                ]
            alert["telemetry_evidence"] = tel_samples
            return alert

    def query_telemetry(self, *, scenario: Optional[str] = None, limit: int = 500) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if scenario and scenario.lower() != "all":
            clauses.append("scenario = ?")
            params.append(scenario)
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with connection_scope(db_path=self.db_path, settings=self.settings) as conn:
            return [
                dict(r)
                for r in conn.execute(
                    f"SELECT * FROM telemetry {where_sql} ORDER BY timestamp ASC, id ASC LIMIT ?;",
                    [*params, limit],
                ).fetchall()
            ]

    def get_frame_details(self, sequence_id: str, frame_number: int) -> dict[str, Any]:
        with connection_scope(db_path=self.db_path, settings=self.settings) as conn:
            frame_row = conn.execute(
                "SELECT * FROM frames WHERE sequence_id = ? AND frame_number = ? LIMIT 1;",
                (sequence_id, frame_number),
            ).fetchone()
            dets = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT * FROM detections
                    WHERE sequence_id = ? AND frame_number = ?
                    ORDER BY confidence DESC, id ASC;
                    """,
                    (sequence_id, frame_number),
                ).fetchall()
            ]
        return {
            "sequence_id": sequence_id,
            "frame_number": frame_number,
            "frame": dict(frame_row) if frame_row else None,
            "detections": dets,
        }

    def get_sequence_summary_evidence(self, sequence_id: str) -> dict[str, Any]:
        """Collect all stored SQLite evidence for a single VisDrone sequence."""
        frames = self.list_sequence_frames(sequence_id)
        with connection_scope(db_path=self.db_path, settings=self.settings) as conn:
            det_agg = conn.execute(
                """
                SELECT COUNT(*) AS total_detections,
                       COUNT(DISTINCT track_id) AS unique_tracks,
                       MIN(confidence) AS min_conf,
                       AVG(confidence) AS avg_conf,
                       MAX(confidence) AS max_conf,
                       MIN(frame_number) AS min_det_frame,
                       MAX(frame_number) AS max_det_frame
                FROM detections
                WHERE sequence_id = ?;
                """,
                (sequence_id,),
            ).fetchone()

            class_rows = [
                {
                    "object_class": str(r["object_class"]),
                    "count": int(r["cnt"]),
                    "unique_tracks": int(r["tracks"]),
                    "avg_confidence": round(float(r["avg_conf"]), 4) if r["avg_conf"] is not None else None,
                    "min_confidence": round(float(r["min_conf"]), 4) if r["min_conf"] is not None else None,
                    "max_confidence": round(float(r["max_conf"]), 4) if r["max_conf"] is not None else None,
                }
                for r in conn.execute(
                    """
                    SELECT object_class,
                           COUNT(*) AS cnt,
                           COUNT(DISTINCT track_id) AS tracks,
                           AVG(confidence) AS avg_conf,
                           MIN(confidence) AS min_conf,
                           MAX(confidence) AS max_conf
                    FROM detections
                    WHERE sequence_id = ?
                    GROUP BY object_class
                    ORDER BY cnt DESC, object_class ASC;
                    """,
                    (sequence_id,),
                ).fetchall()
            ]

            event_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT id, source_event_id, event_type, severity, status,
                           track_id, object_class, first_frame, last_frame,
                           observation_count, related_frame_ids_json,
                           confidence_values_json, zone_name, zone_is_simulated,
                           evidence_type, data_source_classification, explanation
                    FROM events
                    WHERE sequence_id = ?
                    ORDER BY first_frame ASC, id ASC;
                    """,
                    (sequence_id,),
                ).fetchall()
            ]

        event_counts_by_type: dict[str, int] = {}
        notable_events: list[dict[str, Any]] = []
        relevant_frame_numbers: set[int] = set()
        relevant_event_ids: list[str] = []

        for ev in event_rows:
            etype = str(ev["event_type"])
            event_counts_by_type[etype] = event_counts_by_type.get(etype, 0) + 1
            ev_id = str(ev.get("source_event_id") or f"EVT-DB-{ev['id']}")
            ev_frames = [int(f) for f in json.loads(ev.get("related_frame_ids_json") or "[]")]
            ev_confs = [float(c) for c in json.loads(ev.get("confidence_values_json") or "[]")]
            relevant_event_ids.append(ev_id)
            relevant_frame_numbers.update(ev_frames)
            if ev.get("first_frame") is not None:
                relevant_frame_numbers.add(int(ev["first_frame"]))
            if ev.get("last_frame") is not None:
                relevant_frame_numbers.add(int(ev["last_frame"]))

            notable_events.append(
                {
                    "event_id": ev_id,
                    "event_type": etype,
                    "severity": str(ev.get("severity") or "medium"),
                    "status": str(ev.get("status") or "candidate"),
                    "object_class": ev.get("object_class"),
                    "track_id": ev.get("track_id"),
                    "first_frame": ev.get("first_frame"),
                    "last_frame": ev.get("last_frame"),
                    "observation_count": ev.get("observation_count"),
                    "evidence_frame_ids": ev_frames,
                    "avg_confidence": round(sum(ev_confs) / len(ev_confs), 4) if ev_confs else None,
                    "zone_name": ev.get("zone_name"),
                    "zone_is_simulated": bool(ev.get("zone_is_simulated", True)),
                }
            )

        total_detections = int(det_agg["total_detections"]) if det_agg else 0
        unique_tracks = int(det_agg["unique_tracks"]) if det_agg else 0
        has_records = bool(frames or total_detections > 0 or notable_events)

        return {
            "sequence_id": sequence_id,
            "has_records": has_records,
            "sampled_frames_count": len(frames),
            "frame_range": {"first": min(frames), "last": max(frames)} if frames else None,
            "total_detections": total_detections,
            "unique_track_count": unique_tracks,
            "overall_confidence": {
                "min": round(float(det_agg["min_conf"]), 4) if det_agg and det_agg["min_conf"] is not None else None,
                "avg": round(float(det_agg["avg_conf"]), 4) if det_agg and det_agg["avg_conf"] is not None else None,
                "max": round(float(det_agg["max_conf"]), 4) if det_agg and det_agg["max_conf"] is not None else None,
            },
            "class_counts": class_rows,
            "total_events": len(notable_events),
            "event_counts_by_type": event_counts_by_type,
            "notable_events": notable_events,
            "relevant_event_ids": relevant_event_ids,
            "relevant_frame_numbers": sorted(relevant_frame_numbers),
        }

    def route_question(self, question: str) -> QueryBundle:
        """Route natural-language questions to deterministic SQL evidence retrieval."""
        q = question.strip()
        ql = q.lower()

        # Guard against requests for fabricated data not present in VisDrone/DB
        if any(
            kw in ql
            for kw in (
                "license plate",
                "number plate",
                "driver name",
                "identity of the person",
                "who is the person",
                "real gps of visdrone",
                "actual gps of uav",
                "real-world address",
            )
        ):
            return QueryBundle(
                question=q,
                intent="unsupported_or_not_in_data",
                tool_calls=["schema_boundary_check"],
                missing_or_unsupported=(
                    "The database stores YOLO11n+ByteTrack detections, sequence-local track IDs, "
                    "simulated demo-zone events, and simulated telemetry. It does not contain "
                    "person identities, license plates, or real-world VisDrone GPS coordinates."
                ),
            )

        # Extract explicit event IDs before applying the unknown-event guard.
        # A comparison question may legitimately contain wording such as
        # "identify any missing event IDs" while also supplying valid EVT IDs.
        # Such a question must go through multi-event retrieval, not the guard.
        requested_event_ids = list(
            dict.fromkeys(
                event_id.upper()
                for event_id in re.findall(r"\b(EVT-\d+)\b", q, flags=re.IGNORECASE)
            )
        )

        # Only treat "unknown/nonexistent/missing event" as an unknown-event
        # request when the user did not provide any concrete EVT identifier.
        if not requested_event_ids and any(
            kw in ql for kw in ("unknown event", "nonexistent event", "missing event")
        ):
            return QueryBundle(
                question=q,
                intent="explain_event",
                tool_calls=["get_event_by_id('UNKNOWN')"],
                missing_or_unsupported="No valid event ID was provided or matched in the database (example valid format: EVT-00001).",
            )

        # Handle questions that explicitly reference two or more event IDs.
        # This must run before the single-event regex below, which only captures
        # the first matching ID.
        if len(requested_event_ids) >= 2:
            evidence = self.get_events_by_ids(requested_event_ids)
            event_items = evidence["events"]
            multi_event_tool_calls = [
                f"get_event_by_id('{event_id}')" for event_id in requested_event_ids
            ]
            for item in event_items:
                event = item["event"]
                if event.get("sequence_id") and event.get("track_id") is not None:
                    multi_event_tool_calls.append(
                        f"get_track_history('{event['sequence_id']}', {event['track_id']})"
                    )

            bundle = QueryBundle(
                question=q,
                intent="multi_event_investigation",
                tool_calls=multi_event_tool_calls,
                records=evidence,
            )

            if not event_items:
                bundle.missing_or_unsupported = (
                    "None of the requested event IDs were found in the database. "
                    f"Missing IDs: {', '.join(evidence['missing_event_ids'])}."
                )
                return bundle

            retrieved_ids: list[str] = []
            sequence_ids: set[str] = set()
            track_refs: set[str] = set()
            frame_numbers: set[int] = set()

            for item in event_items:
                event = item["event"]
                event_id = str(event.get("source_event_id") or "").strip()
                if event_id:
                    retrieved_ids.append(event_id)

                sequence_id = event.get("sequence_id")
                track_id = event.get("track_id")
                if sequence_id:
                    sequence_ids.add(str(sequence_id))
                    if track_id is not None:
                        track_refs.add(f"{sequence_id}:{track_id}")

                for frame_number in event.get("evidence_frame_ids", []):
                    try:
                        frame_numbers.add(int(frame_number))
                    except (TypeError, ValueError):
                        continue

            bundle.evidence_refs["event_ids"] = retrieved_ids
            bundle.evidence_refs["sequence_ids"] = sorted(sequence_ids)
            bundle.evidence_refs["track_refs"] = sorted(track_refs)
            bundle.evidence_refs["frame_numbers"] = sorted(frame_numbers)
            return bundle

        ev_match = re.search(r"\b(EVT-\d+)\b", q, flags=re.IGNORECASE)
        if ev_match:
            ev_id = ev_match.group(1).upper()
            ev = self.get_event_by_id(ev_id)
            bundle = QueryBundle(
                question=q,
                intent="explain_event",
                tool_calls=[f"get_event_by_id('{ev_id}')"],
            )
            if ev is None:
                bundle.missing_or_unsupported = f"Event {ev_id} was not found in the database."
                return bundle
            track_hist = None
            if ev.get("sequence_id") and ev.get("track_id") is not None:
                from agent.context_manager import get_track_history

                track_hist = get_track_history(
                    str(ev["sequence_id"]),
                    int(ev["track_id"]),
                    db_path=self.db_path,
                    settings=self.settings,
                )
                bundle.tool_calls.append(
                    f"get_track_history('{ev['sequence_id']}', {ev['track_id']})"
                )
            bundle.records = {"event": ev, "track_history_summary": {
                k: track_hist[k]
                for k in ("first_frame", "last_frame", "observation_count", "avg_confidence", "status")
            } if track_hist else None}
            bundle.evidence_refs["event_ids"] = [ev.get("source_event_id") or ev_id]
            if ev.get("sequence_id"):
                bundle.evidence_refs["sequence_ids"] = [ev["sequence_id"]]
                if ev.get("track_id") is not None:
                    bundle.evidence_refs["track_refs"] = [f"{ev['sequence_id']}:{ev['track_id']}"]
            bundle.evidence_refs["frame_numbers"] = ev.get("evidence_frame_ids", [])
            return bundle

        # 2. Explain specific alert ID (TEL-DELAY-0001, TEL-LOWBAT-0001, ALT-EVT-00001)
        al_match = re.search(r"\b((?:TEL-[A-Z]+-\d+)|(?:ALT-EVT-\d+))\b", q, flags=re.IGNORECASE)
        if al_match:
            al_id = al_match.group(1).upper()
            al = self.get_alert_by_id(al_id)
            bundle = QueryBundle(
                question=q,
                intent="explain_alert",
                tool_calls=[f"get_alert_by_id('{al_id}')"],
            )
            if al is None:
                bundle.missing_or_unsupported = f"Alert {al_id} was not found in the database."
                return bundle
            bundle.records = {"alert": al}
            bundle.evidence_refs["alert_ids"] = [al["alert_id"]]
            if al.get("source_event_id"):
                bundle.evidence_refs["event_ids"] = [al["source_event_id"]]
            if al.get("sequence_id"):
                bundle.evidence_refs["sequence_ids"] = [al["sequence_id"]]
            if al.get("supporting_frame_ids"):
                bundle.evidence_refs["frame_numbers"] = al["supporting_frame_ids"]
            return bundle

        # 3. Sequence summary (e.g. "Summarise the sequence uav0000009_03358_v" or "Summarize this drone sequence")
        seq_match = re.search(r"\b(uav\d+_\d+_[a-z])\b", q, flags=re.IGNORECASE)
        if any(kw in ql for kw in ("summarize", "summarise", "summary")):
            if seq_match:
                seq_id = seq_match.group(1)
                ev = self.get_sequence_summary_evidence(seq_id)
                bundle = QueryBundle(
                    question=q,
                    intent="sequence_summary",
                    tool_calls=[f"get_sequence_summary_evidence('{seq_id}')"],
                    records={"sequence_summary": ev},
                )
                if not ev.get("has_records"):
                    bundle.missing_or_unsupported = f"No stored records found for sequence {seq_id}."
                else:
                    bundle.evidence_refs["sequence_ids"] = [seq_id]
                    bundle.evidence_refs["event_ids"] = ev["relevant_event_ids"][:25]
                    bundle.evidence_refs["frame_numbers"] = ev["relevant_frame_numbers"][:25]
                return bundle
            overview = self.get_overview_metrics()
            return QueryBundle(
                question=q,
                intent="sequence_summary",
                tool_calls=["get_overview_metrics()"],
                records={"overview": overview},
                evidence_refs={
                    "event_ids": [e["source_event_id"] for e in overview["recent_events"][:10] if e.get("source_event_id")],
                    "alert_ids": [],
                    "sequence_ids": overview["sequences"],
                    "track_refs": [],
                    "frame_numbers": [],
                },
            )

        # 4. Track history in sequence (e.g., track 214 in sequence uav0000009_03358_v)
        track_match = re.search(r"\btrack\s*#?\s*(\d+)\b", q, flags=re.IGNORECASE)
        if track_match:
            tid = int(track_match.group(1))
            if seq_match:
                from agent.context_manager import get_track_history

                seq_id = seq_match.group(1)
                hist = get_track_history(seq_id, tid, db_path=self.db_path, settings=self.settings)
                bundle = QueryBundle(
                    question=q,
                    intent="track_history",
                    tool_calls=[f"get_track_history('{seq_id}', {tid})"],
                )
                if hist is None:
                    bundle.missing_or_unsupported = (
                        f"Track {tid} was not found in sequence {seq_id}."
                    )
                    return bundle
                # Keep compact sample of detections for LLM/display
                hist_compact = {
                    k: v for k, v in hist.items() if k != "detections"
                }
                hist_compact["sample_detections"] = hist["detections"][:20]
                bundle.records = {"track_history": hist_compact}
                bundle.evidence_refs["sequence_ids"] = [seq_id]
                bundle.evidence_refs["track_refs"] = [f"{seq_id}:{tid}"]
                bundle.evidence_refs["frame_numbers"] = hist["frame_numbers"]
                bundle.evidence_refs["event_ids"] = [
                    ev["source_event_id"] for ev in hist["related_events"] if ev.get("source_event_id")
                ]
                return bundle
            # Track ID without sequence ID -> find matching sequences
            with connection_scope(db_path=self.db_path, settings=self.settings) as conn:
                matches = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT sequence_id, track_id, object_class, first_frame, last_frame, observation_count FROM observations WHERE track_id = ?;",
                        (tid,),
                    ).fetchall()
                ]
            bundle = QueryBundle(
                question=q,
                intent="track_lookup_across_sequences",
                tool_calls=[f"find_track_sequences({tid})"],
                records={"matching_tracks": matches},
            )
            if not matches:
                bundle.missing_or_unsupported = f"No observations found for track {tid}."
            else:
                bundle.evidence_refs["sequence_ids"] = [m["sequence_id"] for m in matches]
                bundle.evidence_refs["track_refs"] = [f"{m['sequence_id']}:{tid}" for m in matches]
            return bundle

        # 4. Detections in a specific frame
        frame_match = re.search(r"\bframe\s*#?\s*(\d+)\b", q, flags=re.IGNORECASE)
        if frame_match:
            fn = int(frame_match.group(1))
            seq_id = seq_match.group(1) if seq_match else None
            if seq_id:
                details = self.get_frame_details(seq_id, fn)
                bundle = QueryBundle(
                    question=q,
                    intent="frame_detections",
                    tool_calls=[f"get_frame_details('{seq_id}', {fn})"],
                    records={"sequence_id": seq_id, "frame_number": fn, "detections": details["detections"][:50], "total_in_frame": len(details["detections"])},
                )
                bundle.evidence_refs["sequence_ids"] = [seq_id]
                bundle.evidence_refs["frame_numbers"] = [fn]
                return bundle
            dets = self.query_detections(frame_number=fn, limit=50)
            seqs_found = sorted({d["sequence_id"] for d in dets if d.get("sequence_id")})
            return QueryBundle(
                question=q,
                intent="frame_detections",
                tool_calls=[f"query_detections(frame_number={fn})"],
                records={"frame_number": fn, "detections": dets, "sequences_with_frame": seqs_found},
                evidence_refs={
                    "event_ids": [],
                    "alert_ids": [],
                    "sequence_ids": seqs_found,
                    "track_refs": [],
                    "frame_numbers": [fn],
                },
            )

        # 5. Open / severity / specific-type alerts
        if "alert" in ql:
            sev = "high" if "high" in ql else ("medium" if "medium" in ql else ("low" if "low severity" in ql else None))
            stat = "open" if "open" in ql else ("resolved" if "resolved" in ql else ("acknowledged" if "acknowledged" in ql else None))
            ev_type = None
            if "low battery" in ql or "battery" in ql:
                ev_type = "LOW_BATTERY"
            elif "low altitude" in ql or "altitude" in ql:
                ev_type = "LOW_ALTITUDE"
            elif "delay" in ql:
                ev_type = "DELAYED_TELEMETRY"
            elif "interruption" in ql or "gap" in ql:
                ev_type = "TELEMETRY_INTERRUPTION"
            cat = "telemetry" if ("telemetry" in ql or ev_type is not None) else None
            seq_id = seq_match.group(1) if seq_match else None
            alerts = self.query_alerts(
                severity=sev,
                status=stat,
                event_type=ev_type,
                category=cat,
                sequence_id=seq_id,
                limit=100,
            )
            return QueryBundle(
                question=q,
                intent="query_alerts",
                tool_calls=[
                    f"query_alerts(severity={sev}, status={stat}, event_type={ev_type}, category={cat}, sequence_id={seq_id})"
                ],
                records={"alerts": alerts[:30], "total_matching_alerts": len(alerts)},
                evidence_refs={
                    "event_ids": [a["source_event_id"] for a in alerts[:20] if a.get("source_event_id")],
                    "alert_ids": [a["alert_id"] for a in alerts[:20]],
                    "sequence_ids": sorted({a["sequence_id"] for a in alerts[:20] if a.get("sequence_id")}),
                    "track_refs": [],
                    "frame_numbers": [],
                },
            )

        # 6. Potential person loitering events
        if "loiter" in ql:
            seq_id = seq_match.group(1) if seq_match else None
            evs = self.query_events(event_type="POTENTIAL_PERSON_LOITERING", sequence_id=seq_id, limit=100)
            return QueryBundle(
                question=q,
                intent="loitering_events",
                tool_calls=[f"query_events(event_type='POTENTIAL_PERSON_LOITERING', sequence_id={seq_id})"],
                records={"events": evs, "total": len(evs)},
                evidence_refs={
                    "event_ids": [e["source_event_id"] for e in evs if e.get("source_event_id")],
                    "alert_ids": [],
                    "sequence_ids": sorted({e["sequence_id"] for e in evs if e.get("sequence_id")}),
                    "track_refs": [f"{e['sequence_id']}:{e['track_id']}" for e in evs if e.get("sequence_id") and e.get("track_id") is not None],
                    "frame_numbers": sorted({fn for e in evs for fn in e.get("evidence_frame_ids", [])}),
                },
            )

        # 7. Vehicle events (all vehicle events or specifically entries)
        if "vehicle" in ql and ("event" in ql or "zone" in ql or "entr" in ql):
            seq_id = seq_match.group(1) if seq_match else None
            if "entr" in ql:
                evs = self.query_events(event_type="VEHICLE_ENTERED_DEMO_ZONE", sequence_id=seq_id, limit=200)
                tool_call = f"query_events(event_type='VEHICLE_ENTERED_DEMO_ZONE', sequence_id={seq_id})"
            else:
                evs = self.query_events(event_type_prefix="VEHICLE_", sequence_id=seq_id, limit=200)
                tool_call = f"query_events(event_type_prefix='VEHICLE_', sequence_id={seq_id})"
            return QueryBundle(
                question=q,
                intent="vehicle_events",
                tool_calls=[tool_call],
                records={"events": evs[:25], "total": len(evs)},
                evidence_refs={
                    "event_ids": [e["source_event_id"] for e in evs[:25] if e.get("source_event_id")],
                    "alert_ids": [],
                    "sequence_ids": sorted({e["sequence_id"] for e in evs if e.get("sequence_id")}),
                    "track_refs": [f"{e['sequence_id']}:{e['track_id']}" for e in evs[:25] if e.get("sequence_id") and e.get("track_id") is not None],
                    "frame_numbers": [],
                },
            )

        # 8. Object classes detected ("What objects were detected?")
        if any(kw in ql for kw in ("what objects", "which objects", "object classes", "classes were detected")):
            seq_id = seq_match.group(1) if seq_match else None
            overview = self.get_overview_metrics(sequence_id=seq_id)
            return QueryBundle(
                question=q,
                intent="object_classes_summary",
                tool_calls=[f"get_overview_metrics(sequence_id={seq_id})"],
                records={
                    "sequence_id": seq_id,
                    "total_detections": overview["total_detections"],
                    "class_distribution": overview["class_distribution"],
                },
                evidence_refs={
                    "event_ids": [],
                    "alert_ids": [],
                    "sequence_ids": [seq_id] if seq_id else overview["sequences"],
                    "track_refs": [],
                    "frame_numbers": [],
                },
            )

        # 9. Specific object class detections (truck, car, bus, person, motorcycle, etc.)
        known_classes = ("truck", "car", "bus", "person", "motorcycle", "bicycle", "train", "boat", "suitcase")
        matched_class = next((c for c in known_classes if re.search(rf"\b{c}s?\b", ql)), None)
        if matched_class:
            seq_id = seq_match.group(1) if seq_match else None
            total_cls = self.count_detections(object_class=matched_class, sequence_id=seq_id)
            dets = self.query_detections(object_class=matched_class, sequence_id=seq_id, limit=30)
            seqs_found = sorted({d["sequence_id"] for d in dets if d.get("sequence_id")})
            return QueryBundle(
                question=q,
                intent="class_detections",
                tool_calls=[
                    f"count_detections(object_class='{matched_class}', sequence_id={seq_id})",
                    f"query_detections(object_class='{matched_class}', sequence_id={seq_id}, limit=30)",
                ],
                records={
                    "object_class": matched_class,
                    "total_detections": total_cls,
                    "sample_detections": dets,
                },
                evidence_refs={
                    "event_ids": [],
                    "alert_ids": [],
                    "sequence_ids": seqs_found,
                    "track_refs": [
                        f"{d['sequence_id']}:{d['track_id']}"
                        for d in dets[:15]
                        if d.get("sequence_id") and d.get("track_id") is not None
                    ],
                    "frame_numbers": sorted({int(d["frame_number"]) for d in dets[:15]}),
                },
            )

        # 10. Telemetry summary / battery / altitude / delay / interruption
        if any(kw in ql for kw in ("telemetry", "battery", "altitude", "delay", "interruption", "flight")):
            scen = None
            ev_type = None
            if "low battery" in ql or "battery" in ql:
                scen = "low_battery"
                ev_type = "LOW_BATTERY"
            elif "low altitude" in ql or "altitude" in ql:
                scen = "low_altitude"
                ev_type = "LOW_ALTITUDE"
            elif "delay" in ql:
                scen = "delayed_telemetry"
                ev_type = "DELAYED_TELEMETRY"
            elif "interruption" in ql or "gap" in ql:
                scen = "telemetry_interruption"
                ev_type = "TELEMETRY_INTERRUPTION"
            elif "normal" in ql:
                scen = "normal_flight"

            tel_rows = self.query_telemetry(scenario=scen, limit=100)
            tel_alerts = self.query_alerts(category="telemetry", event_type=ev_type, limit=20)
            return QueryBundle(
                question=q,
                intent="telemetry_summary",
                tool_calls=[
                    f"query_telemetry(scenario={scen})",
                    f"query_alerts(category='telemetry', event_type={ev_type})",
                ],
                records={
                    "scenario": scen,
                    "telemetry_count": len(tel_rows),
                    "telemetry_alerts": tel_alerts,
                    "sample_telemetry": tel_rows[:15],
                },
                evidence_refs={
                    "event_ids": [],
                    "alert_ids": [a["alert_id"] for a in tel_alerts],
                    "sequence_ids": [],
                    "track_refs": [],
                    "frame_numbers": [],
                },
            )

        # 11. General events or database overview fallback
        if "event" in ql:
            seq_id = seq_match.group(1) if seq_match else None
            evs = self.query_events(sequence_id=seq_id, limit=200 if seq_id else 25)
            overview = self.get_overview_metrics(sequence_id=seq_id)
            return QueryBundle(
                question=q,
                intent="events_overview",
                tool_calls=[
                    f"get_overview_metrics(sequence_id={seq_id})",
                    f"query_events(sequence_id={seq_id})",
                ],
                records={
                    "sequence_id": seq_id,
                    "total_events": overview["total_events"],
                    "event_type_distribution": overview["event_type_distribution"],
                    "sample_events": evs[:25],
                },
                evidence_refs={
                    "event_ids": [e["source_event_id"] for e in evs[:15] if e.get("source_event_id")],
                    "alert_ids": [],
                    "sequence_ids": [seq_id] if seq_id else sorted({e["sequence_id"] for e in evs[:15] if e.get("sequence_id")}),
                    "track_refs": [],
                    "frame_numbers": [],
                },
            )

        overview = self.get_overview_metrics()
        return QueryBundle(
            question=q,
            intent="database_overview",
            tool_calls=["get_overview_metrics()"],
            records={"overview": overview},
            evidence_refs={
                "event_ids": [e["source_event_id"] for e in overview["recent_events"][:10] if e.get("source_event_id")],
                "alert_ids": [],
                "sequence_ids": overview["sequences"][:10],
                "track_refs": [],
                "frame_numbers": [],
            },
        )
