"""Deterministic security and telemetry alert engine for VigiDrone AI."""

from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from config.settings import Settings, get_settings
from database.db import connection_scope, initialize_database
from models.schemas import AlertRecord, ZoneConfig
from telemetry.telemetry_processor import analyze_telemetry_anomalies

LOGGER = logging.getLogger("vigidrone.agent.alert_engine")

_VISUAL_RULE_MAP: dict[str, tuple[str, str]] = {
    "VEHICLE_ENTERED_DEMO_ZONE": ("RULE_DEMO_ZONE_VEHICLE_ENTRY", "high"),
    "VEHICLE_OBSERVED_IN_DEMO_ZONE": ("RULE_DEMO_ZONE_VEHICLE_OBSERVED", "medium"),
    "PERSON_ENTERED_DEMO_ZONE": ("RULE_RESTRICTED_ZONE_ENTRY", "medium"),
    "POTENTIAL_PERSON_LOITERING": ("RULE_POTENTIAL_PERSON_LOITERING", "medium"),
}


def point_in_polygon(x: float, y: float, polygon: list[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon check."""
    inside = False
    n = len(polygon)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) if (yj - yi) != 0 else 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def evaluate_zone_entry(
    bbox: dict[str, float],
    zone: ZoneConfig,
) -> bool:
    """Check whether the bounding-box bottom-center / centroid falls inside a pixel zone."""
    cx = (float(bbox["x1"]) + float(bbox["x2"])) / 2.0
    cy = (float(bbox["y1"]) + float(bbox["y2"])) / 2.0
    poly = [(pt.x, pt.y) for pt in zone.polygon]
    return point_in_polygon(cx, cy, poly)


def evaluate_person_loitering(
    track_detections: Iterable[dict[str, Any]],
    *,
    min_observations: int = 10,
    min_frame_span: int = 45,
    max_displacement_px: float = 35.0,
) -> bool:
    """Deterministic loitering heuristic: persistence across frames with bounded displacement."""
    rows = sorted(track_detections, key=lambda d: int(d["frame_number"]))
    if len(rows) < min_observations:
        return False
    if not all(str(r.get("object_class", "")).lower() == "person" for r in rows):
        return False
    frame_span = int(rows[-1]["frame_number"]) - int(rows[0]["frame_number"])
    if frame_span < min_frame_span:
        return False

    centers = [
        (
            (float(r["bbox_x1"]) + float(r["bbox_x2"])) / 2.0,
            (float(r["bbox_y1"]) + float(r["bbox_y2"])) / 2.0,
        )
        for r in rows
    ]
    c0x, c0y = centers[0]
    max_dist = max(math.hypot(cx - c0x, cy - c0y) for cx, cy in centers)
    return max_dist <= max_displacement_px


def _build_visual_alert_explanation(ev: dict[str, Any]) -> str:
    event_id = ev.get("source_event_id") or f"EVT-DB-{ev['id']}"
    event_type = ev["event_type"]
    obj_class = ev.get("object_class") or "object"
    track_id = ev.get("track_id")
    seq = ev.get("sequence_id") or "unknown_sequence"
    first_frame = ev.get("first_frame")
    last_frame = ev.get("last_frame")
    obs_count = ev.get("observation_count")
    zone_name = ev.get("zone_name") or ev.get("zone_id") or "DEMO_ZONE"
    is_sim_zone = bool(ev.get("zone_is_simulated", 1))

    zone_label = f"{zone_name} (simulated demo zone)" if is_sim_zone else zone_name
    base = (
        f"Event {event_id} ({event_type}): model tracked {obj_class} track #{track_id} "
        f"in sequence {seq} across frames {first_frame}–{last_frame} "
        f"({obs_count} observations) inside {zone_label}."
    )
    if event_type in ("VEHICLE_ENTERED_DEMO_ZONE", "VEHICLE_OBSERVED_IN_DEMO_ZONE"):
        base += " Note: Vehicle is observed in a simulated demo zone; authorization status is not established without external authorization data."
    elif event_type == "POTENTIAL_PERSON_LOITERING":
        base += " Note: Flagged solely by deterministic temporal persistence rules; suspicious intent is not inferred from presence alone."
    elif event_type == "PERSON_ENTERED_DEMO_ZONE":
        base += " Note: Entry into configured simulated demo zone; requires operator context verification."
    return base


def evaluate_all_alerts(
    *,
    db_path: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> dict[str, int]:
    """Run deterministic alert rules across imported events and simulated telemetry."""
    resolved_settings = settings or get_settings()
    initialize_database(db_path=db_path, settings=resolved_settings)

    created_visual = 0
    created_telemetry = 0
    skipped_existing = 0

    with connection_scope(db_path=db_path, settings=resolved_settings) as connection:
        existing_alert_ids = {
            row["alert_id"]
            for row in connection.execute("SELECT alert_id FROM alerts;").fetchall()
        }

        # 1. Visual event rules
        event_rows = connection.execute(
            """
            SELECT id, source_event_id, event_type, severity, sequence_id, track_id,
                   object_class, first_frame, last_frame, observation_count,
                   related_frame_ids_json, related_detection_ids_json,
                   zone_name, zone_id, zone_is_simulated, data_source_classification,
                   created_at
            FROM events
            ORDER BY id ASC;
            """
        ).fetchall()

        for er in event_rows:
            ev = dict(er)
            src_ev_id = ev.get("source_event_id") or f"EVT-DB-{ev['id']}"
            alert_id = f"ALT-{src_ev_id}"
            if alert_id in existing_alert_ids:
                skipped_existing += 1
                continue

            rule_id, default_sev = _VISUAL_RULE_MAP.get(
                ev["event_type"], ("RULE_VISUAL_EVENT", "medium")
            )
            severity = str(ev.get("severity") or default_sev).lower()
            if severity not in {"info", "low", "medium", "high", "critical"}:
                severity = default_sev

            explanation = _build_visual_alert_explanation(ev)
            ts = ev.get("created_at") or datetime.now(timezone.utc).isoformat()
            supporting_frames = ev.get("related_frame_ids_json") or "[]"
            supporting_dets = ev.get("related_detection_ids_json") or "[]"

            connection.execute(
                """
                INSERT INTO alerts (
                    alert_id, event_id, event_type, severity, status, sequence_id,
                    timestamp, explanation, supporting_frame_ids_json, related_track_id,
                    supporting_detection_ids_json, related_telemetry_ids_json,
                    rule_id, data_source_classification
                ) VALUES (?, ?, ?, ?, 'open', ?, ?, ?, ?, ?, ?, '[]', ?, ?);
                """,
                (
                    alert_id,
                    int(ev["id"]),
                    ev["event_type"],
                    severity,
                    ev.get("sequence_id"),
                    ts,
                    explanation,
                    supporting_frames,
                    ev.get("track_id"),
                    supporting_dets,
                    rule_id,
                    ev.get("data_source_classification") or "observed_model_detections_plus_simulated_demo_zone",
                ),
            )
            existing_alert_ids.add(alert_id)
            created_visual += 1

        # 2. Simulated telemetry rules (4 deterministic simulated telemetry alerts)
        tel_rows = [
            dict(r)
            for r in connection.execute(
                "SELECT * FROM telemetry ORDER BY timestamp ASC, id ASC;"
            ).fetchall()
        ]
        if tel_rows:
            anomalies = analyze_telemetry_anomalies(
                tel_rows,
                low_battery_percent=resolved_settings.low_battery_percent,
                low_altitude_m=resolved_settings.low_altitude_m,
                timeout_seconds=resolved_settings.telemetry_timeout_seconds,
            )

            telemetry_alert_specs = [
                (
                    "TEL-LOWBAT-0001",
                    "LOW_BATTERY",
                    "high",
                    "RULE_LOW_BATTERY",
                    anomalies["low_battery"],
                    lambda hits: (
                        f"[SIMULATED TELEMETRY] Battery dropped below {resolved_settings.low_battery_percent:.1f}% "
                        f"(minimum observed: {min(float(h['battery_percent']) for h in hits):.1f}% across "
                        f"{len(hits)} simulated samples in scenario '{hits[0].get('scenario') or 'simulated'}')."
                    ),
                ),
                (
                    "TEL-LOWALT-0001",
                    "LOW_ALTITUDE",
                    "high",
                    "RULE_LOW_ALTITUDE",
                    anomalies["low_altitude"],
                    lambda hits: (
                        f"[SIMULATED TELEMETRY] Altitude fell below {resolved_settings.low_altitude_m:.1f}m "
                        f"(minimum observed: {min(float(h['altitude_m']) for h in hits):.2f}m across "
                        f"{len(hits)} simulated samples in scenario '{hits[0].get('scenario') or 'simulated'}')."
                    ),
                ),
                (
                    "TEL-GAP-0001",
                    "TELEMETRY_INTERRUPTION",
                    "high",
                    "RULE_TELEMETRY_INTERRUPTION",
                    anomalies["telemetry_interruption"],
                    lambda hits: (
                        f"[SIMULATED TELEMETRY] Telemetry link interruption of {hits[0]['gap_seconds']}s "
                        f"detected between {hits[0]['previous_timestamp']} and {hits[0]['timestamp']} "
                        f"(threshold: {resolved_settings.telemetry_timeout_seconds:.1f}s)."
                    ),
                ),
                (
                    "TEL-DELAY-0001",
                    "DELAYED_TELEMETRY",
                    "medium",
                    "RULE_DELAYED_TELEMETRY",
                    anomalies["delayed_telemetry"],
                    lambda hits: (
                        f"[SIMULATED TELEMETRY] Telemetry packet delivery delayed up to "
                        f"{max(float(h.get('latency_seconds') or 0.0) for h in hits):.2f}s across "
                        f"{len(hits)} simulated samples (threshold: {resolved_settings.telemetry_timeout_seconds:.1f}s)."
                    ),
                ),
            ]

            for alert_id, ev_type, sev, rule_id, hits, explain_fn in telemetry_alert_specs:
                if not hits:
                    continue
                if alert_id in existing_alert_ids:
                    skipped_existing += 1
                    continue
                tel_ids = [int(h["id"]) for h in hits]
                ts = str(hits[0]["timestamp"])
                explanation = explain_fn(hits)
                connection.execute(
                    """
                    INSERT INTO alerts (
                        alert_id, event_id, event_type, severity, status, sequence_id,
                        timestamp, explanation, supporting_frame_ids_json, related_track_id,
                        supporting_detection_ids_json, related_telemetry_ids_json,
                        rule_id, data_source_classification
                    ) VALUES (?, NULL, ?, ?, 'open', NULL, ?, ?, '[]', NULL, '[]', ?, ?, 'simulated_telemetry');
                    """,
                    (
                        alert_id,
                        ev_type,
                        sev,
                        ts,
                        explanation,
                        json.dumps(tel_ids),
                        rule_id,
                    ),
                )
                existing_alert_ids.add(alert_id)
                created_telemetry += 1

    LOGGER.info(
        "Evaluated alerts: visual_created=%s telemetry_created=%s skipped_existing=%s",
        created_visual,
        created_telemetry,
        skipped_existing,
    )
    return {
        "visual_alerts_created": created_visual,
        "telemetry_alerts_created": created_telemetry,
        "skipped_existing": skipped_existing,
    }


def update_alert_status(
    alert_id: str,
    status: str,
    *,
    notes: Optional[str] = None,
    db_path: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> bool:
    """Update alert workflow status ('open', 'acknowledged', 'resolved') in SQLite."""
    normalized = status.strip().lower()
    if normalized not in {"open", "acknowledged", "resolved"}:
        raise ValueError(f"Unsupported alert status: {status}")

    now_iso = datetime.now(timezone.utc).isoformat()
    resolved_settings = settings or get_settings()
    with connection_scope(db_path=db_path, settings=resolved_settings) as connection:
        row = connection.execute(
            "SELECT id, event_id FROM alerts WHERE alert_id = ?;",
            (alert_id,),
        ).fetchone()
        if row is None:
            return False

        ack_ts = now_iso if normalized == "acknowledged" else None
        res_ts = now_iso if normalized == "resolved" else None
        if normalized == "open":
            connection.execute(
                """
                UPDATE alerts
                SET status = 'open', acknowledged_at = NULL, resolved_at = NULL,
                    notes = COALESCE(?, notes), updated_at = ?
                WHERE alert_id = ?;
                """,
                (notes, now_iso, alert_id),
            )
        elif normalized == "acknowledged":
            connection.execute(
                """
                UPDATE alerts
                SET status = 'acknowledged', acknowledged_at = COALESCE(acknowledged_at, ?),
                    notes = COALESCE(?, notes), updated_at = ?
                WHERE alert_id = ?;
                """,
                (ack_ts, notes, now_iso, alert_id),
            )
        else:
            connection.execute(
                """
                UPDATE alerts
                SET status = 'resolved',
                    acknowledged_at = COALESCE(acknowledged_at, ?),
                    resolved_at = ?,
                    notes = COALESCE(?, notes),
                    updated_at = ?
                WHERE alert_id = ?;
                """,
                (now_iso, res_ts, notes, now_iso, alert_id),
            )

        if row["event_id"] is not None:
            connection.execute(
                "UPDATE events SET status = ?, updated_at = ? WHERE id = ?;",
                (normalized, now_iso, int(row["event_id"])),
            )
    return True
