"""Query engine, temporal track history, and evidence retrieval tests."""

from __future__ import annotations

import json
from pathlib import Path

from agent.alert_engine import evaluate_all_alerts
from agent.context_manager import get_track_history, rebuild_temporal_context
from config.settings import Settings
from services.query_engine import QueryEngine
from telemetry.telemetry_processor import seed_simulated_telemetry
from vision.importer import import_detections, import_events


def _seed_synthetic_pipeline(initialized_db: Path, settings: Settings, tmp_path: Path) -> None:
    det_path = tmp_path / "dets.jsonl"
    dets = [
        {
            "sequence_id": "uav0000009_03358_v",
            "frame_number": 106,
            "object_class": "car",
            "class_id": 2,
            "confidence": 0.67,
            "track_id": 214,
            "bbox": {"x1": 700, "y1": 400, "x2": 760, "y2": 450},
            "source": "synthetic_fixture",
        },
        {
            "sequence_id": "uav0000009_03358_v",
            "frame_number": 111,
            "object_class": "car",
            "class_id": 2,
            "confidence": 0.78,
            "track_id": 214,
            "bbox": {"x1": 710, "y1": 405, "x2": 770, "y2": 455},
            "source": "synthetic_fixture",
        },
        {
            "sequence_id": "uav0000077_00720_v",
            "frame_number": 1,
            "object_class": "truck",
            "class_id": 7,
            "confidence": 0.88,
            "track_id": 14,
            "bbox": {"x1": 200, "y1": 200, "x2": 320, "y2": 300},
            "source": "synthetic_fixture",
        },
    ]
    det_path.write_text("\n".join(json.dumps(d) for d in dets) + "\n", encoding="utf-8")
    import_detections(det_path, db_path=initialized_db, settings=settings)

    ev_path = tmp_path / "evs.jsonl"
    evs = [
        {
            "event_id": "EVT-00001",
            "event_type": "VEHICLE_OBSERVED_IN_DEMO_ZONE",
            "severity": "medium",
            "status": "candidate",
            "sequence_id": "uav0000009_03358_v",
            "track_id": 214,
            "object_class": "car",
            "first_frame": 106,
            "last_frame": 111,
            "observation_count": 2,
            "evidence_frame_ids": [106, 111],
            "confidence_values": [0.67, 0.78],
            "zone_name": "DEMO_VEHICLE_MONITORING_ZONE",
            "zone_is_simulated": True,
            "evidence_type": "observed_model_detections",
            "explanation": "Vehicle observed in demo zone.",
        },
        {
            "event_id": "EVT-00181",
            "event_type": "POTENTIAL_PERSON_LOITERING",
            "severity": "medium",
            "status": "candidate",
            "sequence_id": "uav0000088_00290_v",
            "track_id": 461,
            "object_class": "person",
            "first_frame": 1,
            "last_frame": 46,
            "observation_count": 10,
            "evidence_frame_ids": [1, 6, 11, 16, 21, 26, 31, 36, 41, 46],
            "confidence_values": [0.45] * 10,
            "zone_name": "DEMO_VEHICLE_MONITORING_ZONE",
            "zone_is_simulated": True,
            "evidence_type": "observed_model_detections",
            "explanation": "Potential loitering heuristic match.",
        },
    ]
    ev_path.write_text("\n".join(json.dumps(e) for e in evs) + "\n", encoding="utf-8")
    import_events(ev_path, db_path=initialized_db, settings=settings)

    rebuild_temporal_context(db_path=initialized_db, settings=settings)
    seed_simulated_telemetry(db_path=initialized_db, settings=settings)
    evaluate_all_alerts(db_path=initialized_db, settings=settings)


def test_query_engine_routes_and_retrieves_evidence(
    initialized_db: Path,
    tmp_settings: Settings,
    tmp_path: Path,
) -> None:
    _seed_synthetic_pipeline(initialized_db, tmp_settings, tmp_path)
    qe = QueryEngine(db_path=initialized_db, settings=tmp_settings)

    # Track history scoped by sequence
    th = get_track_history("uav0000009_03358_v", 214, db_path=initialized_db, settings=tmp_settings)
    assert th is not None
    assert th["observation_count"] == 2
    assert th["first_frame"] == 106
    assert th["last_frame"] == 111

    # Question routing checks
    b_truck = qe.route_question("Show all truck detections.")
    assert b_truck.intent == "class_detections"
    assert b_truck.records["total_detections"] == 1

    b_evt = qe.route_question("Explain EVT-00001.")
    assert b_evt.intent == "explain_event"
    assert b_evt.evidence_refs["event_ids"] == ["EVT-00001"]
    assert b_evt.evidence_refs["frame_numbers"] == [106, 111]

    b_tel = qe.route_question("Explain TEL-DELAY-0001.")
    assert b_tel.intent == "explain_alert"
    assert b_tel.evidence_refs["alert_ids"] == ["TEL-DELAY-0001"]

    b_loiter = qe.route_question("Show potential person loitering events.")
    assert b_loiter.intent == "loitering_events"
    assert b_loiter.records["total"] == 1

    b_track = qe.route_question("Show the history of track 214 in sequence uav0000009_03358_v.")
    assert b_track.intent == "track_history"
    assert b_track.evidence_refs["track_refs"] == ["uav0000009_03358_v:214"]

    b_frame = qe.route_question("Show detections in frame 106 of uav0000009_03358_v.")
    assert b_frame.intent == "frame_detections"
    assert b_frame.records["total_in_frame"] == 1

    b_alerts = qe.route_question("Show open high-severity alerts.")
    assert b_alerts.intent == "query_alerts"
    assert b_alerts.records["total_matching_alerts"] >= 3

    b_unsupported = qe.route_question("What is the driver name and license plate in frame 106?")
    assert b_unsupported.intent == "unsupported_or_not_in_data"
    assert b_unsupported.missing_or_unsupported is not None
