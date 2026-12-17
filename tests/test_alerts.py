"""Deterministic alert engine and simulated telemetry tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent.alert_engine import (
    evaluate_all_alerts,
    evaluate_person_loitering,
    evaluate_zone_entry,
    update_alert_status,
)
from config.settings import Settings
from database.db import connection_scope
from models.schemas import TelemetryRecord, ZoneConfig, ZonePoint, ZoneRules
from telemetry.telemetry_processor import seed_simulated_telemetry, store_telemetry_records


def test_pixel_zone_entry_and_loitering_rules() -> None:
    zone = ZoneConfig(
        zone_id="z_test",
        name="Test Zone",
        zone_type="restricted",
        polygon=[
            ZonePoint(x=100, y=100),
            ZonePoint(x=300, y=100),
            ZonePoint(x=300, y=300),
            ZonePoint(x=100, y=300),
        ],
        rules=ZoneRules(restricted_zone_entry=True, loitering=True),
    )
    assert evaluate_zone_entry({"x1": 150, "y1": 150, "x2": 200, "y2": 200}, zone) is True
    assert evaluate_zone_entry({"x1": 10, "y1": 10, "x2": 50, "y2": 50}, zone) is False

    loiter_dets = [
        {
            "frame_number": 1 + i * 5,
            "object_class": "person",
            "bbox_x1": 150.0,
            "bbox_y1": 150.0,
            "bbox_x2": 180.0,
            "bbox_y2": 210.0,
        }
        for i in range(11)
    ]
    assert evaluate_person_loitering(loiter_dets) is True

    # Moving person across > 35px does not trigger loitering
    moving_dets = [
        {
            "frame_number": 1 + i * 5,
            "object_class": "person",
            "bbox_x1": 100.0 + i * 20.0,
            "bbox_y1": 150.0,
            "bbox_x2": 130.0 + i * 20.0,
            "bbox_y2": 210.0,
        }
        for i in range(11)
    ]
    assert evaluate_person_loitering(moving_dets) is False


def test_simulated_telemetry_generates_four_deterministic_alerts_and_no_duplicates(
    initialized_db: Path,
    tmp_settings: Settings,
) -> None:
    seed_summary = seed_simulated_telemetry(db_path=initialized_db, settings=tmp_settings)
    assert seed_summary.records_imported == 60

    r1 = evaluate_all_alerts(db_path=initialized_db, settings=tmp_settings)
    assert r1["telemetry_alerts_created"] == 4

    # Re-running does not duplicate alerts
    r2 = evaluate_all_alerts(db_path=initialized_db, settings=tmp_settings)
    assert r2["telemetry_alerts_created"] == 0
    assert r2["skipped_existing"] == 4

    with connection_scope(db_path=initialized_db, settings=tmp_settings) as conn:
        ids = {r["alert_id"] for r in conn.execute("SELECT alert_id, source FROM alerts LEFT JOIN telemetry ON 1=0").fetchall()}
    assert ids == {"TEL-LOWBAT-0001", "TEL-LOWALT-0001", "TEL-GAP-0001", "TEL-DELAY-0001"}


def test_alert_acknowledge_and_resolve_lifecycle(initialized_db: Path, tmp_settings: Settings) -> None:
    base = datetime(2026, 2, 1, 12, 0, 0, tzinfo=timezone.utc)
    records = [
        TelemetryRecord(
            timestamp=base + timedelta(seconds=i),
            altitude_m=40.0,
            battery_percent=15.0,
            drone_status="low_battery_warning",
            scenario="low_battery",
            source="simulated",
        )
        for i in range(2)
    ]
    store_telemetry_records(records, db_path=initialized_db, settings=tmp_settings)
    evaluate_all_alerts(db_path=initialized_db, settings=tmp_settings)

    assert update_alert_status("TEL-LOWBAT-0001", "acknowledged", notes="Operator monitoring", db_path=initialized_db, settings=tmp_settings)
    assert update_alert_status("TEL-LOWBAT-0001", "resolved", notes="RTH initiated", db_path=initialized_db, settings=tmp_settings)

    with connection_scope(db_path=initialized_db, settings=tmp_settings) as conn:
        row = conn.execute("SELECT status, notes FROM alerts WHERE alert_id = 'TEL-LOWBAT-0001';").fetchone()
    assert row["status"] == "resolved"
    assert row["notes"] == "RTH initiated"
