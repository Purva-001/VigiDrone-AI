"""Stage 1 database initialization tests for VigiDrone AI."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from config.settings import PROJECT_ROOT
from database.db import connection_scope, initialize_database, table_names
from models.schemas import BoundingBox, DetectionRecord, TelemetryRecord, ZonesFile

EXPECTED_TABLES = {"frames", "detections", "observations", "telemetry", "events", "alerts"}


def test_initialize_database_creates_required_tables(initialized_db: Path) -> None:
    with connection_scope(db_path=initialized_db) as connection:
        names = set(table_names(connection))
    assert EXPECTED_TABLES.issubset(names)


def test_initialize_database_is_idempotent(tmp_settings) -> None:
    first = initialize_database(settings=tmp_settings)
    second = initialize_database(settings=tmp_settings)
    assert first == second
    with connection_scope(db_path=second, settings=tmp_settings) as connection:
        assert set(table_names(connection)) >= EXPECTED_TABLES


def test_detection_schema_accepts_missing_track_id() -> None:
    record = DetectionRecord(
        frame_number=0,
        timestamp_relative_seconds=0.0,
        timestamp_type="relative",
        object_class="person",
        class_id=0,
        confidence=0.81,
        track_id=None,
        bbox=BoundingBox(x1=10, y1=20, x2=40, y2=80),
        source="synthetic_fixture",
    )
    assert record.track_id is None
    assert record.source == "synthetic_fixture"


def test_detection_schema_rejects_invalid_bbox() -> None:
    with pytest.raises(ValidationError):
        BoundingBox(x1=50, y1=10, x2=20, y2=80)


def test_telemetry_schema_requires_source() -> None:
    record = TelemetryRecord(
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        latitude=0.0,
        longitude=0.0,
        altitude_m=40.0,
        speed_mps=5.0,
        battery_percent=90.0,
        drone_status="nominal",
        source="simulated",
    )
    assert record.source == "simulated"


def test_zones_file_declares_image_pixel_coordinates() -> None:
    path = PROJECT_ROOT / "config" / "zones.json"
    zones = ZonesFile.model_validate_json(path.read_text(encoding="utf-8"))
    assert zones.coordinate_system == "image_pixel"
    assert zones.zones
    assert all(zone.coordinate_system == "image_pixel" for zone in zones.zones)
