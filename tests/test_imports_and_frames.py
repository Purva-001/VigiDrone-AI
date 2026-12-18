
"""Tests for JSONL/CSV detection imports, JSON/JSONL event imports,
missing files, and frame overlays.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import pytest

from config.settings import Settings
from database.db import connection_scope
from vision.frame_processor import (
    encode_png_bytes,
    find_frame_image,
    render_frame_overlay,
)
from vision.importer import (
    import_all_defaults,
    import_detections,
    import_events,
)


def _write_sample_detections(
    tmp_path: Path,
) -> tuple[Path, Path]:
    jsonl_path = tmp_path / "sample_detections.jsonl"
    csv_path = tmp_path / "sample_detections.csv"

    records = [
        {
            "sequence_id": "uav_test_001",
            "frame_number": 1,
            "timestamp_relative_seconds": None,
            "object_class": "car",
            "class_id": 2,
            "confidence": 0.85,
            "track_id": 10,
            "bbox": {
                "x1": 100.0,
                "y1": 120.0,
                "x2": 220.0,
                "y2": 200.0,
            },
            "source": "synthetic_fixture",
        },
        {
            "sequence_id": "uav_test_001",
            "frame_number": 6,
            "timestamp_relative_seconds": None,
            "object_class": "truck",
            "class_id": 7,
            "confidence": 0.72,
            "track_id": None,
            "bbox": {
                "x1": 300.0,
                "y1": 200.0,
                "x2": 450.0,
                "y2": 320.0,
            },
            "source": "synthetic_fixture",
        },
    ]

    jsonl_lines = [json.dumps(record) for record in records]

    jsonl_lines.append("{bad_json")
    jsonl_lines.append(
        json.dumps(
            {
                "sequence_id": "uav_test_001",
                "frame_number": 11,
                "object_class": "car",
                "class_id": 2,
                "confidence": 0.5,
                "bbox": {
                    "x1": 500.0,
                    "y1": 100.0,
                    "x2": 100.0,
                    "y2": 200.0,
                },
                "source": "synthetic_fixture",
            }
        )
    )

    jsonl_path.write_text(
        "\n".join(jsonl_lines) + "\n",
        encoding="utf-8",
    )

    csv_lines = [
        "sequence_id,frame_number,timestamp_relative_seconds,"
        "object_class,class_id,confidence,track_id,"
        "x1,y1,x2,y2,source",
        "uav_test_001,1,,car,2,0.85,10,100.0,120.0,220.0,200.0,synthetic_fixture",
        "uav_test_001,16,,person,0,0.66,22,50.0,60.0,80.0,140.0,synthetic_fixture",
    ]

    csv_path.write_text(
        "\n".join(csv_lines) + "\n",
        encoding="utf-8",
    )

    return jsonl_path, csv_path


def test_detection_jsonl_and_csv_import_and_dedup(
    initialized_db: Path,
    tmp_settings: Settings,
    tmp_path: Path,
) -> None:
    jsonl_path, csv_path = _write_sample_detections(tmp_path)

    s1 = import_detections(
        jsonl_path,
        db_path=initialized_db,
        settings=tmp_settings,
    )

    assert s1.records_read == 4
    assert s1.records_imported == 2
    assert s1.records_rejected == 2
    assert s1.records_skipped_duplicate == 0

    s2 = import_detections(
        jsonl_path,
        db_path=initialized_db,
        settings=tmp_settings,
    )

    assert s2.records_imported == 0
    assert s2.records_skipped_duplicate == 2

    s3 = import_detections(
        csv_path,
        db_path=initialized_db,
        settings=tmp_settings,
    )

    assert s3.records_read == 2
    assert s3.records_imported == 1
    assert s3.records_skipped_duplicate == 1
    assert s3.records_rejected == 0


def test_event_json_and_jsonl_import_and_dedup(
    initialized_db: Path,
    tmp_settings: Settings,
    tmp_path: Path,
) -> None:
    ev1 = {
        "event_id": "EVT-SYN-001",
        "event_type": "VEHICLE_OBSERVED_IN_DEMO_ZONE",
        "severity": "medium",
        "status": "candidate",
        "sequence_id": "uav_test_001",
        "track_id": 10,
        "object_class": "car",
        "first_frame": 1,
        "last_frame": 6,
        "observation_count": 2,
        "evidence_frame_ids": [1, 6],
        "confidence_values": [0.85, 0.81],
        "zone_name": "DEMO_VEHICLE_MONITORING_ZONE",
        "zone_is_simulated": True,
        "evidence_type": "observed_model_detections",
        "explanation": "Synthetic event test.",
    }

    ev_jsonl = tmp_path / "events.jsonl"
    ev_jsonl.write_text(
        json.dumps(ev1) + "\n{bad\n",
        encoding="utf-8",
    )

    s1 = import_events(
        ev_jsonl,
        db_path=initialized_db,
        settings=tmp_settings,
    )

    assert s1.records_read == 2
    assert s1.records_imported == 1
    assert s1.records_rejected == 1

    ev2 = dict(
        ev1,
        event_id="EVT-SYN-002",
        track_id=22,
        object_class="person",
    )

    ev_json = tmp_path / "events.json"
    ev_json.write_text(
        json.dumps([ev1, ev2]),
        encoding="utf-8",
    )

    s2 = import_events(
        ev_json,
        db_path=initialized_db,
        settings=tmp_settings,
    )

    assert s2.records_imported == 1
    assert s2.records_skipped_duplicate == 1


def test_missing_import_files_reported_cleanly(
    initialized_db: Path,
    tmp_settings: Settings,
    tmp_path: Path,
) -> None:
    empty_imports = tmp_path / "missing_imports"
    empty_imports.mkdir()

    settings = tmp_settings.model_copy(
        update={"imports_directory": empty_imports}
    )

    report = import_all_defaults(
        db_path=initialized_db,
        settings=settings,
    )

    assert len(report["missing_files"]) == 3

    with pytest.raises(FileNotFoundError):
        import_detections(
            empty_imports / "does_not_exist.jsonl",
            db_path=initialized_db,
            settings=settings,
        )


def test_foreign_key_integrity_enforced(
    initialized_db: Path,
    tmp_settings: Settings,
) -> None:
    with connection_scope(
        db_path=initialized_db,
        settings=tmp_settings,
    ) as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO detections (
                    frame_id,
                    frame_number,
                    object_class,
                    class_id,
                    confidence,
                    bbox_x1,
                    bbox_y1,
                    bbox_x2,
                    bbox_y2,
                    source,
                    import_hash
                )
                VALUES (
                    999999, 1, 'car', 2, 0.9,
                    0, 0, 10, 10,
                    'synthetic', 'bad_fk_hash'
                );
                """
            )


def test_frame_overlay_on_disk_and_missing_image(
    tmp_settings: Settings,
    tmp_path: Path,
) -> None:
    dets = [
        {
            "object_class": "car",
            "confidence": 0.91,
            "track_id": 7,
            "bbox_x1": 100.0,
            "bbox_y1": 120.0,
            "bbox_x2": 260.0,
            "bbox_y2": 240.0,
        }
    ]

    missing_render = render_frame_overlay(
        "uav_test_001",
        1,
        dets,
        settings=tmp_settings,
    )

    assert missing_render.image_found is False
    assert missing_render.detection_count == 1
    assert encode_png_bytes(
        missing_render.image_rgb
    ).startswith(b"\x89PNG")

    ext_dir = tmp_path / "visdrone_frames"
    seq_dir = ext_dir / "uav_test_001"
    seq_dir.mkdir(parents=True)

    img_path = seq_dir / "0000001.jpg"

    synthetic_img = np.full(
        (720, 1280, 3),
        180,
        dtype=np.uint8,
    )

    cv2.imwrite(str(img_path), synthetic_img)

    cfg = tmp_settings.model_copy(
        update={"visdrone_frames_dir": ext_dir}
    )

    found = find_frame_image(
        "uav_test_001",
        1,
        settings=cfg,
    )

    assert found == img_path

    real_render = render_frame_overlay(
        "uav_test_001",
        1,
        dets,
        settings=cfg,
    )

    assert real_render.image_found is True
    assert real_render.width == 1280
    assert real_render.height == 720


def test_remote_frame_fetch_and_failure_fallback(
    tmp_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import urllib.request

    from vision import frame_processor as fp

    synthetic_img = np.full(
        (360, 640, 3),
        140,
        dtype=np.uint8,
    )

    ok, buf = cv2.imencode(".jpg", synthetic_img)
    assert ok

    jpg_bytes = buf.tobytes()

    class _FakeResp:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def read(self) -> bytes:
            return self._payload

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

    requested_urls: list[str] = []

    def _fake_urlopen(
        request,
        timeout: float = 4.0,
    ):
        url = (
            request.full_url
            if isinstance(request, urllib.request.Request)
            else str(request)
        )

        requested_urls.append(url)
        return _FakeResp(jpg_bytes)

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        _fake_urlopen,
    )

    remote_cfg = tmp_settings.model_copy(
        update={
            "visdrone_frames_base_url": (
                "https://cdn.example.invalid/visdrone/frames"
            ),
            "hf_token": "",
        }
    )

    rendered = fp.render_frame_overlay(
        "uav_remote_001",
        6,
        [],
        settings=remote_cfg,
    )

    assert rendered.image_found is True
    assert (rendered.width, rendered.height) == (640, 360)

    expected_url = (
        "https://cdn.example.invalid/visdrone/frames/"
        "uav_remote_001/0000006.jpg"
    )

    assert requested_urls == [expected_url]

    requested_urls.clear()

    cached = fp.render_frame_overlay(
        "uav_remote_001",
        6,
        [],
        settings=remote_cfg,
    )

    assert cached.image_found is True
    assert requested_urls == []

    def _failing_urlopen(
        request,
        timeout: float = 4.0,
    ):
        raise OSError("network unreachable")

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        _failing_urlopen,
    )

    fallback = fp.render_frame_overlay(
        "uav_remote_001",
        99,
        [],
        settings=remote_cfg,
    )

    assert fallback.image_found is False
    assert fallback.detection_count == 0
