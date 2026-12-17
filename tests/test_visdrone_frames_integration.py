"""Automated verification for original VisDrone2019-VID frame integration."""

from __future__ import annotations

import cv2
import pytest
from streamlit.testing.v1 import AppTest

from config.settings import PROJECT_ROOT, get_settings
from database.db import connection_scope
from services.query_engine import QueryEngine
from vision.frame_processor import (
    find_frame_image,
    list_available_frame_images,
    render_frame_overlay,
)


def _frames_present() -> bool:
    return (PROJECT_ROOT / "data" / "frames" / "uav0000009_03358_v" / "0000001.jpg").is_file()


pytestmark = pytest.mark.skipif(
    not _frames_present(),
    reason="Original VisDrone frames not present under data/frames/",
)


def test_lookup_multiple_sequences_and_zero_padding() -> None:
    settings = get_settings()
    samples = [
        ("uav0000009_03358_v", 1, (1360, 765)),
        ("uav0000073_00600_v", 6, (1920, 1080)),
        ("uav0000306_00230_v", 1, (680, 382)),
        ("uav0000370_00001_v", 1, (2720, 1530)),
    ]
    paths = set()
    for seq_id, frame_num, expected_dims in samples:
        p = find_frame_image(seq_id, frame_num, settings=settings)
        assert p is not None and p.is_file()
        assert p.name == f"{frame_num:07d}.jpg"
        assert p.parent.name == seq_id
        paths.add(p)

        img = cv2.imread(str(p))
        assert img is not None
        h, w = img.shape[:2]
        assert (w, h) == expected_dims

    assert len(paths) == len(samples)


def test_frame_with_detections_and_zero_detection_frame_both_display() -> None:
    settings = get_settings()
    qe = QueryEngine(settings=settings)

    # Frame with detections
    seq_id = "uav0000009_03358_v"
    seq_frames = qe.list_sequence_frames(seq_id)
    assert 101 in seq_frames  # frame 101 has 0 detections in this sequence
    assert 106 in seq_frames

    d106 = qe.get_frame_details(seq_id, 106)
    assert len(d106["detections"]) > 0
    r106 = render_frame_overlay(seq_id, 106, d106["detections"], settings=settings)
    assert r106.image_found is True
    assert r106.relative_image_path == "data/frames/uav0000009_03358_v/0000106.jpg"
    assert (r106.width, r106.height) == (1360, 765)

    # Frame with zero detections
    d101 = qe.get_frame_details(seq_id, 101)
    assert len(d101["detections"]) == 0
    r101 = render_frame_overlay(seq_id, 101, d101["detections"], settings=settings)
    assert r101.image_found is True
    assert r101.detection_count == 0
    assert r101.relative_image_path == "data/frames/uav0000009_03358_v/0000101.jpg"
    assert (r101.width, r101.height) == (1360, 765)


def test_missing_image_handled_gracefully() -> None:
    settings = get_settings()
    assert find_frame_image("uav0000009_03358_v", 999999, settings=settings) is None
    rendered = render_frame_overlay("uav0000009_03358_v", 999999, [], settings=settings)
    assert rendered.image_found is False
    assert rendered.relative_image_path is None


def test_all_database_frames_and_bbox_bounds_across_17_sequences() -> None:
    settings = get_settings()
    with connection_scope(settings=settings) as conn:
        frame_rows = conn.execute(
            "SELECT sequence_id, frame_number FROM frames ORDER BY sequence_id, frame_number;"
        ).fetchall()
        assert len(frame_rows) == 1332

        seq_dims: dict[str, tuple[int, int]] = {}
        resolved_count = 0
        for r in frame_rows:
            seq_id = r["sequence_id"]
            fn = int(r["frame_number"])
            p = find_frame_image(seq_id, fn, settings=settings)
            if p is not None and p.is_file():
                resolved_count += 1
                if seq_id not in seq_dims:
                    img = cv2.imread(str(p))
                    assert img is not None
                    h, w = img.shape[:2]
                    seq_dims[seq_id] = (w, h)

        assert resolved_count == 1332
        assert len(seq_dims) == 17

        # Verify every detection bbox lies within its sequence's actual image bounds (1px tolerance for float rounding)
        det_bounds = conn.execute(
            """
            SELECT sequence_id,
                   MIN(bbox_x1) AS min_x1, MIN(bbox_y1) AS min_y1,
                   MAX(bbox_x2) AS max_x2, MAX(bbox_y2) AS max_y2
            FROM detections
            GROUP BY sequence_id;
            """
        ).fetchall()
        for row in det_bounds:
            w, h = seq_dims[row["sequence_id"]]
            assert row["min_x1"] >= -1.0
            assert row["min_y1"] >= -1.0
            assert row["max_x2"] <= w + 1.0
            assert row["max_y2"] <= h + 1.0

        # Verify disk JPG count matches 1,332 across all 17 sequences
        total_disk = sum(len(list_available_frame_images(s, settings=settings)) for s in seq_dims)
        assert total_disk == 1332


def test_video_analysis_and_frame_explorer_pages_use_original_images() -> None:
    app_file = PROJECT_ROOT / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=30)
    at.run()
    assert not at.exception

    # Page 2: Video Analysis
    at.sidebar.radio[0].set_value("Video Analysis").run()
    assert not at.exception
    # Confirm no missing-image warning and original JPG caption is rendered
    assert len(at.warning) == 0
    # Step to next frame via button
    next_btns = [b for b in at.button if b.key == "va_next"]
    assert next_btns
    next_btns[0].click().run()
    assert not at.exception
    assert len(at.warning) == 0

    # Page 5: Frame Explorer (including zero-detection frame 101)
    at.sidebar.radio[0].set_value("Frame Explorer").run()
    assert not at.exception
    assert len(at.warning) == 0

    jump_inputs = [n for n in at.number_input if n.key == "fe_jump_num"]
    assert jump_inputs
    jump_inputs[0].set_value(101).run()
    assert not at.exception
    assert len(at.warning) == 0
    assert any("Zero detections stored" in i.value for i in at.info)
