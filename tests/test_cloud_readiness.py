"""Cold-start cloud initialization and frame-less deployment mode tests."""

from __future__ import annotations

from pathlib import Path

from config.settings import PROJECT_ROOT, Settings
from database.db import connection_scope
from services.bootstrap import bootstrap_database
from services.query_engine import QueryEngine
from vision.frame_processor import encode_png_bytes, render_frame_overlay


def test_cold_start_bootstrap_from_imports_without_local_db_or_frames(tmp_path: Path) -> None:
    """Simulate a clean Streamlit Cloud container with no SQLite file and no VisDrone JPGs."""
    cloud_db = tmp_path / "cloud_runtime" / "vigidrone.db"
    empty_frames = tmp_path / "empty_frames"
    empty_frames.mkdir()

    cloud_settings = Settings(
        database_path=cloud_db,
        data_directory=tmp_path / "cloud_runtime",
        detections_directory=tmp_path / "cloud_runtime" / "detections",
        imports_directory=PROJECT_ROOT / "data" / "imports",
        frames_directory=empty_frames,
        demo_directory=tmp_path / "cloud_runtime" / "demo",
        exports_directory=tmp_path / "cloud_runtime" / "exports",
        event_config_path=PROJECT_ROOT / "data" / "imports" / "event_config.json",
        zones_config_path=PROJECT_ROOT / "config" / "zones.json",
        schema_path=PROJECT_ROOT / "database" / "schema.sql",
        visdrone_frames_dir=None,
        visdrone_frames_base_url="",
        use_streamlit_secrets=False,
    )
    cloud_settings.ensure_directories()

    assert not cloud_db.exists()
    bootstrap_database(db_path=cloud_db, settings=cloud_settings)
    assert cloud_db.is_file()

    with connection_scope(db_path=cloud_db, settings=cloud_settings) as conn:
        counts = {
            tbl: int(conn.execute(f"SELECT COUNT(*) FROM {tbl};").fetchone()[0])
            for tbl in ("alerts", "detections", "events", "frames", "import_batches", "observations", "telemetry")
        }
        fk_errors = conn.execute("PRAGMA foreign_key_check;").fetchall()

    assert fk_errors == []
    assert counts["alerts"] == 187
    assert counts["detections"] == 17052
    assert counts["events"] == 183
    assert counts["frames"] == 1332
    assert counts["observations"] == 1516
    assert counts["telemetry"] == 60
    assert counts["import_batches"] >= 3

    # Repeat bootstrap -> strictly idempotent, no duplicates
    bootstrap_database(db_path=cloud_db, settings=cloud_settings)
    qe = QueryEngine(db_path=cloud_db, settings=cloud_settings)
    overview = qe.get_overview_metrics()
    assert overview["total_detections"] == 17052
    assert overview["total_events"] == 183
    assert overview["total_alerts"] == 187

    # Mode B: Original frames unavailable -> geometry fallback renders cleanly
    details = qe.get_frame_details("uav0000009_03358_v", 106)
    rendered = render_frame_overlay(
        "uav0000009_03358_v",
        106,
        details["detections"],
        settings=cloud_settings,
        show_zones=True,
    )
    assert rendered.image_found is False
    assert rendered.detection_count == len(details["detections"]) > 0
    assert encode_png_bytes(rendered.image_rgb).startswith(b"\x89PNG")
