"""Automated tests for AI Video Summary (deterministic fallback, Gemini, grounding, and UI)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from streamlit.testing.v1 import AppTest

from config.settings import PROJECT_ROOT, Settings, get_settings
from services.gemini_service import GeminiService
from services.video_summary import generate_sequence_video_summary
from vision.importer import import_detections, import_events


class _ErrorGemini(GeminiService):
    @property
    def is_configured(self) -> bool:
        return True

    def generate_grounded_video_summary(self, evidence_payload: dict[str, Any]) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        return None, "Gemini unavailable (RuntimeError); using deterministic fallback."


class _HallucinatingGemini(GeminiService):
    @property
    def is_configured(self) -> bool:
        return True

    def generate_grounded_video_summary(self, evidence_payload: dict[str, Any]) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        return (
            {
                "one_sentence_summary": "Unauthorized red car in EVT-99999 showed suspicious intent.",
                "key_object_categories": ["car: 2 detections"],
                "notable_events_summary": ["EVT-99999"],
                "model_detections_note": "Model detections",
                "rule_events_note": "Rule events",
                "simulated_zone_note": "Simulated zone",
            },
            None,
        )


class _GroundedMockGemini(GeminiService):
    @property
    def is_configured(self) -> bool:
        return True

    def generate_grounded_video_summary(self, evidence_payload: dict[str, Any]) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        seq_id = evidence_payload["sequence_id"]
        return (
            {
                "one_sentence_summary": (
                    f"Sequence {seq_id} contains {evidence_payload['total_detections']} model detections "
                    f"across {evidence_payload['sampled_frames_count']} sampled frames and {evidence_payload['total_events']} demo-zone events."
                ),
                "key_object_categories": [
                    f"{c['object_class']}: {c['count']} detections ({c['unique_tracks']} tracks)"
                    for c in evidence_payload["class_counts"]
                ],
                "notable_events_summary": [
                    f"{e['event_id']} ({e['event_type']}) on track #{e['track_id']}"
                    for e in evidence_payload["notable_events"]
                ],
                "model_detections_note": "YOLO11n + ByteTrack B2 predictions with sequence-local track IDs.",
                "rule_events_note": "Deterministic rule-based events; no unauthorized status or suspicious intent inferred.",
                "simulated_zone_note": "Events apply to simulated DEMO_VEHICLE_MONITORING_ZONE in image coordinates.",
            },
            None,
        )


def _seed_seq(initialized_db: Path, settings: Settings, tmp_path: Path) -> str:
    seq_id = "uav_summary_test_v"
    det_path = tmp_path / "dets.jsonl"
    dets = [
        {
            "sequence_id": seq_id,
            "frame_number": 1,
            "object_class": "car",
            "class_id": 2,
            "confidence": 0.82,
            "track_id": 11,
            "bbox": {"x1": 100, "y1": 100, "x2": 180, "y2": 160},
            "source": "synthetic_fixture",
        },
        {
            "sequence_id": seq_id,
            "frame_number": 6,
            "object_class": "truck",
            "class_id": 7,
            "confidence": 0.74,
            "track_id": 12,
            "bbox": {"x1": 220, "y1": 150, "x2": 340, "y2": 240},
            "source": "synthetic_fixture",
        },
    ]
    det_path.write_text("\n".join(json.dumps(d) for d in dets) + "\n", encoding="utf-8")
    import_detections(det_path, db_path=initialized_db, settings=settings)

    ev_path = tmp_path / "evs.jsonl"
    ev = {
        "event_id": "EVT-70001",
        "event_type": "VEHICLE_OBSERVED_IN_DEMO_ZONE",
        "severity": "medium",
        "status": "candidate",
        "sequence_id": seq_id,
        "track_id": 11,
        "object_class": "car",
        "first_frame": 1,
        "last_frame": 6,
        "observation_count": 2,
        "evidence_frame_ids": [1, 6],
        "confidence_values": [0.82, 0.74],
        "zone_name": "DEMO_VEHICLE_MONITORING_ZONE",
        "zone_is_simulated": True,
        "evidence_type": "observed_model_detections",
        "explanation": "Vehicle observed in demo zone.",
    }
    ev_path.write_text(json.dumps(ev) + "\n", encoding="utf-8")
    import_events(ev_path, db_path=initialized_db, settings=settings)
    return seq_id


def test_video_summary_with_records_and_missing_api_key(
    initialized_db: Path,
    tmp_settings: Settings,
    tmp_path: Path,
) -> None:
    seq_id = _seed_seq(initialized_db, tmp_settings, tmp_path)
    no_key_settings = tmp_settings.model_copy(update={"gemini_api_key": ""})

    res = generate_sequence_video_summary(
        seq_id,
        use_gemini=True,
        db_path=initialized_db,
        settings=no_key_settings,
    )
    assert res.has_data is True
    assert res.used_gemini is False
    assert "GEMINI_API_KEY" in (res.fallback_reason or "")
    assert seq_id in res.one_sentence_summary
    assert res.relevant_event_ids == ["EVT-70001"]
    assert res.relevant_frame_numbers == [1, 6]
    assert any("car: 1 detections" in c for c in res.key_object_categories)
    assert any("EVT-70001" in e for e in res.notable_events_summary)
    assert "YOLO11n" in res.model_detections_note
    assert "simulated" in res.simulated_zone_note.lower()


def test_video_summary_empty_sequence(initialized_db: Path, tmp_settings: Settings) -> None:
    res = generate_sequence_video_summary(
        "uav_nonexistent_999",
        use_gemini=True,
        db_path=initialized_db,
        settings=tmp_settings,
    )
    assert res.has_data is False
    assert res.used_gemini is False
    assert res.key_object_categories == []
    assert res.relevant_event_ids == []
    assert "No sampled frames" in res.one_sentence_summary


def test_video_summary_handles_gemini_failure_and_blocks_unsupported_claims(
    initialized_db: Path,
    tmp_settings: Settings,
    tmp_path: Path,
) -> None:
    seq_id = _seed_seq(initialized_db, tmp_settings, tmp_path)
    secret_settings = tmp_settings.model_copy(update={"gemini_api_key": "SECRET_TEST_KEY_DO_NOT_LEAK"})

    # API failure -> deterministic fallback, no leaked key
    res_err = generate_sequence_video_summary(
        seq_id,
        use_gemini=True,
        db_path=initialized_db,
        settings=secret_settings,
        gemini_service=_ErrorGemini(settings=secret_settings),
    )
    assert res_err.used_gemini is False
    assert "SECRET_TEST_KEY_DO_NOT_LEAK" not in (res_err.fallback_reason or "")
    assert "SECRET_TEST_KEY_DO_NOT_LEAK" not in res_err.one_sentence_summary
    assert res_err.relevant_event_ids == ["EVT-70001"]

    # Hallucinated EVT-99999 / unauthorized / suspicious intent -> rejected & deterministic fallback used
    res_halluc = generate_sequence_video_summary(
        seq_id,
        use_gemini=True,
        db_path=initialized_db,
        settings=secret_settings,
        gemini_service=_HallucinatingGemini(settings=secret_settings),
    )
    assert res_halluc.used_gemini is False
    assert "grounding check" in (res_halluc.fallback_reason or "").lower()
    assert "EVT-99999" not in res_halluc.one_sentence_summary
    assert "suspicious intent" not in res_halluc.one_sentence_summary.lower()

    # Valid grounded Gemini response -> accepted
    res_ok = generate_sequence_video_summary(
        seq_id,
        use_gemini=True,
        db_path=initialized_db,
        settings=secret_settings,
        gemini_service=_GroundedMockGemini(settings=secret_settings),
    )
    assert res_ok.used_gemini is True
    assert res_ok.fallback_reason is None
    assert seq_id in res_ok.one_sentence_summary
    assert res_ok.relevant_event_ids == ["EVT-70001"]


def test_video_summary_ui_interaction_and_sequence_regeneration() -> None:
    app_file = PROJECT_ROOT / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=30)
    at.run()
    at.sidebar.radio[0].set_value("Video Analysis").run()
    assert not at.exception

    # Generate Summary button present and clickable
    gen_btns = [b for b in at.button if b.key == "va_gen_summary"]
    assert gen_btns
    gen_btns[0].click().run()
    assert not at.exception
    assert at.session_state["va_summary_seq"] == "uav0000009_03358_v"

    # Switch sequence -> summary regenerates automatically for the newly selected sequence
    seq_boxes = [s for s in at.selectbox if s.key == "va_sequence"]
    assert seq_boxes
    seq_boxes[0].set_value("uav0000073_00600_v").run()
    assert not at.exception
    assert at.session_state["va_summary_seq"] == "uav0000073_00600_v"
    assert at.session_state["va_summary_result"].sequence_id == "uav0000073_00600_v"
