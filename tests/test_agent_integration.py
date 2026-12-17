"""Read-only integration tests against the populated VigiDrone DB, plus Alert Centre UI checks."""

from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from agent.analyst import VigiDroneAnalyst
from config.settings import PROJECT_ROOT, get_settings
from services.gemini_service import GeminiService
from services.query_engine import QueryEngine


def _prod_db_populated() -> bool:
    db_path = PROJECT_ROOT / "data" / "vigidrone.db"
    if not db_path.is_file():
        return False
    qe = QueryEngine(db_path=db_path, settings=get_settings())
    return qe.get_overview_metrics()["total_detections"] == 17052


pytestmark = pytest.mark.skipif(
    not _prod_db_populated(),
    reason="Populated data/vigidrone.db not present",
)


class _MockGroundedAgentGemini(GeminiService):
    @property
    def is_configured(self) -> bool:
        return True

    def generate_grounded_explanation(self, question: str, evidence_payload: dict):
        intent = evidence_payload.get("intent")
        refs = evidence_payload.get("evidence_refs", {})
        return (
            f"Observed Evidence (Gemini grounded, intent={intent}): "
            f"Verified references {refs}.",
            None,
        )


def test_all_realistic_agent_queries_against_real_db() -> None:
    settings = get_settings()
    analyst = VigiDroneAnalyst(settings=settings)

    # 1. Truck detections
    r_truck = analyst.ask("Show all truck detections.", use_gemini=False)
    assert r_truck.intent == "class_detections"
    assert r_truck.raw_evidence["total_detections"] == 1421
    assert "1421" in r_truck.answer

    # 2. Explain EVT-00001
    r_evt = analyst.ask("Explain EVT-00001.", use_gemini=False)
    assert r_evt.intent == "explain_event"
    assert "EVT-00001" in r_evt.evidence_refs["event_ids"]
    assert "uav0000009_03358_v" in r_evt.evidence_refs["sequence_ids"]
    assert 106 in r_evt.evidence_refs["frame_numbers"]
    assert "simulated demo zone" in r_evt.answer.lower()

    # 3. Potential person loitering events
    r_loiter = analyst.ask("Show all potential person loitering events.", use_gemini=False)
    assert r_loiter.intent == "loitering_events"
    assert r_loiter.raw_evidence["total"] == 3
    assert set(r_loiter.evidence_refs["event_ids"]) == {"EVT-00181", "EVT-00182", "EVT-00183"}

    # 4. Explain TEL-GAP-0001
    r_gap = analyst.ask("Explain TEL-GAP-0001.", use_gemini=False)
    assert r_gap.intent == "explain_alert"
    assert "TEL-GAP-0001" in r_gap.evidence_refs["alert_ids"]
    assert "simulated" in r_gap.answer.lower()

    # 5. Frame 6 from uav0000009_03358_v
    r_f6 = analyst.ask("Show frame 6 from uav0000009_03358_v.", use_gemini=False)
    assert r_f6.intent == "frame_detections"
    assert r_f6.evidence_refs["sequence_ids"] == ["uav0000009_03358_v"]
    assert r_f6.evidence_refs["frame_numbers"] == [6]
    assert r_f6.raw_evidence["total_in_frame"] > 0

    # 6. History of track 214 (unscoped -> sequence-scoped lookup) and scoped
    r_t214_any = analyst.ask("Show the history of track 214.", use_gemini=False)
    assert r_t214_any.intent == "track_lookup_across_sequences"
    assert "uav0000009_03358_v:214" in r_t214_any.evidence_refs["track_refs"]
    assert "sequence-local" in r_t214_any.answer.lower()

    r_t214_seq = analyst.ask("Show the history of track 214 in sequence uav0000009_03358_v.", use_gemini=False)
    assert r_t214_seq.intent == "track_history"
    assert r_t214_seq.raw_evidence["track_history"]["observation_count"] == 8

    # 7. Summarise sequence uav0000009_03358_v & general summary
    r_sum_seq = analyst.ask("Summarise the sequence uav0000009_03358_v.", use_gemini=False)
    assert r_sum_seq.intent == "sequence_summary"
    assert r_sum_seq.raw_evidence["sequence_summary"]["total_detections"] == 577
    assert r_sum_seq.raw_evidence["sequence_summary"]["total_events"] == 4

    r_sum_all = analyst.ask("Summarize this drone sequence.", use_gemini=False)
    assert r_sum_all.intent == "sequence_summary"

    # 8. Low battery simulation & low battery alerts
    r_lowbat_sim = analyst.ask("What happened in the low battery simulation?", use_gemini=False)
    assert r_lowbat_sim.intent == "telemetry_summary"
    assert r_lowbat_sim.raw_evidence["scenario"] == "low_battery"
    assert "TEL-LOWBAT-0001" in r_lowbat_sim.evidence_refs["alert_ids"]

    r_lowbat_al = analyst.ask("Are there any low battery alerts?", use_gemini=False)
    assert r_lowbat_al.intent == "query_alerts"
    assert r_lowbat_al.evidence_refs["alert_ids"] == ["TEL-LOWBAT-0001"]

    # 9. Vehicle entries in demo monitoring zone
    r_veh = analyst.ask("Show all vehicle entries in the demo monitoring zone.", use_gemini=False)
    assert r_veh.intent == "vehicle_events"
    assert r_veh.raw_evidence["total"] == 68
    assert "unauthorized" in r_veh.answer.lower()
    assert "not labelled unauthorized" in r_veh.answer.lower()

    # 10. Unknown event ID & What objects were detected & sequence event count
    r_unk = analyst.ask("Explain an unknown event ID.", use_gemini=False)
    assert r_unk.intent == "explain_event"
    assert "no matching" in r_unk.answer.lower()

    r_unk_num = analyst.ask("Explain EVT-99999.", use_gemini=False)
    assert r_unk_num.intent == "explain_event"
    assert "not found" in r_unk_num.answer.lower()

    r_objs = analyst.ask("What objects were detected?", use_gemini=False)
    assert r_objs.intent == "object_classes_summary"
    assert r_objs.raw_evidence["total_detections"] == 17052

    r_seq_ev = analyst.ask("How many events were recorded in uav0000009_03358_v?", use_gemini=False)
    assert r_seq_ev.intent == "events_overview"
    assert r_seq_ev.raw_evidence["total_events"] == 4


def test_agent_grounded_gemini_mode_on_real_db() -> None:
    settings = get_settings()
    analyst = VigiDroneAnalyst(
        settings=settings,
        gemini_service=_MockGroundedAgentGemini(settings=settings),
    )
    resp = analyst.ask("Explain EVT-00001.", use_gemini=True)
    assert resp.used_gemini is True
    assert "EVT-00001" in resp.answer


def test_alert_centre_visual_and_telemetry_evidence_ui() -> None:
    app_file = PROJECT_ROOT / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=30)
    at.run()
    at.sidebar.radio[0].set_value("Alert Centre").run()
    assert not at.exception

    # Select a visual alert with multiple evidence frames (ALT-EVT-00001 has 8 frames)
    sel_box = [s for s in at.selectbox if s.key == "ac_selected_alert"]
    assert sel_box
    sel_box[0].set_value("ALT-EVT-00001").run()
    assert not at.exception
    assert at.session_state["ac_ev_idx"] == 0

    # Navigate to Next evidence frame
    next_btn = [b for b in at.button if b.key == "ac_ev_next"]
    assert next_btn
    next_btn[0].click().run()
    assert not at.exception
    assert at.session_state["ac_ev_idx"] == 1

    # Switch to a telemetry alert -> shows telemetry evidence and no visual warnings
    sel_box = [s for s in at.selectbox if s.key == "ac_selected_alert"]
    sel_box[0].set_value("TEL-LOWBAT-0001").run()
    assert not at.exception
    assert len(at.warning) == 0
