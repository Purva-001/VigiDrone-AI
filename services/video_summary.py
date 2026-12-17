"""Evidence-grounded AI Video Summary service for VigiDrone AI."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from config.settings import Settings, get_settings
from services.gemini_service import GeminiService
from services.query_engine import QueryEngine

_UNSUPPORTED_SPECULATION_PATTERNS = (
    r"\bunauthorized\b",
    r"\bsuspicious intent\b",
    r"\bmalicious\b",
    r"\blicense plate\b",
    r"\bdriver\b",
)


@dataclass
class VideoSummaryResult:
    """Structured sequence summary grounded strictly in SQLite evidence."""

    sequence_id: str
    has_data: bool
    one_sentence_summary: str
    what_happened: str = ""
    key_object_categories: list[str] = field(default_factory=list)
    notable_events_summary: list[str] = field(default_factory=list)
    relevant_frame_numbers: list[int] = field(default_factory=list)
    relevant_event_ids: list[str] = field(default_factory=list)
    model_detections_note: str = ""
    rule_events_note: str = ""
    simulated_zone_note: str = ""
    used_gemini: bool = False
    fallback_reason: Optional[str] = None
    evidence: dict[str, Any] = field(default_factory=dict)


def _first_sentence(text: str) -> str:
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return ""
    match = re.match(r"^(.+?[.!?])(?:\s|$)", cleaned)
    return match.group(1) if match else cleaned


def _passes_grounding_check(candidate: dict[str, Any], evidence: dict[str, Any]) -> bool:
    """Verify Gemini output cites only valid event IDs and avoids prohibited speculation."""
    allowed_event_ids = set(evidence.get("relevant_event_ids", []))
    text_blobs: list[str] = []
    for key in ("what_happened", "one_sentence_summary", "model_detections_note", "rule_events_note", "simulated_zone_note"):
        if candidate.get(key):
            text_blobs.append(str(candidate[key]))
    for key in ("key_observations", "key_object_categories", "security_events", "notable_events_summary"):
        val = candidate.get(key)
        if isinstance(val, list):
            text_blobs.extend(str(item) for item in val)
    combined = " ".join(text_blobs)

    cited_evts = set(re.findall(r"\bEVT-\d+\b", combined, flags=re.IGNORECASE))
    if not {e.upper() for e in cited_evts}.issubset({e.upper() for e in allowed_event_ids}):
        return False

    lowered = combined.lower()
    for pattern in _UNSUPPORTED_SPECULATION_PATTERNS:
        for m in re.finditer(pattern, lowered):
            window = lowered[max(0, m.start() - 60) : m.start()]
            clause = re.split(r"[.;\n]", window)[-1]
            if not any(neg in clause for neg in ("not ", "no ", "never ", "neither ", "nor ", "without ")):
                return False
    return True


def _build_deterministic_summary(evidence: dict[str, Any]) -> dict[str, Any]:
    """Create a human-friendly, factual summary from SQLite sequence evidence."""
    seq_id = evidence["sequence_id"]
    if not evidence.get("has_records"):
        empty_msg = f"No sampled frames, model detections, or recorded events exist in the database for sequence {seq_id}."
        return {
            "one_sentence_summary": empty_msg,
            "what_happened": empty_msg,
            "key_object_categories": [],
            "notable_events_summary": [],
            "model_detections_note": "No YOLO11n + ByteTrack B2 detections are stored for this sequence.",
            "rule_events_note": "No deterministic rule-generated events are recorded for this sequence.",
            "simulated_zone_note": "No simulated demo-zone interpretations apply because no sequence records exist.",
        }

    frames_cnt = evidence["sampled_frames_count"]
    frame_range = evidence.get("frame_range")
    span_str = f"frames {frame_range['first']}–{frame_range['last']}" if frame_range else "no frame range"
    total_dets = evidence["total_detections"]
    unique_tracks = evidence["unique_track_count"]
    total_events = evidence["total_events"]
    class_counts = evidence.get("class_counts", [])
    top_classes = ", ".join(f"{c['object_class']} ({c['count']})" for c in class_counts[:3]) or "none"

    one_sentence = (
        f"Sequence {seq_id} spans {frames_cnt} sampled frames ({span_str}) with {total_dets:,} "
        f"YOLO11n + ByteTrack B2 detections across {unique_tracks} sequence-local tracks "
        f"(led by {top_classes}) and {total_events} recorded demo-zone events."
    )

    if total_events > 0:
        ev_sentence = (
            f"The deterministic rule engine recorded {total_events} event(s) where tracked objects overlapped "
            f"with the simulated monitoring zone (`DEMO_VEHICLE_MONITORING_ZONE`). "
            f"These records reflect visual model detections on every 5th sampled frame and should be reviewed by an operator "
            f"without inferring unauthorized status or suspicious intent."
        )
    else:
        ev_sentence = (
            "No rule-based zone or loitering events were triggered across the sampled frames of this sequence."
        )

    what_happened = (
        f"Across {frames_cnt} sampled frames ({span_str}) of VisDrone sequence {seq_id}, "
        f"the pretrained detector recorded {total_dets:,} object detections across {unique_tracks} sequence-local tracks, "
        f"led by {top_classes}. {ev_sentence}"
    )

    categories: list[str] = []
    for c in class_counts:
        conf_str = (
            f"avg conf {c['avg_confidence']:.2f} (range {c['min_confidence']:.2f}–{c['max_confidence']:.2f})"
            if c.get("avg_confidence") is not None
            else "confidence N/A"
        )
        categories.append(
            f"{c['object_class']}: {c['count']:,} detections across {c['unique_tracks']} sequence-local tracks ({conf_str})"
        )

    notable_events: list[str] = []
    for ev in evidence.get("notable_events", [])[:8]:
        conf_txt = f", avg conf {ev['avg_confidence']:.2f}" if ev.get("avg_confidence") is not None else ""
        notable_events.append(
            f"{ev['event_id']} [{ev['severity'].upper()}] {ev['event_type']}: "
            f"{ev.get('object_class') or 'object'} track #{ev.get('track_id')}, "
            f"frames {ev.get('first_frame')}–{ev.get('last_frame')} ({ev.get('observation_count')} obs{conf_txt})"
        )
    if total_events > 8:
        notable_events.append(f"...and {total_events - 8} additional recorded events in this sequence.")

    overall_conf = evidence.get("overall_confidence") or {}
    conf_overview = (
        f"confidence min/avg/max = {overall_conf['min']:.2f} / {overall_conf['avg']:.2f} / {overall_conf['max']:.2f}"
        if overall_conf.get("avg") is not None
        else "no detection confidence values"
    )
    model_note = (
        f"Model detections: {total_dets:,} stored YOLO11n + ByteTrack B2 bounding boxes across "
        f"{frames_cnt} sampled frames ({conf_overview}); track IDs are sequence-local."
    )

    ev_breakdown = ", ".join(f"{k}: {v}" for k, v in evidence.get("event_counts_by_type", {}).items()) or "none"
    rule_note = (
        f"Rule-generated events: {total_events} deterministic events ({ev_breakdown}). "
        "Flags reflect spatial/temporal rule matches only—neither suspicious intent nor unauthorized status is inferred."
    )

    sim_note = (
        "Simulated demo-zone interpretation: Events reference DEMO_VEHICLE_MONITORING_ZONE "
        "(zone_is_simulated=true) in normalized image coordinates, not a real-world perimeter or GPS geofence."
        if total_events > 0
        else "Simulated demo-zone interpretation: No events triggered inside DEMO_VEHICLE_MONITORING_ZONE for this sequence."
    )

    return {
        "one_sentence_summary": one_sentence,
        "what_happened": what_happened,
        "key_object_categories": categories,
        "notable_events_summary": notable_events,
        "model_detections_note": model_note,
        "rule_events_note": rule_note,
        "simulated_zone_note": sim_note,
    }


def generate_sequence_video_summary(
    sequence_id: str,
    *,
    use_gemini: bool = True,
    db_path: Optional[Path] = None,
    settings: Optional[Settings] = None,
    gemini_service: Optional[GeminiService] = None,
    query_engine: Optional[QueryEngine] = None,
) -> VideoSummaryResult:
    """Generate a grounded AI or deterministic Video Summary for a sequence."""
    resolved_settings = settings or get_settings()
    qe = query_engine or QueryEngine(db_path=db_path, settings=resolved_settings)
    evidence = qe.get_sequence_summary_evidence(sequence_id)

    if not evidence.get("has_records"):
        det_summary = _build_deterministic_summary(evidence)
        return VideoSummaryResult(
            sequence_id=sequence_id,
            has_data=False,
            one_sentence_summary=det_summary["one_sentence_summary"],
            what_happened=det_summary["what_happened"],
            key_object_categories=[],
            notable_events_summary=[],
            relevant_frame_numbers=[],
            relevant_event_ids=[],
            model_detections_note=det_summary["model_detections_note"],
            rule_events_note=det_summary["rule_events_note"],
            simulated_zone_note=det_summary["simulated_zone_note"],
            used_gemini=False,
            fallback_reason="No records found for this sequence.",
            evidence=evidence,
        )

    det_summary = _build_deterministic_summary(evidence)
    used_gemini = False
    fallback_reason: Optional[str] = None
    chosen = det_summary

    if use_gemini:
        gemini = gemini_service or GeminiService(settings=resolved_settings)
        compact_payload = {
            **evidence,
            "notable_events": evidence["notable_events"][:20],
        }
        ai_dict, reason = gemini.generate_grounded_video_summary(compact_payload)
        if ai_dict is not None:
            if _passes_grounding_check(ai_dict, evidence):
                what_happened = str(
                    ai_dict.get("what_happened")
                    or ai_dict.get("one_sentence_summary")
                    or det_summary["what_happened"]
                )
                one_sentence = str(
                    ai_dict.get("one_sentence_summary")
                    or _first_sentence(what_happened)
                    or det_summary["one_sentence_summary"]
                )
                cats = ai_dict.get("key_observations") or ai_dict.get("key_object_categories") or det_summary["key_object_categories"]
                evts = ai_dict.get("security_events") or ai_dict.get("notable_events_summary") or det_summary["notable_events_summary"]
                chosen = {
                    "one_sentence_summary": one_sentence,
                    "what_happened": what_happened,
                    "key_object_categories": [str(x) for x in cats],
                    "notable_events_summary": [str(x) for x in evts],
                    "model_detections_note": str(ai_dict.get("model_detections_note") or det_summary["model_detections_note"]),
                    "rule_events_note": str(ai_dict.get("rule_events_note") or det_summary["rule_events_note"]),
                    "simulated_zone_note": str(ai_dict.get("simulated_zone_note") or det_summary["simulated_zone_note"]),
                }
                used_gemini = True
            else:
                fallback_reason = "Gemini output failed evidence grounding check; using deterministic fallback."
        else:
            fallback_reason = reason
    else:
        fallback_reason = "Deterministic mode selected."

    return VideoSummaryResult(
        sequence_id=sequence_id,
        has_data=True,
        one_sentence_summary=chosen["one_sentence_summary"],
        what_happened=chosen["what_happened"],
        key_object_categories=chosen["key_object_categories"],
        notable_events_summary=chosen["notable_events_summary"],
        relevant_frame_numbers=evidence["relevant_frame_numbers"],
        relevant_event_ids=evidence["relevant_event_ids"],
        model_detections_note=chosen["model_detections_note"],
        rule_events_note=chosen["rule_events_note"],
        simulated_zone_note=chosen["simulated_zone_note"],
        used_gemini=used_gemini,
        fallback_reason=fallback_reason,
        evidence=evidence,
    )
