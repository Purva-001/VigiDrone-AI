"""Page 3: Alert Centre for VigiDrone AI."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from agent.alert_engine import update_alert_status
from agent.context_manager import get_track_history
from config.settings import Settings
from services.query_engine import QueryEngine
from ui.theme import (
    render_kpi_card,
    render_page_header,
    severity_badge_html,
    status_badge_html,
)
from vision.frame_processor import expected_relative_frame_path, render_frame_overlay


def _set_ev_frame_idx(idx: int, frames_list: list[int]) -> None:
    clamped = max(0, min(len(frames_list) - 1, idx))
    st.session_state.ac_ev_idx = clamped
    st.session_state.ac_prev_frame = frames_list[clamped]


def _step_ev_frame(delta: int, frames_list: list[int]) -> None:
    cur = int(st.session_state.get("ac_ev_idx", 0))
    _set_ev_frame_idx(cur + delta, frames_list)


def _sync_ev_select(frames_list: list[int]) -> None:
    chosen = st.session_state.get("ac_prev_frame")
    if chosen in frames_list:
        st.session_state.ac_ev_idx = frames_list.index(chosen)


def render_alert_centre(query_engine: QueryEngine, settings: Settings) -> None:
    """Render alert summary, filters, evidence inspector, and acknowledge/resolve controls."""
    render_page_header(
        "Alert Centre",
        "Deterministic security & telemetry alerts grounded in stored frame evidence and simulated telemetry rules.",
        badge_text="DETERMINISTIC RULE ENGINE",
    )

    all_alerts = query_engine.query_alerts(limit=500)
    open_cnt = sum(1 for a in all_alerts if a.get("status") == "open")
    high_cnt = sum(1 for a in all_alerts if (a.get("severity") or "").lower() in ("high", "critical"))
    tel_cnt = sum(1 for a in all_alerts if a.get("data_source_classification") == "simulated_telemetry")
    ack_res_cnt = sum(1 for a in all_alerts if a.get("status") in ("acknowledged", "resolved"))

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Total Alerts", f"{len(all_alerts):,}", "Visual + Simulated Telemetry")
    with k2:
        render_kpi_card("Open Alerts", f"{open_cnt:,}", "Awaiting operator action")
    with k3:
        render_kpi_card("High Severity", f"{high_cnt:,}", "Zone entries & critical telemetry")
    with k4:
        render_kpi_card("Acknowledged / Resolved", f"{ack_res_cnt:,}", f"{tel_cnt} simulated telemetry alerts")

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        sev_filter = st.selectbox("Severity", ["All", "high", "medium", "low"], key="ac_sev")
    with f2:
        status_filter = st.selectbox("Status", ["All", "open", "acknowledged", "resolved"], key="ac_status")
    with f3:
        cat_filter = st.selectbox("Category", ["All", "Visual Events", "Simulated Telemetry"], key="ac_cat")
    with f4:
        ev_types = sorted({str(a["event_type"]) for a in all_alerts})
        type_filter = st.selectbox("Event Type", ["All"] + ev_types, key="ac_type")

    cat_arg = "visual" if cat_filter == "Visual Events" else ("telemetry" if cat_filter == "Simulated Telemetry" else None)
    filtered = query_engine.query_alerts(
        severity=None if sev_filter == "All" else sev_filter,
        status=None if status_filter == "All" else status_filter,
        category=cat_arg,
        event_type=None if type_filter == "All" else type_filter,
        limit=300,
    )

    if not filtered:
        st.info("No alerts match the selected filters.")
        return

    left_col, right_col = st.columns([3, 2])
    with left_col:
        st.markdown(f"#### Alert Queue ({len(filtered)} shown)")
        df_alerts = pd.DataFrame(
            [
                {
                    "alert_id": a["alert_id"],
                    "severity": str(a["severity"]).upper(),
                    "status": str(a["status"]).upper(),
                    "event_type": a["event_type"],
                    "sequence_id": a.get("sequence_id") or "SIMULATED_TELEMETRY",
                    "track_id": a.get("related_track_id"),
                    "rule_id": a["rule_id"],
                }
                for a in filtered
            ]
        )
        st.dataframe(df_alerts, hide_index=True, use_container_width=True, height=440)

    with right_col:
        st.markdown("#### Alert Inspector & Lifecycle")
        alert_ids = [a["alert_id"] for a in filtered]
        selected_id = st.selectbox("Select Alert to Inspect", options=alert_ids, key="ac_selected_alert")
        detail = query_engine.get_alert_by_id(selected_id)

        if detail:
            sev_badge = severity_badge_html(detail["severity"])
            st_badge = status_badge_html(detail["status"])
            is_sim_tel = bool(detail.get("is_telemetry_alert"))
            sim_pill = (
                '<span class="vd-badge vd-badge-sim">SIMULATED TELEMETRY</span>'
                if is_sim_tel
                else '<span class="vd-badge vd-badge-medium">SIMULATED DEMO ZONE + MODEL DETECTIONS</span>'
            )

            st.markdown(
                f"""
                <div class="vd-card">
                    <div style="margin-bottom:0.45rem;">{sev_badge}{st_badge}{sim_pill}</div>
                    <div style="font-size:1.05rem;font-weight:700;">{html.escape(detail['alert_id'])} &middot; <code>{html.escape(detail['event_type'])}</code></div>
                    <div style="font-size:0.84rem;color:#475569;margin:0.35rem 0;">
                        <strong>Rule:</strong> <code>{html.escape(detail['rule_id'])}</code> &middot;
                        <strong>Linked Event:</strong> <code>{html.escape(str(detail.get('source_event_id') or 'N/A'))}</code>
                    </div>
                    <div style="font-size:0.88rem;color:#0F172A;margin-top:0.5rem;">
                        {html.escape(detail['explanation'])}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Workflow actions
            note_input = st.text_input("Operator Note (optional)", value=detail.get("notes") or "", key="ac_note")
            b1, b2, b3 = st.columns(3)
            with b1:
                if st.button("Acknowledge", key="ac_btn_ack", use_container_width=True):
                    update_alert_status(selected_id, "acknowledged", notes=note_input or None, db_path=query_engine.db_path, settings=settings)
                    st.rerun()
            with b2:
                if st.button("Resolve", type="primary", key="ac_btn_res", use_container_width=True):
                    update_alert_status(selected_id, "resolved", notes=note_input or None, db_path=query_engine.db_path, settings=settings)
                    st.rerun()
            with b3:
                if st.button("Reopen", key="ac_btn_reopen", use_container_width=True):
                    update_alert_status(selected_id, "open", notes=note_input or None, db_path=query_engine.db_path, settings=settings)
                    st.rerun()

            # Evidence Separation: Telemetry vs Visual
            if is_sim_tel:
                st.markdown("##### Simulated Telemetry Evidence")
                if detail.get("telemetry_evidence"):
                    st.dataframe(
                        pd.DataFrame(detail["telemetry_evidence"])[
                            ["id", "timestamp", "scenario", "battery_percent", "altitude_m", "latency_seconds", "drone_status", "source"]
                        ],
                        hide_index=True,
                        use_container_width=True,
                    )
                else:
                    st.info("No linked simulated telemetry samples stored for this telemetry alert.")
                return

            # Visual Alert Evidence Preview
            st.markdown("##### Visual Alert Evidence Preview")
            seq_id = detail.get("sequence_id")
            frames_list = detail.get("supporting_frame_ids") or []
            track_id = detail.get("related_track_id")
            confs = detail.get("confidence_values") or []

            st.caption(
                f"**Event:** `{detail.get('source_event_id') or 'N/A'}` | "
                f"**Sequence:** `{seq_id or 'N/A'}` | "
                f"**Track:** `#{track_id if track_id is not None else 'N/A'}` (`{detail.get('object_class') or 'object'}`) | "
                f"**Span:** `{detail.get('first_frame')}`–`{detail.get('last_frame')}` | "
                f"**Zone:** `{detail.get('zone_name') or 'DEMO_VEHICLE_MONITORING_ZONE'}` (simulated)"
            )

            if not seq_id or not frames_list:
                st.info("No supporting frame numbers or sequence reference are stored for this alert.")
                return

            if st.session_state.get("ac_last_alert") != selected_id or "ac_ev_idx" not in st.session_state:
                st.session_state.ac_last_alert = selected_id
                _set_ev_frame_idx(0, frames_list)

            ev_idx = max(0, min(int(st.session_state.ac_ev_idx), len(frames_list) - 1))
            if st.session_state.get("ac_prev_frame") not in frames_list:
                _set_ev_frame_idx(ev_idx, frames_list)

            nav_prev, nav_sel, nav_next = st.columns([1, 2, 1])
            with nav_prev:
                st.button(
                    "◀ Prev",
                    key="ac_ev_prev",
                    use_container_width=True,
                    disabled=(ev_idx <= 0),
                    on_click=_step_ev_frame,
                    args=(-1, frames_list),
                )
            with nav_next:
                st.button(
                    "Next ▶",
                    key="ac_ev_next",
                    use_container_width=True,
                    disabled=(ev_idx >= len(frames_list) - 1),
                    on_click=_step_ev_frame,
                    args=(1, frames_list),
                )
            with nav_sel:
                preview_frame = st.selectbox(
                    f"Evidence Frame ({ev_idx + 1} of {len(frames_list)})",
                    options=frames_list,
                    key="ac_prev_frame",
                    on_change=_sync_ev_select,
                    args=(frames_list,),
                )

            f_det = query_engine.get_frame_details(seq_id, int(preview_frame))
            rendered = render_frame_overlay(
                seq_id,
                int(preview_frame),
                f_det["detections"],
                settings=settings,
                show_zones=True,
                highlight_track_id=track_id,
                db_media_path=(f_det["frame"] or {}).get("media_path"),
            )
            if not rendered.image_found:
                st.warning(
                    f"Original VisDrone image not found at `{expected_relative_frame_path(seq_id, int(preview_frame))}`. "
                    "Displaying stored detection geometry only."
                )

            # Find highlighted track detection confidence in this frame
            track_det = next(
                (d for d in f_det["detections"] if track_id is not None and d.get("track_id") == track_id),
                None,
            )
            conf_note = (
                f"track #{track_id} ({track_det['object_class']}) conf {float(track_det['confidence']):.3f}"
                if track_det and track_det.get("confidence") is not None
                else f"track #{track_id} (highlighted if present)"
            )
            st.image(
                rendered.image_rgb,
                caption=(
                    f"{seq_id} | Evidence Frame {preview_frame} ({ev_idx + 1}/{len(frames_list)}) | "
                    f"{rendered.width}×{rendered.height} px | {conf_note}"
                ),
                use_container_width=True,
            )

            if confs:
                st.caption(
                    f"Event confidence values ({len(confs)} obs): min `{min(confs):.3f}`, "
                    f"avg `{sum(confs) / len(confs):.3f}`, max `{max(confs):.3f}`"
                )
            if track_id is not None:
                hist = get_track_history(
                    seq_id,
                    int(track_id),
                    db_path=query_engine.db_path,
                    settings=settings,
                )
                if hist:
                    st.caption(
                        f"Full Track #{hist['track_id']} History ({hist['object_class']}): "
                        f"{hist['observation_count']} obs across frames {hist['first_frame']}–{hist['last_frame']}, "
                        f"avg conf {hist['avg_confidence']}"
                    )
