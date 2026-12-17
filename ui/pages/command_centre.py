"""Page 1: Command Centre for VigiDrone AI."""

from __future__ import annotations

import html
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from config.settings import Settings
from services.gemini_service import GeminiService
from services.query_engine import QueryEngine
from ui.theme import (
    render_kpi_card,
    render_page_header,
    render_provenance_legend,
    severity_badge_html,
)


def render_command_centre(query_engine: QueryEngine, settings: Settings) -> None:
    """Render the Command Centre overview page."""
    render_page_header(
        "Command Centre",
        "Operational aerial intelligence across imported VisDrone2019-VID detections, demo-zone events, and simulated telemetry.",
        badge_text="LIVE SQLITE TELEMETRY & VISION STORE",
    )
    render_provenance_legend()

    sequences = query_engine.list_sequences()
    filter_col, _ = st.columns([2, 3])
    with filter_col:
        selected_seq = st.selectbox(
            "Filter by VisDrone Sequence",
            options=["All Sequences"] + sequences,
            index=0,
            key="cc_seq_filter",
        )
    seq_arg = None if selected_seq == "All Sequences" else selected_seq
    metrics = query_engine.get_overview_metrics(sequence_id=seq_arg)

    # KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card(
            "Total Detections",
            f"{metrics['total_detections']:,}",
            "YOLO11n + ByteTrack B2",
        )
    with c2:
        render_kpi_card(
            "Sequence-Track Pairs",
            f"{metrics['total_tracks']:,}",
            f"{metrics['tracks_ge2']:,} >=2 obs | {metrics['tracks_ge5']:,} >=5 obs",
        )
    with c3:
        render_kpi_card(
            "Visual Events",
            f"{metrics['total_events']:,}",
            "Demo monitoring zone",
        )
    with c4:
        render_kpi_card(
            "Open Alerts",
            f"{metrics['open_alerts']:,}",
            f"{metrics['total_alerts']:,} total ({metrics['telemetry_alerts_count']} simulated tel)",
        )
    with c5:
        render_kpi_card(
            "Sampled Frames",
            f"{metrics['total_frames']:,}",
            f"{metrics['total_sequences']} sequences (step=5)",
        )

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    # Charts row: Object-class distribution & Events over frame progression
    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.markdown("#### Object-Class Distribution (Model Predictions)")
        if metrics["class_distribution"]:
            df_cls = pd.DataFrame(metrics["class_distribution"])
            chart = (
                alt.Chart(df_cls)
                .mark_bar(cornerRadiusEnd=4, color="#2563EB")
                .encode(
                    x=alt.X("count:Q", title="Detections"),
                    y=alt.Y("object_class:N", sort="-x", title="Object Class"),
                    tooltip=["object_class:N", "count:Q"],
                )
                .properties(height=280)
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(chart, use_container_width=True)
        else:
            st.info("No detections stored for this selection.")

    with chart_right:
        st.markdown("#### Visual Events Across Frame Progression (Demo Zone)")
        events_all = query_engine.query_events(sequence_id=seq_arg, limit=500)
        if events_all:
            df_ev = pd.DataFrame(events_all)
            df_ev["frame_bin"] = (df_ev["first_frame"].fillna(0) // 50) * 50
            df_ev_agg = (
                df_ev.groupby(["frame_bin", "event_type"], as_index=False)
                .size()
                .rename(columns={"size": "events"})
            )
            ev_chart = (
                alt.Chart(df_ev_agg)
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X("frame_bin:O", title="First Observed Frame (50-frame bins)"),
                    y=alt.Y("events:Q", title="Event Count"),
                    color=alt.Color(
                        "event_type:N",
                        title="Event Type",
                        scale=alt.Scale(
                            range=["#2563EB", "#DC2626", "#D97706", "#7C3AED"]
                        ),
                    ),
                    tooltip=["frame_bin:O", "event_type:N", "events:Q"],
                )
                .properties(height=280)
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(ev_chart, use_container_width=True)
        else:
            st.info("No visual events stored for this selection.")

    # Recent Event Feed & System Status
    feed_col, status_col = st.columns([3, 2])
    with feed_col:
        st.markdown("#### Recent Visual Events (Simulated Demo Zone)")
        recent = metrics["recent_events"][:10]
        if not recent:
            st.info("No events available.")
        else:
            for ev in recent:
                ev_id = html.escape(str(ev.get("source_event_id") or ev["id"]))
                ev_type = html.escape(str(ev["event_type"]))
                seq_name = html.escape(str(ev.get("sequence_id") or ""))
                obj_cls = html.escape(str(ev.get("object_class") or "object"))
                sev_html = severity_badge_html(ev.get("severity") or "medium")
                zone_tag = '<span class="vd-badge vd-badge-sim">SIMULATED DEMO ZONE</span>' if ev.get("zone_is_simulated") else ""
                st.markdown(
                    f"""
                    <div class="vd-card">
                        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.3rem;">
                            <div><strong>{ev_id}</strong> &middot; <code>{ev_type}</code></div>
                            <div>{sev_html}{zone_tag}</div>
                        </div>
                        <div style="font-size:0.85rem;color:#475569;">
                            Sequence <code>{seq_name}</code> &middot; Track <code>#{ev.get('track_id')}</code> (<code>{obj_cls}</code>) &middot;
                            Frames <code>{ev.get('first_frame')}–{ev.get('last_frame')}</code> ({ev.get('observation_count')} obs)
                        </div>
                        <div style="font-size:0.84rem;color:#334155;margin-top:0.35rem;">
                            {html.escape(str(ev.get('explanation') or ''))}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with status_col:
        st.markdown("#### System & Pipeline Status")
        gemini = GeminiService(settings=settings)
        frames_on_disk = any(
            p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            for p in Path(settings.frames_directory).rglob("*")
            if p.is_file()
        ) if settings.frames_directory.exists() else False

        st.markdown(
            f"""
            <div class="vd-card">
                <div style="font-weight:600;margin-bottom:0.5rem;">Platform Health</div>
                <div style="font-size:0.86rem;line-height:1.7;color:#334155;">
                    <div><strong>SQLite Store:</strong> <code>{html.escape(settings.database_path.name)}</code> (Connected)</div>
                    <div><strong>AI/ML Pipeline:</strong> YOLO11n + ByteTrack B2 (Pre-computed Colab Import)</div>
                    <div><strong>Confidence / ImgSz / Step:</strong> <code>0.05</code> / <code>960</code> / <code>every 5th frame</code></div>
                    <div><strong>VisDrone Image Stills:</strong> {'Available on disk' if frames_on_disk else 'Not copied to data/frames/ (geometry view active)'}</div>
                    <div><strong>Simulated Telemetry:</strong> {metrics['total_telemetry']} samples loaded (<code>source='simulated'</code>)</div>
                    <div><strong>Gemini LLM:</strong> {'Configured (' + html.escape(settings.gemini_model) + ')' if gemini.is_configured else 'API key unset — Deterministic Fallback Active'}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Event Type Breakdown")
        if metrics["event_type_distribution"]:
            st.dataframe(
                pd.DataFrame(metrics["event_type_distribution"]),
                hide_index=True,
                use_container_width=True,
            )
