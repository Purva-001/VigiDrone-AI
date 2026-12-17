"""Page 2: Video Analysis for VigiDrone AI."""

from __future__ import annotations

import html

import altair as alt
import pandas as pd
import streamlit as st

from agent.context_manager import get_track_history
from config.settings import Settings
from services.query_engine import QueryEngine
from services.video_summary import VideoSummaryResult, generate_sequence_video_summary
from ui.theme import render_kpi_card, render_page_header
from vision.frame_processor import (
    expected_relative_frame_path,
    get_demo_zone_pixel_polygons,
    render_frame_overlay,
)


def _sync_va_slider(frames: list[int]) -> None:
    chosen = st.session_state.get("va_frame_slider")
    if chosen in frames:
        st.session_state.va_frame_idx = frames.index(chosen)


def _step_va_frame(delta: int, frames: list[int]) -> None:
    cur = int(st.session_state.get("va_frame_idx", 0))
    nxt = max(0, min(len(frames) - 1, cur + delta))
    st.session_state.va_frame_idx = nxt
    st.session_state.va_frame_slider = frames[nxt]


def render_video_analysis(query_engine: QueryEngine, settings: Settings) -> None:
    """Render sequence-level frame inspection, detection timeline, and track history."""
    render_page_header(
        "Video Analysis",
        "Inspect original VisDrone2019-VID aerial frames overlaid with stored YOLO11n + ByteTrack B2 bounding boxes, track IDs, and simulated demo zones.",
        badge_text="ORIGINAL VISDRONE FRAMES + MODEL DETECTIONS",
    )

    sequences = query_engine.list_sequences()
    if not sequences:
        st.warning("No sequences found in SQLite. Run database bootstrap to import VisDrone records.")
        return

    c_seq, c_conf, c_zone = st.columns([3, 2, 2])
    with c_seq:
        sequence_id = st.selectbox("VisDrone Sequence", options=sequences, key="va_sequence")
    with c_conf:
        min_conf = st.slider(
            "Min Confidence",
            min_value=0.05,
            max_value=0.95,
            value=0.05,
            step=0.05,
            key="va_min_conf",
        )
    with c_zone:
        show_zones = st.checkbox("Overlay Simulated Demo Zone", value=True, key="va_show_zones")

    frames = query_engine.list_sequence_frames(sequence_id)
    if not frames:
        st.info("No sampled frames recorded for this sequence.")
        return

    if st.session_state.get("va_last_seq") != sequence_id or "va_frame_idx" not in st.session_state:
        st.session_state.va_frame_idx = 0
        st.session_state.va_last_seq = sequence_id
        st.session_state.va_frame_slider = frames[0]

    idx = max(0, min(int(st.session_state.va_frame_idx), len(frames) - 1))
    if st.session_state.get("va_frame_slider") not in frames:
        st.session_state.va_frame_slider = frames[idx]

    seq_dets_all = query_engine.query_detections(
        sequence_id=sequence_id,
        min_confidence=min_conf,
        limit=10000,
    )
    df_seq = pd.DataFrame(seq_dets_all)

    track_options = ["None"]
    if not df_seq.empty and "track_id" in df_seq.columns:
        tids = sorted({int(t) for t in df_seq["track_id"].dropna().unique()})
        track_options += [str(t) for t in tids]

    nav1, nav2, nav3, nav4 = st.columns([1, 4, 1, 2])
    with nav1:
        st.button(
            "◀ Prev",
            key="va_prev",
            use_container_width=True,
            disabled=(idx <= 0),
            on_click=_step_va_frame,
            args=(-1, frames),
        )
    with nav3:
        st.button(
            "Next ▶",
            key="va_next",
            use_container_width=True,
            disabled=(idx >= len(frames) - 1),
            on_click=_step_va_frame,
            args=(1, frames),
        )
    with nav2:
        chosen_frame = st.select_slider(
            "Sampled Frame",
            options=frames,
            key="va_frame_slider",
            on_change=_sync_va_slider,
            args=(frames,),
        )
    with nav4:
        selected_track_str = st.selectbox("Highlight Track ID", options=track_options, key="va_track_hl")
        highlight_tid = int(selected_track_str) if selected_track_str != "None" else None

    frame_details = query_engine.get_frame_details(sequence_id, chosen_frame)
    frame_dets = [
        d for d in frame_details["detections"] if (d.get("confidence") or 0.0) >= min_conf
    ]
    db_media_path = (frame_details["frame"] or {}).get("media_path")
    rendered = render_frame_overlay(
        sequence_id,
        chosen_frame,
        frame_dets,
        settings=settings,
        show_zones=show_zones,
        highlight_track_id=highlight_tid,
        db_media_path=db_media_path,
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Current Frame", f"{chosen_frame}", f"{sequence_id} ({len(frames)} sampled)")
    with k2:
        render_kpi_card("Frame Detections", str(len(frame_dets)), f"Confidence >= {min_conf:.2f}")
    with k3:
        render_kpi_card("Image Dimensions", f"{rendered.width} × {rendered.height} px", "Original aspect ratio preserved")
    with k4:
        render_kpi_card(
            "Image Asset",
            "Original JPG" if rendered.image_found else "Missing on Disk",
            rendered.relative_image_path or expected_relative_frame_path(sequence_id, chosen_frame),
        )

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

    viewer_col, panel_col = st.columns([3, 2])
    with viewer_col:
        if not rendered.image_found:
            st.warning(
                f"Original VisDrone image not found at `{expected_relative_frame_path(sequence_id, chosen_frame)}`. "
                "Displaying stored YOLO11n + ByteTrack B2 detection geometry only."
            )
        st.image(
            rendered.image_rgb,
            caption=(
                f"{sequence_id} | Frame {chosen_frame} | {rendered.width}×{rendered.height} px | "
                f"{rendered.detection_count} detections | "
                f"{rendered.relative_image_path or 'geometry fallback'}"
            ),
            use_container_width=True,
        )

        # Dedicated, clearly labelled Simulated Demo-Zone Polygon panel
        zone_polys = get_demo_zone_pixel_polygons(rendered.width, rendered.height, settings=settings)
        if zone_polys:
            with st.expander("Simulated Demo-Zone Polygon (Separate from Real VisDrone Observations)", expanded=False):
                for zp in zone_polys:
                    st.markdown(
                        f"**Zone:** `{zp['name']}` &nbsp;|&nbsp; **Simulated:** `{zp['is_simulated']}` &nbsp;|&nbsp; "
                        f"**Coordinate System:** `{zp['coordinate_system']}`"
                    )
                    st.caption(
                        f"Normalized polygon: `{zp['normalized_polygon']}`  \n"
                        f"Scaled to {rendered.width}×{rendered.height} px: `{zp['pixel_polygon']}`"
                    )

    with panel_col:
        st.markdown("#### Object Details in Frame")
        if frame_dets:
            df_frame = pd.DataFrame(
                [
                    {
                        "track_id": d.get("track_id"),
                        "class": d.get("object_class"),
                        "conf": round(float(d.get("confidence") or 0.0), 3),
                        "x1": round(float(d["bbox_x1"]), 1),
                        "y1": round(float(d["bbox_y1"]), 1),
                        "x2": round(float(d["bbox_x2"]), 1),
                        "y2": round(float(d["bbox_y2"]), 1),
                    }
                    for d in frame_dets
                ]
            )
            st.dataframe(df_frame, hide_index=True, use_container_width=True, height=260)
        else:
            st.info("Zero detections stored in this frame at the current confidence threshold (original frame displayed).")

        if highlight_tid is not None:
            st.markdown(f"#### Track `#{highlight_tid}` Temporal History")
            hist = get_track_history(sequence_id, highlight_tid, db_path=query_engine.db_path, settings=settings)
            if hist:
                st.write(
                    f"**Class:** `{hist['object_class']}` | **Span:** frames `{hist['first_frame']}–{hist['last_frame']}` | "
                    f"**Obs:** `{hist['observation_count']}` | **Avg Conf:** `{hist['avg_confidence']}`"
                )
                if hist["related_events"]:
                    for ev in hist["related_events"]:
                        st.caption(f"Event `{ev.get('source_event_id')}`: {ev['event_type']} ({ev.get('severity')})")
            else:
                st.caption("No temporal history stored for this track.")

    # AI Video Summary section (below selected frame, above detection timeline)
    _render_ai_video_summary_section(sequence_id, query_engine, settings)

    st.markdown("#### Detection Timeline Across Sequence")
    if not df_seq.empty:
        timeline_df = (
            df_seq.groupby(["frame_number", "object_class"], as_index=False)
            .size()
            .rename(columns={"size": "detections"})
        )
        tl_chart = (
            alt.Chart(timeline_df)
            .mark_area(opacity=0.75)
            .encode(
                x=alt.X("frame_number:Q", title="Frame Number"),
                y=alt.Y("detections:Q", title="Detections"),
                color=alt.Color("object_class:N", title="Object Class"),
                tooltip=["frame_number:Q", "object_class:N", "detections:Q"],
            )
            .properties(height=230)
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(tl_chart, use_container_width=True)
    else:
        st.info("No detections in sequence at the selected threshold.")


def _render_ai_video_summary_section(
    sequence_id: str,
    query_engine: QueryEngine,
    settings: Settings,
) -> None:
    """Render the evidence-grounded AI Video Summary section for the active sequence."""
    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    hdr_col, btn_col = st.columns([4, 1])
    with hdr_col:
        st.markdown("#### AI Video Summary")
    with btn_col:
        clicked_generate = st.button(
            "Generate Summary",
            key="va_gen_summary",
            use_container_width=True,
        )

    should_generate = (
        clicked_generate
        or st.session_state.get("va_summary_seq") != sequence_id
        or "va_summary_result" not in st.session_state
    )
    if should_generate:
        with st.spinner(f"Generating grounded summary for {sequence_id}..."):
            summary: VideoSummaryResult = generate_sequence_video_summary(
                sequence_id,
                use_gemini=True,
                db_path=query_engine.db_path,
                settings=settings,
                query_engine=query_engine,
            )
            st.session_state.va_summary_seq = sequence_id
            st.session_state.va_summary_result = summary
    else:
        summary = st.session_state.va_summary_result

    if summary.used_gemini:
        source_badge = '<span class="vd-badge vd-badge-info">AI-GENERATED (GEMINI)</span>'
    elif not summary.has_data:
        source_badge = '<span class="vd-badge vd-badge-medium">NO SEQUENCE RECORDS</span>'
    else:
        source_badge = '<span class="vd-badge vd-badge-low">DETERMINISTIC SQLITE FALLBACK</span>'

    fallback_html = (
        f'<span style="font-size:0.78rem;color:#64748B;">{html.escape(summary.fallback_reason)}</span>'
        if (not summary.used_gemini and summary.fallback_reason)
        else ""
    )

    st.markdown(
        f"""
        <div class="vd-card" style="border-left:4px solid #1D4ED8;">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.45rem;">
                <div>{source_badge} <strong>Sequence:</strong> <code>{html.escape(summary.sequence_id)}</code></div>
                <div>{fallback_html}</div>
            </div>
            <div style="font-size:0.78rem;font-weight:700;text-transform:uppercase;letter-spacing:0.04em;color:#475569;margin-bottom:0.2rem;">
                What happened?
            </div>
            <div style="font-size:0.96rem;font-weight:500;color:#0F172A;line-height:1.5;">
                {html.escape(summary.what_happened or summary.one_sentence_summary)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not summary.has_data:
        return

    col_obj, col_evt = st.columns(2)
    with col_obj:
        st.markdown("**Key Observed Object Categories**")
        if summary.key_object_categories:
            for item in summary.key_object_categories:
                st.markdown(f"- {item}")
        else:
            st.caption("No object detections stored in this sequence.")

    with col_evt:
        st.markdown("**Notable Recorded Events**")
        if summary.notable_events_summary:
            for item in summary.notable_events_summary:
                st.markdown(f"- {item}")
        else:
            st.caption("No recorded demo-zone events in this sequence.")

    ev_ids_txt = ", ".join(summary.relevant_event_ids[:20]) if summary.relevant_event_ids else "None"
    if len(summary.relevant_event_ids) > 20:
        ev_ids_txt += f" ... (+{len(summary.relevant_event_ids) - 20} more)"
    frames_txt = (
        ", ".join(str(f) for f in summary.relevant_frame_numbers[:25])
        if summary.relevant_frame_numbers
        else "None"
    )
    if len(summary.relevant_frame_numbers) > 25:
        frames_txt += f" ... (+{len(summary.relevant_frame_numbers) - 25} more)"

    st.caption(f"**Relevant Event IDs:** `{ev_ids_txt}`  \n**Relevant Frame Numbers:** `{frames_txt}`")

    p1, p2, p3 = st.columns(3)
    with p1:
        st.markdown(
            f"""
            <div class="vd-card">
                <div class="vd-kpi-label">1. Model Detections</div>
                <div style="font-size:0.83rem;color:#334155;">{html.escape(summary.model_detections_note)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p2:
        st.markdown(
            f"""
            <div class="vd-card">
                <div class="vd-kpi-label">2. Rule-Generated Events</div>
                <div style="font-size:0.83rem;color:#334155;">{html.escape(summary.rule_events_note)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p3:
        st.markdown(
            f"""
            <div class="vd-card">
                <div class="vd-kpi-label">3. Simulated Demo-Zone Context</div>
                <div style="font-size:0.83rem;color:#334155;">{html.escape(summary.simulated_zone_note)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if summary.evidence:
        with st.expander("Detailed Technical Evidence (SQLite Aggregate Metrics)", expanded=False):
            ev_meta = summary.evidence
            st.json(
                {
                    "sequence_id": ev_meta.get("sequence_id"),
                    "sampled_frames_count": ev_meta.get("sampled_frames_count"),
                    "frame_range": ev_meta.get("frame_range"),
                    "total_detections": ev_meta.get("total_detections"),
                    "unique_track_count": ev_meta.get("unique_track_count"),
                    "overall_confidence": ev_meta.get("overall_confidence"),
                    "event_counts_by_type": ev_meta.get("event_counts_by_type"),
                    "class_counts": ev_meta.get("class_counts"),
                }
            )
