"""Page 5: Frame Explorer for VigiDrone AI."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import Settings
from services.query_engine import QueryEngine
from ui.theme import render_kpi_card, render_page_header
from vision.frame_processor import expected_relative_frame_path, render_frame_overlay


def _set_fe_frame(frame_num: int, frames: list[int]) -> None:
    if frame_num in frames:
        idx = frames.index(frame_num)
    else:
        idx = min(range(len(frames)), key=lambda i: abs(frames[i] - frame_num))
    st.session_state.fe_frame_idx = idx
    st.session_state.fe_frame_select = frames[idx]
    st.session_state.fe_jump_num = frames[idx]


def _on_fe_jump(frames: list[int]) -> None:
    target = int(st.session_state.get("fe_jump_num", frames[0]))
    _set_fe_frame(target, frames)


def _on_fe_select(frames: list[int]) -> None:
    chosen = int(st.session_state.get("fe_frame_select", frames[0]))
    _set_fe_frame(chosen, frames)


def _step_fe_frame(delta: int, frames: list[int]) -> None:
    cur = int(st.session_state.get("fe_frame_idx", 0))
    nxt = max(0, min(len(frames) - 1, cur + delta))
    _set_fe_frame(frames[nxt], frames)


def render_frame_explorer(query_engine: QueryEngine, settings: Settings) -> None:
    """Render searchable frame-by-frame explorer with original images and detection overlays."""
    render_page_header(
        "Frame Explorer",
        "Search any sequence and frame number to inspect original VisDrone frames with stored YOLO11n + ByteTrack B2 overlays.",
        badge_text="FRAME-LEVEL INSPECTION",
    )

    sequences = query_engine.list_sequences()
    if not sequences:
        st.warning("No sequences loaded in SQLite.")
        return

    c1, c2, c3, c4 = st.columns([3, 2, 2, 2])
    with c1:
        seq_id = st.selectbox("Sequence", options=sequences, key="fe_seq")
    frames = query_engine.list_sequence_frames(seq_id)
    if not frames:
        st.info("No sampled frames in this sequence.")
        return

    if st.session_state.get("fe_last_seq") != seq_id or "fe_frame_idx" not in st.session_state:
        st.session_state.fe_last_seq = seq_id
        _set_fe_frame(frames[0], frames)

    idx = max(0, min(int(st.session_state.fe_frame_idx), len(frames) - 1))
    if st.session_state.get("fe_frame_select") not in frames:
        _set_fe_frame(frames[idx], frames)

    with c2:
        st.number_input(
            "Jump to Frame #",
            min_value=int(min(frames)),
            max_value=int(max(frames)),
            step=5,
            key="fe_jump_num",
            on_change=_on_fe_jump,
            args=(frames,),
        )
    with c3:
        min_conf = st.slider("Confidence >=", 0.05, 0.95, 0.05, 0.05, key="fe_conf")
    with c4:
        show_zones = st.checkbox("Show Simulated Demo Zone", value=True, key="fe_zone")

    b_prev, b_select, b_next = st.columns([1, 4, 1])
    with b_prev:
        st.button(
            "◀ Previous",
            key="fe_prev",
            use_container_width=True,
            disabled=(idx <= 0),
            on_click=_step_fe_frame,
            args=(-1, frames),
        )
    with b_next:
        st.button(
            "Next ▶",
            key="fe_next",
            use_container_width=True,
            disabled=(idx >= len(frames) - 1),
            on_click=_step_fe_frame,
            args=(1, frames),
        )
    with b_select:
        selected_frame = st.selectbox(
            "Sampled Frame Number",
            options=frames,
            key="fe_frame_select",
            on_change=_on_fe_select,
            args=(frames,),
        )

    details = query_engine.get_frame_details(seq_id, int(selected_frame))
    dets = [d for d in details["detections"] if (d.get("confidence") or 0.0) >= min_conf]
    rendered = render_frame_overlay(
        seq_id,
        int(selected_frame),
        dets,
        settings=settings,
        show_zones=show_zones,
        db_media_path=(details["frame"] or {}).get("media_path"),
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Sequence & Frame", f"{seq_id}", f"Frame #{selected_frame} ({len(frames)} sampled)")
    with k2:
        render_kpi_card("Image Dimensions", f"{rendered.width} × {rendered.height} px", "Original aspect ratio")
    with k3:
        unique_tracks = len({d["track_id"] for d in dets if d.get("track_id") is not None})
        render_kpi_card("Detections Shown", str(len(dets)), f"of {len(details['detections'])} total | {unique_tracks} tracks")
    with k4:
        render_kpi_card(
            "Frame Asset",
            "Original JPG Loaded" if rendered.image_found else "Missing on Disk",
            rendered.relative_image_path or expected_relative_frame_path(seq_id, int(selected_frame)),
        )

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

    img_col, tbl_col = st.columns([3, 2])
    with img_col:
        if not rendered.image_found:
            st.warning(
                f"Original image missing at `{expected_relative_frame_path(seq_id, int(selected_frame))}`. "
                "Showing stored detection geometry view only."
            )
        st.image(
            rendered.image_rgb,
            caption=(
                f"{seq_id} — Frame {selected_frame} ({rendered.width}×{rendered.height} px) | "
                f"{rendered.relative_image_path or 'geometry fallback'}"
            ),
            use_container_width=True,
        )
    with tbl_col:
        st.markdown("#### Detected Objects")
        if dets:
            df = pd.DataFrame(
                [
                    {
                        "track_id": d.get("track_id"),
                        "object_class": d["object_class"],
                        "confidence": round(float(d.get("confidence") or 0.0), 4),
                        "bbox": f"[{d['bbox_x1']:.0f}, {d['bbox_y1']:.0f}, {d['bbox_x2']:.0f}, {d['bbox_y2']:.0f}]",
                        "source": d["source"],
                    }
                    for d in dets
                ]
            )
            st.dataframe(df, hide_index=True, use_container_width=True, height=420)
        else:
            st.info("Zero detections stored in this sampled frame at the current confidence filter (original image displayed).")
