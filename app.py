
"""VigiDrone AI Streamlit application entry point."""

from __future__ import annotations

import logging

import streamlit as st

from config.settings import get_settings
from services.bootstrap import bootstrap_database
from services.query_engine import QueryEngine
from ui.pages.alert_centre import render_alert_centre
from ui.pages.ask_ai import render_ask_ai
from ui.pages.command_centre import render_command_centre
from ui.pages.drone_telemetry import render_drone_telemetry
from ui.pages.frame_explorer import render_frame_explorer
from ui.pages.video_analysis import render_video_analysis
from ui.theme import inject_theme

logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger("vigidrone.app")

PAGES = [
    "Command Centre",
    "Video Analysis",
    "Alert Centre",
    "Drone Telemetry",
    "Frame Explorer",
    "Ask VigiDrone AI",
]


@st.cache_resource(show_spinner="Initializing VigiDrone AI database...")
def _ensure_ready() -> None:
    """Ensure SQLite database is initialized and seeded idempotently on first launch."""
    settings = get_settings()
    qe = QueryEngine(settings=settings)
    try:
        overview = qe.get_overview_metrics()
        if (
            overview["total_detections"] == 0
            or overview["total_events"] == 0
            or overview["total_telemetry"] == 0
        ):
            bootstrap_database(settings=settings)
    except Exception:
        bootstrap_database(settings=settings)


def _sync_streamlit_secrets(settings) -> None:
    """Sync optional runtime overrides from Streamlit secrets."""
    try:
        if not settings.visdrone_frames_base_url:
            base_url = str(
                st.secrets.get("VISDRONE_FRAMES_BASE_URL", "")
            ).strip()

            if base_url:
                settings.visdrone_frames_base_url = base_url

        if not settings.hf_token:
            hf_token = str(
                st.secrets.get("HF_TOKEN", "")
            ).strip()

            if hf_token:
                settings.hf_token = hf_token

    except Exception as exc:
        LOGGER.debug(
            "Optional Streamlit secrets unavailable: %s",
            type(exc).__name__,
        )


def main() -> None:
    """Launch the VigiDrone AI six-page operations platform."""
    settings = get_settings()

    st.set_page_config(
        page_title=f"{settings.application_name} — {settings.application_subtitle}",
        page_icon="◈",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_theme()
    _sync_streamlit_secrets(settings)
    _ensure_ready()

    query_engine = QueryEngine(settings=settings)
    overview = query_engine.get_overview_metrics()

    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding:0.4rem 0 0.75rem 0;border-bottom:1px solid #E2E8F0;margin-bottom:0.9rem;">
                <div style="font-size:1.35rem;font-weight:800;color:#0F172A;letter-spacing:-0.02em;">◈ {settings.application_name}</div>
                <div style="font-size:0.84rem;font-weight:600;color:#1D4ED8;">{settings.application_subtitle}</div>
                <div style="font-size:0.78rem;color:#64748B;margin-top:0.2rem;">{settings.application_tagline}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Operations Navigation",
            options=PAGES,
            index=0,
            key="nav_page",
        )

        st.divider()
        st.markdown("**Live Database Snapshot**")
        st.caption(
            f"Sequences: **{overview['total_sequences']}**  \n"
            f"Sampled Frames: **{overview['total_frames']:,}**  \n"
            f"Detections: **{overview['total_detections']:,}**  \n"
            f"Tracks: **{overview['total_tracks']:,}**  \n"
            f"Events: **{overview['total_events']:,}**  \n"
            f"Open Alerts: **{overview['open_alerts']:,}**"
        )

        st.caption("Model: `YOLO11n + ByteTrack B2` (conf 0.05, imgsz 960, step 5)")

        if settings.application_mode.lower() == "demo":
            st.info(
                "Demo mode active. Simulated telemetry & zones are explicitly labelled."
            )

    if selected_page == "Command Centre":
        render_command_centre(query_engine, settings)

    elif selected_page == "Video Analysis":
        render_video_analysis(query_engine, settings)

    elif selected_page == "Alert Centre":
        render_alert_centre(query_engine, settings)

    elif selected_page == "Drone Telemetry":
        render_drone_telemetry(query_engine, settings)

    elif selected_page == "Frame Explorer":
        render_frame_explorer(query_engine, settings)

    elif selected_page == "Ask VigiDrone AI":
        render_ask_ai(settings)


if __name__ == "__main__":
    main()
