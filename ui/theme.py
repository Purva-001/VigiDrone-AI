"""Enterprise light-theme styling and reusable UI components for VigiDrone AI."""

from __future__ import annotations

import html
import streamlit as st


CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
    }
    .vd-header {
        background: linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 100%);
        border: 1px solid #DBEAFE;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
    }
    .vd-header-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .vd-header-sub {
        font-size: 0.95rem;
        color: #475569;
        margin-top: 0.25rem;
    }
    .vd-kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        height: 100%;
    }
    .vd-kpi-label {
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.35rem;
    }
    .vd-kpi-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.15;
    }
    .vd-kpi-delta {
        font-size: 0.8rem;
        color: #1D4ED8;
        margin-top: 0.35rem;
        font-weight: 500;
    }
    .vd-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    .vd-badge {
        display: inline-block;
        padding: 0.16rem 0.55rem;
        border-radius: 9999px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        margin-right: 0.35rem;
    }
    .vd-badge-high { background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }
    .vd-badge-medium { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
    .vd-badge-low { background: #F0FDF4; color: #15803D; border: 1px solid #BBF7D0; }
    .vd-badge-info { background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE; }
    .vd-badge-sim { background: #F5F3FF; color: #6D28D9; border: 1px solid #DDD6FE; }
    .vd-badge-open { background: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }
    .vd-badge-ack { background: #EFF6FF; color: #1E40AF; border: 1px solid #BFDBFE; }
    .vd-badge-res { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
    .vd-sim-banner {
        background: #F5F3FF;
        border: 1px solid #DDD6FE;
        border-left: 4px solid #7C3AED;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        color: #4C1D95;
        font-size: 0.88rem;
        margin-bottom: 1rem;
    }
    .vd-prov-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-bottom: 1rem;
    }
</style>
"""


def inject_theme() -> None:
    """Inject custom enterprise light-theme CSS."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str, badge_text: str = "") -> None:
    """Render a clean light-theme page header."""
    badge_html = (
        f'<span class="vd-badge vd-badge-info">{html.escape(badge_text)}</span>'
        if badge_text
        else ""
    )
    st.markdown(
        f"""
        <div class="vd-header">
            <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:0.5rem;">
                <div>
                    <div class="vd-header-title">{html.escape(title)}</div>
                    <div class="vd-header-sub">{html.escape(subtitle)}</div>
                </div>
                <div>{badge_html}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sublabel: str = "") -> None:
    """Render one KPI metric card."""
    sub_html = f'<div class="vd-kpi-delta">{html.escape(sublabel)}</div>' if sublabel else ""
    st.markdown(
        f"""
        <div class="vd-kpi-card">
            <div class="vd-kpi-label">{html.escape(label)}</div>
            <div class="vd-kpi-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def severity_badge_html(severity: str) -> str:
    sev = (severity or "info").lower()
    cls = {
        "critical": "vd-badge-high",
        "high": "vd-badge-high",
        "medium": "vd-badge-medium",
        "low": "vd-badge-low",
    }.get(sev, "vd-badge-info")
    return f'<span class="vd-badge {cls}">{html.escape(sev.upper())}</span>'


def status_badge_html(status: str) -> str:
    st_val = (status or "open").lower()
    cls = {
        "open": "vd-badge-open",
        "acknowledged": "vd-badge-ack",
        "resolved": "vd-badge-res",
    }.get(st_val, "vd-badge-info")
    return f'<span class="vd-badge {cls}">{html.escape(st_val.upper())}</span>'


def render_provenance_legend() -> None:
    """Render explicit data-honesty provenance pills."""
    st.markdown(
        """
        <div class="vd-prov-bar">
            <span class="vd-badge vd-badge-info">1. VisDrone2019-VID Video Sequences</span>
            <span class="vd-badge vd-badge-low">2. YOLO11n + ByteTrack B2 Predictions</span>
            <span class="vd-badge vd-badge-sim">3. Simulated Telemetry (source='simulated')</span>
            <span class="vd-badge vd-badge-medium">4. Simulated Demo Zones (image coords)</span>
            <span class="vd-badge vd-badge-info">5. Grounded Agent Inferences</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
