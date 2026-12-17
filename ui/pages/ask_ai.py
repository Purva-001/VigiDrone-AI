"""Page 6: Ask VigiDrone AI conversational analyst interface."""

from __future__ import annotations

import streamlit as st

from agent.analyst import AnalystResponse, VigiDroneAnalyst
from config.settings import Settings
from services.gemini_service import GeminiService
from ui.theme import render_page_header

SUGGESTED_QUERIES = [
    "Show all truck detections.",
    "Show all vehicle events.",
    "Explain EVT-00001.",
    "Explain TEL-DELAY-0001.",
    "Show potential person loitering events.",
    "Show the history of track 214 in sequence uav0000009_03358_v.",
    "Show detections in frame 106 of uav0000009_03358_v.",
    "Show open high-severity alerts.",
]


def _render_response_card(resp: AnalystResponse) -> None:
    with st.chat_message("assistant"):
        if resp.used_gemini:
            st.caption("Engine: **Gemini Grounded Explanation** (backed by SQLite evidence)")
        else:
            reason = resp.fallback_reason or "Deterministic SQLite Reasoning"
            st.caption(f"Engine: **Deterministic Grounded Fallback** ({reason})")

        st.markdown(resp.answer)

        # Evidence & provenance separation
        with st.expander("Evidence Provenance, References & Executed Tools", expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Observed / Model Facts**")
                if resp.observed_facts:
                    for item in resp.observed_facts:
                        st.markdown(f"- {item}")
                else:
                    st.caption("None directly applicable.")

                st.markdown("**Simulated Context**")
                if resp.simulated_context:
                    for item in resp.simulated_context:
                        st.markdown(f"- {item}")
                else:
                    st.caption("None.")
            with c2:
                st.markdown("**Analytical Inferences**")
                if resp.inferences:
                    for item in resp.inferences:
                        st.markdown(f"- {item}")
                else:
                    st.caption("None.")

                st.markdown("**Database Evidence References**")
                st.json(resp.evidence_refs)

            st.markdown(f"**Executed Query Tools:** `{', '.join(resp.tool_calls)}`")


def render_ask_ai(settings: Settings) -> None:
    """Render the conversational Ask VigiDrone AI interface."""
    render_page_header(
        "Ask VigiDrone AI",
        "Evidence-grounded drone security analyst. Every response cites real SQLite detections, tracks, events, or simulated telemetry.",
        badge_text="TOOL-ROUTED AGENTIC ANALYST",
    )

    if "analyst_instance" not in st.session_state:
        st.session_state.analyst_instance = VigiDroneAnalyst(settings=settings)
    analyst: VigiDroneAnalyst = st.session_state.analyst_instance

    gemini = GeminiService(settings=settings)
    top_l, top_r = st.columns([3, 1])
    with top_l:
        if gemini.is_configured:
            st.success(
                f"Gemini configured (`{gemini.key_count}` key(s) via `{gemini.key_source}`, model `{settings.gemini_model}`). "
                "Responses use Gemini over retrieved SQLite evidence with automatic key rotation & deterministic fallback."
            )
        else:
            st.info("`GEMINI_API_KEYS` / `GEMINI_API_KEY` not set — running in **Deterministic Grounded Fallback** mode over live SQLite records.")
    with top_r:
        use_gemini = st.checkbox("Use Gemini when configured", value=gemini.is_configured, key="ai_use_gemini")
        if st.button("Clear Conversation", key="ai_clear", use_container_width=True):
            analyst.history.clear()
            st.rerun()

    st.markdown("#### Suggested Analyst Queries")
    cols = st.columns(4)
    queued_prompt: str | None = None
    for idx, query_text in enumerate(SUGGESTED_QUERIES):
        with cols[idx % 4]:
            if st.button(query_text, key=f"ai_suggest_{idx}", use_container_width=True):
                queued_prompt = query_text

    st.divider()

    # Render conversation history
    for turn in analyst.history:
        with st.chat_message("user"):
            st.markdown(turn.question)
        _render_response_card(turn)

    user_input = st.chat_input("Ask VigiDrone AI about detections, events, tracks, frames, or alerts...")
    active_question = queued_prompt or user_input

    if active_question:
        with st.chat_message("user"):
            st.markdown(active_question)
        with st.spinner("Retrieving SQLite evidence and synthesizing explanation..."):
            try:
                response = analyst.ask(active_question, use_gemini=use_gemini)
                _render_response_card(response)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Analyst error while querying database: {exc}")
