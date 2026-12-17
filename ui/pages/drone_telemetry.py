"""Page 4: Drone Telemetry for VigiDrone AI."""

from __future__ import annotations

import html

import altair as alt
import pandas as pd
import streamlit as st

from agent.alert_engine import evaluate_all_alerts
from config.settings import Settings
from services.query_engine import QueryEngine
from telemetry.simulator import SCENARIO_DESCRIPTIONS
from telemetry.telemetry_processor import analyze_telemetry_anomalies, seed_simulated_telemetry
from ui.theme import render_kpi_card, render_page_header, severity_badge_html


def render_drone_telemetry(query_engine: QueryEngine, settings: Settings) -> None:
    """Render simulated drone telemetry monitoring, charts, and anomaly detection."""
    render_page_header(
        "Drone Telemetry",
        "Flight health monitoring across simulated telemetry scenarios, threshold alerts, and link-delay diagnostics.",
        badge_text="SIMULATED TELEMETRY ONLY",
    )

    st.markdown(
        """
        <div class="vd-sim-banner">
            <strong>SIMULATED DATA NOTICE:</strong> All records on this page carry <code>source="simulated"</code>.
            Simulated GPS coordinates (synthetic patrol path) are never associated with actual VisDrone2019-VID video locations.
        </div>
        """,
        unsafe_allow_html=True,
    )

    scen_col, btn_col = st.columns([3, 1])
    with scen_col:
        scenario_options = ["All Scenarios", *SCENARIO_DESCRIPTIONS.keys()]
        selected_scen = st.selectbox("Simulated Flight Scenario", options=scenario_options, key="dt_scenario")
    with btn_col:
        st.markdown("<div style='height:1.7rem;'></div>", unsafe_allow_html=True)
        if st.button("Verify / Re-seed Telemetry", use_container_width=True, key="dt_reseed"):
            seed_simulated_telemetry(db_path=query_engine.db_path, settings=settings)
            evaluate_all_alerts(db_path=query_engine.db_path, settings=settings)
            st.rerun()

    if selected_scen != "All Scenarios":
        st.caption(f"**Scenario profile:** {SCENARIO_DESCRIPTIONS[selected_scen]}")

    scen_arg = None if selected_scen == "All Scenarios" else selected_scen
    rows = query_engine.query_telemetry(scenario=scen_arg, limit=500)
    if not rows:
        st.warning("No simulated telemetry records found. Click 'Verify / Re-seed Telemetry' to populate.")
        return

    df = pd.DataFrame(rows)
    df["timestamp_dt"] = pd.to_datetime(df["timestamp"])
    latest = rows[-1]
    min_bat = float(df["battery_percent"].min())
    min_alt = float(df["altitude_m"].min())
    avg_spd = float(df["speed_mps"].mean())

    anomalies = analyze_telemetry_anomalies(
        rows,
        low_battery_percent=settings.low_battery_percent,
        low_altitude_m=settings.low_altitude_m,
        timeout_seconds=settings.telemetry_timeout_seconds,
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Battery (Latest / Min)", f"{latest['battery_percent']:.1f}%", f"Min: {min_bat:.1f}% (threshold < {settings.low_battery_percent:.0f}%)")
    with k2:
        render_kpi_card("Altitude (Latest / Min)", f"{latest['altitude_m']:.1f} m", f"Min: {min_alt:.1f} m (threshold < {settings.low_altitude_m:.0f}m)")
    with k3:
        render_kpi_card("Speed (Latest / Avg)", f"{latest['speed_mps']:.1f} m/s", f"Avg: {avg_spd:.1f} m/s")
    with k4:
        render_kpi_card(
            "Simulated GPS",
            f"{latest['latitude']:.4f}, {latest['longitude']:.4f}",
            "Synthetic coordinates (simulated)",
        )
    with k5:
        render_kpi_card(
            "Flight Status",
            str(latest.get("drone_status") or "nominal"),
            f"{len(anomalies['telemetry_interruption'])} gaps | {len(anomalies['delayed_telemetry'])} delayed",
        )

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    # Telemetry charts
    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("#### Simulated Battery (%) Over Time")
        bat_chart = (
            alt.Chart(df)
            .mark_line(point=True)
            .encode(
                x=alt.X("timestamp_dt:T", title="Timestamp (Simulated UTC)"),
                y=alt.Y("battery_percent:Q", title="Battery (%)", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color("scenario:N", title="Scenario"),
                tooltip=["timestamp:N", "scenario:N", "battery_percent:Q", "drone_status:N"],
            )
            .properties(height=250)
        )
        bat_rule = alt.Chart(pd.DataFrame({"y": [settings.low_battery_percent]})).mark_rule(
            color="#DC2626", strokeDash=[4, 4]
        ).encode(y="y:Q")
        st.altair_chart((bat_chart + bat_rule).configure_view(strokeWidth=0), use_container_width=True)

    with c_right:
        st.markdown("#### Simulated Altitude (m) Over Time")
        alt_chart = (
            alt.Chart(df)
            .mark_line(point=True)
            .encode(
                x=alt.X("timestamp_dt:T", title="Timestamp (Simulated UTC)"),
                y=alt.Y("altitude_m:Q", title="Altitude (m)"),
                color=alt.Color("scenario:N", title="Scenario"),
                tooltip=["timestamp:N", "scenario:N", "altitude_m:Q", "drone_status:N"],
            )
            .properties(height=250)
        )
        alt_rule = alt.Chart(pd.DataFrame({"y": [settings.low_altitude_m]})).mark_rule(
            color="#D97706", strokeDash=[4, 4]
        ).encode(y="y:Q")
        st.altair_chart((alt_chart + alt_rule).configure_view(strokeWidth=0), use_container_width=True)

    # Latency & Interruption chart + Alerts
    l_col, r_col = st.columns([3, 2])
    with l_col:
        st.markdown("#### Packet Latency (s) & Link Health")
        lat_chart = (
            alt.Chart(df)
            .mark_bar()
            .encode(
                x=alt.X("timestamp_dt:T", title="Timestamp (Simulated UTC)"),
                y=alt.Y("latency_seconds:Q", title="Packet Latency (s)"),
                color=alt.Color("scenario:N", title="Scenario"),
                tooltip=["timestamp:N", "scenario:N", "latency_seconds:Q", "drone_status:N"],
            )
            .properties(height=230)
        )
        lat_rule = alt.Chart(pd.DataFrame({"y": [settings.telemetry_timeout_seconds]})).mark_rule(
            color="#DC2626", strokeDash=[4, 4]
        ).encode(y="y:Q")
        st.altair_chart((lat_chart + lat_rule).configure_view(strokeWidth=0), use_container_width=True)

    with r_col:
        st.markdown("#### Simulated Telemetry Alerts")
        tel_alerts = query_engine.query_alerts(category="telemetry", limit=20)
        if not tel_alerts:
            st.info("No simulated telemetry alerts triggered.")
        else:
            for al in tel_alerts:
                st.markdown(
                    f"""
                    <div class="vd-card">
                        <div style="margin-bottom:0.25rem;">{severity_badge_html(al['severity'])}<span class="vd-badge vd-badge-sim">SIMULATED</span></div>
                        <div><strong>{html.escape(al['alert_id'])}</strong> &middot; <code>{html.escape(al['event_type'])}</code></div>
                        <div style="font-size:0.83rem;color:#334155;margin-top:0.25rem;">{html.escape(al['explanation'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    if anomalies["telemetry_interruption"]:
        st.markdown("#### Detected Telemetry Interruptions")
        st.dataframe(
            pd.DataFrame(anomalies["telemetry_interruption"])[
                ["scenario", "previous_timestamp", "timestamp", "gap_seconds", "drone_status", "source"]
            ],
            hide_index=True,
            use_container_width=True,
        )

    with st.expander("View Raw Simulated Telemetry Samples"):
        st.dataframe(
            df[
                [
                    "id",
                    "scenario",
                    "timestamp",
                    "latitude",
                    "longitude",
                    "altitude_m",
                    "speed_mps",
                    "battery_percent",
                    "latency_seconds",
                    "drone_status",
                    "source",
                ]
            ],
            hide_index=True,
            use_container_width=True,
        )
