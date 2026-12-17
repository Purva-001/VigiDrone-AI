"""Simulated drone telemetry generator for VigiDrone AI.

All generated records strictly use source='simulated'. Simulated GPS
coordinates are synthetic demo coordinates and are never associated with
real VisDrone footage locations.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Literal

from models.schemas import TelemetryRecord

TelemetryScenario = Literal[
    "normal_flight",
    "low_battery",
    "low_altitude",
    "telemetry_interruption",
    "delayed_telemetry",
]

SCENARIO_DESCRIPTIONS: dict[str, str] = {
    "normal_flight": "Nominal simulated patrol flight with healthy battery, safe altitude and 1s cadence.",
    "low_battery": "Simulated battery depletion dropping below the 20% safety threshold.",
    "low_altitude": "Simulated altitude drop below the 8.0m minimum safety clearance.",
    "telemetry_interruption": "Simulated 14-second telemetry link dropout exceeding timeout threshold.",
    "delayed_telemetry": "Simulated packet delivery delay exceeding latency threshold.",
}

# Fixed synthetic base timestamp & coordinates (never tied to VisDrone locations)
_BASE_EPOCH = datetime(2026, 1, 15, 9, 0, 0, tzinfo=timezone.utc)
_SCENARIO_OFFSETS_MIN: dict[str, int] = {
    "normal_flight": 0,
    "low_battery": 10,
    "low_altitude": 20,
    "telemetry_interruption": 30,
    "delayed_telemetry": 40,
}


def generate_telemetry_scenario(
    scenario: TelemetryScenario = "normal_flight",
    *,
    samples: int = 12,
    start_time: datetime | None = None,
) -> list[TelemetryRecord]:
    """Generate deterministic simulated telemetry samples for one named scenario."""
    if scenario not in SCENARIO_DESCRIPTIONS:
        raise ValueError(f"Unknown simulated telemetry scenario: {scenario}")

    origin = start_time or (_BASE_EPOCH + timedelta(minutes=_SCENARIO_OFFSETS_MIN[scenario]))
    records: list[TelemetryRecord] = []
    current_ts = origin

    for idx in range(samples):
        # Synthetic circular patrol path (explicitly simulated)
        lat = round(37.4000 + 0.00015 * idx, 6)
        lon = round(-122.0500 + 0.00012 * (idx % 6), 6)
        alt = 42.0 - 0.2 * (idx % 4)
        speed = 6.5 + 0.3 * (idx % 3)
        battery = max(10.0, 92.0 - idx * 0.7)
        status = "nominal"
        latency = 0.25

        if scenario == "low_battery":
            battery = round(max(11.0, 29.0 - idx * 1.6), 2)
            if battery < 20.0:
                status = "low_battery_warning"
        elif scenario == "low_altitude":
            if 4 <= idx <= 8:
                alt = round(9.0 - (idx - 3) * 0.9, 2)  # drops to 4.5m
                if alt < 8.0:
                    status = "low_altitude_warning"
        elif scenario == "telemetry_interruption":
            if idx == 5:
                # 14-second telemetry gap (exceeds default 5s timeout)
                current_ts = current_ts + timedelta(seconds=14)
                status = "link_restored_after_gap"
            elif idx == 4:
                status = "signal_degrading"
        elif scenario == "delayed_telemetry":
            if 5 <= idx <= 8:
                latency = round(6.5 + (idx - 5) * 0.8, 2)
                status = "delayed_packet"

        if not (scenario == "telemetry_interruption" and idx == 5):
            if idx > 0:
                current_ts = current_ts + timedelta(seconds=1)

        records.append(
            TelemetryRecord(
                timestamp=current_ts,
                latitude=lat,
                longitude=lon,
                altitude_m=round(alt, 2),
                speed_mps=round(speed, 2),
                battery_percent=round(battery, 2),
                drone_status=status,
                scenario=scenario,
                latency_seconds=latency,
                source="simulated",
            )
        )

    return records


def generate_all_scenarios() -> list[TelemetryRecord]:
    """Generate deterministic simulated telemetry across all five supported scenarios."""
    all_records: list[TelemetryRecord] = []
    for scenario in (
        "normal_flight",
        "low_battery",
        "low_altitude",
        "telemetry_interruption",
        "delayed_telemetry",
    ):
        all_records.extend(generate_telemetry_scenario(scenario))
    return all_records
