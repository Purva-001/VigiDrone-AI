"""Drone telemetry simulation and processing for VigiDrone AI."""

from telemetry.simulator import (
    SCENARIO_DESCRIPTIONS,
    TelemetryScenario,
    generate_all_scenarios,
    generate_telemetry_scenario,
)
from telemetry.telemetry_processor import (
    analyze_telemetry_anomalies,
    seed_simulated_telemetry,
    store_telemetry_records,
    telemetry_import_hash,
)

__all__ = [
    "SCENARIO_DESCRIPTIONS",
    "TelemetryScenario",
    "analyze_telemetry_anomalies",
    "generate_all_scenarios",
    "generate_telemetry_scenario",
    "seed_simulated_telemetry",
    "store_telemetry_records",
    "telemetry_import_hash",
]
