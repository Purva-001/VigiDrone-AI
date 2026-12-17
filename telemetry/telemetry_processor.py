"""Telemetry validation, persistence and anomaly detection for VigiDrone AI."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional

from config.settings import Settings, get_settings
from database.db import connection_scope, initialize_database
from models.schemas import ImportSummary, TelemetryRecord
from telemetry.simulator import TelemetryScenario, generate_all_scenarios, generate_telemetry_scenario

LOGGER = logging.getLogger("vigidrone.telemetry.processor")


def telemetry_import_hash(record: TelemetryRecord) -> str:
    """Stable SHA-256 hash for idempotent telemetry insertion."""
    payload = {
        "timestamp": record.timestamp.isoformat(),
        "latitude": record.latitude,
        "longitude": record.longitude,
        "altitude_m": record.altitude_m,
        "speed_mps": record.speed_mps,
        "battery_percent": record.battery_percent,
        "drone_status": record.drone_status,
        "scenario": record.scenario,
        "latency_seconds": record.latency_seconds,
        "source": record.source,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def store_telemetry_records(
    records: Iterable[TelemetryRecord],
    *,
    source_label: str = "simulated_generator",
    db_path: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> ImportSummary:
    """Persist validated TelemetryRecord items idempotently into SQLite."""
    resolved_settings = settings or get_settings()
    initialize_database(db_path=db_path, settings=resolved_settings)

    summary = ImportSummary(source_file=source_label, import_type="telemetry_simulated")
    with connection_scope(db_path=db_path, settings=resolved_settings) as connection:
        existing_hashes = {
            row["import_hash"]
            for row in connection.execute("SELECT import_hash FROM telemetry;").fetchall()
        }
        for rec in records:
            summary.records_read += 1
            validated = TelemetryRecord.model_validate(rec)
            imp_hash = telemetry_import_hash(validated)
            if imp_hash in existing_hashes:
                summary.records_skipped_duplicate += 1
                continue

            raw_json = validated.raw_json or validated.model_dump_json()
            connection.execute(
                """
                INSERT INTO telemetry (
                    timestamp, latitude, longitude, altitude_m, speed_mps,
                    battery_percent, drone_status, scenario, sequence_id,
                    latency_seconds, source, import_hash, raw_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    validated.timestamp.isoformat(),
                    validated.latitude,
                    validated.longitude,
                    validated.altitude_m,
                    validated.speed_mps,
                    validated.battery_percent,
                    validated.drone_status,
                    validated.scenario,
                    validated.sequence_id,
                    validated.latency_seconds,
                    validated.source,
                    imp_hash,
                    raw_json,
                ),
            )
            existing_hashes.add(imp_hash)
            summary.records_imported += 1

        connection.execute(
            """
            INSERT INTO import_batches (
                import_type, source_file, records_read, records_imported,
                records_skipped_duplicate, records_rejected, summary_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (
                summary.import_type,
                summary.source_file,
                summary.records_read,
                summary.records_imported,
                summary.records_skipped_duplicate,
                summary.records_rejected,
                summary.model_dump_json(),
            ),
        )
    return summary


def seed_simulated_telemetry(
    scenario: Optional[TelemetryScenario] = None,
    *,
    db_path: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> ImportSummary:
    """Generate and persist either one simulated telemetry scenario or all five."""
    if scenario is None:
        records = generate_all_scenarios()
        label = "simulated_all_5_scenarios"
    else:
        records = generate_telemetry_scenario(scenario)
        label = f"simulated_{scenario}"
    return store_telemetry_records(records, source_label=label, db_path=db_path, settings=settings)


def analyze_telemetry_anomalies(
    rows: list[dict[str, Any]],
    *,
    low_battery_percent: float = 20.0,
    low_altitude_m: float = 8.0,
    timeout_seconds: float = 5.0,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministically detect low battery, low altitude, interruptions, and delayed packets."""
    low_battery_hits: list[dict[str, Any]] = []
    low_altitude_hits: list[dict[str, Any]] = []
    interruption_hits: list[dict[str, Any]] = []
    delayed_hits: list[dict[str, Any]] = []

    # Group by scenario so gaps are measured within each continuous flight stream
    by_scenario: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        scen = row.get("scenario") or "default"
        by_scenario.setdefault(scen, []).append(row)

    for scen, scen_rows in by_scenario.items():
        scen_rows.sort(key=lambda r: str(r["timestamp"]))
        prev_dt: Optional[datetime] = None
        for row in scen_rows:
            bat = row.get("battery_percent")
            if bat is not None and float(bat) < low_battery_percent:
                low_battery_hits.append(row)

            alt = row.get("altitude_m")
            if alt is not None and float(alt) < low_altitude_m:
                low_altitude_hits.append(row)

            lat_sec = row.get("latency_seconds")
            if (lat_sec is not None and float(lat_sec) > timeout_seconds) or (
                row.get("drone_status") == "delayed_packet"
            ):
                delayed_hits.append(row)

            ts_str = str(row["timestamp"])
            cur_dt = datetime.fromisoformat(ts_str)
            if prev_dt is not None:
                gap = (cur_dt - prev_dt).total_seconds()
                if gap > timeout_seconds:
                    interruption_hits.append(
                        {
                            **row,
                            "gap_seconds": round(gap, 2),
                            "previous_timestamp": prev_dt.isoformat(),
                        }
                    )
            prev_dt = cur_dt

    return {
        "low_battery": low_battery_hits,
        "low_altitude": low_altitude_hits,
        "telemetry_interruption": interruption_hits,
        "delayed_telemetry": delayed_hits,
    }
