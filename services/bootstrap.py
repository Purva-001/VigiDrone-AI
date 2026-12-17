"""Idempotent database bootstrap pipeline for VigiDrone AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from agent.alert_engine import evaluate_all_alerts
from agent.context_manager import rebuild_temporal_context
from config.settings import Settings, get_settings
from database.db import initialize_database
from telemetry.telemetry_processor import seed_simulated_telemetry
from vision.importer import import_all_defaults


def bootstrap_database(
    *,
    db_path: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> dict[str, Any]:
    """Initialize DB, import VisDrone exports, build track memory, seed telemetry & evaluate alerts."""
    resolved_settings = settings or get_settings()
    initialize_database(db_path=db_path, settings=resolved_settings)
    import_report = import_all_defaults(db_path=db_path, settings=resolved_settings)
    context_report = rebuild_temporal_context(db_path=db_path, settings=resolved_settings)
    telemetry_report = seed_simulated_telemetry(db_path=db_path, settings=resolved_settings)
    alerts_report = evaluate_all_alerts(db_path=db_path, settings=resolved_settings)
    return {
        "imports": import_report,
        "temporal_context": context_report,
        "telemetry": telemetry_report.model_dump(),
        "alerts": alerts_report,
    }


if __name__ == "__main__":
    import json
    import logging

    logging.basicConfig(level=logging.INFO)
    result = bootstrap_database()
    print(json.dumps(result, indent=2, default=str))
