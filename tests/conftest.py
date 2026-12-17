"""Shared pytest fixtures for VigiDrone AI.

Fixtures are synthetic. They are not VisDrone observations.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from config.settings import Settings
from database.db import initialize_database


@pytest.fixture()
def tmp_settings(tmp_path: Path) -> Settings:
    """Isolated settings that write a temporary SQLite file."""
    settings = Settings(
        database_path=tmp_path / "vigidrone_test.db",
        data_directory=tmp_path / "data",
        detections_directory=tmp_path / "data" / "detections",
        frames_directory=tmp_path / "data" / "frames",
        demo_directory=tmp_path / "data" / "demo",
        exports_directory=tmp_path / "data" / "exports",
        application_mode="development",
        use_streamlit_secrets=False,
    )
    settings.ensure_directories()
    return settings


@pytest.fixture()
def initialized_db(tmp_settings: Settings) -> Path:
    """Return a freshly initialized test database path."""
    return initialize_database(settings=tmp_settings)
