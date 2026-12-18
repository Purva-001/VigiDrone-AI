
"""Application settings for VigiDrone AI.

Values can be overridden with environment variables (see .env.example).
Secrets such as GEMINI_API_KEY and HF_TOKEN must never be hardcoded.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime configuration for VigiDrone AI."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    application_name: str = "VigiDrone AI"
    application_subtitle: str = "Agentic Drone Security Analyst"
    application_tagline: str = "See. Detect. Understand. Respond."
    application_mode: str = Field(
        default="development",
        description="development | demo | production. Demo mode must be labelled in the UI.",
    )

    database_path: Path = Field(default=PROJECT_ROOT / "data" / "vigidrone.db")
    data_directory: Path = Field(default=PROJECT_ROOT / "data")
    detections_directory: Path = Field(default=PROJECT_ROOT / "data" / "detections")
    imports_directory: Path = Field(default=PROJECT_ROOT / "data" / "imports")
    frames_directory: Path = Field(default=PROJECT_ROOT / "data" / "frames")

    visdrone_frames_dir: Optional[Path] = Field(
        default=None,
        description="Optional external VisDrone frames directory (VISDRONE_FRAMES_DIR).",
    )

    visdrone_frames_base_url: str = Field(
        default="",
        description="Optional remote base URL hosting VisDrone frames for cloud deployment.",
    )

    hf_token: str = Field(
        default="",
        description="Optional read-only Hugging Face token for private frame hosting.",
    )
    hf_dataset_repo_id: str = Field(
    default="Purvaaaaa/vigidrone-frames",
    description="Hugging Face dataset repository containing sampled VisDrone frames.",
)

    demo_directory: Path = Field(default=PROJECT_ROOT / "data" / "demo")
    exports_directory: Path = Field(default=PROJECT_ROOT / "data" / "exports")
    zones_config_path: Path = Field(default=PROJECT_ROOT / "config" / "zones.json")
    event_config_path: Path = Field(
        default=PROJECT_ROOT / "data" / "imports" / "event_config.json"
    )
    schema_path: Path = Field(default=PROJECT_ROOT / "database" / "schema.sql")

    gemini_api_key: str = Field(
        default="",
        description="Read from st.secrets or GEMINI_API_KEY.",
    )
    gemini_api_keys: list[str] = Field(
        default_factory=list,
        description="Optional multiple Gemini keys (st.secrets['GEMINI_API_KEYS'] or GEMINI_API_KEYS).",
    )
    gemini_model: str = Field(default="gemini-2.5-flash")
    gemini_enabled: bool = Field(default=True)
    gemini_key_cooldown_seconds: float = Field(default=60.0, ge=0.0)
    use_streamlit_secrets: bool = Field(default=True)

    default_detection_confidence: float = Field(
        default=0.35, ge=0.0, le=1.0
    )
    loitering_duration_seconds: float = Field(default=8.0, ge=0.0)
    low_battery_percent: float = Field(default=20.0, ge=0.0, le=100.0)
    low_altitude_m: float = Field(default=8.0, ge=0.0)
    telemetry_timeout_seconds: float = Field(default=5.0, ge=0.0)

    log_level: str = Field(default="INFO")

    def ensure_directories(self) -> None:
        """Create data directories if they do not exist."""
        for path in (
            self.data_directory,
            self.detections_directory,
            self.imports_directory,
            self.frames_directory,
            self.demo_directory,
            self.exports_directory,
            self.database_path.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
