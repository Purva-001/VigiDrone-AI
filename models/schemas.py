"""Pydantic models used at VigiDrone AI module boundaries.

These schemas validate imported detections, simulated telemetry, zone
configuration, observations, events and alerts. Optional fields stay
optional; missing values are never invented.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class BoundingBox(BaseModel):
    """Axis-aligned bounding box in image-pixel coordinates (origin top-left)."""

    model_config = ConfigDict(extra="forbid")

    x1: float
    y1: float
    x2: float
    y2: float

    @model_validator(mode="after")
    def validate_order(self) -> "BoundingBox":
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError("bbox requires x2 >= x1 and y2 >= y1")
        return self


class DetectionRecord(BaseModel):
    """A single object detection associated with one video frame.

    `track_id` is optional because some exports omit ByteTrack IDs.
    `sequence_id` is required for Colab VisDrone imports. Track IDs are
    sequence-local and are never treated as global identities.
    `timestamp_relative_seconds` is optional; missing values stay None.
    `source` must preserve the original producer.
    """

    model_config = ConfigDict(extra="ignore")

    sequence_id: Optional[str] = None
    frame_number: int = Field(ge=0)
    timestamp_relative_seconds: Optional[float] = Field(default=None, ge=0.0)
    timestamp_type: Optional[str] = "relative"
    object_class: str
    class_id: int
    confidence: float = Field(ge=0.0, le=1.0)
    track_id: Optional[int] = None
    bbox: BoundingBox
    source: str
    raw_json: Optional[str] = None

    @field_validator("object_class", "source")
    @classmethod
    def not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be blank")
        return cleaned


class FrameRecord(BaseModel):
    """Metadata for one processed frame."""

    model_config = ConfigDict(extra="ignore")

    sequence_id: Optional[str] = None
    frame_number: int = Field(ge=0)
    timestamp_relative_seconds: Optional[float] = Field(default=None, ge=0.0)
    timestamp_type: Optional[str] = "relative"
    source: str
    source_file: Optional[str] = None
    import_file: Optional[str] = None
    media_path: Optional[str] = None


class TelemetryRecord(BaseModel):
    """Drone telemetry sample.

    Simulated records MUST use source='simulated'. GPS values from the
    simulator are synthetic and must not be treated as VisDrone locations.
    """

    model_config = ConfigDict(extra="ignore")

    timestamp: datetime
    latitude: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    longitude: Optional[float] = Field(default=None, ge=-180.0, le=180.0)
    altitude_m: Optional[float] = None
    speed_mps: Optional[float] = Field(default=None, ge=0.0)
    battery_percent: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    drone_status: Optional[str] = None
    scenario: Optional[str] = None
    sequence_id: Optional[str] = None
    latency_seconds: Optional[float] = Field(default=None, ge=0.0)
    source: str
    raw_json: Optional[str] = None

    @field_validator("source")
    @classmethod
    def not_blank_source(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("source must not be blank")
        return cleaned


class ObservationRecord(BaseModel):
    """Temporal memory for a sequence-scoped tracked object."""

    model_config = ConfigDict(extra="ignore")

    sequence_id: Optional[str] = None
    track_id: Optional[int] = None
    object_class: str
    first_frame: Optional[int] = Field(default=None, ge=0)
    last_frame: Optional[int] = Field(default=None, ge=0)
    first_seen_seconds: Optional[float] = None
    last_seen_seconds: Optional[float] = None
    observation_count: int = Field(ge=1)
    frame_numbers: list[int] = Field(default_factory=list)
    recent_bboxes: list[BoundingBox] = Field(default_factory=list)
    confidence_history: list[float] = Field(default_factory=list)
    zone_membership_history: list[str] = Field(default_factory=list)
    related_frame_ids: list[int] = Field(default_factory=list)
    related_event_ids: list[int] = Field(default_factory=list)
    status: Literal["new", "continuing", "completed", "repeated"] = "new"


class EventRecord(BaseModel):
    """A contextual security or safety event spanning one or more frames.

    Colab visual events use sequence-local track IDs and frame numbers.
    `zone_is_simulated` must stay true for demo-zone events.
    """

    model_config = ConfigDict(extra="ignore")

    event_id: Optional[str] = None
    event_type: str
    severity: Optional[str] = None
    status: str = "new"
    sequence_id: Optional[str] = None
    track_id: Optional[int] = None
    object_class: Optional[str] = None
    first_frame: Optional[int] = None
    last_frame: Optional[int] = None
    observation_count: Optional[int] = Field(default=None, ge=0)
    start_seconds: Optional[float] = None
    end_seconds: Optional[float] = None
    zone_id: Optional[str] = None
    zone_name: Optional[str] = None
    zone_is_simulated: Optional[bool] = None
    evidence_frame_ids: list[int] = Field(default_factory=list)
    confidence_values: list[float] = Field(default_factory=list)
    evidence_type: Optional[str] = None
    related_frame_ids: list[int] = Field(default_factory=list)
    related_detection_ids: list[int] = Field(default_factory=list)
    related_telemetry_ids: list[int] = Field(default_factory=list)
    data_source_classification: Optional[str] = None
    explanation: Optional[str] = None
    raw_json: Optional[str] = None

    @model_validator(mode="after")
    def copy_evidence_frames(self) -> "EventRecord":
        if self.evidence_frame_ids and not self.related_frame_ids:
            self.related_frame_ids = list(self.evidence_frame_ids)
        if self.zone_name and not self.zone_id:
            self.zone_id = self.zone_name
        if not self.data_source_classification:
            base = self.evidence_type or "observed_model_detections"
            if self.zone_is_simulated:
                self.data_source_classification = f"{base}+simulated_demo_zone"
            else:
                self.data_source_classification = base
        return self


class AlertRecord(BaseModel):
    """Explainable alert produced by a deterministic security rule."""

    model_config = ConfigDict(extra="ignore")

    alert_id: str
    event_type: str
    severity: Literal["info", "low", "medium", "high", "critical"]
    status: Literal["open", "acknowledged", "resolved"] = "open"
    sequence_id: Optional[str] = None
    timestamp: datetime
    explanation: str
    supporting_frame_ids: list[int] = Field(default_factory=list)
    related_track_id: Optional[int] = None
    supporting_detection_ids: list[int] = Field(default_factory=list)
    related_telemetry_ids: list[int] = Field(default_factory=list)
    rule_id: str
    data_source_classification: str
    event_id: Optional[int] = None
    notes: Optional[str] = None


class ZonePoint(BaseModel):
    """One vertex of a zone polygon in the zone's declared coordinate system."""

    x: float
    y: float


class ZoneRules(BaseModel):
    restricted_zone_entry: bool = False
    loitering: bool = False
    unauthorized_vehicle: bool = False


class ZoneConfig(BaseModel):
    """A configured image-space or declared-space zone."""

    zone_id: str
    name: str
    zone_type: str
    enabled: bool = True
    coordinate_system: Literal["image_pixel"] = "image_pixel"
    polygon: list[ZonePoint]
    rules: ZoneRules = Field(default_factory=ZoneRules)

    @field_validator("polygon")
    @classmethod
    def min_polygon(cls, value: list[ZonePoint]) -> list[ZonePoint]:
        if len(value) < 3:
            raise ValueError("zone polygon requires at least 3 points")
        return value


class ValidationIssue(BaseModel):
    """One rejected or malformed source record."""

    source_file: str
    line_number: Optional[int] = None
    reason: str
    raw_excerpt: Optional[str] = None


class ImportSummary(BaseModel):
    """Outcome of a single file import."""

    source_file: str
    import_type: str
    records_read: int = 0
    records_imported: int = 0
    records_skipped_duplicate: int = 0
    records_rejected: int = 0
    issues: list[ValidationIssue] = Field(default_factory=list)


class ZonesFile(BaseModel):
    """Root object for config/zones.json."""

    coordinate_system: Literal["image_pixel"]
    coordinate_system_notes: str
    frame_reference: dict[str, Any]
    zones: list[ZoneConfig]
