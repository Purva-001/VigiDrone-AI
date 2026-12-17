"""JSONL and CSV detection loaders for VigiDrone AI Colab exports."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Iterator, Optional, Union

from pydantic import ValidationError

from models.schemas import BoundingBox, DetectionRecord, ValidationIssue

LOGGER = logging.getLogger("vigidrone.vision.detections")


def _optional_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, str) and value.strip() == "":
        return None
    return float(value)


def _optional_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, str) and value.strip() == "":
        return None
    return int(value)


def _bbox_from_mapping(payload: dict[str, Any]) -> BoundingBox:
    if "bbox" in payload and isinstance(payload["bbox"], dict):
        return BoundingBox.model_validate(payload["bbox"])
    return BoundingBox(
        x1=float(payload["x1"]),
        y1=float(payload["y1"]),
        x2=float(payload["x2"]),
        y2=float(payload["y2"]),
    )


def detection_from_mapping(payload: dict[str, Any], raw_json: Optional[str] = None) -> DetectionRecord:
    """Validate one detection mapping. Does not invent missing timestamps."""
    sequence_id = payload.get("sequence_id")
    if isinstance(sequence_id, str):
        sequence_id = sequence_id.strip() or None
    record = DetectionRecord(
        sequence_id=sequence_id,
        frame_number=int(payload["frame_number"]),
        timestamp_relative_seconds=_optional_float(payload.get("timestamp_relative_seconds")),
        timestamp_type=payload.get("timestamp_type") or "relative",
        object_class=str(payload["object_class"]),
        class_id=int(payload["class_id"]),
        confidence=float(payload["confidence"]),
        track_id=_optional_int(payload.get("track_id")),
        bbox=_bbox_from_mapping(payload),
        source=str(payload["source"]),
        raw_json=raw_json,
    )
    return record


def iter_detection_jsonl(path: Union[str, Path]) -> Iterator[tuple[Optional[DetectionRecord], Optional[ValidationIssue]]]:
    """Yield validated detections or issues from a JSONL export."""
    source_path = Path(path)
    with source_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                issue = ValidationIssue(
                    source_file=source_path.name,
                    line_number=line_number,
                    reason=f"malformed JSON: {exc}",
                    raw_excerpt=stripped[:300],
                )
                LOGGER.warning("Rejected detection JSONL line %s: %s", line_number, issue.reason)
                yield None, issue
                continue
            if not isinstance(payload, dict):
                yield None, ValidationIssue(
                    source_file=source_path.name,
                    line_number=line_number,
                    reason="JSONL record is not an object",
                    raw_excerpt=stripped[:300],
                )
                continue
            try:
                yield detection_from_mapping(payload, raw_json=stripped), None
            except (ValidationError, KeyError, TypeError, ValueError) as exc:
                issue = ValidationIssue(
                    source_file=source_path.name,
                    line_number=line_number,
                    reason=str(exc),
                    raw_excerpt=stripped[:300],
                )
                LOGGER.warning("Rejected detection JSONL line %s: %s", line_number, issue.reason)
                yield None, issue


def iter_detection_csv(path: Union[str, Path]) -> Iterator[tuple[Optional[DetectionRecord], Optional[ValidationIssue]]]:
    """Yield validated detections or issues from a CSV export."""
    source_path = Path(path)
    with source_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for line_number, row in enumerate(reader, start=2):
            try:
                raw_json = json.dumps(row, ensure_ascii=True)
                yield detection_from_mapping(row, raw_json=raw_json), None
            except (ValidationError, KeyError, TypeError, ValueError) as exc:
                issue = ValidationIssue(
                    source_file=source_path.name,
                    line_number=line_number,
                    reason=str(exc),
                    raw_excerpt=str(row)[:300],
                )
                LOGGER.warning("Rejected detection CSV row %s: %s", line_number, issue.reason)
                yield None, issue
