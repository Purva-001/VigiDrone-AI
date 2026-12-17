"""Stable import hashes for VigiDrone AI idempotent inserts."""

from __future__ import annotations

import hashlib
import json

from models.schemas import DetectionRecord, EventRecord


def _digest(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def detection_import_hash(record: DetectionRecord) -> str:
    """Hash identity fields. Track IDs are scoped by sequence_id."""
    return _digest(
        {
            "sequence_id": record.sequence_id,
            "frame_number": record.frame_number,
            "object_class": record.object_class,
            "class_id": record.class_id,
            "confidence": record.confidence,
            "track_id": record.track_id,
            "bbox": record.bbox.model_dump(),
            "source": record.source,
        }
    )


def event_import_hash(record: EventRecord) -> str:
    """Prefer the source event_id; fall back to sequence-scoped identity."""
    if record.event_id:
        return _digest({"source_event_id": record.event_id})
    return _digest(
        {
            "event_type": record.event_type,
            "sequence_id": record.sequence_id,
            "track_id": record.track_id,
            "first_frame": record.first_frame,
            "last_frame": record.last_frame,
            "evidence_frame_ids": record.evidence_frame_ids,
        }
    )
