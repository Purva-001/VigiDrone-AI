"""JSON and JSONL event loaders for VigiDrone AI Colab exports."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterator, Optional, Union

from pydantic import ValidationError

from models.schemas import EventRecord, ValidationIssue

LOGGER = logging.getLogger("vigidrone.vision.events")


def event_from_mapping(payload: dict[str, Any], raw_json: Optional[str] = None) -> EventRecord:
    """Validate one event mapping against EventRecord."""
    data = dict(payload)
    if raw_json is not None:
        data["raw_json"] = raw_json
    else:
        data["raw_json"] = json.dumps(payload, ensure_ascii=True)
    return EventRecord.model_validate(data)


def iter_event_jsonl(path: Union[str, Path]) -> Iterator[tuple[Optional[EventRecord], Optional[ValidationIssue]]]:
    """Yield validated EventRecord or ValidationIssue items from a JSONL file."""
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
                LOGGER.warning("Rejected event JSONL line %s: %s", line_number, issue.reason)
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
                yield event_from_mapping(payload, raw_json=stripped), None
            except (ValidationError, KeyError, TypeError, ValueError) as exc:
                issue = ValidationIssue(
                    source_file=source_path.name,
                    line_number=line_number,
                    reason=str(exc),
                    raw_excerpt=stripped[:300],
                )
                LOGGER.warning("Rejected event JSONL line %s: %s", line_number, issue.reason)
                yield None, issue


def iter_event_json(path: Union[str, Path]) -> Iterator[tuple[Optional[EventRecord], Optional[ValidationIssue]]]:
    """Yield validated EventRecord or ValidationIssue items from a JSON array or object file."""
    source_path = Path(path)
    raw_text = source_path.read_text(encoding="utf-8")
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        yield None, ValidationIssue(
            source_file=source_path.name,
            line_number=1,
            reason=f"malformed JSON: {exc}",
            raw_excerpt=raw_text[:300],
        )
        return

    if isinstance(payload, dict) and "events" in payload and isinstance(payload["events"], list):
        items = payload["events"]
    elif isinstance(payload, list):
        items = payload
    else:
        yield None, ValidationIssue(
            source_file=source_path.name,
            line_number=1,
            reason="JSON root must be a list of event objects or {'events': [...]}",
            raw_excerpt=raw_text[:300],
        )
        return

    for idx, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            yield None, ValidationIssue(
                source_file=source_path.name,
                line_number=idx,
                reason="event entry is not an object",
                raw_excerpt=str(item)[:300],
            )
            continue
        try:
            yield event_from_mapping(item), None
        except (ValidationError, KeyError, TypeError, ValueError) as exc:
            issue = ValidationIssue(
                source_file=source_path.name,
                line_number=idx,
                reason=str(exc),
                raw_excerpt=json.dumps(item, ensure_ascii=True)[:300],
            )
            LOGGER.warning("Rejected event JSON entry %s: %s", idx, issue.reason)
            yield None, issue
