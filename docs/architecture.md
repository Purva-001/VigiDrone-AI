# VigiDrone AI Architecture

**See. Detect. Understand. Respond.**

## High-Level Architecture

```
Colab Exports (data/imports/)          Simulated Telemetry (telemetry/)
  - testdev_B2_detections.jsonl/.csv     - 5 deterministic flight scenarios
  - events.jsonl/.json                   - source="simulated"
  - processing_summary.json
  - event_config.json
              │                                       │
              ▼                                       ▼
   vision/importer.py                    telemetry/telemetry_processor.py
   (Pydantic + SHA-256 dedup)            (Pydantic + SHA-256 dedup)
              │                                       │
              └───────────────┬───────────────────────┘
                              ▼
                     SQLite (data/vigidrone.db)
        frames | detections | observations | telemetry | events | alerts | import_batches
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
   agent/context_manager.py         agent/alert_engine.py
   (1,516 seq-track histories)      (Deterministic visual + telemetry rules)
              │                               │
              └───────────────┬───────────────┘
                              ▼
                    services/query_engine.py
              (SQL retrieval + NL intent router)
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
   services/gemini_service.py       agent/reasoning.py
   (Grounded LLM explanation)       (Deterministic fallback)
              │                               │
              └───────────────┬───────────────┘
                              ▼
                     agent/analyst.py
                    (VigiDroneAnalyst)
                              │
                              ▼
                app.py + ui/pages/* (Streamlit)
             + vision/frame_processor.py (OpenCV overlays)
```

## Module Responsibilities

- `config/settings.py` & `config/zones.json`: Pydantic settings (`Settings`) with `.env` overrides, threshold parameters, and example image-pixel zone polygons.
- `models/schemas.py`: Strict Pydantic v2 contracts (`DetectionRecord`, `FrameRecord`, `TelemetryRecord`, `ObservationRecord`, `EventRecord`, `AlertRecord`, `ImportSummary`, `ValidationIssue`).
- `database/schema.sql` & `database/db.py`: SQLite schema with foreign keys enabled (`PRAGMA foreign_keys = ON`) and non-destructive schema extensions (`apply_schema_extensions`).
- `vision/`:
  - `detection_loader.py` & `event_loader.py`: Streaming JSONL/CSV/JSON parsers returning `(record, ValidationIssue)`.
  - `hashes.py`: Sequence-scoped SHA-256 hashes (`detection_import_hash`, `event_import_hash`).
  - `importer.py`: Single-transaction, repeatable imports with `import_batches` audit logging.
  - `frame_processor.py`: OpenCV frame locator (`data/frames/` and `VISDRONE_FRAMES_DIR`) and bounding-box/track/zone renderer with honest missing-image geometry fallback.
- `telemetry/`:
  - `simulator.py`: Deterministic generators for `normal_flight`, `low_battery`, `low_altitude`, `telemetry_interruption`, and `delayed_telemetry`.
  - `telemetry_processor.py`: Idempotent storage and deterministic anomaly detection (`battery < 20%`, `altitude < 8m`, `gap > 5s`, `latency > 5s`).
- `agent/`:
  - `context_manager.py`: Sequence-scoped `observations` builder (`1,516` sequence-track pairs) and `get_track_history`.
  - `alert_engine.py`: Deterministic visual + telemetry rule engine (`TEL-LOWBAT-0001`, `TEL-LOWALT-0001`, `TEL-GAP-0001`, `TEL-DELAY-0001`, and `ALT-EVT-*`) plus `open`/`acknowledged`/`resolved` lifecycle persistence.
  - `reasoning.py` & `analyst.py`: `VigiDroneAnalyst` combining SQL evidence retrieval, Gemini explanation, and deterministic fallback.
- `services/`:
  - `query_engine.py`: SQL filtering, overview aggregations, and deterministic intent routing.
  - `gemini_service.py`: Isolated Gemini client sending only retrieved evidence JSON (never the full database).
  - `bootstrap.py`: Idempotent end-to-end DB initialization & ingestion script.
- `ui/`: Light-theme CSS/components (`ui/theme.py`) and six functional Streamlit pages (`ui/pages/*`).

## Track Identity & Coordinate Systems

- **Track IDs are sequence-scoped:** `(sequence_id, track_id)` uniquely identifies a tracked object inside one VisDrone sequence. Track IDs are never treated as globally unique across sequences.
- **Image coordinates vs GPS:** Bounding boxes and demo/pixel zones use image coordinates (`event_config.json` normalized `[0,1]` or `config/zones.json` pixel space). Simulated telemetry latitude/longitude are strictly synthetic and never joined against pixel zones.
