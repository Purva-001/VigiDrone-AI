# VigiDrone AI Testing

All automated tests run in isolation against temporary SQLite databases (`tmp_path` fixtures), read-only assertions against `data/vigidrone.db`, or Streamlit `AppTest` smoke checks, keeping production/demo records in `data/vigidrone.db` uncontaminated.

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Coverage Matrix

| Test File | Coverage |
| --- | --- |
| `tests/test_database.py` | Schema creation, idempotent migrations, Pydantic detection/bbox/telemetry/zone validation |
| `tests/test_imports_and_frames.py` | JSONL/CSV detection imports, JSON/JSONL event imports, malformed record rejection, duplicate-import skipping, missing-file handling, SQLite FK enforcement, OpenCV overlay rendering (both on-disk image and missing-image geometry view) |
| `tests/test_alerts.py` | Pixel-zone entry geometry, person loitering thresholds, 4 deterministic simulated telemetry alerts (`TEL-LOWBAT-0001`, `TEL-LOWALT-0001`, `TEL-GAP-0001`, `TEL-DELAY-0001`), duplicate alert prevention, acknowledge/resolve lifecycle |
| `tests/test_query_engine.py` | Synthetic DB sequence-scoped track history, class detection queries, `EVT-00001`, `TEL-DELAY-0001`, loitering events, frame detections, open high-severity alerts, unsupported question refusal |
| `tests/test_agent.py` | Deterministic fallback when `GEMINI_API_KEY` is missing, graceful fallback on Gemini API errors, mock Gemini grounded response |
| `tests/test_video_summary.py` | Sequence summary generation, empty sequence, missing key / API error fallback, hallucination/speculation rejection, grounded mock Gemini, Video Analysis UI sequence regeneration |
| `tests/test_visdrone_frames_integration.py` | Multi-sequence 7-digit VisDrone JPG lookup, 1,332/1,332 DB frame resolution, 58 zero-detection frames, bounding-box coordinate bounds across all 17 sequences, Video Analysis & Frame Explorer UI verification |
| `tests/test_agent_integration.py` | Read-only validation of realistic agent queries against all 17,052 detections / 183 events / 187 alerts, grounded Gemini mode, Alert Centre visual evidence Prev/Next navigation & telemetry evidence separation |
| `tests/test_dashboard.py` | Streamlit `AppTest` verification loading all six pages without exceptions |
