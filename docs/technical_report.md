# VigiDrone AI — Technical Report

**Project:** VigiDrone AI — Agentic AI-Powered Drone Security Analyst  
**Tagline:** *See. Detect. Understand. Respond.*  
**Authoring Scope:** FlytBase Agentic AI Engineer Hiring Assignment  
**Status:** Verified Local Prototype, Deployment-Ready (Not a production-certified security platform)

---

## 1. Executive Summary

VigiDrone AI transforms aerial drone surveillance frames and flight telemetry into evidence-grounded security insights, deterministic alerts, visual frame overlays, and natural-language analyst explanations. The platform integrates pre-computed **YOLO11n + ByteTrack B2** outputs across **17 VisDrone2019-VID sequences** (**6,635** source frames; **1,332** sampled frames; **17,052** detections; **1,516** sequence-local tracks), **183** deterministic visual events, **60** simulated drone telemetry samples across 5 scenarios, and **187** alerts inside a SQLite-backed six-page **Streamlit** application powered by **Gemini (`gemini-2.5-flash`)** with multi-key rotation and deterministic SQLite fallback.

---

## 2. Problem Statement

Drone security teams receive disconnected streams of frame-by-frame object detections and flight telemetry. Raw bounding-box overlays do not provide track continuity across frames, deterministic alert rules, transparent separation between real video vs. simulated rules/telemetry, or grounded natural-language incident briefings.

---

## 3. Feature Specification

1. **Command Centre:** Database-backed KPIs, object-class distribution, event progression chart, sequence filtering, recent events, 5-tier data provenance indicators, and system health.
2. **Video Analysis & AI Video Summary:** Original VisDrone JPG viewer with OpenCV bounding boxes, track IDs, confidence scores, separated simulated demo-zone polygon view, track history, detection timeline, and Gemini/deterministic **AI Video Summary**.
3. **Alert Centre:** Severity/status/category/type filters, persistent Acknowledge/Resolve/Reopen workflow, **Visual Alert Evidence Preview** (Prev/Next frame navigation over original VisDrone JPGs with highlighted track ID), and isolated telemetry evidence.
4. **Drone Telemetry:** Simulated scenario selector, battery/altitude/speed/simulated GPS/latency charts, link-interruption diagnostics, and explicit simulated notices.
5. **Frame Explorer:** Sequence & jump-to-frame search, Prev/Next navigation, confidence filter, image dimensions, and detected-object table (including zero-detection frames).
6. **Ask VigiDrone AI:** SQL-tool-routed conversational analyst with evidence references, executed tool logs, and Observed vs. Simulated vs. Inferred breakdown.

---

## 4. System Architecture

```
Colab Exports (data/imports/, 8.06 MB CSV+JSONL)   Simulated Telemetry (telemetry/)
  - testdev_B2_detections.jsonl / .csv               - 5 deterministic scenarios
  - events.jsonl / .json                             - source="simulated"
  - processing_summary.json / event_config.json
               │                                                  │
               ▼                                                  ▼
     vision/importer.py                            telemetry/telemetry_processor.py
     (Pydantic v2 + SHA-256 dedup)                 (Pydantic v2 + SHA-256 dedup)
               │                                                  │
               └──────────────────────┬───────────────────────────┘
                                      ▼
                           SQLite (data/vigidrone.db)
        frames | detections | observations | telemetry | events | alerts | import_batches
                                      │
               ┌──────────────────────┴──────────────────────┐
               ▼                                             ▼
     agent/context_manager.py                      agent/alert_engine.py
     (1,516 seq-track histories)                   (Deterministic visual + telemetry rules)
               │                                             │
               └──────────────────────┬──────────────────────┘
                                      ▼
                           services/query_engine.py
                      (SQL retrieval + NL intent router)
                                      │
               ┌──────────────────────┴──────────────────────┐
               ▼                                             ▼
     services/gemini_service.py                    agent/reasoning.py & video_summary.py
     (st.secrets GEMINI_API_KEYS rotation)         (Deterministic fallback + grounding)
                                      │
                                      ▼
                   app.py + ui/pages/* (6-Page Streamlit UI)
                    + vision/frame_processor.py (OpenCV + remote URL cache)
```

---

## 5. Dataset Selection Rationale (Why VisDrone2019-VID)

**VisDrone2019-VID** (test-dev subset) was selected over alternatives such as **AU-AIR** and **UAVDT** for three engineering reasons:

1. **Multi-object urban aerial complexity:** VisDrone2019-VID captures real drone-mounted oblique and nadir views across streets, intersections, plazas, and mixed pedestrian/vehicle scenes, whereas **UAVDT** focuses heavily on highway/vehicle-only traffic with limited pedestrian interactions.
2. **Temporal video continuity for ByteTrack:** Continuous frame sequences (17 sequences, 6,635 total source frames) support multi-frame object tracking (`1,306` tracks >= 2 sampled observations; `913` >= 5 sampled observations), enabling temporal dwell and zone-entry event reasoning that single-image datasets cannot provide.
3. **Clean visual clarity over synthetic/low-resolution sets:** Compared with **AU-AIR** (shorter clips with narrower camera diversity), VisDrone2019-VID spans multiple resolutions (`680×382` up to `2720×1530`) and varied drone altitudes, making it a strong real-world visual testbed for an aerial security analyst prototype.

*(Transparency note: VisDrone2019-VID is an offline dataset, not a live drone stream. Real-world timestamps and real GPS coordinates are unavailable in the dataset and are never fabricated.)*

---

## 6. YOLO11n & ByteTrack B2 Design Decisions

- **Detector:** Pretrained **YOLO11n** (`conf=0.05`, `imgsz=960`, CPU inference in Google Colab, total runtime `480.68s`). Low `0.05` confidence preserved recall for tiny aerial targets without fine-tuning. No custom training was performed.
- **Tracker:** **ByteTrack B2** (`track_high_thresh=0.2`, `track_low_thresh=0.05`, `new_track_thresh=0.2`, `track_buffer=30`, `match_thresh=0.85`, `fuse_score=true`). Low-confidence association (`0.05`) helps maintain track IDs when small drone targets briefly dip in detector score.
- **Sampling:** Every 5th frame (`frame_step=5`), yielding `1,332` sampled frames (`58` with zero detections). Track IDs are strictly **sequence-local**.

---

## 7. Detection & Tracking Evaluation

Verified SQLite detection counts (`17,052` total across `14` COCO classes):

| Object Class | Stored Detections |
| --- | ---: |
| `car` | 10,503 |
| `person` | 4,348 |
| `truck` | 1,421 |
| `bus` | 514 |
| `traffic light` | 98 |
| `motorcycle` | 88 |
| `train` | 28 |
| `suitcase` | 27 |
| `boat` | 12 |
| `stop sign` | 6 |
| `chair` | 4 |
| `handbag` | 1 |
| `refrigerator` | 1 |
| `tennis racket` | 1 |

- **Track Persistence:** `1,516` sequence-track pairs (`1,306` with >= 2 observations, `913` with >= 5 observations).
- **Important Disclaimer:** These are operational counts from the Colab run (`B2_final_testdev`), **not** official VisDrone MOTA/IDF1/mAP benchmark scores.

---

## 8. Event-Generation Logic & Rule Engine

- **Monitoring Zone:** `DEMO_VEHICLE_MONITORING_ZONE` (`zone_is_simulated=true`) defined in normalized `[0,1]` image coordinates (`[0.4, 0.42]`–`[0.6, 0.62]`). It is a simulated image-space polygon, not a GPS geofence.
- **Events (`183` total):**
  - `VEHICLE_OBSERVED_IN_DEMO_ZONE`: `108`
  - `VEHICLE_ENTERED_DEMO_ZONE`: `68`
  - `PERSON_ENTERED_DEMO_ZONE`: `4`
  - `POTENTIAL_PERSON_LOITERING`: `3` (image-space dwell proxy: `>=10` observations, `>=45` frame span, `<=35px` displacement — not proof of suspicious intent)
- **Alerts (`187` total):** `183` visual alerts (`ALT-EVT-00001`..`ALT-EVT-00183`) + `4` telemetry alerts (`TEL-LOWBAT-0001`, `TEL-LOWALT-0001`, `TEL-GAP-0001`, `TEL-DELAY-0001`); `71` high severity, `116` medium severity.

---

## 9. Telemetry Simulation

`telemetry/simulator.py` generates `60` deterministic samples (`12` per scenario) strictly tagged `source='simulated'`:
- `normal_flight`, `low_battery` (`<20%`), `low_altitude` (`<8.0m`), `telemetry_interruption` (`14s` gap > `5.0s` timeout), and `delayed_telemetry` (latency up to `8.9s`).
- Simulated GPS coordinates are synthetic and never linked to VisDrone locations.

---

## 10. SQLite Indexing & Agent Tool Architecture

- **Schema (`database/schema.sql`):** `frames`, `detections`, `observations`, `telemetry`, `events`, `alerts`, `import_batches` with `PRAGMA foreign_keys = ON` and SHA-256 deduplication.
- **Tool-Routed Agent (`services/query_engine.py`, `agent/analyst.py`):** Maps natural-language queries to SQL tools (`get_event_by_id`, `get_alert_by_id`, `get_track_history`, `get_frame_details`, `get_sequence_summary_evidence`, `query_detections`, `query_events`, `query_alerts`, `query_telemetry`). Unsupported requests (driver names, license plates, real VisDrone GPS) are refused at the schema boundary.

---

## 11. Gemini Integration & Multi-Key Failover

- **Secrets:** Reads `st.secrets["GEMINI_API_KEYS"]` (3 configured keys locally) with backward-compatible `GEMINI_API_KEY` and env fallback.
- **Model:** `gemini-2.5-flash` (verified live against Google's API after discovering `gemini-2.0-flash` returns `NotFound` for new keys).
- **Rotation & Cooldown:** Sequential failover across active keys; `429`/quota and `401`/`403` errors trigger a `60s` SHA-256-fingerprinted cooldown without ever logging or exposing raw keys.
- **Grounding & Fallback:** `_passes_grounding_check` rejects hallucinated `EVT-*` IDs or speculative claims (`unauthorized`, `suspicious intent`, `license plate`, `driver`), falling back deterministically when needed.

---

## 12. Testing Methodology & Actual Results

Command: `.\.venv\Scripts\python.exe -m pytest -v`
- **33 passed, 0 failed, 0 skipped** across isolated `tmp_path` DB fixtures, read-only assertions on `data/vigidrone.db`, mocked Gemini failure/hallucination/rotation tests, remote frame cache/fallback tests, and Streamlit `AppTest` verification of all 6 pages.
- **Live Server Check:** `streamlit run app.py` returned HTTP `200 ok` on `/_stcore/health`.

---

## 13. Sample Verified Records & Live Agent Outputs

- **Sample Frame Asset:** `data/frames/uav0000009_03358_v/0000106.jpg` (`1360×765 px`).
- **Sample Alert Record (`ALT-EVT-00001`):** Linked to `EVT-00001` (`VEHICLE_OBSERVED_IN_DEMO_ZONE`, `medium`), `uav0000009_03358_v`, `car` track `#214`, evidence frames `[106, 111, 116, 121, 126, 131, 136, 211]`, confidences `0.6087`–`0.7813`.
- **Sample Telemetry Alert (`TEL-GAP-0001`):** `[SIMULATED TELEMETRY] Telemetry link interruption of 14.0s detected between 2026-01-15T09:30:04+00:00 and 2026-01-15T09:30:18+00:00 (threshold: 5.0s).`
- **Live Gemini Summary Excerpt (`uav0000009_03358_v`, `used_gemini=True`):**
  > *"During drone video sequence uav0000009_03358_v, a total of 577 detections and 80 unique tracks were recorded across frames 1 to 216. The system identified multiple cars, trucks, and a person. Four deterministic rule-generated events related to demo zone vehicle activity were triggered during the sequence."*
- **Live Gemini Event Explanation Excerpt (`Explain EVT-00001.`, `used_gemini=True`):**
  > *"Event `EVT-00001` is classified as a `VEHICLE_OBSERVED_IN_DEMO_ZONE` with a `medium` severity and a `candidate` status... No explicit authorization rules or suspicious intent are provided in the database evidence to classify this vehicle as unauthorized."*

---

## 14. Limitations & Assumptions

1. Offline VisDrone2019-VID dataset (`frame_step=5`); not a live RTSP/MAVLink feed.
2. Pretrained COCO YOLO11n without VisDrone fine-tuning; no vehicle make, model, color, or license plate recognition.
3. Simulated monitoring polygon (`DEMO_VEHICLE_MONITORING_ZONE`) in normalized image coordinates.
4. Simulated drone telemetry (`source='simulated'`) and synthetic GPS never tied to VisDrone locations.
5. Loitering (`POTENTIAL_PERSON_LOITERING`) is an image-space dwell proxy, not proof of suspicious intent.
6. Sequence-local ByteTrack IDs; prototype status only.

---

## 15. AI Development Tools Used & Direction Workflow

Development used Antigravity AI coding agents directed through strict engineering constraints:
- Explicit preservation of pre-computed Colab CV exports and SQLite records (`PRAGMA foreign_keys = ON`, SHA-256 deduplication).
- Enforced security boundaries (no hardcoded keys, `st.secrets` rotation, error redaction).
- Iterative test-first verification (`pytest` + `AppTest` + live Gemini validation) to catch real regressions (e.g., `gemini-2.0-flash` `404` deprecation, un-ignored `frames/` directory, and query routing edge cases).

---

## 16. Future Improvements

- Fine-tune YOLO11 on VisDrone2019 classes for small-object recall.
- Integrate live FlytBase/MAVLink telemetry and GIS/homography geofencing.
- Migrate SQLite to PostgreSQL + cloud object storage (S3/R2) and upgrade `google-generativeai` to `google-genai`.
