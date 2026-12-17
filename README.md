# VigiDrone AI

**Agentic Drone Security Analyst**  
*See. Detect. Understand. Respond.*

## 1. Project Overview

VigiDrone AI is an agentic drone-security operations prototype built for the FlytBase Agentic AI Engineer hiring assignment. It integrates pre-computed **YOLO11n + ByteTrack B2** detections over **VisDrone2019-VID** aerial video sequences, deterministic temporal track memory, rule-based security & simulated telemetry alerting, OpenCV frame overlays, SQLite persistence, and evidence-grounded **Gemini** (`gemini-2.5-flash`) natural-language explanations with deterministic Python fallback inside a six-page **Streamlit** dashboard.

*(Scope note: VigiDrone AI is an offline-dataset prototype, not a live drone streaming platform or production-certified security system.)*

---

## 2. Problem Statement

Aerial drone patrols generate thousands of frame-level object detections alongside independent flight telemetry. Raw bounding-box viewers lack temporal track continuity, deterministic policy enforcement, clear provenance between observed video vs. simulated rules, and auditable natural-language incident briefings.

---

## 3. Features (Six-Page Operations Platform)

1. **Command Centre:** Live SQLite KPI cards, object-class distribution, event frame-progression charts, recent visual events, explicit 5-tier data provenance pills, and system health.
2. **Video Analysis & AI Video Summary:** Original VisDrone JPG viewer with OpenCV bounding boxes, track IDs, confidence scores, separated simulated demo-zone polygon view, per-track temporal history, detection timeline, and human-friendly **AI Video Summary** (Gemini + deterministic fallback).
3. **Alert Centre:** Severity/status/category/type filters, persistent **Acknowledge / Resolve / Reopen** operator workflow, **Visual Alert Evidence Preview** with Prev/Next frame navigation over original JPGs, and isolated simulated telemetry evidence.
4. **Drone Telemetry:** Simulated flight scenarios (`normal_flight`, `low_battery`, `low_altitude`, `telemetry_interruption`, `delayed_telemetry`), threshold charts, link-gap logs, and explicit simulated-data labels.
5. **Frame Explorer:** Sequence & frame-number jump search, Prev/Next navigation, confidence filter, original JPG display (including zero-detection frames), and frame detection tables.
6. **Ask VigiDrone AI:** SQL-tool-routed conversational analyst answering natural-language queries with exact DB evidence references, tool execution logs, and Observed vs. Simulated vs. Inferred separation.

---

## 4. Architecture & Technology Stack

```
data/imports/ (8.32 MB) ──► vision/importer.py ──────┐
telemetry/simulator.py  ──► telemetry_processor.py ──┼─► SQLite (data/vigidrone.db)
                                                     │
        ┌────────────────────────────────────────────┴───────────────────────────────────────────┐
        ▼                                                                                        ▼
agent/context_manager.py & alert_engine.py                                             services/query_engine.py
(1,516 seq-track histories, 187 alerts)                                                (SQL retrieval & NL intent router)
                                                                                                 │
                                                                             ┌───────────────────┴───────────────────┐
                                                                             ▼                                       ▼
                                                              services/gemini_service.py                   agent/reasoning.py
                                                              (st.secrets GEMINI_API_KEYS rotation)        (Deterministic fallback)
                                                                             │                                       │
                                                                             └───────────────────┬───────────────────┘
                                                                                                 ▼
                                                                             app.py + ui/pages/* + OpenCV overlays
```

- **Stack:** Python 3.10+ (3.11 recommended for cloud), Streamlit, Pydantic v2, SQLite 3, Pandas, Altair, OpenCV (`opencv-python-headless`), `google-generativeai` (`gemini-2.5-flash`), `pytest`.

---

## 5. Computer Vision Pipeline & Dataset Results

- **Dataset:** **VisDrone2019-VID** test-dev subset (`17` sequences, `6,635` original source frames, `1,332` sampled frames at `frame_step=5`, including `58` zero-detection frames).
- **Pipeline:** Pretrained **YOLO11n** (`conf=0.05`, `imgsz=960`, CPU inference in Google Colab) + **ByteTrack B2** (`track_high_thresh=0.2`, `track_low_thresh=0.05`, `new_track_thresh=0.2`, `track_buffer=30`, `match_thresh=0.85`). No custom model fine-tuning was performed.

| Metric / Table | Verified Count | Provenance |
| --- | ---: | --- |
| `frames` | 1,332 | Sampled VisDrone2019-VID frames (`data/frames/<seq>/<frame:07d>.jpg`) |
| `detections` | 17,052 | YOLO11n + ByteTrack B2 (`car: 10,503`, `person: 4,348`, `truck: 1,421`, `bus: 514`, +10 other classes) |
| `observations` | 1,516 | Sequence-local `(sequence_id, track_id)` pairs (`1,306` >=2 obs, `913` >=5 obs) |
| `events` | 183 | Demo-zone rules (`VEHICLE_OBSERVED_IN_DEMO_ZONE: 108`, `VEHICLE_ENTERED_DEMO_ZONE: 68`, `PERSON_ENTERED_DEMO_ZONE: 4`, `POTENTIAL_PERSON_LOITERING: 3`) |
| `telemetry` | 60 | Simulated flight samples (`source='simulated'`) across 5 scenarios |
| `alerts` | 187 | `183` visual alerts (`ALT-EVT-*`) + `4` simulated telemetry alerts (`TEL-*`) |

*(Note: Custom tracking statistics are operational pipeline counts, not official VisDrone benchmark scores.)*

---

## 6. Agent Architecture, Gemini Integration & Database Design

- **Database Design (`database/schema.sql`):** 7 SQLite tables (`frames`, `detections`, `observations`, `telemetry`, `events`, `alerts`, `import_batches`) with `PRAGMA foreign_keys = ON` and SHA-256 idempotent deduplication.
- **Agent Tool Calling (`services/query_engine.py`, `agent/analyst.py`):** Deterministic router executes targeted SQL queries (`get_event_by_id`, `get_alert_by_id`, `get_track_history`, `get_frame_details`, `get_sequence_summary_evidence`, `query_detections`, `query_events`, `query_alerts`, `query_telemetry`) and sends only compact retrieved evidence to Gemini.
- **Gemini Multi-Key Integration (`services/gemini_service.py`):** Reads `st.secrets["GEMINI_API_KEYS"]` (with backward-compatible `GEMINI_API_KEY` and env fallback), rotates keys sequentially on `429`/auth errors, cools down exhausted keys (`60s` default), validates grounding (`_passes_grounding_check`), and falls back deterministically without exposing credentials.

---

## 7. Testing Results & Limitations

- **Automated Tests:** `.\.venv\Scripts\python.exe -m pytest -v` — **33 passed, 0 failed, 0 skipped** (schema, imports, overlays, remote frame cache/fallback, alert rules, multi-key Gemini rotation/cooldown, sequence summaries, real-DB agent queries, 1,332/1,332 VisDrone frame checks, and all 6 Streamlit pages via `AppTest`).
- **Limitations:** Pretrained COCO YOLO11n (no VisDrone fine-tuning), every-5th-frame sampling, simulated demo zone (`DEMO_VEHICLE_MONITORING_ZONE`), simulated telemetry (`source='simulated'`), image-space loitering dwell proxy (not proof of intent), and no vehicle authorization list, license plates, or real VisDrone GPS coordinates.

---

## 8. Local Windows Setup & Launch

```powershell
cd "C:\Users\user\OneDrive\Desktop\Analyst Agent\VigiDrone-AI"
.\.venv\Scripts\Activate.ps1
```

Fresh setup:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
copy .env.example .env
copy .streamlit\secrets.toml.example .streamlit\secrets.toml
```

Add your Gemini key(s) to `.streamlit/secrets.toml` (git-ignored):

```toml
GEMINI_API_KEYS = ["YOUR_KEY_1", "YOUR_KEY_2"]
GEMINI_MODEL = "gemini-2.5-flash"
```

Initialize DB (idempotent), run tests, and launch:

```powershell
python -m services.bootstrap
.\.venv\Scripts\python.exe -m pytest -v
streamlit run app.py
```

---

## 9. Streamlit Community Cloud Deployment & Frame Hosting

1. **GitHub Preparation:** `.gitignore` excludes `.venv/`, `.env`, `.streamlit/secrets.toml`, `data/*.db`, `data/backups/`, `frames/`, and `data/frames/*` (441 MB). `data/imports/` (8.32 MB) is included for cold-start SQLite bootstrap (`app.py` -> `_ensure_ready()`).
2. **Recommended Frame Hosting (`VISDRONE_FRAMES_BASE_URL`):**
   - Because GitHub repositories should not store the 441 MB VisDrone JPG archive directly, upload `data/frames/` (preserving `<sequence_id>/<frame:07d>.jpg`) to a public **Hugging Face Dataset** repo, **Cloudflare R2** bucket, or **AWS S3/GCS** bucket.
   - Example Hugging Face Datasets upload:
     ```bash
     huggingface-cli upload <your-user>/vigidrone-visdrone-frames ./data/frames frames --repo-type dataset
     ```
   - Set `VISDRONE_FRAMES_BASE_URL = "https://huggingface.co/datasets/<your-user>/vigidrone-visdrone-frames/resolve/main/frames"` in Streamlit Cloud Secrets. `vision/frame_processor.py` fetches and caches frames on demand, and falls back to the stored-detection geometry view if unreachable or unset.
3. **Streamlit Community Cloud Setup:**
   - Connect your GitHub repo -> select branch (`main`) -> Main file path: `app.py` -> Python version: **3.11** (uses `requirements.txt`).
   - Paste `.streamlit/secrets.toml.example` values (`GEMINI_API_KEYS`, `GEMINI_MODEL = "gemini-2.5-flash"`, optional `VISDRONE_FRAMES_BASE_URL`) into **App Settings -> Secrets**.
   - Click **Deploy** and inspect logs to confirm cold-start SQLite bootstrap (`17,052` detections, `183` events, `187` alerts) completes cleanly.

---

## 10. Documentation

- [Technical Report](docs/technical_report.md)
- [Walkthrough Outline (5–8 min)](docs/walkthrough_outline.md)
- [Manual UAT Checklist](docs/uat_checklist.md)
- [Architecture Overview](docs/architecture.md) & [Testing Guide](docs/testing.md)
