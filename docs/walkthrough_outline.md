# VigiDrone AI — 5–8 Minute Voice Walkthrough Script & Outline

**Target Duration:** ~6.5 minutes  
**Balance:** ~80% Live Working Product Demonstration (~5:15) | ~20% Architecture, Engineering Decisions & AI Tool Usage (~1:15)  
*(Narrate in your own voice while clicking through the live local app launched via `streamlit run app.py`.)*

---

## Part 1 — Live Product Demonstration (~5:15 | 80%)

### 1. Command Centre (~0:45)
- Start on **Command Centre**: introduce **VigiDrone AI — Agentic Drone Security Analyst** (*See. Detect. Understand. Respond.*).
- Point out the five provenance pills at the top (VisDrone video, YOLO11n + ByteTrack B2 predictions, simulated telemetry, simulated demo zones, grounded agent inferences).
- Highlight the live SQLite KPIs: `17,052` detections, `1,516` sequence-track pairs, `183` visual events, `187` alerts, `1,332` sampled frames across `17` sequences.
- Filter by sequence `uav0000009_03358_v` to demonstrate dynamic charts (`Object-Class Distribution`, `Visual Events Across Frame Progression`) and `System & Pipeline Status`.

### 2. Video Analysis, Detection/Tracking Evidence & AI Video Summary (~1:30)
- Navigate to **Video Analysis** (`uav0000009_03358_v`).
- Show the original VisDrone aerial JPG (`1360×765 px`) with stored bounding boxes, track IDs, and confidence scores.
- Select **Track `#214`** in **Highlight Track ID** to display its temporal history (`8` observations, frames `106–211`, average confidence `0.6927`).
- Expand **Simulated Demo-Zone Polygon** to emphasize that the monitoring polygon is simulated in normalized image coordinates, separate from real VisDrone observations.
- Step frames with `Next ▶`, then scroll to **AI Video Summary**:
  - Point out the **AI-GENERATED (GEMINI)** badge (`gemini-2.5-flash`), the plain-English **What happened?** narrative, **Key Observed Object Categories**, **Notable Recorded Events** (`EVT-00001`–`EVT-00004`), and the three separated provenance cards.
  - Switch to `uav0000077_00720_v` to show automatic sequence summary regeneration.

### 3. Alert Centre & Visual Evidence Preview (~1:00)
- Open **Alert Centre**.
- Select `ALT-EVT-00001` (linked to `EVT-00001`) and step through **Visual Alert Evidence Preview** using **Prev / Next** across the 8 supporting VisDrone JPG frames with Track `#214` highlighted.
- Click **Acknowledge** with a short operator note, verify persistence, and optionally **Reopen** to keep demo state clean.
- Filter Category to **Simulated Telemetry** and select `TEL-GAP-0001` to show telemetry alerts display simulated telemetry evidence only—never fabricated visuals.

### 4. Drone Telemetry (~0:40)
- Open **Drone Telemetry**.
- Point out the **SIMULATED DATA NOTICE** banner (`source="simulated"`, synthetic GPS never tied to VisDrone).
- Switch scenarios (`low_battery`, `low_altitude`, `telemetry_interruption`, `delayed_telemetry`) to show threshold violations and the 14-second interruption log.

### 5. Frame Explorer (~0:30)
- Open **Frame Explorer** (`uav0000009_03358_v`).
- Jump to frame `106` (populated detections table + overlay), then jump to frame `101` (zero detections stored, original VisDrone JPG still rendered cleanly).

### 6. Ask VigiDrone AI (~0:50)
- Open **Ask VigiDrone AI** and show the Gemini multi-key indicator (`3 key(s) via st.secrets[GEMINI_API_KEYS]`).
- Run 3 queries live:
  1. `"Explain EVT-00001."` -> show exact frame/track citations and explicit non-unauthorized disclaimer.
  2. `"Show all truck detections."` -> `1,421` stored detections.
  3. `"Explain TEL-GAP-0001."` -> simulated telemetry interruption explanation.
- Expand **Evidence Provenance, References & Executed Tools** to show the exact SQLite tool calls.

---

## Part 2 — Engineering Approach, Scalability, Testing & Limitations (~1:15 | 20%)

- **Architecture & Scalability:** Briefly explain how perception (offline Colab YOLO11n + ByteTrack B2) is decoupled from deterministic SQLite rules (`agent/alert_engine.py`), SQL tool routing (`services/query_engine.py`), and Gemini (`services/gemini_service.py` with 3-key rotation, cooldowns, grounding validation, and deterministic fallback). Note how cloud deployment uses `data/imports/` cold-start seeding and `VISDRONE_FRAMES_BASE_URL` for the 441 MB frame archive.
- **AI Tool Usage & Engineering Process:** Explain how you directed Antigravity coding agents using strict preservation rules, schema contracts, and test-driven validation rather than blind code generation—catching real issues like `gemini-2.0-flash` deprecation and Git asset exclusions.
- **Testing & Honest Limitations:** Mention `33` passing `pytest` tests (including `AppTest` across all 6 pages and real-DB integration checks) and state key limitations transparently: offline sampled dataset (`frame_step=5`), pretrained COCO YOLO11n, simulated telemetry/demo zone, and sequence-local track IDs.
