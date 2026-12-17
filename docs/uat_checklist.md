# VigiDrone AI — Manual User Acceptance Test (UAT) Checklist

Launch locally:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

## A. Six-Page Dashboard UAT

- [ ] **1. Command Centre**
  - Verify KPI cards match SQLite (`17,052` detections, `1,516` tracks, `183` events, `187` alerts, `1,332` sampled frames).
  - Verify 5 provenance badges and Object-Class / Event Progression charts render without errors.
  - Filter by `uav0000009_03358_v` and confirm KPIs update dynamically (`577` detections, `4` events).
- [ ] **2. Video Analysis**
  - Confirm original VisDrone JPG loads (`0000001.jpg`, `1360×765 px`) with bounding boxes, track IDs, and confidence labels.
  - Select Track `#214`, step frames (`◀ Prev` / `Next ▶` / slider), and expand **Simulated Demo-Zone Polygon**.
  - Verify **AI Video Summary** displays `AI-GENERATED (GEMINI)` (or `DETERMINISTIC SQLITE FALLBACK` when offline), **What happened?**, object categories, notable events, and 3 provenance cards.
  - Switch sequence to `uav0000073_00600_v` and confirm summary regenerates automatically.
- [ ] **3. Alert Centre**
  - Select `ALT-EVT-00001` and confirm original VisDrone JPG preview loads with Track `#214` highlighted.
  - Click `Next ▶` / `◀ Prev` across the 8 evidence frames and verify frame counter (`1 of 8`, `2 of 8`) updates.
  - Click **Acknowledge** with a note, confirm status updates persistently, then click **Reopen** to restore initial state.
  - Filter Category -> **Simulated Telemetry**, select `TEL-GAP-0001`, and verify simulated telemetry evidence displays (no fabricated visual frames).
- [ ] **4. Drone Telemetry**
  - Verify the **SIMULATED DATA NOTICE** banner is visible.
  - Switch through `low_battery`, `low_altitude`, `telemetry_interruption`, and `delayed_telemetry` and verify threshold rules and interruption table render cleanly.
- [ ] **5. Frame Explorer**
  - Select `uav0000009_03358_v`, jump to frame `106`, and confirm original JPG + detected object table display.
  - Jump to frame `101` (zero detections) and confirm the original JPG still displays with a zero-detection info message.
- [ ] **6. Ask VigiDrone AI**
  - Run each UAT query below and verify exact DB grounding + tool call citations:
    1. `"Explain EVT-00001."` -> cites `car` track `#214`, `uav0000009_03358_v`, frames `[106..211]`, simulated demo zone.
    2. `"Show all truck detections."` -> reports `1,421` detections and sample rows.
    3. `"Show all potential person loitering events."` -> returns `3` events (`EVT-00181`, `EVT-00182`, `EVT-00183`).
    4. `"Explain TEL-GAP-0001."` -> reports simulated 14s telemetry gap.
    5. `"Summarize the security events in the monitored sequences."` -> summarizes all `183` events by type (`108` / `68` / `4` / `3`).
    6. `"What objects were detected in this sequence?"` (or `"What objects were detected?"`) -> lists exact class counts from SQLite.
  - Uncheck **Use Gemini when configured** and re-run `"Explain EVT-00001."` to verify deterministic fallback mode works identically.
