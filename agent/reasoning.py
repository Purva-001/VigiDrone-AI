"""Evidence-grounded deterministic reasoning and fallback formatter for VigiDrone AI."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from services.query_engine import QueryBundle


def build_deterministic_reasoning(bundle: QueryBundle) -> dict[str, Any]:
    """Produce a grounded, structured explanation purely from retrieved SQLite evidence."""
    observed_facts: list[str] = []
    simulated_context: list[str] = []
    inferences: list[str] = []

    if bundle.missing_or_unsupported:
        answer = (
            f"**No matching or supported evidence found.**\n\n"
            f"{bundle.missing_or_unsupported}"
        )
        return {
            "answer": answer,
            "observed_facts": [],
            "simulated_context": [],
            "inferences": [bundle.missing_or_unsupported],
        }

    intent = bundle.intent
    rec = bundle.records

    if intent == "multi_event_investigation":
        requested_ids = rec.get("requested_event_ids", [])
        missing_ids = rec.get("missing_event_ids", [])
        event_items = rec.get("events", [])

        # Each item is normally {"event": <event row>, "track_history": <summary>}.
        # Accept a direct event row as well, so this formatter remains defensive.
        normalized_items: list[tuple[dict[str, Any], Any]] = []
        for item in event_items:
            if not isinstance(item, dict):
                continue
            event = item.get("event", item)
            if isinstance(event, dict):
                normalized_items.append((event, item.get("track_history")))

        def _event_id(event: dict[str, Any]) -> str:
            return str(event.get("source_event_id") or event.get("event_id") or event.get("id") or "Unknown event")

        def _confidence_range(values: Any) -> str:
            if not isinstance(values, (list, tuple)):
                return "—"
            parsed: list[float] = []
            for value in values:
                try:
                    parsed.append(float(value))
                except (TypeError, ValueError):
                    continue
            if not parsed:
                return "—"
            return f"{min(parsed):.3f}–{max(parsed):.3f}"

        def _cell(value: Any) -> str:
            if value is None or value == "":
                return "—"
            return str(value).replace("|", "\\|").replace("\n", " ")

        observed_facts.append(
            f"Retrieved `{len(normalized_items)}` of `{len(requested_ids)}` requested event records from SQLite."
        )
        if normalized_items:
            observed_facts.append(
                "The comparison below uses stored event fields, including sequence, track, object class, "
                "frame span, observation count, confidence range, severity, and status."
            )

        table_rows: list[str] = []
        track_groups: dict[tuple[str, str], list[str]] = {}
        simulated_zones: set[str] = set()

        for event, track_history in normalized_items:
            event_id = _event_id(event)
            sequence_id = str(event.get("sequence_id") or "—")
            track_id = event.get("track_id")
            object_class = event.get("object_class") or "—"
            frame_range = f"{event.get('first_frame', '—')}–{event.get('last_frame', '—')}"
            observation_count = event.get("observation_count")
            confidence = _confidence_range(event.get("confidence_values", []))
            severity = event.get("severity") or "—"
            status = event.get("status") or "—"
            event_type = event.get("event_type") or "—"

            table_rows.append(
                "| " + " | ".join(
                    _cell(value)
                    for value in (
                        event_id,
                        event_type,
                        object_class,
                        sequence_id,
                        track_id,
                        frame_range,
                        observation_count,
                        confidence,
                        severity,
                        status,
                    )
                ) + " |"
            )

            if event.get("sequence_id") is not None and track_id is not None:
                key = (str(event["sequence_id"]), str(track_id))
                track_groups.setdefault(key, []).append(event_id)

            if event.get("zone_is_simulated"):
                zone = event.get("zone_name") or event.get("zone_id") or "unnamed demo zone"
                simulated_zones.add(str(zone))

            # Track-history values are supporting context, not a replacement for
            # the event row. Include only fields that are actually present.
            if isinstance(track_history, dict):
                history_count = track_history.get("observation_count")
                if history_count is not None:
                    observed_facts.append(
                        f"Track `{track_id}` in sequence `{sequence_id}` has `{history_count}` observations "
                        "in its retrieved track-history summary."
                    )

        observed_facts.append(
            f"The retrieved events cover `{len(track_groups)}` distinct sequence-local track reference(s)."
        )

        repeated_track_groups = [
            (sequence_id, track_id, event_ids)
            for (sequence_id, track_id), event_ids in track_groups.items()
            if len(event_ids) > 1
        ]
        if repeated_track_groups:
            group_lines = [
                f"- Sequence `{sequence_id}`, track `#{track_id}`: {', '.join(f'`{event_id}`' for event_id in event_ids)}"
                for sequence_id, track_id, event_ids in repeated_track_groups
            ]
            inferences.append(
                "These event records share the same sequence-local track reference:\n" + "\n".join(group_lines)
            )
        else:
            inferences.append(
                "No two retrieved event records share the same `(sequence_id, track_id)` reference."
            )

        if missing_ids:
            inferences.append(
                "The following requested IDs were not found in the database: "
                + ", ".join(f"`{event_id}`" for event_id in missing_ids)
                + ". The retrieved records are still shown above; missing IDs are not treated as evidence."
            )

        inferences.append(
            "Track IDs are sequence-local. The same numeric track ID in different sequences must not be "
            "treated as the same tracked object."
        )
        inferences.append(
            "Frame numbers are local to each source sequence; frame numbers from different sequences do "
            "not establish synchronized real-world times."
        )
        inferences.append(
            "A detection or rule-generated event does not by itself establish unauthorized access, "
            "malicious intent, or a person's identity."
        )

        if simulated_zones:
            simulated_context.append(
                "The following event zone(s) are marked as simulated in the stored records: "
                + ", ".join(f"`{zone}`" for zone in sorted(simulated_zones))
                + ". They are demo-zone context, not verified real-world perimeter boundaries."
            )
        elif normalized_items:
            simulated_context.append(
                "Interpret any zone-related labels using each event's stored `zone_is_simulated` field; "
                "the retrieved records do not establish a verified real-world perimeter."
            )

        header = (
            "### Multi-Event Investigation\n\n"
            f"**Requested event IDs:** {', '.join(f'`{event_id}`' for event_id in requested_ids) or 'None'}\n\n"
            f"**Retrieved:** {len(normalized_items)} / {len(requested_ids)}"
        )
        table = (
            "| Event ID | Event type | Object | Sequence | Track | Frame range | Observations | Confidence range | Severity | Status |\n"
            "|---|---|---|---|---:|---:|---:|---:|---|---|\n"
            + "\n".join(table_rows)
            if table_rows
            else "No requested event records were retrieved."
        )
        answer_parts = [header, "**Evidence Comparison**\n\n" + table]
        if simulated_context:
            answer_parts.append("**Simulated Context**\n\n" + "\n".join(f"- {item}" for item in simulated_context))
        if inferences:
            answer_parts.append("**Analytical Assessment**\n\n" + "\n".join(f"- {item}" for item in inferences))
        answer = "\n\n".join(answer_parts)

    elif intent == "explain_event":
        ev = rec["event"]
        ev_id = ev.get("source_event_id") or f"EVT-DB-{ev['id']}"
        frames = ev.get("evidence_frame_ids", [])
        confs = ev.get("confidence_values", [])
        observed_facts.append(
            f"Model detections in sequence `{ev['sequence_id']}` tracked `{ev.get('object_class')}` "
            f"track `#{ev.get('track_id')}` across frames `{ev.get('first_frame')}`–`{ev.get('last_frame')}` "
            f"({ev.get('observation_count')} observations)."
        )
        if frames:
            observed_facts.append(f"Evidence frames: {', '.join(str(f) for f in frames)}.")
        if confs:
            observed_facts.append(
                f"Stored detection confidences range from `{min(confs):.4f}` to `{max(confs):.4f}`."
            )
        if ev.get("zone_is_simulated"):
            simulated_context.append(
                f"Zone `{ev.get('zone_name') or ev.get('zone_id')}` is a **simulated demo zone** in normalized image coordinates, not a real-world perimeter."
            )
        inferences.append(
            f"Rule classification: `{ev['event_type']}` (severity `{ev.get('severity')}`, status `{ev.get('status')}`). "
            f"{ev.get('explanation') or ''}"
        )
        if "VEHICLE" in str(ev["event_type"]):
            inferences.append(
                "Note: Vehicle presence in a demo zone does not establish unauthorized status without authorization records."
            )
        answer = (
            f"### Event `{ev_id}` — `{ev['event_type']}`\n\n"
            f"**Observed Evidence (YOLO11n + ByteTrack B2):**\n"
            + "\n".join(f"- {f}" for f in observed_facts)
            + ("\n\n**Simulated Context:**\n" + "\n".join(f"- {s}" for s in simulated_context) if simulated_context else "")
            + "\n\n**Analytical Assessment:**\n"
            + "\n".join(f"- {i}" for i in inferences)
        )

    elif intent == "explain_alert":
        al = rec["alert"]
        if al.get("data_source_classification") == "simulated_telemetry":
            simulated_context.append(
                f"Alert `{al['alert_id']}` originates from **simulated telemetry** (`source='simulated'`), not real VisDrone flight hardware."
            )
            tel_hits = al.get("telemetry_evidence", [])
            if tel_hits:
                simulated_context.append(
                    f"Supporting simulated telemetry sample IDs: {', '.join(str(t['id']) for t in tel_hits)} "
                    f"(scenario `{tel_hits[0].get('scenario')}`)."
                )
        else:
            observed_facts.append(
                f"Linked to event `{al.get('source_event_id')}` in sequence `{al.get('sequence_id')}`, "
                f"track `#{al.get('related_track_id')}`, frames `{al.get('supporting_frame_ids')}`."
            )
        inferences.append(
            f"Deterministic rule `{al['rule_id']}` triggered `{al['event_type']}` at severity `{al['severity']}` (status `{al['status']}`). "
            f"{al['explanation']}"
        )
        parts = [f"### Alert `{al['alert_id']}` — `{al['event_type']}` (`{al['severity'].upper()}`)"]
        if observed_facts:
            parts.append("**Observed Evidence:**\n" + "\n".join(f"- {f}" for f in observed_facts))
        if simulated_context:
            parts.append("**Simulated Context:**\n" + "\n".join(f"- {s}" for s in simulated_context))
        parts.append("**Rule Assessment:**\n" + "\n".join(f"- {i}" for i in inferences))
        answer = "\n\n".join(parts)

    elif intent == "track_history":
        th = rec["track_history"]
        observed_facts.append(
            f"Track `#{th['track_id']}` in sequence `{th['sequence_id']}` is classified as `{th['object_class']}` "
            f"with `{th['observation_count']}` model observations from frame `{th['first_frame']}` to `{th['last_frame']}`."
        )
        observed_facts.append(
            f"Confidence min/avg/max: `{th['min_confidence']}` / `{th['avg_confidence']}` / `{th['max_confidence']}`."
        )
        observed_facts.append(
            f"Observed frame numbers: {', '.join(str(f) for f in th['frame_numbers'][:25])}"
            + (" ..." if len(th["frame_numbers"]) > 25 else "")
        )
        if th["related_events"]:
            ev_list = ", ".join(
                f"{e.get('source_event_id')} ({e['event_type']})" for e in th["related_events"]
            )
            inferences.append(f"Associated demo-zone events: {ev_list}.")
            simulated_context.append("Associated events use a simulated demo monitoring zone.")
        else:
            inferences.append("No zone or loitering events were triggered for this track.")
        answer = (
            f"### Track `#{th['track_id']}` in `{th['sequence_id']}`\n\n"
            + "**Observed Track History:**\n" + "\n".join(f"- {f}" for f in observed_facts)
            + ("\n\n**Simulated Context:**\n" + "\n".join(f"- {s}" for s in simulated_context) if simulated_context else "")
            + "\n\n**Analytical Summary:**\n" + "\n".join(f"- {i}" for i in inferences)
        )

    elif intent == "track_lookup_across_sequences":
        matches = rec.get("matching_tracks", [])
        observed_facts.append(f"Found `{len(matches)}` sequence-scoped track record(s) matching the requested track ID.")
        lines = [
            f"- Sequence `{m['sequence_id']}` | track `#{m['track_id']}` | `{m['object_class']}` | "
            f"frames `{m['first_frame']}`–`{m['last_frame']}` ({m['observation_count']} obs)"
            for m in matches
        ]
        inferences.append("Track IDs in ByteTrack B2 are sequence-local, not global across VisDrone sequences.")
        answer = (
            f"### Sequence-Scoped Track Matches ({len(matches)})\n\n"
            + ("\n".join(lines) if lines else "No matching tracks found.")
            + "\n\n*Note: Track IDs are sequence-local; specify a sequence ID (e.g. `uav0000009_03358_v`) for full track history.*"
        )

    elif intent == "sequence_summary":
        if "sequence_summary" in rec:
            ev = rec["sequence_summary"]
            seq_id = ev["sequence_id"]
            top_cls = ", ".join(f"{c['object_class']} ({c['count']})" for c in ev.get("class_counts", [])[:5]) or "none"
            observed_facts.append(
                f"Sequence `{seq_id}` has `{ev['sampled_frames_count']}` sampled frames, "
                f"`{ev['total_detections']}` model detections across `{ev['unique_track_count']}` sequence-local tracks ({top_cls})."
            )
            if ev.get("total_events", 0) > 0:
                simulated_context.append("Events reference `DEMO_VEHICLE_MONITORING_ZONE` (`zone_is_simulated=true`).")
                inferences.append(
                    f"Recorded `{ev['total_events']}` demo-zone events: {', '.join(ev['relevant_event_ids'][:10])}."
                )
            answer = (
                f"### Sequence Summary: `{seq_id}`\n\n"
                f"- **Sampled Frames:** {ev['sampled_frames_count']}\n"
                f"- **Model Detections:** {ev['total_detections']:,} across {ev['unique_track_count']} sequence-local tracks\n"
                f"- **Top Classes:** {top_cls}\n"
                f"- **Demo-Zone Events:** {ev['total_events']} (`{ev['event_counts_by_type']}`)\n"
            )
        else:
            ov = rec.get("overview", {})
            ev_dist = ov.get("event_type_distribution", [])
            dist_str = ", ".join(f"{d['event_type']}: {d['count']}" for d in ev_dist) or "none"
            observed_facts.append(
                f"Dataset spans `{ov.get('total_sequences')}` sequences, `{ov.get('total_frames')}` sampled frames, "
                f"`{ov.get('total_detections')}` detections, and `{ov.get('total_events')}` recorded events ({dist_str})."
            )
            simulated_context.append("All recorded visual events reference simulated `DEMO_VEHICLE_MONITORING_ZONE`.")
            ev_lines = "\n".join(f"  - `{d['event_type']}`: `{d['count']}`" for d in ev_dist)
            answer = (
                "### Dataset & Security Events Summary\n\n"
                + f"- **Sequences ({ov.get('total_sequences')}):** {', '.join(ov.get('sequences', [])[:8])}...\n"
                + f"- **Total Sampled Frames:** {ov.get('total_frames'):,}\n"
                + f"- **Total Detections:** {ov.get('total_detections'):,}\n"
                + f"- **Total Demo-Zone Events:** {ov.get('total_events'):,}\n"
                + (f"{ev_lines}\n" if ev_lines else "")
                + "\n*Specify a sequence ID (for example `uav0000009_03358_v`) to inspect one sequence in detail.*"
            )

    elif intent == "object_classes_summary":
        cls_dist = rec.get("class_distribution", [])
        seq_id = rec.get("sequence_id")
        observed_facts.append(
            f"Retrieved `{len(cls_dist)}` detected object classes (`{rec.get('total_detections')}` total detections)"
            + (f" in `{seq_id}`." if seq_id else " across all 17 sequences.")
        )
        lines = [f"- `{c['object_class']}`: `{c['count']:,}` detections" for c in cls_dist]
        answer = (
            "### Detected Object Classes" + (f" (`{seq_id}`)" if seq_id else "") + "\n\n"
            + "\n".join(lines)
        )

    elif intent == "frame_detections":
        fn = rec["frame_number"]
        dets = rec.get("detections", [])
        seq_id = rec.get("sequence_id")
        observed_facts.append(
            f"Retrieved `{len(dets)}` stored model detections for frame `{fn}`"
            + (f" in sequence `{seq_id}`." if seq_id else f" across sequences {rec.get('sequences_with_frame')}.")
        )
        lines = [
            f"- `{d['sequence_id']}` | track `#{d.get('track_id')}` | `{d['object_class']}` | conf `{d['confidence']:.3f}` | bbox `[{d['bbox_x1']:.1f}, {d['bbox_y1']:.1f}, {d['bbox_x2']:.1f}, {d['bbox_y2']:.1f}]`"
            for d in dets[:15]
        ]
        answer = (
            f"### Detections in Frame `{fn}`" + (f" (`{seq_id}`)" if seq_id else "") + "\n\n"
            + "\n".join(lines)
        )

    elif intent == "query_alerts":
        alerts = rec["alerts"]
        total = rec["total_matching_alerts"]
        observed_facts.append(f"Found `{total}` matching alerts in SQLite (showing top `{len(alerts)}`).")
        lines = [
            f"- **`{a['alert_id']}`** [`{a['severity'].upper()}` | `{a['status']}`] — {a['event_type']} "
            + (f"(seq `{a['sequence_id']}`, track `#{a['related_track_id']}`)" if a.get("sequence_id") else "(simulated telemetry)")
            for a in alerts[:15]
        ]
        answer = f"### Alerts (`{total}` matching)\n\n" + ("\n".join(lines) if lines else "No matching alerts found.")

    elif intent == "loitering_events":
        evs = rec["events"]
        observed_facts.append(f"Found `{len(evs)}` `POTENTIAL_PERSON_LOITERING` events in SQLite.")
        simulated_context.append("Loitering flags are deterministic persistence heuristics inside a simulated demo zone; suspicious intent is not inferred from presence alone.")
        lines = [
            f"- **`{e.get('source_event_id')}`** — seq `{e['sequence_id']}`, track `#{e['track_id']}`, frames `{e['first_frame']}`–`{e['last_frame']}`, {e['observation_count']} obs, evidence frames `{e['evidence_frame_ids']}`"
            for e in evs
        ]
        answer = (
            f"### Potential Person Loitering Events (`{len(evs)}`)\n\n"
            + ("\n".join(lines) if lines else "None found.")
            + "\n\n*Note: " + simulated_context[0] + "*"
        )

    elif intent == "vehicle_events":
        evs = rec["events"]
        total = rec["total"]
        observed_facts.append(f"Found `{total}` vehicle events across the VisDrone dataset.")
        simulated_context.append("Events reference `DEMO_VEHICLE_MONITORING_ZONE` (`zone_is_simulated=true`). Vehicles are not labelled unauthorized without authorization rules.")
        lines = [
            f"- **`{e.get('source_event_id')}`** [`{e.get('severity')}`] {e['event_type']} — {e.get('object_class')} track `#{e['track_id']}` in `{e['sequence_id']}` (frames `{e['first_frame']}`–`{e['last_frame']}`)"
            for e in evs[:15]
        ]
        answer = (
            f"### Vehicle Events (`{total}` total, showing {len(lines)})\n\n"
            + "\n".join(lines)
            + "\n\n*Simulated Demo Zone Note: " + simulated_context[0] + "*"
        )

    elif intent == "class_detections":
        cls_name = rec["object_class"]
        total = rec["total_detections"]
        sample = rec["sample_detections"]
        observed_facts.append(f"Total `{cls_name}` model detections in database: `{total}`.")
        lines = [
            f"- `{d['sequence_id']}` | frame `{d['frame_number']}` | track `#{d.get('track_id')}` | conf `{d['confidence']:.3f}`"
            for d in sample[:15]
        ]
        answer = (
            f"### `{cls_name}` Detections (`{total}` total, showing {len(lines)})\n\n"
            + ("\n".join(lines) if lines else "No detections found.")
        )

    elif intent == "telemetry_summary":
        alerts = rec["telemetry_alerts"]
        count = rec["telemetry_count"]
        scen = rec.get("scenario")
        scen_label = f" (scenario `{scen}`)" if scen else ""
        simulated_context.append(
            f"Database holds `{count}` simulated telemetry samples{scen_label} (`source='simulated'`) and `{len(alerts)}` matching simulated telemetry alert(s)."
        )
        lines = [f"- **`{a['alert_id']}`** [`{a['severity'].upper()}` | `{a['status']}`] — {a['explanation']}" for a in alerts]
        answer = (
            f"### Simulated Drone Telemetry Summary{scen_label} (`{count}` samples)\n\n"
            + ("\n".join(lines) if lines else "No matching simulated telemetry alerts triggered.")
        )

    elif intent == "events_overview":
        seq_id = rec.get("sequence_id")
        total_ev = rec.get("total_events", 0)
        dist = rec.get("event_type_distribution", [])
        samples = rec.get("sample_events", [])
        observed_facts.append(
            f"Found `{total_ev}` recorded events" + (f" in sequence `{seq_id}`." if seq_id else " across all sequences.")
        )
        simulated_context.append("Recorded visual events use `DEMO_VEHICLE_MONITORING_ZONE` (`zone_is_simulated=true`).")
        dist_lines = [f"- `{d['event_type']}`: `{d['count']}`" for d in dist]
        ev_lines = [
            f"- **`{e.get('source_event_id')}`** [{e.get('severity')}] `{e['event_type']}` — {e.get('object_class')} track `#{e.get('track_id')}` (frames `{e.get('first_frame')}`–`{e.get('last_frame')}`)"
            for e in samples[:10]
        ]
        answer = (
            f"### Recorded Events" + (f" in `{seq_id}`" if seq_id else "") + f" (`{total_ev}` total)\n\n"
            + ("**By Type:**\n" + "\n".join(dist_lines) + "\n\n" if dist_lines else "")
            + ("**Sample Events:**\n" + "\n".join(ev_lines) if ev_lines else "No events found.")
        )

    else:
        ov = rec.get("overview", rec)
        observed_facts.append(
            f"Sequences: `{ov.get('total_sequences')}`, Frames: `{ov.get('total_frames')}`, "
            f"Detections: `{ov.get('total_detections')}`, Sequence-Track Pairs: `{ov.get('total_tracks')}`, "
            f"Events: `{ov.get('total_events')}`, Open Alerts: `{ov.get('open_alerts')}`."
        )
        answer = (
            "### VigiDrone AI Database Overview\n\n"
            + f"- **Sequences:** {ov.get('total_sequences')}\n"
            + f"- **Sampled Frames:** {ov.get('total_frames')}\n"
            + f"- **Model Detections:** {ov.get('total_detections')}\n"
            + f"- **Sequence-Track Pairs:** {ov.get('total_tracks')}\n"
            + f"- **Visual Events (Demo Zone):** {ov.get('total_events')}\n"
            + f"- **Open Alerts:** {ov.get('open_alerts')} (of {ov.get('total_alerts')} total)\n"
        )

    return {
        "answer": answer,
        "observed_facts": observed_facts,
        "simulated_context": simulated_context,
        "inferences": inferences,
    }
