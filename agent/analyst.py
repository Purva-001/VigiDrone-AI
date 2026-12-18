"""Stateful VigiDrone AI analyst orchestrating SQL retrieval and Gemini/fallback reasoning."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from agent.reasoning import build_deterministic_reasoning
from config.settings import Settings, get_settings
from services.gemini_service import GeminiService
from services.query_engine import QueryBundle, QueryEngine


@dataclass
class AnalystResponse:
    """Grounded response from VigiDroneAnalyst."""

    question: str
    intent: str
    answer: str
    observed_facts: list[str] = field(default_factory=list)
    simulated_context: list[str] = field(default_factory=list)
    inferences: list[str] = field(default_factory=list)
    evidence_refs: dict[str, list[Any]] = field(default_factory=dict)
    tool_calls: list[str] = field(default_factory=list)
    used_gemini: bool = False
    fallback_reason: Optional[str] = None
    raw_evidence: dict[str, Any] = field(default_factory=dict)


class VigiDroneAnalyst:
    """Stateful analyst agent with deterministic SQL tool routing and Gemini explanation."""

    def __init__(
        self,
        *,
        db_path: Optional[Path] = None,
        settings: Optional[Settings] = None,
        gemini_service: Optional[GeminiService] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db_path = db_path or self.settings.database_path
        self.query_engine = QueryEngine(db_path=self.db_path, settings=self.settings)
        self.gemini = gemini_service or GeminiService(settings=self.settings)
        self.history: list[AnalystResponse] = []

    def ask(self, question: str, *, use_gemini: bool = True) -> AnalystResponse:
        """Retrieve SQLite evidence and produce a grounded analyst response.

        Multi-event investigations deliberately use the deterministic comparison
        as the final answer. This prevents an LLM summary from omitting retrieved
        event rows or changing database-backed values. Gemini remains enabled for
        the other query intents.
        """
        bundle: QueryBundle = self.query_engine.route_question(question)
        deterministic = build_deterministic_reasoning(bundle)

        used_gemini = False
        fallback_reason: Optional[str] = None
        final_answer = deterministic["answer"]

        if bundle.missing_or_unsupported is not None:
            # Preserve the explicit deterministic explanation for unsupported or
            # missing evidence; do not ask Gemini to reinterpret an empty result.
            fallback_reason = bundle.missing_or_unsupported
        elif bundle.intent == "multi_event_investigation":
            # The deterministic formatter contains one row for every retrieved
            # event, including partial-result and missing-ID information. Keep it
            # authoritative instead of letting Gemini replace it with a summary.
            fallback_reason = (
                "Deterministic multi-event comparison selected to preserve all "
                "retrieved event records and exact database values."
            )
        elif use_gemini:
            gemini_text, reason = self.gemini.generate_grounded_explanation(
                question=question,
                evidence_payload={
                    "intent": bundle.intent,
                    "evidence_refs": bundle.evidence_refs,
                    "records": bundle.records,
                },
            )
            if gemini_text:
                final_answer = gemini_text
                used_gemini = True
            else:
                fallback_reason = reason
        else:
            fallback_reason = "Deterministic mode selected."

        response = AnalystResponse(
            question=question,
            intent=bundle.intent,
            answer=final_answer,
            observed_facts=deterministic["observed_facts"],
            simulated_context=deterministic["simulated_context"],
            inferences=deterministic["inferences"],
            evidence_refs=bundle.evidence_refs,
            tool_calls=bundle.tool_calls,
            used_gemini=used_gemini,
            fallback_reason=fallback_reason,
            raw_evidence=bundle.records,
        )
        self.history.append(response)
        return response
