"""Isolated Gemini client for VigiDrone AI with multi-key rotation & cooldown.

Reads GEMINI_API_KEYS (list or comma-separated) and/or GEMINI_API_KEY securely
from Streamlit secrets (`st.secrets`) first, falling back to Settings / env.
Never sends the full database and never logs, prints, or exposes API keys.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from typing import Any, Callable, Optional

from config.settings import Settings, get_settings

LOGGER = logging.getLogger("vigidrone.services.gemini")

SYSTEM_INSTRUCTION = (
    "You are VigiDrone AI, an evidence-grounded drone security analyst. "
    "Answer ONLY using the structured database evidence provided in the prompt. "
    "Never invent event IDs, track IDs, frame numbers, GPS coordinates, object identities, "
    "vehicle colours, movement paths, or timestamps. Clearly distinguish: "
    "(1) Model Detections, (2) Rule-Generated Events, and "
    "(3) Simulated Telemetry / Simulated Demo Zones. "
    "Do not label an observed vehicle unauthorized without supporting authorization rules, "
    "and do not infer suspicious intent from a person's presence alone. Cite exact event IDs, "
    "alert IDs, sequence IDs, track IDs, and frame numbers from the provided evidence."
)

# Process-local cooldown registry keyed by SHA-256 fingerprint (never raw API keys)
_COOLDOWN_LOCK = threading.Lock()
_KEY_COOLDOWNS: dict[str, float] = {}


def reset_key_cooldowns() -> None:
    """Clear all in-memory key cooldown timestamps (primarily for testing)."""
    with _COOLDOWN_LOCK:
        _KEY_COOLDOWNS.clear()


def _key_fingerprint(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]


def _parse_key_collection(raw: Any) -> list[str]:
    """Parse list/tuple or comma/newline-delimited string into clean non-empty keys."""
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        items = [str(x).strip() for x in raw]
    elif isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return []
        items = [part.strip() for part in stripped.replace("\n", ",").split(",")]
    else:
        items = [str(raw).strip()]
    return [k for k in items if k]


def _read_streamlit_secret(key: str) -> Any:
    """Safely read a secret from st.secrets without raising outside Streamlit."""
    try:
        import streamlit as st

        return st.secrets.get(key, None)
    except Exception:
        return None


def _classify_error(exc: Exception, api_keys: list[str]) -> tuple[str, str]:
    """Return (error_category, sanitized_reason) without exposing any key."""
    msg = str(exc)
    for key in api_keys:
        if key and key in msg:
            msg = msg.replace(key, "[REDACTED]")
    lowered = msg.lower()
    if (
        "429" in lowered
        or "resourceexhausted" in lowered
        or "resource_exhausted" in lowered
        or "quota" in lowered
        or "rate limit" in lowered
    ):
        return "rate_limit", "Gemini API quota or rate limit exceeded; using deterministic fallback."
    if (
        "401" in lowered
        or "403" in lowered
        or "unauthenticated" in lowered
        or "api key not valid" in lowered
        or "api_key_invalid" in lowered
        or "access_token_type_unsupported" in lowered
        or "permission_denied" in lowered
    ):
        return "auth", "Gemini API authentication failed (invalid or unsupported API key); using deterministic fallback."
    return "transient", f"Gemini unavailable ({type(exc).__name__}); using deterministic fallback."


class GeminiService:
    """Wrapper over google-generativeai with multi-key rotation, cooldown & fallback safety."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        *,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._clock = clock or time.monotonic

    def _resolve_api_keys(self) -> tuple[list[str], str]:
        """Return deduplicated (api_keys, source_label) without exposing key values."""
        collected: list[str] = []
        sources: list[str] = []

        if self.settings.use_streamlit_secrets:
            sec_multi = _parse_key_collection(_read_streamlit_secret("GEMINI_API_KEYS"))
            if sec_multi:
                collected.extend(sec_multi)
                sources.append("st.secrets[GEMINI_API_KEYS]")
            sec_single = _parse_key_collection(_read_streamlit_secret("GEMINI_API_KEY"))
            if sec_single:
                collected.extend(sec_single)
                sources.append("st.secrets[GEMINI_API_KEY]")

        cfg_multi = _parse_key_collection(self.settings.gemini_api_keys)
        if cfg_multi:
            collected.extend(cfg_multi)
            sources.append("settings.gemini_api_keys")
        cfg_single = _parse_key_collection(self.settings.gemini_api_key)
        if cfg_single:
            collected.extend(cfg_single)
            sources.append("settings.gemini_api_key")

        if self.settings.use_streamlit_secrets:
            env_multi = _parse_key_collection(os.environ.get("GEMINI_API_KEYS", ""))
            if env_multi:
                collected.extend(env_multi)
                sources.append("env[GEMINI_API_KEYS]")
            env_single = _parse_key_collection(os.environ.get("GEMINI_API_KEY", ""))
            if env_single:
                collected.extend(env_single)
                sources.append("env[GEMINI_API_KEY]")

        deduped: list[str] = []
        seen: set[str] = set()
        for k in collected:
            if k not in seen:
                seen.add(k)
                deduped.append(k)

        source_label = ", ".join(dict.fromkeys(sources)) if sources else "none"
        return deduped, source_label

    def _resolve_model_name(self) -> str:
        if self.settings.use_streamlit_secrets:
            secret_model = _read_streamlit_secret("GEMINI_MODEL")
            if secret_model and str(secret_model).strip():
                return str(secret_model).strip()
        return self.settings.gemini_model

    @property
    def key_source(self) -> str:
        _, source = self._resolve_api_keys()
        return source

    @property
    def key_count(self) -> int:
        keys, _ = self._resolve_api_keys()
        return len(keys)

    @property
    def is_configured(self) -> bool:
        keys, _ = self._resolve_api_keys()
        return bool(self.settings.gemini_enabled and keys)

    def _active_keys(self, all_keys: list[str]) -> list[tuple[int, str]]:
        """Return (1-based_slot, key) pairs not currently in cooldown."""
        now = self._clock()
        active: list[tuple[int, str]] = []
        with _COOLDOWN_LOCK:
            for idx, key in enumerate(all_keys, start=1):
                fp = _key_fingerprint(key)
                until = _KEY_COOLDOWNS.get(fp, 0.0)
                if now >= until:
                    active.append((idx, key))
        return active

    def _mark_cooldown(self, key: str, duration_seconds: Optional[float] = None) -> None:
        cooldown = (
            float(duration_seconds)
            if duration_seconds is not None
            else float(self.settings.gemini_key_cooldown_seconds)
        )
        if cooldown <= 0:
            return
        fp = _key_fingerprint(key)
        until = self._clock() + cooldown
        with _COOLDOWN_LOCK:
            _KEY_COOLDOWNS[fp] = until

    def _invoke_model(self, api_key: str, model_name: str, prompt: str) -> str:
        """Execute a single Gemini generate_content call (overridable in tests)."""
        import google.generativeai as genai  # type: ignore

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(
            model_name=model_name,
            system_instruction=SYSTEM_INSTRUCTION,
        )
        response = model.generate_content(prompt)
        return (getattr(response, "text", None) or "").strip()

    def _execute_with_rotation(
        self,
        prompt: str,
        *,
        parse_json: bool = False,
    ) -> tuple[Optional[Any], Optional[str]]:
        """Try active keys sequentially with failover & cooldown on quota/auth/errors."""
        if not self.settings.gemini_enabled:
            return None, "Gemini integration is disabled via GEMINI_ENABLED=false."

        all_keys, _ = self._resolve_api_keys()
        if not all_keys:
            return None, "GEMINI_API_KEY / GEMINI_API_KEYS is not configured; using deterministic fallback."

        active = self._active_keys(all_keys)
        if not active:
            return None, (
                f"All {len(all_keys)} configured Gemini API key(s) are temporarily cooled down; "
                "using deterministic fallback."
            )

        model_name = self._resolve_model_name()
        last_reason = "Gemini unavailable; using deterministic fallback."
        total_keys = len(all_keys)

        for slot, api_key in active:
            try:
                raw_text = self._invoke_model(api_key, model_name, prompt)
                if not raw_text:
                    last_reason = "Gemini returned an empty response; using deterministic fallback."
                    LOGGER.warning("Gemini key slot %s/%s returned empty response", slot, total_keys)
                    continue

                if not parse_json:
                    return raw_text, None

                cleaned = raw_text
                if cleaned.startswith("```"):
                    cleaned = cleaned.strip("`")
                    if cleaned.lower().startswith("json"):
                        cleaned = cleaned[4:].strip()
                parsed = json.loads(cleaned)
                if not isinstance(parsed, dict) or not (
                    parsed.get("what_happened") or parsed.get("one_sentence_summary")
                ):
                    last_reason = "Gemini returned an incomplete summary structure; using deterministic fallback."
                    LOGGER.warning("Gemini key slot %s/%s returned incomplete JSON", slot, total_keys)
                    continue
                return parsed, None
            except json.JSONDecodeError:
                last_reason = "Gemini returned malformed JSON summary; using deterministic fallback."
                LOGGER.warning("Gemini key slot %s/%s returned invalid JSON", slot, total_keys)
            except ImportError as exc:
                return None, f"google-generativeai package unavailable: {type(exc).__name__}"
            except Exception as exc:  # noqa: BLE001
                category, reason = _classify_error(exc, all_keys)
                last_reason = reason
                if category in ("rate_limit", "auth"):
                    self._mark_cooldown(api_key)
                LOGGER.warning(
                    "Gemini key slot %s/%s failed (%s): %s",
                    slot,
                    total_keys,
                    category,
                    reason,
                )

        return None, last_reason

    def generate_grounded_explanation(
        self,
        question: str,
        evidence_payload: dict[str, Any],
    ) -> tuple[Optional[str], Optional[str]]:
        """Return (text, fallback_reason). Returns (None, reason) if unavailable."""
        prompt = (
            f"User question:\n{question}\n\n"
            f"Retrieved SQLite database evidence (JSON):\n"
            f"{json.dumps(evidence_payload, ensure_ascii=True, default=str)[:14000]}\n\n"
            "Write a concise, well-structured analyst answer in plain English with headings for "
            "'Observed Evidence', 'Simulated Context' (if applicable), and 'Assessment'."
        )
        return self._execute_with_rotation(prompt, parse_json=False)

    def generate_grounded_video_summary(
        self,
        evidence_payload: dict[str, Any],
    ) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        """Generate a human-friendly, evidence-grounded JSON video summary."""
        prompt = (
            "Write a clear, human-friendly security analyst briefing for this drone video sequence "
            "using ONLY the JSON evidence below.\n"
            "STRICT RULES:\n"
            "- Do NOT invent object identities, vehicle colours, GPS/locations, timestamps, movement paths, or intentions.\n"
            "- Do NOT call observed vehicles unauthorized or suspicious without evidence.\n"
            "- Cite ONLY event IDs, track IDs, class names, counts, and frame numbers present in the JSON.\n"
            "- Return ONLY valid JSON with these exact keys:\n"
            "  what_happened (string: 2-4 concise plain-English sentences),\n"
            "  key_observations (list of clear plain-English strings with counts & tracks),\n"
            "  security_events (list of plain-English explanations citing exact EVT IDs & frame spans),\n"
            "  model_detections_note (string distinguishing YOLO11n+ByteTrack B2 predictions),\n"
            "  rule_events_note (string distinguishing deterministic rule-generated events),\n"
            "  simulated_zone_note (string explaining simulated demo-zone context).\n\n"
            f"Sequence evidence JSON:\n{json.dumps(evidence_payload, ensure_ascii=True, default=str)[:14000]}"
        )
        return self._execute_with_rotation(prompt, parse_json=True)
