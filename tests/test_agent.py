"""Stateful analyst agent, multi-key Gemini rotation, cooldown & fallback tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.alert_engine import evaluate_all_alerts
from agent.analyst import VigiDroneAnalyst
from config.settings import Settings
from services import gemini_service as gs_mod
from services.gemini_service import GeminiService, reset_key_cooldowns
from telemetry.telemetry_processor import seed_simulated_telemetry


class _FailingGeminiService(GeminiService):
    @property
    def is_configured(self) -> bool:
        return True

    def generate_grounded_explanation(self, question: str, evidence_payload: dict):
        return None, "Gemini unavailable (ResourceExhausted); using deterministic fallback."


class _MockGeminiService(GeminiService):
    @property
    def is_configured(self) -> bool:
        return True

    def generate_grounded_explanation(self, question: str, evidence_payload: dict):
        return (
            "Observed Evidence: Simulated alert TEL-DELAY-0001 verified in SQLite.",
            None,
        )


def test_analyst_deterministic_fallback_when_api_key_missing(
    initialized_db: Path,
    tmp_settings: Settings,
) -> None:
    seed_simulated_telemetry(db_path=initialized_db, settings=tmp_settings)
    evaluate_all_alerts(db_path=initialized_db, settings=tmp_settings)

    no_key_settings = tmp_settings.model_copy(update={"gemini_api_key": "", "gemini_api_keys": []})
    analyst = VigiDroneAnalyst(db_path=initialized_db, settings=no_key_settings)
    resp = analyst.ask("Explain TEL-DELAY-0001.", use_gemini=True)

    assert resp.used_gemini is False
    assert resp.fallback_reason is not None
    assert "TEL-DELAY-0001" in resp.answer
    assert "simulated" in resp.answer.lower()
    assert len(analyst.history) == 1


def test_analyst_falls_back_on_gemini_error_and_uses_gemini_when_available(
    initialized_db: Path,
    tmp_settings: Settings,
) -> None:
    seed_simulated_telemetry(db_path=initialized_db, settings=tmp_settings)
    evaluate_all_alerts(db_path=initialized_db, settings=tmp_settings)

    failing_analyst = VigiDroneAnalyst(
        db_path=initialized_db,
        settings=tmp_settings,
        gemini_service=_FailingGeminiService(settings=tmp_settings),
    )
    r_fail = failing_analyst.ask("Explain TEL-DELAY-0001.", use_gemini=True)
    assert r_fail.used_gemini is False
    assert "ResourceExhausted" in (r_fail.fallback_reason or "")
    assert "TEL-DELAY-0001" in r_fail.answer

    ok_analyst = VigiDroneAnalyst(
        db_path=initialized_db,
        settings=tmp_settings,
        gemini_service=_MockGeminiService(settings=tmp_settings),
    )
    r_ok = ok_analyst.ask("Explain TEL-DELAY-0001.", use_gemini=True)
    assert r_ok.used_gemini is True
    assert "TEL-DELAY-0001" in r_ok.answer


def test_gemini_reads_st_secrets_multi_keys_and_backward_compatible_single_key(
    tmp_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_key_cooldowns()
    fake_secrets = {
        "GEMINI_API_KEYS": ["k_alpha_1", "k_beta_2", "k_gamma_3"],
        "GEMINI_API_KEY": "k_single_compat",
    }
    monkeypatch.setattr(gs_mod, "_read_streamlit_secret", lambda name: fake_secrets.get(name))

    sec_settings = tmp_settings.model_copy(update={"use_streamlit_secrets": True})
    svc = GeminiService(settings=sec_settings)
    keys, source = svc._resolve_api_keys()
    assert keys == ["k_alpha_1", "k_beta_2", "k_gamma_3", "k_single_compat"]
    assert "st.secrets[GEMINI_API_KEYS]" in source
    assert "st.secrets[GEMINI_API_KEY]" in source
    assert svc.key_count == 4

    # Backward-compatible single GEMINI_API_KEY only
    monkeypatch.setattr(
        gs_mod,
        "_read_streamlit_secret",
        lambda name: "k_only_single" if name == "GEMINI_API_KEY" else None,
    )
    svc_single = GeminiService(settings=sec_settings)
    keys_s, source_s = svc_single._resolve_api_keys()
    assert keys_s == ["k_only_single"]
    assert source_s == "st.secrets[GEMINI_API_KEY]"


def test_gemini_sequential_rotation_cooldown_and_invalid_key_safety(
    initialized_db: Path,
    tmp_settings: Settings,
) -> None:
    reset_key_cooldowns()
    now = [1000.0]
    calls: list[str] = []

    class _RotatingTestService(GeminiService):
        def _invoke_model(self, api_key: str, model_name: str, prompt: str) -> str:
            calls.append(api_key)
            if api_key == "SECRET_QUOTA_KEY_1":
                raise RuntimeError(f"429 ResourceExhausted quota exceeded for {api_key}")
            if api_key == "SECRET_INVALID_KEY_2":
                raise RuntimeError(f"401 Unauthenticated API key not valid: {api_key}")
            return "Observed Evidence: TEL-DELAY-0001 confirmed via rotated key 3."

    cfg = tmp_settings.model_copy(
        update={
            "gemini_api_keys": ["SECRET_QUOTA_KEY_1", "SECRET_INVALID_KEY_2", "SECRET_VALID_KEY_3"],
            "gemini_key_cooldown_seconds": 60.0,
            "use_streamlit_secrets": False,
        }
    )
    svc = _RotatingTestService(settings=cfg, clock=lambda: now[0])

    # First call: tries key 1 (429 -> cooldown), key 2 (401 -> cooldown), succeeds on key 3
    text1, err1 = svc.generate_grounded_explanation("Explain TEL-DELAY-0001.", {"alert": "TEL-DELAY-0001"})
    assert err1 is None
    assert "rotated key 3" in (text1 or "")
    assert calls == ["SECRET_QUOTA_KEY_1", "SECRET_INVALID_KEY_2", "SECRET_VALID_KEY_3"]

    # Second call within cooldown: skips keys 1 & 2, invokes key 3 directly
    calls.clear()
    text2, err2 = svc.generate_grounded_explanation("Explain TEL-DELAY-0001.", {"alert": "TEL-DELAY-0001"})
    assert err2 is None
    assert "rotated key 3" in (text2 or "")
    assert calls == ["SECRET_VALID_KEY_3"]

    # Advance clock past cooldown -> key 1 is tried again
    now[0] += 65.0
    calls.clear()
    text3, err3 = svc.generate_grounded_explanation("Explain TEL-DELAY-0001.", {"alert": "TEL-DELAY-0001"})
    assert err3 is None
    assert calls == ["SECRET_QUOTA_KEY_1", "SECRET_INVALID_KEY_2", "SECRET_VALID_KEY_3"]

    # When ALL keys fail, deterministic fallback runs and NO key appears in reason or answer
    reset_key_cooldowns()
    seed_simulated_telemetry(db_path=initialized_db, settings=cfg)
    evaluate_all_alerts(db_path=initialized_db, settings=cfg)

    class _AllFailService(GeminiService):
        def _invoke_model(self, api_key: str, model_name: str, prompt: str) -> str:
            raise RuntimeError(f"429 ResourceExhausted for {api_key}")

    all_fail_svc = _AllFailService(settings=cfg, clock=lambda: now[0])
    analyst = VigiDroneAnalyst(db_path=initialized_db, settings=cfg, gemini_service=all_fail_svc)
    resp = analyst.ask("Explain TEL-DELAY-0001.", use_gemini=True)
    assert resp.used_gemini is False
    assert "TEL-DELAY-0001" in resp.answer
    for secret_k in ("SECRET_QUOTA_KEY_1", "SECRET_INVALID_KEY_2", "SECRET_VALID_KEY_3"):
        assert secret_k not in (resp.fallback_reason or "")
        assert secret_k not in resp.answer

    # Subsequent call while all keys are in cooldown returns immediately without invoking SDK
    resp_cd = analyst.ask("Explain TEL-DELAY-0001.", use_gemini=True)
    assert resp_cd.used_gemini is False
    assert "cooled down" in (resp_cd.fallback_reason or "").lower()
    reset_key_cooldowns()
