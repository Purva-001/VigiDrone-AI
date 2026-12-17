"""Dashboard page-loading smoke tests using Streamlit AppTest."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

from config.settings import PROJECT_ROOT


def test_streamlit_all_six_pages_load_cleanly() -> None:
    app_file = PROJECT_ROOT / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=30)
    at.run()
    assert not at.exception

    pages = [
        "Command Centre",
        "Video Analysis",
        "Alert Centre",
        "Drone Telemetry",
        "Frame Explorer",
        "Ask VigiDrone AI",
    ]
    for page_name in pages:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Page {page_name} raised exception: {at.exception}"
