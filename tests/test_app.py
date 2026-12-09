"""Smoke test: run the Streamlit app headless. Needs the downloaded data."""

from pathlib import Path

import pytest

from asset_reliability import etl, pipeline

needs_data = pytest.mark.skipif(
    not (etl.DEFAULT_RAW / "train_FD001.txt").exists(),
    reason="run python scripts/download_data.py first",
)


def test_risk_flag_bands():
    assert pipeline.risk_flag([5, 30, 31, 60, 61], 30) == ["High", "High", "Watch", "Watch", "OK"]


@needs_data
def test_app_runs_without_errors():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "streamlit_app.py"), default_timeout=180)
    app.run()
    assert not app.exception
    assert app.title[0].value == "Asset Reliability Dashboard"
    # Move the cost slider and rerun: the optimiser must still work.
    app.slider[2].set_value(20.0).run()
    assert not app.exception
