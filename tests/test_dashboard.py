"""Exercise dashboard views with small, isolated report fixtures."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import dashboard

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def dashboard_files(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, "PROJECT_ROOT", tmp_path)
    dates = pd.date_range("2020-01-01", periods=40)

    def write_csv(relative, frame):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False, date_format="%Y-%m-%d")

    def write_json(relative, data):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")

    write_csv("data/processed/daily_energy.csv", pd.DataFrame({"date": dates, "energy_kwh": np.arange(40) + 10}))
    write_csv("reports/forecast/forecast.csv", pd.DataFrame({
        "date": pd.date_range("2020-02-10", periods=7), "forecast_kwh": [20.0] * 7,
    }))
    write_json("reports/forecast/forecast_report.json", {
        "model": "random_forest", "dataset_end": "2020-02-09", "estimated_bridge": {},
        "recent_30_day_observed_mean_kwh": 25.0, "backtest": {"overall_metrics": None},
    })
    write_csv("reports/anomalies/anomalies.csv", pd.DataFrame({
        "date": dates, "actual_kwh": 20, "reference_kwh": 10, "threshold_kwh": 18,
        "status": "high", "is_anomaly": True,
    }))
    metrics = [{"split": split, "model": name, "mae": 2, "rmse": 3, "r2": 0.5}
               for split in ("validation", "test") for name in dashboard.MODEL_NAMES]
    write_csv("reports/model_evaluation/metrics.csv", pd.DataFrame(metrics))
    predictions = pd.DataFrame({"date": dates, "actual": 20, **{name: 19 for name in dashboard.MODEL_NAMES}})
    for split in ("validation", "test"):
        write_csv(f"reports/model_evaluation/{split}_predictions.csv", predictions)
    write_json("models/metadata.json", {"selected_model": "random_forest"})
    return tmp_path


@pytest.mark.parametrize("view", [
    "overview_view", "historical_view", "forecast_view", "anomaly_view", "model_view",
])
def test_views_render(dashboard_files, view):
    app = AppTest.from_string(f"from src.dashboard import {view}\n{view}()", default_timeout=30).run()
    assert not app.exception
    assert not app.error
    assert len(app.title) == 1


def test_main_app_and_model_selection(dashboard_files):
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception
    assert app.title[0].value == "Household energy overview"
    models = AppTest.from_string("from src.dashboard import model_view\nmodel_view()", default_timeout=30).run()
    models.selectbox[0].set_value("seasonal_naive").run()
    assert not models.exception
    assert not models.error


def test_missing_data_shows_setup_message(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, "PROJECT_ROOT", tmp_path)
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception
    assert "scripts/download_data.py" in app.error[0].value
