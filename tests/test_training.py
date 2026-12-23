"""Tests for chronological evaluation and model artifacts."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from src import train
from src.evaluate import regression_metrics
from src.feature_engineering import FEATURE_COLUMNS


def sample_table():
    frame = pd.DataFrame(10.0, index=pd.date_range("2020-01-01", periods=100),
                         columns=list(FEATURE_COLUMNS))
    frame["energy_kwh"] = 10.0
    frame.index.name = "date"
    return frame


def small_models():
    return {"seasonal_naive": train.SeasonalNaiveRegressor(),
            "constant": DummyRegressor(strategy="constant", constant=12)}


def test_split_is_chronological():
    a, b, c = train.chronological_split(sample_table())
    assert (len(a), len(b), len(c)) == (70, 15, 15)
    assert a.index.max() < b.index.min() < c.index.min()
    with pytest.raises(ValueError, match="ordered"):
        train.chronological_split(sample_table().iloc[::-1])


def test_metrics_handle_zero_and_constant_targets():
    metrics = regression_metrics([0, 2], [1, 1])
    assert metrics["mae"] == 1
    assert metrics["rmse"] == 1
    assert metrics["mape_percent"] is None
    assert regression_metrics([2, 2], [1, 2])["r2"] is None
    assert regression_metrics([2, 4], [1, 4])["mape_percent"] == pytest.approx(25)
    with pytest.raises(ValueError):
        regression_metrics([1], [np.nan])


def test_selection_does_not_use_test_targets(monkeypatch):
    monkeypatch.setattr(train, "make_models", small_models)
    frame = sample_table()
    _, original, _, _ = train.train_and_evaluate(frame)
    frame.iloc[85:, frame.columns.get_loc("energy_kwh")] = 1000
    _, changed, _, _ = train.train_and_evaluate(frame)
    assert original["selected_model"] == changed["selected_model"] == "seasonal_naive"
    assert original["validation_metrics"] == changed["validation_metrics"]
    assert original["test_metrics"] != changed["test_metrics"]


def test_artifacts_can_be_loaded(monkeypatch, tmp_path):
    monkeypatch.setattr(train, "make_models", small_models)
    frame = sample_table()
    report = train.save_training_artifacts(frame, tmp_path)
    saved = joblib.load(tmp_path / "models" / "selected_model.joblib")
    assert np.all(saved.predict(frame[list(FEATURE_COLUMNS)].iloc[-2:]) == 10)
    metadata = json.loads((tmp_path / "models" / "metadata.json").read_text())
    assert metadata["selected_model"] == report["selected_model"]
    predictions = pd.read_csv(tmp_path / "reports" / "model_evaluation" / "test_predictions.csv")
    assert len(predictions) == 15
    assert "actual" in predictions


def test_feature_csv_rejects_missing_values(tmp_path):
    frame = sample_table()
    frame.iloc[0, 0] = np.nan
    path = tmp_path / "features.csv"
    frame.to_csv(path)
    with pytest.raises(ValueError, match="finite"):
        train.load_feature_table(path)
