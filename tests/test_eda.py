"""Tests for descriptive summaries and chart generation."""

import json

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

from src.eda import generate_eda, highest_days, load_daily_energy, monthly_summary, weekday_summary


def test_load_preserves_missing_dates(tmp_path):
    path = tmp_path / "daily.csv"
    path.write_text("date,energy_kwh\n2020-01-03,6\n2020-01-01,2\n", encoding="utf-8")
    daily = load_daily_energy(path)
    assert len(daily) == 3
    assert pd.isna(daily.loc["2020-01-02"])
    assert daily.iloc[0] == 2


def test_load_rejects_duplicate_or_negative_values(tmp_path):
    path = tmp_path / "daily.csv"
    path.write_text("date,energy_kwh\n2020-01-01,2\n2020-01-01,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unique"):
        load_daily_energy(path)
    path.write_text("date,energy_kwh\n2020-01-01,-2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="nonnegative"):
        load_daily_energy(path)


def test_summaries_exclude_missing_days():
    daily = pd.Series([2.0, float("nan"), 6.0], index=pd.date_range("2020-01-06", periods=3))
    monthly = monthly_summary(daily)
    assert monthly.iloc[0]["energy_kwh"] == 8
    assert monthly.iloc[0]["complete_days"] == 2
    assert monthly.iloc[0]["coverage"] == pytest.approx(2 / 31)
    assert weekday_summary(daily).iloc[0] == 2
    assert pd.isna(weekday_summary(daily).iloc[1])
    assert highest_days(daily, 1).iloc[0] == 6


def test_generates_charts_and_summary(tmp_path):
    daily = pd.Series(range(1, 41), index=pd.date_range("2020-01-01", periods=40), dtype=float)
    summary = generate_eda(daily, tmp_path)
    assert summary["complete_days"] == 40
    assert summary["highest_day_energy_kwh"] == 40
    assert len(list(tmp_path.glob("*.png"))) == 6
    assert all(path.stat().st_size > 0 for path in tmp_path.glob("*.png"))
    assert json.loads((tmp_path / "summary.json").read_text())["complete_days"] == 40


def test_empty_data_cannot_be_plotted(tmp_path):
    daily = pd.Series([float("nan")], index=pd.date_range("2020-01-01", periods=1))
    with pytest.raises(ValueError, match="complete day"):
        generate_eda(daily, tmp_path)
