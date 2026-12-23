"""Explainable high-consumption flags using prior daily readings."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .feature_engineering import _daily_calendar

WINDOW_DAYS = 28
MIN_HISTORY = 20
SCALE_MULTIPLIER = 3.0
MAD_TO_SIGMA = 1.4826


def _median_absolute_deviation(values: np.ndarray) -> float:
    observed = values[~np.isnan(values)]
    return float(np.median(np.abs(observed - np.median(observed))))


def detect_high_consumption(daily: pd.Series) -> pd.DataFrame:
    """Flag values above a threshold calculated from earlier calendar days."""
    daily = _daily_calendar(daily)
    past = daily.shift(1)
    window = past.rolling(WINDOW_DAYS, min_periods=MIN_HISTORY)
    reference = window.median()
    mad = window.apply(_median_absolute_deviation, raw=True)
    std = window.std(ddof=0)
    # A zero MAD can occur in a flat or mostly flat window.
    scale = mad.where(mad > 0, std / MAD_TO_SIGMA) * MAD_TO_SIGMA
    threshold = reference + SCALE_MULTIPLIER * scale
    count = past.rolling(WINDOW_DAYS, min_periods=1).count().fillna(0).astype(int)
    method = pd.Series("mad", index=daily.index).where(mad > 0, "standard_deviation")
    method = method.where(reference.notna())
    high = daily.gt(threshold) & daily.notna() & threshold.notna()
    status = pd.Series("normal", index=daily.index)
    status.loc[threshold.isna()] = "insufficient_history"
    status.loc[high] = "high"
    status.loc[daily.isna()] = "missing"
    result = pd.DataFrame({
        "actual_kwh": daily,
        "reference_kwh": reference,
        "threshold_kwh": threshold,
        "history_days": count,
        "threshold_method": method,
        "status": status,
        "is_anomaly": high,
    })
    result.index.name = "date"
    return result


def save_anomaly_chart(results: pd.DataFrame, path) -> None:
    """Save observed consumption, thresholds and flagged dates."""
    fig, ax = plt.subplots(figsize=(12, 4.5))
    try:
        ax.plot(results.index, results.actual_kwh, color="#176b87", linewidth=0.8, label="Complete days")
        ax.plot(results.index, results.threshold_kwh, color="#64748b", linewidth=1,
                linestyle="--", label="High-use threshold")
        high = results.loc[results.is_anomaly]
        ax.scatter(high.index, high.actual_kwh, color="#b45309", s=20, zorder=3, label="Flagged high days")
        ax.set(title="Unusually high daily energy", xlabel="Date", ylabel="Energy (kWh)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)
