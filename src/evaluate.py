"""Regression metrics for daily energy predictions."""

import math

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(actual, predicted) -> dict:
    """Return metrics, leaving undefined percentage and R² scores blank."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.ndim != 1 or predicted.shape != actual.shape or actual.size == 0:
        raise ValueError("Actual and predicted values must be nonempty matching vectors.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Metrics require finite values.")
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": math.sqrt(mean_squared_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)) if len(actual) >= 2 and np.ptp(actual) > 0 else None,
        "mape_percent": float(np.mean(np.abs((actual - predicted) / actual)) * 100)
        if np.all(actual > 0) else None,
    }
