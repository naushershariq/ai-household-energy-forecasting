"""Chronological model selection and held-out evaluation."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from .evaluate import regression_metrics
from .feature_engineering import FEATURE_COLUMNS

RANDOM_SEED = 42
TARGET = "energy_kwh"


class SeasonalNaiveRegressor(RegressorMixin, BaseEstimator):
    """Predict the consumption from the same weekday one week earlier."""

    def fit(self, X, y=None):
        if "lag_7" not in X.columns:
            raise ValueError("Seasonal naive requires the lag_7 feature.")
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        check_is_fitted(self, "n_features_in_")
        return X["lag_7"].to_numpy(dtype=float)


def make_models() -> dict:
    """Create fresh estimators with fixed settings."""
    return {
        "seasonal_naive": SeasonalNaiveRegressor(),
        "random_forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=3, random_state=RANDOM_SEED, n_jobs=1
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, l2_regularization=1.0,
            random_state=RANDOM_SEED, early_stopping=False,
        ),
    }


def load_feature_table(path: Path) -> pd.DataFrame:
    """Load the prepared table and validate its dates and numeric columns."""
    frame = pd.read_csv(path)
    required = {"date", TARGET, *FEATURE_COLUMNS}
    if frame.empty or not required.issubset(frame.columns):
        raise ValueError("Feature CSV must contain dates, all features and the target.")
    dates = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="raise")
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError("Feature dates must be valid and unique.")
    values = frame.loc[:, [*FEATURE_COLUMNS, TARGET]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(values.to_numpy(dtype=float)).all() or (values[TARGET] < 0).any():
        raise ValueError("Features and targets must be finite, with nonnegative targets.")
    values.index = pd.DatetimeIndex(dates, name="date")
    return values.sort_index()


def chronological_split(frame: pd.DataFrame) -> tuple:
    """Split usable rows in date order into 70%, 15% and 15% periods."""
    if not isinstance(frame.index, pd.DatetimeIndex) or not frame.index.is_monotonic_increasing:
        raise ValueError("Rows must be ordered by date.")
    if frame.index.has_duplicates:
        raise ValueError("Dates must be unique.")
    train_end = int(len(frame) * 0.70)
    validation_end = int(len(frame) * 0.85)
    parts = (frame.iloc[:train_end], frame.iloc[train_end:validation_end], frame.iloc[validation_end:])
    if min(map(len, parts)) < 2:
        raise ValueError("Each chronological split needs at least two rows.")
    return parts


@threadpool_limits.wrap(limits=1)
def train_and_evaluate(frame: pd.DataFrame) -> tuple:
    """Select by validation MAE, then evaluate refitted models on the test period."""
    train, validation, test = chronological_split(frame)
    columns = list(FEATURE_COLUMNS)
    candidates = make_models()
    validation_predictions = pd.DataFrame({"actual": validation[TARGET]})
    validation_metrics = {}
    for name, model in candidates.items():
        model.fit(train[columns], train[TARGET])
        predicted = model.predict(validation[columns])
        validation_predictions[name] = predicted
        validation_metrics[name] = regression_metrics(validation[TARGET], predicted)

    selected = min(validation_metrics, key=lambda name: validation_metrics[name]["mae"])
    # Selection is locked before any test predictions or metrics are calculated.
    development = pd.concat([train, validation])
    test_predictions = pd.DataFrame({"actual": test[TARGET]})
    test_metrics = {}
    selected_model = None
    for name, candidate in candidates.items():
        model = clone(candidate).fit(development[columns], development[TARGET])
        predicted = model.predict(test[columns])
        test_predictions[name] = predicted
        test_metrics[name] = regression_metrics(test[TARGET], predicted)
        if name == selected:
            selected_model = model

    def period(part):
        return {"rows": len(part), "start": part.index[0].date().isoformat(),
                "end": part.index[-1].date().isoformat()}

    report = {
        "selected_model": selected,
        "selection_metric": "validation_mae",
        "random_seed": RANDOM_SEED,
        "feature_columns": columns,
        "target": TARGET,
        "sklearn_version": sklearn.__version__,
        "protocol": "One-day-ahead using observed prior days. Test models refit on train and validation.",
        "splits": {"train": period(train), "validation": period(validation), "test": period(test)},
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "saved_model_training": "train and validation only",
    }
    return selected_model, report, validation_predictions, test_predictions


def save_training_artifacts(frame: pd.DataFrame, project_root: Path) -> dict:
    """Save the selected estimator and reproducible evaluation outputs."""
    model, report, validation, test = train_and_evaluate(frame)
    model_dir = project_root / "models"
    report_dir = project_root / "reports" / "model_evaluation"
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "selected_model.joblib")
    (model_dir / "metadata.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    rows = [
        {"split": split, "model": name, **metrics}
        for split in ("validation", "test")
        for name, metrics in report[f"{split}_metrics"].items()
    ]
    pd.DataFrame(rows).to_csv(report_dir / "metrics.csv", index=False)
    validation.to_csv(report_dir / "validation_predictions.csv", index_label="date", date_format="%Y-%m-%d")
    test.to_csv(report_dir / "test_predictions.csv", index_label="date", date_format="%Y-%m-%d")
    return report
