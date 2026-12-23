"""Generate the next seven days and evaluate recursive forecasts on held-out weeks."""

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.eda import load_daily_energy
from src.forecast import backtest_forecasts, forecast_from_history, load_forecast_model, save_forecast_chart


def main() -> None:
    model, metadata = load_forecast_model(PROJECT_ROOT / "models")
    daily = load_daily_energy(PROJECT_ROOT / "data" / "processed" / "daily_energy.csv")
    forecast, bridge = forecast_from_history(model, daily)
    splits = metadata["splits"]
    if splits["validation"]["end"] >= splits["test"]["start"]:
        raise ValueError("Model training must end before the backtest period.")
    backtest, scores = backtest_forecasts(model, daily, splits["test"]["start"], splits["test"]["end"])
    output = PROJECT_ROOT / "reports" / "forecast"
    output.mkdir(parents=True, exist_ok=True)
    forecast.to_csv(output / "forecast.csv", date_format="%Y-%m-%d")
    backtest.to_csv(output / "backtest_predictions.csv", index=False, date_format="%Y-%m-%d")
    save_forecast_chart(daily, forecast, bridge, output / "forecast.png")
    recent = daily.tail(30)
    report = {
        "model": metadata["selected_model"],
        "dataset_end": daily.index[-1].date().isoformat(),
        "last_complete_day": daily.last_valid_index().date().isoformat(),
        "estimated_bridge": {date.date().isoformat(): float(value) for date, value in bridge.items()},
        "forecast_start": forecast.index[0].date().isoformat(),
        "forecast_end": forecast.index[-1].date().isoformat(),
        "forecast_mean_kwh": float(forecast.mean()),
        "recent_30_day_observed_mean_kwh": float(recent.mean()) if recent.count() else None,
        "recent_30_day_complete_count": int(recent.count()),
        "backtest_protocol": "Weekly origins in held-out test period, seven recursive days, complete targets only.",
        "backtest": scores,
    }
    (output / "forecast_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(forecast.to_string())
    print(json.dumps(report, indent=2))
    print(f"Forecast outputs saved in {output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        print(f"Forecasting failed: {exc}", file=sys.stderr)
        sys.exit(1)
