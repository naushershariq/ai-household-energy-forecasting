"""Generate explainable high-consumption flags and a chart."""

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.anomaly_detection import detect_high_consumption, save_anomaly_chart
from src.eda import load_daily_energy


def main() -> None:
    daily = load_daily_energy(PROJECT_ROOT / "data" / "processed" / "daily_energy.csv")
    results = detect_high_consumption(daily)
    output = PROJECT_ROOT / "reports" / "anomalies"
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "anomalies.csv", date_format="%Y-%m-%d")
    results.loc[results.is_anomaly].to_csv(output / "high_days.csv", date_format="%Y-%m-%d")
    save_anomaly_chart(results, output / "anomalies.png")
    summary = {
        "days": len(results),
        "status_counts": {key: int(value) for key, value in results.status.value_counts().items()},
        "method": "Prior 28 days, at least 20 observations, median plus 3 scaled MAD; standard deviation if MAD is zero.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Anomaly reports saved in {output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        print(f"Anomaly detection failed: {exc}", file=sys.stderr)
        sys.exit(1)
