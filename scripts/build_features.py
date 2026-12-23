"""Save a supervised feature table for inspection and later model training."""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.eda import load_daily_energy
from src.feature_engineering import FEATURE_COLUMNS, prepare_supervised


def main() -> None:
    processed = PROJECT_ROOT / "data" / "processed"
    daily = load_daily_energy(processed / "daily_energy.csv")
    supervised = prepare_supervised(daily)
    if supervised.empty:
        raise ValueError("No rows have both a target and all required history.")
    supervised.to_csv(processed / "features.csv", date_format="%Y-%m-%d")
    report = {
        "calendar_days": len(daily),
        "complete_target_days": int(daily.count()),
        "usable_rows": len(supervised),
        "excluded_rows": len(daily) - len(supervised),
        "feature_columns": list(FEATURE_COLUMNS),
        "first_usable_date": supervised.index.min().date().isoformat(),
        "last_usable_date": supervised.index.max().date().isoformat(),
    }
    (processed / "feature_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Feature table saved in {processed / 'features.csv'}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        print(f"Feature preparation failed: {exc}", file=sys.stderr)
        sys.exit(1)
