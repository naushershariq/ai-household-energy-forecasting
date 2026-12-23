"""Download, clean and save daily energy data. Run from any directory."""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import RAW_FILENAME, download_dataset, load_dataset
from src.preprocessing import aggregate_daily, clean_readings


def main() -> None:
    raw_path = PROJECT_ROOT / "data" / "raw" / RAW_FILENAME
    processed_dir = PROJECT_ROOT / "data" / "processed"
    download_dataset(raw_path)
    raw = load_dataset(raw_path)
    cleaned = clean_readings(raw)
    daily = aggregate_daily(cleaned)
    report = {
        "raw_rows": len(raw),
        "raw_columns": len(raw.columns),
        "cleaned_minute_rows": len(cleaned),
        "cleaned_measurement_columns": len(cleaned.columns),
        "missing_active_power_minutes": int(cleaned["Global_active_power"].isna().sum()),
        "daily_rows": len(daily),
        "daily_columns": len(daily.columns),
        "complete_days": int(daily["energy_kwh"].notna().sum()),
        "incomplete_days": int(daily["energy_kwh"].isna().sum()),
        "first_date": daily.index.min().date().isoformat(),
        "last_date": daily.index.max().date().isoformat(),
    }
    processed_dir.mkdir(parents=True, exist_ok=True)
    daily.to_csv(processed_dir / "daily_energy.csv", date_format="%Y-%m-%d")
    (processed_dir / "quality_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    print(f"Saved processed files in {processed_dir}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        print(f"Data preparation failed: {exc}", file=sys.stderr)
        sys.exit(1)
