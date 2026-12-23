"""Generate Stage 2 charts from the prepared daily data."""

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.eda import generate_eda, load_daily_energy


def main() -> None:
    daily = load_daily_energy(PROJECT_ROOT / "data" / "processed" / "daily_energy.csv")
    output_dir = PROJECT_ROOT / "reports" / "eda"
    summary = generate_eda(daily, output_dir)
    print(json.dumps(summary, indent=2))
    print(f"Charts saved to {output_dir}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        print(f"EDA failed: {exc}", file=sys.stderr)
        sys.exit(1)
