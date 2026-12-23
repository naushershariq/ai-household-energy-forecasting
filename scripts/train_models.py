"""Train and evaluate the three Stage 4 forecasting approaches."""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.train import load_feature_table, save_training_artifacts


def main() -> None:
    frame = load_feature_table(PROJECT_ROOT / "data" / "processed" / "features.csv")
    report = save_training_artifacts(frame, PROJECT_ROOT)
    print(json.dumps(report, indent=2))
    print("Saved selected model in models/ and evaluation outputs in reports/model_evaluation/.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        print(f"Model training failed: {exc}", file=sys.stderr)
        sys.exit(1)
