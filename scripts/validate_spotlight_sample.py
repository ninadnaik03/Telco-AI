"""Validate ingestion and timestamp replay on a local SpotLight public sample."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.spotlight import load_spotlight_sample


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True, help="SpotLight repository sample directory")
    parser.add_argument("--output", type=Path, default=Path("experiments/external/spotlight_sample_validation.json"))
    args = parser.parse_args()
    sample = load_spotlight_sample(args.data_dir)
    observations = sample.observations
    metric_columns = [column for column in observations if column.startswith(("radio__", "platform__"))]
    result = {"experiment_id": "spotlight-sample-ingestion-replay-v1", "task": "cross-layer ingestion and labeled-window replay",
        "metadata": sample.metadata,
        "observations": {"rows": len(observations), "columns": len(metric_columns),
            "radio_columns": sum(name.startswith("radio__") for name in metric_columns),
            "platform_columns": sum(name.startswith("platform__") for name in metric_columns),
            "first_timestamp": observations.timestamp.min().isoformat(),
            "last_timestamp": observations.timestamp.max().isoformat(),
            "positive_window_rows": int(observations.anomaly_window.sum()),
            "negative_window_rows": int((~observations.anomaly_window).sum()),
            "rows_with_aligned_platform_data": int(observations[[c for c in metric_columns if c.startswith("platform__")]].notna().any(axis=1).sum()),
            "nonempty_radio_metrics_per_column": int(observations[[c for c in metric_columns if c.startswith("radio__")]].notna().sum().gt(0).sum()),
            "nonempty_platform_metrics_per_column": int(observations[[c for c in metric_columns if c.startswith("platform__")]].notna().sum().gt(0).sum())},
        "evaluation_note": "Single public sample / one anomaly scenario. Counts validate ingestion and interval replay only; no predictive performance claim is made."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
