"""Analyze operational live-network PM counters without claiming fault labels."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.live_pm import sha256_file, summarize_live_pm


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lte", type=Path, required=True)
    parser.add_argument("--nr", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="Downloaded Dataset_01.zip for checksum provenance")
    parser.add_argument("--output", type=Path, default=Path("experiments/external/live_pm_dataset01.json"))
    args = parser.parse_args()
    lte, lte_summary = summarize_live_pm(args.lte, "LTE")
    nr, nr_summary = summarize_live_pm(args.nr, "NR")
    out = args.output.parent
    figure_dir = out / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    result = {"experiment_id": "live-pm-dataset01-next-step-forecast-v1",
        "dataset": {"name": "Performance Management Counters from Live 5G, 4G and 2G Radio Access Network",
            "source_url": "https://zenodo.org/records/17815388", "doi": "10.5281/zenodo.17815388",
            "version": "v1", "article_doi": "10.1038/s41597-026-07723-0", "license": "CC BY 4.0",
            "accessed_at": datetime.now(timezone.utc).isoformat(), "subset": "Dataset_01: LTE 2100 MHz and NR 1800 MHz",
            "archive_expected_md5": "cba4e8c2887c0d9382c6a63736fe5ad5",
            "archive": ({"name": args.archive.name, "bytes": args.archive.stat().st_size,
                         "md5": __import__("hashlib").md5(args.archive.read_bytes()).hexdigest(),
                         "sha256": sha256_file(args.archive)} if args.archive else None)},
        "task": "per-sector one-step 15-minute RB-utilization forecasting; no supervised fault labels",
        "methods": ["persistence: previous observed value", "training-sector-median: median of that sector's chronological training prefix"],
        "split": "within each base-station/sector group, first 80% of rows for train and final 20% for test; evaluate only exactly 15-minute adjacent test pairs",
        "confidence_interval_unit": "base station cluster; percentile bootstrap over station-level paired MAE differences",
        "results": {"LTE": lte_summary, "NR": nr_summary},
        "limitations": ["Operational PM counters are anonymized and time-aggregated to 15-minute intervals.",
            "No fault/anomaly labels are present; these results are forecasting only, not diagnosis or fault detection.",
            "RB utilization depends on carrier bandwidth; Dataset_01 contains LTE 2100 MHz and NR 1800 MHz only.",
            "Sector observations are correlated; station-cluster bootstrap is used for the paired comparison."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    labels = ["LTE persistence", "LTE sector median", "NR persistence", "NR sector median"]
    values = [lte_summary["forecast"]["persistence_mae"], lte_summary["forecast"]["train_sector_median_mae"],
              nr_summary["forecast"]["persistence_mae"], nr_summary["forecast"]["train_sector_median_mae"]]
    plt.figure(figsize=(7, 4)); plt.bar(labels, values); plt.ylabel("MAE of RB utilization (percentage points)");
    plt.xticks(rotation=20, ha="right"); plt.tight_layout(); plt.savefig(figure_dir / "live_pm_forecast_mae.png", dpi=160); plt.close()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
