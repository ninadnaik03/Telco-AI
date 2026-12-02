"""Summarize benchmark results over independent synthetic generation seeds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t


def summarize(paths: list[Path]) -> dict:
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    if len({run["seed"] for run in runs}) != len(runs):
        raise ValueError("each result must have a unique seed")
    critical = float(t.ppf(0.975, df=len(runs) - 1)) if len(runs) > 1 else None

    def interval(values: list[float], bounds: tuple[float | None, float | None] = (None, None)) -> dict[str, object]:
        mean = float(np.mean(values))
        if critical is None:
            return {"values": values, "mean": mean, "ci95_t": None}
        half_width = critical * float(np.std(values, ddof=1)) / np.sqrt(len(values))
        low, high = mean - half_width, mean + half_width
        if bounds[0] is not None:
            low = max(bounds[0], low)
        if bounds[1] is not None:
            high = min(bounds[1], high)
        return {"values": values, "mean": mean, "ci95_t": [low, high]}

    metrics = ("accuracy", "macro_f1", "brier", "nll", "calibrated_nll", "conformal_coverage")
    bounded = {"accuracy", "macro_f1", "conformal_coverage"}
    result: dict[str, object] = {"seeds": [run["seed"] for run in runs], "n_seeds": len(runs),
        "independent_unit": "synthetic dataset generation seed", "interval_method": "two-sided Student t interval across seeds; descriptive with small n",
        "models": {metric: interval([run["models"]["gaussian_nb"][metric] for run in runs], (0, 1) if metric in bounded else (0, 2) if metric == "brier" else (0, None)) for metric in metrics}, "acquisition": {}}
    pairs = sorted({(row["policy"], row["budget"]) for row in runs[0]["acquisition"]})
    for policy, budget in pairs:
        values = [next(row["accuracy"] for row in run["acquisition"]
                       if row["policy"] == policy and row["budget"] == budget) for run in runs]
        result["acquisition"][f"{policy}:budget={budget:g}"] = interval(values, (0, 1))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("experiments/seed_replicates_summary.json"))
    args = parser.parse_args()
    result = summarize(args.results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
