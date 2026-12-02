"""Compare retrospective and causal SpotLight alignment coverage without labels."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.spotlight import load_spotlight_sample


def analyze(root: Path, output: Path) -> dict[str, object]:
    results = []
    for method in ("nearest", "backward"):
        for tolerance in ("0ms", "100ms", "250ms", "500ms", "1000ms"):
            sample = load_spotlight_sample(root, tolerance, method)
            frame = sample.observations
            aligned = ~frame["platform_missing"]
            results.append({
                "method": method,
                "tolerance": tolerance,
                "radio_rows": len(frame),
                "aligned_rows": int(aligned.sum()),
                "coverage": float(aligned.mean()),
                "future_platform_rows": int((frame.loc[aligned, "alignment_offset_ms"] > 0).sum()),
                "median_absolute_offset_ms": float(frame.loc[aligned, "alignment_offset_ms"].abs().median()) if aligned.any() else None,
                "p95_platform_age_seconds": float(frame.loc[aligned, "platform_age_seconds"].quantile(.95)) if aligned.any() else None,
            })
    report = {
        "experiment_id": "spotlight-causal-alignment-coverage-v1",
        "task": "timestamp alignment coverage; anomaly labels are not used for method or tolerance selection",
        "source_revision": load_spotlight_sample(root, "500ms", "backward").metadata["source_revision"],
        "results": results,
        "limitations": ["One public sample scenario only.", "Coverage does not establish anomaly detection performance.",
                        "Tolerance values are descriptive sensitivity points, not label-optimized choices."],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("experiments/external/spotlight_alignment_coverage.json"))
    args = parser.parse_args()
    report = analyze(args.data_dir, args.output)
    print(json.dumps({"output": str(args.output), "rows": len(report["results"])}, indent=2))


if __name__ == "__main__":
    main()
