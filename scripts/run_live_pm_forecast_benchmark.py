"""Run multi-horizon operational PM forecasting; no diagnosis labels are inferred."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.live_pm import read_live_pm_csv, sha256_file, summarize_live_pm, verify_dataset_archive
from src.forecasting.live_pm import DEFAULT_HORIZONS, build_forecast_cases, chronological_split, run_multi_horizon


ARCHIVE_MD5 = "cba4e8c2887c0d9382c6a63736fe5ad5"
EVENT_THRESHOLD_PERCENT = 80.0
EVENT_CONSECUTIVE_SAMPLES = 3


def _revision(root: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _source_provenance(root: Path) -> dict[str, object]:
    sources = [Path(__file__).resolve(), root / "src" / "forecasting" / "live_pm.py",
               root / "src" / "datasets" / "live_pm.py"]
    source_hashes = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    try:
        dirty = bool(subprocess.run(["git", "-C", str(root), "status", "--porcelain"], capture_output=True,
                                    text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        dirty = True
    return {"git_head": _revision(root), "working_tree_dirty": dirty, "source_sha256": source_hashes}


def summarize_sustained_events(frame: pd.DataFrame, target: str, threshold: float = EVENT_THRESHOLD_PERCENT,
                               consecutive_samples: int = EVENT_CONSECUTIVE_SAMPLES) -> dict[str, object]:
    """Count future threshold episodes; do not fit when class support is inadequate."""
    cases_by_horizon: dict[str, object] = {}
    for steps in DEFAULT_HORIZONS:
        cases = build_forecast_cases(frame, target, horizons=(steps,))
        raw = frame[["Base station", "Sector", "Timestamp", target]].copy()
        raw["Timestamp"] = pd.to_datetime(raw["Timestamp"], utc=True)
        raw[target] = pd.to_numeric(raw[target], errors="coerce")
        raw = raw.rename(columns={"Timestamp": "_future_time", target: "_future_value"})
        for extra in range(1, consecutive_samples):
            cases[f"_t{extra}"] = pd.to_datetime(cases["target_timestamp"], utc=True) + pd.Timedelta(minutes=15 * extra)
            joined = cases.merge(raw, left_on=["Base station", "Sector", f"_t{extra}"],
                                 right_on=["Base station", "Sector", "_future_time"], how="left", validate="many_to_one")
            cases[f"_value{extra}"] = joined["_future_value"].to_numpy()
        future_values = [cases["target"].to_numpy(dtype=float)] + [cases[f"_value{i}"].to_numpy(dtype=float)
                                                                    for i in range(1, consecutive_samples)]
        complete = np.logical_and.reduce([np.isfinite(values) for values in future_values])
        sustained = np.logical_and.reduce([values >= threshold for values in future_values])
        cases = cases.loc[complete].copy()
        cases["sustained_event"] = sustained[complete]
        try:
            split = chronological_split(cases)
        except ValueError:
            cases_by_horizon[f"{steps * 15}min"] = {"evaluable": False, "reason": "insufficient complete chronological cases"}
            continue
        counts = {name: {"cases": int(len(part)), "positive_windows": int(part["sustained_event"].sum()),
                         "positive_rate": float(part["sustained_event"].mean())}
                  for name, part in split.items()}
        adequate = all(counts[name]["positive_windows"] >= 20 for name in ("train", "calibration", "test"))
        cases_by_horizon[f"{steps * 15}min"] = {
            "evaluable": adequate, "threshold_percent": threshold,
            "definition": f"utilization >= {threshold:g}% for {consecutive_samples} consecutive 15-minute readings, including the horizon target",
            "partition_counts": counts,
            "model_status": "not fit: fewer than 20 positive windows in train, calibration, or test" if not adequate else "eligible for prespecified probabilistic evaluation",
        }
    return {"experiment": "prospective-utilization-event-support-v1", "source": "Live PM Dataset_01; LTE 2100 and NR 1800 evaluated separately",
            "threshold_percent": threshold, "sustain_samples": consecutive_samples,
            "minimum_positive_windows_per_train_calibration_test_partition": 20, "horizons": cases_by_horizon,
            "limitation": "Threshold crossings denote high utilization only, not verified faults or root causes."}


def _figures(results: dict[str, object], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    technologies = results["technologies"]
    methods = results["protocol"]["models"]
    horizons = [f"{steps * 15}min" for steps in DEFAULT_HORIZONS]
    context = "Dataset_01 v1 | LTE 2100 / NR 1800 | 60/10/10/20 chronological split"
    for metric, ylabel, filename in (("mae_observation_weighted", "MAE (percentage points)", "multi_horizon_forecast_mae.png"),
                                     ("skill_vs_persistence", "Skill vs persistence", "multi_horizon_forecast_skill.png")):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
        for ax, tech in zip(axes, ("LTE", "NR"), strict=True):
            for method in methods:
                vals = [technologies[tech]["forecast"]["horizons"][h]["models"][method][metric] for h in horizons]
                ax.plot(horizons, vals, marker="o", label=method)
            ax.set_title(f"{tech} RB utilization")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)
        axes[1].legend(fontsize=7, loc="best")
        fig.suptitle(context)
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=160)
        plt.close(fig)
    for metric, ylabel, filename in (("interval_coverage", "Empirical point coverage", "forecast_interval_coverage.png"),
                                     ("mean_interval_width", "Mean interval width (pp)", "forecast_interval_width.png")):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
        for ax, tech in zip(axes, ("LTE", "NR"), strict=True):
            for method in ("persistence", "sector_median", "ridge_autoregression", "hist_gradient_boosting"):
                vals = [technologies[tech]["forecast"]["horizons"][h]["models"][method][metric] for h in horizons]
                if all(v is not None for v in vals):
                    ax.plot(horizons, vals, marker="o", label=method)
            ax.set_title(f"{tech} RB utilization | 80% nominal daily-block interval")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)
        axes[1].legend(fontsize=7, loc="best")
        fig.suptitle(context + " | 80% nominal; empirical only, no time-series coverage guarantee")
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)
    for ax, tech in zip(axes, ("LTE", "NR"), strict=True):
        horizon = "15min"
        for method in methods:
            groups = technologies[tech]["forecast"]["horizons"][horizon]["models"][method]["mae_by_issuance_utilization_quartile"]
            keys = [key for key in ("q1", "q2", "q3", "q4", "missing") if key in groups]
            ax.plot(keys, [groups[key]["mae"] for key in keys], marker="o", label=method)
        ax.set_title(f"{tech} | 15-minute horizon")
        ax.set_ylabel("MAE (pp)")
        ax.grid(alpha=0.25)
    axes[1].legend(fontsize=7, loc="best")
    fig.suptitle(context + " | load quartiles defined by training issuance values")
    fig.tight_layout()
    fig.savefig(out_dir / "forecast_error_by_load.png", dpi=160)
    plt.close(fig)


def run(lte_path: Path, nr_path: Path, output: Path, archive: Path | None = None, seed: int = 42) -> dict[str, object]:
    root = Path(__file__).resolve().parents[1]
    inputs = {}
    technologies = {}
    for tech, path, target in (("LTE", lte_path, "4G RB utilization"), ("NR", nr_path, "5G RB utilization")):
        frame = read_live_pm_csv(path)
        if target not in frame:
            raise ValueError(f"expected target {target!r} absent from {path.name}; available fields: {list(frame.columns)}")
        inputs[tech] = summarize_live_pm(path, tech)[1]
        technologies[tech] = {"source_schema": {"records": int(len(frame)), "target": target, "target_units": "%",
                                                   "first_timestamp_utc": frame["Timestamp"].min().isoformat(),
                                                   "last_timestamp_utc": frame["Timestamp"].max().isoformat(),
                                                   "integrity": frame.attrs.get("integrity", {})},
                              "forecast": run_multi_horizon(frame, target, seed=seed)}
        technologies[tech]["sustained_utilization_event_support"] = summarize_sustained_events(frame, target)
    archive_info = None
    if archive:
        archive_info = {"file": archive.name, "bytes": archive.stat().st_size,
                        **verify_dataset_archive(archive, ARCHIVE_MD5)}
    result = {"experiment_id": "live-pm-dataset01-multi-horizon-forecast-v1",
        "created_at": datetime.now(timezone.utc).isoformat(), "code_revision": _revision(root), "seed": seed,
        "code_provenance": _source_provenance(root),
        "dataset": {"name": "Performance Management Counters from Live 5G, 4G and 2G Radio Access Network",
                    "source_url": "https://zenodo.org/records/17815388", "doi": "10.5281/zenodo.17815388",
                    "version": "v1 Dataset_01", "article_doi": "10.1038/s41597-026-07723-0",
                    "license": "CC BY 4.0", "archive": archive_info, "inputs": inputs},
        "task": "operational RB-utilization forecasting; the source has no fault labels and results are not diagnosis",
        "technologies": technologies,
        "protocol": {"horizons_minutes": [h * 15 for h in DEFAULT_HORIZONS], "interval_minutes": 15,
            "partition": "chronological issuance-time split with target-horizon purge at boundaries",
            "partition_fractions": {"train": 0.6, "validation": 0.1, "calibration": 0.1, "test": 0.2},
            "validation_usage": "reserved; no hyperparameter tuning in this increment",
            "models": ["persistence", "sector_median", "seasonal_persistence", "rolling_mean", "ridge_autoregression", "hist_gradient_boosting"],
            "feature_columns": ["observed_at_issue", "lag_15m", "lag_30m", "lag_60m", "lag_1440m", "rolling_mean_4", "rolling_count_4", "hour_sin", "hour_cos", "weekday_sin", "weekday_cos"],
            "target_pairing": "exact timestamps only; no interpolation across gaps",
            "uncertainty": "80% nominal intervals from the finite-sample rank of daily maximum absolute calibration residuals; only four calibration days are available in this temporal split, so the interval estimate is highly uncertain; no IID or distribution-free time-series claim",
            "confidence_intervals": "paired base-station cluster bootstrap plus shared calendar-week block bootstrap; stations can share temporal conditions, so week-block estimates are included",
            "event_definition": {"threshold_percent": EVENT_THRESHOLD_PERCENT, "consecutive_samples": EVENT_CONSECUTIVE_SAMPLES}},
        "limitations": ["Forecasting, not fault diagnosis or anomaly detection.",
            "Dataset is anonymized and aggregated to 15 minutes; fast events cannot be resolved.",
            "Only LTE 2100 MHz and NR 1800 MHz are included in Dataset_01.",
            "Daily residual blocks may remain dependent; interval metrics are empirical.",
            "No hyperparameter search or unseen-station evaluation was performed."]}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _figures(result, output.parent / "figures")
    manifest = {"experiment_id": result["experiment_id"], "code_revision": result["code_revision"], "seed": seed,
                "source_archive": archive_info, "input_sha256": {tech: inputs[tech]["sha256"] for tech in inputs},
                "configuration": result["protocol"], "output": str(output),
                "figures": str(output.parent / "figures"), "generated_at": result["created_at"]}
    output.with_name("live_pm_multi_horizon_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "archive": archive_info,
                      "test_pairs": {tech: {h: row["test_pairs"] for h, row in data["forecast"]["horizons"].items()}
                                     for tech, data in technologies.items()},
                      "main_metrics": {tech: {h: {model: metrics["mae_observation_weighted"]
                                                   for model, metrics in row["models"].items()}
                                                for h, row in data["forecast"]["horizons"].items()}
                                       for tech, data in technologies.items()},
                      "event_positive_test_windows": {tech: {h: info.get("partition_counts", {}).get("test", {}).get("positive_windows")
                                                               for h, info in data["sustained_utilization_event_support"]["horizons"].items()}
                                                      for tech, data in technologies.items()}}, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lte", type=Path, required=True)
    parser.add_argument("--nr", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("experiments/external/live_pm_multi_horizon.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.lte, args.nr, args.output, args.archive, args.seed)


if __name__ == "__main__":
    main()
