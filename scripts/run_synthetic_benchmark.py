"""Reproducible, CPU-only benchmark on disclosed synthetic RAN telemetry."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.acquisition.benchmark import run_policy
from src.diagnosis.baselines import MajorityClassifier, RuleClassifier, build_models
from src.diagnosis.model import GaussianDiagnosticModel
from src.uncertainty.calibration import (MulticlassTemperatureScaler, SplitConformalClassifier,
    RegularizedMulticlassTemperatureScaler, expected_calibration_error, multiclass_brier_score, negative_log_likelihood)

FEATURES = ("sinr_db", "prb_utilization_pct", "bler_pct")
CLASSES = ("interference", "congestion", "coverage")
CENTERS = np.array([[-5.0, 45.0, 24.0], [8.0, 91.0, 13.0], [-11.0, 40.0, 18.0]])
SCALES = np.array([3.0, 6.0, 5.0])
COSTS = {"sinr_db": 1.0, "prb_utilization_pct": 3.0, "bler_pct": 2.0}
POLICIES = ("random", "fixed_order", "cheapest", "greedy_information_gain", "cost_adjusted_information_gain", "initial_only", "complete")


def generate_dataset(seed: int, samples_per_class: int = 90) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    features = np.vstack([rng.normal(center, SCALES, size=(samples_per_class, len(FEATURES))) for center in CENTERS])
    labels = np.repeat(CLASSES, samples_per_class)
    order = rng.permutation(len(labels))
    return features[order], labels[order]


def apply_sinr_shift(features: np.ndarray, severity: float) -> np.ndarray:
    """Shift SINR by a multiple of its configured generator standard deviation."""
    values = np.asarray(features, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(FEATURES) or not np.isfinite(severity):
        raise ValueError("features and severity have invalid dimensions or values")
    shifted = values.copy()
    shifted[:, 0] += float(severity) * SCALES[0]
    return shifted


def stratified_splits(labels: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    parts = {name: [] for name in ("train", "temperature", "conformal", "test")}
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        n = len(indices)
        cuts = (int(n * .60), int(round(n * .70)), int(round(n * .80)))
        for name, rows in zip(parts, np.split(indices, cuts), strict=True):
            parts[name].extend(rows.tolist())
    return {name: np.asarray(sorted(rows), dtype=int) for name, rows in parts.items()}


def macro_f1(actual: np.ndarray, predicted: np.ndarray, classes: np.ndarray) -> float:
    scores = []
    for label in classes:
        tp = np.sum((actual == label) & (predicted == label))
        fp = np.sum((actual != label) & (predicted == label))
        fn = np.sum((actual == label) & (predicted != label))
        scores.append(0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores))


def _label_indices(classes: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return np.asarray([int(np.flatnonzero(classes == label)[0]) for label in labels])


def _metrics(prob: np.ndarray, labels: np.ndarray, classes: np.ndarray) -> dict[str, float]:
    yi = _label_indices(classes, labels)
    pred = classes[prob.argmax(axis=1)]
    return {"accuracy": float(np.mean(pred == labels)), "macro_f1": macro_f1(labels, pred, classes),
            "brier": multiclass_brier_score(prob, yi), "nll": negative_log_likelihood(prob, yi),
            "ece": expected_calibration_error(prob.max(axis=1), (pred == labels).astype(float))}


def calibration_set_size_sensitivity(calibration_probabilities: np.ndarray, calibration_labels: np.ndarray,
                                     test_probabilities: np.ndarray, test_labels: np.ndarray,
                                     seed: int, regularization: float = 0.5) -> dict[str, object]:
    """Subsample an independent calibration partition; keep a fixed held-out test set."""
    rng = np.random.default_rng(seed)
    raw_nll = negative_log_likelihood(test_probabilities, test_labels)
    classes = np.arange(calibration_probabilities.shape[1])
    output: dict[str, object] = {"regularization": regularization, "raw_test_nll": raw_nll, "sample_sizes": []}
    for per_class in (1, 2, 3, 5, 9):
        repeat_count = 1 if per_class == 9 else 50
        metrics = {name: {key: [] for key in ("temperature", "calibration_nll", "test_nll", "test_brier")}
                   for name in ("temperature_scaling", "regularized_temperature_scaling")}
        class_rows = {int(label): np.flatnonzero(calibration_labels == label) for label in classes}
        if any(len(rows) < per_class for rows in class_rows.values()):
            raise ValueError("calibration partition is too small for requested sensitivity study")
        for _ in range(repeat_count):
            selected = np.concatenate([rng.choice(class_rows[int(label)], size=per_class, replace=False) for label in classes])
            subset_p, subset_y = calibration_probabilities[selected], calibration_labels[selected]
            for name, scaler in (
                ("temperature_scaling", MulticlassTemperatureScaler()),
                ("regularized_temperature_scaling", RegularizedMulticlassTemperatureScaler(regularization=regularization)),
            ):
                scaler.fit(subset_p, subset_y)
                cal_scaled, test_scaled = scaler.transform(subset_p), scaler.transform(test_probabilities)
                metrics[name]["temperature"].append(scaler.temperature)
                metrics[name]["calibration_nll"].append(negative_log_likelihood(cal_scaled, subset_y))
                metrics[name]["test_nll"].append(negative_log_likelihood(test_scaled, test_labels))
                metrics[name]["test_brier"].append(multiclass_brier_score(test_scaled, test_labels))
        summarized = {}
        for name, values in metrics.items():
            summarized[name] = {key: {"mean": float(np.mean(items)), "std": float(np.std(items))}
                                for key, items in values.items()}
            summarized[name]["fraction_test_nll_worse_than_raw"] = float(np.mean(np.asarray(values["test_nll"]) > raw_nll))
        output["sample_sizes"].append({"calibration_examples": per_class * len(classes), "repeats": repeat_count,
                                       "methods": summarized})
    output["resampling_note"] = "Repeated subsets reuse the same 27 calibration observations and fixed 54-row test set; variability is conditional sensitivity, not an independent-sample confidence interval."
    return output


def _partition_probabilities(model, x, indices, policy: str, budget: float, seed: int) -> np.ndarray:
    if policy == "complete":
        return model.predict_proba(x[indices])
    return np.vstack([[run_policy(model, x[i], policy, COSTS, budget, seed=seed + int(i))["probabilities"][str(label)]
                       for label in model.classes_] for i in indices])


def _revision() -> str:
    try:
        root = Path(__file__).resolve().parents[1]
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        digest = hashlib.sha256()
        for relative in ("scripts/run_synthetic_benchmark.py", "src/acquisition/benchmark.py", "src/acquisition/active.py",
                         "src/diagnosis/model.py", "src/diagnosis/baselines.py", "src/uncertainty/calibration.py"):
            digest.update(relative.encode())
            digest.update((root / relative).read_bytes())
        return f"{head}-worktree-{digest.hexdigest()}"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _environment() -> dict[str, str]:
    packages = {}
    for name in ("scikit-learn", "matplotlib", "scipy"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "not-installed"
    return {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__, **packages}


def run(seed: int, output: Path) -> dict:
    x, y = generate_dataset(seed)
    split = stratified_splits(y, seed)
    models = {"gaussian_nb": GaussianDiagnosticModel(), "majority": MajorityClassifier(),
              "rules": RuleClassifier(), **build_models(seed)}
    model_results, timings, fitted, prediction_cache = {}, {}, {}, {}
    gaussian_calibration_probabilities = gaussian_test_probabilities = None
    class_order = np.unique(y)
    yi = {name: _label_indices(class_order, y[indices]) for name, indices in split.items()}
    for name, model in models.items():
        start = time.perf_counter()
        if isinstance(model, GaussianDiagnosticModel):
            model.fit(x[split["train"]], y[split["train"]], FEATURES)
        else:
            model.fit(x[split["train"]], y[split["train"]])
        fit_seconds = time.perf_counter() - start
        fitted[name] = model
        raw_cal = model.predict_proba(x[split["temperature"]])
        scaler = MulticlassTemperatureScaler().fit(raw_cal, yi["temperature"])
        raw_conf = scaler.transform(model.predict_proba(x[split["conformal"]]))
        conformal = SplitConformalClassifier().fit(raw_conf, yi["conformal"])
        predict_start = time.perf_counter()
        raw_test = model.predict_proba(x[split["test"]])
        predict_seconds = time.perf_counter() - predict_start
        prediction_cache[f"model:{name}"] = {"class_order": model.classes_.tolist(), "raw_test_probabilities": raw_test.tolist()}
        calibrated_test = scaler.transform(raw_test)
        if name == "gaussian_nb":
            gaussian_calibration_probabilities = raw_cal
            gaussian_test_probabilities = raw_test
            prediction_cache["model:gaussian_nb"].update({
                "temperature_calibration_probabilities": raw_cal.tolist(),
                "temperature_calibration_labels": yi["temperature"].tolist(),
                "conformal_calibration_probabilities": model.predict_proba(x[split["conformal"]]).tolist(),
                "conformal_calibration_labels": yi["conformal"].tolist(),
            })
        sets = conformal.predict(calibrated_test)
        metrics = _metrics(raw_test, y[split["test"]], model.classes_)
        calibrated_metrics = _metrics(calibrated_test, y[split["test"]], model.classes_)
        model_results[name] = {**metrics, "calibrated_brier": calibrated_metrics["brier"],
            "calibrated_nll": calibrated_metrics["nll"], "calibrated_ece": calibrated_metrics["ece"],
            "temperature": scaler.temperature,
            "conformal_coverage": float(np.mean([label in group for label, group in zip(yi["test"], sets, strict=True)])),
            "conformal_mean_set_size": float(np.mean([len(group) for group in sets])),
            "confusion_matrix": [[int(np.sum((y[split["test"]] == a) & (model.classes_[raw_test.argmax(axis=1)] == b)))
                                   for b in model.classes_] for a in model.classes_]}
        timings[name] = {"fit_seconds": fit_seconds, "predict_seconds_per_sample": predict_seconds / len(split["test"])}

    # Evaluate calibration and conformal prediction on each policy's acquired evidence.
    gaussian = fitted["gaussian_nb"]
    assert gaussian_calibration_probabilities is not None and gaussian_test_probabilities is not None
    calibration_sensitivity = calibration_set_size_sensitivity(
        gaussian_calibration_probabilities, yi["temperature"], gaussian_test_probabilities,
        yi["test"], seed=seed + 901)
    acquisition = []
    budgets = (0.0, 1.0, 2.0, 3.0, 6.0)
    for policy in POLICIES:
        for budget in budgets:
            if policy == "complete" and budget < sum(COSTS.values()):
                continue
            raw_temperature = _partition_probabilities(gaussian, x, split["temperature"], policy, budget, seed)
            scaler = MulticlassTemperatureScaler().fit(raw_temperature, yi["temperature"])
            raw_conformal = _partition_probabilities(gaussian, x, split["conformal"], policy, budget, seed + 1)
            conformal = SplitConformalClassifier().fit(scaler.transform(raw_conformal), yi["conformal"])
            probs, costs, steps = [], [], []
            for i in split["test"]:
                trace = run_policy(gaussian, x[i], policy, COSTS, budget, seed=seed + int(i))
                probs.append(gaussian.predict_proba_mapping(trace["observed"]))
                costs.append(trace["cost"])
                steps.append(trace["steps"])
            raw = np.asarray([[row[str(label)] for label in gaussian.classes_] for row in probs])
            calibrated = scaler.transform(raw)
            prediction_cache[f"policy:{policy}:budget:{budget:g}"] = {"class_order": gaussian.classes_.tolist(),
                "calibrated_test_probabilities": calibrated.tolist()}
            sets = conformal.predict(calibrated)
            metrics = _metrics(calibrated, y[split["test"]], gaussian.classes_)
            result = {"policy": policy, "budget": budget, **metrics,
                "mean_acquisition_cost": float(np.mean(costs)), "median_acquisition_steps": float(np.median(steps)),
                "conformal_coverage": float(np.mean([label in group for label, group in zip(yi["test"], sets, strict=True)])),
                "mean_conformal_set_size": float(np.mean([len(group) for group in sets]))}
            acquisition.append(result)

    # Controlled shifts and missingness use the fitted models and test rows only.
    shift_results = []
    for severity in (0.0, 0.5, 1.0, 1.5):
        shifted = apply_sinr_shift(x[split["test"]], severity)
        shift_results.append({"severity": severity, "severity_units": "generator_standard_deviations",
                              "sinr_shift_db": severity * SCALES[0],
                              **_metrics(gaussian.predict_proba(shifted), y[split["test"]], gaussian.classes_)})
    missingness = []
    for rate in (0.0, 0.25, 0.5, 0.75):
        masked = x[split["test"]].copy()
        rng = np.random.default_rng(seed)
        if rate:
            masked[rng.random(masked.shape) < rate] = np.nan
        missingness.append({"rate": rate, **_metrics(gaussian.predict_proba(masked), y[split["test"]], gaussian.classes_)})

    output.parent.mkdir(parents=True, exist_ok=True)
    figure_dir = output.parent / "figures"
    figure_dir.mkdir(exist_ok=True)
    results = {"experiment_id": "synthetic-ran-active-v2", "dataset": "synthetic-ran-faults-v1",
        "dataset_disclosure": "Internally generated synthetic telemetry; no carrier, TeleLogs, O-RAN, or simulator records.",
        "revision": _revision(), "seed": seed, "seed_scope": "one deterministic seed; intervals across independent seeds not estimated",
        "features": list(FEATURES), "classes": list(gaussian.classes_), "measurement_costs": COSTS,
        "splits": {name: {"n": len(indices), "indices_sha256": hashlib.sha256(indices.tobytes()).hexdigest()} for name, indices in split.items()},
        "models": model_results, "runtime": timings, "acquisition": acquisition,
        "distribution_shift": shift_results, "missingness": missingness,
        "calibration_sensitivity": calibration_sensitivity,
        "environment": _environment(),
        "limitations": ["Synthetic class-conditional Gaussian data", "Single seed", "No operational or simulator validation",
                        "Conformal assumptions cover exchangeable calibration/test rows for each fixed policy-budget pair; not arbitrary shift or adaptive policy selection"]}
    results["active_acquisition"] = {"policy_count": len(POLICIES), "policy_budget_config_count": len(acquisition), "budget_levels": list(budgets),
        "best_accuracy_at_budget_1": max(row["accuracy"] for row in acquisition if row["budget"] == 1.0),
        "complete_evidence_accuracy": next(row["accuracy"] for row in acquisition if row["policy"] == "complete")}
    results["test"] = model_results["gaussian_nb"]
    (output.parent / "experiment_manifest.json").write_text(json.dumps({"revision": results["revision"], "seed": seed,
        "config": {"samples_per_class": 90, "splits": {k: len(v) for k, v in split.items()}, "costs": COSTS, "budgets": budgets,
                   "policies": POLICIES, "policy_count": len(POLICIES), "policy_budget_config_count": len(acquisition),
                   "calibration_size_examples": [3, 6, 9, 15, 27], "regularized_temperature_penalty_log_t_squared": 0.5,
                   "feature_order": list(FEATURES), "class_order": list(gaussian.classes_)},
        "dataset_provenance": results["dataset_disclosure"], "environment": results["environment"], "result_path": str(output),
        "figures_path": str(figure_dir), "prediction_cache_path": str(output.parent / "prediction_cache.json")}, indent=2) + "\n", encoding="utf-8")
    (output.parent / "prediction_cache.json").write_text(json.dumps({"revision": results["revision"], "seed": seed,
        "test_labels": y[split["test"]].tolist(), "predictions": prediction_cache}, separators=(",", ":")) + "\n", encoding="utf-8")
    (output.parent / "synthetic_active_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    try:
        import matplotlib.pyplot as plt
        names = list(model_results)
        plt.figure(figsize=(8, 4)); plt.bar(names, [model_results[n]["macro_f1"] for n in names]); plt.ylabel("Macro F1"); plt.xticks(rotation=25, ha="right"); plt.tight_layout(); plt.savefig(figure_dir / "model_comparison.png", dpi=150); plt.close()
        plt.figure(figsize=(7, 4))
        for policy in ("random", "fixed_order", "cheapest", "greedy_information_gain", "cost_adjusted_information_gain", "complete"):
            rows = [r for r in acquisition if r["policy"] == policy]
            plt.plot([r["mean_acquisition_cost"] for r in rows], [r["accuracy"] for r in rows], marker="o", label=policy)
        plt.xlabel("Mean acquisition cost"); plt.ylabel("Accuracy"); plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(figure_dir / "accuracy_vs_cost.png", dpi=150); plt.close()
        for key, rows, xname, filename in (("missingness", missingness, "rate", "missingness.png"), ("distribution_shift", shift_results, "severity", "shift_severity.png")):
            plt.figure(figsize=(6, 4)); plt.plot([r[xname] for r in rows], [r["accuracy"] for r in rows], marker="o"); plt.xlabel(xname.replace("_", " ").title()); plt.ylabel("Accuracy"); plt.tight_layout(); plt.savefig(figure_dir / filename, dpi=150); plt.close()
        plt.figure(figsize=(5, 4)); cm = np.asarray(model_results["gaussian_nb"]["confusion_matrix"]); plt.imshow(cm, cmap="Blues"); plt.xticks(range(3), gaussian.classes_, rotation=20); plt.yticks(range(3), gaussian.classes_); plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.colorbar(); plt.tight_layout(); plt.savefig(figure_dir / "confusion_matrix.png", dpi=150); plt.close()
        probs = gaussian.predict_proba(x[split["test"]]); conf = probs.max(axis=1); correct = (gaussian.classes_[probs.argmax(axis=1)] == y[split["test"]]).astype(float)
        bins = np.linspace(0, 1, 6); centers, observed = [], []
        for lo, hi in zip(bins[:-1], bins[1:], strict=True):
            mask = (conf >= lo) & (conf <= hi if hi == 1 else conf < hi)
            if mask.any(): centers.append(float(conf[mask].mean())); observed.append(float(correct[mask].mean()))
        plt.figure(figsize=(5, 4)); plt.plot([0, 1], [0, 1], "--", color="gray"); plt.plot(centers, observed, marker="o"); plt.xlabel("Mean confidence"); plt.ylabel("Accuracy"); plt.tight_layout(); plt.savefig(figure_dir / "reliability_diagram.png", dpi=150); plt.close()
        order = np.argsort(-conf); coverage = np.arange(1, len(order) + 1) / len(order); risk = 1 - np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
        plt.figure(figsize=(5, 4)); plt.plot(coverage, risk); plt.xlabel("Coverage"); plt.ylabel("Selective risk"); plt.tight_layout(); plt.savefig(figure_dir / "risk_coverage.png", dpi=150); plt.close()
        plt.figure(figsize=(7, 4)); plt.bar(names, [timings[n]["predict_seconds_per_sample"] for n in names]); plt.ylabel("Seconds per sample"); plt.xticks(rotation=25, ha="right"); plt.tight_layout(); plt.savefig(figure_dir / "runtime.png", dpi=150); plt.close()
        sizes = [row["calibration_examples"] for row in calibration_sensitivity["sample_sizes"]]
        plt.figure(figsize=(6, 4))
        for method, label in (("temperature_scaling", "Temperature"), ("regularized_temperature_scaling", "Regularized")):
            means = [row["methods"][method]["test_nll"]["mean"] for row in calibration_sensitivity["sample_sizes"]]
            stds = [row["methods"][method]["test_nll"]["std"] for row in calibration_sensitivity["sample_sizes"]]
            plt.errorbar(sizes, means, yerr=stds, marker="o", label=label)
        plt.axhline(calibration_sensitivity["raw_test_nll"], linestyle="--", color="gray", label="Raw")
        plt.xlabel("Calibration examples"); plt.ylabel("Held-out NLL"); plt.legend(); plt.tight_layout(); plt.savefig(figure_dir / "calibration_size_sensitivity.png", dpi=150); plt.close()
    except ImportError:
        results["figure_note"] = "Install matplotlib to generate PNG figures."
    print(json.dumps(results, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("experiments/synthetic_active_results.json"))
    args = parser.parse_args()
    run(args.seed, args.output)


if __name__ == "__main__":
    main()
