"""Evaluate multilabel temporal diagnosis and held-out fault rejection synthetically."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import subprocess
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_recall_curve, roc_auc_score)
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.synthetic.temporal_faults import FEATURES, FAULT_LABELS, SCENARIOS, UNKNOWN_SCENARIOS, generate_episodes, split_episode_ids


def _episode_table(data: pd.DataFrame, probabilities: np.ndarray, scores: dict[str, np.ndarray]) -> pd.DataFrame:
    columns = [f"p_{label}" for label in FAULT_LABELS]
    rows = data[["episode_id", "scenario_id", "fault_labels", "unknown_fault"]].copy()
    for i, name in enumerate(columns):
        rows[name] = probabilities[:, i]
    for name, values in scores.items():
        rows[name] = values
    aggregation = {**{name: "mean" for name in columns}, **{name: "mean" for name in scores}}
    base = rows.groupby("episode_id", sort=False).agg({"scenario_id": "first", "fault_labels": "first",
        "unknown_fault": "first", **aggregation}).reset_index()
    return base


def _positive_probabilities(model: MultiOutputClassifier, features: np.ndarray) -> np.ndarray:
    probabilities = model.predict_proba(features)
    columns = []
    for estimator, output in zip(model.estimators_, probabilities, strict=True):
        positive = np.flatnonzero(estimator.classes_ == 1)
        columns.append(output[:, int(positive[0])] if len(positive) else np.zeros(len(features)))
    return np.column_stack(columns)


def _provenance(root: Path) -> dict[str, object]:
    sources = [Path(__file__).resolve(), root / "src" / "synthetic" / "temporal_faults.py"]
    hashes = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    try:
        revision = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                                  text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(root), "status", "--porcelain"], capture_output=True,
                                    text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = "unknown", True
    return {"git_head": revision, "working_tree_dirty": dirty, "source_sha256": hashes}


def _thresholds_from_validation(validation: pd.DataFrame, encoder: MultiLabelBinarizer) -> np.ndarray:
    truth = encoder.transform(validation["fault_labels"].tolist())
    thresholds = np.full(len(FAULT_LABELS), 0.5, dtype=float)
    for index in range(len(FAULT_LABELS)):
        best = (-1.0, 0.5)
        for threshold in np.linspace(0.1, 0.9, 33):
            pred = (validation[f"p_{FAULT_LABELS[index]}"].to_numpy(dtype=float) >= threshold).astype(int)
            score = f1_score(truth[:, index], pred, zero_division=0)
            if score > best[0] or (score == best[0] and abs(threshold - 0.5) < abs(best[1] - 0.5)):
                best = (float(score), float(threshold))
        thresholds[index] = best[1]
    return thresholds


def evaluate_temporal_faults(data: pd.DataFrame, seed: int = 42, observation_window_steps: int = 8) -> dict[str, object]:
    split = split_episode_ids(data, seed=seed)
    if observation_window_steps < 1:
        raise ValueError("observation_window_steps must be positive")
    window = data.loc[data["step"] < observation_window_steps]
    parts = {name: window.loc[window["episode_id"].astype(str).isin(ids)].copy() for name, ids in split.items()}
    encoder = MultiLabelBinarizer(classes=FAULT_LABELS)
    train_labels = encoder.fit_transform(parts["train"]["fault_labels"].tolist())
    train_features = parts["train"].loc[:, FEATURES].to_numpy(dtype=float)
    model = MultiOutputClassifier(RandomForestClassifier(n_estimators=100, min_samples_leaf=2, max_features=0.8,
        class_weight="balanced_subsample", random_state=seed, n_jobs=1))
    fit_started = time.perf_counter()
    model.fit(train_features, train_labels)
    fit_seconds = time.perf_counter() - fit_started
    scaler = StandardScaler().fit(train_features)
    covariance = LedoitWolf().fit(scaler.transform(train_features))
    table: dict[str, pd.DataFrame] = {}
    for name, part in parts.items():
        matrix = part.loc[:, FEATURES].to_numpy(dtype=float)
        probs = _positive_probabilities(model, matrix)
        confidence = np.mean(np.maximum(probs, 1 - probs), axis=1)
        entropy = -np.mean(probs * np.log(np.clip(probs, 1e-12, 1)) +
                           (1 - probs) * np.log(np.clip(1 - probs, 1e-12, 1)), axis=1)
        distance = covariance.mahalanobis(scaler.transform(matrix))
        table[name] = _episode_table(part, probs, {"predictive_confidence": confidence,
                                                    "predictive_entropy": entropy, "mahalanobis_distance": distance})
    validation_known = table["validation"].loc[~table["validation"]["unknown_fault"]].reset_index(drop=True)
    thresholds = _thresholds_from_validation(validation_known, encoder) if len(validation_known) else np.full(len(FAULT_LABELS), 0.5)
    confidence_floor = float(np.quantile(validation_known["predictive_confidence"], 0.05)) if len(validation_known) else 0.0
    test = table["test"]
    known_test = test.loc[~test["unknown_fault"]].reset_index(drop=True)
    unknown_test = test.loc[test["unknown_fault"]].reset_index(drop=True)
    truth = encoder.transform(known_test["fault_labels"].tolist()) if len(known_test) else np.empty((0, len(FAULT_LABELS)))
    pred = np.column_stack([known_test[f"p_{label}"].to_numpy(dtype=float) >= thresholds[i]
                            for i, label in enumerate(FAULT_LABELS)]) if len(known_test) else truth.copy()
    per_label = {label: {"f1": float(f1_score(truth[:, i], pred[:, i], zero_division=0)),
                         "precision": float(__import__("sklearn.metrics", fromlist=["precision_score"]).precision_score(truth[:, i], pred[:, i], zero_division=0)),
                         "recall": float(__import__("sklearn.metrics", fromlist=["recall_score"]).recall_score(truth[:, i], pred[:, i], zero_division=0)),
                         "threshold_selected_on_validation": float(thresholds[i])}
                 for i, label in enumerate(FAULT_LABELS)}
    accepted = known_test["predictive_confidence"].to_numpy(dtype=float) >= confidence_floor if len(known_test) else np.asarray([], dtype=bool)
    exact = np.all(truth == pred, axis=1) if len(truth) else np.asarray([], dtype=bool)
    unknown_metrics: dict[str, dict[str, float | None]] = {}
    if len(unknown_test) and len(known_test):
        ood_truth = np.concatenate([np.zeros(len(known_test)), np.ones(len(unknown_test))])
        for name, orient in (("predictive_confidence", -1), ("predictive_entropy", 1), ("mahalanobis_distance", 1)):
            scores = np.concatenate([known_test[name].to_numpy(dtype=float), unknown_test[name].to_numpy(dtype=float)]) * orient
            unknown_metrics[name] = {"auroc": float(roc_auc_score(ood_truth, scores)),
                                     "auprc": float(average_precision_score(ood_truth, scores))}
        unknown_rejected = unknown_test["predictive_confidence"].to_numpy(dtype=float) < confidence_floor
        unknown_false_accept = ~unknown_rejected
        rejection = {"confidence_floor_selected_on_validation_known_episodes": confidence_floor,
                     "known_false_rejection_rate": float(np.mean(~accepted)) if len(accepted) else None,
                     "unknown_rejection_rate": float(np.mean(unknown_rejected)),
                     "unknown_acceptance_rate": float(np.mean(unknown_false_accept))}
    else:
        rejection = {"confidence_floor_selected_on_validation_known_episodes": confidence_floor,
                     "known_false_rejection_rate": float(np.mean(~accepted)) if len(accepted) else None,
                     "unknown_rejection_rate": None, "unknown_acceptance_rate": None}
    week_scenario_counts = test.groupby("scenario_id").size().to_dict()
    return {"experiment_id": "correlated-temporal-faults-v1", "seed": seed,
        "known_faults": {"test_episodes": int(len(known_test)),
            "exact_match_accuracy": float(np.mean(exact)) if len(exact) else None,
            "macro_f1": float(f1_score(truth, pred, average="macro", zero_division=0)) if len(truth) else None,
            "micro_f1": float(f1_score(truth, pred, average="micro", zero_division=0)) if len(truth) else None,
            "accepted_coverage": float(np.mean(accepted)) if len(accepted) else None,
            "selective_risk": float(np.mean(~exact[accepted])) if accepted.any() else None,
            "false_confident_diagnoses": int(np.sum(~exact & accepted)), "per_label": per_label},
        "unknown_detection": {"test_episodes": int(len(unknown_test)), "scenario_ids": sorted(unknown_test["scenario_id"].unique().tolist()),
                              "metrics": unknown_metrics, "rejection": rejection},
        "protocol": {"split_unit": "episode_id", "split_counts": {name: int(len(ids)) for name, ids in split.items()},
            "split_episode_sha256": {name: hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest() for name, ids in split.items()},
            "training_scenarios": sorted(parts["train"]["scenario_id"].unique().tolist()),
            "validation_scenarios": sorted(parts["validation"]["scenario_id"].unique().tolist()),
            "test_scenarios": sorted(parts["test"]["scenario_id"].unique().tolist()),
            "unknown_categories_excluded_from_training": sorted(UNKNOWN_SCENARIOS),
            "per_label_threshold_selection": "validation episodes only; F1 grid 0.1 through 0.9",
            "reject_threshold_selection": "5th percentile of validation known-episode confidence",
            "model": "100-tree random forest with one binary head per fault; probabilities averaged across episode steps",
            "diagnostic_window_steps_per_episode": min(observation_window_steps, int(data["step"].max()) + 1),
            "fit_seconds": fit_seconds, "scenario_test_episode_counts": {str(k): int(v) for k, v in week_scenario_counts.items()},
            "generator_assumptions": ["latent demand, radio, interference, transport, compute and mobility states follow AR(1) trajectories",
                "KPI observations share latent causes and have demand-dependent noise", "SINR/CQI/BLER/utilization are bounded to documented synthetic ranges",
                "unknown_capacity_drift jointly changes radio and transport conditions and is entirely held out"]}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=900)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("experiments/synthetic/correlated_temporal_faults.json"))
    args = parser.parse_args()
    data = generate_episodes(args.episodes, args.steps, args.seed)
    result = evaluate_temporal_faults(data, args.seed)
    result["dataset"] = {"name": "correlated-temporal-faults-v1", "disclosure": "controlled synthetic structural experiment; not physical simulation or network data",
                         "episodes": int(data["episode_id"].nunique()), "steps_per_episode": args.steps,
                         "rows": int(len(data)), "features": list(FEATURES),
                         "scenario_counts": {str(k): int(v) for k, v in data.drop_duplicates("episode_id")["scenario_id"].value_counts().items()}}
    result["provenance"] = _provenance(Path(__file__).resolve().parents[1])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    manifest = {"experiment_id": result["experiment_id"], "seed": args.seed, "configuration": {"episodes": args.episodes, "steps": args.steps},
                "output": str(args.output), "disclosure": result["dataset"]["disclosure"], "protocol": result["protocol"]}
    labels_figure = args.output.with_name(args.output.stem + "_per_label_f1.png")
    unknown_figure = args.output.with_name(args.output.stem + "_unknown_fault_detection.png")
    manifest["figures"] = [str(labels_figure), str(unknown_figure)]
    args.output.with_name(args.output.stem + "_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    labels = list(result["known_faults"]["per_label"])
    plt.figure(figsize=(8, 4)); plt.bar(labels, [result["known_faults"]["per_label"][label]["f1"] for label in labels]);
    plt.ylabel("Episode-level F1"); plt.title("Correlated temporal synthetic episodes | known scenarios"); plt.xticks(rotation=20, ha="right"); plt.tight_layout()
    fig = labels_figure; plt.savefig(fig, dpi=150); plt.close()
    ood = result["unknown_detection"]["metrics"]
    plt.figure(figsize=(7, 4)); plt.bar(list(ood), [ood[name]["auroc"] for name in ood]);
    plt.ylabel("Unknown-fault AUROC"); plt.ylim(0, 1); plt.title("Held-out unknown scenario | synthetic only"); plt.tight_layout()
    plt.savefig(unknown_figure, dpi=150); plt.close()
    print(json.dumps({"output": str(args.output), "episodes": args.episodes,
        "known_faults": {key: result["known_faults"][key] for key in ("exact_match_accuracy", "macro_f1", "micro_f1", "accepted_coverage", "selective_risk")},
        "unknown_detection": result["unknown_detection"]}, indent=2))


if __name__ == "__main__":
    main()
