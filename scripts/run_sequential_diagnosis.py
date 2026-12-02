"""Paired model-independent acquisition simulation on correlated synthetic episodes."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.acquisition.probabilistic import ClassConditionalGaussian, ExpectedUtilityAcquirer, SklearnDiagnosticAdapter
from src.acquisition.sequential import MeasurementPlan, SequentialMeasurementEnvironment
from src.diagnosis.model import GaussianDiagnosticModel
from src.synthetic.temporal_faults import FEATURES, generate_episodes, split_episode_ids


POLICIES = ("random", "fixed_order", "cheapest_first", "greedy_information_gain",
            "cost_adjusted_information_gain", "expected_loss_reduction", "delay_aware_loss_reduction",
            "initial_only", "complete_evidence_upper_bound")
COSTS = {"traffic_demand": 0.8, "sinr_db": 0.5, "cqi_index": 0.5, "bler_pct": 0.8,
         "prb_utilization_pct": 1.0, "throughput_mbps": 1.5, "latency_ms": 1.0,
         "queue_occupancy": 1.2, "retransmission_rate_pct": 1.0, "radio_capacity": 2.0,
         "transport_capacity": 2.0, "compute_availability": 2.0, "mobility_index": 0.7}
GROUP = {name: ("radio" if name in {"sinr_db", "cqi_index", "bler_pct", "prb_utilization_pct", "radio_capacity"}
                else "transport" if name in {"throughput_mbps", "latency_ms", "queue_occupancy", "transport_capacity"}
                else "compute" if name == "compute_availability" else "context") for name in FEATURES}
GROUP_COST = {"radio": 0.25, "transport": 0.35, "compute": 0.2, "context": 0.1}
UNITS = {"sinr_db": "dB", "bler_pct": "%", "prb_utilization_pct": "%", "throughput_mbps": "Mbps", "latency_ms": "ms",
         "retransmission_rate_pct": "%", "cqi_index": "index", "traffic_demand": "synthetic index",
         "queue_occupancy": "synthetic index", "radio_capacity": "synthetic capacity",
         "transport_capacity": "synthetic capacity", "compute_availability": "synthetic ratio", "mobility_index": "synthetic index"}


def _episode_data(data: pd.DataFrame, ids: set[str], window_steps: int) -> pd.DataFrame:
    rows = data.loc[data["episode_id"].astype(str).isin(ids) & (data["step"] < window_steps)]
    grouped = rows.groupby("episode_id", sort=False)
    features = grouped[list(FEATURES)].mean()
    meta = grouped[["scenario_id", "unknown_fault", "timestamp"]].first().loc[features.index]
    result = pd.concat([meta, features], axis=1).reset_index()
    result["issue_time"] = rows.groupby("episode_id", sort=False)["timestamp"].last().loc[result["episode_id"]].to_numpy()
    return result


def _select_threshold(model: Any, validation: pd.DataFrame, target_coverage: float = 0.8) -> float:
    rows = validation.to_dict("records")
    probabilities = [model.predict_proba_mapping({"sinr_db": row["sinr_db"]}) for row in rows]
    if not 0 < target_coverage <= 1 or not probabilities:
        raise ValueError("target_coverage must be in (0, 1] and validation must be nonempty")
    confidence = np.asarray([max(mapping.values()) for mapping in probabilities], dtype=float)
    # This creates a validation-only operating point; realized test coverage can differ.
    return float(np.quantile(confidence, 1 - target_coverage, method="lower"))


def _planned_conditions(episode_id: str, seed: int) -> dict[str, dict[str, Any]]:
    digest = int(hashlib.sha256(episode_id.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed + digest)
    result = {}
    for index, name in enumerate(FEATURES):
        result[name] = {"delay": float(rng.choice([15, 30, 60, 120, 240, 420])),
                        "available": bool(rng.random() >= 0.04), "fails": bool(rng.random() < 0.08)}
    return result


def _decision(mapping: dict[str, float], threshold: float) -> tuple[str, str | None, float]:
    label, confidence = max(mapping.items(), key=lambda item: item[1])
    decision = "accept" if confidence >= threshold else "abstain"
    return decision, label if decision == "accept" else None, float(confidence)


def _run_episode(model: Any, conditional: ClassConditionalGaussian, row: pd.Series, policy: str,
                 conditions: dict[str, dict[str, Any]], threshold: float, seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
    evidence: dict[str, float] = {"sinr_db": float(row["sinr_db"])}
    started_at = pd.Timestamp(row["issue_time"]).to_pydatetime()
    if started_at.tzinfo is None:
        started_at = started_at.replace(tzinfo=timezone.utc)
    plans = []
    for name in FEATURES:
        initial = name in evidence
        plans.append(MeasurementPlan(measurement_id=name, value=float(row[name]), units=UNITS[name],
            source_entity="synthetic-cell-1", source_timestamp=started_at,
            cost=0.0 if initial else COSTS[name], delay_seconds=0.0 if initial else conditions[name]["delay"],
            freshness_limit_seconds=300.0, available=conditions[name]["available"] or initial,
            will_fail=conditions[name]["fails"] and not initial, group=GROUP[name],
            group_cost=0.0 if initial else GROUP_COST[GROUP[name]]))
    env = SequentialMeasurementEnvironment(plans, budget=6.0, time_budget_seconds=600,
                                          started_at=started_at, default_freshness_seconds=300)
    init_event = env.request("sinr_db")
    init_arrival = env.advance_next()
    if init_arrival and init_arrival.get("value") is not None:
        evidence["sinr_db"] = float(init_arrival["value"])
    rng = np.random.default_rng(seed + int(hashlib.sha256(f"{row['episode_id']}:{policy}".encode()).hexdigest()[:8], 16))
    actions: list[dict[str, Any]] = [{"request": init_event, "arrival": init_arrival}]
    requested = {"sinr_db"}
    paid_groups = {GROUP["sinr_db"]}
    for _step in range(len(FEATURES)):
        probs = model.predict_proba_mapping(evidence)
        decision, hypothesis, confidence = _decision(probs, threshold)
        if decision == "accept" or policy == "initial_only" or policy == "complete_evidence_upper_bound":
            break
        feasible = []
        effective_costs = {}
        delays = {}
        for name in FEATURES:
            if name in requested or not conditions[name]["available"]:
                continue
            charge = COSTS[name] + (GROUP_COST[GROUP[name]] if GROUP[name] not in paid_groups else 0.0)
            if charge <= env.remaining_budget + 1e-12 and conditions[name]["delay"] <= env.remaining_time_seconds:
                feasible.append(name)
                effective_costs[name] = charge
                delays[name] = conditions[name]["delay"]
        if not feasible:
            break
        selected: str | None
        if policy == "random":
            selected = str(rng.choice(feasible))
        elif policy == "fixed_order":
            selected = next(name for name in FEATURES if name in feasible)
        elif policy == "cheapest_first":
            selected = min(feasible, key=lambda name: (effective_costs[name], name))
        elif policy in {"greedy_information_gain", "cost_adjusted_information_gain",
                        "expected_loss_reduction", "delay_aware_loss_reduction"}:
            acquisition_costs = {name: COSTS[name] + (GROUP_COST[GROUP[name]] if GROUP[name] not in paid_groups else 0.0)
                                 for name in FEATURES}
            estimator = ExpectedUtilityAcquirer(model, conditional, acquisition_costs,
                abstention_cost=1 - threshold)
            options = {"feasible_measurements": set(feasible), "delays_seconds": delays}
            if policy == "greedy_information_gain":
                rec = estimator.recommend(evidence, objective="information_gain", **options)
            elif policy == "cost_adjusted_information_gain":
                rec = estimator.recommend(evidence, objective="information_gain", cost_weight=0.05, **options)
            elif policy == "expected_loss_reduction":
                rec = estimator.recommend(evidence, objective="expected_loss", cost_weight=0.08,
                                          delay_penalty_per_second=0.00008, **options)
            else:
                rec = estimator.recommend(evidence, objective="expected_loss", cost_weight=0.08,
                                          delay_penalty_per_second=0.0003, **options)
            selected = rec.measurement
            if selected is None:
                break
        else:
            raise ValueError(f"unknown policy: {policy}")
        before = probs
        request_event = env.request(selected)
        requested.add(selected)
        if request_event["event_type"] == "MeasurementRequested":
            paid_groups.add(GROUP[selected])
        event = env.advance_next()
        if event is None:
            break
        if event.get("event_type") == "MeasurementArrived":
            evidence[selected] = float(event["value"])
        after = model.predict_proba_mapping(evidence)
        actions.append({"request": request_event, "arrival": event,
                        "probabilities_before": before, "probabilities_after": after})
        if event["event_type"] == "DiagnosticTimeBudgetExceeded":
            break
    mapping = model.predict_proba_mapping(evidence)
    if policy == "complete_evidence_upper_bound":
        mapping = model.predict_proba_mapping({name: float(row[name]) for name in FEATURES})
    decision, hypothesis, confidence = _decision(mapping, threshold)
    if policy == "complete_evidence_upper_bound":
        total_cost = sum(COSTS.values()) + sum(GROUP_COST.values())
        spent = float(total_cost)
        elapsed = 0.0
    else:
        spent = env.spent_budget
        elapsed = (env.current_time - env.started_at).total_seconds()
    trace = {"schema_version": "telco-ai.trace.v1", "episode_id": str(row["episode_id"]), "model": type(model).__name__,
        "policy": policy, "issue_time": started_at.isoformat(), "initial_measurement": "sinr_db",
        "actions": actions, "requested_measurements": [event.get("request", {}).get("measurement_id") for event in actions],
        "arrived_measurements": sorted(evidence), "terminal_decision": decision,
        "accepted_hypothesis": hypothesis, "confidence": confidence,
        "diagnostic_cost": spent, "diagnostic_time_seconds": elapsed}
    actual = str(row["scenario_id"])
    score = {"episode_id": str(row["episode_id"]), "actual": actual, "decision": decision,
             "hypothesis": hypothesis, "correct": bool(decision == "accept" and hypothesis == actual),
             "accepted": decision == "accept", "confidence": confidence,
             "loss": (0.0 if hypothesis == actual else 1.0) if decision == "accept" else 1 - threshold,
             "cost": spent, "time": elapsed,
             "failed_or_rejected_measurements": sum(1 for action in actions if action.get("arrival", {}).get("event_type") in {"MeasurementFailed", "EvidenceRejected"})}
    return score, trace


def _bootstrap_mean(values: np.ndarray, seed: int, repeats: int = 2000) -> list[float] | None:
    if len(values) < 2:
        return None
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(repeats, len(values)))
    return [float(value) for value in np.quantile(values[draws].mean(axis=1), [0.025, 0.975])]


def _provenance(root: Path) -> dict[str, Any]:
    sources = [Path(__file__).resolve(), root / "src" / "acquisition" / "probabilistic.py",
               root / "src" / "acquisition" / "sequential.py", root / "src" / "synthetic" / "temporal_faults.py"]
    source_hashes = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    try:
        revision = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                                  text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(root), "status", "--porcelain"], capture_output=True,
                                    text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = "unknown", True
    return {"git_head": revision, "working_tree_dirty": dirty, "source_sha256": source_hashes}


def run_experiment(episodes: int = 450, steps: int = 32, seed: int = 42,
                   trace_path: Path | None = None, output_path: Path | None = None) -> dict[str, Any]:
    run_started = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    data = generate_episodes(n_episodes=episodes, steps=steps, seed=seed)
    split = split_episode_ids(data, seed=seed)
    window = min(8, steps)
    parts = {name: _episode_data(data, ids, window) for name, ids in split.items()}
    training = parts["train"]
    validation = parts["validation"].loc[~parts["validation"]["unknown_fault"]]
    test = parts["test"].loc[~parts["test"]["unknown_fault"]]
    x_train = training.loc[:, FEATURES].to_numpy(dtype=float)
    y_train = training["scenario_id"].astype(str).to_numpy()
    conditional = ClassConditionalGaussian().fit(x_train, y_train, FEATURES)
    fit_times = {}
    fit_started = time.perf_counter()
    gaussian = GaussianDiagnosticModel().fit(x_train, y_train, FEATURES)
    fit_times["gaussian_nb"] = time.perf_counter() - fit_started
    models: dict[str, Any] = {"gaussian_nb": gaussian}
    logistic = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=500, class_weight="balanced", random_state=seed))
    fit_started = time.perf_counter()
    logistic.fit(x_train, y_train)
    fit_times["logistic_regression"] = time.perf_counter() - fit_started
    models["logistic_regression"] = SklearnDiagnosticAdapter(logistic, FEATURES)
    conditions = {str(row.episode_id): _planned_conditions(str(row.episode_id), seed) for row in test.itertuples()}
    scored: dict[str, dict[str, list[dict[str, Any]]]] = {name: {policy: [] for policy in POLICIES} for name in models}
    traces: list[dict[str, Any]] = []
    thresholds = {}
    for model_name, model in models.items():
        thresholds[model_name] = _select_threshold(model, validation)
        for row in test.itertuples(index=False):
            series = pd.Series(row._asdict())
            for policy in POLICIES:
                score, trace = _run_episode(model, conditional, series, policy,
                    conditions[str(series["episode_id"])], thresholds[model_name], seed)
                scored[model_name][policy].append(score)
                traces.append(trace)
    results: dict[str, Any] = {}
    for model_name, policy_scores in scored.items():
        result_policies = {}
        for policy, records in policy_scores.items():
            accepted = np.asarray([row["accepted"] for row in records], dtype=bool)
            correct = np.asarray([row["correct"] for row in records], dtype=bool)
            losses = np.asarray([row["loss"] for row in records], dtype=float)
            order = np.argsort(-np.asarray([row["confidence"] for row in records], dtype=float))
            ordered_correct = correct[order].astype(float)
            coverage_curve = np.arange(1, len(records) + 1) / max(1, len(records))
            risk_curve = 1 - np.cumsum(ordered_correct) / np.arange(1, len(records) + 1)
            aurc = float(np.trapezoid(risk_curve, coverage_curve)) if len(records) > 1 else float(risk_curve[0])
            result_policies[policy] = {"test_episodes": len(records),
                "diagnostic_accuracy_all_episodes": float(correct.mean()),
                "accepted_prediction_accuracy": float(correct[accepted].mean()) if accepted.any() else None,
                "diagnostic_coverage": float(accepted.mean()),
                "selective_risk": float(1 - correct[accepted].mean()) if accepted.any() else None,
                "area_under_risk_coverage_curve": aurc,
                "false_confident_diagnoses": int(np.sum(accepted & ~correct)),
                "abstention_frequency": float(np.mean(~accepted)),
                "mean_diagnostic_loss": float(losses.mean()), "diagnostic_loss_episode_bootstrap_95pct_ci": _bootstrap_mean(losses, seed),
                "mean_measurement_cost": float(np.mean([row["cost"] for row in records])),
                "measurement_cost_episode_bootstrap_95pct_ci": _bootstrap_mean(np.asarray([row["cost"] for row in records]), seed + 1),
                "mean_diagnostic_time_seconds": float(np.mean([row["time"] for row in records])),
                "failed_or_stale_measurements_per_episode": float(np.mean([row["failed_or_rejected_measurements"] for row in records]))}
        initial_losses = np.asarray([row["loss"] for row in policy_scores["initial_only"]], dtype=float)
        for policy, records in policy_scores.items():
            differences = np.asarray([row["loss"] for row in records], dtype=float) - initial_losses
            result_policies[policy]["paired_loss_difference_vs_initial_only"] = float(differences.mean())
            result_policies[policy]["paired_loss_difference_vs_initial_only_episode_bootstrap_95pct_ci"] = _bootstrap_mean(differences, seed + 2)
        results[model_name] = {"validation_selected_acceptance_threshold": thresholds[model_name],
                               "model_fit_seconds": fit_times[model_name], "policies": result_policies}
    trace_path = trace_path or Path("experiments/synthetic/sequential_diagnosis_traces.jsonl")
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("w", encoding="utf-8") as stream:
        for trace in traces:
            stream.write(json.dumps(trace, separators=(",", ":"), allow_nan=False) + "\n")
    output = {"experiment_id": "correlated-temporal-sequential-risk-v1", "seed": seed,
        "dataset": "correlated-temporal-faults-v1", "dataset_type": "synthetic structural experiment; not simulator or network data",
        "training_episodes": int(training["episode_id"].nunique()), "validation_episodes": int(validation["episode_id"].nunique()),
        "calibration_episodes": int(parts["calibration"]["episode_id"].nunique()), "test_episodes": int(test["episode_id"].nunique()),
        "models": results,
        "protocol": {"split_unit": "episode_id", "episode_sha256": {name: hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
            for name, ids in split.items()}, "diagnostic_window_steps": window, "initial_evidence": ["sinr_db"],
            "measurement_budget": 6.0, "diagnostic_time_budget_seconds": 600, "maximum_evidence_age_seconds": 300,
            "measurement_failure_probability": 0.08, "unavailability_probability": 0.04,
            "paired_test_conditions": True, "decision_thresholds": "selected on validation only as the 80% initial-evidence confidence-coverage operating point; abstention cost is 1 minus that threshold",
            "expected_information_gain_assumption": "per-class, per-feature independent Gaussian marginals fitted on training episodes; correlation is not conditioned on already observed evidence",
            "conditional_measurement_model_trained_on": "training episodes only", "test_labels_visible_to_policy": False,
            "trace_path": str(trace_path), "policies": list(POLICIES)},
        "limitations": ["all results are synthetic and reflect generator structure", "episode-level scenario label is a controlled class, not physical fault truth",
            "complete evidence is an idealized upper-bound comparator that ignores failures and delay",
            "information-gain and expected-loss scores use an independent Gaussian marginal approximation",
            "two model families and one fixed generator configuration are preliminary"]}
    output["provenance"] = _provenance(root)
    output["runtime_seconds"] = float(time.perf_counter() - run_started)
    output_path = output_path or Path("experiments/synthetic/sequential_diagnosis_seed42.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    figure_dir = output_path.parent / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    for model_name, model_result in results.items():
        policies = model_result["policies"]
        names = list(policies)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter([policies[name]["mean_measurement_cost"] for name in names],
                   [policies[name]["mean_diagnostic_loss"] for name in names])
        for name in names:
            ax.annotate(name, (policies[name]["mean_measurement_cost"], policies[name]["mean_diagnostic_loss"]), fontsize=7)
        ax.set_xlabel("Mean measurement cost"); ax.set_ylabel("Mean diagnostic loss");
        ax.set_title(f"Sequential risk vs cost | {model_name} | synthetic episodes")
        ax.grid(alpha=0.25); fig.tight_layout()
        fig.savefig(figure_dir / f"sequential_risk_cost_{model_name}.png", dpi=150); plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter([policies[name]["mean_diagnostic_time_seconds"] for name in names],
                   [policies[name]["mean_diagnostic_loss"] for name in names])
        for name in names:
            ax.annotate(name, (policies[name]["mean_diagnostic_time_seconds"], policies[name]["mean_diagnostic_loss"]), fontsize=7)
        ax.set_xlabel("Mean diagnostic time (seconds)"); ax.set_ylabel("Mean diagnostic loss");
        ax.set_title(f"Sequential risk vs latency | {model_name} | synthetic episodes")
        ax.grid(alpha=0.25); fig.tight_layout()
        fig.savefig(figure_dir / f"sequential_risk_latency_{model_name}.png", dpi=150); plt.close(fig)
    manifest = {"experiment_id": output["experiment_id"], "seed": seed, "configuration": {"episodes": episodes,
        "steps": steps, "diagnostic_window_steps": window, "policies": list(POLICIES), "costs": COSTS,
        "group_costs": GROUP_COST}, "protocol": output["protocol"], "provenance": output["provenance"],
        "trace_path": str(trace_path), "trace_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
        "result_path": str(output_path), "figures_path": str(figure_dir), "runtime_seconds": output["runtime_seconds"]}
    output_path.with_name(output_path.stem + "_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=450)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("experiments/synthetic/sequential_diagnosis_seed42.json"))
    parser.add_argument("--traces", type=Path, default=Path("experiments/synthetic/sequential_diagnosis_traces.jsonl"))
    args = parser.parse_args()
    result = run_experiment(args.episodes, args.steps, args.seed, args.traces, args.output)
    model_output = {name: {policy: round(metrics["mean_diagnostic_loss"], 3)
                           for policy, metrics in model["policies"].items()} for name, model in result["models"].items()}
    print(json.dumps({"output": str(args.output), "trace_path": str(args.traces), "mean_diagnostic_loss": model_output}, indent=2))


if __name__ == "__main__":
    main()
