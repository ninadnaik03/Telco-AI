import json
import subprocess
import sys

import numpy as np

import scripts.run_synthetic_benchmark as benchmark
from scripts.run_synthetic_benchmark import POLICIES, _label_indices, generate_dataset, stratified_splits


def test_synthetic_benchmark_writes_reproducible_metrics(tmp_path):
    output = tmp_path / "results.json"

    completed = subprocess.run(
        [sys.executable, "scripts/run_synthetic_benchmark.py", "--seed", "17", "--output", str(output)],
        check=True,
        capture_output=True,
        text=True,
    )

    results = json.loads(output.read_text(encoding="utf-8"))
    assert results["dataset"] == "synthetic-ran-faults-v1"
    assert results["seed"] == 17
    assert 0.0 <= results["test"]["accuracy"] <= 1.0
    assert "active_acquisition" in results
    assert completed.returncode == 0


def test_splits_are_disjoint_stratified_and_calibration_is_separate():
    _, labels = generate_dataset(17)
    splits = stratified_splits(labels, 17)

    assert {name: len(rows) for name, rows in splits.items()} == {
        "train": 162, "temperature": 27, "conformal": 27, "test": 54,
    }
    all_indices = np.concatenate(list(splits.values()))
    assert len(np.unique(all_indices)) == len(labels)
    assert {name: set(labels[rows]) for name, rows in splits.items()} == {
        name: set(np.unique(labels)) for name in splits
    }


def test_label_indices_follow_class_order_not_first_position_in_full_dataset():
    classes = np.array(["alpha", "beta", "gamma"])
    labels = np.array(["gamma", "alpha", "beta", "gamma"])

    assert _label_indices(classes, labels).tolist() == [2, 0, 1, 2]


def test_seed_43_class_labels_map_into_probability_column_range():
    _, labels = generate_dataset(43)
    splits = stratified_splits(labels, 43)
    encoded = _label_indices(np.unique(labels), labels[splits["temperature"]])

    assert encoded.min() == 0
    assert encoded.max() == 2


def test_shift_severity_is_measured_in_generator_standard_deviations():
    x = np.zeros((1, 3))

    shifted = benchmark.apply_sinr_shift(x, 1.5)

    assert shifted[0, 0] == 1.5 * 3.0


def test_policy_count_is_separate_from_policy_budget_configurations(tmp_path):
    output = tmp_path / "results.json"
    completed = subprocess.run([sys.executable, "scripts/run_synthetic_benchmark.py", "--seed", "17",
                                "--output", str(output)], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    result = json.loads(output.read_text(encoding="utf-8"))
    manifest = json.loads((tmp_path / "experiment_manifest.json").read_text(encoding="utf-8"))

    assert result["active_acquisition"]["policy_count"] == len(POLICIES)
    assert result["active_acquisition"]["policy_budget_config_count"] == 31
    assert manifest["config"]["policy_count"] == len(POLICIES)
    assert manifest["config"]["policy_budget_config_count"] == 31
