import numpy as np
import pytest

from src.acquisition.benchmark import HiddenMeasurementEnvironment, run_policy
from src.diagnosis.model import GaussianDiagnosticModel


def test_environment_reveals_only_requested_measurements_and_enforces_budget():
    env = HiddenMeasurementEnvironment(
        ["sinr", "load"], {"sinr": 2.0, "load": 1.0}, budget=2.0,
        unavailable={"load"},
    )
    env.reset([4.0, 80.0], initial_features=[])

    assert env.observation() == {}
    assert env.acquire("sinr") == 4.0
    assert env.observation() == {"sinr": 4.0}
    with pytest.raises(ValueError):
        env.acquire("load")


def test_fixed_and_cheapest_policies_use_only_observed_features():
    x = np.array([[-8., 30.], [-7., 31.], [9., 90.], [10., 91.]])
    y = np.array(["coverage", "coverage", "congestion", "congestion"])
    model = GaussianDiagnosticModel().fit(x, y, ["sinr", "load"])
    result = run_policy(model, [8., 85.], "cheapest", {"sinr": 3., "load": 1.}, budget=1.)

    assert result["acquired"] == ["load"]
    assert result["cost"] == 1.
    assert result["probabilities"] and abs(sum(result["probabilities"].values()) - 1) < 1e-9


def test_information_gain_selects_best_feasible_feature_when_top_feature_is_unaffordable():
    x = np.array([[-8., 30.], [-7., 31.], [9., 90.], [10., 91.]])
    y = np.array(["coverage", "coverage", "congestion", "congestion"])
    model = GaussianDiagnosticModel().fit(x, y, ["sinr", "load"])
    policy = run_policy(model, [8., 85.], "greedy_information_gain",
                        {"sinr": 9., "load": 1.}, budget=1.)

    assert policy["acquired"] == ["load"]
    assert policy["cost"] <= 1.


@pytest.mark.parametrize("budget,costs", [
    (float("nan"), {"sinr": 1., "load": 1.}),
    (1., {"sinr": 1.}),
    (1., {"sinr": -1., "load": 1.}),
    (1., {"sinr": float("nan"), "load": 1.}),
    (1., {"sinr": 1., "load": 1., "extra": 0.}),
    (1., {"sinr": "invalid", "load": 1.}),
])
def test_measurement_environment_rejects_invalid_budget_or_cost_contract(budget, costs):
    with pytest.raises(ValueError):
        HiddenMeasurementEnvironment(["sinr", "load"], costs, budget)
