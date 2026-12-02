"""Hidden-evidence environment and deterministic acquisition policies."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from src.acquisition.active import CostAwareAcquirer
from src.diagnosis.model import GaussianDiagnosticModel


@dataclass
class HiddenMeasurementEnvironment:
    feature_names: Sequence[str]
    costs: Mapping[str, float]
    budget: float
    unavailable: set[str] | None = None

    def __post_init__(self) -> None:
        try:
            self.budget = float(self.budget)
            self.costs = {str(name): float(value) for name, value in self.costs.items()}
        except (TypeError, ValueError, AttributeError) as error:
            raise ValueError("budget and measurement costs must be numeric") from error
        if not np.isfinite(self.budget) or self.budget < 0:
            raise ValueError("budget must be finite and non-negative")
        if not self.feature_names or any(not isinstance(name, str) or not name.strip() for name in self.feature_names):
            raise ValueError("feature_names must be non-empty strings")
        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("feature_names must be non-empty and unique")
        if set(self.costs) != set(self.feature_names):
            raise ValueError("every feature must have exactly one cost and no unknown costs")
        if any(not np.isfinite(value) or value < 0 for value in self.costs.values()):
            raise ValueError("measurement costs must be finite and non-negative")
        self.unavailable = set(self.unavailable or ())
        if not self.unavailable.issubset(self.feature_names):
            raise ValueError("unavailable measurements must be known features")
        self._hidden: dict[str, float] = {}
        self._observed: dict[str, float] = {}
        self.spent = 0.0

    def reset(self, values: Sequence[float], initial_features: Sequence[str] = ()) -> dict[str, float]:
        if len(values) != len(self.feature_names):
            raise ValueError("values must match feature_names")
        self._hidden = dict(zip(self.feature_names, map(float, values), strict=True))
        self._observed = {}
        self.spent = 0.0
        for feature in initial_features:
            self.acquire(feature)
        return self.observation()

    def observation(self) -> dict[str, float]:
        return dict(self._observed)

    def acquire(self, feature: str) -> float:
        if feature not in self._hidden or feature in self._observed:
            raise ValueError("measurement is unknown or already acquired")
        if feature in self.unavailable:
            raise ValueError("measurement is unavailable")
        cost = float(self.costs.get(feature, 0.0))
        if self.spent + cost > self.budget + 1e-12:
            raise ValueError("measurement exceeds remaining budget")
        value = self._hidden[feature]
        self._observed[feature] = value
        self.spent += cost
        return value


def run_policy(
    model: GaussianDiagnosticModel,
    values: Sequence[float],
    policy: str,
    costs: Mapping[str, float],
    budget: float,
    *,
    initial_features: Sequence[str] = (),
    unavailable: set[str] | None = None,
    seed: int = 42,
    max_steps: int | None = None,
) -> dict[str, object]:
    env = HiddenMeasurementEnvironment(model.feature_names, costs, budget, unavailable)
    evidence = env.reset(values, initial_features)
    order = list(model.feature_names)
    rng = np.random.default_rng(seed)
    acquirer = CostAwareAcquirer(model, costs, cost_weight=0.0 if policy == "greedy_information_gain" else 0.25)
    steps = 0
    while steps < (max_steps if max_steps is not None else len(order)):
        candidates = [f for f in order if f not in evidence and f not in env.unavailable and costs.get(f, 0) + env.spent <= budget + 1e-12]
        if not candidates or policy == "initial_only":
            break
        if policy == "complete":
            choice = candidates[0]
        elif policy == "fixed_order":
            choice = candidates[0]
        elif policy == "random":
            choice = str(rng.choice(candidates))
        elif policy == "cheapest":
            choice = min(candidates, key=lambda f: (costs.get(f, 0), order.index(f)))
        elif policy in {"greedy_information_gain", "cost_adjusted_information_gain"}:
            recommendation = acquirer.recommend(evidence, feasible_measurements=set(candidates))
            choice = recommendation.measurement
            if choice not in candidates:
                break
        else:
            raise ValueError(f"unknown acquisition policy: {policy}")
        if choice is None:
            break
        evidence[choice] = env.acquire(choice)
        steps += 1
    probabilities = model.predict_proba_mapping(evidence)
    return {"policy": policy, "probabilities": probabilities, "prediction": max(probabilities, key=probabilities.get),
            "acquired": [f for f in order if f in evidence and f not in initial_features],
            "cost": env.spent, "steps": steps, "observed": evidence}
