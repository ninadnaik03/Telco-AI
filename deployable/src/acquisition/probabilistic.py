"""Model-independent probabilities and training-only conditional evidence estimates."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

import numpy as np


class ProbabilisticDiagnostic(Protocol):
    classes_: np.ndarray
    feature_names: tuple[str, ...]
    def predict_proba_mapping(self, evidence: Mapping[str, float | None]) -> dict[str, float]: ...


class SklearnDiagnosticAdapter:
    """Adapt a fitted sklearn probabilistic classifier to partial named evidence."""
    def __init__(self, estimator: Any, feature_names: Sequence[str]):
        self.estimator = estimator
        self.feature_names = tuple(feature_names)
        if not self.feature_names or len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("feature_names must be nonempty and unique")
        if not hasattr(estimator, "classes_") or not hasattr(estimator, "predict_proba"):
            raise TypeError("estimator must be fitted and implement classes_ and predict_proba")
        self.classes_ = np.asarray(estimator.classes_)
        if len(self.classes_) < 2:
            raise ValueError("diagnostic estimator must have at least two classes")

    def predict_proba_mapping(self, evidence: Mapping[str, float | None]) -> dict[str, float]:
        unknown = set(evidence).difference(self.feature_names)
        if unknown:
            raise ValueError(f"unknown measurements: {sorted(unknown)}")
        row = np.full((1, len(self.feature_names)), np.nan, dtype=float)
        for index, name in enumerate(self.feature_names):
            value = evidence.get(name)
            if value is not None:
                numeric = float(value)
                if not np.isfinite(numeric):
                    raise ValueError(f"measurement {name} must be finite or None")
                row[0, index] = numeric
        probabilities = np.asarray(self.estimator.predict_proba(row), dtype=float)
        if probabilities.shape != (1, len(self.classes_)) or not np.isfinite(probabilities).all():
            raise ValueError("estimator returned invalid probabilities")
        if (probabilities < 0).any() or not np.isclose(probabilities.sum(), 1.0, atol=1e-7):
            raise ValueError("estimator probabilities must be non-negative and sum to one")
        return {str(label): float(probability) for label, probability in zip(self.classes_, probabilities[0], strict=True)}


class ClassConditionalGaussian:
    """Per-class, per-feature Gaussian marginals estimated only from fit data.

    The independence assumption is a tractable acquisition approximation. It is
    not a claim that RAN measurements are conditionally independent.
    """
    _nodes, _weights = np.polynomial.hermite.hermgauss(3)

    def fit(self, features: np.ndarray, labels: Sequence[object], feature_names: Sequence[str]) -> "ClassConditionalGaussian":
        values = np.asarray(features, dtype=float)
        target = np.asarray(labels)
        names = tuple(feature_names)
        if values.ndim != 2 or values.shape != (len(target), len(names)) or len(target) == 0:
            raise ValueError("training features, labels, and feature_names have incompatible shapes")
        if not np.isfinite(values).all():
            raise ValueError("conditional measurement training data must be finite")
        self.feature_names = names
        self.classes_ = np.unique(target)
        self.means_ = np.empty((len(self.classes_), values.shape[1]))
        self.variances_ = np.empty_like(self.means_)
        for index, label in enumerate(self.classes_):
            class_values = values[target == label]
            if len(class_values) < 2:
                raise ValueError(f"class {label!r} needs at least two training examples")
            self.means_[index] = class_values.mean(axis=0)
            self.variances_[index] = np.maximum(class_values.var(axis=0), 1e-6)
        return self

    def quadrature(self, feature: str, class_label: object) -> tuple[np.ndarray, np.ndarray]:
        if feature not in self.feature_names:
            raise ValueError(f"unknown feature: {feature}")
        index = self.feature_names.index(feature)
        matches = [i for i, label in enumerate(self.classes_) if str(label) == str(class_label)]
        if len(matches) != 1:
            raise ValueError(f"unknown conditional class label: {class_label!r}")
        class_index = matches[0]
        nodes = self.means_[class_index, index] + np.sqrt(2 * self.variances_[class_index, index]) * self._nodes
        return nodes, self._weights / np.sqrt(np.pi)


@dataclass(frozen=True)
class AcquisitionUtility:
    measurement: str | None
    expected_risk_reduction: float
    expected_information_gain: float
    cost: float
    delay_seconds: float
    utility: float


def _entropy(probabilities: Sequence[float]) -> float:
    p = np.asarray(probabilities, dtype=float)
    return float(-np.sum(p[p > 0] * np.log(p[p > 0])))


class ExpectedUtilityAcquirer:
    """Rank evidence by expected risk/entropy reduction using a fit-only model."""
    def __init__(self, diagnostic: ProbabilisticDiagnostic, conditional: ClassConditionalGaussian,
                 measurement_costs: Mapping[str, float], *, misdiagnosis_cost: float = 1.0,
                 abstention_cost: float = 0.25):
        self.diagnostic = diagnostic
        self.conditional = conditional
        self.feature_names = tuple(diagnostic.feature_names)
        if set(self.feature_names) != set(conditional.feature_names):
            raise ValueError("diagnostic and conditional model features must match")
        if set(measurement_costs) != set(self.feature_names):
            raise ValueError("each measurement needs exactly one cost")
        self.costs = {name: float(value) for name, value in measurement_costs.items()}
        if any(not np.isfinite(value) or value < 0 for value in self.costs.values()):
            raise ValueError("measurement costs must be finite and non-negative")
        self.misdiagnosis_cost = float(misdiagnosis_cost)
        self.abstention_cost = float(abstention_cost)
        if not np.isfinite(self.misdiagnosis_cost) or self.misdiagnosis_cost <= 0 or not np.isfinite(self.abstention_cost) or self.abstention_cost < 0:
            raise ValueError("decision costs must be finite; misdiagnosis positive and abstention non-negative")

    def terminal_risk(self, probabilities: Mapping[str, float]) -> float:
        max_probability = max(probabilities.values(), default=0.0)
        return min(self.misdiagnosis_cost * (1 - max_probability), self.abstention_cost)

    def recommend(self, evidence: Mapping[str, float | None], *, feasible_measurements: set[str] | None = None,
                  delays_seconds: Mapping[str, float] | None = None, cost_weight: float = 0.0,
                  delay_penalty_per_second: float = 0.0, objective: str = "expected_loss") -> AcquisitionUtility:
        unknown = set(evidence).difference(self.feature_names)
        feasible = set(self.feature_names) if feasible_measurements is None else set(feasible_measurements)
        if unknown or not feasible.issubset(self.feature_names):
            raise ValueError("evidence and feasible measurements must use known features")
        if objective not in {"expected_loss", "information_gain"}:
            raise ValueError("objective must be expected_loss or information_gain")
        for value in (cost_weight, delay_penalty_per_second):
            if not np.isfinite(float(value)) or float(value) < 0:
                raise ValueError("cost and delay penalties must be finite and non-negative")
        delays = dict(delays_seconds or {})
        if set(delays).difference(self.feature_names) or any(not np.isfinite(float(v)) or float(v) < 0 for v in delays.values()):
            raise ValueError("delays must be finite, non-negative, and use known features")
        current_map = self.diagnostic.predict_proba_mapping(evidence)
        labels = list(current_map)
        current = np.asarray([current_map[label] for label in labels], dtype=float)
        current_entropy = _entropy(current)
        current_risk = self.terminal_risk(current_map)
        candidates: list[AcquisitionUtility] = []
        for feature in self.feature_names:
            if feature not in feasible or evidence.get(feature) is not None:
                continue
            expected_risk = 0.0
            expected_entropy = 0.0
            for label, class_probability in zip(labels, current, strict=True):
                if class_probability <= 0:
                    continue
                nodes, weights = self.conditional.quadrature(feature, label)
                for value, weight in zip(nodes, weights, strict=True):
                    updated = self.diagnostic.predict_proba_mapping({**evidence, feature: float(value)})
                    expected_risk += class_probability * float(weight) * self.terminal_risk(updated)
                    expected_entropy += class_probability * float(weight) * _entropy([updated.get(name, 0.0) for name in labels])
            risk_reduction = max(0.0, current_risk - expected_risk)
            information_gain = max(0.0, current_entropy - expected_entropy)
            cost = self.costs[feature]
            delay = float(delays.get(feature, 0.0))
            base = risk_reduction if objective == "expected_loss" else information_gain
            utility = base - cost_weight * cost - delay_penalty_per_second * delay
            candidates.append(AcquisitionUtility(feature, risk_reduction, information_gain, cost, delay, utility))
        if not candidates:
            return AcquisitionUtility(None, 0.0, 0.0, 0.0, 0.0, 0.0)
        best = max(candidates, key=lambda value: value.utility)
        if best.utility <= 0:
            return AcquisitionUtility(None, best.expected_risk_reduction, best.expected_information_gain,
                                      best.cost, best.delay_seconds, best.utility)
        return best
