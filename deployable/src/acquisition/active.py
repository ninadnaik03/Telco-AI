from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from src.diagnosis.model import GaussianDiagnosticModel


@dataclass(frozen=True)
class MeasurementRecommendation:
    measurement: str | None
    expected_information_gain: float
    measurement_cost: float
    utility: float


def _entropy(probabilities: Mapping[str, float]) -> float:
    return float(-sum(value * np.log(value) for value in probabilities.values() if value > 0))


class CostAwareAcquirer:
    def __init__(self, model: GaussianDiagnosticModel, measurement_costs: Mapping[str, float], cost_weight: float = 0.0):
        self.model = model
        features = set(model.feature_names)
        if set(measurement_costs) != features:
            raise ValueError("every model feature must have exactly one measurement cost")
        try:
            self.measurement_costs = {str(name): float(cost) for name, cost in measurement_costs.items()}
            self.cost_weight = float(cost_weight)
        except (TypeError, ValueError) as error:
            raise ValueError("measurement costs and cost_weight must be numeric") from error
        if any(not np.isfinite(cost) or cost < 0 for cost in self.measurement_costs.values()):
            raise ValueError("measurement costs must be finite and non-negative")
        if not np.isfinite(self.cost_weight) or self.cost_weight < 0:
            raise ValueError("cost_weight must be finite and non-negative")

    def recommend(self, evidence: Mapping[str, float | None], feasible_measurements: set[str] | None = None) -> MeasurementRecommendation:
        unknown = set(evidence).difference(self.model.feature_names)
        if unknown:
            raise ValueError(f"evidence contains unknown measurements: {sorted(unknown)}")
        feasible = set(self.model.feature_names) if feasible_measurements is None else set(feasible_measurements)
        if not feasible.issubset(self.model.feature_names):
            raise ValueError("feasible measurements must be known model features")
        current = self.model.predict_proba_mapping(evidence)
        current_entropy = _entropy(current)
        candidates: list[MeasurementRecommendation] = []
        for feature_index, feature in enumerate(self.model.feature_names):
            if evidence.get(feature) is not None or feature not in feasible:
                continue
            expected_entropy = 0.0
            for class_index, label in enumerate(self.model.classes_):
                candidate_evidence = dict(evidence)
                candidate_evidence[feature] = float(self.model.means_[class_index, feature_index])
                expected_entropy += current[str(label)] * _entropy(self.model.predict_proba_mapping(candidate_evidence))
            gain = max(0.0, current_entropy - expected_entropy)
            cost = self.measurement_costs[feature]
            candidates.append(MeasurementRecommendation(feature, gain, cost, gain - self.cost_weight * cost))
        return max(candidates, key=lambda item: item.utility) if candidates else MeasurementRecommendation(None, 0.0, 0.0, 0.0)
