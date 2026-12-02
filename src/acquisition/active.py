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
        self.measurement_costs = dict(measurement_costs)
        self.cost_weight = float(cost_weight)

    def recommend(self, evidence: Mapping[str, float | None]) -> MeasurementRecommendation:
        current = self.model.predict_proba_mapping(evidence)
        current_entropy = _entropy(current)
        candidates: list[MeasurementRecommendation] = []
        for feature_index, feature in enumerate(self.model.feature_names):
            if evidence.get(feature) is not None or feature not in self.measurement_costs:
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
