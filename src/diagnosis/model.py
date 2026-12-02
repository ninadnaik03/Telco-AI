from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class DiagnosisResult:
    probabilities: dict[str, float]
    status: str
    predicted_cause: str | None
    predictive_entropy: float
    observed_features: tuple[str, ...]


class GaussianDiagnosticModel:
    """Small deterministic Gaussian Naive Bayes baseline for numeric RAN KPIs."""

    def fit(self, features: np.ndarray, labels: np.ndarray, feature_names: Sequence[str]) -> "GaussianDiagnosticModel":
        features = np.asarray(features, dtype=float)
        labels = np.asarray(labels)
        if features.ndim != 2 or len(features) != len(labels) or features.shape[1] != len(feature_names):
            raise ValueError("features, labels, and feature_names have incompatible shapes")
        self.feature_names = tuple(feature_names)
        self.classes_ = np.unique(labels)
        self.priors_ = np.array([np.mean(labels == label) for label in self.classes_])
        self.means_ = np.vstack([features[labels == label].mean(axis=0) for label in self.classes_])
        self.variances_ = np.vstack([features[labels == label].var(axis=0) for label in self.classes_])
        self.variances_ = np.maximum(self.variances_, 1e-3)
        return self

    def predict_proba_mapping(self, evidence: Mapping[str, float | None]) -> dict[str, float]:
        observed = [(index, evidence[name]) for index, name in enumerate(self.feature_names)
                    if evidence.get(name) is not None and np.isfinite(float(evidence[name]))]
        log_probability = np.log(self.priors_)
        for index, value in observed:
            numeric = float(value)
            variance = self.variances_[:, index]
            mean = self.means_[:, index]
            log_probability += -0.5 * (np.log(2 * np.pi * variance) + ((numeric - mean) ** 2) / variance)
        log_probability -= np.max(log_probability)
        probability = np.exp(log_probability)
        probability /= probability.sum()
        return {str(label): float(score) for label, score in zip(self.classes_, probability, strict=True)}

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Return probabilities in ``classes_`` order for array-based evaluators."""
        values = np.asarray(features, dtype=float)
        if values.ndim != 2 or values.shape[1] != len(self.feature_names):
            raise ValueError("features must be a 2D array matching the fitted feature count")
        return np.vstack([
            [self.predict_proba_mapping(dict(zip(self.feature_names, row, strict=True)))[str(label)] for label in self.classes_]
            for row in values
        ])

    def diagnose(self, evidence: Mapping[str, float | None], abstain_threshold: float = 0.70) -> DiagnosisResult:
        probabilities = self.predict_proba_mapping(evidence)
        label, confidence = max(probabilities.items(), key=lambda item: item[1])
        entropy = -sum(value * np.log(value) for value in probabilities.values() if value > 0)
        observed = tuple(name for name in self.feature_names if evidence.get(name) is not None)
        return DiagnosisResult(
            probabilities=probabilities,
            status="accepted" if confidence >= abstain_threshold else "requires_additional_measurements",
            predicted_cause=label if confidence >= abstain_threshold else None,
            predictive_entropy=float(entropy),
            observed_features=observed,
        )
