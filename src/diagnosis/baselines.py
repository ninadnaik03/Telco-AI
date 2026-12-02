from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


class ProbabilisticClassifier(Protocol):
    classes_: np.ndarray
    def fit(self, features: np.ndarray, labels: np.ndarray) -> "ProbabilisticClassifier": ...
    def predict_proba(self, features: np.ndarray) -> np.ndarray: ...


def build_models(seed: int = 42) -> dict[str, ProbabilisticClassifier]:
    return {
        "logistic_regression": make_pipeline(SimpleImputer(strategy="median"), LogisticRegression(max_iter=1000, random_state=seed)),
        "random_forest": make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=seed, n_jobs=1)),
        "gradient_boosting": make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingClassifier(max_iter=100, random_state=seed)),
    }


class MajorityClassifier:
    def fit(self, features: np.ndarray, labels: np.ndarray) -> "MajorityClassifier":
        self.classes_, counts = np.unique(labels, return_counts=True)
        self.probability_ = counts / counts.sum()
        self.majority_ = self.classes_[np.argmax(counts)]
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        return np.tile(self.probability_, (len(features), 1))


class RuleClassifier:
    """Transparent fixed thresholds over SINR, load and BLER."""
    def fit(self, features: np.ndarray, labels: np.ndarray) -> "RuleClassifier":
        self.classes_ = np.unique(labels)
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        result = np.full((len(features), len(self.classes_)), 0.01 / max(1, len(self.classes_) - 1))
        indices = {name: i for i, name in enumerate(self.classes_)}
        for row_index, (sinr, load, bler) in enumerate(features):
            cause = "coverage" if sinr < -8 else "congestion" if load > 75 else "interference" if bler > 20 else self.classes_[0]
            result[row_index, indices.get(cause, 0)] = 0.99
        return result / result.sum(axis=1, keepdims=True)
