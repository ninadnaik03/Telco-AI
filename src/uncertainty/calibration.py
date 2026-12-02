from __future__ import annotations

import numpy as np


def binary_negative_log_likelihood(probabilities: np.ndarray, labels: np.ndarray) -> float:
    probabilities = np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1 - 1e-12)
    labels = np.asarray(labels, dtype=float)
    return float(-np.mean(labels * np.log(probabilities) + (1 - labels) * np.log(1 - probabilities)))


class BinaryTemperatureScaler:
    """Validation-only temperature scaling for binary probability outputs."""

    def __init__(self, candidate_temperatures: np.ndarray | None = None):
        self.candidate_temperatures = (
            np.asarray(candidate_temperatures, dtype=float)
            if candidate_temperatures is not None
            else np.linspace(0.25, 10.0, 200)
        )
        self.temperature = 1.0

    def fit(self, probabilities: np.ndarray, labels: np.ndarray) -> "BinaryTemperatureScaler":
        probabilities = np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1 - 1e-12)
        logits = np.log(probabilities / (1 - probabilities))
        losses = [binary_negative_log_likelihood(self._sigmoid(logits / value), labels) for value in self.candidate_temperatures]
        self.temperature = float(self.candidate_temperatures[int(np.argmin(losses))])
        return self

    def transform(self, probabilities: np.ndarray) -> np.ndarray:
        probabilities = np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1 - 1e-12)
        return self._sigmoid(np.log(probabilities / (1 - probabilities)) / self.temperature)

    @staticmethod
    def _sigmoid(values: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-values))


class MulticlassTemperatureScaler:
    """Scalar temperature scaling fitted exclusively on a calibration partition."""

    def __init__(self, candidates: np.ndarray | None = None):
        self.candidates = np.asarray(candidates if candidates is not None else np.linspace(0.25, 5.0, 191))
        self.temperature = 1.0

    def fit(self, probabilities: np.ndarray, labels: np.ndarray) -> "MulticlassTemperatureScaler":
        probabilities = np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1.0)
        labels = np.asarray(labels, dtype=int)
        if probabilities.ndim != 2 or probabilities.shape[0] != len(labels):
            raise ValueError("expected an (n_samples, n_classes) probability matrix and matching labels")
        logits = np.log(probabilities)
        losses = []
        for temperature in self.candidates:
            scaled = logits / temperature
            scaled -= scaled.max(axis=1, keepdims=True)
            normalized = np.exp(scaled)
            normalized /= normalized.sum(axis=1, keepdims=True)
            losses.append(-np.log(np.clip(normalized[np.arange(len(labels)), labels], 1e-12, 1)).mean())
        self.temperature = float(self.candidates[int(np.argmin(losses))])
        return self

    def transform(self, probabilities: np.ndarray) -> np.ndarray:
        logits = np.log(np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1.0)) / self.temperature
        logits -= logits.max(axis=1, keepdims=True)
        result = np.exp(logits)
        return result / result.sum(axis=1, keepdims=True)


class SplitConformalClassifier:
    """Split conformal prediction set using a disjoint calibration sample."""

    def __init__(self, miscoverage: float = 0.1):
        if not 0 < miscoverage < 1:
            raise ValueError("miscoverage must be between zero and one")
        self.miscoverage = miscoverage

    def fit(self, probabilities: np.ndarray, labels: np.ndarray) -> "SplitConformalClassifier":
        probabilities = np.asarray(probabilities, dtype=float)
        labels = np.asarray(labels, dtype=int)
        if probabilities.ndim != 2 or probabilities.shape[0] != len(labels):
            raise ValueError("expected an (n_samples, n_classes) probability matrix and matching labels")
        scores = 1.0 - probabilities[np.arange(len(labels)), labels]
        rank = min(len(scores), int(np.ceil((len(scores) + 1) * (1 - self.miscoverage))))
        self.threshold_ = float(np.partition(scores, rank - 1)[rank - 1])
        return self

    def predict(self, probabilities: np.ndarray) -> list[list[int]]:
        probabilities = np.asarray(probabilities, dtype=float)
        return [np.flatnonzero(1.0 - row <= self.threshold_).tolist() for row in probabilities]


def multiclass_brier_score(probabilities: np.ndarray, labels: np.ndarray) -> float:
    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels, dtype=int)
    one_hot = np.eye(probabilities.shape[1])[labels]
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def negative_log_likelihood(probabilities: np.ndarray, labels: np.ndarray) -> float:
    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels, dtype=int)
    return float(-np.log(np.clip(probabilities[np.arange(len(labels)), labels], 1e-12, 1.0)).mean())


def expected_calibration_error(probabilities: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels, dtype=float)
    if probabilities.shape != labels.shape or probabilities.ndim != 1:
        raise ValueError("probabilities and labels must be one-dimensional with matching shape")
    if not 1 <= n_bins:
        raise ValueError("n_bins must be positive")
    error = 0.0
    for lower in np.linspace(0.0, 1.0, n_bins, endpoint=False):
        upper = lower + 1.0 / n_bins
        in_bin = (probabilities >= lower) & (probabilities < upper if upper < 1 else probabilities <= upper)
        if np.any(in_bin):
            error += np.mean(in_bin) * abs(probabilities[in_bin].mean() - labels[in_bin].mean())
    return float(error)
