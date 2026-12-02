from __future__ import annotations

import numpy as np


def _probability_matrix(probabilities: np.ndarray, labels: np.ndarray | None = None,
                        *, allow_empty: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
    values = np.asarray(probabilities, dtype=float)
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("probabilities must be a 2D matrix with at least two classes")
    if not allow_empty and values.shape[0] == 0:
        raise ValueError("probability matrix must contain at least one sample")
    if not np.all(np.isfinite(values)) or np.any(values < 0) or np.any(values > 1):
        raise ValueError("probabilities must be finite and in [0, 1]")
    if values.shape[0] and not np.allclose(values.sum(axis=1), 1.0, rtol=1e-7, atol=1e-8):
        raise ValueError("each probability row must sum to one")
    if labels is None:
        return values, None
    raw_labels = np.asarray(labels)
    if raw_labels.ndim != 1 or len(raw_labels) != values.shape[0]:
        raise ValueError("labels must be a one-dimensional array matching probability rows")
    if not np.issubdtype(raw_labels.dtype, np.number) or not np.all(np.isfinite(raw_labels)) or np.any(raw_labels != np.floor(raw_labels)):
        raise ValueError("class labels must be finite integer indices")
    indices = raw_labels.astype(int)
    if np.any(indices < 0) or np.any(indices >= values.shape[1]):
        raise ValueError("class labels are outside the probability columns")
    return values, indices


def _binary_vectors(probabilities: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(probabilities, dtype=float)
    actual = np.asarray(labels, dtype=float)
    if values.ndim != 1 or actual.ndim != 1 or values.shape != actual.shape or values.size == 0:
        raise ValueError("binary probabilities and labels must be non-empty matching vectors")
    if not np.all(np.isfinite(values)) or np.any(values < 0) or np.any(values > 1):
        raise ValueError("binary probabilities must be finite and in [0, 1]")
    if not np.all(np.isfinite(actual)) or np.any((actual != 0) & (actual != 1)):
        raise ValueError("binary labels must contain only 0 or 1")
    return np.clip(values, 1e-12, 1 - 1e-12), actual


def binary_negative_log_likelihood(probabilities: np.ndarray, labels: np.ndarray) -> float:
    probabilities, labels = _binary_vectors(probabilities, labels)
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
        self._validate_candidates(self.candidate_temperatures)

    @staticmethod
    def _validate_candidates(candidates: np.ndarray) -> None:
        if candidates.ndim != 1 or candidates.size == 0 or not np.all(np.isfinite(candidates)) or np.any(candidates <= 0):
            raise ValueError("candidate temperatures must be a non-empty vector of finite positive values")

    def fit(self, probabilities: np.ndarray, labels: np.ndarray) -> "BinaryTemperatureScaler":
        probabilities, labels = _binary_vectors(probabilities, labels)
        logits = np.log(probabilities / (1 - probabilities))
        losses = [binary_negative_log_likelihood(self._sigmoid(logits / value), labels) for value in self.candidate_temperatures]
        self.temperature = float(self.candidate_temperatures[int(np.argmin(losses))])
        return self

    def transform(self, probabilities: np.ndarray) -> np.ndarray:
        probabilities = np.asarray(probabilities, dtype=float)
        if probabilities.ndim != 1 or not probabilities.size or not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0) or np.any(probabilities > 1):
            raise ValueError("binary probabilities must be a non-empty finite vector in [0, 1]")
        self._validate_temperature()
        probabilities = np.clip(probabilities, 1e-12, 1 - 1e-12)
        return self._sigmoid(np.log(probabilities / (1 - probabilities)) / self.temperature)

    def _validate_temperature(self) -> None:
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and positive")

    @staticmethod
    def _sigmoid(values: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-values))


class MulticlassTemperatureScaler:
    """Scalar temperature scaling fitted exclusively on a calibration partition."""

    def __init__(self, candidates: np.ndarray | None = None):
        self.candidates = np.asarray(candidates if candidates is not None else np.linspace(0.25, 5.0, 191))
        self.temperature = 1.0
        if self.candidates.ndim != 1 or not self.candidates.size or not np.all(np.isfinite(self.candidates)) or np.any(self.candidates <= 0):
            raise ValueError("candidate temperatures must be a non-empty vector of finite positive values")

    def fit(self, probabilities: np.ndarray, labels: np.ndarray) -> "MulticlassTemperatureScaler":
        probabilities, labels = _probability_matrix(probabilities, labels)
        assert labels is not None
        probabilities = np.clip(probabilities, 1e-12, 1.0)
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
        probabilities, _ = _probability_matrix(probabilities, allow_empty=True)
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        logits = np.log(np.clip(probabilities, 1e-12, 1.0)) / self.temperature
        logits -= logits.max(axis=1, keepdims=True)
        result = np.exp(logits)
        return result / result.sum(axis=1, keepdims=True)


class RegularizedMulticlassTemperatureScaler(MulticlassTemperatureScaler):
    """Temperature scaling with a fixed penalty that shrinks log-temperature toward zero."""

    def __init__(self, candidates: np.ndarray | None = None, regularization: float = 0.1):
        super().__init__(candidates)
        if not np.isfinite(regularization) or regularization < 0:
            raise ValueError("regularization must be finite and non-negative")
        self.regularization = float(regularization)

    def fit(self, probabilities: np.ndarray, labels: np.ndarray) -> "RegularizedMulticlassTemperatureScaler":
        probabilities, labels = _probability_matrix(probabilities, labels)
        assert labels is not None
        logits = np.log(np.clip(probabilities, 1e-12, 1.0))
        losses = []
        for temperature in self.candidates:
            scaled = logits / temperature
            scaled -= scaled.max(axis=1, keepdims=True)
            normalized = np.exp(scaled)
            normalized /= normalized.sum(axis=1, keepdims=True)
            nll = -np.log(np.clip(normalized[np.arange(len(labels)), labels], 1e-12, 1.0)).mean()
            losses.append(nll + self.regularization * np.log(temperature) ** 2)
        self.temperature = float(self.candidates[int(np.argmin(losses))])
        return self


class SplitConformalClassifier:
    """Split conformal prediction set using a disjoint calibration sample."""

    def __init__(self, miscoverage: float = 0.1):
        if not np.isfinite(miscoverage) or not 0 < miscoverage < 1:
            raise ValueError("miscoverage must be between zero and one")
        self.miscoverage = miscoverage

    def fit(self, probabilities: np.ndarray, labels: np.ndarray) -> "SplitConformalClassifier":
        probabilities, labels = _probability_matrix(probabilities, labels)
        assert labels is not None
        scores = 1.0 - probabilities[np.arange(len(labels)), labels]
        rank = int(np.ceil((len(scores) + 1) * (1 - self.miscoverage)))
        self.threshold_ = float(np.inf if rank > len(scores) else np.partition(scores, rank - 1)[rank - 1])
        return self

    def predict(self, probabilities: np.ndarray) -> list[list[int]]:
        probabilities, _ = _probability_matrix(probabilities, allow_empty=True)
        return [np.flatnonzero(1.0 - row <= self.threshold_).tolist() for row in probabilities]


def multiclass_brier_score(probabilities: np.ndarray, labels: np.ndarray) -> float:
    probabilities, labels = _probability_matrix(probabilities, labels)
    assert labels is not None
    one_hot = np.eye(probabilities.shape[1])[labels]
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def negative_log_likelihood(probabilities: np.ndarray, labels: np.ndarray) -> float:
    probabilities, labels = _probability_matrix(probabilities, labels)
    assert labels is not None
    return float(-np.log(np.clip(probabilities[np.arange(len(labels)), labels], 1e-12, 1.0)).mean())


def expected_calibration_error(probabilities: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels, dtype=float)
    if probabilities.shape != labels.shape or probabilities.ndim != 1 or probabilities.size == 0:
        raise ValueError("probabilities and labels must be one-dimensional with matching shape")
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("probabilities must be finite and in [0, 1]")
    if not np.all(np.isfinite(labels)) or np.any((labels != 0) & (labels != 1)):
        raise ValueError("correctness labels must be finite binary values")
    if not 1 <= n_bins:
        raise ValueError("n_bins must be positive")
    error = 0.0
    for lower in np.linspace(0.0, 1.0, n_bins, endpoint=False):
        upper = lower + 1.0 / n_bins
        in_bin = (probabilities >= lower) & (probabilities < upper if upper < 1 else probabilities <= upper)
        if np.any(in_bin):
            error += np.mean(in_bin) * abs(probabilities[in_bin].mean() - labels[in_bin].mean())
    return float(error)
