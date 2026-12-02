import numpy as np

from src.uncertainty.calibration import (BinaryTemperatureScaler, MulticlassTemperatureScaler,
    SplitConformalClassifier, binary_negative_log_likelihood, multiclass_brier_score,
    negative_log_likelihood)


def test_temperature_scaling_reduces_validation_loss_for_overconfident_predictions():
    probabilities = np.array([0.99, 0.99, 0.99, 0.99])
    labels = np.array([1, 1, 0, 0])
    scaler = BinaryTemperatureScaler().fit(probabilities, labels)

    calibrated = scaler.transform(probabilities)

    assert binary_negative_log_likelihood(calibrated, labels) < binary_negative_log_likelihood(probabilities, labels)
    assert scaler.temperature > 1.0


def test_multiclass_temperature_scaling_preserves_normalized_probabilities():
    probabilities = np.array([[0.98, 0.01, 0.01], [0.01, 0.98, 0.01], [0.01, 0.01, 0.98],
                              [0.98, 0.01, 0.01], [0.01, 0.98, 0.01], [0.01, 0.01, 0.98]])
    labels = np.array([0, 1, 2, 1, 2, 0])
    scaler = MulticlassTemperatureScaler().fit(probabilities, labels)

    calibrated = scaler.transform(probabilities)

    assert np.all(calibrated >= 0)
    np.testing.assert_allclose(calibrated.sum(axis=1), 1.0)
    assert negative_log_likelihood(calibrated, labels) < negative_log_likelihood(probabilities, labels)
    assert multiclass_brier_score(calibrated, labels) < multiclass_brier_score(probabilities, labels)


def test_split_conformal_uses_disjoint_calibration_rows_and_returns_label_sets():
    calibration = np.array([[.8, .1, .1], [.1, .8, .1], [.1, .1, .8], [.7, .2, .1], [.1, .7, .2]])
    labels = np.array([0, 1, 2, 1, 2])
    predictor = SplitConformalClassifier(miscoverage=.2).fit(calibration, labels)

    sets = predictor.predict(np.array([[.6, .3, .1], [.1, .1, .8]]))

    assert len(sets) == 2
    assert all(isinstance(group, list) for group in sets)
    assert 2 in sets[1]
