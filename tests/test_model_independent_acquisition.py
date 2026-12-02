import numpy as np
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.acquisition.probabilistic import (ClassConditionalGaussian, ExpectedUtilityAcquirer,
                                           SklearnDiagnosticAdapter)


def _model():
    x = np.array([[-2.0, -1.0], [-1.0, -0.5], [1.0, 0.5], [2.0, 1.0]])
    y = np.array(["low", "low", "high", "high"])
    model = make_pipeline(SimpleImputer(strategy="median"), LogisticRegression()).fit(x, y)
    return x, y, SklearnDiagnosticAdapter(model, ("sinr", "load"))


def test_sklearn_adapter_uses_explicit_feature_order_and_accepts_missing_evidence():
    _x, _y, model = _model()

    probabilities = model.predict_proba_mapping({"load": None, "sinr": 1.5})

    assert list(probabilities) == ["high", "low"]
    assert sum(probabilities.values()) == pytest.approx(1)


def test_model_independent_acquirer_uses_train_fit_conditional_model_and_feasibility():
    x, y, model = _model()
    conditional = ClassConditionalGaussian().fit(x, y, feature_names=("sinr", "load"))
    acquirer = ExpectedUtilityAcquirer(model, conditional, {"sinr": 1, "load": 1})

    recommendation = acquirer.recommend({"sinr": None, "load": None}, feasible_measurements={"load"},
                                         objective="information_gain")

    assert recommendation.measurement == "load"
    assert np.isfinite(recommendation.expected_risk_reduction)
    assert recommendation.expected_risk_reduction >= 0


def test_delay_aware_utility_can_stop_when_measurement_is_too_costly_or_slow():
    x, y, model = _model()
    conditional = ClassConditionalGaussian().fit(x, y, feature_names=("sinr", "load"))
    acquirer = ExpectedUtilityAcquirer(model, conditional, {"sinr": 100, "load": 100})

    recommendation = acquirer.recommend({}, feasible_measurements={"sinr", "load"},
                                        delays_seconds={"sinr": 3600, "load": 3600},
                                        cost_weight=1.0, delay_penalty_per_second=1.0)

    assert recommendation.measurement is None


def test_conditional_measurement_model_supports_numeric_class_labels():
    x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0, 0, 1, 1])
    estimator = make_pipeline(SimpleImputer(strategy="median"), LogisticRegression()).fit(x, y)
    diagnostic = SklearnDiagnosticAdapter(estimator, ("sinr",))
    conditional = ClassConditionalGaussian().fit(x, y, ("sinr",))

    recommendation = ExpectedUtilityAcquirer(diagnostic, conditional, {"sinr": 0.1}).recommend({})

    assert recommendation.measurement == "sinr"
