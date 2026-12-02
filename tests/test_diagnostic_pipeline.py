import numpy as np

from src.acquisition.active import CostAwareAcquirer
from src.diagnosis.model import GaussianDiagnosticModel
from src.diagnosis.pipeline import TelemetryDiagnosticEngine
from src.telemetry.schema import TelemetryRecord


def test_pipeline_uses_telemetry_before_diagnosis_and_recommends_missing_evidence():
    model = GaussianDiagnosticModel().fit(
        np.array([[-8.0, 30.0], [-7.0, 31.0], [9.0, 30.0], [10.0, 31.0]]),
        np.array(["interference", "interference", "congestion", "congestion"]),
        feature_names=["sinr_db", "prb_utilization_pct"],
    )
    engine = TelemetryDiagnosticEngine(
        model,
        CostAwareAcquirer(model, {"sinr_db": 1.0, "prb_utilization_pct": 4.0}),
    )
    record = TelemetryRecord.from_mapping(
        {
            "timestamp": "2026-12-01T00:00:00Z",
            "cell_id": "cell-7",
            "metrics": {"sinr_db": None, "prb_utilization_pct": 30.5},
            "metric_units": {"sinr_db": "dB", "prb_utilization_pct": "percent"},
            "provenance": "synthetic",
        }
    )

    report = engine.diagnose(record)

    assert report["status"] == "requires_additional_measurements"
    assert report["recommended_measurement"]["name"] == "sinr_db"
    assert report["evidence"]["provenance"] == "synthetic"
    assert report["evidence"]["missing_metrics"] == ["sinr_db"]


def test_gaussian_predict_proba_uses_class_order_for_array_consumers():
    model = GaussianDiagnosticModel().fit(
        np.array([[0.0], [0.1], [4.0], [4.1]]),
        np.array(["zeta", "zeta", "alpha", "alpha"]),
        ["signal"],
    )

    probabilities = model.predict_proba(np.array([[0.0], [4.0]]))

    assert model.classes_.tolist() == ["alpha", "zeta"]
    assert probabilities.shape == (2, 2)
    assert probabilities[0, 1] > probabilities[0, 0]
    assert probabilities[1, 0] > probabilities[1, 1]
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
