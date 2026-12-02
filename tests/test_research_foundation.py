import numpy as np
import pytest

from src.acquisition.active import CostAwareAcquirer
from src.diagnosis.model import GaussianDiagnosticModel
from src.rag.documents import select_valid_documents
from src.telemetry.schema import TelemetryRecord, TelemetryValidationError
from src.uncertainty.calibration import expected_calibration_error


def test_retrieval_discards_faiss_padding_and_duplicate_documents():
    documents = [{"id": "uplink"}, {"id": "load"}, {"id": "coverage"}]

    selected = select_valid_documents(documents, [2, -1, 1, 2, 99])

    assert selected == [documents[2], documents[1]]


def test_telemetry_keeps_missing_measurements_explicit():
    record = TelemetryRecord.from_mapping(
        {
            "timestamp": "2026-12-01T00:00:00Z",
            "cell_id": "cell-7",
            "metrics": {"sinr_db": None, "bler_pct": 12.0},
            "metric_units": {"sinr_db": "dB", "bler_pct": "percent"},
            "provenance": "synthetic",
        }
    )

    assert record.metrics["sinr_db"] is None
    assert record.missing_metrics == frozenset({"sinr_db"})


def test_telemetry_rejects_unlabeled_measurement_units():
    with pytest.raises(TelemetryValidationError, match="unit"):
        TelemetryRecord.from_mapping(
            {
                "timestamp": "2026-12-01T00:00:00Z",
                "cell_id": "cell-7",
                "metrics": {"sinr_db": -4.0},
                "provenance": "synthetic",
            }
        )


def test_diagnosis_abstains_when_partial_evidence_is_ambiguous():
    model = GaussianDiagnosticModel().fit(
        np.array([[-8.0, 30.0], [-7.0, 29.0], [10.0, 30.0], [11.0, 29.0]]),
        np.array(["interference", "interference", "congestion", "congestion"]),
        feature_names=["sinr_db", "prb_utilization_pct"],
    )

    result = model.diagnose({"prb_utilization_pct": 29.5}, abstain_threshold=0.70)

    assert result.status == "requires_additional_measurements"
    assert set(result.probabilities) == {"interference", "congestion"}


def test_cost_aware_acquisition_prefers_informative_low_cost_measurement():
    model = GaussianDiagnosticModel().fit(
        np.array([[-9.0, 28.0], [-8.0, 29.0], [9.0, 30.0], [10.0, 31.0]]),
        np.array(["interference", "interference", "congestion", "congestion"]),
        feature_names=["sinr_db", "prb_utilization_pct"],
    )
    acquirer = CostAwareAcquirer(
        model,
        measurement_costs={"sinr_db": 1.0, "prb_utilization_pct": 10.0},
        cost_weight=0.05,
    )

    recommendation = acquirer.recommend({})

    assert recommendation.measurement == "sinr_db"
    assert recommendation.expected_information_gain > 0


def test_expected_calibration_error_is_zero_for_perfectly_calibrated_predictions():
    probabilities = np.array([0.5, 0.5, 0.5, 0.5])
    labels = np.array([0, 1, 0, 1])

    assert expected_calibration_error(probabilities, labels, n_bins=2) == pytest.approx(0.0)
