from __future__ import annotations

from src.acquisition.active import CostAwareAcquirer
from src.diagnosis.model import GaussianDiagnosticModel
from src.telemetry.schema import TelemetryRecord


class TelemetryDiagnosticEngine:
    """Structured diagnosis that makes telemetry, not text generation, the evidence source."""

    def __init__(self, model: GaussianDiagnosticModel, acquirer: CostAwareAcquirer, abstain_threshold: float = 0.70):
        self.model = model
        self.acquirer = acquirer
        self.abstain_threshold = abstain_threshold

    def diagnose(self, record: TelemetryRecord) -> dict[str, object]:
        evidence = {feature: record.metrics.get(feature) for feature in self.model.feature_names}
        diagnosis = self.model.diagnose(evidence, abstain_threshold=self.abstain_threshold)
        recommendation = self.acquirer.recommend(evidence) if diagnosis.status != "accepted" else None
        return {
            "cell_id": record.cell_id,
            "status": diagnosis.status,
            "predicted_cause": diagnosis.predicted_cause,
            "probabilities": diagnosis.probabilities,
            "predictive_entropy": diagnosis.predictive_entropy,
            "evidence": {
                "provenance": record.provenance,
                "timestamp": record.timestamp.isoformat(),
                "missing_metrics": sorted(record.missing_metrics),
                "observed_metrics": {name: value for name, value in evidence.items() if value is not None},
            },
            "recommended_measurement": None
            if recommendation is None or recommendation.measurement is None
            else {
                "name": recommendation.measurement,
                "expected_information_gain": recommendation.expected_information_gain,
                "cost": recommendation.measurement_cost,
                "utility": recommendation.utility,
            },
            "model": "gaussian-naive-bayes-baseline",
        }
