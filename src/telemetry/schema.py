from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Mapping


class TelemetryValidationError(ValueError):
    """Raised when a telemetry record cannot be interpreted unambiguously."""


@dataclass(frozen=True)
class TelemetryRecord:
    timestamp: datetime
    cell_id: str
    metrics: Mapping[str, float | None]
    metric_units: Mapping[str, str]
    provenance: str
    ue_id: str | None = None
    freshness_seconds: float | None = None
    measurement_cost: Mapping[str, float] | None = None

    @property
    def missing_metrics(self) -> frozenset[str]:
        return frozenset(name for name, value in self.metrics.items() if value is None)

    @classmethod
    def from_mapping(cls, payload: Mapping[str, object]) -> "TelemetryRecord":
        required = {"timestamp", "cell_id", "metrics", "metric_units", "provenance"}
        missing = required - payload.keys()
        if missing:
            raise TelemetryValidationError(f"missing required fields: {sorted(missing)}")
        metrics = payload["metrics"]
        units = payload["metric_units"]
        if not isinstance(metrics, Mapping) or not isinstance(units, Mapping):
            raise TelemetryValidationError("metrics and metric_units must be mappings")
        if set(metrics) - set(units):
            raise TelemetryValidationError("each metric requires a unit")
        try:
            timestamp = datetime.fromisoformat(str(payload["timestamp"]).replace("Z", "+00:00"))
            normalized = {name: None if value is None else float(value) for name, value in metrics.items()}
        except (TypeError, ValueError) as error:
            raise TelemetryValidationError(f"invalid telemetry value: {error}") from error
        if not str(payload["cell_id"]).strip() or not str(payload["provenance"]).strip():
            raise TelemetryValidationError("cell_id and provenance must be non-empty")
        return cls(
            timestamp=timestamp,
            cell_id=str(payload["cell_id"]),
            metrics=normalized,
            metric_units={str(name): str(unit) for name, unit in units.items()},
            provenance=str(payload["provenance"]),
            ue_id=str(payload["ue_id"]) if payload.get("ue_id") is not None else None,
        )
