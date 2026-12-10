"""Deterministic discrete-event environment for delayed hidden measurements."""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any


def _aware(value: datetime, name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True)
class MeasurementPlan:
    """Hidden episode measurement plan. Values are exposed only on valid arrival."""
    measurement_id: str
    value: float
    units: str
    source_entity: str
    source_timestamp: datetime
    cost: float
    delay_seconds: float = 0.0
    freshness_limit_seconds: float | None = 300.0
    available: bool = True
    will_fail: bool = False
    group: str | None = None
    group_cost: float = 0.0

    def __post_init__(self) -> None:
        if not self.measurement_id.strip() or not self.units.strip() or not self.source_entity.strip():
            raise ValueError("measurement_id, units, and source_entity must be non-empty")
        object.__setattr__(self, "source_timestamp", _aware(self.source_timestamp, "source_timestamp"))
        if not math.isfinite(float(self.value)):
            raise ValueError("measurement value must be finite")
        for name in ("cost", "delay_seconds", "group_cost"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, value)
        if self.freshness_limit_seconds is not None:
            freshness = float(self.freshness_limit_seconds)
            if not math.isfinite(freshness) or freshness < 0:
                raise ValueError("freshness_limit_seconds must be finite and non-negative or None")
            object.__setattr__(self, "freshness_limit_seconds", freshness)


class SequentialMeasurementEnvironment:
    """A deterministic event queue that never reveals pending/future measurements."""

    def __init__(self, plans: list[MeasurementPlan], budget: float, time_budget_seconds: float,
                 started_at: datetime, default_freshness_seconds: float = 300.0):
        self.started_at = _aware(started_at, "started_at")
        self.current_time = self.started_at
        self.budget = float(budget)
        self.time_budget_seconds = float(time_budget_seconds)
        self.default_freshness_seconds = float(default_freshness_seconds)
        for name, value in (("budget", self.budget), ("time_budget_seconds", self.time_budget_seconds),
                            ("default_freshness_seconds", self.default_freshness_seconds)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        self.deadline = self.started_at + timedelta(seconds=self.time_budget_seconds)
        self._plans = {plan.measurement_id: plan for plan in plans}
        if len(self._plans) != len(plans):
            raise ValueError("measurement identifiers must be unique")
        self._requested: set[str] = set()
        self._paid_groups: set[str] = set()
        self._pending: list[tuple[datetime, int, MeasurementPlan, datetime]] = []
        self._sequence = 0
        self._observations: dict[str, float] = {}
        self._events: list[dict[str, Any]] = []
        self.spent_budget = 0.0

    @property
    def observations(self) -> dict[str, float]:
        return dict(self._observations)

    @property
    def remaining_budget(self) -> float:
        return max(0.0, self.budget - self.spent_budget)

    @property
    def remaining_time_seconds(self) -> float:
        return max(0.0, (self.deadline - self.current_time).total_seconds())

    @property
    def events(self) -> list[dict[str, Any]]:
        return [dict(event) for event in self._events]

    @property
    def pending_measurements(self) -> tuple[str, ...]:
        return tuple(item[2].measurement_id for item in sorted(self._pending))

    @property
    def next_arrival_time(self) -> datetime | None:
        """Scheduled arrival for advancing a separate simulation clock."""
        return min((item[0] for item in self._pending), default=None)

    def advance_due(self, now: datetime) -> list[dict[str, Any]]:
        """Deliver only measurements due by an externally maintained clock."""
        target = min(_aware(now, "now"), self.deadline)
        if target < self.current_time:
            raise ValueError("external time cannot move backwards")
        self.current_time = target
        arrivals = []
        while self._pending and self._pending[0][0] <= target:
            arrivals.append(self.advance_next())
        if target == self.deadline and self._pending and self._pending[0][0] > target:
            arrivals.append(self.advance_next())
        return arrivals

    def _event(self, event_type: str, **fields: Any) -> dict[str, Any]:
        event = {"schema_version": "telco-ai.event.v1", "event_type": event_type,
                 "event_time": self.current_time.isoformat(), **fields}
        self._events.append(event)
        return dict(event)

    def request(self, measurement_id: str) -> dict[str, Any]:
        if measurement_id not in self._plans:
            raise ValueError("unknown measurement")
        if measurement_id in self._requested:
            raise ValueError("measurement already requested")
        if self.current_time >= self.deadline:
            return self._event("MeasurementFailed", measurement_id=measurement_id, reason="time_budget_exceeded")
        plan = self._plans[measurement_id]
        self._requested.add(measurement_id)
        if not plan.available:
            return self._event("MeasurementFailed", measurement_id=measurement_id, source_entity=plan.source_entity,
                               request_time=self.current_time.isoformat(), reason="unavailable")
        if plan.source_timestamp > self.current_time:
            self._requested.remove(measurement_id)
            raise ValueError("cannot request telemetry whose source timestamp is in the future")
        group_charge = plan.group_cost if plan.group and plan.group not in self._paid_groups else 0.0
        charge = plan.cost + group_charge
        if self.spent_budget + charge > self.budget + 1e-12:
            self._requested.remove(measurement_id)
            raise ValueError("measurement exceeds remaining budget")
        self.spent_budget += charge
        if plan.group:
            self._paid_groups.add(plan.group)
        arrival = self.current_time + timedelta(seconds=plan.delay_seconds)
        event = self._event("MeasurementRequested", measurement_id=measurement_id, source_entity=plan.source_entity,
                            source_timestamp=plan.source_timestamp.isoformat(), request_time=self.current_time.isoformat(),
                            expected_arrival_time=arrival.isoformat(), cost_charged=charge,
                            remaining_budget=self.remaining_budget)
        heapq.heappush(self._pending, (arrival, self._sequence, plan, self.current_time))
        self._sequence += 1
        return event

    def advance_next(self) -> dict[str, Any] | None:
        if not self._pending:
            return None
        arrival, _sequence, plan, request_time = heapq.heappop(self._pending)
        if arrival > self.deadline:
            self.current_time = self.deadline
            self._pending.clear()
            return self._event("DiagnosticTimeBudgetExceeded", measurement_id=plan.measurement_id,
                               source_entity=plan.source_entity, request_time=request_time.isoformat(),
                               expected_arrival_time=arrival.isoformat())
        self.current_time = max(self.current_time, arrival)
        if plan.will_fail:
            return self._event("MeasurementFailed", measurement_id=plan.measurement_id,
                               source_entity=plan.source_entity, source_timestamp=plan.source_timestamp.isoformat(),
                               request_time=request_time.isoformat(), reason="measurement_failure")
        age = (self.current_time - plan.source_timestamp).total_seconds()
        freshness_limit = self.default_freshness_seconds if plan.freshness_limit_seconds is None else plan.freshness_limit_seconds
        if age < 0 or age > freshness_limit:
            return self._event("EvidenceRejected", measurement_id=plan.measurement_id, source_entity=plan.source_entity,
                               source_timestamp=plan.source_timestamp.isoformat(), arrival_time=self.current_time.isoformat(),
                               observation_age_seconds=age, reason="stale")
        self._observations[plan.measurement_id] = float(plan.value)
        return self._event("MeasurementArrived", measurement_id=plan.measurement_id, source_entity=plan.source_entity,
                           source_timestamp=plan.source_timestamp.isoformat(), request_time=request_time.isoformat(),
                           arrival_time=self.current_time.isoformat(), observation_age_seconds=age, units=plan.units,
                           value=float(plan.value), remaining_budget=self.remaining_budget)
