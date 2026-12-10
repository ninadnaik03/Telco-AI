from datetime import datetime, timedelta, timezone

import pytest

from src.acquisition.sequential import MeasurementPlan, SequentialMeasurementEnvironment


NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _plan(name, value=1.0, delay=60, age=300, source_timestamp=NOW, **kwargs):
    return MeasurementPlan(measurement_id=name, value=value, units="unit", source_entity="cell-a",
                           source_timestamp=source_timestamp, cost=1.0, delay_seconds=delay,
                           freshness_limit_seconds=age, **kwargs)


def test_measurement_value_is_hidden_until_successful_arrival():
    env = SequentialMeasurementEnvironment([_plan("sinr", value=17)], budget=3, time_budget_seconds=300, started_at=NOW)
    request_event = env.request("sinr")

    assert request_event["event_type"] == "MeasurementRequested"
    assert "value" not in request_event
    assert env.observations == {}
    arrival = env.advance_next()
    assert arrival["event_type"] == "MeasurementArrived"
    assert arrival["value"] == 17
    assert env.observations == {"sinr": 17}


def test_due_measurements_can_be_advanced_against_external_simulation_clock():
    plan = _plan("radio", value=7.0, delay=2)
    env = SequentialMeasurementEnvironment([plan], budget=3, time_budget_seconds=10, started_at=NOW)
    env.request("radio")
    assert env.next_arrival_time == NOW + timedelta(seconds=2)
    assert env.advance_due(NOW + timedelta(seconds=1)) == []
    arrivals = env.advance_due(NOW + timedelta(seconds=2))
    assert len(arrivals) == 1
    assert arrivals[0]["event_type"] == "MeasurementArrived"
    assert arrivals[0]["value"] == 7.0
    assert env.next_arrival_time is None


def test_stale_and_failed_measurements_never_enter_observations():
    stale = _plan("old", source_timestamp=NOW - timedelta(minutes=10), delay=5, age=60)
    failed = _plan("failed", value=99, will_fail=True)
    env = SequentialMeasurementEnvironment([stale, failed], budget=4, time_budget_seconds=900, started_at=NOW)

    env.request("old")
    stale_event = env.advance_next()
    env.request("failed")
    failed_event = env.advance_next()

    assert stale_event["event_type"] == "EvidenceRejected"
    assert stale_event["reason"] == "stale"
    assert "value" not in stale_event
    assert failed_event["event_type"] == "MeasurementFailed"
    assert "value" not in failed_event
    assert env.observations == {}


def test_group_cost_is_charged_once_and_budget_is_enforced():
    plans = [_plan("a", group="radio", group_cost=0.5), _plan("b", group="radio", group_cost=0.5),
             _plan("c", group="compute")]
    env = SequentialMeasurementEnvironment(plans, budget=3, time_budget_seconds=300, started_at=NOW)

    env.request("a")
    env.advance_next()
    env.request("b")
    env.advance_next()

    assert env.spent_budget == pytest.approx(2.5)
    assert env.remaining_budget == pytest.approx(0.5)
    with pytest.raises(ValueError, match="exceeds remaining budget"):
        env.request("c")


def test_request_arriving_after_time_budget_does_not_reveal_value():
    env = SequentialMeasurementEnvironment([_plan("slow", delay=600)], budget=2,
                                           time_budget_seconds=300, started_at=NOW)
    env.request("slow")

    event = env.advance_next()

    assert event["event_type"] == "DiagnosticTimeBudgetExceeded"
    assert env.observations == {}


def test_external_clock_expires_pending_measurement_at_deadline():
    env = SequentialMeasurementEnvironment([_plan("slow", delay=12)], budget=2,
                                           time_budget_seconds=10, started_at=NOW)
    env.request("slow")
    events = env.advance_due(NOW + timedelta(seconds=11))
    assert [event["event_type"] for event in events] == ["DiagnosticTimeBudgetExceeded"]
    assert env.pending_measurements == ()
    assert env.advance_due(NOW + timedelta(seconds=12)) == []


def test_zero_freshness_limit_means_only_same_timestamp_measurements_are_fresh():
    plan = MeasurementPlan(measurement_id="instant-only", value=4, units="unit", source_entity="cell-a",
                           source_timestamp=NOW, cost=0, delay_seconds=1, freshness_limit_seconds=0)
    env = SequentialMeasurementEnvironment([plan], budget=1, time_budget_seconds=60, started_at=NOW)

    env.request("instant-only")
    event = env.advance_next()

    assert event["event_type"] == "EvidenceRejected"
    assert event["reason"] == "stale"
