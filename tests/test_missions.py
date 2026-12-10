import asyncio
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.live_sessions import LiveSimulationHub
from src.simulator.diagnostics import SimulatorDiagnosticModel


@pytest.fixture(scope="module")
def model():
    return SimulatorDiagnosticModel.fit(episodes_per_scenario=2, steps=1, seed=71)


def test_silent_cell_requires_real_evidence_and_measured_recovery(model):
    async def run():
        hub = LiveSimulationHub(model=model, auto_fault_after_ticks=100)
        created = await hub.create_session(seed=42, users=240, scenario="metropolitan")
        session = hub.session(created["session_id"])
        mission = session.accept_mission("silent-cell")
        assert mission["site_id"] == "MMR-V23"
        assert "congestion" not in str(mission)
        options = {item["id"]: item for item in mission["measurement_options"]}
        assert options["sinr_db"] == {"id": "sinr_db", "cost": .35, "delay_seconds": 2.0,
                                      "required": True}
        assert mission["diagnostic_time_remaining_seconds"] == 120
        assert mission["policy_recommendation"]["basis"] == "synthetic fit-only expected-utility policy"
        with pytest.raises(ValueError, match="guided mission"):
            session.apply_command({"command": "inject_fault", "fault": "coverage_degradation"})
        with pytest.raises(ValueError):
            session.mission.request("sinr_db")
        with pytest.raises(ValueError):
            session.mission.inspect("MMR-V01")
        session.mission.inspect(mission["site_id"])
        for name in mission["required_evidence"]:
            session.mission.request(name)
            for _ in range(4):
                session.advance_simulation_step()
        assert session.mission.status == "ready_to_diagnose"
        assert session.mission.environment.spent_budget > 0
        assert session.mission.model_result["probability_semantics"].startswith("uncalibrated")
        with pytest.raises(ValueError):
            session.mission.request("sinr_db")
        session.mission.diagnose("congestion")
        before_tick = session.engine.tick
        session.mission.intervene("reduce_demand")
        assert session.engine.traffic_multiplier == .25
        for _ in range(5):
            session.advance_simulation_step()
        assert session.engine.tick == before_tick + 5
        assert session.mission.status == "resolved"
        report = session.mission.report()
        assert report["simulated_ground_truth"] == "congestion"
        assert report["diagnosis_correct"] is True
        assert report["intervention"]["observed_improvement"] >= 20
        assert report["measurement_cost_units"] > 0
        assert any(event["event_type"] == "RecoveryObserved" for event in session.history)
        tick = session.engine.tick
        session.accept_mission("rush-hour")
        assert session.engine.tick == tick
        assert session.engine.traffic_multiplier == 1.0
    asyncio.run(run())


def test_wrong_intervention_can_fail_and_be_rolled_back(model):
    async def run():
        hub = LiveSimulationHub(model=model, auto_fault_after_ticks=100)
        created = await hub.create_session(seed=42, users=240, scenario="metropolitan")
        session = hub.session(created["session_id"])
        mission = session.accept_mission("silent-cell")
        session.mission.inspect(mission["site_id"])
        for name in mission["required_evidence"]:
            session.mission.request(name)
            for _ in range(4):
                session.advance_simulation_step()
        session.mission.diagnose("coverage_degradation")
        session.mission.intervene("boost_power")
        for _ in range(5):
            session.advance_simulation_step()
        assert session.mission.status == "intervention_failed"
        assert session.engine.power_offset_db == 12
        session.mission.rollback()
        assert session.engine.power_offset_db == 0
        session.mission.intervene("reduce_demand")
        for _ in range(5):
            session.advance_simulation_step()
        assert session.mission.status == "resolved"
        assert session.mission.report()["diagnosis_correct"] is False
        assert session.mission.report()["intervention_history"][0]["rolled_back_tick"] > 0
    asyncio.run(run())


def test_abstention_failure_replay_and_session_isolation(model):
    async def run():
        hub = LiveSimulationHub(model=model, auto_fault_after_ticks=100)
        first = await hub.create_session(seed=42, users=60, scenario="metropolitan")
        second = await hub.create_session(seed=42, users=60, scenario="metropolitan")
        session = hub.session(first["session_id"])
        mission = session.accept_mission("invisible-interference")
        assert hub.session(second["session_id"]).mission is None
        session.mission.inspect(mission["site_id"])
        for _ in range(121):
            session.advance_simulation_step()
        result = session.mission.request("sinr_db")
        assert result["status"] == "investigating"
        assert any(event["event_type"] == "MeasurementFailed" for event in session.history)
        session.mission.diagnose("insufficient_evidence")
        assert session.mission.status == "escalated"
        assert session.mission.report()["simulated_ground_truth"] == "increased_interference"
        assert session.mission.public()["dialogue"] == session.mission.public()["dialogue"]
    asyncio.run(run())


def test_measurement_failure_and_budget_are_enforced(model):
    async def run():
        hub = LiveSimulationHub(model=model, auto_fault_after_ticks=100)
        created = await hub.create_session(seed=42, users=60, scenario="metropolitan")
        session = hub.session(created["session_id"])
        mission = session.accept_mission("silent-cell")
        session.mission.inspect(mission["site_id"])
        environment = session.mission.environment
        environment._plans["sinr_db"] = replace(environment._plans["sinr_db"], will_fail=True)
        session.mission.request("sinr_db")
        for _ in range(3):
            session.advance_simulation_step()
        assert "sinr_db" not in environment.observations
        assert any(event["event_type"] == "MeasurementFailed" for event in session.history)
        for name in ("prb_utilization_pct", "connected_users", "received_power_dbm",
                     "interference_dbm", "throughput_mbps", "latency_ms"):
            session.mission.request(name)
            for _ in range(5):
                session.advance_simulation_step()
        with pytest.raises(ValueError, match="budget"):
            session.mission.request("bler_pct")
    asyncio.run(run())


def test_interference_mission_uses_numerical_suppression(model):
    async def run():
        hub = LiveSimulationHub(model=model, auto_fault_after_ticks=100)
        created = await hub.create_session(seed=42, users=240, scenario="metropolitan")
        session = hub.session(created["session_id"])
        mission = session.accept_mission("invisible-interference")
        session.mission.inspect(mission["site_id"])
        for name in mission["required_evidence"]:
            session.mission.request(name)
            for _ in range(4):
                session.advance_simulation_step()
        session.mission.diagnose("increased_interference")
        session.mission.intervene("suppress_interference")
        assert session.engine.interference_suppression_db == 12
        for _ in range(5):
            session.advance_simulation_step()
        assert session.mission.status == "resolved"
        assert session.mission.report()["intervention"]["observed_improvement"] >= 2
    asyncio.run(run())


def test_rush_hour_completes_with_observed_recovery(model):
    async def run():
        hub = LiveSimulationHub(model=model)
        created = await hub.create_session(seed=42, users=240, scenario="metropolitan")
        session = hub.session(created["session_id"])
        accepted = session.accept_mission("rush-hour")
        session.mission.inspect(accepted["site_id"])
        for name in accepted["required_evidence"]:
            session.mission.request(name)
            for _ in range(4):
                session.advance_simulation_step()
        session.mission.diagnose("congestion")
        session.mission.intervene("reduce_demand")
        for _ in range(5):
            session.advance_simulation_step()
        report = session.mission.report()
        assert report["status"] == "resolved"
        assert report["intervention"]["observed_improvement"] >= 20
    asyncio.run(run())


def test_pending_mission_reading_at_deadline_does_not_stop_scheduler(model):
    async def run():
        hub = LiveSimulationHub(model=model)
        created = await hub.create_session(seed=42, users=60, scenario="metropolitan")
        session = hub.session(created["session_id"])
        accepted = session.accept_mission("invisible-interference")
        session.mission.inspect(accepted["site_id"])
        for _ in range(119):
            await hub.advance_once()
        session.mission.request("received_power_dbm")
        for _ in range(4):
            await hub.advance_once()
        assert session.mission.status == "investigating"
        assert session.mission.environment.pending_measurements == ()
        assert any(event["event_type"] == "MeasurementFailed" and
                   event.get("reason") == "time_budget_exceeded" for event in session.history)
        previous_tick = session.engine.tick
        await hub.start()
        try:
            await asyncio.sleep(1.1)
            assert hub._runner is not None and not hub._runner.done()
            assert session.engine.tick > previous_tick
        finally:
            await hub.stop()
    asyncio.run(run())


def test_mission_events_replay_once_after_reconnection(model):
    async def run():
        hub = LiveSimulationHub(model=model, auto_fault_after_ticks=100)
        created = await hub.create_session(seed=42, users=60, scenario="metropolitan")
        session = hub.session(created["session_id"])
        cursor = session.history[-1]["sequence"]
        accepted = session.accept_mission("rush-hour")
        queue = await session.subscribe(cursor)
        first = await queue.get()
        second = await queue.get()
        assert [first["event_type"], second["event_type"]] == ["MissionAccepted", "CharacterDialogue"]
        assert first["sequence"] < second["sequence"]
        session.unsubscribe(queue)
        session.mission.inspect(accepted["site_id"])
        replay = await session.subscribe(second["sequence"])
        third = await replay.get()
        assert third["event_type"] == "SiteInspected"
        assert third["sequence"] > second["sequence"]
        session.unsubscribe(replay)
    asyncio.run(run())


def test_mission_api_validates_actions_and_hides_truth_until_report():
    with TestClient(create_app(training_episodes=90, training_steps=8)) as client:
        catalog = client.get("/v1/missions").json()["missions"]
        assert {item["id"] for item in catalog} == {"silent-cell", "rush-hour", "invisible-interference"}
        created = client.post("/v1/simulation/sessions", json={"scenario": "metropolitan", "users": 60}).json()
        base = f"/v1/simulation/sessions/{created['session_id']}"
        assert client.get(base + "/mission").json() is None
        accepted = client.post(base + "/missions/silent-cell/accept")
        assert accepted.status_code == 200
        assert "simulated_ground_truth" not in str(accepted.json())
        assert client.get(base + "/mission/report").status_code == 422
        assert client.post(base + "/mission/intervention", json={"intervention_id": "reduce_demand"}).status_code == 422
        assert client.post(base + "/mission/actions", json={"action": "inspect", "entity_id": "wrong"}).status_code == 422
        assert client.get(base + "/mission").json()["site_id"] == accepted.json()["site_id"]
