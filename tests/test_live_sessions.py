import asyncio
import time

from src.api.live_sessions import LiveSimulationHub
from src.simulator.diagnostics import SimulatorDiagnosticModel


def _model():
    return SimulatorDiagnosticModel.fit(episodes_per_scenario=2, steps=1, seed=71)


def test_sessions_are_isolated_and_public_state_has_no_fault_truth_or_hidden_sensors():
    async def run():
        hub = LiveSimulationHub(model=_model(), max_sessions=2, auto_fault_after_ticks=100)
        first = await hub.create_session(seed=5, users=12)
        second = await hub.create_session(seed=6, users=12)
        assert first["session_id"] != second["session_id"]
        assert first["snapshot"]["users"] != second["snapshot"]["users"]
        serialized = str(first).lower()
        assert "fault_names" not in serialized and "ground_truth" not in serialized
        assert "diagnostic_measurement_values" not in serialized
        await hub.apply_command(first["session_id"], {"command": "inject_fault", "fault": "congestion", "site_index": 0})
        assert hub.session(second["session_id"]).engine._fault_names == frozenset()
    asyncio.run(run())


def test_stream_sequences_and_overflow_recovery_use_snapshot_resynchronization():
    async def run():
        hub = LiveSimulationHub(model=_model(), queue_size=3, auto_fault_after_ticks=100)
        created = await hub.create_session(seed=8, users=9)
        session_id = created["session_id"]
        queue = await hub.subscribe(session_id)
        initial = await queue.get()
        assert initial["event_type"] == "Snapshot"
        for _ in range(6):
            hub.session(session_id).emit("TestEvent", {"ok": True})
        resync = await queue.get()
        assert resync["event_type"] == "Snapshot"
        assert resync["resync"] is True
        assert resync["sequence"] > initial["sequence"]
        history = hub.session(session_id).history
        assert all(a["sequence"] < b["sequence"] for a, b in zip(history, list(history)[1:]))
    asyncio.run(run())


def test_automatic_investigation_starts_from_observed_trigger_without_emitting_fault_labels():
    async def run():
        model = _model()
        hub = LiveSimulationHub(model=model, auto_fault_after_ticks=1, max_sessions=2)
        created = await hub.create_session(seed=42, users=48)
        session_id = created["session_id"]
        for _ in range(6):
            await hub.advance_once()
        events = hub.session(session_id).history
        serialized = str(list(events)).lower()
        assert any(event["event_type"] == "AnomalyDetected" for event in events)
        assert any(event["event_type"] == "MeasurementRequested" for event in events)
        assert "fault_names" not in serialized and "ground_truth" not in serialized
        assert hub.session(session_id).incident is not None
        for _ in range(20):
            await hub.advance_once()
        assert sum(event["event_type"] == "AnomalyDetected" for event in hub.session(session_id).history) == 1
    asyncio.run(run())


def test_metropolitan_session_waits_for_a_selected_mission_or_manual_fault():
    async def run():
        hub = LiveSimulationHub(model=_model(), auto_fault_after_ticks=1)
        created = await hub.create_session(seed=42, users=24, scenario="metropolitan")
        for _ in range(10):
            await hub.advance_once()
        session = hub.session(created["session_id"])
        assert session.mission is None
        assert session.engine._fault_names == frozenset()
        assert not any(event["event_type"] == "FaultInjected" for event in session.history)
    asyncio.run(run())


def test_scheduler_advances_without_a_websocket_subscriber():
    async def run():
        hub = LiveSimulationHub(model=_model(), tick_interval_seconds=0.01,
                                session_ttl_seconds=100, auto_fault_after_ticks=None)
        created = await hub.create_session(seed=3, users=9)
        session = hub.session(created["session_id"])
        session.last_access = time.monotonic() - 11
        await hub.start()
        try:
            await asyncio.sleep(0.05)
            assert session.engine.tick >= 2
        finally:
            await hub.stop()
    asyncio.run(run())


def test_command_id_prevents_duplicate_application():
    async def run():
        hub = LiveSimulationHub(model=_model())
        created = await hub.create_session(seed=4, users=9)
        session = hub.session(created["session_id"])
        command = {"command": "inject_fault", "fault": "congestion", "command_id": "click-1"}
        first = await hub.apply_command(session.session_id, command)
        sequence = session._seq
        assert await hub.apply_command(session.session_id, command) == first
        assert session._seq == sequence
        assert sum(event["event_type"] == "FaultInjected" for event in session.history) == 1
    asyncio.run(run())


def test_connected_websocket_keeps_session_alive_until_disconnect():
    async def run():
        hub = LiveSimulationHub(model=_model(), session_ttl_seconds=1)
        created = await hub.create_session(seed=7, users=9)
        session = hub.session(created["session_id"])
        queue = await session.subscribe()
        session.last_access = time.monotonic() - 2
        await hub.advance_once()
        assert session.session_id in hub._sessions
        session.unsubscribe(queue)
        session.last_access = time.monotonic() - 2
        await hub.advance_once()
        assert session.session_id not in hub._sessions
    asyncio.run(run())


def test_pause_speed_and_reset_commands_control_server_owned_clock():
    async def run():
        hub = LiveSimulationHub(model=_model(), auto_fault_after_ticks=100)
        created = await hub.create_session(seed=13, users=9)
        session_id = created["session_id"]
        await hub.apply_command(session_id, {"command": "pause"})
        before = hub.session(session_id).engine.tick
        await hub.advance_once()
        assert hub.session(session_id).engine.tick == before
        await hub.apply_command(session_id, {"command": "set_speed", "speed": 2.0})
        await hub.apply_command(session_id, {"command": "resume"})
        await hub.advance_once()
        assert hub.session(session_id).engine.tick == before + 2
        reset = await hub.apply_command(session_id, {"command": "reset", "seed": 13})
        assert reset["event_type"] == "SessionReset"
        assert hub.session(session_id).engine.tick == 0
        assert hub.session(session_id).snapshot()["users"] == created["snapshot"]["users"]
    asyncio.run(run())


def test_network_parameter_command_updates_existing_session():
    async def run():
        hub = LiveSimulationHub(model=_model(), auto_fault_after_ticks=100)
        created = await hub.create_session(seed=31, users=12)
        session_id = created["session_id"]
        event = await hub.apply_command(session_id, {"command": "set_parameter", "name": "traffic_multiplier", "value": 2.0})
        assert event["event_type"] == "NetworkParameterChanged"
        assert hub.session(session_id).engine.traffic_multiplier == 2.0
        assert hub.session(session_id).engine.tick == 0
        assert hub.session(session_id).snapshot()["summary"]["mean_prb_utilization_pct"] > created["snapshot"]["summary"]["mean_prb_utilization_pct"]
    asyncio.run(run())


def test_background_scheduler_skips_idle_sessions_and_resumes_subscribers():
    async def run():
        hub = LiveSimulationHub(model=_model(), auto_fault_after_ticks=100)
        created = await hub.create_session(seed=31, users=12)
        session = hub.session(created["session_id"])
        session.last_access = time.monotonic() - 11
        await hub.advance_once(active_only=True)
        assert session.engine.tick == 0
        queue = await hub.subscribe(created["session_id"])
        await hub.advance_once(active_only=True)
        assert session.engine.tick == 1
        session.unsubscribe(queue)
    asyncio.run(run())
