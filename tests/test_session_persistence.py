import asyncio
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import gzip
import json
import subprocess
import sys
from fastapi.testclient import TestClient

from src.api.live_sessions import LiveSimulationHub
from src.api.session_store import JsonSessionStore, model_fingerprint, restore_session
from src.simulator.diagnostics import SimulatorDiagnosticModel
from src.api.app import create_app


def _model():
    return SimulatorDiagnosticModel.fit(episodes_per_scenario=2, steps=1, seed=71)


def test_model_fingerprint_uses_class_values_across_object_copies():
    model = _model()
    assert model.diagnostic.classes_.dtype.hasobject
    assert model_fingerprint(model) == model_fingerprint(deepcopy(model))
    changed = deepcopy(model)
    changed.diagnostic.priors_[0] += 0.01
    assert model_fingerprint(model) != model_fingerprint(changed)


def test_checkpoint_restores_with_independently_fitted_model_in_new_process(tmp_path):
    async def create():
        hub = LiveSimulationHub(model=_model(), store=JsonSessionStore(tmp_path))
        created = await hub.create_session(seed=71, users=24, scenario="metropolitan")
        session = hub.session(created["session_id"])
        mission = session.accept_mission("invisible-interference")
        session.mission.inspect(mission["site_id"])
        await hub.advance_once()
        hub.save_sessions()
        return created["session_id"], session.engine.tick

    session_id, tick = asyncio.run(create())
    script = """import asyncio, sys
from src.api.session_store import JsonSessionStore
from src.api.live_sessions import LiveSimulationHub
from src.simulator.diagnostics import SimulatorDiagnosticModel
model = SimulatorDiagnosticModel.fit(episodes_per_scenario=2, steps=1, seed=71)
async def main():
    hub = LiveSimulationHub(model=model, store=JsonSessionStore(sys.argv[1]),
                            tick_interval_seconds=0.01)
    hub.load_sessions()
    session = hub.session(sys.argv[2])
    assert session.mission.status == 'investigating'
    assert session.engine.tick == int(sys.argv[3])
    while session.engine.tick < session.mission.started_tick + 118:
        await hub.advance_once()
    session.mission.request('received_power_dbm')
    for _ in range(5):
        await hub.advance_once()
    assert any(event['event_type'] == 'MeasurementFailed' and
               event.get('reason') == 'time_budget_exceeded' for event in session.history)
    previous_tick = session.engine.tick
    await hub.start()
    try:
        await asyncio.sleep(0.05)
        assert hub._runner is not None and not hub._runner.done()
        assert session.engine.tick > previous_tick
    finally:
        await hub.stop()
    print(session.session_id, session.engine.tick)
asyncio.run(main())
"""
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path), session_id, str(tick)],
                            capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stderr
    returned_id, returned_tick = result.stdout.strip().split()
    assert returned_id == session_id
    assert int(returned_tick) > tick


def test_metropolitan_mission_and_pending_reading_survive_restart(tmp_path):
    async def run():
        model = _model()
        store = JsonSessionStore(tmp_path)
        first = LiveSimulationHub(model=model, store=store)
        created = await first.create_session(seed=19, users=24, scenario="metropolitan")
        session = first.session(created["session_id"])
        mission = session.accept_mission("silent-cell")
        session.mission.inspect(mission["site_id"])
        session.mission.request("sinr_db")
        await first.advance_once()
        first.save_sessions()

        second = LiveSimulationHub(model=model, store=store)
        second.load_sessions()
        restored = second.session(session.session_id)
        assert restored.engine.tick == session.engine.tick
        assert restored.mission.status == "awaiting_measurement"
        assert restored.mission.environment.pending_measurements == ("sinr_db",)
        assert restored._seq == session._seq
        assert restored._public_snapshot() == session._public_snapshot()
        await first.advance_once()
        await second.advance_once()
        assert restored._public_snapshot() == session._public_snapshot()
        assert restored.mission.environment.observations == session.mission.environment.observations

    asyncio.run(run())


def test_corrupt_store_does_not_load_partial_session(tmp_path):
    store = JsonSessionStore(tmp_path)
    (tmp_path / "broken.json.gz").write_text("{not json", encoding="utf-8")
    assert store.load_all() == []


def test_api_restores_a_session_from_configured_store(tmp_path, monkeypatch):
    monkeypatch.setenv("TELCO_SESSION_STORE_DIR", str(tmp_path))
    with TestClient(create_app(training_episodes=90, training_steps=8)) as first:
        created = first.post("/v1/simulation/sessions", json={"scenario": "metropolitan", "users": 24}).json()
        session_id = created["session_id"]
        accepted = first.post(f"/v1/simulation/sessions/{session_id}/missions/rush-hour/accept")
        assert accepted.status_code == 200
    with TestClient(create_app(training_episodes=90, training_steps=8)) as second:
        restored = second.get(f"/v1/simulation/sessions/{session_id}")
        assert restored.status_code == 200
        assert restored.json()["mission"]["definition"]["id"] == "rush-hour"


def test_model_mismatch_and_expired_checkpoint_are_not_restored(tmp_path):
    async def run():
        first = LiveSimulationHub(model=_model(), store=JsonSessionStore(tmp_path),
                                  session_ttl_seconds=60)
        created = await first.create_session(seed=2, users=9)
        session_id = created["session_id"]
        saved = first.store.load_all()[0]
        previous_topology = dict(saved, version=3)
        try:
            restore_session(previous_topology, first.model)
        except ValueError as error:
            assert "version" in str(error)
        else:
            raise AssertionError("checkpoint with old metropolitan topology was accepted")
        changed_model = SimulatorDiagnosticModel.fit(episodes_per_scenario=2, steps=1, seed=72)
        try:
            restore_session(saved, changed_model)
        except ValueError as error:
            assert "model" in str(error)
        else:
            raise AssertionError("mismatched diagnostic model was accepted")
        saved["last_access_utc"] = (datetime.now(timezone.utc) - timedelta(seconds=120)).isoformat()
        path = tmp_path / f"{session_id}.json.gz"
        path.write_bytes(gzip.compress(json.dumps(saved).encode("utf-8")))
        restarted = LiveSimulationHub(model=first.model, store=first.store,
                                      session_ttl_seconds=60)
        restarted.load_sessions()
        assert session_id not in restarted._sessions
        assert not path.exists()
    asyncio.run(run())


def test_command_idempotency_survives_restart(tmp_path):
    async def run():
        model = _model()
        store = JsonSessionStore(tmp_path)
        first = LiveSimulationHub(model=model, store=store)
        created = await first.create_session(seed=3, users=9)
        session_id = created["session_id"]
        command = {"command": "inject_fault", "fault": "congestion", "command_id": "attempt-1"}
        result = await first.apply_command(session_id, command)
        restarted = LiveSimulationHub(model=model, store=store)
        restarted.load_sessions()
        before = restarted.session(session_id)._seq
        assert await restarted.apply_command(session_id, command) == result
        assert restarted.session(session_id)._seq == before
    asyncio.run(run())


def test_periodic_tick_checkpoint_bounds_abrupt_recovery_and_commands_save_immediately(tmp_path):
    async def run():
        model = _model()
        store = JsonSessionStore(tmp_path)
        first = LiveSimulationHub(model=model, store=store, checkpoint_interval_ticks=5)
        created = await first.create_session(seed=4, users=9, scenario="metropolitan")
        session_id = created["session_id"]
        for _ in range(4):
            await first.advance_once()
        abrupt = LiveSimulationHub(model=model, store=store)
        abrupt.load_sessions()
        assert abrupt.session(session_id).engine.tick == 0
        queue = await abrupt.subscribe(session_id, after_sequence=first.session(session_id)._seq)
        recovered = await queue.get()
        assert recovered["event_type"] == "Snapshot" and recovered["resync"]
        abrupt.session(session_id).unsubscribe(queue)
        await first.advance_once()
        periodic = LiveSimulationHub(model=model, store=store)
        periodic.load_sessions()
        assert periodic.session(session_id).engine.tick == 5
        await first.advance_once()
        await first.apply_command(session_id, {"command": "pause", "command_id": "pause-1"})
        critical = LiveSimulationHub(model=model, store=store)
        critical.load_sessions()
        assert critical.session(session_id).engine.tick == 6
        assert critical.session(session_id).paused
    asyncio.run(run())
