import asyncio
from fastapi.testclient import TestClient

from src.api.live_sessions import LiveSimulationHub
from src.api.session_store import JsonSessionStore
from src.simulator.diagnostics import SimulatorDiagnosticModel
from src.api.app import create_app


def _model():
    return SimulatorDiagnosticModel.fit(episodes_per_scenario=2, steps=1, seed=71)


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
