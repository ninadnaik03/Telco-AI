from fastapi.testclient import TestClient

from src.api.app import create_app


def test_live_simulation_api_rest_and_websocket_contract():
    app = create_app(training_episodes=90, training_steps=8)
    with TestClient(app) as client:
        created = client.post("/v1/simulation/sessions", json={"seed": 42, "users": 12})
        assert created.status_code == 201
        session = created.json()
        session_id = session["session_id"]
        assert "ground_truth" not in str(session).lower()
        assert len(session["snapshot"]["users"]) == 12
        heatmap = client.get(f"/v1/simulation/sessions/{session_id}/heatmap/sinr_db")
        assert heatmap.status_code == 200
        assert heatmap.json()["unit"] == "dB"
        assert len(heatmap.json()["values"]) == heatmap.json()["rows"] * heatmap.json()["columns"]
        with client.websocket_connect(session["stream_url"]) as websocket:
            initial = websocket.receive_json()
            assert initial["event_type"] == "Snapshot"
            assert initial["schema_version"] == "telco-ai.event.v1"
            websocket.send_json({"command": "pause"})
        assert client.get(f"/v1/simulation/sessions/{session_id}").status_code == 200
        assert client.post("/v1/simulation/sessions/no-such-session/commands", json={"command": "pause"}).status_code == 404


def test_static_live_lab_pages_are_served():
    with TestClient(create_app(training_episodes=90, training_steps=8)) as client:
        assert "Network intelligence" in client.get("/").text
        assert "Experiment inventory" in client.get("/research.html").text


def test_research_artifact_route_is_allowlisted_and_reads_repository_outputs():
    with TestClient(create_app(training_episodes=90, training_steps=8)) as client:
        temporal = client.get("/v1/experiment-artifacts/temporal-seed42")
        assert temporal.status_code == 200
        assert temporal.json()["known_faults"]["test_episodes"] > 0
        assert client.get("/v1/experiment-artifacts/..%2F..%2FREADME.md").status_code == 404
