from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
import pytest
from collections import deque
import time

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


def test_browser_origins_are_restricted_for_stream_and_cors(monkeypatch):
    monkeypatch.setenv("TELCO_ALLOWED_ORIGINS", "https://ninadnaik.dev")
    with TestClient(create_app(training_episodes=90, training_steps=8)) as client:
        session = client.post("/v1/simulation/sessions", json={"users": 9}).json()
        with client.websocket_connect(session["stream_url"], headers={"origin": "https://ninadnaik.dev"}) as socket:
            assert socket.receive_json()["event_type"] == "Snapshot"
        with pytest.raises(WebSocketDisconnect) as rejected:
            with client.websocket_connect(session["stream_url"], headers={"origin": "https://untrusted.example"}):
                pass
        assert rejected.value.code == 4403
        response = client.options("/v1/health", headers={"origin": "https://untrusted.example",
                                                       "access-control-request-method": "GET"})
        assert "access-control-allow-origin" not in response.headers


def test_static_live_lab_pages_are_served():
    with TestClient(create_app(training_episodes=90, training_steps=8)) as client:
        assert client.get("/v1/ready").json() == {"status": "ready"}
        assert "When a mobile network slows down" in client.get("/").text
        assert "VIRTUAL RAN" in client.get("/lab.html").text
        assert client.get("/assets/network-path.svg").status_code == 200
        manifest = client.get("/assets/metro/manifest.json")
        assert manifest.json()["source"] == "Overture Maps Foundation"
        assert manifest.headers["content-encoding"] == "gzip"
        assert "Experiment inventory" in client.get("/research.html").text


def test_metropolitan_tile_api_and_scenario_validation():
    with TestClient(create_app(training_episodes=90, training_steps=8)) as client:
        created = client.post("/v1/simulation/sessions", json={"scenario": "metropolitan", "seed": 42, "users": 24})
        assert created.status_code == 201
        body = created.json()
        assert len(body["snapshot"]["base_stations"]) == 31
        assert "metropolitan network" in body["snapshot"]["model_disclosure"]
        session_id = body["session_id"]
        tile = client.get(f"/v1/simulation/sessions/{session_id}/heatmap/sinr_db/tile/4/4?resolution=32")
        assert tile.status_code == 200
        assert tile.json()["tile_x"] == 4
        assert len(tile.json()["display_alpha"]) == 32 * 32
        for site in body["snapshot"]["base_stations"]:
            if site.get("district") not in {"Neral", "Matheran"}:
                continue
            longitude, latitude = site["longitude"], site["latitude"]
            viewport = client.get(f"/v1/simulation/sessions/{session_id}/heatmap/sinr_db", params={
                "resolution": 64, "west": longitude - .025, "east": longitude + .025,
                "south": latitude - .025, "north": latitude + .025})
            assert viewport.status_code == 200
            assert max(viewport.json()["display_alpha"]) > 0
        assert client.get(f"/v1/simulation/sessions/{session_id}/heatmap/sinr_db",
                          params={"west": 73.0}).status_code == 422
        assert client.get(f"/v1/simulation/sessions/{session_id}/heatmap/sinr_db/tile/10/4").status_code == 422
        assert client.get(f"/v1/simulation/sessions/{session_id}/heatmap/sinr_db/tile/4/4?resolution=128").status_code == 422
        client.app.state.live_hub.session(session_id)._rf_requests = deque([time.monotonic()] * 60)
        assert client.get(f"/v1/simulation/sessions/{session_id}/heatmap/sinr_db/tile/4/4?resolution=32").status_code == 429
        assert client.post("/v1/simulation/sessions", json={"scenario": "unknown"}).status_code == 422


def test_research_artifact_route_is_allowlisted_and_reads_repository_outputs():
    with TestClient(create_app(training_episodes=90, training_steps=8)) as client:
        temporal = client.get("/v1/experiment-artifacts/temporal-seed42")
        assert temporal.status_code == 200
        assert temporal.json()["known_faults"]["test_episodes"] > 0
        assert client.get("/v1/experiment-artifacts/..%2F..%2FREADME.md").status_code == 404


def test_rf_render_does_not_block_the_simulation_scheduler(monkeypatch):
    from src.simulator.metropolitan import MetropolitanNetworkSimulator

    original = MetropolitanNetworkSimulator.heatmap

    def slow_heatmap(self, *args, **kwargs):
        time.sleep(0.25)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(MetropolitanNetworkSimulator, "heatmap", slow_heatmap)
    app = create_app(training_episodes=90, training_steps=8)
    app.state.live_hub.tick_interval_seconds = 0.01
    with TestClient(app) as client:
        session_id = client.post("/v1/simulation/sessions", json={"scenario": "metropolitan", "users": 24}).json()["session_id"]
        before = app.state.live_hub.session(session_id).engine.tick
        response = client.get(f"/v1/simulation/sessions/{session_id}/heatmap/sinr_db/tile/4/4?resolution=32")
        assert response.status_code == 200
        assert app.state.live_hub.session(session_id).engine.tick >= before + 2
