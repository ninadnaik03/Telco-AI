from fastapi.testclient import TestClient

from src.api.app import create_app
from src.synthetic.temporal_faults import FEATURES


def _payload():
    return {"hidden_measurements": {name: float(index + 1) for index, name in enumerate(FEATURES)},
            "initial_measurements": ["sinr_db"], "measurement_budget": 20.0,
            "time_budget_seconds": 1800.0, "max_freshness_seconds": 900.0}


def test_diagnostic_api_never_returns_unacquired_values_or_ground_truth():
    client = TestClient(create_app(training_episodes=180, training_steps=8))

    response = client.post("/v1/diagnostic-sessions", json=_payload())

    assert response.status_code == 201
    session = response.json()
    assert set(session["evidence"]) == {"sinr_db"}
    assert "scenario_id" not in session and "fault_label" not in session
    hidden_latency = _payload()["hidden_measurements"]["latency_ms"]
    assert hidden_latency not in session["evidence"].values()
    measurement = next(name for name in session["available_measurements"] if name != "sinr_db")
    requested = client.post(f"/v1/diagnostic-sessions/{session['session_id']}/measurements/{measurement}/request")
    assert requested.status_code == 202
    assert "value" not in requested.json()
    state = client.get(f"/v1/diagnostic-sessions/{session['session_id']}").json()
    assert measurement not in state["evidence"]
    arrival = client.post(f"/v1/diagnostic-sessions/{session['session_id']}/advance").json()
    assert arrival["event"]["event_type"] == "MeasurementArrived"
    assert measurement in arrival["state"]["evidence"]
    assert "ground_truth" not in arrival["state"]


def test_api_forecast_endpoint_returns_saved_experiment_result(tmp_path):
    path = tmp_path / "forecast.json"
    path.write_text('{"technologies":{"LTE":{"forecast":{"horizons":{"15min":{"models":{"persistence":{"mae_observation_weighted":3.2}}}}}}}}')
    client = TestClient(create_app(forecast_results_path=path, training_episodes=90, training_steps=8))

    response = client.get("/v1/forecasts/LTE/15min")

    assert response.status_code == 200
    assert response.json()["models"]["persistence"]["mae_observation_weighted"] == 3.2


def test_api_rejects_incomplete_hidden_measurement_fixture():
    client = TestClient(create_app(training_episodes=90, training_steps=8))
    payload = _payload()
    payload["hidden_measurements"].pop(FEATURES[0])

    response = client.post("/v1/diagnostic-sessions", json=payload)

    assert response.status_code == 422
