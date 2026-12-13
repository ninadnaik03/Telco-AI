"""Typed FastAPI service for real forecast artifacts and hidden-evidence sessions."""
from __future__ import annotations

from dataclasses import replace
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import asyncio
import os
import time
from collections import deque
from copy import deepcopy
from pathlib import Path
import uuid
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, status
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.gzip import GZipMiddleware
from pydantic import BaseModel, ConfigDict, Field

from src.acquisition.sequential import MeasurementPlan, SequentialMeasurementEnvironment
from src.diagnosis.model import GaussianDiagnosticModel
from src.synthetic.temporal_faults import FEATURES, generate_episodes, split_episode_ids
from src.api.live_sessions import LiveSimulationHub


UNITS = {"traffic_demand": "normalized synthetic index", "sinr_db": "dB", "cqi_index": "index",
         "bler_pct": "%", "prb_utilization_pct": "%", "throughput_mbps": "Mbps", "latency_ms": "ms",
         "queue_occupancy": "normalized synthetic index", "retransmission_rate_pct": "%",
         "radio_capacity": "normalized synthetic capacity", "transport_capacity": "normalized synthetic capacity",
         "compute_availability": "normalized synthetic availability", "mobility_index": "normalized synthetic index"}
DEFAULT_COSTS = {name: 1.0 for name in FEATURES}
DEFAULT_DELAYS = {name: 60.0 + index * 30 for index, name in enumerate(FEATURES)}
FEATURE_GROUPS = {name: ("radio" if name in {"sinr_db", "cqi_index", "bler_pct", "prb_utilization_pct", "radio_capacity"}
                         else "transport" if name in {"throughput_mbps", "latency_ms", "queue_occupancy", "transport_capacity"}
                         else "compute" if name == "compute_availability" else "context") for name in FEATURES}


class CreateDiagnosticSession(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hidden_measurements: dict[str, float]
    initial_measurements: list[str] = Field(default_factory=list)
    measurement_costs: dict[str, float] = Field(default_factory=dict)
    delays_seconds: dict[str, float] = Field(default_factory=dict)
    unavailable_measurements: list[str] = Field(default_factory=list)
    failed_measurements: list[str] = Field(default_factory=list)
    measurement_budget: float = 8.0
    time_budget_seconds: float = 900.0
    max_freshness_seconds: float = 600.0


class DiagnosticSessionResponse(BaseModel):
    session_id: str
    status: str
    decision: str | None
    evidence: dict[str, float]
    current_hypotheses: dict[str, float]
    confidence: float
    recommended_action: str
    available_measurements: list[str]
    pending_measurements: list[str]
    spent_budget: float
    remaining_budget: float
    elapsed_seconds: float
    remaining_time_seconds: float


class DiagnosticEvent(BaseModel):
    model_config = ConfigDict(extra="allow")
    schema_version: str
    event_type: str
    event_time: str


class MissionActionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["inspect", "request", "rollback", "abandon", "restart"]
    entity_id: str | None = None
    measurement_id: str | None = None


class MissionDiagnosisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hypothesis: str


class MissionInterventionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intervention_id: str


def _fit_demo_model(episodes: int, steps: int, seed: int) -> GaussianDiagnosticModel:
    data = generate_episodes(n_episodes=episodes, steps=steps, seed=seed)
    split = split_episode_ids(data, seed=seed)
    rows = data.loc[data["episode_id"].astype(str).isin(split["train"]) & ~data["unknown_fault"]]
    return GaussianDiagnosticModel().fit(rows[list(FEATURES)].to_numpy(dtype=float),
                                         rows["scenario_id"].to_numpy(), FEATURES)


def create_app(*, repository_root: str | Path | None = None, forecast_results_path: str | Path | None = None,
               training_episodes: int = 240, training_steps: int = 24, seed: int = 42) -> FastAPI:
    root = Path(repository_root) if repository_root else Path(__file__).resolve().parents[2]
    registry_path = root / "docs" / "dataset-registry.json"
    forecast_path = Path(forecast_results_path) if forecast_results_path else root / "experiments" / "external" / "live_pm_multi_horizon.json"
    spotlight_path = root / "experiments" / "external" / "spotlight_sample_validation.json"
    model = _fit_demo_model(training_episodes, training_steps, seed)
    sessions: dict[str, dict[str, Any]] = {}
    store_directory = os.environ.get("TELCO_SESSION_STORE_DIR")
    if store_directory:
        from src.api.session_store import JsonSessionStore
        live_hub = LiveSimulationHub(store=JsonSessionStore(store_directory),
                                     checkpoint_interval_ticks=int(os.environ.get(
                                         "TELCO_CHECKPOINT_INTERVAL_TICKS", "5")))
    else:
        live_hub = LiveSimulationHub()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        from src.simulator.diagnostics import cached_simulator_diagnostic_model
        live_hub.model = await asyncio.to_thread(cached_simulator_diagnostic_model, 42)
        live_hub.load_sessions()
        await live_hub.start()
        app.state.ready = True
        try:
            yield
        finally:
            app.state.ready = False
            await live_hub.stop()

    app = FastAPI(title="Telco-AI Nexus Research API", version="1.0.0",
                  lifespan=lifespan,
                  description="Research-only forecasts and hidden-evidence diagnostic session replay.")
    allowed_origins = {item.strip().rstrip("/") for item in os.environ.get(
        "TELCO_ALLOWED_ORIGINS",
        "http://127.0.0.1:8000,http://localhost:8000"
    ).split(",") if item.strip()}
    app.add_middleware(CORSMiddleware, allow_origins=sorted(allowed_origins),
                       allow_methods=["GET", "POST"], allow_headers=["content-type"])
    app.add_middleware(GZipMiddleware, minimum_size=1000, compresslevel=4)
    app.state.live_hub = live_hub
    app.state.ready = False

    def session_state(session_id: str) -> dict[str, Any]:
        if session_id not in sessions:
            raise HTTPException(status_code=404, detail="diagnostic session not found")
        session = sessions[session_id]
        env: SequentialMeasurementEnvironment = session["environment"]
        probabilities = model.predict_proba_mapping(env.observations)
        label, confidence = max(probabilities.items(), key=lambda item: item[1])
        recommended = "accept" if confidence >= 0.75 else "continue_or_abstain"
        requested = {event.get("measurement_id") for event in env.events if event["event_type"] == "MeasurementRequested"}
        requested.update(event.get("measurement_id") for event in env.events if event["event_type"] == "MeasurementFailed")
        available = [name for name in FEATURES if name not in requested and name not in session["unavailable"]]
        elapsed = (env.current_time - env.started_at).total_seconds()
        return {"session_id": session_id, "status": "completed" if session["decision"] else "active",
                "decision": session["decision"], "evidence": env.observations, "current_hypotheses": probabilities,
                "confidence": float(confidence), "recommended_action": recommended,
                "available_measurements": available, "pending_measurements": list(env.pending_measurements),
                "spent_budget": env.spent_budget, "remaining_budget": env.remaining_budget,
                "elapsed_seconds": elapsed, "remaining_time_seconds": env.remaining_time_seconds,
                "_top_hypothesis": label}

    @app.get("/v1/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "api_version": "1.0.0", "model": "synthetic Gaussian diagnostic baseline"}

    @app.get("/v1/ready")
    def ready() -> dict[str, str]:
        if (not app.state.ready or live_hub._runner is None or live_hub._runner.done() or
                (live_hub.store is not None and not os.access(live_hub.store.directory, os.W_OK))):
            raise HTTPException(status_code=503, detail="simulation runtime is not ready")
        return {"status": "ready"}

    @app.get("/v1/simulation/scenarios")
    def simulation_scenarios() -> dict[str, Any]:
        from src.api.live_sessions import SCENARIO_REGISTRY
        return {"scenarios": SCENARIO_REGISTRY, "disclosure": "hypothetical virtual infrastructure; not carrier sites"}

    def check_rf_budget(session: Any) -> None:
        now = time.monotonic()
        requests = getattr(session, "_rf_requests", None)
        if requests is None:
            requests = deque()
            session._rf_requests = requests
        while requests and now - requests[0] >= 10.0:
            requests.popleft()
        if len(requests) >= 60:
            raise HTTPException(status_code=429, detail="RF request limit reached; retry shortly")
        requests.append(now)

    rf_slots = asyncio.Semaphore(2)

    async def render_rf(session: Any, metric: str, resolution: int,
                        bounds: dict[str, float] | None = None) -> dict[str, Any]:
        try:
            await asyncio.wait_for(rf_slots.acquire(), timeout=1.0)
        except TimeoutError as error:
            raise HTTPException(status_code=503, detail="RF workers are busy; retry shortly") from error
        try:
            # Freeze one tick before the worker thread reads mutable simulator arrays.
            engine = deepcopy(session.engine)
            return await asyncio.to_thread(engine.heatmap, metric, resolution, bounds)
        finally:
            rf_slots.release()

    @app.post("/v1/simulation/sessions", status_code=status.HTTP_201_CREATED)
    async def create_simulation_session(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = payload or {}
        try:
            return await live_hub.create_session(seed=payload.get("seed", 42), users=payload.get("users", 60),
                                                 scenario=payload.get("scenario", "south"))
        except (ValueError, RuntimeError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @app.get("/v1/simulation/sessions/{session_id}")
    async def get_simulation_session(session_id: str) -> dict[str, Any]:
        try:
            session = live_hub.session(session_id)
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        return session.snapshot()

    @app.get("/v1/simulation/sessions/{session_id}/heatmap/{metric}")
    async def simulation_heatmap(session_id: str, metric: str, resolution: int = 64,
                                 west: float | None = None, south: float | None = None,
                                 east: float | None = None, north: float | None = None) -> dict[str, Any]:
        try:
            if resolution not in {32, 64, 128}:
                raise ValueError("public RF resolution must be 32, 64, or 128")
            coordinates = (west, south, east, north)
            if any(value is not None for value in coordinates) and not all(value is not None for value in coordinates):
                raise ValueError("viewport requires west, south, east, and north")
            bounds = dict(zip(("west", "south", "east", "north"), coordinates)) if west is not None else None
            session = live_hub.session(session_id)
            check_rf_budget(session)
            return await render_rf(session, metric, resolution, bounds)
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @app.get("/v1/simulation/sessions/{session_id}/heatmap/{metric}/tile/{x}/{y}")
    async def simulation_heatmap_tile(session_id: str, metric: str, x: int, y: int,
                                resolution: int = 64) -> dict[str, Any]:
        from src.simulator.metropolitan import tile_bounds
        try:
            if resolution not in {32, 64}:
                raise ValueError("public RF tile resolution must be 32 or 64")
            session = live_hub.session(session_id)
            if session.scenario != "metropolitan":
                raise ValueError("tiled heatmaps require a metropolitan session")
            check_rf_budget(session)
            layer = await render_rf(session, metric, resolution, tile_bounds(x, y))
            layer.update({"tile_x": x, "tile_y": y})
            return layer
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @app.post("/v1/simulation/sessions/{session_id}/commands")
    async def simulation_command(session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return await live_hub.apply_command(session_id, payload)
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except (ValueError, TypeError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @app.get("/v1/missions")
    def mission_catalog() -> dict[str, Any]:
        from src.api.missions import MISSIONS
        return {"missions": [definition.public() for definition in MISSIONS.values()],
                "disclosure": "fictional simulator incidents; no real carrier infrastructure"}

    def selected_mission(session_id: str):
        try:
            session = live_hub.session(session_id)
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        if session.mission is None:
            raise HTTPException(status_code=404, detail="no accepted mission")
        return session.mission

    def save_live_session(session_id: str, result: dict[str, Any]) -> dict[str, Any]:
        if live_hub.store is not None:
            live_hub.store.save(live_hub.session(session_id))
        return result

    @app.get("/v1/simulation/sessions/{session_id}/mission")
    async def get_mission(session_id: str) -> dict[str, Any] | None:
        try:
            session = live_hub.session(session_id)
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        return session.mission.public() if session.mission else None

    @app.post("/v1/simulation/sessions/{session_id}/missions/{mission_id}/accept")
    async def accept_mission(session_id: str, mission_id: str) -> dict[str, Any]:
        try:
            return save_live_session(session_id, live_hub.session(session_id).accept_mission(mission_id))
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @app.post("/v1/simulation/sessions/{session_id}/mission/actions")
    async def mission_action(session_id: str, payload: MissionActionRequest) -> dict[str, Any]:
        mission = selected_mission(session_id)
        try:
            if payload.action == "inspect":
                return save_live_session(session_id, mission.inspect(payload.entity_id or ""))
            if payload.action == "request":
                return save_live_session(session_id, mission.request(payload.measurement_id or ""))
            if payload.action == "rollback":
                return save_live_session(session_id, mission.rollback())
            if payload.action == "abandon":
                return save_live_session(session_id, mission.abandon())
            session = live_hub.session(session_id)
            if mission.intervention is not None:
                session.engine.set_parameter(mission.intervention["parameter"],
                                             mission.intervention["previous_value"])
            session.mission = None
            return save_live_session(session_id, session.accept_mission(mission.definition.id))
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @app.post("/v1/simulation/sessions/{session_id}/mission/diagnosis")
    async def mission_diagnosis(session_id: str, payload: MissionDiagnosisRequest) -> dict[str, Any]:
        try:
            return save_live_session(session_id, selected_mission(session_id).diagnose(payload.hypothesis))
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @app.post("/v1/simulation/sessions/{session_id}/mission/intervention")
    async def mission_intervention(session_id: str, payload: MissionInterventionRequest) -> dict[str, Any]:
        try:
            return save_live_session(session_id, selected_mission(session_id).intervene(payload.intervention_id))
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @app.get("/v1/simulation/sessions/{session_id}/mission/report")
    async def mission_report(session_id: str) -> dict[str, Any]:
        try:
            return selected_mission(session_id).report()
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @app.websocket("/v1/simulation/sessions/{session_id}/stream")
    async def simulation_stream(websocket: WebSocket, session_id: str):
        origin = websocket.headers.get("origin")
        if origin is not None and origin.rstrip("/") not in allowed_origins:
            await websocket.close(code=4403, reason="origin is not allowed")
            return
        try:
            session = live_hub.session(session_id)
        except KeyError:
            await websocket.close(code=4404, reason="simulation session not found")
            return
        cursor = websocket.query_params.get("after_sequence")
        try:
            after_sequence = int(cursor) if cursor is not None else None
        except ValueError:
            await websocket.close(code=4400, reason="after_sequence must be an integer")
            return
        await websocket.accept()
        queue = await session.subscribe(after_sequence)
        async def send_events():
            while True:
                await websocket.send_json(await queue.get())
        async def receive_commands():
            while True:
                command = await websocket.receive_json()
                try:
                    await live_hub.apply_command(session_id, command)
                except (ValueError, TypeError) as error:
                    await websocket.send_json({"schema_version": "telco-ai.event.v1", "event_type": "CommandRejected",
                                               "detail": str(error)})
        sender = asyncio.create_task(send_events())
        receiver = asyncio.create_task(receive_commands())
        try:
            done, pending = await asyncio.wait((sender, receiver), return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            for task in done:
                task.result()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            sender.cancel(); receiver.cancel()
            session.unsubscribe(queue)

    @app.get("/v1/datasets")
    def datasets() -> dict[str, Any]:
        if not registry_path.is_file():
            raise HTTPException(status_code=404, detail="dataset registry not found")
        return json.loads(registry_path.read_text(encoding="utf-8"))

    @app.get("/v1/experiments")
    def experiments() -> dict[str, Any]:
        paths = [root / "experiments" / "external" / "live_pm_dataset01.json",
                 root / "experiments" / "external" / "live_pm_multi_horizon.json",
                 root / "experiments" / "synthetic_active_results.json",
                 root / "experiments" / "synthetic" / "correlated_temporal_seed42.json"]
        return {"results": [{"name": path.stem, "path": str(path.relative_to(root)), "available": path.is_file()}
                             for path in paths]}

    @app.get("/v1/experiment-artifacts/{artifact_id}")
    def experiment_artifact(artifact_id: str) -> dict[str, Any]:
        allowed = {"multi-horizon": root / "experiments" / "external" / "live_pm_multi_horizon.json",
                   "sequential-seed42": root / "experiments" / "synthetic" / "sequential_diagnosis_seed42.json",
                   "temporal-seed42": root / "experiments" / "synthetic" / "correlated_temporal_seed42.json"}
        path = allowed.get(artifact_id)
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail="experiment artifact not found")
        return json.loads(path.read_text(encoding="utf-8"))

    @app.get("/v1/forecasts/{technology}/{horizon}")
    def forecast(technology: str, horizon: str) -> dict[str, Any]:
        if not forecast_path.is_file():
            raise HTTPException(status_code=404, detail="multi-horizon forecast experiment has not been run")
        data = json.loads(forecast_path.read_text(encoding="utf-8"))
        tech = technology.upper()
        try:
            return {"technology": tech, "horizon": horizon,
                    **data["technologies"][tech]["forecast"]["horizons"][horizon]}
        except KeyError as error:
            raise HTTPException(status_code=404, detail="forecast result not found") from error

    @app.get("/v1/replay/spotlight-sample")
    def spotlight_replay() -> dict[str, Any]:
        if not spotlight_path.is_file():
            raise HTTPException(status_code=404, detail="SpotLight replay summary not found")
        return json.loads(spotlight_path.read_text(encoding="utf-8"))

    @app.post("/v1/diagnostic-sessions", status_code=status.HTTP_201_CREATED, response_model=DiagnosticSessionResponse)
    def create_session(payload: CreateDiagnosticSession) -> dict[str, Any]:
        hidden = payload.hidden_measurements
        if set(hidden) != set(FEATURES) or any(not np.isfinite(float(value)) for value in hidden.values()):
            raise HTTPException(status_code=422, detail="hidden_measurements must contain one finite value for every known feature")
        costs = {**DEFAULT_COSTS, **payload.measurement_costs}
        delays = {**DEFAULT_DELAYS, **payload.delays_seconds}
        unavailable = set(payload.unavailable_measurements)
        failed = set(payload.failed_measurements)
        initial = set(payload.initial_measurements)
        if any(set(values).difference(FEATURES) for values in (payload.measurement_costs, payload.delays_seconds,
                                                               unavailable, failed, initial)):
            raise HTTPException(status_code=422, detail="costs/delays contain unknown measurement names")
        if any(not np.isfinite(value) or value < 0 for value in costs.values()) or any(
            not np.isfinite(value) or value < 0 for value in delays.values()):
            raise HTTPException(status_code=422, detail="measurement costs and delays must be finite and non-negative")
        if initial.intersection(unavailable | failed):
            raise HTTPException(status_code=422, detail="initial measurements must be available and successful")
        if any(not np.isfinite(value) or value < 0 for value in (payload.measurement_budget, payload.time_budget_seconds,
                                                                  payload.max_freshness_seconds)):
            raise HTTPException(status_code=422, detail="budgets and freshness must be finite and non-negative")
        now = datetime.now(timezone.utc)
        plans = []
        for name in FEATURES:
            plan = MeasurementPlan(measurement_id=name, value=hidden[name], units=UNITS[name], source_entity="synthetic-cell-1",
                source_timestamp=now, cost=costs[name], delay_seconds=delays[name],
                freshness_limit_seconds=payload.max_freshness_seconds, available=name not in unavailable,
                will_fail=name in failed, group=FEATURE_GROUPS[name], group_cost=0.25)
            if name in initial:
                plan = replace(plan, delay_seconds=0.0)
            plans.append(plan)
        try:
            env = SequentialMeasurementEnvironment(plans, payload.measurement_budget, payload.time_budget_seconds,
                                                   now, payload.max_freshness_seconds)
            for name in FEATURES:
                if name in initial:
                    env.request(name)
                    env.advance_next()
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        session_id = uuid.uuid4().hex
        sessions[session_id] = {"environment": env, "decision": None, "unavailable": unavailable,
                                "decision_events": []}
        return session_state(session_id)

    @app.get("/v1/diagnostic-sessions/{session_id}", response_model=DiagnosticSessionResponse)
    def get_session(session_id: str) -> dict[str, Any]:
        return session_state(session_id)

    @app.post("/v1/diagnostic-sessions/{session_id}/measurements/{measurement_id}/request", status_code=status.HTTP_202_ACCEPTED)
    def request_measurement(session_id: str, measurement_id: str) -> dict[str, Any]:
        state = session_state(session_id)
        if state["decision"]:
            raise HTTPException(status_code=409, detail="diagnostic session is complete")
        try:
            return sessions[session_id]["environment"].request(measurement_id)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @app.post("/v1/diagnostic-sessions/{session_id}/advance")
    def advance_session(session_id: str) -> dict[str, Any]:
        state = session_state(session_id)
        if state["decision"]:
            raise HTTPException(status_code=409, detail="diagnostic session is complete")
        event = sessions[session_id]["environment"].advance_next()
        return {"event": event, "state": session_state(session_id)}

    @app.get("/v1/diagnostic-sessions/{session_id}/events", response_model=list[DiagnosticEvent])
    def session_events(session_id: str) -> list[dict[str, Any]]:
        state = session_state(session_id)
        session = sessions[session_id]
        return state and session["environment"].events + session["decision_events"]

    @app.post("/v1/diagnostic-sessions/{session_id}/decision")
    def decide(session_id: str, choice: Literal["accept", "abstain"]) -> dict[str, Any]:
        state = session_state(session_id)
        if state["decision"]:
            raise HTTPException(status_code=409, detail="diagnostic session is complete")
        if state["pending_measurements"]:
            raise HTTPException(status_code=409, detail="wait for pending measurements before deciding")
        if choice == "accept" and state["confidence"] < 0.75:
            raise HTTPException(status_code=409, detail="current confidence is below the synthetic demo acceptance threshold")
        session = sessions[session_id]
        session["decision"] = choice
        event_type = "DiagnosisAccepted" if choice == "accept" else "DiagnosisAbstained"
        event = {"schema_version": "telco-ai.event.v1", "event_type": event_type,
                 "event_time": session["environment"].current_time.isoformat(),
                 "hypothesis": state["_top_hypothesis"] if choice == "accept" else None,
                 "confidence": state["confidence"], "evidence_features": list(state["evidence"])}
        session["decision_events"].append(event)
        return session_state(session_id)

    web_root = root / "web"
    if web_root.is_dir():
        app.mount("/", StaticFiles(directory=web_root, html=True), name="live-lab-web")
    return app


app = create_app()
