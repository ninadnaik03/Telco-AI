"""Server-owned live simulation sessions and bounded WebSocket fan-out."""
from __future__ import annotations

import asyncio
import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import math
import time
import uuid
from typing import Any, Mapping

import numpy as np

from src.acquisition.sequential import MeasurementPlan, SequentialMeasurementEnvironment
from src.simulator.diagnostics import (FAULT_NAMES, HIDDEN_FEATURES, INITIAL_FEATURES, OBSERVABLE_FEATURES,
                                      SimulatorDiagnosticModel, cached_simulator_diagnostic_model)
from src.simulator.live_network import (HEATMAP_UNITS, LiveNetworkSimulator, SimulationConfig,
                                        SUPPORTED_FAULTS)


SCHEMA_VERSION = "telco-ai.event.v1"
MAX_SESSIONS = 24
SESSION_TTL_SECONDS = 900.0
EVENT_HISTORY_SIZE = 128
SUBSCRIBER_QUEUE_SIZE = 16
_UNITS = {"sinr_db": "dB", "received_power_dbm": "dBm", "bler_pct": "%",
          "prb_utilization_pct": "%", "throughput_mbps": "Mbps", "latency_ms": "ms",
          "connected_users": "count"}
_COSTS = {"sinr_db": 0.12, "received_power_dbm": 0.28, "bler_pct": 0.42,
          "prb_utilization_pct": 0.08, "throughput_mbps": 0.32, "latency_ms": 0.24,
          "connected_users": 0.08}
_DELAYS = {"sinr_db": 2.0, "received_power_dbm": 6.0, "bler_pct": 8.0,
           "prb_utilization_pct": 2.0, "throughput_mbps": 4.0, "latency_ms": 3.0,
           "connected_users": 1.0}
_GROUPS = {"sinr_db": "radio", "received_power_dbm": "radio", "bler_pct": "radio",
           "prb_utilization_pct": "radio", "throughput_mbps": "transport", "latency_ms": "transport",
           "connected_users": "load"}
SCENARIO_REGISTRY = [
    {"id": "congestion", "title": "Traffic surge", "description": "Raises offered user traffic; radio-power fields do not change."},
    {"id": "coverage_degradation", "title": "Coverage degradation", "description": "Reduces transmit power at one hypothetical site."},
    {"id": "increased_interference", "title": "Interference increase", "description": "Raises co-channel interference in linear power."},
    {"id": "transport_bottleneck", "title": "Transport bottleneck", "description": "Caps backhaul capacity at one hypothetical site."},
    {"id": "compute_reduction", "title": "Compute reduction", "description": "Reduces processing capacity at one hypothetical site."},
]


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


@dataclass
class _Incident:
    incident_id: str
    sector_index: int
    environment: SequentialMeasurementEnvironment
    event_cursor: int = 0
    diagnosis: dict[str, object] = field(default_factory=dict)
    status: str = "investigating"
    requested: set[str] = field(default_factory=set)
    created_at_seconds: float = 0.0

    def public(self, sector_id: str) -> dict[str, Any]:
        env = self.environment
        return {"incident_id": self.incident_id, "sector_id": sector_id, "status": self.status,
                "evidence": env.observations,
                "current_hypotheses": self.diagnosis.get("fault_probabilities", {}),
                "scenario_hypothesis_scores": self.diagnosis.get("scenario_probabilities", {}),
                "decision": self.diagnosis.get("decision"),
                "confidence": self.diagnosis.get("confidence"),
                "confidence_semantics": "uncalibrated synthetic simulator baseline score",
                "available_measurements": [name for name in HIDDEN_FEATURES
                                            if name not in self.requested and name not in env.pending_measurements],
                "pending_measurements": list(env.pending_measurements),
                "spent_cost_units": env.spent_budget, "remaining_cost_units": env.remaining_budget,
                "elapsed_simulation_seconds": max(0.0, self.created_at_seconds)}


class LiveSimulationSession:
    """One isolated network session, with no public access to fault labels."""

    def __init__(self, session_id: str, seed: int, users: int, model: SimulatorDiagnosticModel,
                 *, scenario: str = "south", queue_size: int = SUBSCRIBER_QUEUE_SIZE,
                 auto_fault_after_ticks: int | None = 8):
        self.session_id = session_id
        self.seed = seed
        self.users = users
        self.scenario = scenario
        self.model = model
        self.engine = self._new_engine(seed)
        self._last_associations = {user["id"]: user["associated_sector_id"]
                                   for user in self.engine.snapshot()["users"]}
        self.created_monotonic = time.monotonic()
        self.created_utc = datetime.now(timezone.utc)
        self.started_at = self.created_utc
        self.last_access = self.created_monotonic
        self.paused = False
        self.speed = 1.0
        self._speed_accumulator = 0.0
        self._seq = 0
        self._events: deque[dict[str, Any]] = deque(maxlen=EVENT_HISTORY_SIZE)
        self._command_results: dict[str, dict[str, Any]] = {}
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._queue_size = queue_size
        self._auto_fault_after_ticks = auto_fault_after_ticks
        self._auto_fault_applied = False
        self._high_condition_ticks = 0
        self._healthy_condition_ticks = 0
        self._trigger_latched = False
        self._active_incident: _Incident | None = None
        self._incidents: list[_Incident] = []
        self.mission = None
        self.emit("ScenarioInitialized", {"seed": seed, "site_count": len(self.engine._site_xy),
                                            "sector_count": len(self.engine._sector_xy),
                                            "user_count": users,
                                            "disclosure": f"hypothetical virtual RAN positioned in {'Mumbai metropolitan region' if scenario == 'metropolitan' else 'South Mumbai'}"})
        if scenario == "metropolitan":
            self.emit("MissionAvailable", {"mission_ids": ["silent-cell", "rush-hour", "invisible-interference"]})

    def _new_engine(self, seed: int) -> LiveNetworkSimulator:
        config = SimulationConfig(seed=seed, users=self.users, simulated_seconds_per_tick=1.0)
        if self.scenario == "metropolitan":
            from src.simulator.metropolitan import MetropolitanNetworkSimulator
            return MetropolitanNetworkSimulator(config)
        return LiveNetworkSimulator(config)

    @property
    def history(self) -> tuple[dict[str, Any], ...]:
        return tuple(dict(event) for event in self._events)

    @property
    def incident(self) -> dict[str, Any] | None:
        incident = self._active_incident or (self._incidents[-1] if self._incidents else None)
        return incident.public(self.engine._sector_ids[incident.sector_index]) if incident else None

    def snapshot(self) -> dict[str, Any]:
        self.last_access = time.monotonic()
        return self._public_snapshot()

    def _make_event(self, event_type: str, fields: Mapping[str, Any] | None = None) -> dict[str, Any]:
        self._seq += 1
        return {"schema_version": SCHEMA_VERSION, "sequence": self._seq,
                "event_type": event_type, "session_id": self.session_id,
                "emitted_at_utc": _iso(datetime.now(timezone.utc)),
                "simulation_time_seconds": self.engine.tick * self.engine.config.simulated_seconds_per_tick,
                "event_time": _iso(self.started_at + timedelta(seconds=self.engine.tick * self.engine.config.simulated_seconds_per_tick)),
                **dict(fields or {})}

    def _public_snapshot(self) -> dict[str, Any]:
        raw = self.engine.snapshot()
        # Diagnostic-only measurements are returned by measurements/{name}/request
        # after the corresponding plan arrives. They are omitted here.
        for sector in raw["sectors"]:
            sector.pop("estimated_throughput_mbps", None)
            sector.pop("estimated_capacity_mbps", None)
            sector.pop("mean_latency_ms", None)
        for user in raw["users"]:
            for name in ("sinr_db", "received_power_dbm", "throughput_mbps", "demand_mbps", "latency_ms"):
                user.pop(name, None)
        for name in ("mean_delivered_throughput_mbps", "mean_latency_ms", "mean_received_power_dbm"):
            raw["summary"].pop(name, None)
        raw["session_id"] = self.session_id
        raw["seed"] = self.seed
        raw["status"] = "paused" if self.paused else "running"
        raw["speed_multiplier"] = self.speed
        raw["mission"] = self.mission.public() if self.mission else None
        if self.scenario == "metropolitan":
            raw["model_disclosure"] = "Virtual metropolitan network with hypothetical sites and users. Simplified UMi link budget, not a field-calibrated coverage forecast."
        if self._active_incident:
            raw["incident"] = self._active_incident.public(self.engine._sector_ids[self._active_incident.sector_index])
        elif self._incidents:
            raw["incident"] = self._incidents[-1].public(self.engine._sector_ids[self._incidents[-1].sector_index])
        else:
            raw["incident"] = None
        return raw

    def _snapshot_event(self, resync: bool = False) -> dict[str, Any]:
        event = self._make_event("Snapshot", {"snapshot": self._public_snapshot(), "resync": resync})
        self._events.append(event)
        return event

    def emit(self, event_type: str, fields: Mapping[str, Any] | None = None) -> dict[str, Any]:
        event = self._make_event(event_type, fields)
        self._events.append(event)
        self._broadcast(event)
        return event

    def _broadcast(self, event: dict[str, Any]) -> None:
        for queue in tuple(self._subscribers):
            if queue.full():
                while not queue.empty():
                    try:
                        queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                queue.put_nowait(self._snapshot_event(resync=True))
            else:
                queue.put_nowait(event)

    async def subscribe(self, after_sequence: int | None = None) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self._queue_size)
        self.last_access = time.monotonic()
        if (after_sequence is None or after_sequence > self._seq or
                (self._events and after_sequence < self._events[0]["sequence"] - 1)):
            queue.put_nowait(self._snapshot_event(resync=after_sequence is not None))
        else:
            replay = [event for event in self._events if event["sequence"] > after_sequence]
            if len(replay) > self._queue_size:
                queue.put_nowait(self._snapshot_event(resync=True))
            else:
                for event in replay:
                    queue.put_nowait(event)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(queue)

    def _consume_environment_events(self, incident: _Incident) -> list[dict[str, Any]]:
        events = incident.environment.events
        result = events[incident.event_cursor:]
        incident.event_cursor = len(events)
        for event in result:
            fields = {key: value for key, value in event.items()
                      if key not in {"schema_version", "event_type", "event_time"}}
            fields["incident_id"] = incident.incident_id
            fields["event_time"] = event["event_time"]
            self.emit(event["event_type"], fields)
        return result

    def _start_incident(self, sector_index: int) -> None:
        if self._active_incident is not None:
            return
        now = self.started_at + timedelta(seconds=self.engine.tick)
        values = self.engine.diagnostic_measurements(sector_index)
        plans = []
        for name in OBSERVABLE_FEATURES:
            is_initial = name in INITIAL_FEATURES
            plans.append(MeasurementPlan(measurement_id=name, value=values[name], units=_UNITS[name],
                source_entity=self.engine._sector_ids[sector_index], source_timestamp=now,
                cost=0.0 if is_initial else _COSTS[name],
                delay_seconds=0.0 if is_initial else _DELAYS[name],
                freshness_limit_seconds=45.0, group=None if is_initial else _GROUPS[name],
                group_cost=0.10 if not is_initial else 0.0))
        environment = SequentialMeasurementEnvironment(plans, budget=4.0, time_budget_seconds=240.0,
                                                        started_at=now, default_freshness_seconds=45.0)
        incident = _Incident(uuid.uuid4().hex, sector_index, environment,
                             created_at_seconds=self.engine.tick * self.engine.config.simulated_seconds_per_tick)
        self._active_incident = incident
        self._incidents.append(incident)
        for name in INITIAL_FEATURES:
            environment.request(name)
            environment.advance_next()
        self._consume_environment_events(incident)
        self.emit("AnomalyDetected", {"incident_id": incident.incident_id,
                                       "sector_id": self.engine._sector_ids[sector_index],
                                       "trigger": "persistently high utilization, latency, or low SINR",
                                       "evidence_features": list(INITIAL_FEATURES)})
        self._update_diagnosis_and_policy()

    def _update_diagnosis_and_policy(self) -> None:
        incident = self._active_incident
        if incident is None:
            return
        result = self.model.diagnose(incident.environment.observations)
        incident.diagnosis = result
        self.emit("BeliefUpdated", {"incident_id": incident.incident_id,
                                    "current_hypotheses": result["fault_probabilities"],
                                    "scenario_hypothesis_scores": result["scenario_probabilities"],
                                    "unknown_score": result["unknown_score"],
                                    "is_supported": result["is_supported"],
                                    "confidence_semantics": result["probability_semantics"],
                                    "evidence_features": result["evidence_features"]})
        if not result["is_supported"]:
            incident.status = "abstained"
            self.emit("DiagnosisAbstained", {"incident_id": incident.incident_id,
                                               "reason": "observation outside validation-known simulator support",
                                               "evidence_features": result["evidence_features"]})
            self._active_incident = None
            return
        if result["decision"] == "accepted":
            incident.status = "accepted"
            self.emit("DiagnosisAccepted", {"incident_id": incident.incident_id,
                                              "predicted_fault_set": result["predicted_fault_set"],
                                              "uncalibrated_score": result["confidence"],
                                              "evidence_features": result["evidence_features"]})
            self._active_incident = None
            return
        available = {name for name in HIDDEN_FEATURES
                     if name not in incident.requested and name not in incident.environment.pending_measurements}
        recommendation = self.model.recommend_measurement(incident.environment.observations, available)
        if recommendation.measurement is None:
            incident.status = "abstained"
            self.emit("DiagnosisAbstained", {"incident_id": incident.incident_id,
                                               "reason": "no feasible measurement with positive expected loss reduction",
                                               "evidence_features": result["evidence_features"]})
            self._active_incident = None
            return
        self._request_measurement(recommendation.measurement)

    def _request_measurement(self, name: str) -> dict[str, Any]:
        incident = self._active_incident
        if incident is None:
            raise ValueError("there is no active diagnostic incident")
        if name not in HIDDEN_FEATURES:
            raise ValueError("only currently hidden diagnostic measurements can be requested")
        if incident.environment.pending_measurements:
            raise ValueError("wait for the pending measurement before requesting another")
        if name in incident.requested:
            raise ValueError("measurement has already been requested")
        incident.requested.add(name)
        try:
            incident.environment.request(name)
        except ValueError:
            incident.requested.discard(name)
            raise
        self._consume_environment_events(incident)
        return incident.environment.events[-1]

    def _check_trigger(self) -> None:
        if self._active_incident is not None or self._incidents and self._incidents[-1].status == "investigating":
            return
        metrics = self.engine.snapshot()
        changes = [(item["id"], self._last_associations.get(item["id"]), item["associated_sector_id"])
                   for item in metrics["users"]
                   if self._last_associations.get(item["id"]) != item["associated_sector_id"]]
        self._last_associations = {item["id"]: item["associated_sector_id"] for item in metrics["users"]}
        for user_id, previous, current in changes[:8]:
            self.emit("Handover", {"user_id": user_id, "from_sector_id": previous,
                                    "to_sector_id": current})
        high_utilization = any(cell["prb_utilization_pct"] >= 85.0 for cell in metrics["sectors"])
        radio = [self.engine.diagnostic_measurements(index) for index in range(len(self.engine._sector_xy))]
        low_signal = min(item["sinr_db"] for item in radio) <= -5.0
        high_latency = max(item["latency_ms"] for item in radio) >= 100.0
        abnormal = high_utilization or low_signal or high_latency
        if self._trigger_latched:
            self._healthy_condition_ticks = 0 if abnormal else self._healthy_condition_ticks + 1
            if self._healthy_condition_ticks >= 5:
                self._trigger_latched = False
                self._high_condition_ticks = 0
            else:
                return
        self._high_condition_ticks = self._high_condition_ticks + 1 if abnormal else 0
        if self._high_condition_ticks >= 2:
            anomaly_score = [cell["prb_utilization_pct"] + 0.25 * max(0.0, cell["mean_latency_ms"] - 40.0)
                             + 2.0 * max(0.0, -cell["mean_sinr_db"]) for cell in metrics["sectors"]]
            self._start_incident(int(np.argmax(anomaly_score)))
            self._trigger_latched = True
            self._healthy_condition_ticks = 0
            self._high_condition_ticks = 0

    def advance_simulation_step(self) -> None:
        if self.paused:
            return
        self.engine.step()
        sim_time = self.engine.tick * self.engine.config.simulated_seconds_per_tick
        if self._auto_fault_after_ticks is not None and not self._auto_fault_applied and self.engine.tick >= self._auto_fault_after_ticks:
            self.engine.set_fault("congestion")
            self._auto_fault_applied = True
            self.emit("FaultInjected", {"source": "scheduled_research_demo",
                                         "disclosure": "controlled parameter change; ground-truth cause is withheld from diagnosis events"})
        if self._active_incident is not None:
            incident = self._active_incident
            incident.environment.current_time = self.started_at + timedelta(seconds=sim_time)
            due = incident.environment.advance_due(incident.environment.current_time)
            if due:
                self._consume_environment_events(incident)
                if any(event["event_type"] == "MeasurementArrived" for event in due):
                    self._update_diagnosis_and_policy()
        elif self.mission is None or self.mission.status in {"available", "abandoned", "resolved", "escalated"}:
            self._check_trigger()
        if self.mission is not None:
            self.mission.advance()
        metrics = self.engine.snapshot()
        public_summary = dict(metrics["summary"])
        for name in ("mean_delivered_throughput_mbps", "mean_latency_ms", "mean_received_power_dbm"):
            public_summary.pop(name, None)
        self.emit("StateDelta", {"tick": self.engine.tick,
                                  "users": [{"id": item["id"], "latitude": item["latitude"],
                                             "longitude": item["longitude"],
                                             "associated_sector_id": item["associated_sector_id"]}
                                            for item in metrics["users"]],
                                  "sectors": [{"id": item["id"], "connected_users": item["connected_users"],
                                               "mean_sinr_db": item["mean_sinr_db"],
                                               "prb_utilization_pct": item["prb_utilization_pct"]}
                                              for item in metrics["sectors"]],
                                  "summary": public_summary})

    def set_speed(self, speed: float) -> None:
        value = float(speed)
        if not math.isfinite(value) or value not in {0.5, 1.0, 2.0, 4.0}:
            raise ValueError("speed must be one of 0.5, 1, 2, or 4")
        self.speed = value

    def apply_command(self, command: Mapping[str, Any]) -> dict[str, Any]:
        action = command.get("command")
        self.last_access = time.monotonic()
        if (self.mission is not None and self.mission.status not in {"resolved", "escalated", "abandoned"}
                and action in {"set_parameter", "inject_fault", "reset"}):
            raise ValueError("finish or abandon the guided mission before changing its scenario")
        if action == "pause":
            self.paused = True
            return self.emit("SimulationPaused")
        if action == "resume":
            self.paused = False
            return self.emit("SimulationResumed")
        if action == "set_speed":
            self.set_speed(command.get("speed"))
            return self.emit("SimulationSpeedChanged", {"speed_multiplier": self.speed})
        if action == "set_parameter":
            name = command.get("name")
            self.engine.set_parameter(name, command.get("value"))
            return self.emit("NetworkParameterChanged", {"name": name, "value": getattr(self.engine, name)})
        if action == "inject_fault":
            fault = command.get("fault")
            site = command.get("site_index", 0)
            self.engine.set_fault(fault, site_index=site)
            self.emit("FaultInjected", {"source": "visitor_action",
                                         "disclosure": "fault parameter changed in this isolated virtual network"})
            return self._events[-1]
        if action == "request_measurement":
            name = command.get("measurement_id")
            if not isinstance(name, str):
                raise ValueError("measurement_id is required")
            raw_event = self._request_measurement(name)
            return self._events[-1]
        if action == "reset":
            seed = command.get("seed", self.seed)
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ValueError("seed must be an integer")
            self.seed = seed
            self.engine = self._new_engine(seed)
            self._last_associations = {user["id"]: user["associated_sector_id"]
                                       for user in self.engine.snapshot()["users"]}
            self.started_at = datetime.now(timezone.utc)
            self.paused = False
            self.speed = 1.0
            self._speed_accumulator = 0.0
            self._auto_fault_applied = False
            self._high_condition_ticks = 0
            self._healthy_condition_ticks = 0
            self._trigger_latched = False
            self._active_incident = None
            self._incidents.clear()
            self.mission = None
            return self.emit("SessionReset", {"seed": seed, "snapshot": self._public_snapshot()})
        raise ValueError("unsupported simulation command")

    def accept_mission(self, mission_id: str) -> dict[str, Any]:
        from src.api.missions import MISSIONS, NexusMission

        if mission_id not in MISSIONS:
            raise ValueError("unknown mission")
        if self.mission is not None and self.mission.status not in {"resolved", "escalated", "abandoned"}:
            raise ValueError("finish or abandon the current mission first")
        if self.mission is not None and self.mission.intervention is not None:
            previous = self.mission.intervention
            self.engine.set_parameter(previous["parameter"], previous["previous_value"])
            previous["rolled_back_tick"] = self.engine.tick
        self.mission = NexusMission(self, MISSIONS[mission_id])
        return self.mission.accept()

    def mission_state(self) -> dict[str, Any] | None:
        self.last_access = time.monotonic()
        return self.mission.public() if self.mission else None


class LiveSimulationHub:
    """One scheduler advances all sessions; WebSocket connections only consume queues."""

    def __init__(self, model: SimulatorDiagnosticModel | None = None, *, max_sessions: int = MAX_SESSIONS,
                 queue_size: int = SUBSCRIBER_QUEUE_SIZE, history_size: int = EVENT_HISTORY_SIZE,
                 session_ttl_seconds: float = SESSION_TTL_SECONDS,
                 auto_fault_after_ticks: int | None = 8, tick_interval_seconds: float = 1.0,
                 store: Any | None = None, checkpoint_interval_ticks: int = 5):
        self.model = model
        self.max_sessions = max_sessions
        self.queue_size = queue_size
        self.history_size = history_size
        self.session_ttl_seconds = session_ttl_seconds
        self.auto_fault_after_ticks = auto_fault_after_ticks
        self.tick_interval_seconds = tick_interval_seconds
        self.store = store
        if isinstance(checkpoint_interval_ticks, bool) or not 1 <= checkpoint_interval_ticks <= 60:
            raise ValueError("checkpoint_interval_ticks must be in [1, 60]")
        self.checkpoint_interval_ticks = checkpoint_interval_ticks
        self._sessions: dict[str, LiveSimulationSession] = {}
        self._runner: asyncio.Task[None] | None = None
        self._closed = False

    def session(self, session_id: str) -> LiveSimulationSession:
        if session_id not in self._sessions:
            raise KeyError("simulation session not found")
        self._sessions[session_id].last_access = time.monotonic()
        return self._sessions[session_id]

    async def create_session(self, seed: int = 42, users: int = 60,
                             scenario: str = "south") -> dict[str, Any]:
        if len(self._sessions) >= self.max_sessions:
            raise RuntimeError("simulation session capacity reached")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        if scenario not in {"south", "metropolitan"}:
            raise ValueError("scenario must be south or metropolitan")
        limit = 300 if scenario == "metropolitan" else 120
        if isinstance(users, bool) or not isinstance(users, int) or not 1 <= users <= limit:
            raise ValueError(f"users must be an integer in [1, {limit}]")
        if self.model is None:
            self.model = cached_simulator_diagnostic_model(seed)
        session_id = uuid.uuid4().hex
        session = LiveSimulationSession(session_id, seed, users, self.model, scenario=scenario,
                                        queue_size=self.queue_size,
                                        auto_fault_after_ticks=(None if scenario == "metropolitan"
                                                                else self.auto_fault_after_ticks))
        self._sessions[session_id] = session
        if self.store is not None:
            self.store.save(session)
            session._last_checkpoint_tick = session.engine.tick
        grid = None
        if scenario == "metropolitan":
            from src.simulator.metropolitan import METRO_BOUNDS, TILE_COLUMNS, TILE_ROWS
            grid = {"bounds": METRO_BOUNDS, "columns": TILE_COLUMNS, "rows": TILE_ROWS}
        return {"session_id": session_id, "stream_url": f"/v1/simulation/sessions/{session_id}/stream",
                "snapshot": session._public_snapshot(), "seed": seed,
                "scenario": scenario,
                "grid": grid,
                "scenario_registry": SCENARIO_REGISTRY,
                "model_disclosure": "Simulator-trained Gaussian baseline; uncalibrated hypotheses; not field validation."}

    async def subscribe(self, session_id: str, after_sequence: int | None = None) -> asyncio.Queue[dict[str, Any]]:
        return await self.session(session_id).subscribe(after_sequence)

    async def apply_command(self, session_id: str, command: Mapping[str, Any]) -> dict[str, Any]:
        session = self.session(session_id)
        command_id = command.get("command_id")
        if command_id is not None:
            if not isinstance(command_id, str) or not 1 <= len(command_id) <= 80:
                raise ValueError("command_id must be a string of 1 to 80 characters")
            if command_id in session._command_results:
                return session._command_results[command_id]
        result = session.apply_command(command)
        if command_id is not None:
            session._command_results[command_id] = result
            if len(session._command_results) > 64:
                session._command_results.pop(next(iter(session._command_results)))
        if self.store is not None:
            self.store.save(session)
        return result

    def save_sessions(self) -> None:
        if self.store is not None:
            for session in self._sessions.values():
                self.store.save(session)
                session._last_checkpoint_tick = session.engine.tick

    def load_sessions(self) -> None:
        if self.store is None:
            return
        from src.api.session_store import restore_session
        from src.simulator.diagnostics import cached_simulator_diagnostic_model
        from datetime import datetime, timezone
        for state in self.store.load_all():
            if len(self._sessions) >= self.max_sessions:
                break
            try:
                age = (datetime.now(timezone.utc) - datetime.fromisoformat(
                    state["last_access_utc"]).astimezone(timezone.utc)).total_seconds()
            except (KeyError, TypeError, ValueError):
                continue
            if age > self.session_ttl_seconds:
                self.store.delete(state["session_id"])
                continue
            model = self.model or cached_simulator_diagnostic_model(state["seed"])
            try:
                session = restore_session(state, model, queue_size=self.queue_size)
            except (KeyError, TypeError, ValueError):
                continue
            self._sessions[session.session_id] = session
            session._last_checkpoint_tick = session.engine.tick

    async def advance_once(self, *, active_only: bool = False) -> None:
        now = time.monotonic()
        for session in self._sessions.values():
            if session._subscribers:
                session.last_access = now
        expired = [key for key, session in self._sessions.items()
                   if now - session.last_access > self.session_ttl_seconds]
        for key in expired:
            session = self._sessions.pop(key)
            if self.store is not None:
                self.store.delete(key)
            for queue in tuple(session._subscribers):
                session._subscribers.discard(queue)
        self._speed_steps: dict[str, int] = getattr(self, "_speed_steps", {})
        for session_id, session in tuple(self._sessions.items()):
            if active_only and not session._subscribers and now - session.last_access > 10.0:
                continue
            if session.paused:
                continue
            session._speed_accumulator += session.speed
            steps = int(session._speed_accumulator)
            session._speed_accumulator -= steps
            for _ in range(steps):
                session.advance_simulation_step()
            if (steps and self.store is not None and
                    session.engine.tick - session._last_checkpoint_tick >= self.checkpoint_interval_ticks):
                self.store.save(session)
                session._last_checkpoint_tick = session.engine.tick

    async def _run(self) -> None:
        try:
            while not self._closed:
                started = time.perf_counter()
                await self.advance_once()
                await asyncio.sleep(max(0.0, self.tick_interval_seconds - (time.perf_counter() - started)))
        except Exception:
            logging.getLogger(__name__).exception("live simulation scheduler stopped")
            raise

    async def start(self) -> None:
        if self._runner is None or self._runner.done():
            self._closed = False
            self._runner = asyncio.create_task(self._run(), name="telco-live-simulation-scheduler")

    async def stop(self) -> None:
        self._closed = True
        if self._runner is not None:
            self._runner.cancel()
            try:
                await self._runner
            except asyncio.CancelledError:
                pass
            self._runner = None
        self.save_sessions()
