"""Versioned, server-owned JSON checkpoints for a single-process live runtime.

The directory must be on durable storage. Checkpoints contain private simulator
fault state and are never served as static assets or returned by an API.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import zlib
from typing import Any

import numpy as np

from src.acquisition.sequential import MeasurementPlan, SequentialMeasurementEnvironment


STORE_VERSION = 3
_ENGINE_FIELDS = ("tick", "_fault_names", "_fault_site", "traffic_multiplier",
                  "power_offset_db", "transport_capacity_mbps", "interference_suppression_db",
                  "offload_ratio", "_positions", "_velocity", "_traffic_mbps", "_los",
                  "_shadow_db", "_anchor_site")
_SESSION_FIELDS = ("_last_associations", "paused", "speed", "_speed_accumulator", "_seq",
                   "_command_results", "_auto_fault_after_ticks",
                   "_auto_fault_applied", "_high_condition_ticks", "_healthy_condition_ticks",
                   "_trigger_latched")
_MISSION_FIELDS = ("status", "inspected", "site_index", "site_id", "sector_index", "sector_id",
                   "started_tick", "observation_cursor", "diagnosis", "model_result", "intervention",
                   "intervention_history", "recovery_samples", "initial_condition",
                   "before_intervention", "after_intervention", "dialogue")
_INCIDENT_FIELDS = ("incident_id", "sector_index", "event_cursor", "diagnosis", "status",
                    "requested", "created_at_seconds")


def model_fingerprint(model: Any) -> str:
    """Reject restoration against a differently fitted diagnostic model."""
    digest = hashlib.sha256()
    for member in (model.diagnostic, model.conditional):
        digest.update(json.dumps(list(member.feature_names)).encode("utf-8"))
        for name in (("classes_", "priors_", "means_", "variances_")
                     if hasattr(member, "priors_") else ("classes_", "means_", "variances_")):
            value = np.asarray(getattr(member, name))
            digest.update(str(value.dtype).encode("ascii"))
            digest.update(str(value.shape).encode("ascii"))
            # Object arrays contain process-specific pointers in their raw bytes.
            # Hash their values so a separately trained process can restore them.
            if value.dtype.hasobject:
                digest.update(json.dumps(value.tolist(), separators=(",", ":")).encode("utf-8"))
            else:
                digest.update(value.tobytes())
    digest.update(json.dumps({"fault_names": model.fault_names,
                              "validation_sample": model.validation_sample,
                              "unknown_distance_threshold": model.unknown_distance_threshold,
                              "acceptance_threshold": model.acceptance_threshold},
                             sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return digest.hexdigest()


def _encode(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return {"$array_z": base64.b64encode(zlib.compress(value.tobytes(), level=1)).decode("ascii"),
                "dtype": str(value.dtype), "shape": list(value.shape)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, datetime):
        return {"$datetime": value.isoformat()}
    if isinstance(value, MeasurementPlan):
        return {"$plan": _encode(asdict(value))}
    if isinstance(value, (set, frozenset)):
        return {"$set": [_encode(item) for item in sorted(value)]}
    if isinstance(value, tuple):
        return {"$tuple": [_encode(item) for item in value]}
    if isinstance(value, list):
        return [_encode(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _encode(item) for key, item in value.items()}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unsupported checkpoint value: {type(value).__name__}")


def _decode(value: Any) -> Any:
    if isinstance(value, list):
        return [_decode(item) for item in value]
    if isinstance(value, dict):
        if "$array_z" in value:
            raw = zlib.decompress(base64.b64decode(value["$array_z"]))
            return np.frombuffer(raw, dtype=value["dtype"]).reshape(value["shape"]).copy()
        if "$array" in value:
            return np.asarray(value["$array"], dtype=value["dtype"])
        if "$datetime" in value:
            return datetime.fromisoformat(value["$datetime"])
        if "$plan" in value:
            return MeasurementPlan(**_decode(value["$plan"]))
        if "$set" in value:
            return set(_decode(item) for item in value["$set"])
        if "$tuple" in value:
            return tuple(_decode(item) for item in value["$tuple"])
        return {key: _decode(item) for key, item in value.items()}
    return value


def _environment_state(env: SequentialMeasurementEnvironment) -> dict[str, Any]:
    return {name: _encode(getattr(env, name)) for name in (
        "started_at", "current_time", "budget", "time_budget_seconds",
        "default_freshness_seconds", "_plans", "_requested", "_paid_groups", "_pending",
        "_sequence", "_observations", "_events", "spent_budget")}


def _restore_environment(state: dict[str, Any]) -> SequentialMeasurementEnvironment:
    fields = {key: _decode(value) for key, value in state.items()}
    env = SequentialMeasurementEnvironment(list(fields["_plans"].values()), fields["budget"],
                                            fields["time_budget_seconds"], fields["started_at"],
                                            fields["default_freshness_seconds"])
    for key, value in fields.items():
        if key not in {"deadline"}:
            setattr(env, key, value)
    return env


def session_state(session: Any) -> dict[str, Any]:
    """Capture all mutable state needed to continue the exact trajectory."""
    engine = session.engine
    incidents = []
    for incident in session._incidents:
        item = {key: _encode(getattr(incident, key)) for key in _INCIDENT_FIELDS}
        item["environment"] = _environment_state(incident.environment)
        incidents.append(item)
    mission = None
    if session.mission is not None:
        mission = {key: _encode(getattr(session.mission, key)) for key in _MISSION_FIELDS}
        mission["definition_id"] = session.mission.definition.id
        mission["environment"] = (_environment_state(session.mission.environment)
                                  if session.mission.environment else None)
    return {"version": STORE_VERSION, "session_id": session.session_id, "seed": session.seed,
            "model_fingerprint": model_fingerprint(session.model),
            "users": session.users, "scenario": session.scenario,
            "created_utc": session.created_utc.isoformat(), "started_at": session.started_at.isoformat(),
            "last_access_utc": (datetime.now(timezone.utc) - timedelta(
                seconds=max(0.0, time.monotonic() - session.last_access))).isoformat(),
            "session": {key: _encode(getattr(session, key)) for key in _SESSION_FIELDS},
            "config": _encode(asdict(engine.config)),
            "engine": {key: _encode(getattr(engine, key)) for key in _ENGINE_FIELDS if hasattr(engine, key)},
            "rng": _encode(engine._rng.bit_generator.state),
            "events": _encode(list(session._events)[-session._queue_size:]),
            "incidents": incidents,
            "active_incident_index": (session._incidents.index(session._active_incident)
                                      if session._active_incident in session._incidents else None),
            "mission": mission}


def restore_session(state: dict[str, Any], model: Any, *, queue_size: int = 16) -> Any:
    if state.get("version") != STORE_VERSION:
        raise ValueError("unsupported session checkpoint version")
    if state.get("model_fingerprint") != model_fingerprint(model):
        raise ValueError("diagnostic model does not match session checkpoint")
    from collections import deque
    from src.api.live_sessions import EVENT_HISTORY_SIZE, LiveSimulationSession, _Incident
    from src.api.missions import MISSIONS, NexusMission
    from src.simulator.live_network import SimulationConfig
    import time

    session = LiveSimulationSession(state["session_id"], state["seed"], state["users"], model,
                                    scenario=state["scenario"], queue_size=queue_size)
    session.created_utc = datetime.fromisoformat(state["created_utc"])
    session.started_at = datetime.fromisoformat(state["started_at"])
    session.created_monotonic = time.monotonic()
    session.last_access = session.created_monotonic
    for key, value in state["session"].items():
        setattr(session, key, _decode(value))
    for key, value in state["engine"].items():
        setattr(session.engine, key, _decode(value))
    session.engine.config = SimulationConfig(**_decode(state["config"]))
    session.engine._fault_names = frozenset(session.engine._fault_names)
    session.engine._last_metrics = session.engine._calculate_metrics()
    session.engine._rng.bit_generator.state = _decode(state["rng"])
    session._events = deque(_decode(state["events"]), maxlen=EVENT_HISTORY_SIZE)
    session._incidents = []
    for item in state["incidents"]:
        fields = {key: _decode(item[key]) for key in _INCIDENT_FIELDS}
        fields["environment"] = _restore_environment(item["environment"])
        session._incidents.append(_Incident(**fields))
    index = state["active_incident_index"]
    session._active_incident = session._incidents[index] if index is not None else None
    if state["mission"] is not None:
        saved = state["mission"]
        mission = NexusMission(session, MISSIONS[saved["definition_id"]])
        for key in _MISSION_FIELDS:
            setattr(mission, key, _decode(saved[key]))
        mission.environment = (_restore_environment(saved["environment"])
                               if saved["environment"] else None)
        if mission.intervention is not None and mission.intervention_history:
            mission.intervention = mission.intervention_history[-1]
        session.mission = mission
    return session


class JsonSessionStore:
    """Atomic per-session files for a single backend worker on a durable volume."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def save(self, session: Any) -> None:
        payload = session_state(session)
        target = self.directory / f"{session.session_id}.json.gz"
        fd, temporary = tempfile.mkstemp(prefix=".session-", suffix=".tmp", dir=self.directory)
        try:
            with os.fdopen(fd, "wb") as stream:
                encoded = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
                stream.write(gzip.compress(encoded, compresslevel=1))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def delete(self, session_id: str) -> None:
        (self.directory / f"{session_id}.json.gz").unlink(missing_ok=True)

    def load_all(self) -> list[dict[str, Any]]:
        states = []
        for path in self.directory.glob("*.json.gz"):
            try:
                state = json.loads(gzip.decompress(path.read_bytes()))
                if state.get("version") == STORE_VERSION and path.name == f"{state.get('session_id')}.json.gz":
                    states.append(state)
            except (OSError, ValueError, TypeError, EOFError):
                continue
        return states
