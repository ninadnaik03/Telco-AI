"""Backend-owned Nexus Operations missions over one live simulation session.

Ground truth and planned measurement values stay private until a terminal report.
All interventions call the numerical simulator and recovery uses observed ticks.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Any

import numpy as np

from src.acquisition.sequential import MeasurementPlan, SequentialMeasurementEnvironment
from src.simulator.diagnostics import OBSERVABLE_FEATURES

if TYPE_CHECKING:
    from src.api.live_sessions import LiveSimulationSession


@dataclass(frozen=True)
class MissionDefinition:
    id: str
    title: str
    district: str
    fault: str
    required_evidence: tuple[str, ...]
    recovery_metric: str
    recovery_direction: int
    recovery_threshold: float
    introduction: str

    def public(self) -> dict[str, Any]:
        return {"id": self.id, "version": 1, "title": self.title, "district": self.district,
                "required_evidence": self.required_evidence,
                "disclosure": "fictional incident at a hypothetical virtual cell site"}


MISSIONS = {
    item.id: item for item in (
        MissionDefinition("silent-cell", "The Silent Cell", "Kharghar", "congestion",
                          ("sinr_db", "prb_utilization_pct"), "prb_utilization_pct", -1, 20.0,
                          "Users near Kharghar are losing capacity. Inspect the affected sector before deciding why."),
        MissionDefinition("rush-hour", "Rush Hour", "Thane", "congestion",
                          ("connected_users", "prb_utilization_pct"), "prb_utilization_pct", -1, 20.0,
                          "The Thane cell is under pressure. Check its load and user count."),
        MissionDefinition("invisible-interference", "Invisible Interference", "Vashi", "increased_interference",
                          ("received_power_dbm", "sinr_db", "interference_dbm"), "sinr_db", 1, 2.0,
                          "Received power may look healthy near Vashi. Check whether the radio link is clean."),
    )
}

MEASUREMENT_SPECS = {
    "sinr_db": ("dB", .35, 2.0), "prb_utilization_pct": ("%", .25, 2.0),
    "connected_users": ("users", .15, 1.0), "received_power_dbm": ("dBm", .4, 3.0),
    "interference_dbm": ("dBm", .45, 3.0), "throughput_mbps": ("Mbps", .4, 4.0),
    "latency_ms": ("ms", .4, 4.0), "bler_pct": ("%", .4, 4.0),
}
INTERVENTIONS = {
    "reduce_demand": ("traffic_multiplier", .25, "Reduce modeled traffic demand to 0.25×"),
    "boost_power": ("power_offset_db", 12.0, "Raise modeled transmit power by 12 dB"),
    "suppress_interference": ("interference_suppression_db", 12.0,
                              "Apply 12 dB modeled interference suppression"),
    "offload_neighbors": ("offload_ratio", 0.3,
                          "Force 30% of affected users to the nearest virtual tower (risky)"),
}


class NexusMission:
    def __init__(self, session: LiveSimulationSession, definition: MissionDefinition):
        if session.scenario != "metropolitan":
            raise ValueError("operations missions require a metropolitan session")
        self.session = session
        self.definition = definition
        self.status = "available"
        self.inspected = False
        self.site_index: int | None = None
        self.site_id: str | None = None
        self.sector_index: int | None = None
        self.sector_id: str | None = None
        self.started_tick: int | None = None
        self.environment: SequentialMeasurementEnvironment | None = None
        self.observation_cursor = 0
        self.diagnosis: str | None = None
        self.model_result: dict[str, Any] | None = None
        self.intervention: dict[str, Any] | None = None
        self.intervention_history: list[dict[str, Any]] = []
        self.recovery_samples: list[float] = []
        self.initial_condition: dict[str, float] | None = None
        self.before_intervention: dict[str, float] | None = None
        self.after_intervention: dict[str, float] | None = None
        self.dialogue = definition.introduction

    def _emit(self, kind: str, **fields: Any) -> None:
        self.session.emit(kind, {"mission_id": self.definition.id, "mission_version": 1,
                                 "mission_state": self.status, **fields})

    def _say(self, message: str) -> None:
        self.dialogue = message
        self._emit("CharacterDialogue", speaker="Vinod", text=message)

    def _measurement_values(self) -> dict[str, float]:
        engine = self.session.engine
        index = self.sector_index
        assert index is not None
        values = engine.diagnostic_measurements(index)
        associated = engine._last_metrics["associated"] == index
        values["interference_dbm"] = (float(np.mean(engine._last_metrics["interference_dbm"][associated]))
                                          if np.any(associated) else -120.0)
        return values

    def _model_result(self) -> dict[str, Any]:
        assert self.environment is not None
        supported = {key: value for key, value in self.environment.observations.items()
                     if key in OBSERVABLE_FEATURES}
        return self.session.model.diagnose(supported)

    def public(self) -> dict[str, Any]:
        env = self.environment
        recommendation = None
        if env and self.status in {"investigating", "ready_to_diagnose"}:
            feasible = {name for name, (_, cost, _) in MEASUREMENT_SPECS.items()
                        if name in OBSERVABLE_FEATURES and name not in env._requested
                        and cost <= env.remaining_budget}
            if feasible:
                observed = {name: value for name, value in env.observations.items()
                            if name in OBSERVABLE_FEATURES}
                suggestion = self.session.model.recommend_measurement(observed, feasible)
                recommendation = {"measurement": suggestion.measurement,
                                  "expected_risk_reduction": suggestion.expected_risk_reduction,
                                  "basis": "synthetic fit-only expected-utility policy"}
        return {"definition": self.definition.public(), "status": self.status, "dialogue": self.dialogue,
                "site_id": self.site_id, "sector_id": self.sector_id,
                "location": self._location(), "inspected": self.inspected,
                "evidence": env.observations if env else {},
                "available_measurements": ([name for name in MEASUREMENT_SPECS
                                            if name not in env._requested] if env else []),
                "measurement_options": ([{"id": name, "cost": spec[1], "delay_seconds": spec[2],
                                          "required": name in self.definition.required_evidence}
                                         for name, spec in MEASUREMENT_SPECS.items()
                                         if name not in env._requested] if env else []),
                "pending_measurements": list(env.pending_measurements) if env else [],
                "diagnostic_time_remaining_seconds": (max(0, (env.deadline - self.session.started_at -
                                                                 timedelta(seconds=self.session.engine.tick)).total_seconds())
                                                      if env else None),
                "remaining_budget": env.remaining_budget if env else 2.5,
                "spent_budget": env.spent_budget if env else 0.0,
                "required_evidence": self.definition.required_evidence,
                "model": self.model_result,
                "policy_recommendation": recommendation,
                "diagnosis": self.diagnosis,
                "interventions": [{"id": key, "label": spec[2]} for key, spec in INTERVENTIONS.items()],
                "intervention": self.intervention,
                "offloaded_users": int(self.session.engine._last_metrics["offloaded_users"]),
                "recovery_samples": len(self.recovery_samples),
                "recovery_required": 5}

    def _location(self) -> dict[str, float] | None:
        if self.site_index is None:
            return None
        site = self.session.engine.snapshot()["base_stations"][self.site_index]
        return {"latitude": site["latitude"], "longitude": site["longitude"]}

    def accept(self) -> dict[str, Any]:
        if self.status != "available":
            raise ValueError("mission is not available")
        engine = self.session.engine
        sites = engine.snapshot()["base_stations"]
        self.site_index = next(i for i, item in enumerate(sites)
                               if item.get("district") == self.definition.district)
        self.site_id = sites[self.site_index]["id"]
        engine.set_fault(self.definition.fault, site_index=self.site_index)
        self.session._auto_fault_applied = True
        self.session._active_incident = None
        self.session._incidents.clear()
        self.sector_index = max(range(self.site_index * 3, self.site_index * 3 + 3),
                                key=lambda i: engine._last_metrics["cell_users"][i])
        self.sector_id = engine._sector_ids[self.sector_index]
        self.initial_condition = self._measurement_values()
        self.started_tick = engine.tick
        started_at = self.session.started_at + timedelta(seconds=engine.tick)
        plans = [MeasurementPlan(name, self.initial_condition[name], spec[0], self.sector_id,
                                 started_at, spec[1], spec[2], freshness_limit_seconds=90)
                 for name, spec in MEASUREMENT_SPECS.items()]
        self.environment = SequentialMeasurementEnvironment(plans, budget=2.5,
                                                              time_budget_seconds=120,
                                                              started_at=started_at)
        self.status = "investigating"
        self._emit("MissionAccepted", site_id=self.site_id, sector_id=self.sector_id,
                   location=self._location())
        self._say(self.definition.introduction)
        return self.public()

    def inspect(self, entity_id: str) -> dict[str, Any]:
        if self.status not in {"investigating", "awaiting_measurement", "ready_to_diagnose"}:
            raise ValueError("site inspection is unavailable in this mission state")
        if entity_id not in {self.site_id, self.sector_id}:
            raise ValueError("select the mission's affected virtual site or sector")
        self.inspected = True
        self._emit("SiteInspected", entity_id=entity_id)
        self._say(f"This is {self.sector_id}. Request the radio and load readings to narrow the cause.")
        return self.public()

    def request(self, measurement_id: str) -> dict[str, Any]:
        if self.status not in {"investigating", "ready_to_diagnose"} or not self.inspected:
            raise ValueError("inspect the affected site before requesting evidence")
        if measurement_id not in MEASUREMENT_SPECS:
            raise ValueError("unsupported mission measurement")
        assert self.environment is not None
        if self.environment.pending_measurements:
            raise ValueError("wait for the pending measurement")
        self.environment.advance_due(self.session.started_at + timedelta(seconds=self.session.engine.tick))
        event = self.environment.request(measurement_id)
        if event["event_type"] != "MeasurementRequested":
            self._emit("MeasurementFailed", measurement_id=measurement_id,
                       reason=event.get("reason", "unavailable"))
            self._say("That reading could not be acquired. Try another measurement or escalate.")
            return self.public()
        self.status = "awaiting_measurement"
        self._emit("MeasurementRequested", measurement_id=measurement_id,
                   cost_charged=event["cost_charged"], remaining_budget=self.environment.remaining_budget)
        self._say(f"Requested {measurement_id.replace('_', ' ')}. The reading will arrive after its modeled delay.")
        return self.public()

    def advance(self) -> None:
        if self.status == "awaiting_measurement":
            assert self.environment is not None
            self.environment.advance_due(self.session.started_at + timedelta(seconds=self.session.engine.tick))
            timed_out = False
            for event in self.environment.events[self.observation_cursor:]:
                if event["event_type"] == "MeasurementArrived":
                    self._emit("MeasurementArrived", measurement_id=event["measurement_id"],
                               value=event["value"], units=event["units"])
                elif event["event_type"] == "DiagnosticTimeBudgetExceeded":
                    timed_out = True
                    self._emit("MeasurementFailed", measurement_id=event["measurement_id"],
                               reason="time_budget_exceeded")
                elif event["event_type"] in {"MeasurementFailed", "EvidenceRejected"}:
                    self._emit(event["event_type"], measurement_id=event["measurement_id"],
                               reason=event.get("reason"))
            self.observation_cursor = len(self.environment.events)
            if not self.environment.pending_measurements:
                self.status = ("ready_to_diagnose" if all(name in self.environment.observations
                               for name in self.definition.required_evidence) else "investigating")
                self.model_result = self._model_result()
                self._emit("BeliefUpdated", current_hypotheses=self.model_result["fault_probabilities"],
                           confidence_semantics=self.model_result["probability_semantics"])
                self._say("The diagnostic time budget expired. Escalate if the evidence is insufficient."
                          if timed_out else "The reading is in. Compare the evidence before choosing a cause.")
        if self.status == "monitoring_recovery":
            self.recovery_samples.append(self._measurement_values()[self.definition.recovery_metric])
            if len(self.recovery_samples) >= 5:
                self.after_intervention = self._measurement_values()
                before = self.before_intervention[self.definition.recovery_metric]
                after = float(np.mean(self.recovery_samples))
                improvement = self.definition.recovery_direction * (after - before)
                recovered = improvement >= self.definition.recovery_threshold
                assert self.intervention is not None
                self.intervention["observed_improvement"] = improvement
                self.intervention["recovered"] = recovered
                self.status = "resolved" if recovered else "intervention_failed"
                self._emit("RecoveryObserved", metric=self.definition.recovery_metric,
                           before=before, after=after, improvement=improvement, recovered=recovered)
                if recovered:
                    self._emit("MissionResolved", outcome="service_improved_under_simulated_criterion")
                    self._say("The measured network response improved. Let's review the incident report.")
                else:
                    self._say("That adjustment did not meet the recovery criterion. Roll it back and try another.")

    def diagnose(self, hypothesis: str) -> dict[str, Any]:
        if hypothesis == "insufficient_evidence":
            if self.status not in {"investigating", "ready_to_diagnose"}:
                raise ValueError("abstention is unavailable in this mission state")
            self.diagnosis = hypothesis
            self.status = "escalated"
            self._emit("MissionEscalated", reason="visitor_abstained")
            self._say("Escalation is appropriate when the available evidence is insufficient.")
            return self.public()
        if self.status != "ready_to_diagnose":
            raise ValueError("required evidence has not arrived")
        if hypothesis not in {"congestion", "coverage_degradation", "increased_interference",
                              "transport_bottleneck", "compute_reduction"}:
            raise ValueError("unsupported diagnosis")
        self.diagnosis = hypothesis
        self.model_result = self._model_result()
        self.status = "diagnosed"
        self._emit("DiagnosisSubmitted", hypothesis=hypothesis,
                   model_hypotheses=self.model_result["fault_probabilities"])
        self._say("Diagnosis recorded. Choose a supported intervention, then monitor the network response.")
        return self.public()

    def intervene(self, intervention_id: str) -> dict[str, Any]:
        if self.status != "diagnosed" or intervention_id not in INTERVENTIONS:
            raise ValueError("intervention is unavailable in this mission state")
        parameter, new_value, label = INTERVENTIONS[intervention_id]
        engine = self.session.engine
        previous = float(getattr(engine, parameter))
        if previous == new_value:
            raise ValueError("intervention parameter is already at this value")
        self.before_intervention = self._measurement_values()
        engine.set_parameter(parameter, new_value)
        self.intervention = {"id": intervention_id, "label": label, "target": self.site_id,
                             "parameter": parameter, "previous_value": previous, "new_value": new_value,
                             "applied_tick": engine.tick,
                             "scope": "simulation-wide parameter; observe neighboring effects"}
        self.intervention_history.append(self.intervention)
        self.recovery_samples = []
        self.status = "monitoring_recovery"
        self._emit("InterventionApplied", intervention=self.intervention)
        self._say("The setting changed in the live simulator. Watch five readings before judging recovery.")
        return self.public()

    def rollback(self) -> dict[str, Any]:
        if self.status != "intervention_failed" or not self.intervention:
            raise ValueError("there is no failed intervention to roll back")
        self.session.engine.set_parameter(self.intervention["parameter"],
                                          self.intervention["previous_value"])
        self.intervention["rolled_back_tick"] = self.session.engine.tick
        self._emit("InterventionRolledBack", intervention_id=self.intervention["id"])
        self.intervention = None
        self.status = "diagnosed"
        self._say("Previous setting restored. Choose another intervention.")
        return self.public()

    def abandon(self) -> dict[str, Any]:
        if self.status in {"resolved", "escalated", "abandoned"}:
            raise ValueError("mission is already terminal")
        if self.intervention is not None:
            self.session.engine.set_parameter(self.intervention["parameter"],
                                              self.intervention["previous_value"])
            self.intervention["rolled_back_tick"] = self.session.engine.tick
            self._emit("InterventionRolledBack", intervention_id=self.intervention["id"])
            self.intervention = None
        self.status = "abandoned"
        self._emit("MissionAbandoned")
        self._say("Investigation closed. The simulation continues to run.")
        return self.public()

    def report(self) -> dict[str, Any]:
        if self.status not in {"resolved", "escalated", "abandoned"}:
            raise ValueError("incident report is available after a terminal outcome")
        assert self.environment is not None
        return {"schema_version": "telco-ai.mission-report.v1", "mission": self.definition.public(),
                "status": self.status, "site_id": self.site_id, "sector_id": self.sector_id,
                "simulated_ground_truth": self.definition.fault,
                "initial_condition": self.initial_condition,
                "evidence": self.environment.observations,
                "visitor_diagnosis": self.diagnosis,
                "diagnosis_correct": self.diagnosis == self.definition.fault,
                "model_diagnosis": self.model_result,
                "intervention": self.intervention,
                "intervention_history": self.intervention_history,
                "offloaded_users_at_report": int(self.session.engine._last_metrics["offloaded_users"]),
                "before_intervention": self.before_intervention,
                "after_intervention": self.after_intervention,
                "elapsed_simulation_seconds": self.session.engine.tick - self.started_tick,
                "measurement_cost_units": self.environment.spent_budget,
                "recovery_criterion": {"metric": self.definition.recovery_metric,
                                       "direction": self.definition.recovery_direction,
                                       "threshold": self.definition.recovery_threshold,
                                       "observation_ticks": 5},
                "disclosure": "hypothetical simulator incident; no real carrier measurements or validated digital twin"}
