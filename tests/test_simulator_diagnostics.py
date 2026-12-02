from src.simulator.diagnostics import (
    HIDDEN_FEATURES,
    INITIAL_FEATURES,
    OBSERVABLE_FEATURES,
    SimulatorDiagnosticModel,
    generate_simulator_dataset,
    split_scenario_variants,
)


def test_simulator_diagnostic_training_preserves_concurrent_labels_and_scenario_splits():
    frame = generate_simulator_dataset(episodes_per_scenario=3, steps=2, seed=17)
    combined = frame.loc[frame["fault_labels"].map(lambda value: len(value) == 2)]
    assert not combined.empty
    assert all(isinstance(value, tuple) and len(value) == 2 for value in combined["fault_labels"])
    split = split_scenario_variants(frame, seed=17)
    assert split["train"].isdisjoint(split["validation"])
    assert split["train"].isdisjoint(split["test"])
    assert split["validation"].isdisjoint(split["test"])


def test_diagnostic_uses_simulator_observations_and_acquires_only_missing_measurements():
    assert set(OBSERVABLE_FEATURES).isdisjoint({"fault_labels", "scenario_id", "fault_names", "seed", "radio_capacity_mbps"})
    assert set(INITIAL_FEATURES).issubset(OBSERVABLE_FEATURES)
    assert set(HIDDEN_FEATURES).issubset(OBSERVABLE_FEATURES)
    model = SimulatorDiagnosticModel.fit(episodes_per_scenario=3, steps=2, seed=23)
    evidence = {name: float(model.validation_sample[name]) for name in INITIAL_FEATURES}
    result = model.diagnose(evidence)
    assert set(result["fault_probabilities"]) == set(model.fault_names)
    assert 0.0 <= result["unknown_score"]
    recommendation = model.recommend_measurement(evidence, set(HIDDEN_FEATURES))
    assert recommendation.measurement in HIDDEN_FEATURES
    assert recommendation.measurement not in evidence
    assert result["decision"] in {"requires_additional_measurements", "abstain", "accepted"}


def test_extreme_unseen_observation_is_rejected_by_validation_fitted_distance():
    model = SimulatorDiagnosticModel.fit(episodes_per_scenario=4, steps=2, seed=31)
    normal = {name: float(model.validation_sample[name]) for name in OBSERVABLE_FEATURES}
    unknown = {**normal, "sinr_db": -120.0, "bler_pct": 100.0,
               "received_power_dbm": -140.0, "latency_ms": 50_000.0}
    assert model.diagnose(unknown)["is_supported"] is False
