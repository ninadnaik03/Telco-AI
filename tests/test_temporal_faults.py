import numpy as np

from src.synthetic.temporal_faults import generate_episodes, split_episode_ids
from scripts.run_temporal_fault_benchmark import evaluate_temporal_faults


def test_temporal_generator_is_deterministic_correlated_and_group_split():
    first = generate_episodes(n_episodes=180, steps=48, seed=7)
    second = generate_episodes(n_episodes=180, steps=48, seed=7)

    assert first.equals(second)
    assert first["episode_id"].nunique() == 180
    assert first.groupby("episode_id").size().eq(48).all()
    assert np.corrcoef(first["sinr_db"], first["cqi_index"])[0, 1] > 0.4
    lag_corr = first.groupby("episode_id")["prb_utilization_pct"].apply(lambda x: x.autocorr())
    assert lag_corr.mean() > 0.2
    split = split_episode_ids(first, seed=11)
    assert not (split["train"] & split["test"])
    assert set().union(*split.values()) == set(first["episode_id"].unique())


def test_temporal_generator_retains_concurrent_and_unknown_scenarios():
    data = generate_episodes(n_episodes=700, steps=8, seed=5)
    episodes = data.drop_duplicates("episode_id")

    assert episodes["fault_labels"].map(len).max() >= 2
    assert episodes["unknown_fault"].any()
    assert set(episodes.loc[episodes["unknown_fault"], "scenario_id"]) == {"unknown_capacity_drift"}
    assert data["cqi_index"].between(0, 15).all()
    assert data["prb_utilization_pct"].between(0, 100).all()
    assert data["bler_pct"].between(0, 100).all()


def test_temporal_fault_benchmark_uses_episode_split_and_reports_unknown_rejection():
    data = generate_episodes(n_episodes=450, steps=16, seed=13)

    result = evaluate_temporal_faults(data, seed=13)

    assert result["protocol"]["split_unit"] == "episode_id"
    assert "unknown_capacity_drift" not in result["protocol"]["training_scenarios"]
    assert result["known_faults"]["macro_f1"] >= 0
    assert result["unknown_detection"]["metrics"]["predictive_confidence"]["auroc"] >= 0
