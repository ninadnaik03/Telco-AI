import json

from scripts.run_sequential_diagnosis import run_experiment


def test_sequential_experiment_compares_policies_on_paired_test_episodes(tmp_path):
    result = run_experiment(episodes=120, steps=8, seed=23, trace_path=tmp_path / "traces.jsonl",
                            output_path=tmp_path / "results.json")

    assert result["protocol"]["split_unit"] == "episode_id"
    for model in result["models"].values():
        assert {"random", "fixed_order", "cheapest_first", "greedy_information_gain",
                "cost_adjusted_information_gain", "expected_loss_reduction", "delay_aware_loss_reduction",
                "initial_only", "complete_evidence_upper_bound"}.issubset(model["policies"])
    traces = [json.loads(line) for line in (tmp_path / "traces.jsonl").read_text().splitlines()]
    assert traces
    assert all("ground_truth" not in trace for trace in traces)
    assert all("requested_measurements" in trace and "terminal_decision" in trace for trace in traces)
