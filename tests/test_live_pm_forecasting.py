import numpy as np
import pandas as pd

from src.forecasting.live_pm import build_forecast_cases, chronological_split, evaluate_forecasts
from scripts.run_live_pm_forecast_benchmark import summarize_sustained_events


def _frame(n=500):
    times = pd.date_range("2023-01-01", periods=n, freq="15min", tz="UTC")
    index = np.arange(n, dtype=float)
    value = 35 + 12 * np.sin(2 * np.pi * index / 96) + 0.03 * index
    return pd.DataFrame({"Base station": "station-a", "Sector": 1, "Timestamp": times,
                         "5G RB utilization": value})


def test_forecast_cases_require_exact_horizon_timestamps_and_causal_features():
    frame = pd.DataFrame({"Base station": ["s", "s", "s"], "Sector": [1, 1, 1],
                          "Timestamp": pd.to_datetime(["2023-01-01T00:00Z", "2023-01-01T00:15Z", "2023-01-01T00:45Z"]),
                          "5G RB utilization": [10.0, 20.0, 40.0]})

    cases = build_forecast_cases(frame, "5G RB utilization", horizons=(1,))

    assert len(cases) == 1
    assert cases.iloc[0]["target"] == 20.0
    assert cases.iloc[0]["observed_at_issue"] == 10.0
    assert cases.iloc[0]["target_timestamp"] - cases.iloc[0]["timestamp"] == pd.Timedelta(minutes=15)
    assert cases.iloc[0]["latest_feature_timestamp"] <= cases.iloc[0]["timestamp"]


def test_forecast_partitions_are_disjoint_and_chronological():
    cases = build_forecast_cases(_frame(), "5G RB utilization", horizons=(1,))

    split = chronological_split(cases)

    assert set(split) == {"train", "validation", "calibration", "test"}
    assert split["train"]["timestamp"].max() < split["validation"]["timestamp"].min()
    assert split["validation"]["timestamp"].max() < split["calibration"]["timestamp"].min()
    assert split["calibration"]["timestamp"].max() < split["test"]["timestamp"].min()


def test_forecast_lags_use_exact_prior_interval_values():
    cases = build_forecast_cases(_frame(120), "5G RB utilization", horizons=(1,))
    row = cases.loc[cases["timestamp"] == pd.Timestamp("2023-01-01T00:15Z")].iloc[0]

    assert row["observed_at_issue"] == _frame(120).iloc[1]["5G RB utilization"]
    assert row["latest_feature_timestamp"] <= row["timestamp"]


def test_forecast_comparison_uses_identical_test_rows_and_calibration_only_intervals():
    cases = build_forecast_cases(_frame(), "5G RB utilization", horizons=(1,))

    result = evaluate_forecasts(cases, seed=17)

    metrics = result["models"]
    assert {row["test_pairs"] for row in metrics.values()} == {result["test_pairs"]}
    assert "persistence" in metrics and "ridge_autoregression" in metrics
    assert all("interval_coverage" in row and "interval_calibration_blocks" in row for row in metrics.values())
    assert result["protocol"]["test_predictions_used_for_interval_fit"] is False


def test_sustained_event_definition_requires_all_predeclared_future_samples():
    frame = _frame(500)
    frame["5G RB utilization"] = 20.0
    frame.loc[100:102, "5G RB utilization"] = 85.0
    frame.loc[250:251, "5G RB utilization"] = 90.0

    result = summarize_sustained_events(frame, "5G RB utilization")
    events = result["horizons"]["15min"]

    assert result["threshold_percent"] == 80.0
    assert result["sustain_samples"] == 3
    assert "3 consecutive 15-minute readings" in events["definition"]
    assert events["partition_counts"]["train"]["positive_windows"] > 0
    assert events["evaluable"] is False
