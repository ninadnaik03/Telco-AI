"""Causal multi-horizon forecasting for 15-minute Live PM counters."""
from __future__ import annotations

from collections.abc import Sequence
from math import ceil
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = ("observed_at_issue", "lag_15m", "lag_30m", "lag_60m", "lag_1440m", "rolling_mean_4", "rolling_count_4",
                   "hour_sin", "hour_cos", "weekday_sin", "weekday_cos")
DEFAULT_HORIZONS = (1, 2, 4, 8)


def build_forecast_cases(frame: pd.DataFrame, target: str, horizons: Sequence[int] = DEFAULT_HORIZONS,
                         interval_minutes: int = 15) -> pd.DataFrame:
    """Create issuance/target pairs only when an exact future timestamp exists."""
    required = {"Base station", "Sector", "Timestamp", target}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"forecast frame is missing columns: {sorted(missing)}")
    if not horizons or any(not isinstance(h, (int, np.integer)) or h < 1 for h in horizons):
        raise ValueError("horizons must be positive integer intervals")
    if interval_minutes < 1:
        raise ValueError("interval_minutes must be positive")
    if frame.duplicated(["Base station", "Sector", "Timestamp"]).any():
        raise ValueError("forecast frame contains duplicate entity timestamps")
    data = frame[["Base station", "Sector", "Timestamp", target]].copy()
    data["Timestamp"] = pd.to_datetime(data["Timestamp"], utc=True, errors="coerce")
    data[target] = pd.to_numeric(data[target], errors="coerce")
    data = data.dropna(subset=["Base station", "Sector", "Timestamp"]).sort_values(
        ["Base station", "Sector", "Timestamp"], kind="stable")
    interval_ns = int(pd.Timedelta(minutes=interval_minutes).value)
    pieces: list[pd.DataFrame] = []
    for (station, sector), group in data.groupby(["Base station", "Sector"], sort=False, dropna=False):
        group = group.reset_index(drop=True)
        time_ns = group["Timestamp"].array.as_unit("ns").asi8
        values = group[target].to_numpy(dtype=float, na_value=np.nan)
        for horizon in horizons:
            future_pos = np.searchsorted(time_ns, time_ns + int(horizon) * interval_ns)
            exact_future = future_pos < len(time_ns)
            exact_future[exact_future] &= time_ns[future_pos[exact_future]] == time_ns[exact_future] + int(horizon) * interval_ns
            exact_future &= np.isfinite(values[np.minimum(future_pos, len(time_ns) - 1)])
            if not exact_future.any():
                continue
            issuance = np.flatnonzero(exact_future)
            block: dict[str, object] = {
                "Base station": str(station), "Sector": int(sector), "timestamp": group.loc[issuance, "Timestamp"].to_numpy(),
                "target_timestamp": group.loc[future_pos[issuance], "Timestamp"].to_numpy(),
                "target": values[future_pos[issuance]], "horizon_steps": int(horizon),
                "latest_feature_timestamp": group.loc[issuance, "Timestamp"].to_numpy(),
            }
            block["observed_at_issue"] = values[issuance]
            lag_matrix = []
            for lag in (1, 2, 4, 96):
                desired = time_ns[issuance] - lag * interval_ns
                positions = np.searchsorted(time_ns, desired)
                matched = positions < len(time_ns)
                matched[matched] &= time_ns[positions[matched]] == desired[matched]
                lag_values = np.full(len(issuance), np.nan)
                lag_values[matched] = values[positions[matched]]
                block[{1: "lag_15m", 2: "lag_30m", 4: "lag_60m", 96: "lag_1440m"}[lag]] = lag_values
                lag_matrix.append(lag_values)
            desired3 = time_ns[issuance] - 3 * interval_ns
            pos3 = np.searchsorted(time_ns, desired3)
            match3 = pos3 < len(time_ns)
            match3[match3] &= time_ns[pos3[match3]] == desired3[match3]
            lag3 = np.full(len(issuance), np.nan)
            lag3[match3] = values[pos3[match3]]
            rolling_values = np.column_stack([values[issuance], lag_matrix[0], lag_matrix[1], lag3])
            rolling_count = np.isfinite(rolling_values).sum(axis=1)
            block["rolling_mean_4"] = np.divide(np.nansum(rolling_values, axis=1), rolling_count,
                                                  out=np.full(len(issuance), np.nan), where=rolling_count > 0)
            block["rolling_count_4"] = rolling_count
            timestamp = pd.DatetimeIndex(group.loc[issuance, "Timestamp"])
            minute_of_day = timestamp.hour.to_numpy() * 60 + timestamp.minute.to_numpy()
            weekday = timestamp.dayofweek.to_numpy()
            block["hour_sin"] = np.sin(2 * np.pi * minute_of_day / 1440)
            block["hour_cos"] = np.cos(2 * np.pi * minute_of_day / 1440)
            block["weekday_sin"] = np.sin(2 * np.pi * weekday / 7)
            block["weekday_cos"] = np.cos(2 * np.pi * weekday / 7)
            pieces.append(pd.DataFrame(block))
    if not pieces:
        raise ValueError("no exact horizon/target pairs are available")
    cases = pd.concat(pieces, ignore_index=True)
    if not (cases["latest_feature_timestamp"] <= cases["timestamp"]).all():
        raise RuntimeError("causal feature timestamp invariant violated")
    return cases


def chronological_split(cases: pd.DataFrame, train_fraction: float = 0.6,
                        validation_fraction: float = 0.1, calibration_fraction: float = 0.1) -> dict[str, pd.DataFrame]:
    """Split by issuance time into disjoint chronological periods, purging horizon overlap."""
    if cases.empty:
        raise ValueError("forecast cases are empty")
    fractions = (train_fraction, validation_fraction, calibration_fraction)
    if any(not 0 < value < 1 for value in fractions) or sum(fractions) >= 1:
        raise ValueError("train, validation, and calibration fractions must be positive and sum below one")
    times = np.sort(pd.to_datetime(cases["timestamp"], utc=True).unique())
    if len(times) < 10:
        raise ValueError("at least 10 distinct issuance times are required")
    train_end = pd.Timestamp(times[min(int(len(times) * train_fraction), len(times) - 1)])
    validation_end = pd.Timestamp(times[min(int(len(times) * (train_fraction + validation_fraction)), len(times) - 1)])
    calibration_end = pd.Timestamp(times[min(int(len(times) * (train_fraction + validation_fraction + calibration_fraction)), len(times) - 1)])
    issue = pd.to_datetime(cases["timestamp"], utc=True)
    target_time = pd.to_datetime(cases["target_timestamp"], utc=True)
    masks = {
        "train": (issue < train_end) & (target_time < train_end),
        "validation": (issue >= train_end) & (issue < validation_end) & (target_time < validation_end),
        "calibration": (issue >= validation_end) & (issue < calibration_end) & (target_time < calibration_end),
        "test": issue >= calibration_end,
    }
    splits = {name: cases.loc[mask].copy().reset_index(drop=True) for name, mask in masks.items()}
    if any(split.empty for split in splits.values()):
        raise ValueError("chronological split produced an empty partition")
    return splits


def _station_bootstrap(values: pd.DataFrame, seed: int, replicates: int = 2000) -> list[float] | None:
    station = values.groupby("Base station", sort=False)["difference"].mean().to_numpy(dtype=float)
    if len(station) < 2:
        return None
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(station), size=(replicates, len(station)))
    return [float(v) for v in np.quantile(station[draws].mean(axis=1), [0.025, 0.975])]


def _weekly_block_bootstrap(values: pd.DataFrame, seed: int, replicates: int = 2000) -> list[float] | None:
    week_means = values.groupby("week", sort=False)["difference"].mean().to_numpy(dtype=float)
    if len(week_means) < 2:
        return None
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(week_means), size=(replicates, len(week_means)))
    return [float(v) for v in np.quantile(week_means[draws].mean(axis=1), [0.025, 0.975])]


def _model_predictions(splits: dict[str, pd.DataFrame], seed: int) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, float]]]:
    train = splits["train"]
    sector_key = train["Base station"].astype(str) + "/" + train["Sector"].astype(str)
    sector_medians = train.assign(_key=sector_key).groupby("_key")["target"].median().to_dict()
    global_median = float(train["target"].median())
    def median_for(data: pd.DataFrame) -> np.ndarray:
        keys = data["Base station"].astype(str) + "/" + data["Sector"].astype(str)
        return np.asarray([sector_medians.get(key, global_median) for key in keys], dtype=float)
    results: dict[str, dict[str, np.ndarray]] = {}
    all_names = ("train", "validation", "calibration", "test")
    median_preds = {name: median_for(split) for name, split in splits.items()}
    results["sector_median"] = median_preds
    timings: dict[str, dict[str, float]] = {"sector_median": {"fit_seconds": 0.0, "test_predict_seconds_per_sample": 0.0}}
    for name, column in (("persistence", "observed_at_issue"), ("seasonal_persistence", "lag_1440m"), ("rolling_mean", "rolling_mean_4")):
        started = time.perf_counter()
        results[name] = {part: np.where(np.isfinite(split[column].to_numpy(dtype=float)),
                                         split[column].to_numpy(dtype=float), median_preds[part])
                         for part, split in splits.items()}
        timings[name] = {"fit_seconds": 0.0,
                         "test_predict_seconds_per_sample": (time.perf_counter() - started) / max(1, len(splits["test"]))}
    x_train = train.loc[:, FEATURE_COLUMNS]
    y_train = train["target"].to_numpy(dtype=float)
    regressors = {
        "ridge_autoregression": make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge(alpha=10.0)),
        "hist_gradient_boosting": make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
            HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, learning_rate=0.08,
                                          l2_regularization=1.0, random_state=seed, early_stopping=False)),
    }
    for model_name, model in regressors.items():
        fit_started = time.perf_counter()
        model.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - fit_started
        results[model_name] = {}
        test_started = time.perf_counter()
        results[model_name]["test"] = np.asarray(model.predict(splits["test"].loc[:, FEATURE_COLUMNS]), dtype=float)
        predict_seconds = time.perf_counter() - test_started
        for part in ("train", "validation", "calibration"):
            results[model_name][part] = np.asarray(model.predict(splits[part].loc[:, FEATURE_COLUMNS]), dtype=float)
        timings[model_name] = {"fit_seconds": fit_seconds,
                               "test_predict_seconds_per_sample": predict_seconds / max(1, len(splits["test"]))}
    assert set(results) == {"sector_median", "persistence", "seasonal_persistence", "rolling_mean",
                            "ridge_autoregression", "hist_gradient_boosting"}
    assert all(len(predictions[name]) == len(splits[name]) for predictions in results.values() for name in all_names)
    return results, timings


def _interval_summary(calibration: pd.DataFrame, calibration_prediction: np.ndarray,
                      test: pd.DataFrame, test_prediction: np.ndarray, coverage: float = 0.8) -> dict[str, object]:
    cal_residual = np.abs(calibration["target"].to_numpy(dtype=float) - calibration_prediction)
    cal = pd.DataFrame({"block": pd.to_datetime(calibration["timestamp"], utc=True).dt.strftime("%Y-%m-%d"),
                        "residual": cal_residual})
    daily_max = cal.groupby("block")["residual"].max().to_numpy(dtype=float)
    rank = ceil((len(daily_max) + 1) * coverage)
    radius = float(np.partition(daily_max, rank - 1)[rank - 1]) if rank <= len(daily_max) else float("inf")
    if not np.isfinite(radius):
        return {"nominal_coverage": coverage, "interval_calibration_blocks": int(len(daily_max)),
                "interval_radius": None, "interval_coverage": None, "high_load_interval_coverage": None,
                "mean_interval_width": None, "test_block_coverage": None,
                "method": "finite-sample rank of daily maximum absolute calibration residuals; no IID guarantee"}
    actual = test["target"].to_numpy(dtype=float)
    covered = np.abs(actual - test_prediction) <= radius
    high = actual >= 80.0
    blocks = pd.to_datetime(test["timestamp"], utc=True).dt.strftime("%Y-%m-%d").to_numpy()
    block_cover = [bool(np.all(covered[blocks == block])) for block in np.unique(blocks)]
    return {"nominal_coverage": coverage, "interval_calibration_blocks": int(len(daily_max)),
            "interval_radius": radius, "interval_coverage": float(np.mean(covered)),
            "high_load_interval_coverage": float(np.mean(covered[high])) if high.any() else None,
            "mean_interval_width": float(2 * radius), "test_block_coverage": float(np.mean(block_cover)),
            "method": "finite-sample rank of daily maximum absolute calibration residuals; no IID guarantee"}


def evaluate_forecasts(cases: pd.DataFrame, seed: int = 42) -> dict[str, object]:
    """Fit six baselines on training data and evaluate common future cases."""
    splits = chronological_split(cases)
    predictions, timings = _model_predictions(splits, seed)
    test = splits["test"].reset_index(drop=True)
    persistence_error = np.abs(test["target"].to_numpy(dtype=float) - predictions["persistence"]["test"])
    station_week = pd.to_datetime(test["timestamp"], utc=True).dt.strftime("%G-W%V")
    train_issue_values = splits["train"]["observed_at_issue"].dropna().to_numpy(dtype=float)
    load_edges = np.unique(np.quantile(train_issue_values, [0.25, 0.5, 0.75])) if len(train_issue_values) else np.asarray([])
    test_issue_values = test["observed_at_issue"].to_numpy(dtype=float)
    load_bucket = np.full(len(test), "missing", dtype=object)
    finite_issue = np.isfinite(test_issue_values)
    if len(load_edges):
        load_bucket[finite_issue] = np.asarray([f"q{int(i)+1}" for i in np.digitize(test_issue_values[finite_issue], load_edges, right=True)])
    horizon = int(test["horizon_steps"].iloc[0])
    model_results: dict[str, dict[str, object]] = {}
    for model_name, pred in predictions.items():
        errors = np.abs(test["target"].to_numpy(dtype=float) - pred["test"])
        detail = pd.DataFrame({"Base station": test["Base station"].astype(str), "Sector": test["Sector"],
                               "week": station_week, "error": errors,
                               "difference": errors - persistence_error})
        sector_mean = detail.groupby(["Base station", "Sector"], sort=False)["error"].mean()
        station_mean = detail.groupby("Base station", sort=False)["error"].mean()
        load_errors = {str(bucket): {"test_pairs": int(mask.sum()), "mae": float(np.mean(errors[mask]))}
                       for bucket in np.unique(load_bucket) if (mask := load_bucket == bucket).any()}
        calibration_interval = _interval_summary(splits["calibration"], predictions[model_name]["calibration"],
                                                 test, pred["test"])
        model_results[model_name] = {
            "test_pairs": int(len(test)), "mae_observation_weighted": float(np.mean(errors)),
            "rmse_observation_weighted": float(np.sqrt(np.mean((test["target"].to_numpy(dtype=float) - pred["test"]) ** 2))),
            "median_absolute_error": float(np.median(errors)), "sector_macro_mae": float(sector_mean.mean()),
            "station_macro_mae": float(station_mean.mean()),
            "skill_vs_persistence": float(1 - np.mean(errors) / max(float(np.mean(persistence_error)), 1e-12)),
            "base_station_cluster_95pct_ci_paired_mae_difference_vs_persistence": _station_bootstrap(detail, seed),
            "shared_week_block_95pct_ci_paired_mae_difference_vs_persistence": _weekly_block_bootstrap(detail, seed + 1),
            **timings[model_name],
            "high_load_test_pairs": int((test["target"].to_numpy(dtype=float) >= 80).sum()),
            "mae_by_issuance_utilization_quartile": load_errors,
            **{key: value for key, value in calibration_interval.items()},
        }
    return {"horizon": f"{horizon * 15}min", "horizon_steps": horizon, "test_pairs": int(len(test)),
            "independent_stations": int(test["Base station"].nunique()), "test_weeks": int(station_week.nunique()),
            "splits": {name: {"rows": int(len(split)), "first_issue": split["timestamp"].min().isoformat(),
                              "last_issue": split["timestamp"].max().isoformat()} for name, split in splits.items()},
            "validation_rows_used_for_model_fit": 0,
            "protocol": {"test_predictions_used_for_interval_fit": False,
                         "interval_fit_partition": "calibration", "validation_used_for_tuning": False},
            "models": model_results,
            "uncertainty_note": "Intervals use maxima of daily calibration-block absolute residuals; adjacent days may remain dependent, so coverage summaries are empirical and do not imply a distribution-free time-series guarantee."}


def run_multi_horizon(frame: pd.DataFrame, target: str, seed: int = 42,
                      horizons: Sequence[int] = DEFAULT_HORIZONS) -> dict[str, object]:
    results = {}
    for horizon in horizons:
        cases = build_forecast_cases(frame, target, horizons=(horizon,))
        result = evaluate_forecasts(cases, seed + int(horizon))
        results[result["horizon"]] = result
    return {"target": target, "target_units": "%" if "utilization" in target.casefold() else "source-defined",
            "horizons": results, "protocol": {"issuance_features_are_causal": True,
                "test_predictions_used_for_interval_fit": False, "partition_fractions": {"train": 0.6,
                    "validation": 0.1, "calibration": 0.1, "test": 0.2},
                "models": ["persistence", "sector_median", "seasonal_persistence", "rolling_mean",
                           "ridge_autoregression", "hist_gradient_boosting"],
                "historical_lags_minutes": [0, 15, 30, 45, 60, 1440], "time_features_available_at_issue_only": True,
                "thresholds": {"high_utilization_percent": 80.0}}}
