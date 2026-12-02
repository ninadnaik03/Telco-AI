"""Correlated synthetic cross-layer episodes for controlled method testing.

The generator is intentionally structural, not calibrated to a particular RAN.
It creates shared, persistent latent demand/radio/transport/compute conditions,
heteroscedastic observations, overlapping symptoms, concurrent causes, and one
held-out capacity-drift scenario. Physical KPI ranges are bounded where shown.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


SCENARIOS: dict[str, tuple[str, ...]] = {
    "healthy": (),
    "coverage": ("coverage",),
    "interference": ("interference",),
    "congestion": ("congestion",),
    "transport_bottleneck": ("transport",),
    "compute_contention": ("compute",),
    "coverage_congestion": ("coverage", "congestion"),
    "interference_transport": ("interference", "transport"),
    "unknown_capacity_drift": ("unknown_capacity_drift",),
}
UNKNOWN_SCENARIOS = frozenset({"unknown_capacity_drift"})
FAULT_LABELS = ("coverage", "interference", "congestion", "transport", "compute")
FEATURES = ("traffic_demand", "sinr_db", "cqi_index", "bler_pct", "prb_utilization_pct",
            "throughput_mbps", "latency_ms", "queue_occupancy", "retransmission_rate_pct",
            "radio_capacity", "transport_capacity", "compute_availability", "mobility_index")


def _ar1(rng: np.random.Generator, steps: int, mean: float, scale: float, rho: float) -> np.ndarray:
    result = np.empty(steps, dtype=float)
    result[0] = mean + rng.normal(0, scale)
    noise_scale = scale * np.sqrt(1 - rho**2)
    for index in range(1, steps):
        result[index] = mean + rho * (result[index - 1] - mean) + rng.normal(0, noise_scale)
    return result


def generate_episodes(n_episodes: int = 900, steps: int = 64, seed: int = 42,
                      scenario_names: Sequence[str] | None = None) -> pd.DataFrame:
    """Create reproducible temporally correlated, multi-KPI scenarios."""
    if n_episodes < 1 or steps < 4:
        raise ValueError("n_episodes must be positive and steps must be at least four")
    names = tuple(scenario_names or SCENARIOS)
    unknown = set(names).difference(SCENARIOS)
    if unknown:
        raise ValueError(f"unknown scenario names: {sorted(unknown)}")
    if not names:
        raise ValueError("at least one scenario is required")
    rng = np.random.default_rng(seed)
    scenario_ids = rng.choice(names, size=n_episodes, replace=True)
    rows: list[dict[str, object]] = []
    for episode_index, scenario in enumerate(scenario_ids):
        labels = SCENARIOS[str(scenario)]
        label_set = set(labels)
        demand_severity = rng.uniform(0.35, 1.15)
        radio_severity = rng.uniform(0.45, 1.2)
        transport_severity = rng.uniform(0.35, 1.15)
        compute_severity = rng.uniform(0.35, 1.1)
        demand_mean = 0.55 + 0.4 * demand_severity * ("congestion" in label_set) + rng.normal(0, 0.28)
        demand = _ar1(rng, steps, demand_mean, 0.32, 0.88)
        signal = _ar1(rng, steps, rng.normal(0, 0.5), 0.38, 0.92) - 1.0 * radio_severity * ("coverage" in label_set)
        interference = _ar1(rng, steps, 0.25 + rng.normal(0, 0.2), 0.30, 0.86) + 0.8 * radio_severity * ("interference" in label_set)
        mobility = np.clip(_ar1(rng, steps, 0.25, 0.2, 0.75), 0, 1)
        transport = _ar1(rng, steps, 1.15 + rng.normal(0, 0.2), 0.24, 0.9) - 0.85 * transport_severity * ("transport" in label_set)
        compute = _ar1(rng, steps, 1.0 + rng.normal(0, 0.15), 0.2, 0.88) - 0.65 * compute_severity * ("compute" in label_set)
        if scenario == "unknown_capacity_drift":
            # Held out during model fitting: joint radio and transport degradation.
            signal -= rng.uniform(0.55, 1.15)
            transport -= rng.uniform(0.65, 1.4)
            demand += rng.uniform(0.25, 0.7)
        noise = 0.12 + 0.15 * np.clip(demand, 0, None)
        sinr = 17.0 + 5.0 * signal - 4.6 * interference - 3.0 * mobility + rng.normal(0, noise * 4, steps)
        cqi = np.clip(np.rint((sinr + 3.0) * 0.48 + rng.normal(0, 1.1, steps)), 0, 15)
        bler = 100 / (1 + np.exp(-np.clip(0.45 * (8.0 - sinr) + 0.8 * interference, -20, 20)))
        prb = np.clip(22 + 35 * demand + 8 * interference + 14 * demand_severity * ("congestion" in label_set) + rng.normal(0, 3 + noise * 10, steps), 0, 100)
        radio_capacity = np.clip(1.0 + 0.24 * sinr - 0.26 * interference, 0.1, None)
        transport_capacity = np.clip(1.0 + transport, 0.05, None)
        compute_availability = np.clip(compute, 0.05, 1.4)
        throughput = np.clip(60 * np.minimum(radio_capacity, transport_capacity) * (1 - prb / 130) * compute_availability
                             + rng.normal(0, 1 + noise * 4, steps), 0, None)
        queue = np.clip(5 + 17 * np.maximum(demand - transport_capacity, 0)
                        + 12 * np.maximum(demand - radio_capacity, 0) + rng.normal(0, 1 + noise * 5, steps), 0, None)
        latency = np.clip(12 + 7 * queue + 15 * np.maximum(demand - compute_availability, 0)
                          + rng.normal(0, 2 + noise * 8, steps), 1, None)
        retransmission = np.clip(bler + rng.normal(0, 1 + noise * 4, steps), 0, 100)
        for step in range(steps):
            row: dict[str, object] = {"episode_id": f"episode-{episode_index:05d}", "step": step,
                "scenario_id": str(scenario), "fault_labels": labels, "unknown_fault": str(scenario) in UNKNOWN_SCENARIOS,
                "timestamp": pd.Timestamp("2026-01-01T00:00:00Z") + pd.Timedelta(minutes=15 * step)}
            values = (demand[step], sinr[step], cqi[step], bler[step], prb[step], throughput[step], latency[step],
                      queue[step], retransmission[step], radio_capacity[step], transport_capacity[step],
                      compute_availability[step], mobility[step])
            row.update(dict(zip(FEATURES, map(float, values), strict=True)))
            rows.append(row)
    return pd.DataFrame(rows)


def split_episode_ids(data: pd.DataFrame, seed: int = 42, train_fraction: float = 0.6,
                      validation_fraction: float = 0.1, calibration_fraction: float = 0.1) -> dict[str, set[str]]:
    """Split by whole episode; unknown scenario categories are test-only."""
    required = {"episode_id", "scenario_id", "unknown_fault"}
    if required.difference(data.columns):
        raise ValueError(f"episode data is missing columns: {sorted(required.difference(data.columns))}")
    if any(not 0 < v < 1 for v in (train_fraction, validation_fraction, calibration_fraction)) or train_fraction + validation_fraction + calibration_fraction >= 1:
        raise ValueError("split fractions must be positive and sum to less than one")
    episodes = data[["episode_id", "scenario_id", "unknown_fault"]].drop_duplicates()
    if episodes["episode_id"].duplicated().any():
        raise ValueError("each episode_id must map to one scenario and unknown status")
    rng = np.random.default_rng(seed)
    split: dict[str, set[str]] = {name: set() for name in ("train", "validation", "calibration", "test")}
    for _scenario, group in episodes.groupby("scenario_id", sort=True):
        ids = group["episode_id"].astype(str).to_numpy().copy()
        rng.shuffle(ids)
        if bool(group["unknown_fault"].iloc[0]):
            split["test"].update(ids)
            continue
        n = len(ids)
        train_end = max(1, int(n * train_fraction))
        validation_end = min(n - 2, train_end + max(1, int(n * validation_fraction)))
        calibration_end = min(n - 1, validation_end + max(1, int(n * calibration_fraction)))
        if n < 4:
            split["train"].update(ids)
            continue
        split["train"].update(ids[:train_end])
        split["validation"].update(ids[train_end:validation_end])
        split["calibration"].update(ids[validation_end:calibration_end])
        split["test"].update(ids[calibration_end:])
    return split
