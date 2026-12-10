"""Reader and unlabeled temporal forecast evaluation for live RAN PM counters."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ("Base station", "Sector", "Timestamp")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def md5_file(path: str | Path) -> str:
    """Return an MD5 checksum for source integrity verification, not security."""
    digest = hashlib.md5()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_dataset_archive(path: str | Path, expected_md5: str) -> dict[str, str]:
    actual = md5_file(path)
    if actual.casefold() != expected_md5.casefold():
        raise ValueError(f"Dataset_01 archive MD5 mismatch: expected {expected_md5}, got {actual}")
    return {"md5": actual, "sha256": sha256_file(path)}


def read_live_pm_csv(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, low_memory=False, dtype={"Base station": "string"})
    missing = set(REQUIRED_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"PM CSV is missing required columns: {sorted(missing)}")
    input_rows = len(frame)
    frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], utc=True, errors="coerce")
    invalid_timestamps = int(frame["Timestamp"].isna().sum())
    frame = frame.dropna(subset=["Timestamp"]).copy()
    station = frame["Base station"].str.strip()
    if station.isna().any() or station.eq("").any():
        raise ValueError("Base station identifiers must be present and non-empty")
    frame["Base station"] = station
    sector = pd.to_numeric(frame["Sector"], errors="coerce")
    sector_values = sector.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(sector_values).all() or not np.equal(sector_values, np.floor(sector_values)).all():
        raise ValueError("Sector identifiers must be finite integers")
    frame["Sector"] = sector.astype("Int64")
    duplicate_keys = frame.duplicated(["Base station", "Sector", "Timestamp"], keep=False)
    if duplicate_keys.any():
        raise ValueError(f"duplicate base station/sector/timestamp keys: {int(duplicate_keys.sum())}")
    nonfinite_counts: dict[str, int] = {}
    zero_counts: dict[str, int] = {}
    for column in frame.columns:
        if column not in REQUIRED_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
            values = frame[column].to_numpy(dtype=float, na_value=np.nan)
            invalid = ~np.isfinite(values) & ~np.isnan(values)
            nonfinite_counts[column] = int(invalid.sum())
            if invalid.any():
                frame.loc[invalid, column] = np.nan
            zero_counts[column] = int((frame[column] == 0).sum())
    frame = frame.sort_values(["Base station", "Sector", "Timestamp"], kind="stable").reset_index(drop=True)
    frame.attrs["integrity"] = {
        "input_rows": input_rows,
        "invalid_timestamp_rows_dropped": invalid_timestamps,
        "invalid_station_identifiers": 0,
        "invalid_sector_identifiers": 0,
        "duplicate_entity_timestamp_keys": 0,
        "nonfinite_kpi_values": nonfinite_counts,
        "zero_values_by_kpi": zero_counts,
        "zero_semantics": "source-defined; zeros retained, not reinterpreted",
        "sort_order": ["Base station", "Sector", "Timestamp"],
    }
    return frame


def _cluster_interval(values: list[float], seed: int = 42, replicates: int = 10000) -> list[float] | None:
    if len(values) < 2:
        return None
    samples = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(samples), size=(replicates, len(samples)))
    means = samples[draws].mean(axis=1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def evaluate_one_step_forecast(frame: pd.DataFrame, target: str, train_fraction: float = 0.8,
                               seed: int = 42) -> dict[str, object]:
    """Paired 15-minute persistence vs train-only sector-median baseline.

    Split each sector chronologically. Metrics only use test rows exactly one
    15-minute interval after the preceding observed row. Confidence intervals
    resample base stations, not correlated 15-minute measurements.
    """
    if target not in frame or not 0.5 <= train_fraction < 1:
        raise ValueError("target must exist and train_fraction must be in [0.5, 1)")
    if frame.empty:
        raise ValueError("PM dataset contains no records")
    actual_parts: list[np.ndarray] = []
    previous_parts: list[np.ndarray] = []
    median_parts: list[np.ndarray] = []
    station_metrics: dict[str, list[tuple[float, float]]] = {}
    for (station, _sector), group in frame.groupby(["Base station", "Sector"], dropna=False, sort=False):
        group = group.sort_values("Timestamp", kind="stable").reset_index(drop=True)
        cut = int(len(group) * train_fraction)
        if cut == 0 or cut >= len(group):
            continue
        values = pd.to_numeric(group[target], errors="coerce")
        previous = values.shift(1)
        gap = group["Timestamp"].diff()
        valid = (np.arange(len(group)) >= cut) & values.notna().to_numpy() & previous.notna().to_numpy() & (gap == pd.Timedelta(minutes=15)).to_numpy()
        if not valid.any():
            continue
        train_median = float(values.iloc[:cut].median())
        if not np.isfinite(train_median):
            continue
        actual = values.to_numpy(dtype=float)[valid]
        persistence = previous.to_numpy(dtype=float)[valid]
        median = np.full(len(actual), train_median)
        actual_parts.append(actual)
        previous_parts.append(persistence)
        median_parts.append(median)
        station_metrics.setdefault(str(station), []).append((float(np.mean(np.abs(actual - persistence))),
                                                              float(np.mean(np.abs(actual - median)))))
    if not actual_parts:
        raise ValueError("no chronological test pairs exactly 15 minutes apart")
    actual = np.concatenate(actual_parts)
    persistence = np.concatenate(previous_parts)
    median = np.concatenate(median_parts)
    station_errors = {station: tuple(np.mean(errors, axis=0)) for station, errors in station_metrics.items()}
    station_persistence = [errors[0] for errors in station_errors.values()]
    station_median = [errors[1] for errors in station_errors.values()]
    station_difference = [a - b for a, b in zip(station_persistence, station_median, strict=True)]
    return {"target": target, "target_units": "%" if "utilization" in target.casefold() else "dataset descriptor units",
        "test_pairs": int(len(actual)), "independent_base_stations": len(station_errors),
        "persistence_mae": float(np.mean(np.abs(actual - persistence))),
        "train_sector_median_mae": float(np.mean(np.abs(actual - median))),
        "base_station_mean_persistence_mae": float(np.mean(station_persistence)),
        "base_station_mean_median_mae": float(np.mean(station_median)),
        "base_station_bootstrap_95pct_ci_mae_difference_persistence_minus_median": _cluster_interval(station_difference, seed)}


def summarize_live_pm(path: str | Path, technology: str) -> tuple[pd.DataFrame, dict[str, object]]:
    path = Path(path)
    frame = read_live_pm_csv(path)
    tech = technology.upper()
    field_technology = {"LTE": "4G", "NR": "5G", "GSM": "2G"}.get(tech, tech)
    target = next((column for column in frame if column.casefold() == f"{field_technology} rb utilization".casefold()), None)
    if target is None:
        raise ValueError(f"no {technology} RB utilization field in {path.name}")
    valid_target = frame[target].dropna()
    stations = frame["Base station"].nunique()
    sectors = frame[["Base station", "Sector"]].drop_duplicates().shape[0]
    summary: dict[str, object] = {"source_file": path.name, "sha256": sha256_file(path), "technology": tech,
        "records": int(len(frame)), "features": len(frame.columns) - 3, "base_stations": int(stations),
        "base_station_sector_pairs": int(sectors), "first_timestamp_utc": frame["Timestamp"].min().isoformat(),
        "last_timestamp_utc": frame["Timestamp"].max().isoformat(), "cadence_documented_minutes": 15,
        "target": target, "target_units": "%", "target_nonmissing": int(valid_target.size),
        "target_missing": int(frame[target].isna().sum()), "target_min": float(valid_target.min()),
        "target_median": float(valid_target.median()), "target_max": float(valid_target.max()),
        "supervised_fault_labels": False, "label_status": "no fault/anomaly ground truth; not used for fault diagnosis",
        "integrity": frame.attrs.get("integrity", {}),
        "forecast": evaluate_one_step_forecast(frame, target)}
    return frame, summary
