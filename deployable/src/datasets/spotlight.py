"""Reader for the public SpotLight repository sample (radio/platform KPI CSVs)."""
from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SpotlightSample:
    observations: pd.DataFrame
    label_intervals: pd.DataFrame
    metadata: dict[str, object]


def _read_measurements(path: Path, prefix: str) -> tuple[pd.DataFrame, dict[str, object]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, low_memory=False)
    timestamp_column = next((column for column in frame.columns if str(column).casefold() == "timestamp"), None)
    if timestamp_column is None:
        raise ValueError(f"{path.name} has no timestamp column")
    original_count = len(frame)
    frame["timestamp"] = pd.to_datetime(frame[timestamp_column], utc=True, errors="coerce")
    if timestamp_column != "timestamp":
        frame = frame.drop(columns=[timestamp_column])
    frame = frame.loc[frame["timestamp"].notna()].copy()
    frame = frame.drop(columns=[column for column in frame.columns if str(column).startswith("Unnamed:")], errors="ignore")
    renames = {column: f"{prefix}__{column}" for column in frame.columns if column != "timestamp"}
    frame = frame.rename(columns=renames).sort_values("timestamp", kind="stable")
    return frame, {"rows": original_count, "valid_timestamps": len(frame), "columns": len(frame.columns) - 1}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_spotlight_sample(root: str | Path, alignment_tolerance: str | pd.Timedelta = "500ms",
                          alignment_method: str = "nearest") -> SpotlightSample:
    """Join public sample KPIs and apply source label intervals.

    Labels in the upstream sample encode anomaly time intervals only. This adapter
    does not infer or synthesize platform/radio/network anomaly subtypes. ``nearest``
    supports retrospective analysis; ``backward`` is causal for online replay.
    """
    root = Path(root)
    tolerance = pd.Timedelta(alignment_tolerance)
    if pd.isna(tolerance) or tolerance < pd.Timedelta(0):
        raise ValueError("alignment_tolerance must be finite and non-negative")
    if alignment_method not in {"nearest", "backward"}:
        raise ValueError("alignment_method must be 'nearest' or 'backward'")
    radio, radio_stats = _read_measurements(root / "radio.csv", "radio")
    platform, platform_stats = _read_measurements(root / "platform.csv", "platform")
    radio["radio_source_timestamp"] = radio["timestamp"]
    platform = platform.rename(columns={"timestamp": "platform_source_timestamp"})
    labels_path = root / "label"
    if not labels_path.is_file():
        raise FileNotFoundError(labels_path)
    intervals = pd.read_csv(labels_path, header=None)
    if intervals.shape[1] != 2 or intervals.empty:
        raise ValueError("SpotLight label file must contain start/end timestamp pairs")
    intervals.columns = ["start_epoch_ns", "end_epoch_ns"]
    for column in intervals:
        intervals[column] = pd.to_numeric(intervals[column], errors="coerce")
    if intervals.isna().any().any() or not np.isfinite(intervals.to_numpy(dtype=float)).all():
        raise ValueError("SpotLight label interval timestamps must be finite epoch nanoseconds")
    intervals["start_epoch_ns"] = intervals["start_epoch_ns"].astype("int64")
    intervals["end_epoch_ns"] = intervals["end_epoch_ns"].astype("int64")
    if (intervals["end_epoch_ns"] < intervals["start_epoch_ns"]).any():
        raise ValueError("SpotLight label interval end precedes start")
    intervals["start"] = pd.to_datetime(intervals["start_epoch_ns"], unit="ns", utc=True)
    intervals["end"] = pd.to_datetime(intervals["end_epoch_ns"], unit="ns", utc=True)

    joined = pd.merge_asof(radio.sort_values("timestamp"), platform.sort_values("platform_source_timestamp"),
                           left_on="timestamp", right_on="platform_source_timestamp",
                           direction=alignment_method, tolerance=tolerance)
    offset = (joined["platform_source_timestamp"] - joined["radio_source_timestamp"]) / pd.Timedelta(milliseconds=1)
    joined["alignment_offset_ms"] = offset
    joined["platform_age_seconds"] = -offset / 1000
    joined["platform_missing"] = joined["platform_source_timestamp"].isna()
    joined["alignment_method"] = alignment_method
    time_ns = joined["timestamp"].dt.as_unit("ns").astype("int64").to_numpy()
    positive = np.zeros(len(joined), dtype=bool)
    for start, end in intervals[["start_epoch_ns", "end_epoch_ns"]].itertuples(index=False, name=None):
        positive |= (time_ns >= start) & (time_ns <= end)
    joined["scenario_id"] = "spotlight-public-sample"
    joined["anomaly_window"] = positive
    try:
        revision = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                                  text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        revision = "unknown"
    metadata: dict[str, object] = {
        "source": "SpotLight public sample",
        "source_url": "https://github.com/netsys-edinburgh/SpotLight",
        "source_revision": revision,
        "accessed_at": datetime.now(timezone.utc).isoformat(),
        "data_license": "No explicit license file found in source repository; attribution required; raw records not redistributed.",
        "radio": radio_stats,
        "platform": platform_stats,
        "label_intervals": len(intervals),
        "labeled_radio_rows": int(positive.sum()),
        "aligned_platform_rows": int(joined[[c for c in joined if c.startswith("platform__")]].notna().any(axis=1).sum()),
        "alignment_tolerance": str(tolerance),
        "alignment_method": alignment_method,
        "label_semantics": "timestamp interval; anomaly subtype not asserted",
        "checksums_sha256": {name: _file_sha256(root / name) for name in ("radio.csv", "platform.csv", "label")},
        "limitations": ["Sample represents one anomaly scenario; no statistically meaningful category comparison.",
                        "Nearest-time alignment is an adapter choice; original asynchronous timestamps are retained.",
                        "The sample label file provides anomaly intervals, not cause-specific labels."],
    }
    return SpotlightSample(joined, intervals, metadata)
