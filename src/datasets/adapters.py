"""Source-neutral records and a conservative TeleLogs JSON adapter."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class DatasetRecord:
    features: dict[str, Any]
    labels: tuple[str, ...]
    split: str
    provenance: str
    raw: dict[str, Any]


class DatasetAdapter(Protocol):
    def load(self) -> dict[str, list[DatasetRecord]]: ...


class TeleLogsAdapter:
    """Read an authorized local TeleLogs export without collapsing multi-cause labels.

    Expected upstream splits are ``train.json`` and ``test.json``. Raw rows are
    retained because upstream field layouts can evolve and include nested/time-series data.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def load(self) -> dict[str, list[DatasetRecord]]:
        result: dict[str, list[DatasetRecord]] = {}
        for split in ("train", "test"):
            path = self.root / f"{split}.json"
            if not path.exists():
                continue
            rows = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(rows, list):
                raise ValueError(f"{path} must contain a JSON array")
            result[split] = [self._record(row, split) for row in rows]
        if not result:
            raise FileNotFoundError(f"No TeleLogs train.json or test.json found in {self.root}")
        return result

    @staticmethod
    def _record(row: dict[str, Any], split: str) -> DatasetRecord:
        if not isinstance(row, dict):
            raise ValueError("each TeleLogs row must be a JSON object")
        causes = row.get("root_causes", row.get("root_cause", row.get("causes", ())))
        if isinstance(causes, str):
            labels = (causes,)
        elif isinstance(causes, list):
            labels = tuple(str(cause) for cause in causes)
        elif causes in (None, ()):
            labels = ()
        else:
            raise ValueError("root cause field must be a string or list; refusing lossy coercion")
        features = {key: value for key, value in row.items() if key not in {"root_causes", "root_cause", "causes"}}
        return DatasetRecord(features, labels, split, "external:netop/TeleLogs", row)
