from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


class ModelConfigurationError(ValueError):
    """Raised when inference mode and adapter metadata are incompatible."""


@dataclass(frozen=True)
class ModelConfiguration:
    base_model: str
    adapter_path: Path | None
    mode: str


def resolve_model_configuration(base_model: str, adapter_path: str | Path | None, mode: str) -> ModelConfiguration:
    if mode not in {"base", "adapter"}:
        raise ModelConfigurationError("mode must be 'base' or 'adapter'")
    if mode == "base":
        return ModelConfiguration(base_model=base_model, adapter_path=None, mode=mode)
    if adapter_path is None:
        raise ModelConfigurationError("adapter mode requires ADAPTER_PATH")
    path = Path(adapter_path)
    config_path = path / "adapter_config.json"
    if not config_path.is_file():
        raise ModelConfigurationError(f"adapter configuration not found: {config_path}")
    metadata = json.loads(config_path.read_text(encoding="utf-8"))
    expected_base = metadata.get("base_model_name_or_path")
    if expected_base != base_model:
        raise ModelConfigurationError(f"adapter expects '{expected_base}', not '{base_model}'")
    return ModelConfiguration(base_model=base_model, adapter_path=path, mode=mode)
