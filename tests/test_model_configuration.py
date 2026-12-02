import json

import pytest

from src.utils.model_config import ModelConfigurationError, resolve_model_configuration


def test_adapter_mode_rejects_a_base_model_that_differs_from_adapter_metadata(tmp_path):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen2.5-3B-Instruct"}), encoding="utf-8"
    )

    with pytest.raises(ModelConfigurationError, match="expects"):
        resolve_model_configuration("Qwen/Qwen2.5-1.5B-Instruct", adapter_dir, "adapter")


def test_base_mode_does_not_require_an_adapter():
    config = resolve_model_configuration("Qwen/Qwen2.5-3B-Instruct", None, "base")

    assert config.adapter_path is None
    assert config.mode == "base"
