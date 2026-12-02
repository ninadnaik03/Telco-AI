import json

from src.datasets.adapters import TeleLogsAdapter


def test_telelogs_adapter_preserves_multi_cause_labels_and_official_split(tmp_path):
    row = {"symptom": "throughput degradation", "root_causes": ["interference", "handover"],
           "user_plane": {"sinr": [8, 5]}, "network_configuration": {"cell": "c1"}}
    (tmp_path / "train.json").write_text(json.dumps([row]))
    (tmp_path / "test.json").write_text(json.dumps([row]))

    dataset = TeleLogsAdapter(tmp_path).load()

    assert dataset["train"][0].labels == ("interference", "handover")
    assert dataset["test"][0].split == "test"
    assert dataset["test"][0].features["user_plane"]["sinr"] == [8, 5]
