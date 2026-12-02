import pandas as pd

from src.datasets.spotlight import load_spotlight_sample


def test_spotlight_adapter_aligns_cross_layer_rows_and_source_intervals(tmp_path):
    base = pd.Timestamp("2024-02-15T05:30:00Z")
    radio = pd.DataFrame({"timestamp": [base.isoformat(), (base + pd.Timedelta(seconds=1)).isoformat()],
                          "l1_avg_mcs": [10.0, 4.0]})
    platform = pd.DataFrame({"timestamp": [(base + pd.Timedelta(milliseconds=100)).isoformat(),
                                            (base + pd.Timedelta(seconds=1, milliseconds=100)).isoformat()],
                             "cpu_mean": [0.4, 0.9]})
    radio.to_csv(tmp_path / "radio.csv", index=False)
    platform.to_csv(tmp_path / "platform.csv", index=False)
    start = int((base + pd.Timedelta(milliseconds=900)).timestamp() * 1e9)
    end = int((base + pd.Timedelta(seconds=1, milliseconds=400)).timestamp() * 1e9)
    (tmp_path / "label").write_text(f"{start},{end}\n", encoding="utf-8")

    sample = load_spotlight_sample(tmp_path, alignment_tolerance="300ms")

    assert len(sample.observations) == 2
    assert sample.observations["radio__l1_avg_mcs"].tolist() == [10.0, 4.0]
    assert sample.observations["platform__cpu_mean"].tolist() == [0.4, 0.9]
    assert sample.observations["anomaly_window"].tolist() == [False, True]
    assert sample.metadata["source"] == "SpotLight public sample"
    assert sample.metadata["label_semantics"] == "timestamp interval; anomaly subtype not asserted"
