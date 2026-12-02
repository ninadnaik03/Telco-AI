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


def test_spotlight_online_alignment_never_uses_future_platform_observations(tmp_path):
    base = pd.Timestamp("2024-02-15T05:30:00Z")
    pd.DataFrame({"timestamp": [base.isoformat(), (base + pd.Timedelta(seconds=1)).isoformat()],
                  "radio_kpi": [1.0, 2.0]}).to_csv(tmp_path / "radio.csv", index=False)
    pd.DataFrame({"timestamp": [(base + pd.Timedelta(milliseconds=200)).isoformat(),
                                 (base + pd.Timedelta(milliseconds=800)).isoformat()],
                  "cpu": [0.2, 0.8]}).to_csv(tmp_path / "platform.csv", index=False)
    (tmp_path / "label").write_text("0,0\n", encoding="utf-8")

    sample = load_spotlight_sample(tmp_path, alignment_tolerance="500ms", alignment_method="backward")

    rows = sample.observations
    assert pd.isna(rows.loc[0, "platform__cpu"])
    assert rows.loc[1, "platform__cpu"] == 0.8
    assert pd.isna(rows.loc[0, "platform_source_timestamp"])
    assert rows.loc[0, "platform_missing"]
    assert rows["alignment_method"].eq("backward").all()
    matched = rows["platform_source_timestamp"].notna()
    assert (rows.loc[matched, "platform_source_timestamp"] <= rows.loc[matched, "radio_source_timestamp"]).all()


def test_spotlight_backward_alignment_retains_source_times_and_age(tmp_path):
    base = pd.Timestamp("2024-02-15T05:30:00Z")
    pd.DataFrame({"timestamp": [base.isoformat()], "radio_kpi": [1.0]}).to_csv(tmp_path / "radio.csv", index=False)
    pd.DataFrame({"timestamp": [(base - pd.Timedelta(milliseconds=200)).isoformat()], "cpu": [0.2]}).to_csv(tmp_path / "platform.csv", index=False)
    (tmp_path / "label").write_text("0,0\n", encoding="utf-8")

    row = load_spotlight_sample(tmp_path, alignment_tolerance="500ms", alignment_method="backward").observations.iloc[0]

    assert row["radio_source_timestamp"] == base
    assert row["platform_source_timestamp"] == base - pd.Timedelta(milliseconds=200)
    assert row["alignment_offset_ms"] == -200
    assert row["platform_age_seconds"] == 0.2
    assert not row["platform_missing"]
