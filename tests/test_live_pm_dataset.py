import pandas as pd

from src.datasets.live_pm import read_live_pm_csv


def test_live_pm_reader_preserves_sector_identity_timestamp_and_unlabeled_status(tmp_path):
    path = tmp_path / "pm.csv"
    pd.DataFrame({"Base station": ["Site 1", "Site 1"], "Sector": [1, 1],
                  "Timestamp": ["2023-10-08 06:00:00", "2023-10-08 06:15:00"],
                  "5G RB utilization": [10.0, 12.0]}).to_csv(path, index=False)

    frame = read_live_pm_csv(path)

    assert len(frame) == 2
    assert frame["Timestamp"].dt.tz is not None
    assert frame["Base station"].tolist() == ["Site 1", "Site 1"]
    assert frame["5G RB utilization"].tolist() == [10.0, 12.0]
    assert "fault_label" not in frame.columns
