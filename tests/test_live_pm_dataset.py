import pandas as pd
import pytest

from src.datasets.live_pm import md5_file, read_live_pm_csv, verify_dataset_archive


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


def test_live_pm_reader_reports_invalid_kpis_as_missing_and_preserves_zero(tmp_path):
    path = tmp_path / "pm.csv"
    pd.DataFrame({"Base station": ["Site 1", "Site 1"], "Sector": [1, 1],
                  "Timestamp": ["2023-10-08 06:00:00", "2023-10-08 06:15:00"],
                  "5G RB utilization": [float("inf"), 0.0]}).to_csv(path, index=False)

    frame = read_live_pm_csv(path)

    assert pd.isna(frame.loc[0, "5G RB utilization"])
    assert frame.loc[1, "5G RB utilization"] == 0.0
    assert frame.attrs["integrity"]["nonfinite_kpi_values"]["5G RB utilization"] == 1
    assert frame.attrs["integrity"]["zero_semantics"] == "source-defined; zeros retained, not reinterpreted"


@pytest.mark.parametrize("station,sector", [("", 1), ("Site 1", None), ("Site 1", 1.5)])
def test_live_pm_reader_rejects_invalid_entity_keys(tmp_path, station, sector):
    path = tmp_path / "pm.csv"
    pd.DataFrame({"Base station": [station], "Sector": [sector], "Timestamp": ["2023-10-08 06:00:00"],
                  "5G RB utilization": [10.0]}).to_csv(path, index=False)

    with pytest.raises(ValueError):
        read_live_pm_csv(path)


def test_live_pm_reader_rejects_duplicate_entity_timestamps(tmp_path):
    path = tmp_path / "pm.csv"
    pd.DataFrame({"Base station": ["Site 1", "Site 1"], "Sector": [1, 1],
                  "Timestamp": ["2023-10-08 06:00:00", "2023-10-08 06:00:00"],
                  "5G RB utilization": [10.0, 11.0]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="duplicate base station/sector/timestamp"):
        read_live_pm_csv(path)


def test_live_pm_archive_checksum_is_verified(tmp_path):
    archive = tmp_path / "Dataset_01.zip"
    archive.write_bytes(b"small test archive")

    verified = verify_dataset_archive(archive, md5_file(archive))

    assert verified["md5"] == md5_file(archive)
    assert len(verified["sha256"]) == 64
    with pytest.raises(ValueError, match="MD5 mismatch"):
        verify_dataset_archive(archive, "0" * 32)
