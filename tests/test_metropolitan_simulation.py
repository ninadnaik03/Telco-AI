import numpy as np
import pytest

from src.simulator.live_network import SimulationConfig
from src.simulator.metropolitan import MetropolitanNetworkSimulator, tile_bounds


def test_metropolitan_sites_are_sourced_and_simulation_advances():
    simulator = MetropolitanNetworkSimulator(SimulationConfig(seed=42, users=120))
    before = simulator.snapshot()
    assert len(before["base_stations"]) == 31
    assert len(before["sectors"]) == 93
    assert {site["district"] for site in before["base_stations"]} >= {
        "Thane", "Vashi", "Panvel", "Neral", "Matheran", "Karjat"}
    assert before["base_stations"][22]["district"] == "Kharghar"
    assert all(site["location_provenance"] == "hypothetical_site_at_sourced_district_anchor"
               for site in before["base_stations"])
    after = simulator.step()
    assert after["tick"] == 1
    assert after["users"][0]["longitude"] != before["users"][0]["longitude"]
    assert all(np.isfinite(cell["mean_sinr_db"]) for cell in after["sectors"])


def test_risky_neighbor_offload_changes_real_associations_and_can_be_reversed():
    simulator = MetropolitanNetworkSimulator(SimulationConfig(seed=42, users=240))
    simulator.set_fault("congestion", site_index=22)
    before = simulator.snapshot()
    simulator.set_parameter("offload_ratio", .3)
    after = simulator.snapshot()
    moved = [index for index, (old, new) in enumerate(zip(before["users"], after["users"]))
             if old["associated_sector_id"] != new["associated_sector_id"]]
    assert after["summary"]["offloaded_users"] == len(moved) > 0
    simulator.set_parameter("offload_ratio", 0)
    assert [user["associated_sector_id"] for user in simulator.snapshot()["users"]] == [
        user["associated_sector_id"] for user in before["users"]]


def test_adjacent_rf_tiles_share_numerical_samples_without_alpha_seams():
    simulator = MetropolitanNetworkSimulator(SimulationConfig(seed=7, users=90))
    left = simulator.heatmap("sinr_db", 32, tile_bounds(4, 4))
    right = simulator.heatmap("sinr_db", 32, tile_bounds(5, 4))
    assert left["bounds"]["east"] == pytest.approx(right["bounds"]["west"])
    left_values = np.asarray(left["values"]).reshape(32, 32)
    right_values = np.asarray(right["values"]).reshape(32, 32)
    np.testing.assert_allclose(left_values[:, -1], right_values[:, 0], atol=1e-3)
    left_alpha = np.asarray(left["display_alpha"]).reshape(32, 32)
    right_alpha = np.asarray(right["display_alpha"]).reshape(32, 32)
    np.testing.assert_array_equal(left_alpha[:, -1], right_alpha[:, 0])
    assert max(left["display_alpha"]) > 0
    with pytest.raises(ValueError):
        tile_bounds(10, 0)


def test_metro_mask_hides_unmodeled_domain_without_changing_values():
    simulator = MetropolitanNetworkSimulator(SimulationConfig(seed=11, users=60))
    layer = simulator.heatmap("received_power_dbm", 32)
    assert layer["display_alpha"][0] == 0
    assert len(layer["values"]) == len(layer["display_alpha"])
    unchanged = layer["values"]
    simulator.set_parameter("traffic_multiplier", 2.0)
    assert simulator.heatmap("received_power_dbm", 32)["values"] == unchanged


def test_neral_and_matheran_have_modeled_visible_rf():
    simulator = MetropolitanNetworkSimulator(SimulationConfig(seed=7, users=60))
    sites = {item["district"]: item for item in simulator.snapshot()["base_stations"]}
    for name in ("Neral", "Matheran"):
        site = sites[name]
        longitude, latitude = site["longitude"], site["latitude"]
        bounds = {"west": longitude - .01, "east": longitude + .01,
                  "south": latitude - .01, "north": latitude + .01}
        layer = simulator.heatmap("sinr_db", 32, bounds)
        assert max(layer["display_alpha"]) > 0
        assert np.isfinite(layer["values"]).all()
