import numpy as np
import pytest

from src.simulator.live_network import (
    LiveNetworkSimulator,
    SimulationConfig,
    calculate_sinr_db,
    dbm_to_mw,
    mw_to_dbm,
    umi_street_canyon_pathloss_db,
)


def test_link_budget_helpers_validate_units_and_match_reference_values():
    assert umi_street_canyon_pathloss_db(100.0, 3.5, los=True) == pytest.approx(85.28, abs=0.1)
    assert umi_street_canyon_pathloss_db(100.0, 3.5, los=False) > umi_street_canyon_pathloss_db(100.0, 3.5, los=True)
    assert mw_to_dbm(dbm_to_mw(-95.0)) == pytest.approx(-95.0)
    assert calculate_sinr_db(1e-9, 1e-11, 1e-12) > calculate_sinr_db(1e-9, 1e-10, 1e-12)
    with pytest.raises(ValueError):
        umi_street_canyon_pathloss_db(float("nan"), 3.5)
    with pytest.raises(ValueError):
        dbm_to_mw(float("inf"))


def test_los_breakpoint_formula_matches_reference_and_grid_is_user_count_independent():
    distance, frequency, bs_height, ue_height = 1500.0, 3.5, 10.0, 1.5
    breakpoint = 2 * np.pi * bs_height * ue_height * frequency * 1e9 / 3e8
    d3d = np.hypot(distance, bs_height - ue_height)
    expected = (32.4 + 40 * np.log10(d3d) + 20 * np.log10(frequency)
                - 9.5 * np.log10(breakpoint**2 + (bs_height - ue_height)**2))
    assert umi_street_canyon_pathloss_db(distance, frequency, los=True) == pytest.approx(expected)

    grid_a = LiveNetworkSimulator(SimulationConfig(seed=22, users=9, heatmap_rows=3, heatmap_cols=3))
    grid_b = LiveNetworkSimulator(SimulationConfig(seed=22, users=10, heatmap_rows=3, heatmap_cols=3))
    assert grid_a.heatmap("sinr_db")["values"] == grid_b.heatmap("sinr_db")["values"]


def test_simulator_state_is_deterministic_and_excludes_ground_truth():
    left = LiveNetworkSimulator(SimulationConfig(seed=19, users=18, heatmap_rows=5, heatmap_cols=7))
    right = LiveNetworkSimulator(SimulationConfig(seed=19, users=18, heatmap_rows=5, heatmap_cols=7))
    left.step()
    right.step()
    a, b = left.snapshot(), right.snapshot()
    assert a == b
    assert len(a["base_stations"]) == 3
    assert len(a["users"]) == 18
    assert "ground_truth" not in str(a).lower()
    assert "active_fault" not in a
    assert np.isfinite([user["sinr_db"] for user in a["users"]]).all()


def test_distance_and_interference_change_radio_measurements_physically():
    close = umi_street_canyon_pathloss_db(50.0, 3.5)
    far = umi_street_canyon_pathloss_db(200.0, 3.5)
    assert far > close
    low_interference = calculate_sinr_db(1e-9, 1e-11, 1e-12)
    high_interference = calculate_sinr_db(1e-9, 1e-9, 1e-12)
    assert high_interference < low_interference


def test_congestion_increases_resource_pressure_and_transport_caps_throughput():
    config = SimulationConfig(seed=7, users=48, heatmap_rows=5, heatmap_cols=5)
    baseline = LiveNetworkSimulator(config).snapshot()
    congested = LiveNetworkSimulator(config)
    congested.set_fault("congestion")
    congestion_state = congested.snapshot()
    assert congestion_state["summary"]["mean_prb_utilization_pct"] > baseline["summary"]["mean_prb_utilization_pct"]

    normal_transport = LiveNetworkSimulator(config).snapshot()
    restricted = LiveNetworkSimulator(config)
    restricted.set_fault("transport_bottleneck")
    restricted_state = restricted.snapshot()
    assert restricted_state["summary"]["mean_delivered_throughput_mbps"] < normal_transport["summary"]["mean_delivered_throughput_mbps"]


def test_concurrent_faults_are_combined_and_clearable():
    simulator = LiveNetworkSimulator(SimulationConfig(seed=11, users=48, heatmap_rows=5, heatmap_cols=5))
    simulator.set_faults(("congestion", "transport_bottleneck"), site_index=1)
    combined = simulator.snapshot()
    simulator.set_faults(())
    baseline = simulator.snapshot()
    assert combined["summary"]["mean_prb_utilization_pct"] > baseline["summary"]["mean_prb_utilization_pct"]
    combined_site = sum(cell["estimated_throughput_mbps"] for cell in combined["sectors"] if cell["site_id"] == "MUM-V02")
    baseline_site = sum(cell["estimated_throughput_mbps"] for cell in baseline["sectors"] if cell["site_id"] == "MUM-V02")
    assert combined_site < baseline_site


def test_fault_controls_and_heatmaps_are_validated_and_computed():
    simulator = LiveNetworkSimulator(SimulationConfig(seed=3, users=12, heatmap_rows=5, heatmap_cols=7))
    with pytest.raises(ValueError):
        simulator.set_fault("invented-fault")
    layer = simulator.heatmap("sinr_db")
    assert layer["unit"] == "dB"
    assert layer["rows"] == 5 and layer["columns"] == 7
    assert len(layer["values"]) == 35
    assert all(np.isfinite(value) for value in layer["values"])
    assert layer["source"] == "computed_from_simulator_link_budget"
    with pytest.raises(ValueError):
        simulator.heatmap("unknown_metric")


def test_invalid_simulation_configuration_is_rejected():
    with pytest.raises(ValueError):
        SimulationConfig(users=0)
    with pytest.raises(ValueError):
        SimulationConfig(carrier_frequency_ghz=-3.5)


def test_live_parameter_changes_preserve_session_and_radio_power_semantics():
    simulator = LiveNetworkSimulator(SimulationConfig(seed=27, users=24))
    before = simulator.snapshot()
    power = simulator.heatmap("received_power_dbm", 64)["values"]
    simulator.set_parameter("traffic_multiplier", 2.0)
    after = simulator.snapshot()
    assert after["tick"] == before["tick"]
    assert after["users"] != before["users"]
    assert simulator.heatmap("received_power_dbm", 64)["values"] == power
    simulator.set_parameter("power_offset_db", 3.0)
    raised = simulator.heatmap("received_power_dbm", 64)["values"]
    assert np.asarray(raised) == pytest.approx(np.asarray(power) + 3.0, abs=1e-4)
    for name, value in (("traffic_multiplier", 10.0), ("power_offset_db", float("nan")),
                        ("unsupported", 1.0)):
        with pytest.raises(ValueError):
            simulator.set_parameter(name, value)


def test_sourced_building_mask_changes_obstructed_links():
    from src.simulator.building_obstruction import building_height_grid, obstruction_attenuation_db
    from src.simulator.live_network import GEOGRAPHIC_BOUNDS, LiveNetworkSimulator

    grid = building_height_grid()
    assert grid.shape == (512, 512)
    assert grid.max() > 20
    inside = np.unravel_index(np.argmax(grid), grid.shape)
    outside = np.argwhere(grid == 0)[0]
    bounds = GEOGRAPHIC_BOUNDS

    def xy(index):
        row, col = index
        lon = bounds["west"] + col / 511 * (bounds["east"] - bounds["west"])
        lat = bounds["north"] - row / 511 * (bounds["north"] - bounds["south"])
        return LiveNetworkSimulator._latlon_to_xy(np.asarray(lat), np.asarray(lon))

    blocked = xy(inside)
    clear = xy(outside)
    assert np.all(obstruction_attenuation_db(blocked[None, :], np.repeat(blocked[None, :], 9, axis=0)) == 12)
    assert np.all(obstruction_attenuation_db(clear[None, :], np.repeat(clear[None, :], 9, axis=0)) == 0)
