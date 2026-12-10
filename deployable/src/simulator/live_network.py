"""Deterministic, vectorized virtual RAN for the Telco-AI Live Lab.

This is a simplified outdoor urban link-budget model, not an ns-3/5G-LENA
run, a standards-compliant channel simulator, or a physical Mumbai network.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np


EARTH_RADIUS_M = 6_371_008.8
REFERENCE_LATITUDE = 18.926
REFERENCE_LONGITUDE = 72.826
GEOGRAPHIC_BOUNDS = {"west": 72.806, "south": 18.903, "east": 72.846, "north": 18.949}
SUPPORTED_FAULTS = ("congestion", "coverage_degradation", "increased_interference",
                    "transport_bottleneck", "compute_reduction")
HEATMAP_UNITS = {"received_power_dbm": "dBm", "sinr_db": "dB", "interference_dbm": "dBm",
                 "prb_utilization_pct": "%", "estimated_throughput_mbps": "Mbps"}


def _finite_positive(value: float, name: str) -> float:
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return numeric


def dbm_to_mw(dbm: float | np.ndarray) -> float | np.ndarray:
    """Convert dBm to milliwatts after rejecting nonfinite inputs."""
    values = np.asarray(dbm, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("dBm values must be finite")
    result = np.power(10.0, values / 10.0)
    return float(result) if result.ndim == 0 else result


def mw_to_dbm(mw: float | np.ndarray) -> float | np.ndarray:
    """Convert positive milliwatts to dBm."""
    values = np.asarray(mw, dtype=float)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("mW values must be finite and positive")
    result = 10.0 * np.log10(values)
    return float(result) if result.ndim == 0 else result


def calculate_sinr_db(signal_mw: float, interference_mw: float, noise_mw: float) -> float:
    """Compute SINR in dB; received powers are summed in linear mW."""
    signal = _finite_positive(signal_mw, "signal_mw")
    interference = float(interference_mw)
    noise = _finite_positive(noise_mw, "noise_mw")
    if not math.isfinite(interference) or interference < 0:
        raise ValueError("interference_mw must be finite and non-negative")
    return float(mw_to_dbm(signal / (interference + noise)))


def umi_street_canyon_pathloss_db(distance_m: float | np.ndarray, frequency_ghz: float,
                                  bs_height_m: float = 10.0, ue_height_m: float = 1.5,
                                  los: bool = True) -> float | np.ndarray:
    """Simplified 3GPP TR 38.901 UMi street-canyon path loss.

    Uses the LOS and NLOS equations, with the LOS breakpoint expression. Input
    distance is 2D metres and carrier frequency is GHz. This function enforces
    the 10 m–5 km UMi distance range and height ranges in the cited model.
    Shadow fading and LOS probability are handled by the simulator.
    """
    distance = np.asarray(distance_m, dtype=float)
    frequency = _finite_positive(frequency_ghz, "frequency_ghz")
    bs_height = _finite_positive(bs_height_m, "bs_height_m")
    ue_height = _finite_positive(ue_height_m, "ue_height_m")
    if not np.isfinite(distance).all() or np.any(distance < 10.0) or np.any(distance > 5_000.0):
        raise ValueError("UMi street-canyon distance must be finite and in [10, 5000] metres")
    if not 1.5 <= ue_height <= 22.5 or not math.isclose(bs_height, 10.0):
        raise ValueError("this UMi profile uses hBS=10 m and hUT in [1.5, 22.5] m")
    d3d = np.hypot(distance, bs_height - ue_height)
    pl1 = 32.4 + 21.0 * np.log10(d3d) + 20.0 * math.log10(frequency)
    frequency_hz = frequency * 1e9
    d_bp = 2.0 * math.pi * bs_height * ue_height * frequency_hz / 3e8
    pl2 = (32.4 + 40.0 * np.log10(d3d) + 20.0 * math.log10(frequency)
           - 9.5 * math.log10(d_bp**2 + (bs_height - ue_height)**2))
    los_loss = np.where(distance <= d_bp, pl1, pl2)
    if los:
        result = los_loss
    else:
        nlos_loss = (35.3 * np.log10(d3d) + 22.4 + 21.3 * math.log10(frequency)
                     - 0.3 * (ue_height - 1.5))
        result = np.maximum(los_loss, nlos_loss)
    return float(result) if result.ndim == 0 else result


@dataclass(frozen=True)
class SimulationConfig:
    seed: int = 42
    users: int = 60
    heatmap_rows: int = 13
    heatmap_cols: int = 13
    carrier_frequency_ghz: float = 3.5
    bandwidth_mhz: float = 20.0
    transmit_power_dbm: float = 30.0
    noise_figure_db: float = 7.0
    tick_seconds: float = 1.0
    simulated_seconds_per_tick: float = 1.0
    max_ticks: int = 100_000

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        if isinstance(self.users, bool) or not isinstance(self.users, int) or not 1 <= self.users <= 300:
            raise ValueError("users must be an integer in [1, 300]")
        for name, value in (("heatmap_rows", self.heatmap_rows), ("heatmap_cols", self.heatmap_cols)):
            if isinstance(value, bool) or not isinstance(value, int) or not 3 <= value <= 61:
                raise ValueError(f"{name} must be an integer in [3, 61]")
        for name in ("carrier_frequency_ghz", "bandwidth_mhz", "tick_seconds", "simulated_seconds_per_tick"):
            _finite_positive(getattr(self, name), name)
        if not math.isfinite(self.transmit_power_dbm) or not -20 <= self.transmit_power_dbm <= 60:
            raise ValueError("transmit_power_dbm must be finite and in [-20, 60]")
        if not math.isfinite(self.noise_figure_db) or not 0 <= self.noise_figure_db <= 30:
            raise ValueError("noise_figure_db must be finite and in [0, 30]")
        if isinstance(self.max_ticks, bool) or not isinstance(self.max_ticks, int) or self.max_ticks < 1:
            raise ValueError("max_ticks must be a positive integer")


class LiveNetworkSimulator:
    """One bounded network trajectory; never expose fault names publicly."""

    _SITES = ((-350.0, -100.0, "fictional Nariman Point site"),
              (850.0, 950.0, "fictional Fort site"),
              (-200.0, -1200.0, "fictional Colaba site"))
    _AZIMUTHS = (0.0, 120.0, 240.0)

    def __init__(self, config: SimulationConfig | None = None):
        self.config = config or SimulationConfig()
        self._rng = np.random.default_rng(self.config.seed)
        self.tick = 0
        self._fault_names: frozenset[str] = frozenset()
        self._fault_site = 0
        self.traffic_multiplier = 1.0
        self.power_offset_db = 0.0
        self.transport_capacity_mbps = 60.0
        self.interference_suppression_db = 0.0
        self.offload_ratio = 0.0
        self._create_topology()
        self._initialize_users()
        self._los = self._make_los()
        self._shadow_db = self._rng.normal(0.0, 4.0, size=(self.config.users, len(self._sector_xy)))
        self._last_metrics = self._calculate_metrics()

    def _create_topology(self) -> None:
        self._site_xy = np.asarray([(x, y) for x, y, _ in self._SITES], dtype=float)
        self._sector_xy = np.repeat(self._site_xy, 3, axis=0)
        self._sector_azimuth = np.tile(np.asarray(self._AZIMUTHS), 3)
        self._site_names = [name for _, _, name in self._SITES]
        self._sector_ids = [f"MUM-V{site + 1:02d}-S{sector + 1}"
                            for site in range(len(self._SITES)) for sector in range(3)]

    def _initialize_users(self) -> None:
        self._positions = self._rng.uniform(-1350.0, 1350.0, size=(self.config.users, 2))
        angle = self._rng.uniform(-math.pi, math.pi, size=self.config.users)
        speeds = self._rng.choice([0.0, 1.2, 4.5, 9.0], size=self.config.users, p=[.12, .48, .30, .10])
        self._velocity = np.column_stack((np.sin(angle) * speeds, np.cos(angle) * speeds))
        self._traffic_mbps = self._rng.lognormal(mean=math.log(4.0), sigma=0.45, size=self.config.users)
        self._mobility_type = np.where(speeds >= 7.0, "vehicle-like",
                                       np.where(speeds > 0.1, "pedestrian-like", "stationary"))
        self._user_ids = [f"MUM-VUE-{index + 1:03d}" for index in range(self.config.users)]

    def _make_los(self) -> np.ndarray:
        d2d = np.maximum(np.linalg.norm(self._positions[:, None, :] - self._sector_xy[None, :, :], axis=2), 10.0)
        p_los = np.where(d2d <= 18.0, 1.0, 18.0 / d2d + np.exp(-d2d / 36.0) * (1.0 - 18.0 / d2d))
        return self._rng.random(size=p_los.shape) < p_los

    @staticmethod
    def _xy_to_latlon(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lat = REFERENCE_LATITUDE + xy[..., 1] / 111_320.0
        lon = REFERENCE_LONGITUDE + xy[..., 0] / (111_320.0 * math.cos(math.radians(REFERENCE_LATITUDE)))
        return lat, lon

    @staticmethod
    def _latlon_to_xy(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        x = (lon - REFERENCE_LONGITUDE) * (111_320.0 * math.cos(math.radians(REFERENCE_LATITUDE)))
        y = (lat - REFERENCE_LATITUDE) * 111_320.0
        return np.stack((x, y), axis=-1)

    def _sector_gain_db(self, positions: np.ndarray, sector_positions: np.ndarray,
                        sector_azimuths: np.ndarray) -> np.ndarray:
        delta = positions[:, None, :] - sector_positions[None, :, :]
        bearing = np.degrees(np.arctan2(delta[..., 0], delta[..., 1]))
        difference = np.abs((bearing - sector_azimuths[None, :] + 180.0) % 360.0 - 180.0)
        attenuation = np.minimum(12.0 * (difference / 65.0) ** 2, 20.0)
        return 14.0 - attenuation

    def _radio_matrix(self, positions: np.ndarray, *, user_links: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        delta = positions[:, None, :] - self._sector_xy[None, :, :]
        distance = np.maximum(np.linalg.norm(delta, axis=2), 10.0)
        los = self._los if user_links else self._grid_los(positions, distance)
        pathloss = np.where(los,
            umi_street_canyon_pathloss_db(np.minimum(distance, 5_000.0), self.config.carrier_frequency_ghz, los=True),
            umi_street_canyon_pathloss_db(np.minimum(distance, 5_000.0), self.config.carrier_frequency_ghz, los=False))
        shadow = self._shadow_db if user_links else np.zeros_like(distance)
        power = np.full(len(self._sector_xy), self.config.transmit_power_dbm)
        power += self.power_offset_db
        if "coverage_degradation" in self._fault_names:
            power[self._fault_site * 3:self._fault_site * 3 + 3] -= 15.0
        gain = self._sector_gain_db(positions, self._sector_xy, self._sector_azimuth)
        from src.simulator.building_obstruction import obstruction_attenuation_db
        obstruction = obstruction_attenuation_db(positions, self._sector_xy)
        received_dbm = np.where(distance <= 5_000.0,
                                power[None, :] + gain - pathloss - shadow - obstruction, -250.0)
        return received_dbm, dbm_to_mw(received_dbm), distance

    def _grid_los(self, positions: np.ndarray, distance: np.ndarray) -> np.ndarray:
        # A deterministic NLOS planning surface avoids independent Bernoulli speckle
        # at adjacent pixels. Individual mobile links retain their sampled LOS state.
        return np.zeros_like(distance, dtype=bool)

    def _calculate_metrics(self) -> dict[str, np.ndarray]:
        received_dbm, received_mw, distances = self._radio_matrix(self._positions, user_links=True)
        associated = np.argmax(received_dbm, axis=1)
        offloaded_users = 0
        if self.offload_ratio > 0 and len(self._site_xy) > 1:
            source = self._fault_site
            distances_to_source = np.linalg.norm(self._site_xy - self._site_xy[source], axis=1)
            distances_to_source[source] = np.inf
            target = int(np.argmin(distances_to_source))
            source_users = np.flatnonzero(associated // 3 == source)
            if len(source_users):
                target_power = received_dbm[source_users, target * 3:target * 3 + 3]
                target_sector = np.argmax(target_power, axis=1)
                strongest = target_power[np.arange(len(source_users)), target_sector]
                count = min(len(source_users), int(np.ceil(len(source_users) * self.offload_ratio)))
                chosen = np.argsort(strongest)[-count:]
                associated[source_users[chosen]] = target * 3 + target_sector[chosen]
                offloaded_users = count
        rows = np.arange(self.config.users)
        serving_mw = received_mw[rows, associated]
        interference_mw = received_mw.sum(axis=1) - serving_mw
        if "increased_interference" in self._fault_names:
            interference_mw *= 16.0
        interference_mw *= 10.0 ** (-self.interference_suppression_db / 10.0)
        noise_mw = float(dbm_to_mw(-174.0 + 10.0 * math.log10(self.config.bandwidth_mhz * 1e6)
                                  + self.config.noise_figure_db))
        sinr_db = np.asarray(mw_to_dbm(serving_mw / (interference_mw + noise_mw)))
        cqi = np.clip(np.rint((sinr_db + 2.0) * 0.38), 0, 15).astype(int)
        bler = 100.0 / (1.0 + np.exp(-np.clip(0.55 * (7.0 - sinr_db), -30.0, 30.0)))

        demand = self._traffic_mbps * self.traffic_multiplier
        if "congestion" in self._fault_names:
            if getattr(self, "localized_faults", False):
                demand = demand * np.where(associated // 3 == self._fault_site, 3.0, 1.0)
            else:
                demand = demand * 3.0
        sectors = len(self._sector_xy)
        cell_users = np.bincount(associated, minlength=sectors)
        demand_sum = np.bincount(associated, weights=demand, minlength=sectors)
        cell_sinr_sum = np.bincount(associated, weights=sinr_db, minlength=sectors)
        mean_cell_sinr = np.divide(cell_sinr_sum, cell_users, out=np.zeros(sectors), where=cell_users > 0)
        spectral = np.minimum(6.0, np.log2(1.0 + np.power(10.0, mean_cell_sinr / 10.0))) * 0.72
        radio_capacity = self.config.bandwidth_mhz * spectral
        transport_capacity = np.full(sectors, self.transport_capacity_mbps)
        compute_capacity = np.full(sectors, 120.0)
        if "transport_bottleneck" in self._fault_names:
            transport_capacity[self._fault_site * 3:self._fault_site * 3 + 3] = 2.0
        if "compute_reduction" in self._fault_names:
            compute_capacity[self._fault_site * 3:self._fault_site * 3 + 3] = 5.0
        delivered_capacity = np.minimum.reduce((radio_capacity, transport_capacity, compute_capacity))
        cell_delivered = np.minimum(demand_sum, delivered_capacity)
        scale = np.divide(cell_delivered, demand_sum, out=np.zeros(sectors), where=demand_sum > 0)
        delivered = demand * scale[associated]
        prb_utilization = np.clip(np.divide(demand_sum, radio_capacity, out=np.zeros(sectors), where=radio_capacity > 0) * 100, 0, 100)
        queue_mbps = np.maximum(demand_sum - delivered_capacity, 0.0)
        sector_latency = 12.0 + queue_mbps * 3.0 + np.bincount(associated, weights=bler, minlength=sectors) / np.maximum(cell_users, 1)
        latency = sector_latency[associated]
        per_user_interference_dbm = np.asarray(mw_to_dbm(np.maximum(interference_mw, 1e-20)))
        serving_received_dbm = received_dbm[rows, associated]
        cell_received_dbm = np.divide(np.bincount(associated, weights=serving_received_dbm, minlength=sectors),
                                      cell_users, out=np.full(sectors, -120.0), where=cell_users > 0)
        cell_bler = np.divide(np.bincount(associated, weights=bler, minlength=sectors), cell_users,
                              out=np.zeros(sectors), where=cell_users > 0)
        return {"received_dbm": received_dbm, "associated": associated, "offloaded_users": offloaded_users, "sinr_db": sinr_db,
                "interference_dbm": per_user_interference_dbm, "cqi": cqi, "bler_pct": bler,
                "demand_mbps": demand, "throughput_mbps": delivered, "latency_ms": latency,
                "cell_users": cell_users, "demand_sum": demand_sum, "cell_sinr_db": mean_cell_sinr,
                "radio_capacity_mbps": radio_capacity, "delivered_capacity_mbps": delivered_capacity,
                "prb_utilization_pct": prb_utilization, "queue_mbps": queue_mbps,
                "cell_delivered_mbps": cell_delivered, "cell_received_dbm": cell_received_dbm,
                "cell_bler_pct": cell_bler, "cell_latency_ms": sector_latency,
                "distance_m": distances}

    def _advance_users(self) -> None:
        dt = self.config.simulated_seconds_per_tick
        self._positions += self._velocity * dt
        bound = 1_600.0
        crossed_x = np.abs(self._positions[:, 0]) > bound
        crossed_y = np.abs(self._positions[:, 1]) > bound
        self._velocity[crossed_x, 0] *= -1
        self._velocity[crossed_y, 1] *= -1
        self._positions = np.clip(self._positions, -bound, bound)
        innovation = self._rng.normal(0.0, 0.4, self.config.users)
        self._traffic_mbps = np.maximum(0.2, 0.92 * self._traffic_mbps + 0.32 + innovation)

    def step(self) -> dict[str, Any]:
        if self.tick >= self.config.max_ticks:
            raise RuntimeError("simulation reached its configured tick limit")
        self._advance_users()
        self.tick += 1
        self._last_metrics = self._calculate_metrics()
        return self.snapshot()

    def set_fault(self, name: str | None, site_index: int = 0) -> None:
        self.set_faults(() if name is None else (name,), site_index=site_index)

    def set_parameter(self, name: str, value: float) -> None:
        limits = {"traffic_multiplier": (0.25, 4.0), "power_offset_db": (-12.0, 12.0),
                  "transport_capacity_mbps": (5.0, 200.0), "interference_suppression_db": (0.0, 12.0)}
        limits["offload_ratio"] = (0.0, 0.5)
        if name not in limits or isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("unsupported network parameter")
        number = float(value)
        low, high = limits[name]
        if not math.isfinite(number) or not low <= number <= high:
            raise ValueError(f"{name} must be finite and in [{low}, {high}]")
        setattr(self, name, number)
        self._last_metrics = self._calculate_metrics()

    def set_faults(self, names: tuple[str, ...] | list[str], site_index: int = 0) -> None:
        faults = tuple(names)
        if len(set(faults)) != len(faults) or set(faults).difference(SUPPORTED_FAULTS):
            raise ValueError(f"faults must be unique members of {SUPPORTED_FAULTS}")
        if isinstance(site_index, bool) or not isinstance(site_index, int) or not 0 <= site_index < len(self._site_xy):
            raise ValueError("site_index must identify a simulated site")
        self._fault_names = frozenset(faults)
        self._fault_site = site_index
        self._last_metrics = self._calculate_metrics()

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        self.config = SimulationConfig(**{**self.config.__dict__, "seed": self.config.seed if seed is None else seed})
        self.__init__(self.config)
        return self.snapshot()

    def _site_records(self) -> list[dict[str, Any]]:
        lat, lon = self._xy_to_latlon(self._site_xy)
        return [{"id": f"MUM-V{index + 1:02d}", "name": self._site_names[index],
                 "latitude": float(lat[index]), "longitude": float(lon[index]), "height_m": 20.0,
                 "location_provenance": "hypothetical_simulation_coordinate"} for index in range(len(self._site_xy))]

    def _sector_records(self, metrics: dict[str, np.ndarray]) -> list[dict[str, Any]]:
        lat, lon = self._xy_to_latlon(self._sector_xy)
        return [{"id": self._sector_ids[i], "site_id": f"MUM-V{i // 3 + 1:02d}",
                 "latitude": float(lat[i]), "longitude": float(lon[i]), "azimuth_deg": float(self._sector_azimuth[i]),
                 "connected_users": int(metrics["cell_users"][i]),
                 "mean_sinr_db": float(metrics["cell_sinr_db"][i]),
                 "prb_utilization_pct": float(metrics["prb_utilization_pct"][i]),
                 "estimated_throughput_mbps": float(metrics["demand_sum"][i] * min(1.0, metrics["delivered_capacity_mbps"][i] / max(metrics["demand_sum"][i], 1e-12))),
                 "estimated_capacity_mbps": float(metrics["delivered_capacity_mbps"][i]),
                 "mean_latency_ms": float(np.mean(metrics["latency_ms"][metrics["associated"] == i])) if metrics["cell_users"][i] else 12.0}
                for i in range(len(self._sector_xy))]

    def snapshot(self) -> dict[str, Any]:
        metrics = self._last_metrics
        lat, lon = self._xy_to_latlon(self._positions)
        users = [{"id": self._user_ids[i], "latitude": float(lat[i]), "longitude": float(lon[i]),
                  "associated_sector_id": self._sector_ids[int(metrics["associated"][i])],
                  "mobility_type": str(self._mobility_type[i]), "sinr_db": float(metrics["sinr_db"][i]),
                  "received_power_dbm": float(metrics["received_dbm"][i, metrics["associated"][i]]),
                  "throughput_mbps": float(metrics["throughput_mbps"][i]),
                  "demand_mbps": float(metrics["demand_mbps"][i]), "latency_ms": float(metrics["latency_ms"][i])}
                 for i in range(self.config.users)]
        sectors = self._sector_records(metrics)
        return {"schema_version": "1.0", "simulation_time_seconds": self.tick * self.config.simulated_seconds_per_tick,
                "tick": self.tick, "geographic_bounds": dict(getattr(self, "geographic_bounds", GEOGRAPHIC_BOUNDS)), "base_stations": self._site_records(),
                "sectors": sectors, "users": users,
                "summary": {"connected_users": self.config.users,
                            "offloaded_users": int(metrics["offloaded_users"]),
                            "mean_prb_utilization_pct": float(np.mean(metrics["prb_utilization_pct"])),
                            "mean_sinr_db": float(np.mean(metrics["sinr_db"])),
                            "mean_delivered_throughput_mbps": float(np.sum(metrics["throughput_mbps"])),
                            "mean_latency_ms": float(np.mean(metrics["latency_ms"])),
                            "mean_received_power_dbm": float(np.mean(metrics["received_dbm"][np.arange(self.config.users), metrics["associated"]]))},
                "model_disclosure": "Virtual network. Hypothetical sites and users in South Mumbai. UMi link-budget approximation; not an operator network or validated RF plan."}

    def diagnostic_measurements(self, sector_index: int) -> dict[str, float]:
        """Return current timestamped sensor values to trusted server-side code only."""
        if isinstance(sector_index, bool) or not isinstance(sector_index, int) or not 0 <= sector_index < len(self._sector_xy):
            raise ValueError("sector_index must identify a simulated sector")
        metrics = self._last_metrics
        return {"sinr_db": float(metrics["cell_sinr_db"][sector_index]),
                "received_power_dbm": float(metrics["cell_received_dbm"][sector_index]),
                "bler_pct": float(metrics["cell_bler_pct"][sector_index]),
                "prb_utilization_pct": float(metrics["prb_utilization_pct"][sector_index]),
                "throughput_mbps": float(metrics["cell_delivered_mbps"][sector_index]),
                "latency_ms": float(metrics["cell_latency_ms"][sector_index]),
                "connected_users": float(metrics["cell_users"][sector_index])}

    def heatmap(self, metric: str, resolution: int | None = None,
                bounds: dict[str, float] | None = None) -> dict[str, Any]:
        if metric not in HEATMAP_UNITS:
            raise ValueError(f"unsupported heatmap metric: {metric}")
        if resolution is None:
            rows, cols = self.config.heatmap_rows, self.config.heatmap_cols
        else:
            if isinstance(resolution, bool) or resolution not in {32, 64, 128, 256}:
                raise ValueError("resolution must be 32, 64, 128, or 256")
            rows = cols = resolution
        domain = getattr(self, "geographic_bounds", GEOGRAPHIC_BOUNDS)
        bounds = dict(domain) if bounds is None else dict(bounds)
        if (set(bounds) != {"west", "south", "east", "north"}
                or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in bounds.values())
                or not domain["west"] <= bounds["west"] < bounds["east"] <= domain["east"]
                or not domain["south"] <= bounds["south"] < bounds["north"] <= domain["north"]):
            raise ValueError("heatmap bounds must be a finite rectangle inside the scenario domain")
        latitudes = np.linspace(bounds["south"], bounds["north"], rows)
        longitudes = np.linspace(bounds["west"], bounds["east"], cols)
        lon_grid, lat_grid = np.meshgrid(longitudes, latitudes)
        positions = self._latlon_to_xy(lat_grid.ravel(), lon_grid.ravel())
        received_dbm, received_mw, distances = self._radio_matrix(positions)
        nearest_distance = distances.min(axis=1)
        association = np.argmax(received_dbm, axis=1)
        signal = received_mw[np.arange(len(positions)), association]
        interference = np.maximum(received_mw.sum(axis=1) - signal, 1e-20)
        if "increased_interference" in self._fault_names:
            interference *= 16.0
        interference *= 10.0 ** (-self.interference_suppression_db / 10.0)
        noise = float(dbm_to_mw(-174 + 10 * math.log10(self.config.bandwidth_mhz * 1e6) + self.config.noise_figure_db))
        sinr = np.asarray(mw_to_dbm(signal / (interference + noise)))
        if metric == "received_power_dbm":
            values = received_dbm[np.arange(len(positions)), association]
        elif metric == "sinr_db":
            values = sinr
        elif metric == "interference_dbm":
            values = np.asarray(mw_to_dbm(interference))
        elif metric == "prb_utilization_pct":
            values = self._last_metrics["prb_utilization_pct"][association]
        else:
            values = self._last_metrics["delivered_capacity_mbps"][association]
        array = np.asarray(values, dtype=np.float32).reshape(rows, cols)
        # Alpha is a display-only validity mask. Numerical values are never
        # changed to hide tile edges; adjacent tiles share the same coordinates.
        edge_m = np.minimum.reduce(((lon_grid.ravel() - domain["west"]) * 111_320.0
                                    * math.cos(math.radians(REFERENCE_LATITUDE)),
                                    (domain["east"] - lon_grid.ravel()) * 111_320.0
                                    * math.cos(math.radians(REFERENCE_LATITUDE)),
                                    (lat_grid.ravel() - domain["south"]) * 111_320.0,
                                    (domain["north"] - lat_grid.ravel()) * 111_320.0))
        domain_feather = 1_500.0 if hasattr(self, "geographic_bounds") else 450.0
        edge_fraction = np.clip(edge_m / domain_feather, 0.0, 1.0)
        coverage_fraction = np.clip((5_000.0 - nearest_distance) / 500.0, 0.0, 1.0)
        alpha = edge_fraction * edge_fraction * (3.0 - 2.0 * edge_fraction)
        alpha *= coverage_fraction * coverage_fraction * (3.0 - 2.0 * coverage_fraction)
        if hasattr(self, "geographic_bounds"):
            from src.simulator.metro_land import land_display_alpha
            alpha *= land_display_alpha(lon_grid.ravel(), lat_grid.ravel())
        return {"metric": metric, "unit": HEATMAP_UNITS[metric], "bounds": dict(bounds),
                "rows": rows, "columns": cols,
                "simulation_time_seconds": self.tick * self.config.simulated_seconds_per_tick,
                "propagation_model": "simplified_3gpp_tr_38_901_umi_street_canyon",
                "source": "computed_from_simulator_link_budget", "values": array.ravel().tolist(),
                "display_alpha": np.rint(alpha * 255).astype(np.uint8).tolist(),
                "minimum": float(array.min()), "maximum": float(array.max())}
