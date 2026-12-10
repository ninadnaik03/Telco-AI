"""Geographically anchored, hypothetical metropolitan extension of the live RAN.

District anchors are cached OSM Nominatim results. Site locations are illustrative
and do not represent commercial carrier installations.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.simulator.live_network import LiveNetworkSimulator


METRO_BOUNDS = {"west": 72.77, "south": 18.87, "east": 73.39, "north": 19.27}
TILE_COLUMNS = 10
TILE_ROWS = 10
DISTRICT_PATH = Path(__file__).resolve().parents[2] / "web" / "assets" / "mumbai_districts.json"


def tile_bounds(x: int, y: int) -> dict[str, float]:
    if isinstance(x, bool) or isinstance(y, bool) or not 0 <= x < TILE_COLUMNS or not 0 <= y < TILE_ROWS:
        raise ValueError("metropolitan tile coordinate is outside the configured grid")
    width = (METRO_BOUNDS["east"] - METRO_BOUNDS["west"]) / TILE_COLUMNS
    height = (METRO_BOUNDS["north"] - METRO_BOUNDS["south"]) / TILE_ROWS
    return {"west": METRO_BOUNDS["west"] + x * width,
            "east": METRO_BOUNDS["west"] + (x + 1) * width,
            "south": METRO_BOUNDS["south"] + y * height,
            "north": METRO_BOUNDS["south"] + (y + 1) * height}


class MetropolitanNetworkSimulator(LiveNetworkSimulator):
    """One hypothetical tri-sector microcell at each sourced district anchor."""

    geographic_bounds = METRO_BOUNDS
    localized_faults = True

    def _create_topology(self) -> None:
        self._districts = json.loads(DISTRICT_PATH.read_text(encoding="utf-8"))
        if len(self._districts) < 20:
            raise RuntimeError("metropolitan anchors are incomplete")
        latitudes = np.asarray([item["latitude"] for item in self._districts])
        longitudes = np.asarray([item["longitude"] for item in self._districts])
        self._site_xy = self._latlon_to_xy(latitudes, longitudes)
        self._sector_xy = np.repeat(self._site_xy, 3, axis=0)
        self._sector_azimuth = np.tile(np.asarray(self._AZIMUTHS), len(self._site_xy))
        self._site_names = [f"Hypothetical {item['name']} microcell" for item in self._districts]
        self._sector_ids = [f"MMR-V{site + 1:02d}-S{sector + 1}"
                            for site in range(len(self._districts)) for sector in range(3)]

    def _initialize_users(self) -> None:
        count = self.config.users
        weights = self._rng.uniform(.7, 1.5, size=len(self._site_xy))
        self._anchor_site = self._rng.choice(len(self._site_xy), size=count, p=weights / weights.sum())
        self._positions = self._site_xy[self._anchor_site] + self._rng.uniform(-80, 80, size=(count, 2))
        angle = self._rng.uniform(-np.pi, np.pi, size=count)
        speeds = self._rng.choice([0.0, 1.2, 4.5, 9.0], size=count, p=[.12, .48, .30, .10])
        self._velocity = np.column_stack((np.sin(angle) * speeds, np.cos(angle) * speeds))
        self._traffic_mbps = self._rng.lognormal(mean=np.log(4.0), sigma=.45, size=count)
        self._mobility_type = np.where(speeds >= 7.0, "vehicle-like",
                                       np.where(speeds > .1, "pedestrian-like", "stationary"))
        self._user_ids = [f"MMR-VUE-{index + 1:03d}" for index in range(count)]

    def _advance_users(self) -> None:
        self._positions += self._velocity * self.config.simulated_seconds_per_tick
        delta = self._positions - self._site_xy[self._anchor_site]
        crossed = np.abs(delta) > 180.0
        self._velocity[crossed] *= -1
        self._positions = self._site_xy[self._anchor_site] + np.clip(delta, -180, 180)
        innovation = self._rng.normal(0.0, .4, self.config.users)
        self._traffic_mbps = np.maximum(.2, .92 * self._traffic_mbps + .32 + innovation)

    def _site_records(self) -> list[dict[str, object]]:
        records = super()._site_records()
        for record, district in zip(records, self._districts):
            record["id"] = record["id"].replace("MUM-V", "MMR-V")
            record["district"] = district["name"]
            record["anchor_source"] = "OpenStreetMap Nominatim"
            record["location_provenance"] = "hypothetical_site_at_sourced_district_anchor"
        return records

    def _sector_records(self, metrics: dict[str, np.ndarray]) -> list[dict[str, object]]:
        records = super()._sector_records(metrics)
        for record in records:
            record["site_id"] = record["site_id"].replace("MUM-V", "MMR-V")
        return records
