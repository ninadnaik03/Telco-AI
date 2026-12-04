"""Experimental geometric obstruction mask from independently sourced OSM footprints."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from src.simulator.live_network import GEOGRAPHIC_BOUNDS, REFERENCE_LATITUDE, REFERENCE_LONGITUDE

SIZE = 512


@lru_cache(maxsize=1)
def building_height_grid() -> np.ndarray:
    path = Path(__file__).resolve().parents[2] / "web" / "assets" / "mumbai_buildings.geojson"
    data = json.loads(path.read_text(encoding="utf-8"))
    bounds = GEOGRAPHIC_BOUNDS
    image = Image.new("F", (SIZE, SIZE), 0.0)
    draw = ImageDraw.Draw(image)
    for feature in data["features"]:
        height = max(0.0, min(300.0, float(feature["properties"]["height_m"])))
        ring = feature["geometry"]["coordinates"][0]
        coords = [((lon-bounds["west"])/(bounds["east"]-bounds["west"])*(SIZE-1),
                   (bounds["north"]-lat)/(bounds["north"]-bounds["south"])*(SIZE-1)) for lon, lat in ring]
        if len(coords) >= 4:
            draw.polygon(coords, fill=height)
    array = np.asarray(image, dtype=np.float32).copy()
    array.flags.writeable = False
    return array


def obstruction_attenuation_db(receiver_xy: np.ndarray, transmitter_xy: np.ndarray) -> np.ndarray:
    """Sample six static-footprint intersections per link; return an illustrative 12 dB penalty."""
    positions = np.asarray(receiver_xy, dtype=float)
    transmitters = np.asarray(transmitter_xy, dtype=float)
    if (positions.ndim != 2 or positions.shape[1] != 2 or transmitters.ndim != 2
            or transmitters.shape[1] != 2 or len(transmitters) < 1
            or not np.isfinite(positions).all() or not np.isfinite(transmitters).all()):
        raise ValueError("receiver and transmitter coordinates must be finite local metre pairs")
    grid = building_height_grid()
    bounds = GEOGRAPHIC_BOUNDS
    attenuation = np.zeros((len(positions), len(transmitters)), dtype=np.float32)
    for fraction in (0.18, 0.30, 0.42, 0.54, 0.66, 0.78):
        sample = transmitters[None, :, :] * (1.0-fraction) + positions[:, None, :] * fraction
        longitude = REFERENCE_LONGITUDE + sample[..., 0] / (111_320.0 * np.cos(np.radians(REFERENCE_LATITUDE)))
        latitude = REFERENCE_LATITUDE + sample[..., 1] / 111_320.0
        col = np.rint((longitude-bounds["west"])/(bounds["east"]-bounds["west"])*(SIZE-1)).astype(int)
        row = np.rint((bounds["north"]-latitude)/(bounds["north"]-bounds["south"])*(SIZE-1)).astype(int)
        valid = (col >= 0) & (col < SIZE) & (row >= 0) & (row < SIZE)
        height = grid[np.clip(row, 0, SIZE-1), np.clip(col, 0, SIZE-1)]
        ray_height = 20.0 * (1.0-fraction) + 1.5 * fraction
        attenuation = np.maximum(attenuation, np.where(valid & (height > ray_height), 12.0, 0.0))
    return attenuation
