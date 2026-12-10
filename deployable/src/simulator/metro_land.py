"""Static, sourced coastal mask used only for RF display transparency."""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from shapely import contains_xy
from shapely.geometry import shape


@lru_cache(maxsize=1)
def land_geometry():
    path = Path(__file__).resolve().parents[2] / "web/assets/metro/land_mask.geojson"
    data = json.loads(path.read_text(encoding="utf-8"))
    return shape(data["features"][0]["geometry"])


def land_display_alpha(longitude: np.ndarray, latitude: np.ndarray) -> np.ndarray:
    """Return a boolean display mask; propagation values stay untouched."""
    if longitude.shape != latitude.shape:
        raise ValueError("longitude and latitude grids must have matching shapes")
    return np.asarray(contains_xy(land_geometry(), longitude, latitude), dtype=np.float32)
