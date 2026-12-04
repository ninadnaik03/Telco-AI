"""Build a compact Overture coastal land mask for RF display alpha."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from shapely.geometry import shape, mapping
from shapely.ops import unary_union


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/cache/overture/metro_land.geojson"
OUTPUT = ROOT / "web/assets/metro/land_mask.geojson"


def main() -> None:
    SOURCE.parent.mkdir(parents=True, exist_ok=True)
    if not SOURCE.exists():
        command = [sys.executable, "-m", "overturemaps", "download",
                   "--bbox=72.77,18.88,73.18,19.27", "-f", "geojson", "--type=land",
                   "-o", str(SOURCE)]
        subprocess.run(command, check=True, timeout=300)
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    polygons = [shape(item["geometry"]) for item in data["features"]
                if item["geometry"]["type"] in {"Polygon", "MultiPolygon"}]
    coastline = unary_union(polygons).simplify(.00002, preserve_topology=True)
    document = {"type": "FeatureCollection", "metadata": {"source": "Overture Maps Foundation base land",
                "license": "ODbL-1.0", "use": "display transparency only; does not alter RF values"},
                "features": [{"type": "Feature", "properties": {}, "geometry": mapping(coastline)}]}
    OUTPUT.write_text(json.dumps(document, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {OUTPUT.stat().st_size} bytes to {OUTPUT}")


if __name__ == "__main__":
    main()
