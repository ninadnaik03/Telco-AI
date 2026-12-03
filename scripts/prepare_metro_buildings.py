"""Prepare cached, compact district assets from Overture's cloud GeoParquet.

Requires `pip install overturemaps`. Queries each district bounding box once,
then stores static local assets; the live application never queries Overture.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DISTRICTS = json.loads((ROOT / "web/assets/mumbai_districts.json").read_text(encoding="utf-8"))
CACHE = ROOT / "experiments/cache/overture"
OUTPUT = ROOT / "web/assets/metro"
HALF_WIDTH = .010
HALF_HEIGHT = .010


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def compact_feature(item: dict[str, Any]) -> dict[str, Any] | None:
    geometry = item.get("geometry") or {}
    if geometry.get("type") != "Polygon" or not geometry.get("coordinates"):
        return None
    ring = geometry["coordinates"][0]
    if len(ring) < 4:
        return None
    props = item.get("properties") or {}
    height = props.get("height")
    floors = props.get("num_floors")
    if isinstance(height, (int, float)) and height > 0:
        height, provenance = float(height), "overture_height"
    elif isinstance(floors, (int, float)) and floors > 0:
        height, provenance = float(floors) * 3.0, "estimated_from_floors"
    else:
        height, provenance = 9.0, "estimated_default_height"
    return {"type": "Feature", "id": item.get("id"),
            "properties": {"height_m": min(height, 300.0), "height_provenance": provenance,
                           "source": "Overture Maps Foundation"},
            "geometry": {"type": "Polygon", "coordinates": [ring]}}


def prepare(district: dict[str, Any]) -> dict[str, Any]:
    name = district["name"]
    filename = slug(name) + ".geojson"
    source = CACHE / filename
    output = OUTPUT / filename
    lon, lat = district["longitude"], district["latitude"]
    bounds = {"west": lon - HALF_WIDTH, "south": lat - HALF_HEIGHT,
              "east": lon + HALF_WIDTH, "north": lat + HALF_HEIGHT}
    bbox = ",".join(f"{bounds[key]:.6f}" for key in ("west", "south", "east", "north"))
    if not source.exists():
        command = [sys.executable, "-m", "overturemaps", "download", f"--bbox={bbox}",
                   "-f", "geojson", "--type=building", "-o", str(source)]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=240)
        if completed.returncode:
            raise RuntimeError(f"{name}: Overture download failed: {completed.stderr[-400:]}")
    data = json.loads(source.read_text(encoding="utf-8"))
    features = [compact_feature(feature) for feature in data.get("features", [])]
    features = [feature for feature in features if feature is not None]
    document = {"type": "FeatureCollection",
                "metadata": {"source": "Overture Maps Foundation building theme", "license": "ODbL-1.0",
                             "bounds": bounds,
                             "height_note": "Missing height tags use recorded floor or 9 m estimates."},
                "features": features}
    output.write_text(json.dumps(document, separators=(",", ":")), encoding="utf-8")
    return {"name": name, "asset": f"/assets/metro/{filename}", "bounds": bounds,
            "latitude": lat, "longitude": lon, "features": len(features)}


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(prepare, district): district["name"] for district in DISTRICTS}
        for future in as_completed(futures):
            name = futures[future]
            try:
                record = future.result()
                records.append(record)
                print(f"{name}: {record['features']} footprints", flush=True)
            except Exception as error:
                print(f"{name}: {error}", flush=True)
    records.sort(key=lambda record: next(i for i, district in enumerate(DISTRICTS)
                                         if district["name"] == record["name"]))
    (OUTPUT / "manifest.json").write_text(json.dumps({"source": "Overture Maps Foundation",
        "license": "ODbL-1.0", "tiles": records}, indent=2), encoding="utf-8")
    print(f"Prepared {len(records)} district assets", flush=True)


if __name__ == "__main__":
    main()
