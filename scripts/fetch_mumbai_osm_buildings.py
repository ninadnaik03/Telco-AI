"""Fetch a small OpenStreetMap South Mumbai extract and emit GeoJSON footprints."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import urllib.request
import xml.etree.ElementTree as ET


BBOX = (72.816, 18.916, 72.836, 18.936)
OSM_MAP_URL = "https://api.openstreetmap.org/api/0.6/map?bbox="
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "web" / "assets" / "mumbai_buildings.geojson"
ATTRIBUTION = ROOT / "web" / "assets" / "ATTRIBUTION.txt"


def _number(value: str | None) -> float | None:
    if not value:
        return None
    match = re.search(r"\d+(?:\.\d+)?", value.replace(",", "."))
    return float(match.group()) if match else None


def _height_m(value: str | None) -> float | None:
    number = _number(value)
    if number is None:
        return None
    units = (value or "").strip().lower()
    if any(unit in units for unit in ("ft", "feet", "foot", "'")):
        return number * 0.3048
    if "cm" in units:
        return number / 100.0
    return number


def parse_buildings(xml_text: str) -> list[dict[str, object]]:
    """Extract closed building ways; preserve height source per feature."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as error:
        raise ValueError("input is not valid OSM XML") from error
    nodes = {node.get("id"): (float(node.get("lon")), float(node.get("lat")))
             for node in root.findall("node") if node.get("id") and node.get("lat") and node.get("lon")}
    features: list[dict[str, object]] = []
    for way in root.findall("way"):
        tags = {tag.get("k"): tag.get("v", "") for tag in way.findall("tag") if tag.get("k")}
        if "building" not in tags:
            continue
        refs = [nd.get("ref") for nd in way.findall("nd")]
        if len(refs) < 4 or refs[0] != refs[-1] or any(ref not in nodes for ref in refs):
            continue
        ring = [list(nodes[ref]) for ref in refs]
        if len({(point[0], point[1]) for point in ring[:-1]}) < 3:
            continue
        tagged_height = _height_m(tags.get("height"))
        levels = _number(tags.get("building:levels"))
        if tagged_height is not None and tagged_height > 0:
            height, provenance = tagged_height, "osm_height_tag"
        elif levels is not None and levels > 0:
            height, provenance = levels * 3.0, "estimated_from_building_levels"
        else:
            height, provenance = 9.0, "estimated_default_height"
        features.append({"type": "Feature", "id": f"way/{way.get('id')}",
                         "properties": {"osm_way_id": way.get("id"), "building": tags["building"],
                                        "height_m": height, "height_provenance": provenance,
                                        "building_levels": levels, "source": "OpenStreetMap"},
                         "geometry": {"type": "Polygon", "coordinates": [ring]}})
    return features


def fetch_and_write(output: Path = OUTPUT) -> int:
    bbox = ",".join(f"{value:.6f}" for value in BBOX)
    request = urllib.request.Request(OSM_MAP_URL + bbox,
        headers={"User-Agent": "Telco-AI-Nexus-Research-Lab/1.0 (OSM-derived visualization; github.com/ninadnaik03/Telco-AI)"})
    with urllib.request.urlopen(request, timeout=90) as response:
        xml_text = response.read().decode("utf-8")
    features = parse_buildings(xml_text)
    if not features:
        raise RuntimeError("OSM returned no closed building footprints for the requested area")
    output.parent.mkdir(parents=True, exist_ok=True)
    document = {"type": "FeatureCollection", "name": "South Mumbai OSM building footprints",
                "metadata": {"source": "OpenStreetMap contributors", "source_url": OSM_MAP_URL + bbox,
                             "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                             "bbox_wgs84": bbox, "license": "ODbL-1.0",
                             "height_note": "Tagged heights are preserved; building-level and default heights are explicitly marked as estimates."},
                "features": features}
    output.write_text(json.dumps(document, separators=(",", ":")), encoding="utf-8")
    ATTRIBUTION.write_text("Contains OpenStreetMap data © OpenStreetMap contributors, licensed under the Open Database License (ODbL) 1.0.\n"
                           f"Source extract: {OSM_MAP_URL}{bbox}\nRetrieved: {document['metadata']['retrieved_at_utc']}\n"
                           "Building heights derived from building:levels or defaults are estimates, not OSM height measurements.\n",
                           encoding="utf-8")
    return len(features)


if __name__ == "__main__":
    count = fetch_and_write()
    print(f"Wrote {count} OSM building footprints to {OUTPUT}")
