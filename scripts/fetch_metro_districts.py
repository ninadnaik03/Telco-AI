"""Cache one-off OSM Nominatim place lookups for the hypothetical metro scenario.

Run manually. The public service is never queried by the web application.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "web" / "assets" / "mumbai_districts.json"
PLACES = (
    "Colaba", "Marine Drive", "Nariman Point", "Worli", "Lower Parel",
    "Dadar", "Bandra", "Kurla", "Andheri", "Powai", "Chembur",
    "Ghatkopar", "Mulund", "Thane", "Airoli", "Ghansoli",
    "Kopar Khairane", "Vashi", "Sanpada", "Nerul", "Seawoods",
    "CBD Belapur", "Kharghar", "Kamothe", "Panvel",
    "Kalyan", "Ambernath", "Badlapur", "Neral", "Matheran", "Karjat",
)
USER_AGENT = "Telco-AI-Nexus-Research-Lab/1.0 (https://github.com/ninadnaik03/Telco-AI)"


def fetch() -> list[dict[str, object]]:
    existing = {item["name"]: item for item in json.loads(OUTPUT.read_text(encoding="utf-8"))} if OUTPUT.exists() else {}
    results = []
    for name in PLACES:
        if name in existing:
            results.append(existing[name])
            continue
        query = urllib.parse.urlencode({"q": f"{name}, Maharashtra, India",
                                        "format": "jsonv2", "limit": 3})
        request = urllib.request.Request("https://nominatim.openstreetmap.org/search?" + query,
                                         headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                candidates = json.load(response)
        except Exception as error:
            print(f"{name}: {error}")
            candidates = []
        candidates = [item for item in candidates if 72.72 <= float(item["lon"]) <= 73.42
                      and 18.84 <= float(item["lat"]) <= 19.34]
        if candidates:
            item = candidates[0]
            record = {"name": name, "latitude": float(item["lat"]), "longitude": float(item["lon"]),
                      "osm_type": item["osm_type"], "osm_id": item["osm_id"],
                      "display_name": item["display_name"], "source": "OpenStreetMap Nominatim",
                      "retrieved_at_utc": datetime.now(timezone.utc).isoformat()}
            results.append(record)
            print(f"{name}: {record['latitude']:.5f}, {record['longitude']:.5f}")
        else:
            print(f"{name}: no verified match")
        OUTPUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
        time.sleep(1.1)
    return results


if __name__ == "__main__":
    print(f"Cached {len(fetch())} districts to {OUTPUT}")
