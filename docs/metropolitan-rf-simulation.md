# Metropolitan RF simulation

The live lab now spans a 72.77–73.18° E, 18.88–19.27° N domain. Its 25 navigable district anchors cover South Mumbai, Central and Western Mumbai, Thane, Navi Mumbai, and Panvel. The anchors are cached OpenStreetMap Nominatim place results; the 25 tri-sector microcells are hypothetical and do not identify carrier infrastructure.

## Data and reproducibility

- `web/assets/mumbai_districts.json`: 25 cached district anchors. Refresh with `python scripts/fetch_metro_districts.py`, respecting Nominatim's usage policy.
- `web/assets/metro/*.geojson`: 108,531 building footprints across 25 possibly overlapping Overture district extracts. Features retain IDs, allowing client deduplication. Source height is used where present; floor counts or a 9 m default are marked as estimates. The client streams two nearby districts and batches up to 500 visible footprints at a time.
- `web/assets/metro/land_mask.geojson`: Overture land polygons used only for RF display transparency. Raw numerical RF values remain unchanged.
- The raw Overture downloads are excluded from Git. To regenerate, install `overturemaps` and run `python scripts/prepare_metro_buildings.py` and `python scripts/prepare_metro_land.py`. These scripts use cached raw extracts when present.

The footprints and land geometry are from [Overture Maps](https://docs.overturemaps.org/attribution/) under ODbL 1.0. District anchors and the base map require [OpenStreetMap attribution](https://www.openstreetmap.org/copyright). See `web/assets/ATTRIBUTION.txt`.

## Numerical and visual model

The backend computes RF on the same geographic coordinates for each request. The metro grid has 10 × 10 selectable geographic tiles; neighboring tiles sample their shared border at identical coordinates. The UI fetches a 64 × 64 full-domain overview or nearby 32, 64, or 128 square tiles according to camera height. Server-side display alpha removes sea and regions beyond the modeled link range and feathers the domain edge. Alpha is separate from the numerical values.

The API gzip-compresses static geometry and numerical rasters. The browser coalesces initial RF redraws and avoids updating off-screen user markers at overview scale. The background scheduler skips sessions with no subscribers or recent REST access, then resumes them on access. On the local reference machine, the full-domain RF endpoint took about 0.7 s at 64 × 64 versus 2.2 s at 128 × 128; a cold browser run reached the first RF layer in about 8 s. These timings vary with basemap network and GPU performance.

The network uses a simplified 3.5 GHz outdoor UMi link budget, tri-sector antennas, per-user demand, resource load, mobility, and localized faults. The obstruction sample currently covers the original South Mumbai OSM area; elsewhere, buildings are visual geometry and are **not** used for path-loss obstruction. This is a research simulation, not a field-calibrated coverage forecast. Results beyond 5 km from modeled sites are masked instead of extrapolated.

## Checks

Run `python -m pytest -q`. Metropolitan tests cover site topology, time evolution, shared tile borders, independent display masking, and tile API validation. Browser review artifacts in `experiments/metro_*.png` show the overview and regional camera views from the running app.
