# Current state — 10 December 2026

## Repository and environment

- Root: `C:\Users\NAGARAJ NAIK\Documents\ChatGPT\telco ai\Telco-AI` (nested inside an unrelated empty Git repository).
- Remote: `https://github.com/ninadnaik03/Telco-AI.git`. Fetched all branches and tags. `main` and `origin/main` were at `da44c86a7f1365936297d8a6de480f61cc36bdc0` at recovery. Active local branch: `codex/recover-project-environment`, created from that commit.
- The historical `codex/phase-v1-rf-workstation` branch has one commit beyond the common ancestor; `main` has eight. Main contains later mission and website work, so it is the continuation base.
- Python 3.12.14 via `uv`; `.venv` created locally. Installed editable project with `api` and `test` extras, pytest, Shapely, Pillow, and `websockets` for stream verification. No legacy Torch/Transformers/FAISS stack installed.
- No active application environment variables were found in `src/api`, `src/simulator`, `web`, or `deploy/vercel/prepare.ps1`. No secret values are stored here.

## Verified capabilities

- Local FastAPI serves `/`, `/lab.html`, `/research.html`, `/v1/health`, Vinod's portrait, and the metropolitan asset manifest (HTTP 200).
- A metropolitan session starts with 25 hypothetical sites. The server advanced from tick 0 to tick 4 in four seconds while running locally. A 32×32 SINR RF tile returned 1,024 numerical values and 1,024 display-alpha values.
- The local WebSocket sent a `telco-ai.event.v1` `Snapshot` after installing the missing runtime package and restarting Uvicorn.
- Browser inspection showed satellite imagery, site markers, live KPI status, mission controls, and three mission choices. The Silent Cell started, navigated to Kharghar, inspected site `MMR-V23`, and accepted a delayed SINR reading request. Full browser recovery and heatmap appearance were not visually verified.
- `/v1/missions` lists The Silent Cell (Kharghar), Rush Hour (Thane), and Invisible Interference (Vashi). Mission state, evidence, intervention, and recovery behavior are covered by existing tests.
- The full local suite passed: 107 collected tests, `python -m pytest -q --disable-warnings`, after fixing Pandas 3 timestamp-unit assumptions in forecasting and SpotLight ingestion. The focused forecasting/SpotLight tests passed separately (8 tests). The suite rewrites six tracked synthetic experiment outputs; those incidental changes were restored.

## Resources and limits

- Committed frontend resources include 26 metro GeoJSON files (including the land mask), the district anchor file, Vinod portrait, attribution, and 24 external experiment artifacts. Numerical and research outputs are available under `experiments/`.
- Raw SpotLight and Live PM records, raw Overture extracts, old virtual environments, and prior laptop caches were not present in this checkout. Registry entries and preparation scripts describe reproducible/public sources. They are not needed to start the current website.
- Production route checks and the remaining deployment uncertainty are recorded in `docs/deployment.md`. The browser's map did not visibly show a distinct RF raster during the brief validation, despite a successful RF API response; inspect rendering before claiming visual coverage.

## Next executable objectives

1. Investigate production hosting for persistent simulation state and WebSocket support without changing the live deployment. The production WebSocket upgrade returned HTTP 404 and the sampled session did not advance beyond tick 1.
2. Verify browser RF rendering and a complete guided mission outcome with the corrected local stream dependency.
3. Make the sequential experiment test write only to a temporary directory so routine test runs do not modify committed research artifacts.

See `AGENTS.md` for local commands and workflow, `docs/development-roadmap.md` for priorities, and `docs/research-status.md` for scientific limits.
