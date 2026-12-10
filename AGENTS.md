# Telco-AI Nexus development notes

Telco-AI Nexus is a research platform for virtual RAN simulation, uncertainty-aware diagnosis, sequential evidence acquisition, forecasting, and guided network investigations. The virtual sites and missions are fictional. See `docs/current-state.md` for the verified local state and `docs/research-status.md` for scientific results and limitations.

## Working practices

- Verify the repository root and fetch remote refs before branch decisions. Work on `codex/` development branches; preserve local edits. Do not force-push or merge to `main` without explicit authorization.
- Inspect the tree once, then use targeted searches and file reads. Avoid loading large geographic files, model weights, or caches into context. Use scripts for structured data inspection.
- Make focused patches, reuse existing Python/FastAPI and HTML/CSS/JavaScript architecture, and avoid installing legacy LLM dependencies for ordinary lab work.
- Keep numerical simulation and mission transitions deterministic and server owned. Do not invent field performance, calibrated probabilities, carrier infrastructure, experimental access, or successful recovery. Preserve data provenance and negative findings.
- Run the relevant tests and the full suite before claiming completion. Be aware that the sequential experiment test rewrites tracked artifacts; restore only those test-generated changes after checking Git status.
- Do not deploy to production or change portfolio routing without explicit authorization. `docs/deployment.md` records current observations and boundaries.

## Local reproduction (Windows)

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e '.[api,test]' pytest 'shapely>=2.1,<3' 'Pillow>=11,<13'
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Open `/` for the introduction, `/lab.html` for the Network Lab, and `/research.html` for the research page. The local WebSocket stream requires the `websockets` package included in the `api` extra.
