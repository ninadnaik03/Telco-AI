# Phase V Live Lab Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an automatically running, scientifically disclosed South Mumbai virtual network lab with server-computed RF state, hidden-evidence diagnosis, a real-time WebSocket API, a Cesium 3D map and a research results page.

**Architecture:** A deterministic NumPy simulator owns all state and a bounded global session scheduler advances isolated sessions. A simulator-trained model consumes observable features only. FastAPI sends typed, sequenced snapshots/events over WebSockets; a buildless Cesium client renders backend-computed geometry, measurements and heatmaps.

**Tech Stack:** Python 3.11+, NumPy, FastAPI, Pydantic, pytest, static HTML/CSS/ES modules, pinned CesiumJS CDN, OpenStreetMap imagery and ODbL building geometry.

**Spec:** `docs/phase5-live-lab-design.md`; user brief is attached to this task.

## Global Constraints

- The 3D city is geographically grounded; virtual RAN sites and users are hypothetical.
- Operational LTE/NR data remains separate and is never mapped to Mumbai.
- No paid LLM inference, secrets, unlicensed assets, or fabricated measurements.
- Use UMi 3GPP TR 38.901 equations only within documented simplified-model scope; do not claim full conformance.
- The model must not observe scenario labels, latent capacities, future measurements, seeds or hidden fault state.
- The simulation clock advances server-side; browser animation only interpolates authoritative state.
- One bounded shared scheduler advances sessions; WebSocket connections do not each own an unbounded simulation loop.
- A missing Cesium token must not block the token-free OSM globe and attribution.
- Preserve Phase IV endpoints, test behavior and research artifact semantics.

## Review Focus

- dBm/dB/mW and bandwidth errors: numerical reference tests for path loss, power conversion and SINR.
- Hidden-state leakage: assert public snapshots, deltas and events omit labels and internal parameters until explicit post-run reveal (not implemented in this phase).
- Concurrent sessions/backpressure: assert unique session state, monotonic sequences and snapshot recovery from full queues.
- Browser disconnect/pause/reset: assert bounded cleanup and session clock semantics.
- Unavailable map/CDN/network: provide visible error state and local, attribution-preserving OSM fallback where possible; never substitute invented heatmap data.

---

### Task 1: Deterministic vectorized network and RF engine

**Files:** Create `src/simulator/live_network.py`, `tests/test_live_network.py`; modify `src/simulator/__init__.py` only if needed.

**Interfaces:** `SimulationConfig`, `LiveNetworkSimulator(config)`, `step() -> dict`, `snapshot() -> dict`, `set_fault(name|None)`, `reset(seed)`, `heatmap(metric) -> dict`. The output uses WGS84 coordinates and named units; internal fault state stays private.

- [ ] Write tests for config validation, FSPL helper, UMi LOS/NLOS path loss at known points, dBm/mW round-trip, deterministic seeded evolution, distance loss, interference/SINR monotonicity, demand/utilization, transport throughput cap, fault effects, heatmap dimensions/bounds/units and absence of labels from public snapshots.
- [ ] Run `python -m pytest tests/test_live_network.py -q` and confirm expected failures.
- [ ] Implement 3-site/9-sector/60-user deterministic South Mumbai configuration and vectorized link-budget, association, mobility, traffic, resource and per-sector measurements.
- [ ] Implement seeded LOS/shadowing, sector antenna pattern, bounded tick, validated faults and backend-generated 13x13 metric grids with provenance.
- [ ] Run focused tests; inspect numerical units and runtime on the initial scenario; record baseline tick time.

### Task 2: Simulator-compatible diagnosis and event trigger

**Files:** Create `src/simulator/diagnostics.py`, `tests/test_simulator_diagnostics.py`, `scripts/evaluate_live_simulator.py`.

**Interfaces:** A cached, trained `SimulatorDiagnosticModel` with fixed `OBSERVABLE_FEATURES`, validation-fitted selective threshold and `predict(observations)` returning multi-label ranked hypotheses plus explicit unsupported/low-evidence state. Training/evaluation episode constructors keep ground truth outside model features.

- [ ] Write tests that fail if any latent state, fault name, scenario identifier, seed or future measurement is included in model features; test multi-label hypotheses, unknown rejection path and deterministic model output.
- [ ] Confirm RED, then generate simulator trajectories for separated training/validation/test seeds and scenario variants; hold out concurrent combinations and one unknown fault family by scenario.
- [ ] Train a small multi-label baseline on observable measurements from the same engine; fit thresholds only on validation data; persist/reuse the fitted model in-process.
- [ ] Evaluate exact match, per-label/macro/micro F1, selective coverage/risk, unknown AUROC/AUPRC and false rejection; save result JSON/manifest. Do not report accuracy as calibrated confidence.
- [ ] Implement anomaly trigger thresholds in the simulator-facing coordinator and test trigger persistence/hysteresis without labels.

### Task 3: Isolated live sessions and WebSocket event stream

**Files:** Create `src/api/live_sessions.py`, `tests/test_live_sessions.py`; modify `src/api/app.py`, `tests/test_research_api.py`.

**Interfaces:** Session REST creation returns session ID, observed snapshot and WebSocket URL. The hub owns at most 24 sessions, one shared 1 Hz wall-clock scheduler, 15-minute TTL, 128-event history, 16-item subscriber queues and per-session speed/pause/fault state. Stream uses schema-versioned `Snapshot`, `StateDelta`, `FaultInjected`, `AnomalyDetected`, `MeasurementRequested`, `MeasurementArrived`, `BeliefUpdated`, `DiagnosisAccepted`, `DiagnosisAbstained` and `SessionReset` records with increasing sequence and simulated timestamp. WebSocket commands are `pause`, `resume`, `set_speed`, `inject_fault`, `reset`.

- [ ] Test session manager directly with a controllable short tick: isolation, sequence ordering, queue overflow resync, TTL/resource caps, pause and reset.
- [ ] Test public serializer excludes hidden KPIs before requested measurement arrival and never includes ground truth/internal fault parameters.
- [ ] Implement bounded shared scheduler, lifecycle cleanup, typed event payloads, history replay cursor and snapshot-on-resync.
- [ ] Add create/state/fault/reset REST routes and `/v1/simulation/sessions/{id}/stream`; validate all command payloads and reject cross-session writes.
- [ ] Run focused API/WebSocket tests with `fastapi.testclient.TestClient` and verify existing Phase IV routes still pass.

### Task 4: Cesium simulation view, map assets and interactions

**Files:** Create `web/index.html`, `web/styles.css`, `web/app.js`, `web/assets/mumbai_buildings.geojson`, `scripts/fetch_mumbai_osm_buildings.py`, browser/static tests; mount static app from `src/api/app.py`.

**Interfaces:** Same-origin REST and WebSocket only. Render Cesium ellipsoid plus OSM imagery, actual OSM building footprints, backend radio sites/sectors/users, and backend heatmap grid values. Attribution must remain visible. No frontend-generated telemetry or RF values.

- [ ] Test invalid/empty OSM extract handling and feature coordinate/height provenance; test HTML has required navigation, disclosure, map legend and controls.
- [ ] Obtain a small licensed Overpass OSM building extract for the agreed South Mumbai bounds or document exact fallback; retain query, timestamp, ODbL attribution and tagged-versus-estimated height metadata.
- [ ] Add Cesium viewer with token-free OSM imagery, no ion assets, suitable camera, building extrusions, network entities, selectable layer and computed heatmap overlay.
- [ ] Add automatic session creation/connect/reconnect/resync, client interpolation, pause/speed/reset/fault drawer, station/device inspectors and incident timeline.
- [ ] Serve all resources same-origin and add clear unsupported-browser/CDN/network fallback instead of fake scene values.

### Task 5: Research mode, verification and delivery

**Files:** Create/modify research-page components in `web/`; update `README.md`, `docs/research-status.md`, `docs/dataset-registry.json`, `.env.example`, deployment notes; add committed artifacts and screenshots where generated.

- [ ] Test research views derive tables from committed experiment JSON and preserve track separation/limitations.
- [ ] Build Research navigation with forecasting at all four horizons, synthetic diagnosis results, sequential acquisition results, dataset provenance and reproduction commands.
- [ ] Run existing full Python suite and new simulator/API tests.
- [ ] Start the local service and open it in a real browser. Verify initial session, live WebSocket updates, camera orbit/pan/zoom/tilt, computed heatmap switching, entity selection, real fault injection and diagnostic events.
- [ ] Measure simulator tick, inference time, message size and update latency under stated local hardware; check two simultaneous isolated sessions and disconnect/reconnect.
- [ ] Run a production static asset check, document OSM attribution/ODbL and Cesium/CDN needs, record exact simulator limitations and avoid unsupported deployment claims.
- [ ] Commit tested functional increments; push Phase V branch. Merge to `main` only after merged-tree verification, per existing repository owner instruction.
