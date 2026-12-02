# Phase V Live Lab Design

## Product boundary

Telco-AI Nexus Live is a local, browser-based research environment. Opening the page creates an isolated, automatically advancing virtual network session. The simulated infrastructure is placed at illustrative coordinates in South Mumbai; the towers are hypothetical and are not carrier sites. Historical operational telemetry remains an independent research mode and is never placed on the map.

## Architecture

- `src/simulator/live_network.py` is a deterministic, vectorized simulation engine. It owns network topology, user mobility, resource allocation, faults, radio measurements and computed heatmaps.
- `src/simulator/diagnostics.py` trains and caches a simulator-compatible multi-label model using observable output features only. Internal fault labels and physical latent variables remain evaluator-only.
- `src/api/live_sessions.py` owns session isolation, a single bounded scheduler, monotonically sequenced event history, bounded WebSocket subscriber queues, TTL and input limits.
- FastAPI REST endpoints create/reset sessions and expose current observed state, registry and recorded experiments. `/v1/simulation/sessions/{id}/stream` streams snapshots, deltas and typed incident events. Commands on a connection are validated and scoped to its session.
- `web/` is buildless HTML/CSS/ES modules. CesiumJS is loaded from its pinned official CDN release. The globe uses OpenStreetMap imagery and a small OSM building-footprint extract with explicit attribution; it does not require a Cesium ion token. OSM buildings with no tagged height are rendered as footprints with a modest estimated extrusion and are marked as estimated in provenance.

## Initial model

Use 3.5 GHz, 20 MHz, 30 dBm per sector, 20 m sites and 1.5 m devices. Approximate outdoor urban links with the 3GPP TR 38.901 UMi street-canyon LOS/NLOS path-loss formulas and distance-based LOS probability; use fixed seeded shadowing per link. Clamp model distances to the documented 10 m–5 km validity range. This is a simplified baseline: it omits building-aware ray tracing, fast fading, detailed antenna patterns, scheduler standards and verified carrier parameters. Report wideband received power, not RSRP. Convert dBm to mW for SINR interference sums; compute thermal noise from -174 dBm/Hz plus bandwidth and noise figure. Throughput is a Shannon-derived reference with a fixed efficiency cap, then constrained by radio, transport and compute capacity.

Use nine 120-degree sectors at three hypothetical sites and 60 devices on deterministic pedestrian/vehicle-like trajectories within the South Mumbai view. Keep a named, seeded fault registry for congestion, coverage degradation, interference, transport bottleneck and compute availability. Inject one reproducible demo degradation after a short healthy period; subsequent faults are visitor actions. Trigger diagnosis only from observable metric thresholds. No diagnosis feature may include scenario ID, injected fault name, random seed, radio/transport capacity latent state, or future samples.

## UI

The visitor enters the simulation immediately. A restrained top bar provides Simulation, Research and GitHub links plus connection status. The map fills the view. A compact layer selector/legend and speed control sit on the map; advanced actions live in a collapsible drawer. Cell/device selection opens a dismissible inspector. Actual incident, requested/arrived evidence and model beliefs appear in an incident rail only after events occur. Research mode reads committed JSON artifacts and reports methods, source, metrics and limitations.

## Acceptance and known boundary

Unit tests must pin propagation arithmetic, deterministic state evolution, fault effects, heatmap correctness, hidden-label separation, session isolation, WebSocket ordering/replay and validated pause/reset/fault commands. Browser validation must open the site, confirm live WebSocket updates, computed heatmap selection, 3D camera controls, entity inspection and fault-to-diagnosis flow. Record local wall-clock tick/inference/update latency and approximate payload size. This phase does not claim a physical digital twin, standards-compliant RAN, actual Mumbai carrier layout, production deployment or 5G-LENA execution.
