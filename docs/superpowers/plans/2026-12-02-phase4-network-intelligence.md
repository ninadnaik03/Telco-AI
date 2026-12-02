# Phase IV Network Intelligence Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend Telco-AI with causal cross-layer replay, defensible multi-horizon operational forecasting, and testable foundations for delayed risk-aware diagnosis and a research API.

**Architecture:** Keep operational forecast, SpotLight anomaly replay, and controlled synthetic diagnosis as separate tracks. Build reusable data/evaluation contracts in the existing dataset modules, add focused forecast and event modules, then expose stable outputs through optional API schemas. Preserve the Phase III benchmark interfaces and use the available pandas/scikit-learn stack.

**Tech Stack:** Python 3.11+, pandas, NumPy, scikit-learn, matplotlib, FastAPI/Pydantic only for the service increment.

**Spec:** Phase IV pasted brief, dated 2026-12-02 (attachment `cc1fbfac-dfd1-4f5b-a69f-27fe87dffb6e`).

## Global Constraints

- Keep forecasting, anomaly replay, and controlled fault diagnosis as distinct experiments.
- Use no future telemetry, held-out labels, or hidden measurements for decisions.
- Preserve data source, version, units, timestamps, and actual limitations.
- Do not describe generated traces as validated 5G simulation or real fault diagnosis.
- Preserve the existing benchmark commands and existing telemetry APIs.
- Use independent temporal/scenario partitions and identify the true resampling unit.
- Do not claim IID conformal guarantees for autocorrelated measurements.

## Review Focus

- Backward SpotLight alignment accidentally pairs future platform readings: test platform source time never exceeds radio time.
- Irregular or duplicated PM timestamps inflate horizons: test uniqueness and exact horizon matching.
- Lag, rolling, and target-derived event features leak future values: test every feature's source timestamp is at or before issuance.
- Calibration intervals reuse training/test residuals: test disjoint chronological partitions and report temporal limits.
- API responses expose hidden evidence or labels: test redacted session responses and explicit event schemas.

---

### Task 1: Causal SpotLight alignment and PM data integrity

**Files:** Modify `src/datasets/spotlight.py`, `src/datasets/live_pm.py`; tests in `tests/test_spotlight_adapter.py`, `tests/test_live_pm_dataset.py`.

- [ ] Add a backward-only alignment option retaining source timestamps, signed offsets, age, missingness, tolerance, and method; retain nearest alignment for retrospective mode.
- [ ] Reject invalid entity IDs/sectors and detect duplicate entity/timestamp rows; normalize nonfinite KPI values to missing and report counts.
- [ ] Test no future platform source time is used by online mode; test unmatched rows and data-integrity findings.
- [ ] Rerun focused tests and both cached external ingestion scripts.

### Task 2: Multi-horizon operational forecasting benchmark

**Files:** Create `src/forecasting/live_pm.py`, `scripts/run_live_pm_forecast_benchmark.py`, `tests/test_live_pm_forecasting.py`; update experiment registry/status.

- [ ] Build exact 15/30/60/120-minute target pairs by sector without interpolation across gaps.
- [ ] Compare persistence, training-sector median, seasonal persistence, rolling mean, Ridge autoregression, and HistGradientBoosting on identical cases.
- [ ] Use chronological train/validation/calibration/test blocks; fit transformations on training only; generate causal lag/time features once.
- [ ] Report observation-, sector-, and station-macro MAE, RMSE, median absolute error, skill vs persistence, per-horizon results, and station-cluster paired intervals.
- [ ] Add block/rolling residual intervals from calibration only; report empirical coverage and width with explicit autocorrelation caveats.
- [ ] Generate JSON manifest, predictions, and actual comparison/skill/interval figures from the cached Dataset_01 archive.

### Task 3: Prospective utilization events

**Files:** Extend forecast runner/module; add `tests/test_live_pm_events.py`.

- [ ] Predefine sustained threshold-crossing events and forecast horizons in configuration before test scoring.
- [ ] Use only issuance-time features; evaluate event precision/recall, PR-AUC, false alarms per sector-day, missed events, calibration, and warning lead time.
- [ ] If test event counts are insufficient, report insufficiency without threshold tuning.

### Task 4: Delayed risk-aware diagnosis research core

**Files:** Create focused modules under `src/acquisition/` and tests under `tests/`.

- [ ] Define a model-independent `predict_proba` protocol and conditional evidence estimator trained from training data only.
- [ ] Implement deterministic discrete-event measurement requests/arrivals/failures/staleness with hidden values and replay traces.
- [ ] Compare fixed/random/cheap/IG/cost-IG/expected-loss-reduction/delay-aware/complete/initial-only policies and stopping/abstention against small exhaustive cases.
- [ ] Measure risk, coverage, cost, latency, failure behavior, and false confident diagnoses on scenario-disjoint synthetic cases.

### Task 5: Correlated temporal synthetic benchmark and unknown faults

**Files:** Create versioned generator and runner under `src/synthetic/` and `scripts/`; add tests and manifests.

- [ ] Generate correlated, temporally persistent latent load, radio, transport, and compute variables with overlapping and concurrent faults.
- [ ] Hold out complete scenarios/categories; report known-class diagnosis separately from unknown detection and multi-label evaluation.
- [ ] Document assumptions and compare multiple model families without implying physical validation.

### Task 6: Research API contracts and delivery

**Files:** Create `src/api/`, optional dependency metadata, integration tests, update research status and reproduction guide.

- [ ] Expose health/version, dataset/experiment metadata, forecasts, replay, diagnostic sessions, pending/arrived events, and results from actual modules.
- [ ] Version typed event contracts; verify session endpoints never return hidden values or labels.
- [ ] Reassess simulator availability; record exact result or blocker without fabricating simulation output.
- [ ] Run the full test suite, inspect artifacts, make coherent commits, push the development branch, and merge only validated commits.

## Approaches

- **One integrated rewrite:** rejected because it entangles unrelated data and evaluation tracks and increases leakage risk.
- **Incremental shared contracts (selected):** preserves current readers/benchmark, adds capabilities by distinct experiment, and lets each result be validated before the next layer.
- **Forecast-only prototype:** useful as a fast spike but insufficient for the Phase IV objective; forecasting is the first implementation increment, not the entire delivery.

The incremental approach is selected based on the existing repository structure and the brief's requirement to keep evaluation tracks separate. Continue autonomously using conservative defaults: exact cadence pairing, fixed 80/10/10 chronological blocks where sample volume allows, 80% sustained utilization as a predeclared exploratory event threshold, and a fixed finite diagnostic loss matrix documented in manifests.
