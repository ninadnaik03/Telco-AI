# Telco-AI Nexus

Telco-AI Nexus is an offline research prototype for uncertainty-aware radio access network (RAN) fault diagnosis. Structured, numeric telemetry is evaluated without invoking an LLM in the diagnosis loop. This is not an O-RAN implementation, deployed 5G/6G system, or network-control component.

## Research benchmark

The CPU benchmark compares Gaussian Naive Bayes, majority, threshold rules, logistic regression, random forest, and histogram gradient boosting. Active evidence policies are tested across measurement budgets in an environment that hides unacquired values. Per-policy calibration and conformalization use separate partitions from training and held-out testing.

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/run_synthetic_benchmark.py --seed 42 --output experiments/synthetic_active_results.json
```

The run writes the result JSON, code/config/data provenance manifest, prediction cache, and figures under `experiments/`. `synthetic_baseline_v1.json` preserves the earlier seed-42 result (54 held-out rows, 0.8704 accuracy, 0.8859 macro-F1, Brier 0.1400, ECE 0.0633). The newer result is also synthetic: Gaussian NB accuracy 0.981 on 54 held-out examples. Across three seeds, standard temperature scaling worsened mean NLL (0.166 raw to 0.304 calibrated); see [research status](docs/research-status.md) for the descriptive intervals and calibration limitations.

Synthetic stress tests perturb SINR or mask measurements. These experiments do not establish robustness on real networks. For current metrics and limitations see [research status](docs/research-status.md), and for prior work see the [literature matrix](docs/literature-review.md).

## Data status

`src/datasets/spotlight.py` ingests the public SpotLight sample for cross-layer timestamp alignment and anomaly-window replay; its labels are intervals, not fault subtypes. `src/datasets/live_pm.py` reads the CC BY 4.0 Live PM Dataset_01 and evaluates unlabeled 15-minute utilization forecasts. Raw external records are not committed. TeleLogs and TeleLogsAgent remain gated; ColO-RAN is not treated as root-cause-labeled. See the [dataset registry](docs/dataset-registry.json) and [research status](docs/research-status.md) for provenance, results, and limits.

## Repository map

```text
src/telemetry/      typed evidence records
src/diagnosis/      probabilistic models and diagnosis pipeline
src/uncertainty/    calibration, proper scores, and conformal sets
src/acquisition/    budgeted hidden-measurement environment and policies
src/forecasting/    exact-pairing multi-horizon PM forecasting
src/synthetic/      correlated temporal synthetic fault episodes
src/api/            typed FastAPI research endpoints and event records
src/datasets/       dataset interfaces and local adapters
src/rag/            preserved legacy RAG baseline
scripts/            reproducible experiment runners
experiments/        versioned results, manifests, caches, and figures
tests/              regression and research pipeline tests
```

The legacy LLM/RAG path remains separate; its confidence score is not calibrated diagnostic probability. The Phase V Network Lab adds a deterministic virtual RAN, server-computed radio heatmaps, automatic movement, controlled fault injection, hidden-evidence diagnosis, and a versioned WebSocket stream. Run `python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000` and open `http://127.0.0.1:8000/` for the project introduction, `/lab.html` for the simulator, or `/research.html` for experiment results. The Cesium map defaults to Esri World Imagery with an OpenStreetMap street-map option; source attribution is displayed. Site and UE coordinates are hypothetical. This is a simplified UMi link-budget simulation, not a full channel simulator, digital twin, 5G-LENA run, validated RF plan, or network control plane. See [research status](docs/research-status.md) for limitations and API scope.

## Attribution

Ninad Naik
