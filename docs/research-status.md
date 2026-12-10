# Research status

Recovery note (10 December 2026): the local Python 3.12 environment runs all 107 collected tests after correcting Pandas 3 timestamp-unit handling in forecasting and SpotLight ingestion. Historical experiment values below were not rerun against raw external datasets during this recovery. See `current-state.md` for verified local behavior and `deployment.md` for production findings.

Updated 2026-12-02. This repository is an offline research prototype. Results below distinguish generated synthetic records, a testbed sample, anonymized operational PM counters, and an interactive virtual network; no result is an operational fault-diagnosis claim.

## Implemented

- Typed telemetry records, Gaussian Naive Bayes diagnosis, abstention, active acquisition, probability calibration, conformal sets, and legacy RAG separation.
- Six diagnostic baselines: Gaussian NB, majority, fixed threshold rules, logistic regression, random forest, and histogram gradient boosting. Seven acquisition policies run over budget configurations using hidden evidence.
- Acquisition ranks only currently feasible measurements; invalid evidence/cost/budget definitions are rejected. Split conformal returns the full class set when the finite-sample quantile rank exceeds available calibration examples. Probability and label inputs are validated.
- Benchmark metadata distinguishes seven policies from policy-budget configurations. SINR stress severity is expressed in generator standard deviations and converted with the configured 3 dB feature scale.
- Calibration uses independent training, temperature calibration, conformal calibration, and test partitions. A regularized temperature option and a resampling sensitivity analysis over calibration sizes 3, 6, 9, 15, and 27 are included. The repeated subsets share the same 27 observations and fixed test set, so their standard deviations are conditional sensitivity summaries, not independent-sample confidence intervals.
- SpotLight CSV adapter preserves source timestamps, layer prefixes, interval labels, provenance, and source revision. The inspected sample is used only for ingestion and anomaly-window replay.
- Live PM reader and temporal forecasting analysis preserve technology/units and use chronological within-sector splits. Uncertainty intervals resample base stations as clusters.
- Machine-readable dataset registry and actual output JSON/figures are under `docs/dataset-registry.json` and `experiments/external/`.
- Phase V provides a deterministic NumPy virtual RAN, server-computed RF heatmaps, simulated mobility and controlled faults, one shared bounded session scheduler, and versioned WebSocket events. The Cesium client uses token-free OpenStreetMap imagery and OSM-derived building footprints with extruded tagged/estimated heights. Its virtual infrastructure is positioned in South Mumbai only to ground the view; site and device coordinates are fictional. The building extract is ODbL-1.0, bounded to the central demonstration area, and credited in `web/assets/ATTRIBUTION.txt`; unknown building heights use clearly marked estimates.
- A simulator-trained Gaussian diagnostic baseline operates on observations and acquired sensor values, with a held-out validation distance rule for unsupported inputs and a budgeted expected-loss evidence policy. Reported hypothesis scores are uncalibrated and must not be read as probabilities of real carrier faults.

## Synthetic benchmark

The versioned generator remains an independent class-conditional Gaussian sanity check with three features and three classes. Across seeds 42–44, Gaussian NB mean accuracy was 0.932 (descriptive 95% t interval 0.792–1.000), raw NLL 0.166 (0.014–0.317), and standard temperature-scaled NLL 0.304 (0.000–0.918). These intervals use only three independent generator seeds and are imprecise. The small temperature-calibration partitions explain instability: standard temperature scaling can select extreme temperatures on small samples. Regularization stabilizes the sample-size sensitivity experiment in seed 42, but shows slight bias with the full 27 calibration examples; this is not evidence of universal improvement.

The refreshed seed-42 run has 54 test records: accuracy 0.981, raw NLL 0.114, temperature-scaled NLL 0.107, and conformal coverage 0.963 with mean set size 0.981. The across-seed calibration and coverage statistics above are more informative than this single result. At budget 1, cheapest-first accuracy averaged 0.889 over the three seeds (descriptive 95% t interval 0.767–1.000). These data are synthetic and do not establish RAN performance. Shift and missingness stress tests are also synthetic perturbations only.

## External validation

### SpotLight sample

At upstream revision `28ce5c39c8c308ac6d4ccdf55a0ae39725068520`, the checked-in sample contained 7,844 radio rows, 3,235 platform rows, and 60 anomaly intervals. After invalid timestamp removal, nearest-time alignment (500 ms tolerance) produced 7,843 radio rows with 257 rows inside labeled intervals and platform evidence for 6,947 rows. This validates parsing/alignment/replay only: one sample scenario, interval-only labels, no subtype labels, no classifier metrics. No explicit license file was found, so raw sample data is not committed.

### Live PM Dataset_01

Zenodo record `17815388`, version v1, is licensed CC BY 4.0. Dataset_01 contains 151,026 rows per technology (LTE 2100 MHz and NR 1800 MHz), with 25 base stations and 75 sector groups per technology, 15-minute timestamps, and no fault labels. In a chronological per-sector one-step utilization forecast, LTE persistence MAE was 3.162 percentage points versus a train-sector-median baseline of 5.693 across 26,261 test pairs; the base-station-cluster bootstrap 95% CI for paired MAE difference (persistence minus median) was [-3.089, -1.932]. NR persistence MAE was 0.892 versus 1.289 across 29,515 pairs, CI [-0.719, -0.202]. These are unlabeled forecasting results; they do not evaluate anomaly detection or diagnosis. The source archive is not committed.

NIST's public catalog describes LTE baseline encryption-enabled and anomalous cipher-off experimental states. The three official tranche ZIPs were checked by HTTP HEAD: 1,603,668,649, 1,537,737,653, and 852,087,867 bytes (about 3.66 GB total); they were not downloaded. Such an experiment would be LTE security-state detection, not generic 5G fault diagnosis. TeleLogs and TeleLogsAgent remain gated; access controls were not bypassed. ColO-RAN is documented as emulated traffic/scheduling data without root-cause labels and was not downloaded.

## Phase IV experiments

### Operational multi-horizon forecasting

The cached Dataset_01 archive was revalidated (MD5 `cba4e8c2887c0d9382c6a63736fe5ad5`; SHA-256 `e54a08b7df91526a02b3c214cd54bb42e0ddd938fe4d00e4e91ce44fc6c7abae`). Exact timestamp pairs and chronological train/validation/calibration/test partitions with horizon purging were used. On the held-out test, histogram gradient boosting beat persistence at each horizon. LTE MAE (persistence → HGB) was 3.229→2.939, 3.983→3.423, 4.515→3.751, and 5.397→4.128 percentage points at 15/30/60/120 min. NR was 0.939→0.903, 1.138→1.042, 1.288→1.142, and 1.476→1.245. HGB skill versus persistence ranged 0.090–0.235 LTE and 0.039–0.156 NR. At 15 minutes, station-cluster and shared-week block 95% intervals for the paired HGB-minus-persistence MAE differences were [-0.356,-0.216] and [-0.301,-0.271] LTE, and [-0.064,-0.006] and [-0.046,-0.031] NR. The estimands are paired differences, not absolute MAE intervals. Results and complete model/partition metrics are in `experiments/external/live_pm_multi_horizon.json`; the manifest records code and source hashes. Figures are in `experiments/external/figures/`.

The fixed utilization event is >=80% RB utilization for three consecutive 15-minute readings. It is an operational utilization event, not a fault. It was not evaluable: LTE had 2 train, 0 validation, 0 calibration, and 15 test positive horizon windows; NR had zero in every partition. No event model was fit, and no threshold was relaxed after test inspection.

Intervals use the 80% nominal rank of daily maximum absolute calibration residuals. Only four calibration-day blocks were available; the resulting HGB radii were roughly 72–81 pp LTE and 38–54 pp NR, with coverage near 1.0. These intervals are too wide to be operationally useful and offer no IID or distribution-free time-series guarantee. Issuance-load stratification shows rising HGB error through load quartiles (e.g. LTE 15-minute q1 1.00 pp to q4 5.29 pp); high-load test support is only 29 rows at the fixed >=80% threshold.

### Causal SpotLight alignment

`experiments/external/spotlight_alignment_coverage.json` reports coverage by nearest versus backward-only alignment for tolerances 0–1000 ms, without using labels to select a method or tolerance. At 500 ms, both matched about 88.6% of radio rows; nearest included 3,328 future platform timestamps while backward had zero. This is an alignment sensitivity analysis on one sample, not an anomaly-classification result.

### Correlated synthetic multi-label and unknown-fault evaluation

Three seeds (42–44), each with 900 generated episodes (64 steps each), used episode-disjoint partitions, a held-out `unknown_capacity_drift` category, and a multi-output random forest over five legitimate fault labels. Across these three runs, known-fault test exact-match accuracy ranged 0.427–0.485, macro-F1 0.677–0.715, and micro-F1 0.676–0.719. Mahalanobis distance AUROC ranged 0.773–0.815 (AUPRC 0.709–0.756), while confidence/entropy score AUROC ranged below 0.5. The validation-selected confidence threshold rejected only 3.8–11.8% of unknown episodes and falsely rejected 3.0–7.6% of known episodes; unknown acceptance remained 88.2–96.2%. Unknown rejection is therefore weak. These ranges summarize three synthetic seeds and are not confidence intervals. This controlled synthetic generator is not a simulator or measured network data. Each JSON has a matching manifest and figures in `experiments/synthetic/`.

### Sequential delayed-evidence diagnosis

The seed-42 run uses 300 episodes / 24 steps, synthetic group-disjoint train/validation/calibration/test splits, partial observations, delays, stale/failed measurements, costs, and stopping. Thresholds were selected on validation for an 80% target acceptance coverage; the resulting confidence cutoffs were 0.171 for Gaussian NB and 0.235 for logistic regression. No acquisition policy dominated both risk and resource use. For logistic regression, delay-aware loss reduction had mean loss 0.798, 0.862 diagnostic coverage, cost 0.26, and time 9.7 s; initial-only had loss 0.802, coverage 0.615, and zero acquisition cost. Greedy information gain had loss 0.801 and coverage 0.938 at cost 0.69/time 68.5 s. Complete evidence had lower loss (0.569) but cost 15.9 and is an idealized upper bound. Gaussian NB policies ranged from loss 0.841–0.869; expected-loss policies stopped early at loss 0.862, coverage 1.0, cost 0.15. These preliminary synthetic comparisons are under a declared loss/coverage rule, not evidence of field diagnostic benefit. Traces omit true labels. Result, episode bootstrap summaries, manifest, and trace are in `experiments/synthetic/`.

### Research API and simulator

The FastAPI app exposes health, dataset/experiment registry, allowlisted committed artifact reads, saved forecast retrieval, SpotLight replay, Phase IV hidden-evidence sessions, and Phase V live simulation session create/state/heatmap/command routes plus `/v1/simulation/sessions/{id}/stream`. Phase V WebSocket messages carry `telco-ai.event.v1` sequence numbers and simulated timestamps; bounded history supports reconnect replay and queue overflow resynchronizes from a snapshot. The app lifespan owns one bounded scheduler. It is a research harness, not a live network connection or network control plane. Start with `python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000`.

The Phase V live model uses an approximate 3GPP TR 38.901 UMi street-canyon link budget with seeded shadowing and simplified sector geometry. It omits detailed ray tracing, building blockage, handover procedures, scheduler-specific MAC/PHY behavior, real traffic traces, and calibrated operational models. OSM building extrusions are visual context only and are not modeled as RF obstructions. A Cesium CDN and network access to OSM tiles are needed for the map; the API and non-map interface remain local.

The OSM building footprints are visualization context only. OSM heights tagged as `height` are preserved; `building:levels` values are multiplied by 3 m, and missing heights use a 9 m default. These extrusions are not surveyed building heights and are not used by the RF engine. The research page reads forecast, multi-fault, and sequential-acquisition tables from allowlisted committed JSON artifacts; displayed values retain each artifact's synthetic/data-track limitations.

The checked Windows environment has WSL with only `docker-desktop`, Docker CLI but no running Docker engine, and no CMake/C++ compiler or `ns3` executable. No ns-3/5G-LENA simulation was run. The official 5G-LENA compatible release page lists `5g-lena-v5.3.y` with `ns-3.49`; this is a documented setup target, not an installation or smoke-test result.

## Remaining work and limitations

All Phase IV synthetic diagnosis results remain structurally generated and narrow. The real PM dataset is unlabeled and does not support fault diagnosis. The event task lacks positive support across train/calibration partitions. Forecast intervals are too wide and based on only four calibration blocks. SpotLight has one sample scenario and no cause labels. NIST tranches are public but too large for an unplanned local pull; no NIST result is claimed. Simulator execution remains blocked by the local toolchain. The API is a research harness, not production or network control. No 5G/6G deployment, O-RAN compliance, root-cause field validation, or research novelty is claimed.

## Reproduction

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/run_synthetic_benchmark.py --seed 42 --output experiments/synthetic_active_results.json
python scripts/run_synthetic_benchmark.py --seed 43 --output experiments/replicates/seed_43.json
python scripts/run_synthetic_benchmark.py --seed 44 --output experiments/replicates/seed_44.json
python scripts/summarize_replicates.py experiments/synthetic_active_results.json experiments/replicates/seed_43.json experiments/replicates/seed_44.json
```

To reproduce external analyses, obtain the sources under their stated terms and pass their local file paths to `scripts/validate_spotlight_sample.py --data-dir ...` or `scripts/analyze_live_pm_dataset.py --lte ... --nr ... --archive ...`. The scripts record source/archive checksums and output JSON plus figures. Large raw datasets are not stored in Git.

Phase IV runners (replace the local data paths with the cached Dataset_01 files):

```powershell
python scripts/analyze_spotlight_alignment.py --data-dir <SpotLight-repo>/sample
python scripts/run_live_pm_forecast_benchmark.py --lte <Dataset_01_LTE_2100.csv> --nr <Dataset_01_NR_1800.csv> --archive <Dataset_01.zip>
python scripts/run_temporal_fault_benchmark.py --episodes 900 --steps 64 --seed 42 --output experiments/synthetic/correlated_temporal_seed42.json
python scripts/run_temporal_fault_benchmark.py --episodes 900 --steps 64 --seed 43 --output experiments/synthetic/correlated_temporal_seed43.json
python scripts/run_temporal_fault_benchmark.py --episodes 900 --steps 64 --seed 44 --output experiments/synthetic/correlated_temporal_seed44.json
python scripts/run_sequential_diagnosis.py --episodes 300 --steps 24 --seed 42 --output experiments/synthetic/sequential_diagnosis_seed42.json --traces experiments/synthetic/sequential_diagnosis_traces_seed42.jsonl
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```
