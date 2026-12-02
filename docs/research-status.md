# Research status

Updated 2026-12-02. This repository is an offline research prototype. Results below distinguish generated synthetic records, a testbed sample, and anonymized operational PM counters; no result is an operational fault-diagnosis claim.

## Implemented

- Typed telemetry records, Gaussian Naive Bayes diagnosis, abstention, active acquisition, probability calibration, conformal sets, and legacy RAG separation.
- Six diagnostic baselines: Gaussian NB, majority, fixed threshold rules, logistic regression, random forest, and histogram gradient boosting. Seven acquisition policies run over budget configurations using hidden evidence.
- Acquisition ranks only currently feasible measurements; invalid evidence/cost/budget definitions are rejected. Split conformal returns the full class set when the finite-sample quantile rank exceeds available calibration examples. Probability and label inputs are validated.
- Benchmark metadata distinguishes seven policies from policy-budget configurations. SINR stress severity is expressed in generator standard deviations and converted with the configured 3 dB feature scale.
- Calibration uses independent training, temperature calibration, conformal calibration, and test partitions. A regularized temperature option and a resampling sensitivity analysis over calibration sizes 3, 6, 9, 15, and 27 are included. The repeated subsets share the same 27 observations and fixed test set, so their standard deviations are conditional sensitivity summaries, not independent-sample confidence intervals.
- SpotLight CSV adapter preserves source timestamps, layer prefixes, interval labels, provenance, and source revision. The inspected sample is used only for ingestion and anomaly-window replay.
- Live PM reader and temporal forecasting analysis preserve technology/units and use chronological within-sector splits. Uncertainty intervals resample base stations as clusters.
- Machine-readable dataset registry and actual output JSON/figures are under `docs/dataset-registry.json` and `experiments/external/`.

## Synthetic benchmark

The versioned generator remains an independent class-conditional Gaussian sanity check with three features and three classes. Across seeds 42–44, Gaussian NB mean accuracy was 0.932 (descriptive 95% t interval 0.792–1.000), raw NLL 0.166 (0.014–0.317), and standard temperature-scaled NLL 0.304 (0.000–0.918). These intervals use only three independent generator seeds and are imprecise. The small temperature-calibration partitions explain instability: standard temperature scaling can select extreme temperatures on small samples. Regularization stabilizes the sample-size sensitivity experiment in seed 42, but shows slight bias with the full 27 calibration examples; this is not evidence of universal improvement.

The refreshed seed-42 run has 54 test records: accuracy 0.981, raw NLL 0.114, temperature-scaled NLL 0.107, and conformal coverage 0.963 with mean set size 0.981. The across-seed calibration and coverage statistics above are more informative than this single result. At budget 1, cheapest-first accuracy averaged 0.889 over the three seeds (descriptive 95% t interval 0.767–1.000). These data are synthetic and do not establish RAN performance. Shift and missingness stress tests are also synthetic perturbations only.

## External validation

### SpotLight sample

At upstream revision `28ce5c39c8c308ac6d4ccdf55a0ae39725068520`, the checked-in sample contained 7,844 radio rows, 3,235 platform rows, and 60 anomaly intervals. After invalid timestamp removal, nearest-time alignment (500 ms tolerance) produced 7,843 radio rows with 257 rows inside labeled intervals and platform evidence for 6,947 rows. This validates parsing/alignment/replay only: one sample scenario, interval-only labels, no subtype labels, no classifier metrics. No explicit license file was found, so raw sample data is not committed.

### Live PM Dataset_01

Zenodo record `17815388`, version v1, is licensed CC BY 4.0. Dataset_01 contains 151,026 rows per technology (LTE 2100 MHz and NR 1800 MHz), with 25 base stations and 75 sector groups per technology, 15-minute timestamps, and no fault labels. In a chronological per-sector one-step utilization forecast, LTE persistence MAE was 3.162 percentage points versus a train-sector-median baseline of 5.693 across 26,261 test pairs; the base-station-cluster bootstrap 95% CI for paired MAE difference (persistence minus median) was [-3.089, -1.932]. NR persistence MAE was 0.892 versus 1.289 across 29,515 pairs, CI [-0.719, -0.202]. These are unlabeled forecasting results; they do not evaluate anomaly detection or diagnosis. The source archive is not committed.

NIST's public catalog describes LTE baseline encryption-enabled and anomalous cipher-off experimental states, but its tranches were not downloaded or evaluated here. Such a task would be LTE security-state detection, not generic 5G fault diagnosis. TeleLogs and TeleLogsAgent remain gated; access controls were not bypassed. ColO-RAN is documented as emulated traffic/scheduling data without root-cause labels and was not downloaded.

## Remaining work and limitations

No correlated or temporal synthetic fault generator, selective-risk stopping evaluation, delay/staleness/failure environment, unknown-fault holdout, multi-label model, NIST tranche analysis, 5G-LENA execution, or FastAPI service is implemented in this increment. No network simulator was available or run. No distribution-free conformal guarantee is claimed under distribution shift. The current benchmark is small, with only 54 held-out samples per seed, and must not be presented as realistic RAN diagnosis or scientific novelty.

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
