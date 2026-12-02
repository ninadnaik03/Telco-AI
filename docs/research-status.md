# Research status

Updated 2026-12-02. The benchmark is an offline CPU prototype, not an operational RAN system.

## Implemented

- Structured telemetry records retain timestamps, units, provenance, cell IDs, and missingness.
- Gaussian Naive Bayes, majority, fixed threshold rules, logistic regression, random forest, and histogram gradient boosting expose multiclass probabilities.
- An isolated hidden-measurement environment enforces unavailable measurements and cost budgets. Policies include random, fixed order, cheapest first, greedy information gain, cost-adjusted information gain, initial-evidence-only, and complete evidence.
- Every policy/budget has separate temperature-scaling, conformal-calibration, and held-out test examples. The adaptive policy is replayed independently on each partition; test values and labels do not guide acquisitions.
- The synthetic experiment writes a result manifest, predictions/metrics, split hashes, and generated figures under `experiments/`.
- Generic record protocol plus a local TeleLogs JSON split adapter preserves lists of root causes and raw nested fields.
- Existing legacy RAG/LLM flow remains separate and is not part of calibrated numeric diagnosis.

## Synthetic experiment

`synthetic-baseline-v1.json` preserves the prior seed-42, 54-row result. `synthetic_active_results.json` contains the new seed-42 experiment, run against code worktree fingerprint recorded in its manifest. The synthetic generator draws independent class-conditional normal KPIs; it is not a network simulator.

On the seed-42 54-row held-out set, Gaussian NB accuracy was 0.981 and macro-F1 0.981; random forest accuracy was 0.944; logistic regression 0.926; gradient boosting 0.907; threshold rules 0.907; majority 0.333. Gaussian NB raw Brier/NLL were 0.062/0.114; its calibrated NLL was 0.107. Three independent generator seeds (42–44) produced mean accuracy 0.932 (descriptive seed-level t interval 0.792–1.000), raw NLL 0.166 (0.014–0.317), and calibrated NLL 0.304 (0.000–0.918). The very wide calibrated-NLL interval and two seeds with worse calibrated NLL show unstable calibration with only 27 temperature-calibration cases. Seed-level conformal coverage averaged 0.932 (0.715–1.000), with just 27 conformal examples per run; this does not establish a useful deployment guarantee.

At cost budget 1, seed-42 cheapest-first accuracy was 0.944 (mean cost 1); across three seeds its mean accuracy was 0.889 (descriptive 95% t interval 0.767–1.000). Complete evidence averaged 0.932 accuracy at cost 6. Cost-adjusted information gain matched cheapest-first on this small three-feature generator. Under a controlled 1.5-SD SINR shift, seed-42 Gaussian NB accuracy fell to 0.759; at 75% independently missing feature values, it was 0.556. These are artificial perturbations of synthetic data, not evidence of operational robustness. Intervals use generator seed as the independent unit and are necessarily imprecise with three seeds.

## External data and simulation status

- TeleLogs is synthetic drive-test RCA data with eight causes, user-plane time series, and network configuration; its card documents train/test JSON splits and gated access. No benchmark records were downloaded or evaluated. The adapter is exercised only against an independent, clearly synthetic fixture; upstream field mapping is not validated against authorized raw records. TeleLogs records must not be redistributed.
- TeleLogsAgent evaluates tool-using language agents over TS1–TS3 scenarios. It is not treated as a conventional tabular classifier dataset and has no integration/results in this increment.
- ColO-RAN captures 7 base stations and 42 UEs with traffic slices/scheduling policy experiments. It supports telemetry/replay research, but the described data does not provide RCA labels; this repository does not assign fault labels to it.
- No ns-3 or 5G-LENA executable, CMake, or C/C++ compiler was available on this Windows environment. No simulator output is claimed. Current official 5G-LENA 5.3.y documentation pairs with ns-3.49; use the official Linux setup and version-matched release instructions before implementing the simulator adapter.

## Not implemented

No learned acquisition policy, selective-risk stopping experiment, multi-label model, delayed/stale observation simulator, topology or unknown-fault evaluation, external dataset evaluation, 5G-LENA adapter, FastAPI service, or visualization frontend. The current acquisition environment is numeric and single-step per requested measurement; no claim is made about genuine network delays or correlated telemetry. No neural or graph model is justified by available data.

## Reproduction

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/run_synthetic_benchmark.py --seed 42 --output experiments/synthetic_active_results.json
python scripts/run_synthetic_benchmark.py --seed 43 --output experiments/replicates/seed_43.json
python scripts/run_synthetic_benchmark.py --seed 44 --output experiments/replicates/seed_44.json
python scripts/summarize_replicates.py experiments/synthetic_active_results.json experiments/replicates/seed_43.json experiments/replicates/seed_44.json
```

Results identify the base Git commit and a hash of the benchmark/model source files used. `git status` may be dirty; the result manifest records that code fingerprint, not just `HEAD`.
