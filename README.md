# Telco-AI Nexus

Telco-AI Nexus is an offline research prototype for uncertainty-aware radio access network (RAN) fault diagnosis. Structured, numeric telemetry is evaluated without invoking an LLM in the diagnosis loop. This is not an O-RAN implementation, deployed 5G/6G system, or network-control component.

## Research benchmark

The CPU benchmark compares Gaussian Naive Bayes, majority, threshold rules, logistic regression, random forest, and histogram gradient boosting. Active evidence policies are tested across measurement budgets in an environment that hides unacquired values. Per-policy calibration and conformalization use separate partitions from training and held-out testing.

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/run_synthetic_benchmark.py --seed 42 --output experiments/synthetic_active_results.json
```

The run writes the result JSON, code/config/data provenance manifest, prediction cache, and figures under `experiments/`. `synthetic_baseline_v1.json` preserves the earlier seed-42 result (54 held-out rows, 0.8704 accuracy, 0.8859 macro-F1, Brier 0.1400, ECE 0.0633). The newer result is also synthetic: Gaussian NB accuracy 0.981 on 54 held-out examples, with calibration worsening NLL in this small experiment. No confidence intervals are reported from the single seed.

Synthetic stress tests perturb SINR or mask measurements. These experiments do not establish robustness on real networks. For current metrics and limitations see [research status](docs/research-status.md), and for prior work see the [literature matrix](docs/literature-review.md).

## Data status

`src/datasets/adapters.py` provides a generic record protocol and local TeleLogs JSON split reader that retains multi-cause labels and raw rows. It is tested with an independent fixture only; it has not been validated on authorized TeleLogs records. TeleLogs and TeleLogsAgent cards restrict redistribution. ColO-RAN may support telemetry and replay analysis, but its described dataset is not used here as if it carried root-cause labels.

## Repository map

```text
src/telemetry/      typed evidence records
src/diagnosis/      probabilistic models and diagnosis pipeline
src/uncertainty/    calibration, proper scores, and conformal sets
src/acquisition/    budgeted hidden-measurement environment and policies
src/datasets/       dataset interfaces and local adapters
src/rag/            preserved legacy RAG baseline
scripts/            reproducible experiment runners
experiments/        versioned results, manifests, caches, and figures
tests/              regression and research pipeline tests
```

The legacy LLM/RAG path remains separate; its confidence score is not calibrated diagnostic probability. The older `src/simulator.py` is a demonstration and is not 5G-LENA or a digital twin. ns-3/5G-LENA and the API layer are not installed or implemented in this increment.

## Attribution

Ninad Naik
