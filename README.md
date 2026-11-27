# Cloud IDS with Explainable AI (XGBoost + SHAP + LIME)

[![CI](https://github.com/sahebsingh2000/cloud-ids-explainable-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/sahebsingh2000/cloud-ids-explainable-ai/actions/workflows/ci.yml)

A clean, leak-free, production-packaged **Explainable AI Intrusion Detection System (IDS)** built with **XGBoost**, **SHAP**, and **LIME**, refactored from my **University of Manchester MSc Advanced Computer Science (Computer Security) dissertation (2024)**: *"Addressing Virtualization Vulnerabilities in Cloud Servers"*.

The system evaluates network-flow telemetry from the **[CSE-CIC-IDS2018](https://registry.opendata.aws/cse-cic-ids2018/)** dataset (AWS Open Data Registry, generated with CICFlowMeter-V3) to detect cloud server threats while giving security analysts both **global feature attributions (SHAP)** and **per-alert local justifications (LIME)**.

---

## Architecture & Leak-Free Pipeline

```
Raw CICFlowMeter CSV (or --synthetic-demo)
   │
   ▼  src/cloud_ids/preprocessing.py
Clean repeated headers, coerce numeric columns, drop inf/NaN,
drop ['Label', 'Timestamp'] -> X, encode labels -> y
   │
   ▼  Stratified 80/20 split FIRST (zero test leakage)
   ├── Train Split (X_train, y_train)
   │      ├── RandomUnderSampler (fit_resample on train only)
   │      ├── StandardScaler (fit_transform on train only)
   │      ├── XGBoost Feature Selector -> top-K indices via X.columns[indices]
   │      └── Final XGBoost Classifier (multi:softprob, hist, auto/cpu/cuda)
   │
   └── Holdout Test Split (X_test, y_test)
          ├── Scaled ONLY via train-fitted scaler.transform(X_test)
          ├── Sliced by train-selected top-K feature indices
          ├── Evaluated -> metrics.json + confusion_matrix.png
          └── Explained -> SHAP TreeExplainer + LIME TabularExplainer (PNG & HTML)
```

---

## Repository Layout

```text
.
├── .github/workflows/ci.yml        # Automated pytest + synthetic CLI pipeline check
├── pyproject.toml                  # Package metadata & console entrypoint (cloud-ids)
├── requirements.txt                # Runtime & test dependencies
├── src/cloud_ids/
│   ├── preprocessing.py            # CSV loader, numeric coercion, inf/NaN cleanup, synthetic generator
│   ├── pipeline.py                 # Leak-free split, RUS, scaler, top-K selection, XGBoost, metrics/plots
│   ├── explainability.py           # SHAP TreeExplainer & LIME TabularExplainer using X.columns
│   └── cli.py                      # Argparse CLI (`python -m cloud_ids.cli`)
└── tests/
    └── test_pipeline.py            # Leakage, column-alignment, preprocessing, and E2E XAI tests
```

---

## Quickstart

### 1. Create a virtual environment and install dependencies

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install -e . --no-deps
```

### 2. Run the end-to-end synthetic demo (< 10 seconds, no 350 GB download needed)

Generates a realistic imbalanced CICFlowMeter-style dataset (`Benign`, `BruteForce`, `DoS`, `Bot`, including a `Timestamp` metadata column to exercise column alignment) and outputs `metrics.json`, `confusion_matrix.png`, `feature_importances.png`, SHAP summary plots, and per-class LIME HTML/PNG explanations:

```bash
python -m cloud_ids.cli --synthetic-demo --output-dir artifacts
```

### 3. Run on a real CSE-CIC-IDS2018 CSV

Download any CICFlowMeter CSV from the [CSE-CIC-IDS2018 AWS Open Data Registry](https://registry.opendata.aws/cse-cic-ids2018/) and run:

```bash
python -m cloud_ids.cli \
  --data-path path/to/Friday-02-03-2018_TrafficForML_CICFlowMeter.csv \
  --device auto \
  --top-k 20 \
  --output-dir artifacts/botnet_run
```

### CLI Options

| Flag | Default | Description |
|---|---|---|
| `--data-path` | `None` | Path to a CSE-CIC-IDS2018 CICFlowMeter CSV file |
| `--synthetic-demo` | `False` | Run with synthetic multi-class CICFlowMeter traffic |
| `--device` | `auto` | XGBoost compute backend (`auto`, `cpu`, or `cuda`) |
| `--top-k` | `20` | Number of top features selected on the training split |
| `--output-dir` | `artifacts` | Directory for `metrics.json`, PNG plots, and LIME HTML |
| `--test-size` | `0.2` | Holdout test split ratio |
| `--random-state` | `42` | Deterministic seed across split, RUS, XGBoost, and XAI |
| `--synthetic-samples` | `2400` | Row count generated in `--synthetic-demo` mode |
| `--shap-max-samples` | `200` | Max test samples passed to `shap.TreeExplainer` |
| `--lime-num-features` | `10` | Top local features rendered per LIME explanation |
| `--skip-explain` | `False` | Skip SHAP and LIME generation (metrics & plots only) |

### Run the Test Suite

```bash
PYTHONPATH=src pytest -v
```

---

## Thesis Benchmark Results (CSE-CIC-IDS2018, 9 Datasets)

Below are the empirical multi-dataset results reported in **Chapter 4 (Table 1)** of the submitted MSc dissertation (*"Addressing Virtualization Vulnerabilities in Cloud Servers"*, University of Manchester, 2024):

| Dataset | Attack Category | Accuracy | Precision | Recall | F1-Score | Key Top Features |
|---|---|---:|---:|---:|---:|---|
| `Wednesday-14-02-2018` | BruteForce (FTP / SSH) | 100% | 1.00 | 1.00 | 1.00 | `Fwd Act Data Pkts`, `Init Fwd Win Byts`, `Dst Port` |
| `Thursday-15-02-2018` | DoS (GoldenEye / Slowloris) | 99.98% | 1.00 | 1.00 | 1.00 | `Bwd IAT Tot`, `Bwd Pkt Len Mean`, `Bwd IAT Min` |
| `Friday-16-02-2018` | DoS (Hulk / SlowHTTPTest) | 99.9992% | 1.00 | 1.00 | 1.00 | `Fwd Pkts/s`, `Fwd Act Data Pkts`, `Dst Port` |
| `Wednesday-21-02-2018` | DDoS (HOIC / LOIC-UDP) | 100% | 1.00 | 1.00 | 1.00 | `TotLen Bwd Pkts`, `Flow IAT Max`, `Flow Duration` |
| `Thursday-22-02-2018` | SQL Injection / Web Brute / XSS | 78.05% | 0.74 | 0.78 | 0.77 | `Dst Port`, `Bwd Pkt Len Mean`, `Flow Duration` |
| `Friday-23-02-2018` | SQL Injection / Web Brute / XSS | 96.88% | 0.96 | 0.97 | 0.97 | `Fwd Pkts/s`, `Fwd Pkt Len Mean`, `ACK Flag Cnt` |
| `Wednesday-28-02-2018` | Infiltration | 60.0% | 0.60 | 0.57 | 0.57 | `Fwd Act Data Pkts`, `Idle Std`, `SYN Flag Cnt` |
| `Thursday-01-03-2018` | Infiltration | 66.24% | 0.82 | 0.50 | 0.50 | `Fwd Act Data Pkts`, `PSH Flag Cnt`, `RST Flag Cnt` |
| `Friday-02-03-2018` | Botnet | 99.996% | 1.00 | 1.00 | 1.00 | `Dst Port`, `SYN Flag Cnt`, `Bwd Pkt Len Min` |

> **Note:** The benchmark metrics above reflect the original submitted thesis experiments prior to the post-dissertation pre-split leakage fix documented below.

### Leak-Free Re-Evaluation Across All 9 CSE-CIC-IDS2018 CSVs

Running this refactored leak-free pipeline (`--device auto`, CUDA on RTX 3060, `float32`, untouched imbalanced 20% holdout test split) across all 9 real CSE-CIC-IDS2018 CSV files highlights the exact impact of removing pre-split undersampling leakage:

| Dataset | Test Samples | Accuracy | Macro F1 | Weighted F1 | Top-3 Train-Selected Features (`X.columns`) |
|---|---:|---:|---:|---:|---|
| `Wednesday-14-02-2018` (BruteForce) | 208,951 | 99.995% | 0.9999 | 1.0000 | `Fwd Seg Size Min`, `Init Bwd Win Byts`, `Dst Port` |
| `Thursday-15-02-2018` (DoS) | 208,110 | 99.991% | 0.9989 | 0.9999 | `Bwd IAT Mean`, `Fwd Seg Size Min`, `Fwd Pkt Len Std` |
| `Friday-16-02-2018` (DoS) | 209,715 | 100.000% | 1.0000 | 1.0000 | `Bwd Pkts/s`, `Fwd Seg Size Min`, `Dst Port` |
| `Wednesday-21-02-2018` (DDoS) | 209,715 | 99.964% | 0.9997 | 0.9996 | `Fwd Pkt Len Max`, `Tot Fwd Pkts`, `Flow IAT Min` |
| `Thursday-22-02-2018` (SQL/Web) | 208,593 | 98.196% | **0.3341** | 0.9906 | `Dst Port`, `Bwd Pkt Len Max`, `Bwd Pkt Len Std` |
| `Friday-23-02-2018` (SQL/Web) | 208,574 | 91.812% | **0.2531** | 0.9568 | `Bwd Pkts/s`, `Fwd Pkt Len Mean`, `Bwd Pkt Len Std` |
| `Wednesday-28-02-2018` (Infiltration) | 121,381 | 48.465% | **0.4289** | 0.5672 | `Bwd Pkts/s`, `Flow IAT Max`, `Fwd Seg Size Min` |
| `Thursday-01-03-2018` (Infiltration) | 65,637 | 75.249% | **0.6716** | 0.7428 | `Fwd Seg Size Min`, `RST Flag Cnt`, `Flow IAT Min` |
| `Friday-02-03-2018` (Botnet) | 208,905 | 99.997% | 1.0000 | 1.0000 | `Dst Port`, `RST Flag Cnt`, `Init Fwd Win Byts` |

Notice how **Macro F1** on `Thursday-22-02-2018` (`0.3341`) and `Friday-23-02-2018` (`0.2531`) exposes the false-positive collapse hidden by pre-split undersampling: when evaluating on ~208,500 real imbalanced benign flows rather than 10 undersampled benign rows, models trained on 108–168 1:1-undersampled flows generate thousands of benign false alarms for the ultra-rare SQLi/XSS classes.

---

## Failure-Mode Analysis

A central finding of the thesis is the sharp performance divide between **volumetric/transport-anomalous attacks** (99.98%–100% accuracy) and **low-volume application-layer or stealth attacks** (60.0%–78.05% accuracy):

1. **Why flow telemetry excels on BruteForce, DoS, DDoS, and Botnet traffic:**
   CICFlowMeter summarizes network sessions using packet rates (`Fwd Pkts/s`), inter-arrival timings (`Flow IAT Max`, `Bwd IAT Tot`), TCP handshake/control flags (`SYN Flag Cnt`, `Init Fwd Win Byts`), and destination ports (`Dst Port`). Floods, rapid credential-stuffing loops, and botnet C2 beaconing distort these statistical distributions far outside normal baseline ranges.
2. **Why network-flow features struggle on SQL Injection and Infiltration:**
   - **Application-layer payload blindness (SQLi):** On `Thursday-22-02-2018`, XGBoost achieved **0.20 recall / 0.31 F1 on SQL Injection** (8 of 10 test SQLi flows were misclassified as `Brute Force - Web`). Malicious SQL queries travel inside standard HTTP/HTTPS request flows whose packet counts, inter-arrival gaps, and TCP flags closely resemble benign web requests or other web probes.
   - **Stealth & background overlap (Infiltration):** On `Wednesday-28-02-2018` and `Thursday-01-03-2018`, infiltration traffic uses low-rate reconnaissance and compromised host sessions that blend into normal internal traffic, yielding **0.50–0.58 recall** and high false-positive/false-negative confusion even when SHAP highlights `Fwd Act Data Pkts`, `PSH Flag Cnt`, and `RST Flag Cnt`.
3. **Production path forward:** Effective cloud IDS coverage requires pairing flow-level XGBoost classifiers with **Layer-7 inspection** (HTTP header/query parsing or WAF telemetry), **host/hypervisor syscall telemetry** for post-compromise lateral movement, and **unsupervised anomaly detection** for zero-day patterns.

---

## Post-Dissertation Engineering Refactor

When converting the original dissertation prototype (`FinalCode.py`) into a reproducible, leak-free engineering package, three critical bugs and portability issues were resolved:

1. **Pre-Split Data Leakage Fix (`src/cloud_ids/pipeline.py`):**
   - *Original issue:* `FinalCode.py` ran `RandomUnderSampler.fit_resample()`, `StandardScaler.fit_transform()`, and XGBoost top-K feature selection on the *entire* dataset before calling `train_test_split(..., test_size=0.3)`. That leaked test-set class priors, feature means/variances, and feature rankings into training.
   - *Fix:* `run_training_pipeline()` now performs a stratified 80/20 `train_test_split` **first**. `RandomUnderSampler`, `StandardScaler`, top-K feature selection, and final XGBoost training are fit **strictly on `(X_train, y_train)`**. The holdout `X_test` is never undersampled and is only transformed via `scaler.transform(X_test)` and sliced by train-selected indices. Verified in `tests/test_pipeline.py` (zero index overlap + adversarial test-poisoning invariance).
2. **Feature-Name Indexing Bug Fix (`X.columns` vs `df.columns`):**
   - *Original issue:* After dropping `['Label', 'Timestamp']` into `X`, `FinalCode.py` indexed feature names using `[df.columns[i] for i in indices]` instead of `X.columns[indices]`. Because `Timestamp` sits at column index 2 in CSE-CIC-IDS2018 CSVs, every feature index after `Timestamp` shifted by 1—causing `"Timestamp"` itself to appear inside thesis feature-importance/SHAP/LIME plots and mislabeling subsequent features.
   - *Fix:* All feature-importance plots, SHAP summaries, and LIME tabular explanations map indices exclusively through `X_train.columns[selected_indices]`, enforced by a dedicated unit test in `tests/test_pipeline.py`.
3. **Portability, Headless Plotting, & CI Validation:**
   - Removed hardcoded Windows paths (`F:\Dataset\...`), hardcoded `device='cuda'`, and blocking `plt.show()` calls. Added `--data-path`, `--device auto|cpu|cuda` with safe CPU fallback, `--output-dir`, headless Matplotlib (`Agg`), and `--synthetic-demo` mode so GitHub Actions CI validates the entire training + SHAP + LIME pipeline on every push.
