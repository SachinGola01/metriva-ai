# MetrivaAI Command-Line Interface (`metriva`)

MetrivaAI provides a **local-first, production-ready CLI** (`metriva`) backed directly by the Python SDK and shared Core Engine. Every command executes locally with zero automatic network calls, zero dataset mutation, and explicit safeguards against unsafe artifact deserialization.

---

## 1. Installation & Entry Point

Install MetrivaAI (the `metriva` console script maps to `metriva.cli.main:app`):

```bash
pip install -e ".[dev]"
```

Verify installation:

```bash
metriva --version
metriva --help
```

---

## 2. Global Options & Output Formats

Global options sit before the command group:

- `--version`, `-V`: Print installed version and exit.
- `--config PATH`, `-c PATH`: YAML or JSON configuration file path.
- `--format human|json|html`: Default output format (`human` default).
- `--verbose`, `-v`: Print extra diagnostic error details.
- `--quiet`, `-q`: Suppress terminal stdout summary output.
- `--no-color`: Disable ANSI colors (ideal for CI logs and plain terminals).
- `--seed INTEGER`: Global random seed override.

---

## 3. Command Overview

| Command | Purpose |
| --- | --- |
| `metriva doctor` | Inspect Python, MetrivaAI, core/optional packages, framework integrations, and config status |
| `metriva config show\|validate\|init` | Display redacted effective config, validate YAML/JSON files, or initialize config safely |
| `metriva data audit DATASET` | Profile datasets and detect missingness, duplicates, outliers, imbalance, and data leakage |
| `metriva model inspect PATH` | Inspect saved model artifacts safely without executing untrusted deserialization |
| `metriva model evaluate` | Evaluate a model against labeled or clustering data using `EvaluationEngine` |
| `metriva model robustness` | Compare baseline vs. perturbed model performance across controlled scenarios |
| `metriva model perturbation` | Measure prediction consistency, flips, and sensitivity under input perturbations |
| `metriva model drift` | Detect covariate, prediction, and labeled concept drift between reference & current splits |
| `metriva model explain` | Generate permutation importance, prediction sensitivity, and local occlusion explanations |
| `metriva model generalization` | Detect overfitting, underfitting, generalization gaps, and learning curves |
| `metriva compare models` | Compare multiple models across quality, generalization, robustness, latency, and business constraints |
| `metriva deployment assess` | Assess production deployment readiness, latency/throughput scaling, resource footprint, concurrency, and hard/soft constraints |
| `metriva advisor generate` | Diagnose traceable issues, candidate root causes, and prioritized actions from a saved JSON report |
| `metriva health calculate` | Calculate multi-dimensional 0-100 Model Health Score and coverage from a saved JSON report |
| `metriva model test` | Execute unified `AdvancedTestingEngine` |
| `metriva model audit` | Execute a full end-to-end model audit (`audit_model`) |
| `metriva report show` | Render & view interactive offline dashboard from saved JSON (`--input`, `--theme`, `--output`, `--open`) |
| `metriva report export` | Export saved JSON payloads to `human`, `json` (`--structured-json`), `html`, `pdf`, or `csv` (`--table`) |
| `metriva report history` | Save (`--save-from`), list/filter (`--model`, `--since`, `--until`), load (`--load`), and compare (`--compare ... --with ...`) local audit history |

---

## 4. Practical Examples

1. **Check installed version:**
   ```bash
   metriva --version
   ```
2. **Run environment diagnostics:**
   ```bash
   metriva doctor
   metriva doctor --format json
   ```
3. **Inspect a model artifact safely (zero deserialization):**
   ```bash
   metriva model inspect models/classifier.pkl
   ```
4. **Audit a CSV dataset for quality & data leakage:**
   ```bash
   metriva data audit data/customers.csv --target churn --format json --output reports/data_audit.json
   ```
5. **Evaluate a saved model:**
   ```bash
   metriva model evaluate --model models/classifier.joblib --data data/test.csv --target churn --task-type binary_classification --metric accuracy --trust-model
   ```
6. **Run robustness testing:**
   ```bash
   metriva model robustness --model models/classifier.joblib --data data/test.csv --target churn --intensity 0.1 --intensity 0.25 --trust-model
   ```
7. **Detect covariate, prediction, and concept drift:**
   ```bash
   metriva model drift --reference data/train.csv --current data/prod.csv --model models/classifier.joblib --target churn --trust-model --format json
   ```
8. **Analyze overfitting, underfitting & learning curves:**
   ```bash
   metriva model generalization --model models/classifier.joblib --train-data data/train.csv --test-data data/test.csv --target churn --metric accuracy --trust-model
   ```
9. **Compare multiple models across quality, latency, and constraints:**
   ```bash
   metriva compare models --model rf=models/rf.onnx --model lr=models/lr.onnx --test-data data/test.csv --target churn --min-recall 0.85 --format json
   ```
10. **Generate prioritized recommendations and calculate Model Health Score from an audit JSON:**
   ```bash
   metriva advisor generate --report reports/audit.json --format json
   metriva health calculate --report reports/audit.json --format human
   ```
11. **Export and view interactive dashboards, PDF/CSV reports, and audit history:**
   ```bash
   metriva report show --input reports/audit.json --output reports/dashboard.html
   metriva report export --input reports/audit.json --format pdf --output reports/audit.pdf
   metriva report export --input reports/audit.json --format csv --table recommendations --output reports/recs.csv
   metriva report history --save-from reports/audit.json
   metriva report history --model random_forest
   ```
12. **Assess production deployment readiness with hard latency & size gates:**
   ```bash
   metriva deployment assess --model models/model.joblib --data data/test.csv --target target --trust-model --max-p95-latency-ms 40 --max-model-size-mb 50 --fail-on-not-ready
   ```
13. **Audit Vision, NLP, or Time Series datasets and models:**
   ```bash
   metriva data audit data/images/ --domain vision --format json
   metriva model audit --model models/nlp.joblib --data data/reviews.csv --target label --domain nlp --text-col text --adversarial --trust-model
   metriva model audit --model models/ts.joblib --data data/series.csv --target y --domain time_series --task-type time_series_forecasting --timestamp-col timestamp --forecast-horizon 7 --trust-model
   ```
14. **Initialize and validate a configuration file:**
   ```bash
   metriva config init --output metriva.json
   metriva config validate metriva.json
   ```

---

## 5. Supported Input & Report Formats

- **Datasets (`--data`, `--reference`, `--current`, `DATASET`):**
  - `.csv`: Always supported (uses `pandas` when installed, or built-in Python `csv` fallback).
  - `.json`: Record arrays or columnar JSON.
  - `.parquet`: Supported only when `pandas` and a Parquet engine (`pyarrow`/`fastparquet`) are installed.
- **Reports (`--format`):** `human`, `json` (strict finite-float JSON rejecting `NaN`/`Infinity`), `html` (self-contained offline HTML5 interactive dashboard), `pdf` (optional `[reporting]` `reportlab`), and `csv` (documented tabular exports). Output writing refuses silent overwrite unless `--overwrite` is supplied and rejects path traversal (`..`).

---

## 6. Security & Artifact Loading Model

- `metriva model inspect PATH` **never deserializes or executes** `.pkl`, `.joblib`, `.pt`, `.pth`, or `.h5` artifacts.
- Declarative `.onnx` models load directly via `onnxruntime` when installed without invoking Python pickle.
- Commands running live inference (`evaluate`, `robustness`, `perturbation`, `drift`, `explain`, `test`, `audit`) **refuse binary pickle/joblib artifacts by default (`SecurityError`, exit code 4)** unless the user passes `--trust-model` for self-owned, verified local files.
- `metriva config show` automatically redacts sensitive values and `metriva doctor` never reads/exposes secret environment variables or initiates network calls.

---

## 7. Exit Codes

| Code | Name | Meaning |
| --- | --- | --- |
| `0` | `SUCCESS` | Operation succeeded (warning-only findings return `0` unless `--fail-on-findings` is set) |
| `1` | `GENERAL_ERROR` | General execution, evaluation, or report serialization/overwrite failure |
| `2` | `INVALID_ARGUMENTS` | Invalid CLI syntax, missing required options, or validation error |
| `3` | `CONFIGURATION_ERROR` | Malformed, missing, or invalid configuration file / env override |
| `4` | `UNSUPPORTED_OR_SECURITY` | Missing file, unsupported format, missing optional dependency, or blocked untrusted artifact |
| `5` | `FINDINGS_ATTENTION` | High/critical quality, leakage, robustness, or drift findings when `--fail-on-findings` is enabled |

---

## 8. Troubleshooting

- **Blocked `.pkl`/`.joblib` load (`Exit Code 4`):** Pass `--trust-model` only on artifacts you created or trust locally, or export to `.onnx`.
- **Overwrite refused (`Exit Code 1`):** Pass `--overwrite` explicitly when replacing an existing `--output` report or `config init` file.
- **HTML report formatting:** Pass `--output report.html` alongside `--format html` so HTML output saves cleanly without cluttering terminal stdout.
