# MetrivaAI Python SDK (`import metriva` / `metriva.sdk`)

MetrivaAI provides a **local-first, production-ready Python SDK** built as a clean developer interface directly on top of the shared MetrivaAI Core Engine. All SDK calls run locally by default with zero background daemons, zero telemetry, zero automatic network calls, and strict non-deserializing artifact safety.

---

## 1. Installation

Base SDK installation keeps runtime dependencies lightweight (`pydantic>=2.0`, `numpy>=1.26`, `scikit-learn>=1.4`):

```bash
pip install -e .
```

Optional extras install additional framework and explanation libraries cleanly when needed:

```bash
pip install -e ".[yaml,core,pytorch,onnx,explainability]"
```

Inspect active runtime and optional package availability without importing heavy frameworks:

```python
import metriva

print(metriva.get_environment_info())
```

---

## 2. Quick Start

### Top-Level Functional API

```python
import metriva

eval_result = metriva.evaluate_model(
    model=model,
    X_test=X_test,
    y_test=y_test,
    task_type="binary_classification",
    primary_metric="accuracy",
    additional_metrics=["f1", "roc_auc"],
)
print(eval_result.summary())
```

### `MetrivaClient` Stateful Session

```python
from metriva import MetrivaClient

with MetrivaClient() as client:
    audit_report = client.audit_model(
        model=model,
        X=X_test,
        y=y_test,
        X_reference=X_train,
        y_reference=y_train,
        X_current=X_test,
        y_current=y_test,
        task_type="binary_classification",
        primary_metric="accuracy",
    )
    print(audit_report.summary())
    client.save_result(audit_report, "reports/local_audit.json")
```

---

## 3. SDK Architecture

`src/metriva/sdk/` is intentionally structured into focused, non-circular modules:

- `metriva.sdk.api`: Stateless functional entry points (`load_model`, `inspect_model_artifact`, `evaluate_model`, `audit_data_quality`, `run_robustness_test`, `run_perturbation_analysis`, `detect_model_drift`, `explain_model`, `analyze_generalization`, `compare_models`, `generate_recommendations`, `calculate_model_health`, `run_advanced_testing`, `audit_model`).
- `metriva.sdk.client`: `MetrivaClient` context manager holding reusable Core Engine instances (`EvaluationEngine`, `DataQualityEngine`, `RobustnessEngine`, `PerturbationAnalyzer`, `DriftDetectionEngine`, `ExplainabilityEngine`, `GeneralizationEngine`, `BenchmarkEngine`, `ModelComparisonEngine`, `ImprovementAdvisorEngine`, `ModelHealthEngine`, `AdvancedTestingEngine`).
- `metriva.sdk.config`: `SDKConfig` and `resolve_sdk_config(...)` obeying Phase 2 `MetrivaConfig` 4-tier precedence.
- `metriva.sdk.results`: `ModelAuditReport` contract and `summarize_result(...)`.
- `metriva.sdk.serialization`: Strict JSON-safe `to_dict`, `to_json`, and `save_json` helpers (`allow_nan=False`).
- `metriva.sdk.exceptions`: Curated SDK exception hierarchy inheriting from `MetrivaError`.
- `metriva.sdk.utils`: Evaluation config inference helpers and `get_environment_info()`.

Top-level `import metriva` binds functions lazily via PEP 562 `__getattr__`, keeping import overhead minimal until an engine is actually called.

---

## 4. `MetrivaClient` Usage & Lifecycle

```python
from metriva import MetrivaClient, MetrivaConfig

client = MetrivaClient(config=MetrivaConfig())
try:
    adapter = client.load_model(model)
    eval_res = client.evaluate_model(adapter, X_test, y_test, primary_metric="accuracy")
    print(client.summarize(eval_res))
finally:
    client.close()
```

- Supports `with MetrivaClient(...) as client:` context-manager cleanup.
- Calling methods on a closed client raises `SDKError`.
- Accepts custom `AdapterRegistry` or `MetricRegistry` instances when integrating custom adapters or custom evaluation metrics.

---

## 5. Core Capabilities via SDK

### 5.1 Model Loading & Safe Artifact Inspection

```python
adapter = metriva.load_model(fitted_model)          # In-memory object or BaseModelAdapter
info = metriva.inspect_model_artifact("model.pkl")  # Non-deserializing format & trust check
```

Passing a filesystem path to `metriva.load_model("model.pkl")` refuses unsafe binary deserialization (`SecurityError` / `ModelLoadError`). Load trusted model instances explicitly in Python before wrapping them with `load_model(...)`.

### 5.2 Model Evaluation (`evaluate_model`)

Supports `binary_classification`, `multiclass_classification`, `multilabel_classification`, `regression`, and `clustering` via either an explicit `EvaluationConfig` or concise `task_type` / `primary_metric` / `additional_metrics` arguments.

### 5.3 Data Quality & Leakage Detection (`audit_data_quality`)

Profiles DataFrames, 1D/2D NumPy arrays, or mapping sequences without modifying inputs and checks missingness, duplicates, outliers (`iqr`, `z_score`, `modified_z_score`), class imbalance, collinearity, and 5 leakage categories (target, identifier, train/test overlap, temporal, metadata).

### 5.4 Robustness Testing & Perturbation Analysis (`run_robustness_test`, `run_perturbation_analysis`)

Evaluates baseline vs. perturbed model predictions across `gaussian_noise`, `small_variation`, `feature_masking`, `missing_value`, `scaling_variation`, `categorical_swap`, and `distribution_shift`, measuring metric degradation, label flips, regression deviations, and probability shifts.

### 5.5 Drift Detection (`detect_model_drift`)

Detects covariate data drift, prediction/probability drift, and labeled concept drift using PSI, Kolmogorov-Smirnov, Chi-square, Jensen-Shannon divergence, and Benjamini-Hochberg / Bonferroni multiple-comparison adjustment.

### 5.6 Explainability (`explain_model`)

Provides model-agnostic permutation importance and perturbation sensitivity, model-specific native attribute importance, approximate local baseline occlusion, capability provenance (`ExplanationOrigin`), and opt-in optional SHAP attribution (`[explainability]`).

### 5.7 Overfitting & Underfitting Detection (`analyze_generalization`)

Analyzes training vs. validation performance, direction-aware generalization gaps, deterministic learning curves for clonable scikit-learn estimators, evidence-linked causes, and improvement recommendations returning `GeneralizationResult`:

```python
result = client.analyze_generalization(
    model=model,
    X_train=X_train,
    y_train=y_train,
    X_test=X_test,
    y_test=y_test,
    primary_metric="accuracy",
)
```

### 5.8 Unified Model Auditing, Interactive Dashboards & History

- `run_advanced_testing(...) -> AdvancedTestingResult`: Coordinates quality, baseline evaluation, robustness, perturbation, drift, and explainability.
- `audit_model(...) -> ModelAuditReport`: Produces a unified report combining `AuditResult`, `EvaluationResult`, `DataQualityResult`, `AdvancedTestingResult`, `UniversalDomainResult` (`universal_domain` for Vision/NLP/Time Series), `AdvisorResult`, `ModelHealthResult`, and optional `DeploymentAssessmentResult` (`deployment_assessment`).
- `audit_universal_domain(model, X, y=None, *, domain=..., task_type=..., ...) -> UniversalDomainResult`: Runs domain-specific Vision (`image_classification`, `object_detection`), NLP (`text_classification`, `sentiment_analysis`), or Time Series (`time_series_forecasting`, `time_series_anomaly_detection`) quality, evaluation, and robustness audits cleanly through one Core Engine.
- `run_adversarial_test(model, X, y=None, *, domain=..., epsilon=..., max_char_edits=...) -> AdversarialAssessmentReport`: Runs bounded empirical perturbation tests respecting budget limits with explicit `is_formal_certification=False`.
- `assess_deployment(model, X, *, config=..., constraints=..., ...) -> DeploymentAssessmentResult`: Runs Phase 13 deployment readiness assessment (or reuses `benchmark_result=...`).
- `report.show(...) -> ReportDashboard` and `client.show_report(report)`: Renders an interactive offline HTML5 dashboard cleanly without re-running underlying audits.
- `report.export(path, format=...)` and `client.export_report(...)`: Export reports to `html`, `pdf` (optional `[reporting]` `reportlab`), `json`, `csv`, or `human`.
- `client.save_report_history(...)`, `list_report_history(...)`, `load_report_history(...)`, and `compare_report_history(...)`: Manage local persistent audit history.

---

## 6. Configuration Precedence

`MetrivaClient` and `metriva.load_sdk_config(...)` respect Phase 2's 4-tier precedence (highest to lowest):

1. Explicit programmatic `config` / `overrides`
2. `METRIVA_*` environment variables (e.g., `METRIVA_EVALUATION__RANDOM_SEED`, `METRIVA_LOG_LEVEL`)
3. Optional YAML or JSON config file (`config_path=...`)
4. Built-in defaults

`SDKConfig.to_redacted_dict()` ensures sensitive fields are never emitted in logs.

---

## 7. Result Objects & Serialization

Every MetrivaAI result contract inherits from `MetrivaDomainModel` and provides:

- `.to_dict(exclude_none=False)` — JSON-safe dictionary.
- `.to_json(indent=2, exclude_none=False)` — strict JSON string (no `NaN` or `Infinity`).
- `.summary()` — concise human/notebook-friendly summary string.
- `metriva.save_json(result, "path/to/report.json")` — saves local UTF-8 JSON safely.

---

## 8. Exceptions

All SDK errors inherit from `MetrivaError`:
- `SDKError` (client lifecycle / delegation)
- `ConfigurationError`, `ValidationError`
- `ModelError`, `ModelLoadError`, `UnsupportedModelError`, `AdapterError`, `AdapterDetectionError`, `MissingDependencyError`
- `SecurityError` (refused unsafe binary deserialization / path guards)
- `DatasetError`, `DataQualityError`, `LeakageAnalysisError`
- `EvaluationError`, `RobustnessError`, `PerturbationError`, `DriftDetectionError`, `ExplainabilityError`, `GeneralizationError`, `BenchmarkError`, `ComparisonError`, `DeploymentAssessmentError`, `AdvisorError`, `HealthScoreError`, `AdvancedTestingError`
- `ReportingError`, `SerializationError`

---

## 9. Examples & Troubleshooting

See runnable scripts in [examples/](../examples/README.md): `01_basic_evaluation.py` through `06_full_advanced_testing.py`.

**Common Troubleshooting:**
- **`SecurityError` in `load_model("file.pkl")`:** Load the model into Python memory explicitly (`joblib.load` on trusted artifacts only) before passing the model object to `metriva.load_model(...)`, or call `metriva.inspect_model_artifact(...)` for metadata inspection.
- **`MissingDependencyError` or SHAP skipped:** Install the matching optional extra (`pip install -e ".[pytorch]"`, `".[xgboost]"`, `".[explainability]"`, etc.).
- **No `audit` attribute on `metriva`:** Use `metriva.audit_model(...)` or `MetrivaClient.audit_model(...)` for complete model audits, and `metriva.audit_data_quality(...)` for dataset-only audits.

---

## 10. API Stability Notice

Pre-alpha (`0.1.0`) top-level SDK names in `metriva.__all__` and `metriva.sdk.__all__` preserve backward compatibility across Phases 1–7. All Phase 5 and Phase 6 function signatures remain supported when Phase 7+ CLI and Web layers are added.
