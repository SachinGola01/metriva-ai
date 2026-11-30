# Evaluation Engine Architecture

> **Status:** Implemented in Phase 4 (`metriva.evaluation`).
> The Evaluation Engine orchestrates task validation, adapter-based inference, metric computation, probability calibration, and structured result generation. Data quality, robustness, drift, explainability, CLI commands, Python SDK `metriva.audit()`, AI engines, Local Agent, and Web UI remain **planned** for future phases.

---

## 1. Evaluation Pipeline

```mermaid
flowchart LR
    IN["Inputs: adapter + X_test + y_test + EvaluationConfig"]
    VAL["Input & Policy Validation<br/>(`evaluation.validation`)"]
    PRED["Normalized Inference<br/>(`evaluation.predictions`)"]
    TASK["Task Evaluators & MetricRegistry<br/>(`classification` · `regression` · `clustering`)"]
    CAL["Probability & Calibration<br/>(`evaluation.calibration`)"]
    RES["Structured EvaluationResult<br/>(`evaluation.results`)"]

    IN --> VAL --> PRED
    PRED --> TASK --> RES
    PRED --> CAL --> RES
```

1. **Task & Metadata Consistency:** Verifies `adapter` is a `BaseModelAdapter`, `config` is an `EvaluationConfig`, and `model_metadata.task_type` (when present) matches `config.task_type`.
2. **Input Preparation (`prepare_evaluation_inputs`):** Supports NumPy arrays, Pandas `DataFrame`/`Series`, and Python sequences without mutating caller objects. Enforces `MissingValuePolicy.RAISE` by default (`DatasetError` on missing/non-finite entries) or `MissingValuePolicy.DROP_EXPLICIT` (explicitly records `excluded_sample_count` and emits a warning).
3. **Normalized Prediction Execution (`run_normalized_predictions`):** Inspects `adapter.get_capabilities()`, runs `adapter.predict()`, and invokes `predict_proba()` or `decision_function()` **only** when required and supported. Never fabricates probabilities from class predictions.
4. **Metric Calculation (`MetricRegistry`):** Computes all requested task-compatible metrics with deterministic undefined-metric handling.
5. **Result Construction (`EvaluationResult`):** Returns full-precision, JSON-safe results with timezone-aware UTC timestamp and execution duration.

---

## 2. Undefined Metric Policy & JSON Compliance

MetrivaAI never emits non-standard `NaN` or `Infinity` values in JSON outputs and never silently replaces undefined metrics with `0.0`:

- When a metric is mathematically undefined for the observed inputs (e.g., `roc_auc` on single-class `y_true`, `mape` with zero targets, `msle` with negative values, `mase` without `y_train`, or `log_loss` when `predict_proba` is unavailable):
  - `result.metrics[metric_id]` is set to `None`.
  - `result.undefined_metrics[metric_id]` records the exact human-readable reason.
  - `result.metric_metadata[metric_id].status` is marked `"undefined"` (or `"skipped"` for unregistered custom metrics).
  - A descriptive warning is appended to `result.warnings`.

---

## 3. Result Schema (`EvaluationResult`)

- `evaluation_id`, `task_type`, `metrics`, `undefined_metrics`, `metric_metadata`
- `confusion_matrix` (`ConfusionMatrixResult` with labels, integer matrix, optional normalized matrix)
- `class_labels`, `prediction_summary` (`PredictionSummary`)
- `sample_count`, `excluded_sample_count`
- `probability_summary` (`ProbabilityEvaluationSummary` with Brier score, Log Loss, ECE, and `CalibrationCurveData`)
- `warnings`, `duration_seconds`, `evaluated_at` (UTC), `model_metadata`, `dataset_metadata`
- `to_audit_result_metrics()` exports finite computed metrics for Phase 2 `AuditResult`.
