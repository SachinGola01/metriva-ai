# Reporting & Interactive Dashboard Engine

Phase 12 (`metriva.reporting`) transforms existing MetrivaAI audit and multi-model comparison outputs into structured reports, interactive offline browser dashboards, multi-format exports (**HTML**, **PDF**, **JSON**, **CSV**, **Human**), and persistent local audit history without re-running expensive upstream engines or mutating models and datasets.

---

## 1. Architecture

`src/metriva/reporting/` is organized cleanly by responsibility:

- `config.py` — `ReportConfig`, `HistoryConfig`, `DashboardConfig`, `ReportTheme` (`light`, `dark`, `auto`), and `ReportExportFormat` (`human`, `json`, `html`, `pdf`, `csv`).
- `schemas.py` — Versioned JSON-safe Pydantic v2 schemas (`REPORT_SCHEMA_VERSION = "1.0.0"`): `ReportMetadata`, `ExecutiveSummaryBlock`, `ChartSpec`, `VisualizationStatus`, `StructuredAuditReport`, `StructuredComparisonReport`, `AuditHistoryEntry`, `HistoricalMetricDelta`, `AuditHistoryComparison`.
- `serializers.py` — Strict JSON validation (zero `NaN`/`Infinity`), secret & raw-data redaction (`redact_sensitive_data`), XSS-safe JSON script embedding (`safe_json_for_html_script`), and path-traversal guards (`validate_safe_output_path`, `validate_safe_history_id`, `load_report_payload`).
- `builder.py` — `ReportBuilder` converting `ModelAuditReport`, `ModelComparisonResult`, standalone engine results (`EvaluationResult`, `DataQualityResult`, `GeneralizationResult`, `RobustnessResult`, `PerturbationAnalysisReport`, `DriftResult`, `ExplainabilityResult`, `ModelBenchmarkResult`, `AdvisorResult`, `ModelHealthResult`, `AdvancedTestingResult`), or saved/partial JSON dictionaries into structured reports and validated chart payloads.
- `history.py` — `LocalAuditHistoryStore` persisting index metadata and redacted report payloads atomically to a local folder (`.metriva/history` by default), with filtering, corrupt-index recovery, and historical comparisons.
- `dashboard.py` — `ReportDashboard` handle returned by `report.show()`, `client.show_report(...)`, and `ReportingEngine.show(...)`.
- `exporters/` — Dedicated `html.py`, `pdf.py`, `json.py`, `csv.py`, and `human.py` renderers unified by `export_report(...)`.
- `templates/` & `assets/` — Packaged standalone HTML5 templates (`dashboard.html`, `report.html`, `comparison.html`), responsive CSS (`report.css`), and dependency-free SVG/interaction JavaScript (`charts.js`).
- `engine.py` — Unified `ReportingEngine` orchestrating `build`, `show`, `export`, `load`, `save_history`, `list_history`, `load_history`, and `compare_history`.

---

## 2. Audit Report Sections (A–K)

`StructuredAuditReport` builds the complete audit narrative from measured results cleanly:

- **A. Executive Summary**: Model name, audit ID, timestamp, task type, framework, overall Model Health Score, health status badge, score coverage, finding counts (critical/high/total), recommendation count, plain-language readout, and deployment readiness summary.
- **B. Model Health Overview**: Overall score (`0–100`), status, all 6 dimensions (`prediction_quality`, `generalization`, `data_quality`, `robustness`, `reliability`, `deployment_performance`), configured vs. effective weights, and explicit unavailability reasons (unavailable dimensions are never converted to `0`).
- **C. Model Performance**: Only metrics actually computed cleanly for classification (e.g., `accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `pr_auc`, `specificity`, `balanced_accuracy`, `mcc`, confusion matrix, ROC curve, Precision-Recall curve, calibration summary) or regression (`mae`, `mse`, `rmse`, `r2`, `mape`, `explained_variance`).
- **D. Data Quality & Leakage**: Data quality score, dataset shape, missing values & per-column shares, duplicate rows/columns, outlier counts, class imbalance ratio, constant columns, high-correlation pairs, dtype discrepancies, and leakage findings (`confirmed` vs. suspected).
- **E. Generalization Analysis**: Diagnosis (`overfitting`, `underfitting`, `high_variance`, `good_generalization`, `inconclusive`), training vs. validation scores, generalization gap, learning-curve status and points, and candidate causes.
- **F. Robustness & Stress Testing**: Overall robustness score, prediction stability score, label-flip rate, most sensitive features, and per-scenario perturbation results.
- **G. Drift Analysis**: Covariate feature drift (PSI, KS/Chi-square p-values), prediction drift, labeled concept drift, and statistical limitations.
- **H. Explainability**: Executed method(s), explicit provenance (`model_agnostic`, `model_specific`, `approximate`), `SHAP Executed` status, behavior summary, global feature importances, and local explanations. MetrivaAI never mislabels permutation or model-native importances as SHAP values.
- **I. Improvement Advisor**: Traceable `DetectedIssue` items with observed evidence, separated `RootCauseCandidate` hypotheses, and prioritized, deduplicated, non-contradictory recommendations with suggested actions and expected benefits.
- **J. Deployment Performance**: Single-sample and batch latency (`mean`, `P95`, `P99`), throughput, artifact size, process RSS / `tracemalloc` memory, environment metadata, and explicit unavailability markers for unmeasured resource counters.
- **K. Audit Limitations**: Missing inputs, skipped checks, unsupported tests, failed checks, framework/statistical limitations, inconclusive findings, and warnings.
- **Universal Domain Breakdown** *(when `universal` / Vision, NLP, or Time Series audits are present)*: Domain, task type, object detection mAP/precision/recall/F1, time-series anomaly precision/recall/F1/FPR/delay, domain perturbation scenario table (`strategy`, `regime`, baseline vs perturbed degradation), and adversarial non-certification note (`Formal Certification: False`).

---

## 3. Model Comparison Report

`StructuredComparisonReport` (`compare_models(...)` / `comparison.to_structured_report()` / `comparison.show()`) integrates Phase 10 comparison data cleanly without re-executing candidate models:

- Winner recommendation (`recommended`, `no_eligible_winner`, `inconclusive`) and decision rationale
- Overall ranking table (`rank`, `eligible`, `overall_score`, `primary_metric_value`, `rank_explanation`)
- Cross-model metric table, generalization comparison, robustness comparison, and latency/throughput/footprint benchmarking rows
- Hard constraint evaluation (`passed` vs itemized `violations`), trade-offs, and unsupported capabilities

---

## 4. Interactive Dashboard & Visualizations

`report.show()` and `metriva report show --input audit.json` generate an offline standalone `ReportDashboard` supporting:

- Responsive card grid with zero horizontal overflow, dark/light theme toggle (`light` / `dark`), collapsible finding panels, print styling, and sidebar section navigation
- Interactive search, priority filter (`CRITICAL`–`INFORMATIONAL`), and priority/category sorting on recommendations
- Dependency-free vanilla SVG visualizations with hover tooltips (`#metriva-tooltip`):
  1. `health_gauge` — Overall Model Health Score gauge (`0–100`)
  2. `health_dimensions` — Six-dimension health bar breakdown
  3. `confusion_matrix` — Confusion matrix heatmap
  4. `roc_curve` — ROC Curve with AUC & random baseline (populated from binary probability evaluation)
  5. `pr_curve` — Precision-Recall Curve with Average Precision
  6. `train_vs_validation` — Training vs. validation performance grouped bar chart
  7. `learning_curves` — Training and validation scores across training subset sizes
  8. `data_quality_issues` — Data quality component score breakdown
  9. `missing_values` — Per-column missing percentage bar chart
  10. `feature_importance` — Global feature importance chart labeled with its true method & provenance
  11. `drift_distribution` — Per-feature PSI drift severity comparison
  12. `robustness_perturbation` — Perturbation scenario robustness scores (`0–100`)
  13. `prediction_latency` / `prediction_latency_comparison` — Single/batch latency & P95/P99 bars
  14. `comparison_ranking` — Multi-model composite comparison scores
  15. `recommendation_priority` — Recommendation counts by priority tier

Every visualization validates finite inputs strictly and emits an explicit `UNAVAILABLE` card with `unavailable_reason` instead of fabricating missing points.

---

## 5. Export Formats

### HTML (`format="html"`)
- Self-contained HTML5 document with inline CSS, inline SVG chart scripts, and XSS-safe embedded JSON payload.
- Works 100% offline with zero external CDN requests or network access.

### PDF (`format="pdf"`)
- Uses the optional `reportlab` dependency (`pip install "metriva-ai[reporting]"` or `pip install reportlab`) via dynamic import.
- Produces a multi-page PDF document with Executive Summary table, Model Health vector bar chart, performance metrics table, findings, prioritized recommendations, audit limitations, document metadata (`Title`, `Author`, `Subject`), and page footers (`Page N`).
- When `reportlab` is absent, PDF export raises a clear `ReportingError` with installation instructions while HTML, JSON, CSV, and human exports continue working normally.

### JSON (`format="json"`)
- Validates strictly against RFC JSON (`allow_nan=False`, rejecting `NaN` and `Infinity`), preserves `null` for missing measurements, and supports canonical `StructuredAuditReport` / `StructuredComparisonReport` exports (`structured_json=True`, `schema_version = "1.0.0"`) plus round-trip loading via `load_structured_report(...)`.

### CSV (`format="csv"`)
`render_csv_report(..., table=...)` and `export_csv_tables(...)` expose documented tabular schemas (`CSV_TABLE_COLUMNS`):

| Table Name | Documented Columns |
|---|---|
| `summary` | `report_kind, section, record_key, metric_or_field, value, status, severity, notes` |
| `evaluation_metrics` | `metric_id, value, status, task_type, sample_count, undefined_reason` |
| `health_dimensions` | `dimension, available, score, status, configured_weight, effective_weight, weighted_contribution, unavailable_reason, explanation` |
| `data_quality_findings` | `finding_type, category, severity, confirmed, title, affected_columns, description` |
| `generalization` | `metric_id, train_score, validation_score, generalization_gap, relative_gap, diagnosis, severity, significant_gap` |
| `robustness` | `strategy, intensity, applied, baseline_metric_value, perturbed_metric_value, relative_degradation_pct, prediction_consistency, label_flip_rate, scenario_score, skipped_reason` |
| `drift` | `feature, dtype, psi, js_divergence, ks_statistic, chi2_statistic, p_value, adjusted_p_value, drifted, severity, missing_rate_delta` |
| `feature_importance` | `rank, feature, importance, std, method, origin` |
| `recommendations` | `recommendation_id, rule_id, category, priority, severity, implementation_difficulty, title, suggested_action, expected_benefit, source_engine` |
| `benchmark` | `model_name, executed, batch_size, single_mean_ms, batch_mean_ms, p95_ms, p99_ms, batch_throughput_sps, artifact_size_mb, memory_mb` |
| `comparison_metrics` | `rank, model_name, eligible, overall_score, primary_metric_value, violations, rank_explanation` |

---

## 6. Local Audit History & Storage

`LocalAuditHistoryStore` stores audit history **strictly locally** under `.metriva/history` by default (`HistoryConfig.history_dir`, ignored by `.gitignore`) with atomic writes:

- `index.json`: Index manifest recording `history_id`, `audit_id`, `recorded_at`, `audited_at`, `report_version`, `report_kind`, `model_name`, `task_type`, `framework`, `overall_health_score`, `health_status`, `score_coverage`, primary metric, critical finding count, and recommendation count.
- `entries/<history_id>.json`: Redacted structured JSON report (omitting original datasets and secret fields by default).
- Supports listing/filtering (`model_name`, `since`, `until`, `report_kind`, `limit`), loading individual historical reports, graceful recovery by scanning `entries/*.json` if `index.json` is damaged, and comparing two compatible historical audit runs (`compare(baseline_id, current_id)`).

---

## 7. Security Controls

- **HTML & JS Injection Prevention:** Every HTML text cell is escaped with `html.escape(..., quote=True)`, and inline `<script type="application/json">` blobs escape `<`, `>`, `&`, `\u2028`, and `\u2029`.
- **Path Traversal Protection:** `validate_safe_output_path(...)` and `validate_safe_history_id(...)` reject `..` segments across POSIX/Windows separators and enforce `allowed_output_root` containment (`SecurityError`).
- **Secret & Data Redaction:** `redact_sensitive_data(...)` strips secret keys (`api_key`, `secret`, `token`, `password`, etc.), inline bearer/token strings, and raw dataset matrices unless explicitly disabled.
- **Zero Network Access / Safe Viewing:** Reports make zero external HTTP calls and never auto-open arbitrary remote URLs (`Dashboard.open()` opens `file://` URIs only on saved local HTML files).

---

## 8. Python SDK Usage

```python
import metriva

with metriva.MetrivaClient() as client:
    report = client.audit_model(model=model, X_test=X_test, y_test=y_test, save_history=True)

    dashboard = report.show(output_path="reports/dashboard.html")
    report.export("reports/model_audit.html", format="html")
    report.export("reports/model_audit.pdf", format="pdf")
    report.export("reports/model_audit.json", format="json")
    report.export("reports/model_audit.csv", format="csv")

    history = client.list_report_history(model_name="LogisticRegression")
    if len(history) >= 2:
        diff = client.compare_report_history(history[1].history_id, history[0].history_id)
```

---

## 9. CLI Usage

```bash
# View interactive dashboard & terminal summary
metriva report show --input audit.json --theme dark --output dashboard.html

# Export formats (positional INPUT or --input)
metriva report export --input audit.json --format html --output audit_report.html
metriva report export --input audit.json --format pdf --output audit_report.pdf
metriva report export --input audit.json --format json --structured-json --output audit_structured.json
metriva report export --input audit.json --format csv --table recommendations --output recs.csv

# Local audit history
metriva report history --save-from audit.json
metriva report history --model random_forest
metriva report history --compare <baseline_id> --with <current_id>
```

---

## 10. Optional Dependencies & Known Limitations

- **Optional Dependency:** PDF rendering requires `reportlab>=4.0` (`pip install "metriva-ai[reporting]"` or `"metriva-ai[pdf]"`). Base `metriva-ai` installations still run HTML, JSON, CSV, Human, Interactive Dashboard, and Audit History out of the box.
- **Phase 13 Deployment Readiness Integration:** `ReportingEngine` accepts `DeploymentAssessmentResult` directly (`result.show()`, `result.export(...)`) or attached to `ModelAuditReport.deployment_assessment`, enriching Section J (`Deployment Performance`) with readiness status, 7-dimension readiness breakdown, batch scaling throughput curves, concurrency checks, and constraint PASS/FAIL/INCONCLUSIVE counts without re-running benchmarks or conflating `readiness_score` with Phase 11 `ModelHealthResult.overall_score`.
- **Partial JSON Payloads:** Passing minimal custom metric dictionaries (without full Phase 4–11 metadata) omits unmeasured health dimensions honestly as `INCONCLUSIVE` / unavailable rather than guessing.
- **Interactive Web Platform & Remote Collaboration:** Multi-user web UI sessions (`web/`) and Local Agent execution remain planned beyond Phase 12.
