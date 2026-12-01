# AI Improvement Advisor & Model Health Score (`metriva.ai`)

MetrivaAI's Improvement Advisor (`ImprovementAdvisorEngine`) and Model Health Score Engine (`ModelHealthEngine`) transform outputs from existing audit, evaluation, data quality, leakage, generalization, robustness, drift, explainability, benchmarking, and model comparison engines into **traceable, deterministic diagnostics** and a **0–100 multi-dimensional health rating**.

> **Offline & Rule-Based Guarantee:** Phase 11 runs 100% locally using deterministic rule-based evaluation without requiring external LLMs, API keys, or network access. An extensible `AdvisorNarrativeProvider` protocol is included for optional future wording refinement grounded strictly in measured evidence.

---

## 1. Improvement Advisor Architecture

1. **Input Normalization (`AuditBundle`):** Accepts `ModelAuditReport`, `AdvancedTestingResult`, standalone engine results (`EvaluationResult`, `DataQualityResult`, `GeneralizationResult`, `RobustnessResult`, `DriftResult`, `ExplainabilityResult`, `ModelBenchmarkResult`, `ModelComparisonResult`), or serialized JSON report dictionaries without re-running expensive audits. Missing result categories are recorded cleanly in `unavailable_sources`.
2. **Traceable Issue Detection (`detect_issues`):** Every `DetectedIssue` requires observed quantitative or structural `EvidenceItem` records (`source_engine`, `metric_or_field`, `observed_value`) covering:
   - **Prediction Quality:** Low accuracy, precision, recall, F1, ROC-AUC, per-class recall skew from confusion matrices, low regression $R^2$, and elevated MAPE.
   - **Data Quality & Leakage:** High missingness, duplicate rows/columns, severe class imbalance, constant/collinear features, and confirmed or suspected target/split leakage.
   - **Generalization:** Overfitting, underfitting, high validation variance, and inconclusive evidence.
   - **Robustness:** Low overall robustness score, missing-input degradation, noise/extreme sensitivity, and high label-flip rates.
   - **Drift:** Covariate feature drift, prediction distribution drift, and labeled concept drift.
   - **Explainability:** Dominant single-feature reliance ($>= 60\%$ importance concentration).
   - **Deployment & Reliability:** Excessive inference latency, large artifact footprint, and failed audit checks.
3. **Root Cause Analysis:** Candidate `RootCauseCandidate` objects explicitly carry `is_confirmed=False` alongside `evidence_strength` (`high`, `moderate`, `low`) so hypotheses are never presented as proven facts.
4. **Action Prioritization & Reconciliation:**
   - Priorities: `CRITICAL`, `HIGH`, `MEDIUM`, `LOW`, `INFORMATIONAL`, each with a deterministic `priority_explanation`.
   - At equal priority, leakage and data integrity remediations rank ahead of hyperparameter/threshold adjustments.
   - Duplicate `rule_id` recommendations merge evidence & `related_issue_ids`, and contradictory regularization directives (simultaneous increase vs. decrease) are reconciled cleanly.
   - Never mutates user models, datasets, or configurations automatically.

---

## 2. Model Health Score Engine (`0–100`)

`ModelHealthEngine` scores six distinct dimensions on `[0.0, 100.0]`:

| Dimension | Default Weight | Normalization Basis |
|---|---|---|
| `prediction_quality` | `0.25` | Bounded classification metrics (`accuracy`, `balanced_accuracy`, `f1`, `roc_auc`) * 100; scale-free regression fit (`r2`, `explained_variance`, `1 - mape`); normalized clustering scores |
| `generalization` | `0.20` | Generalization diagnosis health (`good_generalization` vs. `overfitting`/`underfitting`/`high_variance`) minus severity, relative gap, and CV variance penalties |
| `data_quality` | `0.15` | `DataQualityResult.score.overall_score` minus bounded penalties for confirmed/suspected leakage risks |
| `robustness` | `0.15` | `RobustnessResult.score.overall_score` (or `PerturbationAnalysisReport.prediction_stability_score`) |
| `reliability` | `0.15` | Distinct from accuracy: `100` minus explicit deductions for leakage integrity issues, failed audit checks, drift/concept drift, prediction instability, and critical missingness |
| `deployment_performance` | `0.10` | Target-budget efficiency scores across mean latency, artifact size, and process memory |

### Coverage, Missing Evidence & Status Rules

- Unavailable dimensions report `available=False`, `score=None`, and are **never treated as `0`**.
- Configured weights are re-normalized **only across evaluated dimensions** (`effective_weights` sum to `1.0`).
- `score_coverage` reports the fraction of total configured weight backed by measured dimensions (`[0.0, 1.0]`).
- If fewer than `2` dimensions or `< 20%` weight coverage are evaluated (configurable via `HealthThresholds`), `overall_score` returns `None` and `status` returns **`INCONCLUSIVE`** rather than fabricating a deceptive score.
- Default status thresholds (`HealthThresholds`): `EXCELLENT` ($>= 85$), `GOOD` ($>= 70$), `MODERATE` ($>= 50$), `POOR` ($>= 30$), `CRITICAL` ($< 30$), `INCONCLUSIVE`.

---

## 3. Python SDK Example

```python
import metriva

with metriva.MetrivaClient() as client:
    report = client.audit_model(model=model, X_test=X_test, y_test=y_test)

    advisor = client.generate_recommendations(report=report)
    print(advisor.summary())

    health = client.calculate_model_health(report=report)
    print(health.overall_score)
    print(health.summary())
```

Standalone sub-results (`evaluation=`, `data_quality=`, `generalization=`, `robustness=`, `drift=`, `explainability=`, `benchmark=`, `comparison=`) can be passed directly or combined alongside `report=`.

---

## 4. CLI Usage

```bash
metriva advisor --help
metriva health --help

metriva advisor generate --report reports/audit.json --format json --output reports/advisor.json
metriva advisor generate --report reports/audit.json --priority high --verbose

metriva health calculate --report reports/audit.json --format json --output reports/health.json
metriva health calculate --report reports/audit.json --quality-weight 0.30 --robustness-weight 0.25
```

---

## 5. Known Limitations

- `ModelHealthEngine` cannot evaluate `generalization` or `deployment_performance` from a standalone `ModelAuditReport` unless corresponding `GeneralizationResult` / `ModelBenchmarkResult` inputs are also supplied (coverage and uncertainty warnings clearly communicate any missing dimensions).
- Rule-based root causes identify plausible explanations grounded in measurements; human inspection or Phase 12 controlled optimization experiments are required before confirming causal interventions.
