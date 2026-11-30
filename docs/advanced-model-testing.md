# Advanced Model Testing Engine (`metriva.robustness`, `metriva.drift`, `metriva.explainability`, `metriva.advanced_testing`)

MetrivaAI Phase 6 provides a **local-first, non-mutating Advanced Model Testing Engine** backed by one shared Core Engine for the Python SDK, future CLI (`metriva`), and future Web/Local Agent services:

- **Robustness Testing Engine (`metriva.robustness.RobustnessEngine`)**
- **Perturbation Analysis Engine (`metriva.robustness.PerturbationAnalyzer`)**
- **Model Drift Detection Engine (`metriva.drift.DriftDetectionEngine`)**
- **Model Explainability Engine (`metriva.explainability.ExplainabilityEngine`)**
- **Unified Orchestration (`metriva.advanced_testing.AdvancedTestingEngine`)**

Caller inputs (`DataFrame` or `ndarray`) and trained model artifacts are **never modified in place**.

---

## 1. Python SDK Quick Start

```python
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import metriva
from metriva.core import EvaluationConfig, TaskType

X_ref = pd.DataFrame({"f1": [0.1, 1.2, -0.5, 2.0] * 15, "f2": [10, 12, 8, 15] * 15})
y_ref = (X_ref["f1"] > 0.5).astype(int).to_numpy()
model = RandomForestClassifier(n_estimators=20, random_state=42).fit(X_ref, y_ref)

X_cur = X_ref.copy()
X_cur["f1"] = X_cur["f1"] + 1.5
y_cur = (X_cur["f1"] > 0.5).astype(int).to_numpy()

eval_cfg = EvaluationConfig(
    task_type=TaskType.BINARY_CLASSIFICATION,
    primary_metric="accuracy",
    additional_metrics=["f1"],
)

result = metriva.run_advanced_testing(
    model,
    X=X_ref,
    y=y_ref,
    X_reference=X_ref,
    y_reference=y_ref,
    X_current=X_cur,
    y_current=y_cur,
    evaluation_config=eval_cfg,
)

print("Robustness Score:", result.scores.robustness_score)
print("Prediction Stability Score:", result.scores.prediction_stability_score)
print("Drift Severity Score:", result.scores.data_drift_severity_score)
print("Top Feature:", result.explainability_result.global_importances[0].feature)
```

Individual engines and SDK functions are also available directly:
- `metriva.run_robustness_test(model, X, y, evaluation_config=..., config=...)`
- `metriva.run_perturbation_analysis(model, X, config=...)`
- `metriva.detect_model_drift(reference_data, current_data, model=..., y_reference=..., y_current=..., config=...)`
- `metriva.explain_model(model, X, y=..., evaluation_config=..., config=...)`

---

## 2. Robustness Testing (`RobustnessEngine`)

`RobustnessEngine` evaluates baseline metrics via `EvaluationEngine`, generates controlled perturbed copies across configurable `scenarios` and `intensities` using a deterministic `random_seed`, and measures metric degradation respecting each metric's `OptimizationDirection` (`maximize` vs. `minimize`).

Supported `PerturbationStrategy` scenarios:
- `gaussian_noise`: additive zero-mean Gaussian noise scaled by column standard deviation.
- `small_variation`: bounded uniform local jitter around feature magnitude.
- `feature_masking`: fixes numeric features to dataset median and discrete features to mode.
- `missing_value`: injects `NaN` values and invokes the adapter directly to test real missing-value handling (recording clean failure findings rather than crashing if an estimator rejects `NaN`).
- `scaling_variation`: multiplicative numeric scaling `x * (1 + intensity)`.
- `categorical_swap`: replaces a fraction of valid discrete values with alternate valid categories.
- `distribution_shift`: applies systematic numeric shifts or shifts discrete mass toward minority categories.

---

## 3. Perturbation Analysis (`PerturbationAnalyzer`)

For each experiment (both `__all__` and per-feature when `per_feature=True`), `PerturbationExperimentResult` captures:
- `perturbation_type`, `feature_affected`, `intensity`, `sample_count`, `random_seed`, `execution_metadata`.
- `baseline_predictions` and `perturbed_predictions`.
- `prediction_consistency`, `label_flip_count`, and `label_flip_rate` (classification/clustering).
- `mean_abs_deviation`, `max_abs_deviation`, `rmse_deviation`, and `relative_deviation` (regression).
- `mean_probability_shift` and `max_probability_shift` when `adapter.get_capabilities().predict_proba is True`.
- Ranked `feature_sensitivities` and `most_sensitive_features`.

> **Limitation:** Sensitivity to synthetic perturbations reflects local model response under independent feature variations; it does not establish causal feature importance.

---

## 4. Drift Detection (`DriftDetectionEngine`)

### 4.1 Data Drift
- **Numerical features:** Quantile-binned Population Stability Index (**PSI**), base-2 Jensen-Shannon divergence (**JSD** in `[0, 1]`), and two-sample **Kolmogorov-Smirnov (KS)** statistic and p-value.
- **Categorical features:** Category frequency **PSI**, **JSD**, and **Chi-square** contingency test.
- **Missing-value drift:** Absolute delta `|current_missing_rate - reference_missing_rate|`.
- **Multiple comparisons:** Configurable `MultipleComparisonMethod` (`benjamini_hochberg` FDR default, `bonferroni`, or `none`) applied across feature p-values.

### 4.2 Prediction Drift
Compares baseline vs. current model outputs (and `predict_proba` scores when available) via KS/PSI/JSD (regression/probabilities) and Chi-square/PSI/JSD + class proportion dictionaries (classification).

### 4.3 Concept Drift
Available when both labeled `y_reference` and `y_current` are supplied:
- Evaluates primary metric across periods via `EvaluationEngine` when `model` + `evaluation_config` are supplied (`relative_degradation_pct`).
- Measures shifts in feature-target association (`Pearson |r|`, correlation ratio `eta`, bias-corrected `Cramér's V`) per feature (`relationship_shift_features`).

> **Statistical Limitations:**
> - Input data drift **never proves concept drift** without labeled outcomes.
> - Statistical significance (`adjusted_p < alpha`) depends on sample size and does **not automatically indicate business significance**.
> - Univariate checks do not directly detect multivariate joint distribution changes.
> - Datasets below `min_sample_size` (default `30`) automatically raise `small_sample_warning=True`.

---

## 5. Model Explainability (`ExplainabilityEngine`)

MetrivaAI distinguishes explanation origins explicitly via `ExplanationOrigin`:
- `model_agnostic`:
  - **Permutation Importance** (when `y` + `evaluation_config` are available, reusing `EvaluationEngine` metric drops across `n_repeats`).
  - **Perturbation Sensitivity** (always supported; measures prediction/probability delta under feature permutation even without ground-truth labels).
- `model_specific`: Native attributes (`feature_importances_`, `coef_`) inspected via `BaseModelAdapter.get_feature_importance()` when `capabilities.feature_importance is True`.
- `approximate`:
  - **Local Baseline Occlusion**: estimates per-feature directional prediction/probability change when replacing each value with reference median/mode on `local_instance_indices`.
  - **SHAP *(Optional)***: executed only when `use_shap_if_available=True` and optional `shap` extra (`pip install "metriva-ai[explainability]"`) is installed.
- `unsupported`: Missing native attributes or unavailable optional dependencies (such as `shap` when absent) are clearly recorded in `capability_report.unsupported_methods` with warnings rather than failing.

> **Limitation:** Feature importance and local contributions quantify predictive reliance inside the fitted model, not real-world causality.

---

## 6. Scoring Methodology

Phase 6 avoids collapsing orthogonal signals into a single opaque number. Instead, `AdvancedTestingScores` exposes separate transparent `[0, 100]` scores:
- **`robustness_score`:** Weighted average across available components:
  - Performance Retention: `100 * (1 - min(1, mean_relative_degradation))` (default weight `0.50`)
  - Prediction Consistency: `100 * mean_prediction_consistency` (default weight `0.35`)
  - Probability Stability: `100 * (1 - min(1, mean_probability_shift))` (default weight `0.15`)
- **`prediction_stability_score`:** `100 * mean_prediction_consistency` across applied perturbation experiments.
- **`data_drift_severity_score` & `drift_stability_score` (`100 - severity`):** Weighted combination across available data drift (share + PSI), prediction drift (PSI/JSD), and labeled concept drift (metric degradation / association shift), normalized strictly across available components.

---

## 7. CLI & Web Integration Readiness & Optional Dependencies

All result contracts (`RobustnessResult`, `PerturbationAnalysisReport`, `DriftResult`, `ExplainabilityResult`, `AdvancedTestingResult`) inherit from `MetrivaDomainModel` with strict finite-float checks (no `NaN`/`Infinity`) and full JSON roundtrip fidelity (`model_dump_json()` / `model_validate_json()`), enabling direct reuse by future CLI formatters and Web/Local Agent endpoints.

Base dependencies remain minimal (`pydantic>=2.0`, `numpy>=1.26`, `scikit-learn>=1.4`). Optional SHAP support is isolated under `[explainability]`:

```bash
pip install "metriva-ai[explainability]"
```
