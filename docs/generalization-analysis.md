# Overfitting & Underfitting Detection Engine (`metriva.generalization`)

MetrivaAI's Overfitting & Underfitting Detection Engine diagnoses generalization behavior across **classification** and **regression** workflows through the shared Core Engine, Python SDK (`metriva.analyze_generalization` / `MetrivaClient.analyze_generalization`), and CLI (`metriva model generalization`).

---

## 1. Core Concepts

- **Overfitting:** The model learns noise or sample-specific patterns in the training split, resulting in strong training scores alongside substantially weaker validation/test performance.
- **Underfitting:** The model cannot adequately capture underlying relationships on either the training or validation/test splits, indicating high bias or overly constrained capacity.
- **Good Generalization:** Training and validation/test performance remain strong and closely aligned with bounded variance across training subsets.
- **High Variance:** Validation performance fluctuates notably across deterministic training subsets or cross-validation folds even when the static train/validation gap is moderate.
- **Generalization Gap:** Directionally aligned comparison between training and validation metrics:
  - **Higher-is-better (`accuracy`, `f1`, `roc_auc`, `r2`, etc.):** `generalization_gap = train_score - validation_score`
  - **Lower-is-better (`rmse`, `mae`, `mse`, `log_loss`, `brier_score`):** `generalization_gap = validation_score - train_score`
  In both cases, a **positive `generalization_gap`** indicates that training performance outperformed validation/test performance.

---

## 2. Diagnostic Methodology & Configurable Thresholds

1. **Performance Evaluation (`EvaluationEngine`):** Evaluates both training and validation splits using MetrivaAI's Phase 4 metric registry (`accuracy`, `balanced_accuracy`, `precision`, `recall`, `f1`, `roc_auc` when probabilities/scores exist; `rmse`, `mae`, `mse`, `r2`, `explained_variance` for regression). Missing training or validation splits never trigger fabricated fallback scores—diagnosis safely resolves to `inconclusive`.
2. **Per-Metric Threshold Profiles (`DEFAULT_METRIC_THRESHOLD_PROFILES` & `MetricGapThresholds`):** Avoids applying one blind global cutoff across bounded scores (`[0, 1]`) and scale-dependent regression errors (`rmse`, `mae`, `mse`).
3. **Deterministic Learning Curves (`LearningCurveConfig`):** For clonable scikit-learn-compatible estimators, clones the estimator (`sklearn.base.clone`) across configurable training fractions (`[0.2, 0.4, 0.6, 0.8, 1.0]` by default) using stratified sampling where feasible—strictly isolated from `X_test` to prevent leakage and without mutating the caller's model in place.
4. **Root Cause Synthesis & Recommendations:** Clearly separates **directly measured evidence** (`is_directly_measured=True`: split counts, gaps, CV variance, train/test row overlap) from **candidate explanations** (`is_directly_measured=False`) and emits prioritized, evidence-grounded recommendations (`OVERFITTING`, `UNDERFITTING`, `HIGH_VARIANCE`, `GOOD_GENERALIZATION`, or `INCONCLUSIVE`).

---

## 3. Estimator Support & Known Limitations

- **Evaluation & Gap Analysis:** Works for all supported MetrivaAI adapters (`scikit_learn`, `xgboost`, `lightgbm`, `pytorch`, `tensorflow`, `onnx`, `custom`).
- **Learning-Curve Retraining:** Supported for clonable scikit-learn `BaseEstimator` / `Pipeline` models implementing `.fit(...)`. Non-clonable or inference-only formats (e.g., ONNX, PyTorch, custom callables) report `learning_curve.supported = False` and list the limitation under `unsupported_capabilities["learning_curves"]` while still completing train/validation generalization diagnosis.

---

## 4. Python SDK Example

```python
import metriva

with metriva.MetrivaClient() as client:
    result = client.analyze_generalization(
        model=fitted_model,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        primary_metric="accuracy",
        random_seed=42,
    )
    print(result.summary())
    json_payload = client.to_json(result)
```

---

## 5. CLI Examples

```bash
metriva model generalization --help

metriva model generalization \
    --model models/classifier.joblib \
    --train-data data/train.csv \
    --test-data data/test.csv \
    --target target \
    --metric accuracy \
    --trust-model \
    --format json \
    --output reports/generalization.json
```

Use `--fail-on-findings` in CI/CD pipelines to exit with code `5` when `overfitting`, `underfitting`, or `high_variance` is diagnosed.
