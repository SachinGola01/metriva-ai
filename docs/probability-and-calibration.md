# Probability & Calibration Evaluation

> **Status:** Implemented in Phase 4 (`metriva.evaluation.calibration`).

---

## 1. Capability-Driven Probability Handling

- `EvaluationEngine` inspects `adapter.get_capabilities().predict_proba` before invoking `predict_proba()`.
- If unsupported, `EvaluationResult.probability_summary` records `available=False` with `unavailable_reason`, and probability-dependent metrics (`log_loss`, `brier_score`, `roc_auc` when no `decision_function` exists) are recorded as **undefined**—MetrivaAI never fabricates probabilities from discrete class predictions.

---

## 2. Validation Checks

Before computing scores, predicted probability arrays are validated for:
- Numeric, finite values (no `NaN` or `Infinity`).
- Range bounds `[0.0, 1.0]` (tiny floating-point overshoot `<= 1e-7` clipped safely).
- Row-sum normalization (`sum == 1.0` within `1e-3` tolerance for multi-column binary/multiclass arrays).
- Class label alignment against `ModelMetadata.output_info['classes']` and `EvaluationConfig.positive_label`.

---

## 3. Calibration Metrics & ECE Binning Methodology

- **Brier Score:**
  - Binary: `sklearn.metrics.brier_score_loss` against positive-class indicator and probability.
  - Multiclass: Mean squared error between one-hot ground-truth vectors and predicted probability distributions (`mean(sum((Y_onehot - P)^2, axis=1))`).
- **Log Loss:** `sklearn.metrics.log_loss` with aligned class labels.
- **Calibration Curve & Expected Calibration Error (ECE):**
  - Configured via `evaluation_options['calibration_bins']` (default `10`) and `evaluation_options['calibration_strategy']` (`"uniform"` equal-width bins on `[0, 1]`, or `"quantile"`).
  - For binary tasks, bins positive-class probability against empirical positive frequency; for multiclass tasks, bins top-class confidence (`max(P_i)`) against empirical top-1 accuracy.
  - $\text{ECE} = \sum_{b: n_b > 0} \frac{n_b}{N} \lvert \text{acc}_b - \text{conf}_b \rvert$. Empty bins record `None` for `prob_true` and `prob_pred` with `bin_counts[b] = 0`.
