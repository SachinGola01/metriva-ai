# Automatic Model Comparison & Benchmarking Engine (`metriva.comparison` & `metriva.benchmarking`)

MetrivaAI's Automatic Model Comparison Engine evaluates multiple trained machine learning models on the exact same dataset, target labels, random seed, and metric configuration—then ranks deployment candidates transparently across **predictive quality**, **generalization**, **robustness**, **inference latency**, and **resource footprint** rather than raw accuracy alone.

---

## 1. Why Multi-Dimensional Comparison Matters

Selecting the best model on a single holdout metric hides operational risks:

- An overfit tree ensemble may score slightly higher test accuracy while exhibiting a large train/validation generalization gap.
- A slow or memory-heavy ensemble may violate deployment latency (< 100 ms) or artifact footprint budgets.
- A model with high baseline accuracy may flip predictions erratically under minor feature noise or missing inputs.

MetrivaAI surfaces every dimension side by side so engineering and business stakeholders can identify both overall leaders and concrete trade-offs.

---

## 2. Supported Models & Task Types

- **Adapters:** `scikit-learn`, `XGBoost`, `LightGBM`, `PyTorch`, `TensorFlow/Keras`, `ONNX`, and `CustomModelAdapter` (in-memory models, saved ONNX graphs, or explicit `--trust-model` local artifacts). Existing models are **never mutated or retrained** during comparison.
- **Task Types:**
  - `binary_classification`, `multiclass_classification`, `multilabel_classification`
  - `regression` (including multi-output metrics supported by `EvaluationEngine`)
  - `clustering` (when comparable clustering metrics apply)
- **Failure Isolation:** Incompatible task types or failing individual models are recorded explicitly in `models[name]` (`status="failed"` or `"incompatible"`) rather than corrupting or aborting comparison of valid candidates (unless `fail_fast=True`).

---

## 3. Shared Evaluation, Generalization & Robustness

1. **Performance Metrics (`EvaluationEngine`):**
   - Classification: `accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `pr_auc`, `specificity`, `balanced_accuracy`, `mcc`, plus `confusion_matrix` (`macro` variants and `roc_auc_ovr` for multiclass; `exact_match`/`f1_macro`/`hamming_loss` for multilabel).
   - Regression: `mae`, `mse`, `rmse`, `r2`, `mape`, `explained_variance`.
   - Undefined metrics (e.g., `roc_auc` on hard-label models without probabilities or decision scores) remain `None` with explicit reasons in `unavailable_models`—never replaced with `0.0`.
2. **Generalization (`GeneralizationEngine`):**
   - Runs automatically when both `X_train` and `y_train` are supplied, comparing train/validation scores, direction-aware generalization gaps, overfitting/underfitting diagnoses, and learning curves where supported.
   - If training splits are omitted, generalization is marked unavailable (`None`) and excluded cleanly from ranking denominators rather than fabricated.
3. **Robustness (`RobustnessEngine`):**
   - Runs under identical perturbation strategies, intensities, sample sizes, and random seeds for every comparable candidate, reporting stability scores, prediction/label-flip sensitivity, and baseline degradation.

---

## 4. Computational Performance Benchmarking (`BenchmarkEngine`)

`metriva.benchmarking.BenchmarkEngine` measures practical inference efficiency without requiring heavy optional profiling dependencies:

- **Timing Discipline:** Uses monotonic `time.perf_counter()`, strictly separating warm-up iterations (`warmup_iterations=3`) from measured repetitions (`measured_iterations=10`, `single_sample_iterations=15`).
- **Statistics:** Mean, median, standard deviation, min, max, `P95` (when `iterations >= 5`), `P99` (only when `iterations >= 20`, otherwise `None` with an explicit limitation note), single-sample throughput, and batch throughput (`samples/sec`).
- **Model Loading & Training Time:** `model_load_time_ms` is recorded outside inference loops; `training_time_seconds` is included **only** when explicitly supplied via `training_times_seconds`—never inferred from pre-trained artifacts.
- **Resource Footprint & Limitations:**
  - Process RSS memory uses `psutil` only when installed; otherwise reports Python allocation peak via standard-library `tracemalloc` with a documented limitation.
  - Artifact size on disk is read from verified artifact paths; in-memory objects record `artifact_size_bytes = None`.
  - GPU telemetry is reported **only** when active CUDA execution is verified (`gpu_measured=False` otherwise).

---

## 5. Ranking Methodology & Default Weights

Default `RankingWeights` balance quality and operational efficiency:

| Dimension | Default Weight | Signal Basis |
|---|---|---|
| `quality` | `0.40` | Normalized performance across evaluated metrics (`metric_weights` supported) |
| `generalization` | `0.20` | Generalization gap + Phase 9 diagnosis health |
| `robustness` | `0.15` | `RobustnessResult.score.overall_score` |
| `latency` | `0.15` | Mean single-sample & batch latency (lower is better) |
| `resource` | `0.10` | Artifact size, memory usage, and batch throughput |

- Higher-is-better and lower-is-better metrics are min-max normalized into `[0.0, 1.0]`.
- When optional dimensions (such as generalization or benchmarks) are unavailable, weights are dynamically re-normalized across **available dimensions** (`metric_only` mode when only quality is evaluated) so missing measurements are never treated as zero scores.
- Deterministic tie-breaking sorts by `(eligibility, rounded overall_score, primary_metric, generalization_gap, latency_ms, model_name)`.

---

## 6. Hard Business Constraints, Soft Preferences & Cost-Sensitive Selection

- **Hard Constraints (`BusinessConstraints`):** `min_accuracy`, `min_precision`, `min_recall`, `min_f1`, `min_roc_auc`, `max_mae`, `max_rmse`, `max_mse`, `min_metric_thresholds`, `max_metric_thresholds`, `max_latency_ms`, `max_model_size_mb`, `max_memory_mb`, `min_robustness_score`, `max_generalization_gap`, and `disallow_severe_overfitting`.
- Models violating (or lacking measurements for) hard constraints are marked `eligible=False` with itemized `violations` and ranked after eligible models. If zero models satisfy all hard constraints, `recommendation.status` becomes `"no_eligible_winner"` (`overall_winner=None`).
- **Cost-Sensitive Selection:** Supply explicit `cost_matrix` or binary `false_positive_cost` / `false_negative_cost` to compute `expected_misclassification_cost` directly from observed confusion matrices; MetrivaAI never invents financial costs.
- **Winner Selection (`WinnerRecommendation`):** Reports `overall_winner`, `best_predictive_model`, `best_generalizing_model`, `most_robust_model`, `fastest_model`, `smallest_model`, `lowest_memory_model`, `lowest_cost_model`, `best_constrained_model`, deterministic `reasons`, explicit `tradeoffs`, and `warnings` (`"inconclusive"` when `< 2` models yield comparable metrics).

---

## 7. Python SDK Example

```python
import metriva

with metriva.MetrivaClient() as client:
    result = client.compare_models(
        models={
            "random_forest": rf_model,
            "logistic_regression": lr_model,
        },
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        ranking_weights=metriva.RankingWeights(
            quality=0.40,
            generalization=0.20,
            robustness=0.15,
            latency=0.15,
            resource=0.10,
        ),
        constraints=metriva.BusinessConstraints(
            min_recall=0.85,
            max_latency_ms=50.0,
        ),
    )

    print(result.summary())
    print(result.recommendation.overall_winner)
    print(result.recommendation.tradeoffs)
```

---

## 8. CLI Examples

```bash
metriva compare --help

metriva compare models \
    --model random_forest=models/rf.onnx \
    --model logistic_regression=models/lr.onnx \
    --train-data data/train.csv \
    --test-data data/test.csv \
    --target target \
    --min-recall 0.85 \
    --max-latency-ms 50 \
    --format json \
    --output reports/comparison.json
```

For trusted local `pickle` / `joblib` files, explicitly pass `--trust-model`. Untrusted artifacts without `--trust-model` exit cleanly with `SecurityError` (exit code `4`).
