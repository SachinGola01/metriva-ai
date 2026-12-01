# Universal Framework Expansion & Advanced Testing (Phase 14)

MetrivaAI Phase 14 expands the shared Core Engine beyond tabular machine learning into **Computer Vision**, **Natural Language Processing (NLP)**, **Time Series**, and **Bounded Defensive Adversarial Perturbation Testing**.

## 1. Supported Domains & Tasks (`ModelDomain` & `TaskType`)

| Domain (`ModelDomain`) | Supported `TaskType` Values | Primary Capabilities |
| --- | --- | --- |
| `tabular` | `binary_classification`, `multiclass_classification`, `multilabel_classification`, `regression`, `clustering` | Original Phase 1–13 full tabular auditing |
| `vision` | `image_classification`, `object_detection` | Image quality, channel/shape validation, duplicate hashes, bbox checks, top-k & ROC-AUC, pairwise IoU / AP / mAP@0.5 / mAP@0.75, image robustness (`brightness`, `contrast`, `gaussian_noise`, `blur`, `resize_variation`, optional Pillow `compression_artifacts`, `rotation`, `cropping`) |
| `nlp` | `text_classification`, `sentiment_analysis` | Text quality (empty, missing, duplicate, encoding errors, IQR length outliers, train/test overlap leakage), sentiment/per-class error & confidence diagnostics, meaning-preserving vs noise lexical robustness |
| `time_series` | `time_series_forecasting`, `time_series_anomaly_detection` | Forecasting bias & MASE alongside regression metrics, anomaly precision/recall/F1/FPR & event detection delay, chronological quality (gaps, irregular intervals, out-of-order/duplicate timestamps, future leakage), order-preserving temporal robustness |

## 2. Architecture & Reuse of Existing Engines

Phase 14 integrates directly into the existing Core Engine rather than building disconnected pipelines:

- **Input Adaptation (`metriva.adapters.data`)**: `adapt_domain_inputs` inspects NumPy 3D/4D image batches (`NHWC` / `NCHW`), image file paths, raw/tokenized NLP sequences, DataFrames, and temporal arrays without mutating caller objects. Safe header parsing verifies `.png`, `.bmp`, and `.jpg`/`.jpeg` headers cleanly even when Pillow is absent.
- **Evaluation (`metriva.evaluation.EvaluationEngine`)**: Reused directly for image classification, text classification, sentiment analysis, and time-series forecasting (`forecast_bias`), while specialized `evaluate_object_detection` and `evaluate_time_series_anomaly` cover detection IoU/mAP and anomaly delay metrics.
- **Improvement Advisor & Health (`metriva.ai`)**: `UniversalDomainResult` feeds into `ImprovementAdvisorEngine` (`ACT_FIX_DOMAIN_DATA_QUALITY`, `ACT_FIX_TEMPORAL_ORDER_AND_LEAKAGE`, `ACT_IMPROVE_DOMAIN_ROBUSTNESS`) and `ModelHealthEngine`, keeping scores calibrated and honest without fabricating unavailable dimensions.
- **Reporting & Exports (`metriva.reporting`)**: `StructuredAuditReport`, HTML dashboards, and Human/JSON exports include the detected `domain` and a dedicated **Universal Domain Breakdown** table displaying domain metrics, perturbation scenarios, and adversarial non-certification caveats.

## 3. Honest Empirical Adversarial & Stress Testing

MetrivaAI distinguishes three testing regimes via `TestRegime`:

1. `ordinary_robustness`: Realistic domain noise and shift probes (image photometric/blur, lexical perturbations, temporal spikes/gaps).
2. `adversarial_robustness`: Bounded perturbations respecting strict budgets (`epsilon > 0`, `max_char_edits >= 1`, raising `AdversarialBudgetError` on invalid limits). Supports optional PyTorch white-box signed-gradient FGSM when `torch` is installed, and deterministic black-box Rademacher $L_\infty$ or character-edit probes otherwise.
3. `stress_testing`: Multi-budget degradation stress probes.

> **Important Safeguard (`is_formal_certification = False`)**: All adversarial tests in MetrivaAI are **empirical, non-certifying heuristic probes**. Passing them must never be interpreted as formal robustness verification or certified adversarial defense.

## 4. Python SDK Usage

```python
from metriva import audit_model, audit_universal_domain, run_adversarial_test

# Unified end-to-end Vision classification audit with bounded adversarial probe
report = audit_model(
    model,
    X_images,
    y_labels,
    domain="vision",
    task="image_classification",
    include_adversarial=True,
)

# Standalone domain-focused audit (e.g., NLP sentiment analysis or Time Series forecasting)
nlp_res = audit_universal_domain(
    sentiment_pipeline,
    train_texts,
    train_labels,
    domain="nlp",
    task_type="sentiment_analysis",
    test_X=test_texts,
    test_y=test_labels,
)

# Explicit non-certifying adversarial check
adv = run_adversarial_test(model, X_images, y_labels, domain="vision", epsilon=0.05)
assert adv.is_formal_certification is False
```

## 5. CLI Usage

```bash
# Audit an image directory for corrupted, missing, or duplicate files
metriva data audit ./images_dir --domain vision --format json

# End-to-end NLP sentiment audit with bounded adversarial probe
metriva model audit --model sentiment.joblib --data reviews.csv --target label \
  --domain nlp --task-type sentiment_analysis --text-col review --adversarial --trust-model

# End-to-end Time Series forecasting audit enforcing timestamp & horizon checks
metriva model audit --model forecaster.joblib --data series.csv --target target \
  --domain time_series --task-type time_series_forecasting \
  --timestamp-col timestamp --forecast-horizon 7 --trust-model
```

## 6. Optional Dependencies

Core MetrivaAI keeps extra heavy frameworks optional:

```bash
pip install "metriva-ai[vision]"      # Pillow for JPEG compression robustness & extended image decoding
pip install "metriva-ai[nlp]"         # NLTK support (no implicit network downloads)
pip install "metriva-ai[timeseries]"  # Pandas & SciPy extras
```
