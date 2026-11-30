# Data Quality & Data Leakage Detection Engine (`metriva.data_quality`)

MetrivaAI Phase 5 introduces a **non-mutating, local-first Data Quality and Data Leakage Detection Engine** inside the shared Core Engine (`metriva.data_quality`). Both `DataQualityEngine` and `audit_data_quality(...)` are designed to power all three MetrivaAI interfaces identically:

- **CLI** *(future phase)* — terminal dataset auditing without custom integration code.
- **Python SDK** (`import metriva` / `from metriva.data_quality import ...`) — direct programmatic integration in training, validation, and CI pipelines.
- **Web Platform & Local Agent** *(future phase)* — interactive local dataset inspection and structured JSON diagnostics.

---

## 1. Quick Start (Python SDK)

```python
import pandas as pd
import metriva
from metriva.data_quality import DataQualityConfig, FeatureMetadataSpec, OutlierMethod

df = pd.DataFrame({
    "age": [25, 32, 47, 51, 29, 38],
    "country": ["US", "IN", "US", "UK", "IN", "US"],
    "target": [0, 1, 1, 0, 0, 1],
})

config = DataQualityConfig(
    target_column="target",
    outlier_method=OutlierMethod.IQR,
)

result = metriva.audit_data_quality(df, config=config)

print("Quality Score:", result.score.overall_score)
print("Leakage Risk:", result.leakage.overall_risk_level)
print(result.model_dump_json(indent=2))
```

All inputs (`pandas.DataFrame`, 1D/2D `numpy.ndarray`, or sequences of `Mapping` records) are inspected **without modifying the caller's dataset in place**. `pandas` is optional at runtime; NumPy arrays and mapping sequences work without `pandas` installed.

---

## 2. Capabilities Overview

### 2.1 Dataset Profiling (`profile_dataset`)
- Captures row count, column count, column type counts (`numerical`, `categorical`, `boolean`, `datetime`, `other`), estimated memory usage, and duplicate row rate.
- Computes per-column uniqueness, cardinality, constant/near-constant flags, high-cardinality flags (`high_cardinality_threshold`, `high_cardinality_min_rows`), numeric summaries (min, max, mean, median, std, skewness, IQR), and top categorical frequencies.

### 2.2 Missing Value Analysis (`analyze_missing_values`)
- Separately tracks `NaN` / `None` / `NaT` / `<NA>` versus empty/whitespace strings (`treat_empty_strings_as_missing`, `treat_whitespace_as_missing`).
- Flags empty columns (100% missing), excessive-missing columns (`>= excessive_missing_threshold`, default `0.30`), and critical-missing columns (`>= critical_missing_threshold`, default `0.70`).
- Reports structured findings and non-destructive recommendations without automatically dropping or imputing columns.

### 2.3 Duplicate Detection (`analyze_duplicates`)
- Detects exact duplicate rows across all columns or a configured `duplicate_subset`, reporting count, percentage, and sample duplicate row indices.
- Optionally detects identical duplicate columns (`check_duplicate_columns=True`) while handling missing values canonically (`NaN == NaN` inside cell equality checks).

### 2.4 Statistical Outlier Detection (`detect_outliers`)
Supports three configurable methods via `OutlierMethod`:
1. **`iqr`** *(default)* — values outside `[Q1 - k * IQR, Q3 + k * IQR]` (`iqr_multiplier=1.5`).
2. **`z_score`** — values with `|(x - mean) / std| > z_score_threshold` (default `3.0`).
3. **`modified_z_score`** — robust MAD-based score `|0.6745 * (x - median) / MAD| > modified_z_score_threshold` (default `3.5`).

Zero-variance / zero-scale numeric columns and non-finite values are handled cleanly and recorded in `skipped_columns` rather than causing divide-by-zero errors.

### 2.5 Class Imbalance Analysis (`analyze_class_imbalance`)
- Evaluates discrete/categorical/boolean/low-cardinality integer targets for binary and multiclass imbalance.
- Automatically distinguishes continuous regression targets when `task_type` is omitted (`task_type=None`), marking class imbalance as skipped (`target_is_continuous=True`) so continuous targets do not trigger spurious imbalance penalties.
- Evaluates majority-to-minority ratio and minority percentage against `ImbalanceThresholds` (`mild_ratio=2.0`, `moderate_ratio=4.0`, `severe_ratio=10.0`, `critical_minority_pct=0.01`).

### 2.6 Feature & Target Relationship Analysis (`analyze_features`)
- Computes numeric-numeric collinearity (Pearson `|r|`), numeric-target Pearson correlation, categorical/numeric correlation ratio (`eta`), and bias-corrected Cramér's V for categorical associations.
- Highlights highly correlated (`>= 0.90`) and near-redundant (`>= 0.98`) feature pairs and flags suspicious identifier-like columns (`identifier_uniqueness_threshold=0.98`).

---

## 3. Data Leakage Detection & Honest Limitations (`detect_leakage`)

MetrivaAI distinguishes between **verified structural leakage** (`confirmed=True`) and **statistical suspicion requiring domain verification** (`confirmed=False`):

| Leakage Type (`LeakageType`) | What It Checks | Confirmed vs. Suspicious |
| --- | --- | --- |
| `target_leakage` | Exact feature-target match (`>= 99%` on non-null rows) or unusually strong statistical target association (`Pearson`, `eta`, `Cramér's V >= 0.95`) | Exact target match with high association is treated as `confirmed=True`; high statistical correlation alone is always `confirmed=False` because legitimate strong predictors exist. |
| `identifier_leakage` | Monotonic sequential numeric IDs or ID-like columns with extreme uniqueness | `confirmed=False` (suspicious proxy/row-order signal unless verified irrelevant). |
| `train_test_leakage` | Exact row overlap between training and test records (via `test_data` or `split_column`) across candidate columns (`overlap_columns`) | `confirmed=True` when overlapping records are observed between splits. |
| `temporal_leakage` | Training timestamps occurring strictly after earliest test timestamps (`train_max > test_min`) when `timestamp_column` and split data/`split_column` are provided | `confirmed=True` when direct forward timestamp overlap is measured across the split boundary. |
| `metadata_leakage` | User-supplied `FeatureMetadataSpec` indicating `is_post_outcome=True`, `available_at_prediction_time=False`, or post-outcome keywords in description/stage | `confirmed=True` when explicitly declared post-outcome or unavailable at inference time (`is_post_outcome=True` or `available_at_prediction_time=False`); keyword-only heuristics remain `confirmed=False`. |

> **Important Limitation:** Without split information (`test_data` or `split_column`), `timestamp_column`, or prediction-time feature metadata (`feature_metadata`), neither train/test overlap, temporal ordering, nor business-process post-outcome causality can be confirmed statistically. Checks that cannot run are explicitly listed in `leakage.checks_skipped`.

---

## 4. Transparent `DataQualityScore` (`0-100`)

`compute_data_quality_score` aggregates up to seven components using `QualityScoreWeights`:

| Component | Default Weight | Availability Condition |
| --- | --- | --- |
| `missing_values` | `0.20` | Non-empty dataset |
| `duplicates` | `0.12` | Non-empty dataset |
| `outliers` | `0.10` | At least one non-skipped numeric column |
| `constant_features` | `0.10` | Non-empty dataset |
| `class_imbalance` | `0.13` | Applicable discrete target provided |
| `schema_types` | `0.10` | Always evaluated |
| `leakage` | `0.25` | At least one leakage check ran (`checks_executed`) |

**Fair Normalization Rule:** Unavailable checks (for example `class_imbalance` on an unsupervised or regression dataset) receive `available=False` and `normalized_weight=0.0`. Active weights are re-normalized across available components only (`sum(normalized_weight) == 1.0`), ensuring datasets are never penalized for omitted optional inputs.

---

## 5. JSON Safety & Shared Core Integration

`DataQualityResult` inherits from `MetrivaDomainModel` with finite-float validation across all numeric fields (`NaN` and `Infinity` are rejected rather than emitted into JSON). Both `DataQualityEngine().audit(...)` and `metriva.audit_data_quality(...)` return deterministic, JSON-serializable `DataQualityResult` payloads suitable for CLI formatters, SDK assertions, and future Web/Local Agent API responses.
