# Classification Metrics Reference

> **Status:** Implemented in Phase 4 (`metriva.evaluation.classification`).

---

## 1. Supported Classification Tasks

- `binary_classification`
- `multiclass_classification`
- `multilabel_classification`

---

## 2. Supported Metrics

| Metric ID | Tasks | Required Output | Direction | Notes |
| --- | --- | --- | --- | --- |
| `accuracy` | Binary, Multiclass | `predictions` | Maximize | Exact class match fraction |
| `balanced_accuracy` | Binary, Multiclass | `predictions` | Maximize | Undefined if `< 2` classes in `y_true` |
| `precision`, `recall`, `f1` | Binary, Multiclass | `predictions` | Maximize | Uses `positive_label` for binary; `evaluation_options['average']` (default `"weighted"`) for multiclass |
| `precision_macro`, `recall_macro`, `f1_macro` | All Classification | `predictions` | Maximize | Unweighted class mean |
| `precision_micro`, `recall_micro`, `f1_micro` | All Classification | `predictions` | Maximize | Global micro aggregation |
| `precision_weighted`, `recall_weighted`, `f1_weighted` | Binary, Multiclass (+ `f1_weighted` Multilabel) | `predictions` | Maximize | Support-weighted mean |
| `f1_samples` | Multilabel | `predictions` | Maximize | Sample-wise average F1 |
| `specificity` | Binary | `predictions` | Maximize | `TN / (TN + FP)`; undefined if `TN + FP == 0` |
| `mcc` | Binary, Multiclass | `predictions` | Maximize | Matthews Correlation Coefficient |
| `cohen_kappa` | Binary, Multiclass | `predictions` | Maximize | Chance-corrected agreement |
| `roc_auc` | All Classification | `probabilities` or `decision_scores` | Maximize | Undefined with `< 2` classes in `y_true` |
| `roc_auc_ovr`, `roc_auc_ovo` | Multiclass | `probabilities` | Maximize | Macro OvR / OvO ROC-AUC |
| `pr_auc`, `average_precision` | Binary | `probabilities` or `decision_scores` | Maximize | Area under Precision-Recall curve |
| `log_loss`, `brier_score` | Binary, Multiclass | `probabilities` | Minimize | Requires `predict_proba()` |
| `top_k_accuracy` | Multiclass | `probabilities` | Maximize | `evaluation_options['top_k']` (default `2`), requires `1 <= k < n_classes` |
| `exact_match`, `subset_accuracy` | Multilabel | `predictions` | Maximize | Strict all-label match ratio |
| `hamming_loss` | Multilabel | `predictions` | Minimize | Fraction of mispredicted label entries |
| `jaccard_macro`, `jaccard_micro` | Multilabel | `predictions` | Maximize | Jaccard similarity across label sets |

---

## 3. Confusion Matrix & Positive Label Handling

- `ConfusionMatrixResult` is computed for binary and multiclass tasks over the union of `model_labels`, `y_true`, and `y_pred` so missing classes in predictions are preserved accurately.
- Optional normalization is controlled via `evaluation_options['normalize_confusion_matrix']` (`"true"`, `"pred"`, or `"all"`).
- Binary metrics (`precision`, `recall`, `f1`, `specificity`, `roc_auc`, `pr_auc`) respect `EvaluationConfig.positive_label` and align probability columns with `ModelMetadata.output_info['classes']`.
