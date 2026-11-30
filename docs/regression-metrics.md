# Regression Metrics Reference

> **Status:** Implemented in Phase 4 (`metriva.evaluation.regression`).

---

## 1. Supported Metrics

| Metric ID | Direction | Multi-Output | Domain Restrictions & Undefined Handling |
| --- | --- | --- | --- |
| `mae` | Minimize | Yes | None (finite inputs required) |
| `mse` | Minimize | Yes | None (finite inputs required) |
| `rmse` | Minimize | Yes | `sqrt(mse)` |
| `r2` | Maximize | Yes | Undefined if `< 2` samples or non-finite variance |
| `explained_variance` | Maximize | Yes | Undefined if `< 2` samples or non-finite variance |
| `medae` | Minimize | Yes | Median absolute error |
| `max_error` | Minimize | No | Single-output only; marked undefined on multi-output targets |
| `mape` | Minimize | Yes | Undefined when `y_true` contains `0.0` unless `evaluation_options['mape_zero_policy'] == 'ignore_zeros'` |
| `smape` | Minimize | Yes | Undefined where `(|y_true| + |y_pred|) == 0` |
| `msle` | Minimize | Yes | Undefined when any target or prediction `< 0` |
| `mase` | Minimize | Yes | Computed **only** when reference training targets are provided via `evaluation_options['y_train']` (`len >= 2`, non-zero naive scale) |

---

## 2. Multi-Output Aggregation & Numeric Safety

- Multi-output aggregation is controlled via `evaluation_options['multioutput']`: `"uniform_average"` (default) or `"variance_weighted"`.
- `NaN` or `Infinity` values in predictions are **never** silently replaced with `0.0` and raise `EvaluationError` immediately.
