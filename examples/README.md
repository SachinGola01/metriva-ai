# MetrivaAI Python SDK Examples

Every example below runs **locally** using the production MetrivaAI Python SDK (`import metriva`) backed by the shared Core Engine and requires only base dependencies (`numpy`, `scikit-learn`, `pydantic`, plus `pandas` for tabular examples):

1. [01_basic_evaluation.py](01_basic_evaluation.py) — Evaluating a scikit-learn classifier with `MetrivaClient.evaluate_model(...)`.
2. [02_data_quality_audit.py](02_data_quality_audit.py) — Profiling, missingness, outlier, and leakage auditing with `metriva.audit_data_quality(...)`.
3. [03_robustness_testing.py](03_robustness_testing.py) — Baseline vs. perturbed robustness testing with `metriva.run_robustness_test(...)`.
4. [04_drift_detection.py](04_drift_detection.py) — Covariate, prediction, and labeled concept drift with `metriva.detect_model_drift(...)`.
5. [05_model_explainability.py](05_model_explainability.py) — Global permutation importance and local baseline occlusion with `metriva.explain_model(...)`.
6. [06_full_advanced_testing.py](06_full_advanced_testing.py) — Complete unified `metriva.audit_model(...)` and `metriva.run_advanced_testing(...)` workflow.

Run any script directly from the repository root:

```bash
python examples/01_basic_evaluation.py
```
