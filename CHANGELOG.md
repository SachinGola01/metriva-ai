# Changelog

All notable changes to **MetrivaAI** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Phase 13 (`metriva.deployment`, Benchmarking, SDK, CLI & Reporting)**:
  - Implemented `DeploymentReadinessEngine` under `src/metriva/deployment/` (`config.py`, `results.py`, `exceptions.py`, `latency.py`, `throughput.py`, `resources.py`, `concurrency.py`, `environment.py`, `constraints.py`, `readiness.py`, `engine.py`) extending existing `BenchmarkEngine` and Universal Model Adapters without duplicate execution.
  - Extended `LatencyStats` and `time_predict_iterations` in `metriva.benchmarking` backward-compatibly with optional `p50_ms`, `p90_ms`, `cold_start_ms`, `elapsed_total_ms`, and `predictions_per_sec` alongside `measure_psutil_rss_mb`.
  - Added warm-up separated single-sample and batch latency profiling (`P50`/`P90`/`P95`, `P99` when `iterations >= 20`), cold-start measurement, throughput and multi-batch sweep scaling (`[1, 8, 16, 32, 64, 128, 256]`) with per-batch failure isolation, honest CPU/RSS/`tracemalloc`/GPU profiling, strictly opt-in bounded concurrency testing (`enabled=False` default, `<= 32` workers, `thread_safe=False` safety gate), safe non-deserializing artifact inspection (`size_bytes`, `sha256_prefix`), and 100% offline environment compatibility checks.
  - Added hard `DeploymentConstraints` (`PASS`/`FAIL`/`INCONCLUSIVE` — never `PASS` on missing measurements), soft `SoftDeploymentPreferences`, 7-dimension `0-100` `readiness_score` (distinct from Phase 11 `ModelHealthResult.overall_score`), conservative status classification (`READY`, `READY_WITH_WARNINGS`, `NOT_READY`, `INCONCLUSIVE`), bottleneck detection, and grounded operational recommendations.
  - Integrated `assess_deployment(...)` into `MetrivaClient`, top-level `metriva`, `SDKConfig.deployment`, `ModelAuditReport.deployment_assessment`, `metriva deployment assess` CLI command, and Phase 12 `ReportingEngine` (`StructuredAuditReport`, HTML, PDF, JSON, CSV, Human), plus tests (`tests/unit/test_deployment_readiness.py`, `tests/cli/test_cli_deployment.py`) and `docs/deployment-readiness.md`.
- **Phase 12 (`metriva.reporting`, SDK & CLI)**:
  - Implemented modular interactive reporting & visualization architecture under `src/metriva/reporting/` (`config.py`, `schemas.py`, `serializers.py`, `builder.py`, `history.py`, `dashboard.py`, `engine.py`, `exporters/{html,pdf,json,csv,human}.py`, packaged HTML5 templates & vanilla CSS/SVG JS assets).
  - Built 11-section (`A`-`K`) `StructuredAuditReport` and `StructuredComparisonReport` without duplicating upstream audit work or mutating models/datasets, backed by 15 validated visualizations (including real binary ROC and Precision-Recall curves computed on `ProbabilityEvaluationSummary`, confusion matrix heatmap, learning curves, missingness, feature importance with honest non-SHAP provenance, PSI drift, robustness scenarios, latency, comparison ranking, and recommendation priorities) with explicit unavailability cards instead of fabricated data.
  - Added multi-format exports (`html` offline standalone dashboard with dark/light theme and interactive filter/sort, `pdf` via optional `reportlab` extra `[reporting]`/`[pdf]` with clear missing-dependency message, schema-versioned `json` with `NaN`/`Infinity` rejection, documented `csv` single/multi-table exports, and `human`), plus strict HTML/JS XSS escaping, secret/raw-data redaction, and path-traversal protection.
  - Added local persistent `LocalAuditHistoryStore` (`.metriva/history`) supporting atomic saves, model/date filtering, historical loading, damaged-index recovery, and historical audit comparisons.
  - Extended `ModelAuditReport` and `ModelComparisonResult` with `.show()`, `.export()`, `.save_history()`, `.to_structured_report()`, exposed reporting & history helpers on `MetrivaClient` and top-level `metriva`, expanded CLI commands (`metriva report show`, `metriva report export`, `metriva report history`), added unit/CLI tests (`tests/unit/test_reporting_and_dashboard.py`, `tests/cli/test_cli_reporting_and_history.py`), and documented `docs/reporting-and-dashboard.md`.
- **Phase 11 (`metriva.ai`, SDK & CLI)**:
  - Implemented deterministic, offline `ImprovementAdvisorEngine` (`src/metriva/ai/`) consuming existing MetrivaAI audit, evaluation, data quality, leakage, generalization, robustness, drift, explainability, benchmarking, and comparison results without duplicate execution or mutation.
  - Added traceable `DetectedIssue` rules with separated quantitative `observed_evidence`, unconfirmed `RootCauseCandidate` explanations, `EvidenceStrength`, prioritized `AdvisorRecommendation` synthesis (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`, `INFORMATIONAL`), duplicate rule merging, contradiction reconciliation, and extensible `AdvisorNarrativeProvider` interface.
  - Implemented 6-dimension `ModelHealthEngine` (`prediction_quality=0.25`, `generalization=0.20`, `data_quality=0.15`, `robustness=0.15`, `reliability=0.15`, `deployment_performance=0.10`) with non-accuracy operational `reliability` scoring, strict missing-dimension exclusion, dynamic weight re-normalization, `score_coverage` reporting, and `INCONCLUSIVE` handling for sparse audits.
  - Exposed `generate_recommendations(...)`, `calculate_model_health(...)`, and `X_test`/`y_test` aliases on `audit_model(...)` in `MetrivaClient` and top-level `metriva`, added `metriva advisor generate` and `metriva health calculate` CLI commands with reporting integration, added unit/CLI tests (`tests/unit/test_advisor_and_health.py`, `tests/cli/test_cli_advisor_and_health.py`), and documented `docs/improvement-advisor.md`.
- **Phase 10 (`metriva.comparison`, `metriva.benchmarking`, SDK & CLI)**:
  - Implemented `BenchmarkEngine` (`src/metriva/benchmarking/`) measuring warm-up separated single-sample and batch inference latency (`mean`, `median`, `std`, `min`, `max`, `P95`, `P99` when repetitions `>= 20`), throughput (`samples/sec`), hardware/software environment, disk artifact sizes, optional explicit training/load timings, and non-fabricated process memory/GPU telemetry with explicit limitations.
  - Implemented `ModelComparisonEngine` (`src/metriva/comparison/`) orchestrating multi-model evaluation across classification, regression, and clustering with task-compatibility checks, per-model failure isolation, class-label positive alignment, and strict non-mutation of caller models and datasets.
  - Added multi-dimensional min-max normalized `rank_models(...)` supporting `RankingWeights` (`quality=0.40`, `generalization=0.20`, `robustness=0.15`, `latency=0.15`, `resource=0.10`), configurable per-metric weights, dynamic re-normalization across available dimensions (`metric_only` fallback), and deterministic tie-breaking.
  - Added `BusinessConstraints` (hard metric/latency/size/memory/robustness/overfitting gates and user-supplied `cost_matrix` / FP/FN costs), bounded `SoftPreferences`, and deterministic rule-based `WinnerRecommendation` (`recommended`, `no_eligible_winner`, `inconclusive`) with trade-off synthesis.
  - Exposed `compare_models(...)` in `MetrivaClient` and top-level `metriva`, added `metriva compare models` CLI subcommand and human/JSON/HTML reporting support, added comprehensive unit/CLI tests (`tests/unit/test_model_comparison_engine.py`, `tests/cli/test_cli_compare.py`), and documented `docs/model-comparison.md`.
- **Phase 9 (`metriva.generalization`, SDK & CLI)**:
  - Implemented `GeneralizationEngine` and modular pipeline (`src/metriva/generalization/`) for automated detection of `overfitting`, `underfitting`, `good_generalization`, `high_variance`, and `inconclusive` outcomes across classification and regression tasks.
  - Added direction-aware `compute_metric_gap` (`accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `balanced_accuracy`, `mae`, `mse`, `rmse`, `r2`, `explained_variance`) with configurable per-metric `MetricGapThresholds` and strict reuse of Phase 4 `EvaluationEngine`.
  - Added deterministic, leakage-free learning curve generation (`generate_learning_curves`) via safe `sklearn.base.clone` without mutating user estimators in place, with explicit capability reporting for non-clonable or inference-only formats.
  - Added evidence-linked possible causes (`is_directly_measured` vs candidate explanations) and prioritized actionable `GeneralizationRecommendation` outputs.
  - Exposed `analyze_generalization(...)` in `MetrivaClient` and top-level `metriva`, added `metriva model generalization` CLI command with reporting integration, added unit/CLI tests, and documented usage in `docs/generalization-analysis.md`.
- **Phase 8 (`metriva.cli` & `metriva.reporting`)**:
  - Registered console script entry point `metriva = "metriva.cli.main:app"` in `pyproject.toml` with Python 3.10-compatible `typer` & `rich` dependencies.
  - Added modular CLI groups under `src/metriva/cli/` (`model`, `data`, `report`, `config`, `doctor`) delegating strictly to SDK and Core Engine services without duplicating analytical logic.
  - Added reusable reporting exporters (`render_human_report`, `render_json_report`, `render_html_report`, `export_report`, `load_report_payload`) in `metriva.reporting` with overwrite protection and strict finite-float JSON safety.
  - Added safe tabular dataset loading (`load_tabular_dataset` supporting CSV with stdlib fallback, JSON, and optional Parquet) and safe non-deserializing artifact handling (`load_model_for_cli` refusing pickle/joblib unless explicit `--trust-model`).
  - Documented deterministic exit codes (`0` success, `1` general failure, `2` invalid arguments, `3` configuration error, `4` unsupported/security/missing error, `5` `--fail-on-findings`), updated CLI tests in `tests/cli/`, and added `docs/cli.md`.
- **Phase 7 (`metriva` & `metriva.sdk`)**:
  - Added production-ready `MetrivaClient` (context manager, reusable Core Engine instances, 4-tier `MetrivaConfig` / `SDKConfig` resolution, secret-safe logging, clean lifecycle tracking) in `metriva.sdk.client`.
  - Added stateless public SDK functions (`load_model`, `inspect_model_artifact`, `evaluate_model`, `audit_data_quality`, `run_robustness_test`, `run_perturbation_analysis`, `detect_model_drift`, `explain_model`, `run_advanced_testing`, `audit_model`) with lazy PEP 562 top-level exports in `metriva.__init__`.
  - Added `ModelAuditReport`, `.to_dict()`, `.to_json()`, and `.summary()` developer utilities on `MetrivaDomainModel`, strict JSON serialization helpers (`to_dict`, `to_json`, `save_json` rejecting `NaN`/`Infinity`), and `SDKError`/`SerializationError`.
  - Added 6 runnable SDK scripts under `examples/`, comprehensive `docs/python-sdk.md`, and full `tests/sdk/` test coverage.
- **Phase 6 (`metriva.robustness`, `metriva.drift`, `metriva.explainability`, `metriva.advanced_testing`)**:
  - Added non-mutating `PerturbationAnalyzer` and `RobustnessEngine` supporting numerical noise, small variations, feature masking, missing-value injection, scaling variations, categorical swaps, and distribution shifts with deterministic seeds, metric degradation respecting optimization direction, and weighted `0-100` `RobustnessScoreBreakdown`.
  - Added `DriftDetectionEngine` (`metriva.drift`) covering covariate data drift, missingness drift, prediction/probability drift, and labeled concept drift using quantile/categorical PSI, two-sample KS, Chi-square, base-2 Jensen-Shannon divergence, and Benjamini-Hochberg / Bonferroni multiple-comparison adjustments.
  - Added `ExplainabilityEngine` (`metriva.explainability`) supporting model-agnostic permutation importance and perturbation sensitivity, model-specific native attributes via adapters, approximate local baseline occlusion, capability-aware unsupported warnings, and optional non-mandatory `[explainability]` (`shap`) integration.
  - Added unified `AdvancedTestingEngine` (`metriva.advanced_testing`) and top-level SDK entry points (`run_robustness_test`, `run_perturbation_analysis`, `detect_model_drift`, `explain_model`, `run_advanced_testing`) in `metriva` and `metriva.sdk` with JSON-safe Pydantic v2 result contracts, tests, and `docs/advanced-model-testing.md`.
- **Phase 5 (`metriva.data_quality`)**:
  - Added non-mutating `DataQualityEngine` and `audit_data_quality(...)` (also exposed via `metriva.sdk` and `metriva.audit_data_quality`) supporting Pandas DataFrames, NumPy 1D/2D arrays, and record mappings without requiring Pandas at runtime.
  - Added dataset profiling (`profile_dataset`), missing value & whitespace/empty-string analysis (`analyze_missing_values`), duplicate row & duplicate column detection (`analyze_duplicates`), statistical outlier detection (`detect_outliers` for `iqr`, `z_score`, and MAD `modified_z_score`), and continuous-aware class imbalance analysis (`analyze_class_imbalance`).
  - Added feature/target relationship analysis (`analyze_features` with Pearson, correlation ratio `eta`, and bias-corrected Cramér's V) and suspicious identifier detection.
  - Added 5-part leakage detection (`detect_leakage`) covering target leakage, identifier/sequential leakage, train/test overlap leakage, temporal split leakage, and prediction-time/post-outcome metadata leakage while explicitly distinguishing confirmed evidence from suspicious patterns.
  - Added transparent configurable `0-100` `DataQualityScore` (`compute_data_quality_score`) normalizing weights strictly across available checks, plus JSON-safe Pydantic v2 result models, Phase 5 unit/integration tests, and `docs/data-quality-and-leakage.md`.
- **Phase 4 (`metriva.evaluation`)**:
  - Added `EvaluationEngine` orchestrator, `BaseTaskEvaluator`, `NormalizedPredictions`, and `prepare_evaluation_inputs` supporting NumPy, Pandas DataFrame/Series, and Python sequences without mutating inputs.
  - Added extensible `MetricRegistry` (`create_default_metric_registry`, `get_default_metric_registry`) with metadata, optimization directions, task compatibility, and duplicate guards.
  - Added classification metrics (accuracy, balanced accuracy, precision/recall/F1 + macro/micro/weighted/samples averages, confusion matrix with normalization, specificity, MCC, Cohen's kappa, ROC-AUC/OvR/OvO, PR-AUC, Log Loss, Brier Score, top-k accuracy, Hamming loss, Jaccard).
  - Added regression metrics (MAE, MSE, RMSE, R2, Explained Variance, MedAE, Max Error, MAPE with zero-target policy, sMAPE, MSLE, MASE with optional `y_train`) with single/multi-output support.
  - Added clustering evaluation separating internal metrics (Silhouette, Calinski-Harabasz, Davies-Bouldin) from optional external metrics (`adjusted_rand`, `normalized_mutual_info`, `homogeneity`, `completeness`, `v_measure`).
  - Added probability validation, Brier score, Log Loss, reliability curve binning, and Expected Calibration Error (ECE) in `metriva.evaluation.calibration`.
  - Added JSON-safe `EvaluationResult` schema (`to_audit_result_metrics()`, explicit undefined metric tracking with zero `NaN`/`Infinity`).
  - Added `numpy>=1.26` and `scikit-learn>=1.4` to core `dependencies` (and `pandas>=2.1` to `dev`), plus Phase 4 tests and documentation.
- **Phase 3 (`metriva.adapters`)**:
  - Added `BaseModelAdapter`, `ModelAdapterProtocol`, `ArtifactFormat`, `ArtifactInspectionResult`, and `ModelCapabilities` (tri-state runtime capability reporting).
  - Added `AdapterRegistry`, deterministic framework MRO detection (`detect_framework_hints_from_object`), and safe non-deserializing artifact format inspection (`inspect_artifact`).
  - Added framework adapters (`SklearnAdapter`, `XGBoostAdapter`, `LightGBMAdapter`, `PyTorchAdapter`, `TensorFlowAdapter`, `ONNXAdapter`) and extensible `CustomModelAdapter`.
  - Added adapter-specific exceptions (`AdapterRegistrationError`, `AdapterDetectionError`, `MissingDependencyError`) inheriting from `metriva.core.exceptions.AdapterError`.
  - Added `[project.optional-dependencies]` groups (`pytorch`, `all`, plus updated `xgboost`, `lightgbm`, `onnx`) in `pyproject.toml`.
  - Added unit and framework integration tests (`tests/unit/test_adapter_core.py`, `tests/integration/test_adapter_frameworks.py`) and adapter documentation (`docs/model-adapter-architecture.md`, `docs/supported-frameworks.md`, `docs/custom-adapter-guide.md`, `docs/artifact-format-support.md`).
- **Phase 2 (`metriva.core`)**:
  - Added core string enumerations (`TaskType`, `FrameworkType`, `ExecutionMode`, `AuditStatus`, `AuditModule`, `DatasetFormat`, `LogLevel`, `LogFormat`, `ReportFormat`, `RecommendationCategory`, `SeverityLevel`, `ExperimentStatus`) in `metriva.core.enums`.
  - Added Pydantic v2 validated domain contracts (`EvaluationConfig`, `ModelMetadata`, `DatasetMetadata`, `AuditConfig`, `AuditResult`, `Recommendation`, `OptimizationExperiment`) in `metriva.core.models`.
  - Added centralized configuration schemas (`MetrivaConfig`) and 4-tier loader (`load_config`, `load_config_file`, `load_env_overrides`) supporting built-in defaults, optional YAML/JSON files, `METRIVA_*` environment overrides, and programmatic overrides.
  - Added the `MetrivaError` exception hierarchy (`metriva.core.exceptions`), secret-safe structured/human logging (`metriva.core.logging`), and deterministic validation utilities (`metriva.core.validation`).
  - Added `pydantic>=2.0` to core runtime dependencies and optional `yaml` (`pyyaml>=6.0`) extra in `pyproject.toml`.
  - Added Phase 2 unit and integration test suites and documentation (`docs/core-domain-models.md`, `docs/configuration-reference.md`, `docs/error-handling.md`).
- Planned: Phase 3+ security policies, adapters, evaluation engines, CLI, SDK, AI engines, Local Agent, and Web Platform.

## [0.1.0] - 2026-11-30

### Added
- Established the Phase 1 project foundation and three-interface architecture (CLI, Python SDK, Web Platform) backed by a shared Core Engine.
- Configured Python `src`-layout package structure (`metriva-ai` / `import metriva`) in `pyproject.toml` with optional framework integration groups and `dev` tooling (`pytest`, `ruff`, `mypy`, `build`).
- Created package namespace skeletons across all core architectural layers under `src/metriva/`.
- Added `web/frontend/`, `web/backend/`, `examples/`, and categorized `tests/` directories.
- Authored foundational documentation: `README.md`, `CONTRIBUTING.md`, `SECURITY.md`, `docs/architecture.md`, `docs/installation.md`, `docs/development.md`, `docs/security.md`, `docs/roadmap.md`, and `docs/decisions/ADR-001-shared-core-engine.md`.
- Added `.gitattributes` for cross-platform line-ending consistency and GitHub Actions CI workflow (`.github/workflows/tests.yml`).
- Added initial unit and repository-structure validation tests under `tests/`.

### Changed
- Removed premature `metriva` console script entry point from `pyproject.toml` until `metriva.cli.main` is implemented; kept base dependencies lightweight (`dependencies = []`) and moved future framework integrations to optional extras.
