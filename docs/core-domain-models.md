# Core Domain Models Reference

> **Status:** Implemented in Phase 2 (`metriva.core.models`, `metriva.core.enums`, `metriva.core.validation`).
> These models define the canonical data contracts shared by the future **CLI**, **Python SDK**, and **Web Platform / Local Agent**. Actual model loading, dataset processing, evaluation execution, AI diagnosis, and optimization algorithms are **planned** for Phases 3–15.

---

## 1. Public vs. Internal Interfaces

- **Top-Level Package (`metriva`)**: Intentionally kept lightweight in Phase 2 (`__version__`, `__version_info__`). The public SDK entry point (`metriva.audit(...)`) is reserved for Phase 10 and is not exposed prematurely.
- **Core Contracts (`metriva.core`)**: Reusable Pydantic v2 contracts and enums that decouple analytical pipelines from interface-specific frameworks (`typer`, `fastapi`, browser UI).

All domain models inherit from `MetrivaDomainModel` (`extra="forbid"`, `validate_assignment=True`, `str_strip_whitespace=True`) so unrecognized or malformed fields fail explicitly.

---

## 2. Enumerations (`metriva.core.enums`)

### `TaskType`
| Member | String Value |
| --- | --- |
| `BINARY_CLASSIFICATION` | `"binary_classification"` |
| `MULTICLASS_CLASSIFICATION` | `"multiclass_classification"` |
| `MULTILABEL_CLASSIFICATION` | `"multilabel_classification"` |
| `REGRESSION` | `"regression"` |
| `CLUSTERING` | `"clustering"` |

### `FrameworkType`
| Member | String Value |
| --- | --- |
| `SCIKIT_LEARN` | `"scikit_learn"` |
| `PYTORCH` | `"pytorch"` |
| `TENSORFLOW` | `"tensorflow"` |
| `XGBOOST` | `"xgboost"` |
| `LIGHTGBM` | `"lightgbm"` |
| `ONNX` | `"onnx"` |
| `CUSTOM` | `"custom"` |

Additional core enums: `ExecutionMode`, `AuditStatus`, `AuditModule`, `DatasetFormat`, `LogLevel`, `LogFormat`, `ReportFormat`, `RecommendationCategory`, `SeverityLevel`, `ExperimentStatus`.

---

## 3. Domain Model Contracts (`metriva.core.models`)

### `EvaluationConfig`
Defines task type, metrics, and evaluation parameters:
- `task_type: TaskType`
- `primary_metric: str`
- `additional_metrics: list[str]`
- `target_column: str | None`
- `positive_label: str | int | float | bool | None` (restricted to classification tasks)
- `random_seed: int` (default `42`, `>= 0`)
- `allow_custom_metrics: bool` (default `False`)
- `custom_metrics: list[str]`
- `evaluation_options: dict[str, Any]`

**Validation Rules:** Enforces deterministic metric/task compatibility via `validate_task_metric_compatibility()`. Built-in classification metrics (e.g., `accuracy`, `f1`, `roc_auc`) cannot be used for `regression` or `clustering` unless explicitly declared in `custom_metrics`.

### `ModelMetadata`
Describes a model without loading model weights:
- `model_name: str`, `framework: FrameworkType`, `model_version: str`
- `model_path: Path | None` (normalized via `pathlib.Path`)
- `task_type: TaskType | None`
- `input_features: list[str]` (unique non-empty names), `input_schema: dict[str, str]`, `output_info: dict[str, Any]`
- `created_at: datetime | None` (must be timezone-aware)
- `metadata: dict[str, Any]`

### `DatasetMetadata`
Describes a dataset without reading rows:
- `dataset_name: str`, `dataset_path: Path | None`
- `row_count: int | None`, `feature_count: int | None`
- `target_column: str | None`, `feature_names: list[str]`
- `target_info: dict[str, Any]`, `dataset_format: DatasetFormat`
- `metadata: dict[str, Any]`

**Validation Rules:** Rejects duplicate `feature_names`, mismatches between `feature_count` and `len(feature_names)`, and `target_column` appearing inside `feature_names`.

### `AuditConfig`
Combines `model: ModelMetadata`, `dataset: DatasetMetadata`, `evaluation: EvaluationConfig`, `enabled_modules: list[AuditModule]`, `execution_mode: ExecutionMode` (default `local`), `execution_settings`, and `reporting_options`. Verifies matching `task_type` and `target_column` across sub-contracts.

### `AuditResult`
Canonical audit output contract:
- `audit_id: str` (UUID4 by default)
- `model: ModelMetadata`, `dataset: DatasetMetadata`, `task_type: TaskType`
- `metrics: dict[str, float]` (finite floats required), `status: AuditStatus`
- `started_at: datetime`, `completed_at: datetime` (both timezone-aware; `completed_at >= started_at`)
- `duration_seconds: float | None` (auto-computed if omitted)
- `warnings: list[str]`, `diagnostics: dict[str, Any]`, `module_summaries: dict[str, dict[str, Any]]`, `report_paths: dict[str, Path]`

Supports lossless JSON round-trip via `model_dump_json()` and `AuditResult.model_validate_json(...)`.

### `Recommendation`
Future AI Recommendation Engine contract (`recommendation_id`, `title`, `description`, `category`, `severity`, `evidence`, `suggested_action`, `expected_impact`, `confidence` bounded `[0.0, 1.0]`).

### `OptimizationExperiment`
Future AI Optimization Engine contract (`experiment_id`, `original_model_ref`, `experiment_config`, `objective_metric`, `baseline_score`, `candidate_score`, `status`, `trial_count`, `started_at`, `completed_at`, `best_candidate_ref`, `warnings`). Rejects non-finite scores, invalid timestamp ordering, and `completed` status with `trial_count == 0`.

---

## 4. Future Interface Integration

- **CLI (Phase 11):** Parses flags/YAML files into `MetrivaConfig` and `AuditConfig`, calls the Core Engine, and formats `AuditResult` / `Recommendation` / `OptimizationExperiment` for terminal output.
- **Python SDK (Phase 10):** Wraps `metriva.audit(...)` inputs into `AuditConfig` and returns `AuditResult` directly.
- **Web Platform & Local Agent (Phase 15):** Exchanges JSON-serialized `AuditConfig`, `AuditResult`, `Recommendation`, and `OptimizationExperiment` contracts over an authenticated localhost channel.
