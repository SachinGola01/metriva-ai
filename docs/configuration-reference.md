# Configuration Reference

> **Status:** Implemented in Phase 2 (`metriva.core.config`, `metriva.core.config_loader`).

---

## 1. Configuration Architecture & Precedence

MetrivaAI uses centralized Pydantic v2 configuration (`MetrivaConfig`) shared across CLI, Python SDK, and Local Agent workflows. Every configuration model sets `extra="forbid"` so typos or unknown settings fail immediately with `ConfigurationError`.

Configuration values resolve in strict precedence order (**highest to lowest**):

1. **Explicit programmatic configuration** (`overrides` dict or `MetrivaConfig` passed to `load_config()`)
2. **Environment variables** (`METRIVA_*`)
3. **Configuration file** (optional YAML `.yaml`/`.yml` or JSON `.json`)
4. **Built-in defaults** (local-first defaults in `MetrivaConfig`)

When a `MetrivaConfig` instance is passed via `overrides`, only fields explicitly supplied on that instance (`model_fields_set`) override lower-precedence sources.

---

## 2. Configuration Schema & Defaults

```yaml
project:
  name: MetrivaAI
  execution_mode: local # local | local_agent
  workspace_dir: null

evaluation:
  default_task: binary_classification # alias "classification" is normalized to binary_classification
  random_seed: 42

logging:
  level: INFO # DEBUG | INFO | WARNING | ERROR | CRITICAL
  format: structured # structured | human
  logger_name: metriva

security:
  local_execution: true
  allow_unsafe_model_formats: false
  max_model_size_mb: 2048
  redact_sensitive_logs: true

reporting:
  default_format: html # json | markdown | html
  output_dir: .metriva/reports
```

> **Optional YAML Support:** JSON configuration files work with only the base installation. Loading `.yaml`/`.yml` files requires `PyYAML` (`pip install "metriva-ai[yaml]"`). Missing `PyYAML` raises an explicit `ConfigurationError`.

---

## 3. Environment Variables

### Canonical Variables (`METRIVA_<SECTION>__<FIELD>`)

| Environment Variable | Section / Field | Type |
| --- | --- | --- |
| `METRIVA_PROJECT__NAME` | `project.name` | `str` |
| `METRIVA_PROJECT__EXECUTION_MODE` | `project.execution_mode` | `local` \| `local_agent` |
| `METRIVA_PROJECT__WORKSPACE_DIR` | `project.workspace_dir` | `Path \| None` (`none`/`null`/empty -> `None`) |
| `METRIVA_EVALUATION__DEFAULT_TASK` | `evaluation.default_task` | `TaskType` or alias (`classification`) |
| `METRIVA_EVALUATION__RANDOM_SEED` | `evaluation.random_seed` | `int` (`>= 0`) |
| `METRIVA_LOGGING__LEVEL` | `logging.level` | `DEBUG`..`CRITICAL` |
| `METRIVA_LOGGING__FORMAT` | `logging.format` | `structured` \| `human` |
| `METRIVA_LOGGING__LOGGER_NAME` | `logging.logger_name` | `str` |
| `METRIVA_SECURITY__LOCAL_EXECUTION` | `security.local_execution` | `bool` (`true`/`1`/`yes`/`on` or `false`/`0`/`no`/`off`) |
| `METRIVA_SECURITY__ALLOW_UNSAFE_MODEL_FORMATS` | `security.allow_unsafe_model_formats` | `bool` |
| `METRIVA_SECURITY__MAX_MODEL_SIZE_MB` | `security.max_model_size_mb` | `int` (`> 0`) |
| `METRIVA_SECURITY__REDACT_SENSITIVE_LOGS` | `security.redact_sensitive_logs` | `bool` |
| `METRIVA_REPORTING__DEFAULT_FORMAT` | `reporting.default_format` | `json` \| `markdown` \| `html` |
| `METRIVA_REPORTING__OUTPUT_DIR` | `reporting.output_dir` | `Path` |

### Supported Shorthand Aliases
- `METRIVA_PROJECT_NAME` -> `METRIVA_PROJECT__NAME`
- `METRIVA_EXECUTION_MODE` -> `METRIVA_PROJECT__EXECUTION_MODE`
- `METRIVA_WORKSPACE_DIR` -> `METRIVA_PROJECT__WORKSPACE_DIR`
- `METRIVA_DEFAULT_TASK` -> `METRIVA_EVALUATION__DEFAULT_TASK`
- `METRIVA_RANDOM_SEED` -> `METRIVA_EVALUATION__RANDOM_SEED`
- `METRIVA_LOG_LEVEL` -> `METRIVA_LOGGING__LEVEL`
- `METRIVA_LOG_FORMAT` -> `METRIVA_LOGGING__FORMAT`
- `METRIVA_LOCAL_EXECUTION` -> `METRIVA_SECURITY__LOCAL_EXECUTION`
- `METRIVA_REPORT_FORMAT` -> `METRIVA_REPORTING__DEFAULT_FORMAT`

Unknown keys under known sections (e.g., `METRIVA_PROJECT__UNKNOWN`) and invalid integers/booleans raise `ConfigurationError`.
