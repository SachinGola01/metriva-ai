# Error Handling & Logging Reference

> **Status:** Implemented in Phase 2 (`metriva.core.exceptions`, `metriva.core.logging`).

---

## 1. Exception Hierarchy (`metriva.core.exceptions`)

All MetrivaAI domain and runtime exceptions inherit from `MetrivaError`:

```text
MetrivaError
├── ConfigurationError
├── ValidationError
├── ModelError
│   ├── ModelLoadError
│   └── UnsupportedModelError
├── DatasetError
├── EvaluationError
├── AdapterError
├── SecurityError
├── OptimizationError
├── ReportingError
└── StorageError
```

### Design Guarantees
- **Consistent Error Codes & Context:** Each exception provides `error_code`, `message`, optional sanitized `context`, and `to_dict()` for structured CLI/SDK/Local Agent reporting.
- **Exception Chaining:** Preserves underlying causes via standard Python `raise ... from exc` or `cause=...`.
- **Automatic Secret Redaction:** Keys matching sensitive fragments (`api_key`, `token`, `secret`, `password`, `credential`, `authorization`, `cookie`, `private_key`, `auth`) in `context` are automatically replaced with `[REDACTED]`.

---

## 2. Structured Logging (`metriva.core.logging`)

MetrivaAI uses Python's standard `logging` library with an explicit, non-intrusive initialization API:

```python
from metriva.core import LogFormat, LogLevel, configure_logging, get_logger

logger = configure_logging(
    level=LogLevel.INFO,
    log_format=LogFormat.STRUCTURED,
)
core_logger = get_logger("core")
core_logger.info("Audit configuration validated", extra={"run_id": "run-001"})
```

### Logging Guarantees
1. **No Root Logger Mutation:** Importing `metriva` or calling `configure_logging()` never modifies Python's root logger (`logging.getLogger()`). Configuration applies strictly within the `metriva` logger namespace with `propagate = False`.
2. **Idempotent Handler Management:** Calling `configure_logging()` multiple times replaces previously managed MetrivaAI handlers instead of stacking duplicate handlers.
3. **Structured & Human Formats:**
   - `structured`: Single-line JSON with UTC ISO-8601 `timestamp`, `level`, `logger`, `message`, optional `context`, and optional `exception`.
   - `human`: Readable development line (`<timestamp> | <LEVEL> | <logger> | <message>`).
4. **Secret Scrubbing:** `SensitiveDataFilter` and formatters redact sensitive `extra` keys as well as inline `key=value`, `key: value`, and `Bearer <token>` strings.
5. **Cross-Platform Compatibility:** Avoids OS-specific logging facilities so behavior is identical across Windows and Linux.
