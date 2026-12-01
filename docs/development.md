# Development Standards & Workflow

This guide defines the engineering standards established across Phases 1–4 for all MetrivaAI code and documentation.

For detailed design references, see:
- [Core Domain Models](core-domain-models.md)
- [Configuration Reference](configuration-reference.md)
- [Error Handling & Logging](error-handling.md)
- [Model Adapter Architecture](model-adapter-architecture.md)
- [Custom Adapter Guide](custom-adapter-guide.md)
- [Evaluation Engine](evaluation-engine.md)
- [Data Quality & Leakage Detection](data-quality-and-leakage.md)
- [Advanced Model Testing](advanced-model-testing.md)
- [Python SDK Guide](python-sdk.md)
- [CLI Reference](cli.md)

---

## 1. Core Engineering Principles

1. **Shared Core Engine First**: Implement analytical and optimization logic inside `src/metriva/` Core modules—never inside `cli/`, `sdk/`, or `web/` handlers.
2. **Local-First by Default**: Never assume internet access or remote cloud storage for model evaluation, data inspection, or optimization.
3. **Lightweight Base Package**: Keep mandatory dependencies minimal; guard optional framework imports cleanly inside adapter modules.
4. **Honest Empirical Reporting**: Optimization and recommendation components must report measured outcomes and constraints without claiming guaranteed improvements.

---

## 2. Python Standards

- **Supported Versions**: Python `>=3.10`. Use modern syntax (`list[str]`, `X | None`, `from __future__ import annotations` where helpful).
- **Type Hints**: All functions, methods, and public classes must be fully typed. Code must pass `mypy src` in strict mode.
- **Module Boundaries & Dependencies**:
  - Keep functions small, cohesive, and single-purpose.
  - Avoid circular imports: dependency flow goes downward (`cli` / `sdk` / `local_agent` -> `core` -> domain modules & `adapters` -> `security` / `storage` / `reporting`).
  - Avoid unnecessary global mutable state; pass explicit configuration/context objects.
- **Error Handling**: All domain/runtime errors inherit from `MetrivaError` (`metriva.core.exceptions`), preserve original causes via `raise ... from exc` or `cause=...`, and redact sensitive context keys automatically.
- **Logging Strategy**: Use `configure_logging(...)` and `get_logger(...)` from `metriva.core.logging`. MetrivaAI configures only the `metriva` logger namespace (never the root logger), supports `structured` JSON and `human` formats, prevents duplicate handlers, and redacts secrets/tokens automatically.
- **Cross-Platform Support**:
  - Always use `pathlib.Path` instead of hardcoded `/` or `\` separators.
  - Specify `encoding="utf-8"` explicitly when reading or writing text files (critical on Windows).
  - Respect `.gitattributes` line-ending rules (`LF` for Python/Markdown/YAML/TOML, `CRLF` for `.ps1`/`.bat`).

---

## 3. Code Quality & Verification Commands

Run these checks from the repository root before committing:

```bash
# Lint and formatting check
ruff check src tests

# Static type checking
mypy src

# Test suite
pytest

# Source distribution and wheel build check
python -m build
```

---

## 4. Testing Strategy

Tests are organized by scope under `tests/`:

- `tests/unit/`: Fast, isolated unit tests for core logic, validators, and utilities.
- `tests/integration/`: Cross-module pipeline and repository integrity tests.
- `tests/sdk/`: Public Python SDK API contract tests.
- `tests/cli/`: CLI argument parsing, exit code, and output tests.
- `tests/ai/`: AI diagnostic rule and controlled optimization validation tests.
- `tests/web/`: Web backend and Local Agent integration tests.
- `tests/security/`: Path validation, deserialization policy, and agent auth tests.

### Testing Rules

- Never fabricate or mock away core assertions to fake passing tests.
- Use `tmp_path` fixtures for file I/O tests so runs remain isolated and clean on both Windows and Linux.
- Keep unit tests deterministic by seeding RNGs explicitly.

---

## 5. Documentation & ADR Expectations

- Every public module, class, and function requires a clear docstring.
- Architectural changes affecting boundaries, interfaces, or security posture should include a new Architecture Decision Record under `docs/decisions/` (e.g., `ADR-002-...md`).
- Documentation must accurately reflect what is currently implemented versus planned.
