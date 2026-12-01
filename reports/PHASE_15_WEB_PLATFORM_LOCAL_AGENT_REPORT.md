# Phase 15 Report — Web Platform & Local Agent

- **Project:** MetrivaAI (`metriva-ai` / `import metriva`)
- **Repository:** `https://github.com/SachinGola01/metriva-ai`
- **Branch:** `main`
- **Commit Message:** `Implement Phase 15 web platform and local agent`
- **Commit Hash:** `3da4d71ec10cc716b6f5695c6800ecf5fed13c31` (`3da4d71`)
- **Push Status:** Pushed to `origin/main` (`d2613c9..3da4d71`)
- **GitHub Actions Run:** https://github.com/SachinGola01/metriva-ai/actions/runs/46654290734 (`9/9` jobs `completed` / `success`: `8/8` Python matrix jobs + `1/1` Frontend job)

---

## 1. Features Implemented

Phase 15 introduces MetrivaAI's browser-accessible **Web Platform**, **Local-First Agent**, **Security Boundary**, **Persistent Metadata Storage**, and **CLI Entrypoints**, while strictly reusing MetrivaAI's existing Core, Universal Adapter, Evaluation, Data Quality, Robustness, Drift, Explainability, Generalization, Comparison, Advisor, Health Score, Deployment Readiness, Universal Domain, and Reporting engines (`MetrivaClient`, `load_model_for_cli`, `load_tabular_dataset`, `load_domain_dataset`, `ReportBuilder`, `export_report`):

- **Security Hardening (`metriva.security`):**
  - `tokens.py`: Ephemeral short-lived pairing/session bearer tokens stored strictly as SHA-256 hashes (`hash_token`), verified with `hmac.compare_digest` (`verify_token`, `EphemeralTokenManager`), never persisted or logged in plaintext.
  - `paths.py`: Canonical workspace root normalization (`normalize_approved_roots`), traversal/out-of-root containment (`validate_scoped_path`), upload filename sanitization (`validate_upload_filename`), extension allowlists (`ALLOWED_MODEL_EXTENSIONS`, `ALLOWED_DATASET_EXTENSIONS`), and bounded upload size enforcement (`validate_upload_size`).
  - `network.py`: Loopback-only host validation (`127.0.0.1`, `localhost`, `::1`, `validate_agent_bind_host`), DNS-rebinding `Host` header validation (`validate_host_header`), and CSRF `Origin` allowlist checks (`validate_origin_header`, `DEFAULT_ALLOWED_ORIGINS`).
  - `artifacts.py`: Non-deserializing artifact format classification (`inspect_and_authorize_artifact`) gating pickle/joblib/PyTorch checkpoints behind explicit `trust_model=True`.
- **PostgreSQL-Portable Persistence (`metriva.storage`):**
  - `models.py` & `repository.py`: Typed records (`WebExecutionMode`, `JobLifecycleStatus`, `RegisteredModelRecord`, `RegisteredDatasetRecord`, `WebAuditRecord`, `WebComparisonRecord`, `RegisteredAgentRecord` with hash-only `token_hash` validation) behind the `MetadataRepository` protocol.
  - `sqlite.py`: Thread-safe `SQLiteMetadataRepository` (`check_same_thread=False`, strict finite JSON serialization `allow_nan=False`, pagination/search filters, and retention pruning `cleanup_retention`).
- **Local-First Execution Agent (`metriva.local_agent`):**
  - `config.py`, `contracts.py`, `executor.py`, `server.py`: Loopback-bound FastAPI local agent (`127.0.0.1:8787`) executing audits locally over approved directories via `ThreadPoolExecutor`, supporting cooperative cancellation (`threading.Event`), redacted ring-buffered execution logs, local report exports (`html`, `json`, `csv`, `pdf`, `human`), and zero hidden telemetry.
- **Web Backend API (`web/backend/app`):**
  - `config.py`, `schemas.py`, `services.py`, `main.py`: FastAPI REST backend (`/api/v1/health`, `version`, `dashboard`, `settings`, `storage/cleanup`, `models`, `models/upload`, `datasets`, `datasets/upload`, `audits`, `audits/{id}/status`, `audits/{id}/cancel`, `audits/{id}/report`, `audits/{id}/report/{format}`, `comparisons`, `agent/status`, `agent/register`, `agent/heartbeat`). Defaults to Mode A (`local_first`) with `allow_server_execution=False` unless explicitly enabled for Mode B (`server`) uploads.
- **Web Frontend (`web/frontend`):**
  - React + TypeScript + Vite + Tailwind + Recharts + Lucide UI across Dashboard, Models, Datasets, New Audit, Audit Results (Health Gauge, Overview, Checks, Explainability & Leakage, Issues & Recommendations, Report & Logs), Comparison, History, and Settings views, with strictly separated Demo Mode sample data (`demoData.ts`).
- **CLI Commands (`metriva.cli.commands`):**
  - `metriva agent start|status|pair` (`agent_cmd.py`) and `metriva web start` (`web_cmd.py`).
- **Packaging, CI & Documentation:**
  - Added `[web]` extra in `pyproject.toml`, added CI `frontend` job (`ubuntu-latest`, Node `22`, `npm ci`, `npm test`, `npm run build`) alongside the 8 Python matrix jobs in `.github/workflows/tests.yml`, and added `docs/{web-platform.md,local-agent.md,web-api.md,local-first-security.md}` plus updates to `README.md`, `CHANGELOG.md`, `docs/{architecture.md,installation.md,supported-frameworks.md}`.

---

## 2. Architecture, New & Modified Files

### New Files
- `src/metriva/security/`: `tokens.py`, `paths.py`, `network.py`, `artifacts.py`
- `src/metriva/storage/`: `models.py`, `repository.py`, `sqlite.py`
- `src/metriva/local_agent/`: `config.py`, `contracts.py`, `executor.py`, `server.py`
- `src/metriva/cli/commands/`: `agent_cmd.py`, `web_cmd.py`
- `web/__init__.py`, `web/backend/__init__.py`, `web/backend/app/`: `__init__.py`, `config.py`, `schemas.py`, `services.py`, `main.py`
- `web/frontend/`: `index.html`, `package.json`, `package-lock.json`, `postcss.config.js`, `tailwind.config.js`, `tsconfig.json`, `vite.config.ts`, `src/{main.tsx,index.css,App.tsx}`, `src/components/StatusBadge.tsx`, `src/data/demoData.ts`, `src/pages/{AuditResultsPage,ComparisonPage,DashboardPage,DatasetsPage,HistoryPage,ModelsPage,NewAuditPage,SettingsPage}.tsx`, `src/services/api.ts`, `src/test/{App.test.tsx,setup.ts}`, `src/types/api.ts`
- `tests/security/test_phase15_security_and_storage.py`, `tests/web/test_local_agent_and_backend_api.py`
- `docs/`: `web-platform.md`, `local-agent.md`, `web-api.md`, `local-first-security.md`

### Modified Files
- `.github/workflows/tests.yml`, `.gitignore`, `pyproject.toml`, `README.md`, `CHANGELOG.md`
- `src/metriva/security/__init__.py`, `src/metriva/storage/__init__.py`, `src/metriva/local_agent/__init__.py`
- `src/metriva/cli/main.py`, `src/metriva/cli/commands/__init__.py`
- `docs/architecture.md`, `docs/installation.md`, `docs/supported-frameworks.md`

---

## 3. Local Verification Results (Pre-Commit)

- **Ruff (`ruff check src tests examples web/backend`):** `All checks passed!`.
- **Strict Mypy:**
  - `mypy --no-incremental src`: `Success: no issues found in 181 source files`.
  - `mypy --no-incremental --python-version 3.10 --explicit-package-bases src web/backend`: `Success: no issues found in 187 source files`.
- **Pytest (`python -m pytest -v -rs` with `GITHUB_ACTIONS=true`, `TERM=xterm-256color`, `COLUMNS=80`):** `220 passed, 3 skipped, 1 failed` in `206.66s`:
  - All Phase 15 tests in `tests/security/test_phase15_security_and_storage.py` and `tests/web/test_local_agent_and_backend_api.py` passed.
  - The 3 skipped tests are the pre-existing optional framework integration tests in `tests/integration/test_adapter_frameworks.py` (`xgboost`, `lightgbm`, `tensorflow` not installed locally).
  - The 1 local failure (`tests/cli/test_cli_core_config_doctor_report.py::test_cli_help_version_and_subcommand_registration` at `subprocess.run([cli_bin, "--version"])`) occurred because the local Windows Application Control policy blocked `C:\Users\ACER\AppData\Local\Programs\Python\Python313\Scripts\metriva.EXE` (`OSError: [WinError 4551]`); in-process `CliRunner` assertions passed.
- **Frontend Tests & Build (`web/frontend`):**
  - `npm test` (`vitest run`): `Test Files 1 passed (1)`, `Tests 3 passed (3)` (`src/test/App.test.tsx`).
  - `npm run build` (`tsc -b && vite build`): `built in 13.37s` (exit code `0`).
- **Package Build & Smoke Checks (`python -m build --no-isolation`, `python -m pip install --no-deps --no-build-isolation -e .`):**
  - `Successfully built metriva_ai-0.1.0.tar.gz and metriva_ai-0.1.0-py3-none-any.whl`; editable install succeeded (`metriva-ai 0.1.0`).
  - SDK check: `SDK: 0.1.0 exports: 90`.
  - CLI `CliRunner` smoke check: `VERSION: metriva-ai 0.1.0`, `agent --help` exit code `0`, `web --help` exit code `0`.

---

## 4. GitHub Actions Matrix & Frontend CI Results (`3da4d71` — Run `46654290734`)

URL: https://github.com/SachinGola01/metriva-ai/actions/runs/46654290734

| Job ID | Job / Runner | Status | Conclusion |
|---|---|---|---|
| `142666461486` | `ubuntu-latest / Python 3.10` | `completed` | `success` |
| `142666461438` | `ubuntu-latest / Python 3.11` | `completed` | `success` |
| `142666461469` | `ubuntu-latest / Python 3.12` | `completed` | `success` |
| `142666461224` | `ubuntu-latest / Python 3.13` | `completed` | `success` |
| `142666461366` | `windows-latest / Python 3.10` | `completed` | `success` |
| `142666461165` | `windows-latest / Python 3.11` | `completed` | `success` |
| `142666461283` | `windows-latest / Python 3.12` | `completed` | `success` |
| `142666461514` | `windows-latest / Python 3.13` | `completed` | `success` |
| `142666460768` | `Web Frontend Build & Tests` (`ubuntu-latest`) | `completed` | `success` |

**CI Total:** **9/9 `completed / success`** (`8/8` Python matrix + `1/1` Web Frontend)
