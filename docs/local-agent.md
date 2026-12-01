# MetrivaAI Local Agent (`metriva.local_agent`)

The **MetrivaAI Local Agent** runs locally on the user's machine so models and datasets never need to leave local storage while still powering the Web Platform UI.

## 1. Architecture & Protocol

- **Service Module:** `src/metriva/local_agent/` (`config.py`, `contracts.py`, `executor.py`, `server.py`)
- **CLI Integration:** `metriva agent start`, `metriva agent pair`, `metriva agent status`
- **Bounded Background Execution:** Uses a configurable `ThreadPoolExecutor` (`max_workers=2` default) with stage progress updates (`0% -> 100%`) and cooperative cancellation (`POST /audits/{audit_id}/cancel`).
- **Core Engine Reuse:** Calls `load_model_for_cli`, `load_tabular_dataset`, `load_domain_dataset`, `MetrivaClient.audit_model`, `MetrivaClient.assess_deployment`, `MetrivaClient.compare_models`, `ReportBuilder`, and `export_report` directly — never duplicating ML evaluation logic.

## 2. Endpoints (`127.0.0.1:8765`)

| Method & Path | Auth Required | Purpose |
| --- | --- | --- |
| `GET /health` | No | Liveness, loopback status, active jobs, zero-secret posture |
| `GET /version` | No | Agent, MetrivaAI, Python, and platform versions |
| `POST /pair` | Pairing Secret | Issues short-lived bearer token (stored hashed as SHA-256) |
| `POST /heartbeat` | Bearer Token | Refreshes active connectivity status |
| `POST /inspect/model` | Bearer Token | Non-deserializing artifact check inside approved directories |
| `POST /inspect/dataset` | Bearer Token | Scoped schema & row/column profiling |
| `POST /audits` | Bearer Token | Enqueues bounded background local audit (`202 Accepted`) |
| `GET /audits/{audit_id}/status` | Bearer Token | Live stage, percentage progress, error state |
| `GET /audits/{audit_id}` | Bearer Token | Completed structured report & report directory |
| `POST /audits/{audit_id}/cancel` | Bearer Token | Cooperative cancellation signal |
| `POST /comparisons` | Bearer Token | Multi-model comparison inside approved workspace |
| `POST /tokens/revoke` | Bearer Token | Immediately revoke active bearer tokens for this agent |
| `GET /logs` | Bearer Token | Redacted ring-buffered execution logs |
