# MetrivaAI Web Platform (`web/backend` & `web/frontend`)

MetrivaAI's browser platform provides a responsive React + TypeScript dashboard and FastAPI `/api/v1` gateway layered strictly above the shared MetrivaAI Core Engine, `MetrivaClient`, `ReportingEngine`, SQLite storage (`metriva.storage`), and security policies (`metriva.security`).

## 1. Execution Modes

- **Mode A — Local-First (Default):** Model artifacts and datasets stay on your machine. The Web Platform communicates with your localhost-bound **MetrivaAI Local Agent** (`127.0.0.1:8765`), returning only evaluation summaries, health scores, visualizations, and reports. MetrivaAI never silently falls back to server execution.
- **Mode B — Server Execution (Opt-In Only):** Enabled solely when `--allow-server-execution` / `allow_server_execution=True` is explicitly configured. Users explicitly upload validated artifacts (`max_upload_size_mb` cap, extension & filename sanitization) to execute audits via the backend's bounded background worker pool.

## 2. Frontend Views (`web/frontend/`)

1. **Dashboard:** Total/successful/failed audits, average Model Health Score, active agent status, recent audits, comparison winners, and prioritized advisor recommendations (derived strictly from actual persisted results).
2. **Models:** Local-First model registration or opt-in Server upload, framework/domain/format metadata, non-deserializing inspection status, trust gate status, and audit counts.
3. **Datasets:** Local-First dataset registration or opt-in upload, shape/feature inspection, target/timestamp/text column selection, and validation status.
4. **New Audit:** Interactive domain, task, module toggles (Data Quality, Evaluation, Robustness, Perturbation, Drift, Explainability, Adversarial with epsilon budget, Deployment Readiness, Advisor, Health Score), active execution posture banner, and trust confirmation gate.
5. **Audit Results:** Real Health Score, 6-dimension breakdown with explicit unavailability reasons, metrics table, confusion matrix, ROC/PR/Learning curves and feature importance charts rendered with Recharts when present, recommendations, live progress + cancel button, and HTML/JSON/PDF/CSV report exports.
6. **Model Comparison:** Multi-model selection, composite score bar chart, ranked eligibility breakdown, and ranking factor explanations.
7. **Audit History:** Search, status filter, domain filter, timestamps, health scores, and direct report inspection links.
8. **Settings:** Local Agent status & one-time pairing form, storage/retention cleanup controls, Light/Dark theme switcher, and clearly isolated Development Demo Mode toggle.

## 3. Running Locally

```bash
# Install Python web extras
pip install -e ".[web]"

# Terminal 1: Start Local Agent inside an approved workspace
metriva agent start --workspace ./your_workspace --port 8765

# Terminal 2: Start Web Platform API (Mode A default; add --allow-server-execution only if needed)
metriva web start --port 8000

# Terminal 3 (development frontend): Install & run Vite dev server
cd web/frontend
npm install
npm run dev
```
