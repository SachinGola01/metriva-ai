# MetrivaAI Quick-Start Guide (`0.1.0`)

Follow these seven steps to install MetrivaAI, verify your environment, audit a sample model, generate a report, and run a local-first audit through the Web Platform + Local Agent.

---

## Step 1: Install MetrivaAI

```bash
git clone https://github.com/SachinGola01/metriva-ai.git
cd metriva-ai
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

# Core SDK + CLI only:
pip install -e .

# Or include Web Platform & Local Agent dependencies:
pip install -e ".[web]"
```

## Step 2: Run the Doctor Command

```bash
metriva doctor
```

Confirm local-first posture, configuration status (`ok`), Python compatibility, and available optional frameworks.

## Step 3: Evaluate & Audit a Sample Model (Python SDK or CLI)

Create a tiny reproducible fixture script (`sample_workflow.py`) and run an end-to-end audit locally:

```python
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import metriva

workspace = Path("./sample_workspace")
workspace.mkdir(exist_ok=True)

rng = np.random.default_rng(42)
X = rng.normal(0.0, 1.0, size=(100, 2))
y = ((X[:, 0] + 0.5 * X[:, 1]) > 0.0).astype(int)
df = pd.DataFrame({"f1": X[:, 0], "f2": X[:, 1], "target": y})
df.to_csv(workspace / "eval.csv", index=False)

model = LogisticRegression(random_state=42).fit(X, y)
joblib.dump(model, workspace / "clf.joblib")

with metriva.MetrivaClient() as client:
    audit = client.audit_model(
        model,
        X,
        y=y,
        task_type="binary_classification",
        primary_metric="accuracy",
        feature_names=("f1", "f2"),
        include_robustness=True,
        include_explainability=True,
        include_advisor=True,
        include_health=True,
    )
    print("Health Score:", audit.health.overall_score if audit.health else None)
    audit.export(output_path=workspace / "sdk_report.html", format="html", overwrite=True)
```

Or audit from the CLI directly:

```bash
metriva model audit \
  --model ./sample_workspace/clf.joblib \
  --data ./sample_workspace/eval.csv \
  --target target \
  --trust-model \
  --output ./sample_workspace/audit.json \
  --overwrite \
  --format json
```

## Step 4: Generate & Export Reports

```bash
metriva report export \
  --input ./sample_workspace/audit.json \
  --output ./sample_workspace/dashboard.html \
  --report-format html \
  --overwrite
```

Supported export formats: `html` (standalone offline dashboard), `json`, `csv`, `human`, and `pdf` (requires optional `pip install "metriva-ai[reporting]"`).

## Step 5: Start the Web Platform

Build the frontend (one-time) and start the API server:

```bash
cd web/frontend && npm ci && npm run build && cd ../..
metriva web start --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` (or `http://127.0.0.1:5173` during `npm run dev`). Mode A (`local_first`) is active by default (`allow_server_execution=False`).

## Step 6: Start & Connect the Local Agent

In a second terminal, launch the localhost-only Local Agent scoped strictly to `./sample_workspace`:

```bash
metriva agent start --workspace ./sample_workspace --port 8765
```

Copy the displayed **Pairing Secret**, open **Settings -> Local Agent Status & Pairing** in the Web UI, enter `127.0.0.1`, port `8765`, and the pairing secret, then click **Pair Local Agent**.

## Step 7: Run an Actual Local Audit from the Browser

1. Go to **Models** -> Mode A Local-First -> enter `./sample_workspace/clf.joblib`, check `trust_model`, and click **Register Model**.
2. Go to **Datasets** -> enter `./sample_workspace/eval.csv` (`target_column=target`) and click **Register Dataset**.
3. Go to **New Audit** -> select the registered model and dataset, enable desired checks, and click **Start Audit**.
4. Inspect live Core Engine progress, Model Health breakdown, Improvement Recommendations, and export `HTML`, `JSON`, `CSV`, or `PDF` reports directly from **Audit Results**.
