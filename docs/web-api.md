# MetrivaAI Web API Reference (`/api/v1`)

All endpoints return structured JSON responses with consistent HTTP status codes and redacted error payloads (`MetrivaError.to_dict()`):
- `200 OK` / `201 Created` / `202 Accepted`
- `401` / `403`: Security, origin/host validation, server-mode disabled, path scope violation, or missing `trust_model=True` confirmation
- `404`: Resource not found
- `409`: Report requested before audit completion
- `422`: Validation error

## Endpoints

- **System & Settings:**
  - `GET /api/v1/health`
  - `GET /api/v1/version`
  - `GET /api/v1/dashboard`
  - `GET /api/v1/settings`
  - `POST /api/v1/storage/cleanup`
- **Model Registry:**
  - `GET /api/v1/models?limit=50&offset=0`
  - `POST /api/v1/models`
  - `POST /api/v1/models/upload` *(opt-in Server Execution mode only)*
  - `GET /api/v1/models/{model_id}`
  - `DELETE /api/v1/models/{model_id}`
- **Dataset Registry:**
  - `GET /api/v1/datasets?limit=50&offset=0`
  - `POST /api/v1/datasets`
  - `POST /api/v1/datasets/upload` *(opt-in Server Execution mode only)*
  - `GET /api/v1/datasets/{dataset_id}`
  - `DELETE /api/v1/datasets/{dataset_id}`
- **Audits & Reports:**
  - `POST /api/v1/audits` (`202 Accepted`)
  - `GET /api/v1/audits?limit=20&offset=0&status=&domain=&model_id=&search=`
  - `GET /api/v1/audits/{audit_id}`
  - `GET /api/v1/audits/{audit_id}/status`
  - `POST /api/v1/audits/{audit_id}/cancel`
  - `GET /api/v1/audits/{audit_id}/report`
  - `GET /api/v1/audits/{audit_id}/report/{format}` (`json`, `html`, `pdf`, `csv`, `human`)
- **Comparisons:**
  - `POST /api/v1/comparisons`
  - `GET /api/v1/comparisons`
  - `GET /api/v1/comparisons/{comparison_id}`
- **Local Agent Coordination:**
  - `GET /api/v1/agent/status`
  - `POST /api/v1/agent/register`
  - `POST /api/v1/agent/heartbeat`
