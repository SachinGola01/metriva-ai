import type {
  AgentStatus,
  ComparisonRecord,
  DashboardOverview,
  ExecutionMode,
  RegisteredDataset,
  RegisteredModel,
  SettingsPayload,
  WebAuditRecord,
} from "../types/api";

const API_BASE = "/api/v1";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(`${API_BASE}${url}`, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });
  if (!resp.ok) {
    let message = `HTTP ${resp.status}`;
    try {
      const body = await resp.json();
      message = body.message || body.detail || message;
    } catch {
      // keep status text
    }
    throw new Error(message);
  }
  return (await resp.json()) as T;
}

export const api = {
  getDashboard: () => requestJson<DashboardOverview>("/dashboard"),
  getSettings: () => requestJson<SettingsPayload>("/settings"),
  cleanupStorage: () => requestJson<{ removed_audits: number }>("/storage/cleanup", { method: "POST" }),
  getAgentStatus: () => requestJson<AgentStatus>("/agent/status"),
  pairAgent: (payload: {
    name?: string;
    host?: string;
    port?: number;
    pairing_secret: string;
  }) =>
    requestJson<AgentStatus>("/agent/register", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  listModels: () => requestJson<{ items: RegisteredModel[]; total: number }>("/models?limit=100"),
  registerModel: (payload: {
    name?: string;
    domain: string;
    local_path: string;
    execution_mode: ExecutionMode;
    trust_model: boolean;
  }) =>
    requestJson<RegisteredModel>("/models", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  uploadModel: async (file: File, domain: string, trustModel: boolean): Promise<RegisteredModel> => {
    const form = new FormData();
    form.append("file", file);
    form.append("domain", domain);
    form.append("trust_model", String(trustModel));
    const resp = await fetch(`${API_BASE}/models/upload`, { method: "POST", body: form });
    if (!resp.ok) {
      const body = await resp.json().catch(() => ({}));
      throw new Error(body.message || body.detail || `Upload failed (${resp.status})`);
    }
    return (await resp.json()) as RegisteredModel;
  },
  deleteModel: (modelId: string) =>
    requestJson<{ deleted: boolean }>(`/models/${modelId}`, { method: "DELETE" }),

  listDatasets: () => requestJson<{ items: RegisteredDataset[]; total: number }>("/datasets?limit=100"),
  registerDataset: (payload: {
    name?: string;
    domain: string;
    local_path: string;
    execution_mode: ExecutionMode;
    target_column?: string;
    timestamp_column?: string;
    text_column?: string;
  }) =>
    requestJson<RegisteredDataset>("/datasets", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  uploadDataset: async (
    file: File,
    domain: string,
    targetColumn?: string,
  ): Promise<RegisteredDataset> => {
    const form = new FormData();
    form.append("file", file);
    form.append("domain", domain);
    if (targetColumn) form.append("target_column", targetColumn);
    const resp = await fetch(`${API_BASE}/datasets/upload`, { method: "POST", body: form });
    if (!resp.ok) {
      const body = await resp.json().catch(() => ({}));
      throw new Error(body.message || body.detail || `Upload failed (${resp.status})`);
    }
    return (await resp.json()) as RegisteredDataset;
  },
  deleteDataset: (datasetId: string) =>
    requestJson<{ deleted: boolean }>(`/datasets/${datasetId}`, { method: "DELETE" }),

  startAudit: (payload: Record<string, unknown>) =>
    requestJson<WebAuditRecord>("/audits", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  listAudits: (params: {
    limit?: number;
    offset?: number;
    status?: string;
    domain?: string;
    search?: string;
  }) => {
    const qs = new URLSearchParams();
    if (params.limit != null) qs.set("limit", String(params.limit));
    if (params.offset != null) qs.set("offset", String(params.offset));
    if (params.status) qs.set("status", params.status);
    if (params.domain) qs.set("domain", params.domain);
    if (params.search) qs.set("search", params.search);
    return requestJson<{ items: WebAuditRecord[]; total: number }>(`/audits?${qs.toString()}`);
  },
  getAudit: (auditId: string) => requestJson<WebAuditRecord>(`/audits/${auditId}`),
  getAuditStatus: (auditId: string) =>
    requestJson<{
      audit_id: string;
      status: string;
      progress_pct: number;
      current_stage: string;
      error_message?: string | null;
    }>(`/audits/${auditId}/status`),
  cancelAudit: (auditId: string) =>
    requestJson<{ audit_id: string; status: string }>(`/audits/${auditId}/cancel`, {
      method: "POST",
    }),
  reportDownloadUrl: (auditId: string, format: "json" | "html" | "pdf" | "csv" | "human") =>
    `${API_BASE}/audits/${auditId}/report/${format}`,

  runComparison: (payload: {
    model_ids: string[];
    dataset_id: string;
    execution_mode: ExecutionMode;
    task_type?: string;
    target_column?: string;
    primary_metric?: string;
    trust_model?: boolean;
  }) =>
    requestJson<ComparisonRecord>("/comparisons", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  listComparisons: () =>
    requestJson<{ items: ComparisonRecord[]; total: number }>("/comparisons?limit=50"),
};
