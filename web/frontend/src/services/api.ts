import type {
  AgentStatus,
  AgentUploadDatasetResponse,
  AgentUploadModelResponse,
  AgentUploadSession,
  ComparisonRecord,
  DashboardOverview,
  ExecutionMode,
  PrepareApplyResponse,
  PrepareInspectResponse,
  RegisteredDataset,
  RegisteredModel,
  SettingsPayload,
  WebAuditRecord,
} from "../types/api";

const API_BASE = "/api/v1";

export const MODEL_EXTENSIONS = [
  ".joblib",
  ".pkl",
  ".pickle",
  ".h5",
  ".keras",
  ".onnx",
  ".pt",
  ".pth",
  ".json",
  ".ubj",
  ".txt",
] as const;

export const EXECUTABLE_MODEL_EXTENSIONS = new Set([
  ".joblib",
  ".pkl",
  ".pickle",
  ".pt",
  ".pth",
  ".h5",
  ".keras",
]);

export const DATASET_EXTENSIONS = [".csv", ".json", ".parquet", ".npz", ".npy"] as const;

const LOOPBACK_AGENT_HOSTS = new Set(["127.0.0.1", "localhost", "::1", "[::1]"]);

export function resolveLocalAgentUrl(baseUrl: string, endpointPath: string): string {
  let parsed: URL;
  try {
    parsed = new URL(baseUrl);
  } catch {
    throw new Error("Invalid Local Agent URL returned by session.");
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error(`Unsupported Local Agent protocol '${parsed.protocol}'.`);
  }
  if (!LOOPBACK_AGENT_HOSTS.has(parsed.hostname.toLowerCase())) {
    throw new Error(
      `Refusing direct Local Agent upload to non-loopback host '${parsed.hostname}'.`,
    );
  }
  const cleanPath = endpointPath.startsWith("/") ? endpointPath : `/${endpointPath}`;
  return `${parsed.origin}${cleanPath}`;
}

export function isExecutableModelExtension(filename: string): boolean {
  const lower = filename.toLowerCase();
  const idx = lower.lastIndexOf(".");
  return idx >= 0 && EXECUTABLE_MODEL_EXTENSIONS.has(lower.slice(idx));
}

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

function uploadDirectToAgent<T>(
  url: string,
  token: string,
  form: FormData,
  onProgress?: (pct: number) => void,
): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url, true);
    xhr.setRequestHeader("Authorization", `Bearer ${token}`);
    xhr.upload.onprogress = (ev) => {
      if (onProgress && ev.lengthComputable && ev.total > 0) {
        onProgress(Math.round((ev.loaded / ev.total) * 100));
      }
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText) as T);
        } catch {
          reject(new Error("Invalid JSON response from Local Agent."));
        }
        return;
      }
      let message = `Local Agent upload failed (${xhr.status})`;
      try {
        const parsed = JSON.parse(xhr.responseText);
        message = parsed.message || parsed.detail || message;
      } catch {
        // ignore non-json error body
      }
      reject(new Error(message));
    };
    xhr.onerror = () => {
      reject(
        new Error(
          "Could not reach Local Agent on localhost. Make sure `metriva agent start` is running and paired in Settings.",
        ),
      );
    };
    xhr.send(form);
  });
}

export const api = {
  getDashboard: () => requestJson<DashboardOverview>("/dashboard"),
  getSettings: () => requestJson<SettingsPayload>("/settings"),
  cleanupStorage: () => requestJson<{ removed_audits: number }>("/storage/cleanup", { method: "POST" }),
  getAgentStatus: () => requestJson<AgentStatus>("/agent/status"),
  getAgentSession: () => requestJson<AgentUploadSession>("/agent/session"),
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
    framework?: string;
    artifact_format?: string;
    local_path: string;
    execution_mode: ExecutionMode;
    trust_model: boolean;
    metadata?: Record<string, unknown>;
  }) =>
    requestJson<RegisteredModel>("/models", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  uploadModelToAgent: async (
    file: File,
    options: { overwrite?: boolean; onProgress?: (pct: number) => void } = {},
  ): Promise<AgentUploadModelResponse> => {
    const session = await api.getAgentSession();
    const form = new FormData();
    form.append("file", file);
    form.append("overwrite", String(Boolean(options.overwrite)));
    return uploadDirectToAgent<AgentUploadModelResponse>(
      resolveLocalAgentUrl(session.base_url, "/upload/model"),
      session.access_token,
      form,
      options.onProgress,
    );
  },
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
    metadata?: Record<string, unknown>;
  }) =>
    requestJson<RegisteredDataset>("/datasets", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  uploadDatasetToAgent: async (
    file: File,
    options: {
      domain: string;
      targetColumn?: string;
      timestampColumn?: string;
      textColumn?: string;
      overwrite?: boolean;
      onProgress?: (pct: number) => void;
    },
  ): Promise<AgentUploadDatasetResponse> => {
    const session = await api.getAgentSession();
    const form = new FormData();
    form.append("file", file);
    form.append("domain", options.domain);
    if (options.targetColumn) form.append("target_column", options.targetColumn);
    if (options.timestampColumn) form.append("timestamp_column", options.timestampColumn);
    if (options.textColumn) form.append("text_column", options.textColumn);
    form.append("overwrite", String(Boolean(options.overwrite)));
    return uploadDirectToAgent<AgentUploadDatasetResponse>(
      resolveLocalAgentUrl(session.base_url, "/upload/dataset"),
      session.access_token,
      form,
      options.onProgress,
    );
  },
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

  inspectDatasetPreparation: (
    datasetId: string,
    payload: {
      model_id?: string | null;
      trust_model?: boolean;
      domain?: string;
      target_column?: string;
      time_column?: string;
      mode?: string;
      preparation_config?: Record<string, unknown>;
    },
  ) =>
    requestJson<PrepareInspectResponse>(`/datasets/${datasetId}/prepare/inspect`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  applyDatasetPreparation: (
    datasetId: string,
    payload: {
      model_id?: string | null;
      trust_model?: boolean;
      domain?: string;
      target_column?: string;
      time_column?: string;
      mode?: string;
      approved_step_ids?: string[];
      rejected_step_ids?: string[];
      preparation_config?: Record<string, unknown>;
      export_format?: string;
      register_prepared?: boolean;
      prepared_name?: string;
    },
  ) =>
    requestJson<PrepareApplyResponse>(`/datasets/${datasetId}/prepare/apply`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  preparedDatasetDownloadUrl: (filename: string) =>
    `${API_BASE}/datasets/prepared/${encodeURIComponent(filename)}/download`,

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
