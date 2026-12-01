export type ExecutionMode = "local_first" | "server";

export type JobLifecycleStatus =
  | "queued"
  | "running"
  | "completed"
  | "completed_with_warnings"
  | "failed"
  | "cancelled";

export interface RegisteredModel {
  model_id: string;
  name: string;
  framework: string;
  domain: string;
  artifact_format: string;
  local_path: string | null;
  execution_mode: ExecutionMode;
  size_bytes: number;
  sha256_prefix: string | null;
  requires_trust_opt_in: boolean;
  trust_approved: boolean;
  inspection_status: string;
  metadata?: Record<string, unknown>;
  created_at: string;
}

export interface RegisteredDataset {
  dataset_id: string;
  name: string;
  domain: string;
  dataset_format: string;
  local_path: string | null;
  execution_mode: ExecutionMode;
  size_bytes: number;
  row_count: number | null;
  feature_count: number | null;
  feature_names: string[];
  target_column: string | null;
  timestamp_column: string | null;
  text_column: string | null;
  validation_status: string;
  metadata?: Record<string, unknown>;
  created_at: string;
}

export interface AgentUploadSession {
  agent_id: string;
  base_url: string;
  access_token: string;
  max_model_size_mb: number;
  max_dataset_size_mb: number;
  approved_roots: string[];
  execution_mode: ExecutionMode;
}

export interface AgentUploadModelResponse {
  resolved_path: string;
  filename: string;
  sanitized_filename: string;
  size_bytes: number;
  detected_format: string;
  inferred_framework: string;
  candidate_frameworks: string[];
  missing_dependencies: string[];
  requires_trust_opt_in: boolean;
  sha256_prefix: string | null;
  warnings: string[];
  overwritten: boolean;
}

export interface AgentUploadDatasetResponse {
  resolved_path: string;
  filename: string;
  sanitized_filename: string;
  domain: string;
  dataset_format: string;
  size_bytes: number;
  row_count: number | null;
  feature_count: number | null;
  feature_names: string[];
  timestamp_column: string | null;
  preview_rows: Array<Record<string, unknown>>;
  warnings: string[];
  overwritten: boolean;
}

export interface WebAuditRecord {
  audit_id: string;
  model_id: string | null;
  model_name: string;
  dataset_id: string | null;
  dataset_name: string | null;
  execution_mode: ExecutionMode;
  status: JobLifecycleStatus;
  progress_pct: number;
  current_stage: string;
  domain: string;
  task_type: string | null;
  health_score: number | null;
  summary: Record<string, unknown>;
  report_payload: StructuredAuditReport | null;
  error_message: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface HealthDimensionData {
  available: boolean;
  score: number | null;
  status?: string;
  configured_weight?: number;
  effective_weight?: number;
  unavailable_reason?: string | null;
  explanation?: string;
}

export interface RecommendationItem {
  rule_id?: string;
  title: string;
  priority: string;
  category?: string;
  suggested_action?: string;
  expected_benefit?: string;
}

export interface ChartSpec {
  chart_id: string;
  chart_type: string;
  title: string;
  section_id: string;
  status: string;
  unavailable_reason?: string | null;
  data?: Record<string, unknown>;
}

export interface StructuredAuditReport {
  metadata?: {
    title?: string;
    generated_at?: string;
    schema_version?: string;
  };
  executive_summary: {
    model_name: string;
    audit_id: string;
    task_type: string;
    domain?: string;
    framework: string;
    overall_health_score: number | null;
    health_status: string;
    score_coverage: number;
    evaluated_dimension_count: number;
    total_dimension_count: number;
    critical_findings_count: number;
    high_findings_count: number;
    total_findings_count: number;
    recommendation_count: number;
    deployment_readiness: string;
    plain_language_summary: string;
  };
  health: {
    dimensions?: Record<string, HealthDimensionData>;
  };
  performance: {
    available: boolean;
    reason?: string;
    task_type?: string;
    sample_count?: number;
    metrics?: Record<string, number>;
    confusion_matrix?: {
      labels: Array<string | number>;
      matrix: number[][];
    } | null;
  };
  data_quality: {
    available: boolean;
    reason?: string;
    overall_score?: number | null;
    row_count?: number;
    column_count?: number;
    leakage_findings?: Array<Record<string, unknown>>;
  };
  generalization: {
    available: boolean;
    reason?: string;
    diagnosis?: string;
    training_score?: number | null;
    validation_score?: number | null;
    generalization_gap?: number | null;
  };
  robustness: {
    available: boolean;
    reason?: string;
    overall_score?: number | null;
    prediction_stability_score?: number | null;
    scenarios?: Array<Record<string, unknown>>;
  };
  drift: {
    available: boolean;
    reason?: string;
    drifted_feature_count?: number;
    tested_feature_count?: number;
    prediction_drifted?: boolean;
  };
  explainability: {
    available: boolean;
    reason?: string;
    primary_method?: string;
    feature_importances?: Array<{ feature: string; importance: number }>;
  };
  advisor: {
    recommendations?: RecommendationItem[];
    issues?: Array<{ title: string; severity: string; description?: string }>;
  };
  deployment: {
    available: boolean;
    reason?: string;
    readiness_status?: string;
    readiness_score?: number | null;
    mean_latency_ms?: number | null;
    p95_latency_ms?: number | null;
    throughput_samples_per_sec?: number | null;
  };
  universal?: Record<string, unknown>;
  visualizations?: ChartSpec[];
}

export interface AgentStatus {
  connected: boolean;
  agent_id: string | null;
  name: string | null;
  base_url: string | null;
  status: string;
  approved_roots: string[];
  agent_version: string | null;
  platform: string | null;
  last_heartbeat_at: string | null;
  execution_mode_default: ExecutionMode;
  server_execution_enabled: boolean;
}

export interface ComparisonRecord {
  comparison_id: string;
  model_ids: string[];
  dataset_id: string | null;
  execution_mode: ExecutionMode;
  status: JobLifecycleStatus;
  winner_name: string | null;
  summary: Record<string, unknown>;
  payload: {
    ranking?: Array<Record<string, unknown>>;
    recommendation?: Record<string, unknown>;
    metric_table?: Array<Record<string, unknown>>;
    benchmark_rows?: Array<Record<string, unknown>>;
    tradeoffs?: string[];
  } | null;
  created_at: string;
}

export interface DashboardOverview {
  total_audits: number;
  successful_audits: number;
  failed_audits: number;
  active_audits: number;
  average_health_score: number | null;
  total_models: number;
  total_datasets: number;
  recent_audits: WebAuditRecord[];
  recent_comparisons: ComparisonRecord[];
  recent_recommendations: Array<RecommendationItem & { audit_id?: string; model_name?: string }>;
  agent_status: AgentStatus;
}

export interface SettingsPayload {
  default_execution_mode: ExecutionMode;
  allow_server_execution: boolean;
  max_upload_size_mb: number;
  storage_backend: string;
  db_path: string;
  retention_max_age_days: number;
  retention_max_audits: number;
  telemetry_enabled: boolean;
  version: string;
  agent: AgentStatus;
}
