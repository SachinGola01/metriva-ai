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
  available_columns?: string[];
  suggested_target_column?: string | null;
  suggested_target_reason?: string | null;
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
  dimension?: string;
  available: boolean;
  score: number | null;
  status?: string;
  configured_weight?: number;
  effective_weight?: number;
  weighted_contribution?: number | null;
  evidence?: string[];
  unavailable_reason?: string | null;
  explanation?: string;
}

export interface RecommendationItem {
  recommendation_id?: string;
  rule_id?: string;
  title: string;
  description?: string;
  priority: string;
  severity?: string;
  category?: string;
  why_recommended?: string;
  supporting_evidence?: string[];
  suggested_action?: string;
  expected_benefit?: string;
}

export interface AdvisorIssueItem {
  issue_id?: string;
  category?: string;
  title: string;
  severity: string;
  description?: string;
  evidence_strength?: string;
  observed_evidence?: Array<{ summary?: string }>;
  possible_explanations?: string[];
}

export interface ChartSeriesItem {
  name: string;
  values?: Array<number | null>;
  x?: Array<number | string>;
  y?: Array<number | null>;
  statuses?: string[];
  dashed?: boolean;
}

export interface ChartSpec {
  chart_id: string;
  chart_type: string;
  title: string;
  subtitle?: string | null;
  section_id: string;
  status: string;
  unavailable_reason?: string | null;
  x_label?: string | null;
  y_label?: string | null;
  labels?: string[];
  series?: ChartSeriesItem[];
  matrix?: number[][];
  matrix_labels?: string[];
  value?: number | null;
  min_value?: number | null;
  max_value?: number | null;
  thresholds?: Record<string, number>;
  legend?: string[];
  explanation?: string;
  metadata?: Record<string, unknown>;
  data?: Record<string, unknown>;
}

export interface InferenceDiagnostics {
  available: boolean;
  audit_mode?: "labelled" | "unlabelled";
  reason?: string;
  sample_count?: number;
  prediction_distribution?: {
    kind: "discrete" | "continuous";
    predicted_class_count?: number;
    majority_class?: unknown;
    minority_class?: unknown;
    counts?: Array<{ label: unknown; count: number; proportion: number }>;
    bins?: Array<{ range: string; count: number; proportion: number }>;
    summary?: Record<string, number>;
  };
  confidence_distribution?: {
    available: boolean;
    reason?: string;
    mean_confidence?: number;
    median_confidence?: number;
    min_confidence?: number;
    max_confidence?: number;
    low_confidence_share?: number;
    bins?: Array<{ range: string; count: number; proportion: number }>;
  };
  unavailable_supervised_metrics?: Record<string, string>;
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
    audit_timestamp?: string | null;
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
    key_highlights?: string[];
    key_risks?: string[];
  };
  health: {
    available?: boolean;
    overall_score?: number | null;
    status?: string;
    evaluated_dimension_count?: number;
    total_dimension_count?: number;
    score_coverage?: number;
    dimensions?: Record<string, HealthDimensionData>;
    missing_dimensions?: Record<string, string>;
    explanation?: string;
    methodology?: string;
    warnings?: string[];
  };
  performance: {
    available: boolean;
    audit_mode?: "labelled" | "unlabelled";
    target_column?: string | null;
    reason?: string;
    task_type?: string;
    sample_count?: number;
    metrics?: Record<string, number>;
    undefined_metrics?: Record<string, string>;
    unavailable_metrics?: Record<string, string>;
    inference_diagnostics?: InferenceDiagnostics | null;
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
    missing_values?: {
      overall_missing_pct?: number;
      total_missing_cells?: number;
      rows_with_missing_count?: number;
    };
    duplicates?: {
      duplicate_row_count?: number;
      duplicate_row_pct?: number;
    };
    outliers?: {
      total_outlier_count?: number;
      overall_outlier_pct?: number;
    };
    invalid_values?: {
      infinite_value_count?: number;
      invalid_numeric_count?: number;
    };
    feature_distributions?: Array<{
      name: string;
      inferred_dtype: string;
      missing_count: number;
      unique_count: number;
      numeric_stats?: Record<string, number | null> | null;
      top_categories?: Record<string, number> | null;
    }>;
    leakage?: { finding_count?: number; findings?: Array<Record<string, unknown>> };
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
    robustness_score?: number | null;
    overall_score?: number | null;
    prediction_stability_score?: number | null;
    mean_label_flip_rate?: number | null;
    scenarios?: Array<Record<string, unknown>>;
  };
  drift: {
    available: boolean;
    reason?: string;
    drift_severity_score?: number | null;
    drifted_feature_count?: number;
    tested_feature_count?: number;
    prediction_drift?: Record<string, unknown>;
    prediction_drifted?: boolean;
  };
  explainability: {
    available: boolean;
    reason?: string;
    primary_method?: string;
    primary_origin?: string;
    global_importances?: Array<{ feature: string; importance: number; method?: string }>;
    feature_importances?: Array<{ feature: string; importance: number }>;
  };
  advisor: {
    recommendations?: RecommendationItem[];
    issues?: AdvisorIssueItem[];
  };
  deployment: {
    available: boolean;
    reason?: string;
    readiness_status?: string;
    readiness_score?: number | null;
    diagnosis_rationale?: string;
    mean_latency_ms?: number | null;
    p95_latency_ms?: number | null;
    p99_latency_ms?: number | null;
    throughput_samples_per_sec?: number | null;
    batch_throughput_samples_per_sec?: number | null;
    memory_mb?: number | null;
    artifact_size_mb?: number | null;
    single_sample_latency?: { mean_ms?: number | null; p95_ms?: number | null; p99_ms?: number | null } | null;
    batch_latency?: { mean_ms?: number | null; p95_ms?: number | null; p99_ms?: number | null } | null;
    resources?: {
      process_rss_mb?: number | null;
      tracemalloc_peak_kb?: number | null;
      artifact_size_mb?: number | null;
      memory_measurement_method?: string;
    } | null;
    bottleneck_findings?: Array<{ title?: string; severity?: string; description?: string }>;
    dimension_scores?: Record<string, HealthDimensionData>;
  };
  universal?: Record<string, unknown>;
  limitations?: {
    missing_inputs?: Record<string, string>;
    warnings?: string[];
  };
  data_preparation?: {
    available: boolean;
    reason?: string;
    random_seed?: number;
    original_summary?: DatasetSnapshotSummary;
    prepared_summary?: DatasetSnapshotSummary;
    approved_step_ids?: string[];
    rejected_step_ids?: string[];
    compatibility_after?: ModelCompatibilityReport;
    operations?: AppliedPreparationOperation[];
    config?: Record<string, unknown>;
  };
  visualizations?: ChartSpec[];
}

export type PreparationMode = "manual" | "assisted" | "automatic";
export type TransformationSafety = "safe" | "approval_required" | "unsafe";
export type ProblemCategory = "data_quality" | "model_compatibility" | "model_limitation";
export type ModelCompatibilityStatus =
  | "compatible"
  | "requires_preprocessing"
  | "incompatible";

export interface CompatibilityIssue {
  issue_id: string;
  category: ProblemCategory;
  severity: string;
  title: string;
  explanation: string;
  recommended_action: string;
  repairable_by_data_prep: boolean;
  requires_user_approval: boolean;
  affected_columns: string[];
  evidence: Record<string, unknown>;
}

export interface ModelCompatibilityReport {
  status: ModelCompatibilityStatus;
  ready_for_audit: boolean;
  model_framework: string | null;
  model_class: string | null;
  is_pipeline: boolean;
  has_internal_preprocessing: boolean;
  has_internal_scaler: boolean;
  has_internal_encoder: boolean;
  has_internal_imputer: boolean;
  expected_feature_count: number | null;
  actual_feature_count: number | null;
  expected_feature_names: string[];
  actual_feature_names: string[];
  missing_required_features: string[];
  unexpected_extra_features: string[];
  order_mismatch: boolean;
  blocking_reasons: string[];
  data_quality_issues: CompatibilityIssue[];
  model_compatibility_issues: CompatibilityIssue[];
  model_limitations: CompatibilityIssue[];
  summary: string;
}

export interface DatasetSnapshotSummary {
  row_count: number;
  column_count: number;
  columns: string[];
  dtypes: Record<string, string>;
  missing_cell_count: number;
  missing_pct: number;
  duplicate_row_count: number;
  infinite_value_count: number;
  invalid_numeric_count: number;
  data_quality_score: number | null;
}

export interface PreparationStepSpec {
  step_id: string;
  operation: string;
  title: string;
  description: string;
  reason: string;
  safety: TransformationSafety;
  category: ProblemCategory;
  target_columns: string[];
  parameters: Record<string, unknown>;
  default_enabled_in_assisted: boolean;
  requires_approval: boolean;
  blocked_in_eval_split: boolean;
  side_effect_warning: string | null;
}

export interface AppliedPreparationOperation {
  step_id: string;
  operation: string;
  status: string;
  safety: TransformationSafety;
  affected_columns: string[];
  rows_affected: number;
  details: string;
  fit_on_split: string;
}

export interface PreparationPlan {
  mode: PreparationMode;
  domain: string;
  detected_target_column: string | null;
  detected_time_column: string | null;
  steps: PreparationStepSpec[];
  safe_step_ids: string[];
  approval_required_step_ids: string[];
  blocked_step_ids: string[];
  warnings: string[];
  leakage_guards: string[];
}

export interface PrepareInspectResponse {
  dataset_id: string;
  execution_mode: ExecutionMode;
  resolved_path: string;
  inspection: {
    domain: string;
    mode: PreparationMode;
    original_summary: DatasetSnapshotSummary;
    compatibility: ModelCompatibilityReport | null;
    plan: PreparationPlan;
    detected_issues: CompatibilityIssue[];
    data_quality: Record<string, unknown>;
  };
}

export interface PrepareApplyResponse {
  source_dataset_id: string;
  execution_mode: ExecutionMode;
  prepared_dataset: RegisteredDataset | null;
  prepared_path: string;
  prepared_filename: string;
  metadata_path: string;
  row_count: number;
  feature_count: number;
  feature_names: string[];
  outcome: {
    original_summary: DatasetSnapshotSummary;
    prepared_summary: DatasetSnapshotSummary;
    compatibility_before: ModelCompatibilityReport | null;
    compatibility_after: ModelCompatibilityReport | null;
    operations: AppliedPreparationOperation[];
    approved_step_ids: string[];
    rejected_step_ids: string[];
    pending_approval_steps: PreparationStepSpec[];
    blocked_operations: AppliedPreparationOperation[];
    random_seed: number;
    class_weight_recommendation: Record<string, number> | null;
    warnings: string[];
  };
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
