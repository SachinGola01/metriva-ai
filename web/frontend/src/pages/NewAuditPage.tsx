import React, { useEffect, useState } from "react";
import { PlayCircle, ShieldCheck, Sparkles } from "lucide-react";
import { InfoTooltip } from "../components/InfoTooltip";
import { StatusBadge } from "../components/StatusBadge";
import { api } from "../services/api";
import type {
  AgentStatus,
  ExecutionMode,
  ModelCompatibilityReport,
  RegisteredDataset,
  RegisteredModel,
  WebAuditRecord,
} from "../types/api";

interface Props {
  models: RegisteredModel[];
  datasets: RegisteredDataset[];
  initialDatasetId?: string | null;
  agentStatus: AgentStatus | null;
  serverEnabled: boolean;
  onAuditStarted: (audit: WebAuditRecord) => void;
  onNavigate: (tab: string) => void;
  demoMode: boolean;
}

export const NewAuditPage: React.FC<Props> = ({
  models,
  datasets,
  initialDatasetId,
  agentStatus,
  serverEnabled,
  onAuditStarted,
  onNavigate,
  demoMode,
}) => {
  const [modelId, setModelId] = useState(models[0]?.model_id ?? "");
  const [datasetId, setDatasetId] = useState(initialDatasetId ?? datasets[0]?.dataset_id ?? "");
  const [autoPrepare, setAutoPrepare] = useState(false);
  const [compatPreview, setCompatPreview] = useState<ModelCompatibilityReport | null>(null);
  const [checkingCompat, setCheckingCompat] = useState(false);
  const [driftDatasetId, setDriftDatasetId] = useState("");
  const [executionMode, setExecutionMode] = useState<ExecutionMode>("local_first");
  const [domain, setDomain] = useState("tabular");
  const [taskType, setTaskType] = useState("");
  const [targetColumn, setTargetColumn] = useState("");
  const [auditMode, setAuditMode] = useState<"auto" | "labelled" | "unlabelled">("auto");
  const [primaryMetric, setPrimaryMetric] = useState("");
  const [trustModel, setTrustModel] = useState(false);

  const [includeDataQuality, setIncludeDataQuality] = useState(true);
  const [includeEvaluation, setIncludeEvaluation] = useState(true);
  const [includeRobustness, setIncludeRobustness] = useState(true);
  const [includePerturbation, setIncludePerturbation] = useState(true);
  const [includeDrift, setIncludeDrift] = useState(true);
  const [includeExplainability, setIncludeExplainability] = useState(true);
  const [includeAdversarial, setIncludeAdversarial] = useState(false);
  const [includeDeployment, setIncludeDeployment] = useState(true);
  const [includeAdvisor, setIncludeAdvisor] = useState(true);
  const [includeHealth, setIncludeHealth] = useState(true);
  const [epsilon, setEpsilon] = useState(0.05);

  const [activeJob, setActiveJob] = useState<WebAuditRecord | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    if (!modelId && models.length > 0) setModelId(models[0].model_id);
  }, [modelId, models]);

  useEffect(() => {
    if (initialDatasetId) {
      setDatasetId(initialDatasetId);
    } else if (!datasetId && datasets.length > 0) {
      setDatasetId(datasets[0].dataset_id);
    }
  }, [initialDatasetId, datasetId, datasets]);

  const selectedModel = models.find((m) => m.model_id === modelId);
  const selectedDataset = datasets.find((d) => d.dataset_id === datasetId);

  const availableColumns: string[] = Array.isArray(selectedDataset?.metadata?.available_columns)
    ? (selectedDataset?.metadata?.available_columns as string[])
    : Array.from(
        new Set([
          ...(selectedDataset?.feature_names ?? []),
          ...(selectedDataset?.target_column ? [selectedDataset.target_column] : []),
        ]),
      );
  const suggestedTargetCol =
    typeof selectedDataset?.metadata?.suggested_target_column === "string"
      ? selectedDataset.metadata.suggested_target_column
      : null;
  const suggestedTargetReason =
    typeof selectedDataset?.metadata?.suggested_target_reason === "string"
      ? selectedDataset.metadata.suggested_target_reason
      : null;

  const effectiveTarget =
    auditMode === "unlabelled"
      ? ""
      : targetColumn.trim() || selectedDataset?.target_column || "";
  const resolvedPreviewMode: "labelled" | "unlabelled" =
    auditMode === "unlabelled"
      ? "unlabelled"
      : auditMode === "labelled" || Boolean(effectiveTarget)
        ? "labelled"
        : "unlabelled";

  useEffect(() => {
    setTargetColumn(selectedDataset?.target_column ?? "");
  }, [datasetId, selectedDataset?.target_column]);

  const handleCheckCompatibility = async () => {
    if (!datasetId || demoMode) return;
    setCheckingCompat(true);
    setError(null);
    try {
      const res = await api.inspectDatasetPreparation(datasetId, {
        model_id: modelId || null,
        trust_model: trustModel,
        domain,
        target_column: effectiveTarget || undefined,
      });
      setCompatPreview(res.inspection.compatibility);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setCheckingCompat(false);
    }
  };

  const handleStart = async (e: React.FormEvent) => {
    e.preventDefault();
    if (demoMode) return;
    if (auditMode === "labelled" && !effectiveTarget) {
      setError("Labelled Evaluation requires selecting or entering a target column, or switch to Auto / Unlabelled mode.");
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      const rec = await api.startAudit({
        model_id: modelId || selectedModel?.model_id,
        dataset_id: datasetId || selectedDataset?.dataset_id,
        current_dataset_id: driftDatasetId || undefined,
        execution_mode: executionMode,
        domain,
        task_type: taskType || undefined,
        audit_mode: auditMode,
        target_column: auditMode === "unlabelled" ? undefined : effectiveTarget || undefined,
        primary_metric: primaryMetric || undefined,
        trust_model: trustModel,
        include_data_quality: includeDataQuality,
        include_evaluation: includeEvaluation,
        include_robustness: includeRobustness,
        include_perturbation: includePerturbation,
        include_drift: includeDrift,
        include_explainability: includeExplainability,
        include_adversarial: includeAdversarial,
        include_deployment: includeDeployment,
        include_advisor: includeAdvisor,
        include_health: includeHealth,
        auto_prepare: autoPrepare,
        adversarial_epsilon: epsilon,
      });
      setActiveJob(rec);
      onAuditStarted(rec);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  const modules: Array<{
    key: string;
    label: string;
    desc: string;
    checked: boolean;
    onChange: (v: boolean) => void;
  }> = [
    {
      key: "data_quality",
      label: "Data Quality",
      desc: "Detects missing values, duplicates, outliers, class imbalance, and data leakage.",
      checked: includeDataQuality,
      onChange: setIncludeDataQuality,
    },
    {
      key: "evaluation",
      label: "Evaluation",
      desc: "Computes accuracy, F1, ROC-AUC, RMSE, R², confusion matrix, and calibration.",
      checked: includeEvaluation,
      onChange: setIncludeEvaluation,
    },
    {
      key: "robustness",
      label: "Robustness",
      desc: "Stress-tests performance retention under noise, missing features, and shifts.",
      checked: includeRobustness,
      onChange: setIncludeRobustness,
    },
    {
      key: "perturbation",
      label: "Perturbation",
      desc: "Measures prediction flip rates and sensitivity to small feature changes.",
      checked: includePerturbation,
      onChange: setIncludePerturbation,
    },
    {
      key: "drift",
      label: "Drift",
      desc: "Checks covariate & prediction shifts (PSI/KS) when Current Drift Dataset is supplied.",
      checked: includeDrift,
      onChange: setIncludeDrift,
    },
    {
      key: "explainability",
      label: "Explainability",
      desc: "Ranks influential features with permutation importance & local baseline occlusion.",
      checked: includeExplainability,
      onChange: setIncludeExplainability,
    },
    {
      key: "adversarial",
      label: "Adversarial Testing",
      desc: "Runs bounded empirical robustness perturbations within your epsilon budget.",
      checked: includeAdversarial,
      onChange: setIncludeAdversarial,
    },
    {
      key: "deployment",
      label: "Deployment",
      desc: "Benchmarks cold-start, p95 latency, batch throughput, memory, and readiness.",
      checked: includeDeployment,
      onChange: setIncludeDeployment,
    },
    {
      key: "advisor",
      label: "AI Advisor",
      desc: "Synthesizes root-cause findings and prioritized concrete improvement actions.",
      checked: includeAdvisor,
      onChange: setIncludeAdvisor,
    },
    {
      key: "health",
      label: "Health Score",
      desc: "Computes weighted 0–100 Model Health Score with honest coverage reporting.",
      checked: includeHealth,
      onChange: setIncludeHealth,
    },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div>
          <div className="flex items-center text-xs font-semibold uppercase text-slate-500">
            Active Execution Mode
            <InfoTooltip text="Local-First runs inside your paired Local Agent on your computer; raw model weights and dataset rows stay private." />
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-2 text-sm">
            <StatusBadge value={executionMode} />
            <span className="text-slate-600 dark:text-slate-300">
              {executionMode === "local_first"
                ? "Model weights and datasets remain on your local machine; executed via Local Agent."
                : "Server execution mode selected; only server-uploaded artifacts are processed."}
            </span>
          </div>
        </div>
        <div className="flex items-center gap-2 text-xs text-slate-500">
          <span>Local Agent:</span>
          <StatusBadge value={agentStatus?.status ?? "disconnected"} />
        </div>
      </div>

      {(models.length === 0 || datasets.length === 0) && !demoMode && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-sky-200 bg-sky-50/70 p-4 text-xs text-sky-900 dark:border-sky-900 dark:bg-sky-950/30 dark:text-sky-200">
          <span>
            To run an audit, make sure you have registered at least one <strong>Model</strong> and one <strong>Dataset</strong>.
          </span>
          <div className="flex gap-2">
            {models.length === 0 && (
              <button
                type="button"
                onClick={() => onNavigate("models")}
                className="rounded-lg bg-sky-600 px-3 py-1.5 font-medium text-white hover:bg-sky-700"
              >
                Add Model
              </button>
            )}
            {datasets.length === 0 && (
              <button
                type="button"
                onClick={() => onNavigate("datasets")}
                className="rounded-lg bg-sky-600 px-3 py-1.5 font-medium text-white hover:bg-sky-700"
              >
                Add Dataset
              </button>
            )}
          </div>
        </div>
      )}

      <form
        onSubmit={handleStart}
        className="space-y-6 rounded-2xl border border-slate-200 bg-white p-4 sm:p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900"
      >
        <div>
          <h2 className="text-lg font-semibold">Configure &amp; Launch Audit</h2>
          <p className="mt-1 text-xs text-slate-500">
            Follow Steps 1–8 to select your model and dataset (target column is optional), review audit mode, and run MetrivaAI&apos;s Core Engine.
          </p>
        </div>

        {error && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs text-rose-700 dark:border-rose-900 dark:bg-rose-950/50 dark:text-rose-300">
            {error}
          </div>
        )}

        {/* Steps 1 & 2 */}
        <div className="grid grid-cols-1 gap-4 rounded-xl border border-slate-200/80 bg-slate-50/50 p-4 sm:grid-cols-2 xl:grid-cols-3 dark:border-slate-800 dark:bg-slate-800/30">
          <div>
            <label className="block text-xs font-semibold text-slate-700 dark:text-slate-200">
              1. Select Registered Model
            </label>
            <select
              required
              value={modelId}
              onChange={(e) => setModelId(e.target.value)}
              className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="">Select registered model...</option>
              {models.map((m) => (
                <option key={m.model_id} value={m.model_id}>
                  {m.name} ({m.framework} · {m.artifact_format} · {m.execution_mode})
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700 dark:text-slate-200">
              2. Select Evaluation Dataset
            </label>
            <select
              required
              value={datasetId}
              onChange={(e) => setDatasetId(e.target.value)}
              className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="">Select registered dataset...</option>
              {datasets.map((d) => (
                <option key={d.dataset_id} value={d.dataset_id}>
                  {d.name} ({d.domain} · {d.row_count ?? "?"} rows)
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="flex items-center text-xs font-medium text-slate-600 dark:text-slate-300">
              Current Drift Dataset (optional)
              <InfoTooltip text="Optional second split representing recent production data for covariate/prediction drift checks." />
            </label>
            <select
              value={driftDatasetId}
              onChange={(e) => setDriftDatasetId(e.target.value)}
              className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="">None (skip drift split)</option>
              {datasets.map((d) => (
                <option key={d.dataset_id} value={d.dataset_id}>
                  {d.name}
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Steps 3 & 4 */}
        <div className="space-y-4 rounded-xl border border-slate-200/80 bg-slate-50/50 p-4 dark:border-slate-800 dark:bg-slate-800/30">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <div>
              <label className="block text-xs font-semibold text-slate-700 dark:text-slate-200">
                3. Audit Domain
              </label>
              <select
                value={domain}
                onChange={(e) => setDomain(e.target.value)}
                className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
              >
                <option value="tabular">Tabular ML</option>
                <option value="vision">Computer Vision</option>
                <option value="nlp">NLP</option>
                <option value="time_series">Time Series</option>
              </select>
            </div>
            <div>
              <label className="flex items-center text-xs font-semibold text-slate-700 dark:text-slate-200">
                4. Target Column (Optional)
                <InfoTooltip text="Select a target column only when your dataset has ground-truth labels. Leave unset for Mode B Unlabelled Auditing." />
              </label>
              {availableColumns.length > 0 ? (
                <select
                  aria-label="Target Column (Optional)"
                  value={auditMode === "unlabelled" ? "" : targetColumn}
                  disabled={auditMode === "unlabelled"}
                  onChange={(e) => setTargetColumn(e.target.value)}
                  className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm disabled:opacity-50 dark:border-slate-700 dark:bg-slate-800"
                >
                  <option value="">None — Unlabelled Dataset (Mode B)</option>
                  {availableColumns.map((col) => (
                    <option key={col} value={col}>
                      {col}
                      {col === suggestedTargetCol ? " (suggested)" : ""}
                    </option>
                  ))}
                </select>
              ) : (
                <input
                  type="text"
                  aria-label="Target Column (Optional)"
                  value={auditMode === "unlabelled" ? "" : targetColumn}
                  disabled={auditMode === "unlabelled"}
                  onChange={(e) => setTargetColumn(e.target.value)}
                  placeholder="Optional (leave blank for unlabelled)"
                  className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm disabled:opacity-50 dark:border-slate-700 dark:bg-slate-800"
                />
              )}
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
                Task Type (optional)
              </label>
              <input
                type="text"
                value={taskType}
                onChange={(e) => setTaskType(e.target.value)}
                placeholder="binary_classification, regression..."
                className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
                Primary Metric Override
              </label>
              <input
                type="text"
                value={primaryMetric}
                onChange={(e) => setPrimaryMetric(e.target.value)}
                placeholder="accuracy, f1, rmse..."
                className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
              />
            </div>
          </div>

          {suggestedTargetCol && targetColumn !== suggestedTargetCol && auditMode !== "unlabelled" && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-cyan-200 bg-cyan-50/70 px-3 py-2 text-xs text-cyan-950 dark:border-cyan-900 dark:bg-cyan-950/30 dark:text-cyan-200">
              <span>
                Suggested optional target detected: <code>{suggestedTargetCol}</code>
                {suggestedTargetReason ? ` — ${suggestedTargetReason}` : ""}
              </span>
              <button
                type="button"
                onClick={() => setTargetColumn(suggestedTargetCol)}
                className="rounded-md bg-cyan-600 px-2.5 py-1 font-medium text-white hover:bg-cyan-700"
              >
                Use &quot;{suggestedTargetCol}&quot;
              </button>
            </div>
          )}

          <div className="space-y-2 border-t border-slate-200/80 pt-3 dark:border-slate-700/60">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold text-slate-700 dark:text-slate-200">
                Audit Execution Mode (Labelled vs Unlabelled)
              </span>
              <div className="inline-flex rounded-lg border border-slate-200 bg-white p-0.5 text-xs dark:border-slate-700 dark:bg-slate-900">
                {(
                  [
                    { id: "auto", label: "Auto Detect" },
                    { id: "labelled", label: "Labelled Evaluation" },
                    { id: "unlabelled", label: "Unlabelled Audit" },
                  ] as const
                ).map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => setAuditMode(opt.id)}
                    className={`rounded-md px-2.5 py-1 font-medium transition ${
                      auditMode === opt.id
                        ? "bg-blue-600 text-white"
                        : "text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800"
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>
            <p className="text-[11px] leading-relaxed text-slate-600 dark:text-slate-300">
              {resolvedPreviewMode === "labelled" ? (
                <>
                  <strong>Mode A — Labelled Evaluation (target: <code>{effectiveTarget}</code>):</strong>{" "}
                  Computes accuracy, precision, recall, F1, ROC-AUC, confusion matrix, data quality, robustness, explainability, and deployment readiness.
                </>
              ) : (
                <>
                  <strong>Mode B — Unlabelled Model Audit (no target required):</strong>{" "}
                  Runs cleanly without ground-truth labels to analyze prediction distribution, confidence distribution, data quality, perturbation stability, feature importance, drift, latency, and deployment readiness. Label-dependent supervised metrics (accuracy, precision, recall, F1) will be clearly marked unavailable.
                </>
              )}
            </p>
          </div>
        </div>

        {/* Step 5: Audit Modules */}
        <div className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold">5. Choose Audit Modules</h3>
            {includeAdversarial && (
              <label className="flex items-center gap-2 text-xs text-slate-600 dark:text-slate-300">
                <span>Adversarial Epsilon Budget:</span>
                <input
                  type="number"
                  step="0.01"
                  min="0.01"
                  max="1"
                  value={epsilon}
                  onChange={(e) => setEpsilon(Number(e.target.value))}
                  className="w-20 rounded-md border border-slate-300 bg-white px-2 py-1 text-xs dark:border-slate-700 dark:bg-slate-800"
                />
              </label>
            )}
          </div>
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5">
            {modules.map((mod) => (
              <label
                key={mod.key}
                className={`flex cursor-pointer flex-col justify-between rounded-xl border p-3 transition ${
                  mod.checked
                    ? "border-sky-300 bg-sky-50/50 dark:border-sky-800 dark:bg-sky-950/20"
                    : "border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900"
                }`}
              >
                <div className="flex items-center gap-2 text-xs font-semibold text-slate-800 dark:text-slate-100">
                  <input
                    type="checkbox"
                    checked={mod.checked}
                    onChange={(e) => mod.onChange(e.target.checked)}
                  />
                  <span>{mod.label}</span>
                </div>
                <p className="mt-1.5 text-[11px] leading-snug text-slate-500">{mod.desc}</p>
              </label>
            ))}
          </div>
        </div>

        {/* Step 6: Review Execution Mode */}
        <div className="space-y-3 rounded-xl border border-slate-200 bg-slate-50/60 p-4 dark:border-slate-800 dark:bg-slate-800/30">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2 text-sm font-semibold">
              <ShieldCheck className="h-4 w-4 text-emerald-600" />
              6. Review Execution Mode &amp; Trust Policy
            </div>
            <select
              aria-label="Audit Execution Mode"
              value={executionMode}
              onChange={(e) => setExecutionMode(e.target.value as ExecutionMode)}
              className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="local_first">Local-First (Agent)</option>
              <option value="server" disabled={!serverEnabled}>
                Server Execution {serverEnabled ? "" : "(Disabled)"}
              </option>
            </select>
          </div>
          <label className="flex items-center gap-2 text-xs text-amber-700 dark:text-amber-300">
            <input
              type="checkbox"
              checked={trustModel}
              onChange={(e) => setTrustModel(e.target.checked)}
            />
            I verify and trust pickle/joblib/torch/keras artifact execution for this model
          </label>
          <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
            <label className="flex items-center gap-2 text-xs text-slate-700 dark:text-slate-200">
              <input
                type="checkbox"
                checked={autoPrepare}
                onChange={(e) => setAutoPrepare(e.target.checked)}
              />
              Run safe pre-audit Data Preparation (preserves original file; blocks incompatible schemas)
            </label>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={!datasetId || checkingCompat || demoMode}
                onClick={handleCheckCompatibility}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium hover:bg-slate-100 disabled:opacity-50 dark:border-slate-700 dark:bg-slate-900"
              >
                <Sparkles className="h-3.5 w-3.5 text-sky-600" />
                {checkingCompat ? "Checking..." : "Check Model Compatibility"}
              </button>
              <button
                type="button"
                onClick={() => onNavigate("prepare")}
                className="text-xs font-medium text-sky-600 hover:underline"
              >
                Open Prepare Data
              </button>
            </div>
          </div>
          {compatPreview && (
            <div
              className={`rounded-lg border p-3 text-xs ${
                compatPreview.status === "compatible"
                  ? "border-emerald-200 bg-emerald-50 text-emerald-900 dark:border-emerald-900 dark:bg-emerald-950/30 dark:text-emerald-200"
                  : compatPreview.status === "requires_preprocessing"
                    ? "border-amber-200 bg-amber-50 text-amber-900 dark:border-amber-900 dark:bg-amber-950/30 dark:text-amber-200"
                    : "border-rose-200 bg-rose-50 text-rose-900 dark:border-rose-900 dark:bg-rose-950/30 dark:text-rose-200"
              }`}
            >
              <div className="font-semibold">
                Compatibility: {compatPreview.status.toUpperCase()} — {compatPreview.summary}
              </div>
              {compatPreview.blocking_reasons.length > 0 && (
                <ul className="mt-1 list-disc pl-4">
                  {compatPreview.blocking_reasons.map((r) => (
                    <li key={r}>{r}</li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </div>

        {/* Step 7: Start Audit */}
        <div className="flex flex-wrap items-center gap-3">
          <button
            type="submit"
            disabled={submitting || demoMode || !modelId || !datasetId}
            className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 via-blue-600 to-violet-600 px-6 py-2.5 text-sm font-semibold text-white shadow-glow hover:opacity-95 disabled:opacity-50"
          >
            <PlayCircle className="h-4 w-4" />
            {submitting ? "Submitting..." : "Start Audit"}
          </button>
          <span className="text-xs text-slate-500">
            8. Launch audit and inspect Model Health, charts, and deployment status
          </span>
          {activeJob && (
            <span className="text-xs text-slate-500">
              Started Audit: <code>{activeJob.audit_id}</code> ({activeJob.status})
            </span>
          )}
        </div>
      </form>
    </div>
  );
};
