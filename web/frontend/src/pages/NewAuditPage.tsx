import React, { useState } from "react";
import { StatusBadge } from "../components/StatusBadge";
import { api } from "../services/api";
import type {
  AgentStatus,
  ExecutionMode,
  RegisteredDataset,
  RegisteredModel,
  WebAuditRecord,
} from "../types/api";

interface Props {
  models: RegisteredModel[];
  datasets: RegisteredDataset[];
  agentStatus: AgentStatus | null;
  serverEnabled: boolean;
  onAuditStarted: (audit: WebAuditRecord) => void;
  demoMode: boolean;
}

export const NewAuditPage: React.FC<Props> = ({
  models,
  datasets,
  agentStatus,
  serverEnabled,
  onAuditStarted,
  demoMode,
}) => {
  const [modelId, setModelId] = useState(models[0]?.model_id ?? "");
  const [datasetId, setDatasetId] = useState(datasets[0]?.dataset_id ?? "");
  const [driftDatasetId, setDriftDatasetId] = useState("");
  const [executionMode, setExecutionMode] = useState<ExecutionMode>("local_first");
  const [domain, setDomain] = useState("tabular");
  const [taskType, setTaskType] = useState("");
  const [targetColumn, setTargetColumn] = useState("");
  const [primaryMetric, setPrimaryMetric] = useState("");
  const [trustModel, setTrustModel] = useState(false);

  const [includeDataQuality, setIncludeDataQuality] = useState(true);
  const [includeEvaluation, setIncludeEvaluation] = useState(true);
  const [includeRobustness, setIncludeRobustness] = useState(true);
  const [includePerturbation, setIncludePerturbation] = useState(true);
  const [includeDrift, setIncludeDrift] = useState(true);
  const [includeExplainability, setIncludeExplainability] = useState(true);
  const [includeAdversarial, setIncludeAdversarial] = useState(false);
  const [includeDeployment, setIncludeDeployment] = useState(false);
  const [includeAdvisor, setIncludeAdvisor] = useState(true);
  const [includeHealth, setIncludeHealth] = useState(true);
  const [epsilon, setEpsilon] = useState(0.05);

  const [activeJob, setActiveJob] = useState<WebAuditRecord | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const selectedModel = models.find((m) => m.model_id === modelId);
  const selectedDataset = datasets.find((d) => d.dataset_id === datasetId);

  const handleStart = async (e: React.FormEvent) => {
    e.preventDefault();
    if (demoMode) return;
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
        target_column: targetColumn || selectedDataset?.target_column || undefined,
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

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div>
          <div className="text-xs font-semibold uppercase text-slate-500">
            Active Execution Mode
          </div>
          <div className="mt-1 flex items-center gap-2 text-sm">
            <StatusBadge value={executionMode} />
            <span className="text-slate-600 dark:text-slate-300">
              {executionMode === "local_first"
                ? "Model weights and datasets remain on your local machine; executed via Local Agent."
                : "Server execution mode selected; only server-uploaded artifacts are processed."}
            </span>
          </div>
        </div>
        <div className="text-xs text-slate-500">
          Local Agent: <StatusBadge value={agentStatus?.status ?? "disconnected"} />
        </div>
      </div>

      <form
        onSubmit={handleStart}
        className="space-y-5 rounded-xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900"
      >
        <h2 className="text-base font-semibold">Configure &amp; Launch Audit</h2>

        {error && (
          <div className="rounded-lg bg-rose-50 p-3 text-xs text-rose-700 dark:bg-rose-950/50 dark:text-rose-300">
            {error}
          </div>
        )}

        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
              Model
            </label>
            <select
              required
              value={modelId}
              onChange={(e) => setModelId(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="">Select registered model...</option>
              {models.map((m) => (
                <option key={m.model_id} value={m.model_id}>
                  {m.name} ({m.artifact_format} · {m.execution_mode})
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
              Evaluation Dataset
            </label>
            <select
              required
              value={datasetId}
              onChange={(e) => setDatasetId(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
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
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
              Current Drift Dataset (optional)
            </label>
            <select
              value={driftDatasetId}
              onChange={(e) => setDriftDatasetId(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="">None</option>
              {datasets.map((d) => (
                <option key={d.dataset_id} value={d.dataset_id}>
                  {d.name}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
              Execution Mode
            </label>
            <select
              value={executionMode}
              onChange={(e) => setExecutionMode(e.target.value as ExecutionMode)}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="local_first">Local-First (Agent)</option>
              <option value="server" disabled={!serverEnabled}>
                Server Execution {serverEnabled ? "" : "(Disabled)"}
              </option>
            </select>
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
              Domain
            </label>
            <select
              value={domain}
              onChange={(e) => setDomain(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="tabular">Tabular ML</option>
              <option value="vision">Computer Vision</option>
              <option value="nlp">NLP</option>
              <option value="time_series">Time Series</option>
            </select>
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
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
              Target Column
            </label>
            <input
              type="text"
              value={targetColumn}
              onChange={(e) => setTargetColumn(e.target.value)}
              placeholder={selectedDataset?.target_column || "target"}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            />
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
              Primary Metric Override (optional)
            </label>
            <input
              type="text"
              value={primaryMetric}
              onChange={(e) => setPrimaryMetric(e.target.value)}
              placeholder="accuracy, f1, rmse..."
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
              Adversarial Perturbation Epsilon
            </label>
            <input
              type="number"
              step="0.01"
              min="0.01"
              max="1"
              value={epsilon}
              onChange={(e) => setEpsilon(Number(e.target.value))}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            />
          </div>
        </div>

        <div>
          <div className="mb-2 text-xs font-medium text-slate-600 dark:text-slate-300">
            Audit Modules
          </div>
          <div className="grid grid-cols-2 gap-2 text-xs md:grid-cols-5">
            {[
              ["Data Quality", includeDataQuality, setIncludeDataQuality],
              ["Evaluation", includeEvaluation, setIncludeEvaluation],
              ["Robustness", includeRobustness, setIncludeRobustness],
              ["Perturbation", includePerturbation, setIncludePerturbation],
              ["Drift", includeDrift, setIncludeDrift],
              ["Explainability", includeExplainability, setIncludeExplainability],
              ["Adversarial", includeAdversarial, setIncludeAdversarial],
              ["Deployment", includeDeployment, setIncludeDeployment],
              ["AI Advisor", includeAdvisor, setIncludeAdvisor],
              ["Health Score", includeHealth, setIncludeHealth],
            ].map(([label, val, setter]) => (
              <label key={String(label)} className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={Boolean(val)}
                  onChange={(e) => (setter as (v: boolean) => void)(e.target.checked)}
                />
                {String(label)}
              </label>
            ))}
          </div>
        </div>

        <label className="flex items-center gap-2 text-xs text-amber-700 dark:text-amber-300">
          <input
            type="checkbox"
            checked={trustModel}
            onChange={(e) => setTrustModel(e.target.checked)}
          />
          I verify and trust pickle/joblib artifact execution for this model
        </label>

        <div className="flex items-center gap-3">
          <button
            type="submit"
            disabled={submitting || demoMode || !modelId || !datasetId}
            className="rounded-lg bg-sky-600 px-5 py-2.5 text-sm font-medium text-white hover:bg-sky-700 disabled:opacity-50"
          >
            {submitting ? "Submitting..." : "Start Audit"}
          </button>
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
