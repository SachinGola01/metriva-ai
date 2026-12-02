import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  PlayCircle,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { StatusBadge } from "../components/StatusBadge";
import { api } from "../services/api";
import type {
  CompatibilityIssue,
  PreparationMode,
  PrepareApplyResponse,
  PrepareInspectResponse,
  RegisteredDataset,
  RegisteredModel,
} from "../types/api";

interface Props {
  datasets: RegisteredDataset[];
  models: RegisteredModel[];
  initialDatasetId?: string | null;
  onRefresh: () => void;
  onNavigateToAudit: (datasetId?: string) => void;
  demoMode: boolean;
}

const CategoryBlock: React.FC<{
  title: string;
  subtitle: string;
  tone: "amber" | "rose" | "slate";
  issues: CompatibilityIssue[];
}> = ({ title, subtitle, tone, issues }) => {
  const toneCls =
    tone === "rose"
      ? "border-rose-200 bg-rose-50/70 dark:border-rose-900 dark:bg-rose-950/30"
      : tone === "amber"
        ? "border-amber-200 bg-amber-50/70 dark:border-amber-900 dark:bg-amber-950/30"
        : "border-slate-200 bg-slate-50/70 dark:border-slate-800 dark:bg-slate-800/40";

  return (
    <div className={`rounded-xl border p-4 ${toneCls}`}>
      <div className="flex items-center justify-between gap-2">
        <h4 className="text-sm font-semibold">{title}</h4>
        <span className="rounded-full bg-white/80 px-2 py-0.5 text-xs font-medium dark:bg-slate-900">
          {issues.length}
        </span>
      </div>
      <p className="mt-1 text-xs text-slate-600 dark:text-slate-300">{subtitle}</p>
      {issues.length === 0 ? (
        <div className="mt-3 text-xs text-slate-500">None detected.</div>
      ) : (
        <div className="mt-3 space-y-2">
          {issues.map((item) => (
            <div
              key={item.issue_id}
              className="rounded-lg border border-white/70 bg-white/90 p-2.5 text-xs dark:border-slate-700 dark:bg-slate-900"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-semibold">{item.title}</span>
                <StatusBadge value={item.severity} />
              </div>
              <p className="mt-1 text-slate-600 dark:text-slate-300">{item.explanation}</p>
              <p className="mt-1 font-medium text-sky-700 dark:text-sky-300">
                Action: {item.recommended_action}
              </p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};

export const DataPreparationPage: React.FC<Props> = ({
  datasets,
  models,
  initialDatasetId,
  onRefresh,
  onNavigateToAudit,
  demoMode,
}) => {
  const [datasetId, setDatasetId] = useState(initialDatasetId ?? datasets[0]?.dataset_id ?? "");
  const [modelId, setModelId] = useState("");
  const [trustModel, setTrustModel] = useState(true);
  const [mode, setMode] = useState<PreparationMode>("assisted");
  const [domain, setDomain] = useState("tabular");
  const [targetColumn, setTargetColumn] = useState("");
  const [exportFormat, setExportFormat] = useState("csv");
  const [registerPrepared, setRegisterPrepared] = useState(true);

  const [numericStrategy, setNumericStrategy] = useState("median");
  const [categoricalStrategy, setCategoricalStrategy] = useState("missing_token");
  const [scalingStrategy, setScalingStrategy] = useState("none");
  const [encodingStrategy, setEncodingStrategy] = useState("none");
  const [outlierStrategy, setOutlierStrategy] = useState("none");
  const [imbalanceStrategy, setImbalanceStrategy] = useState("none");
  const [randomSeed, setRandomSeed] = useState(42);

  const [approvedStepIds, setApprovedStepIds] = useState<string[]>([]);
  const [rejectedStepIds, setRejectedStepIds] = useState<string[]>([]);

  const [inspectRes, setInspectRes] = useState<PrepareInspectResponse | null>(null);
  const [applyRes, setApplyRes] = useState<PrepareApplyResponse | null>(null);
  const [inspecting, setInspecting] = useState(false);
  const [applying, setApplying] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (initialDatasetId) {
      setDatasetId(initialDatasetId);
    } else if (!datasetId && datasets.length > 0) {
      setDatasetId(datasets[0].dataset_id);
    }
  }, [initialDatasetId, datasetId, datasets]);

  const selectedDataset = datasets.find((d) => d.dataset_id === datasetId);
  useEffect(() => {
    if (selectedDataset) {
      setDomain(selectedDataset.domain || "tabular");
      if (selectedDataset.target_column) {
        setTargetColumn(selectedDataset.target_column);
      }
    }
  }, [selectedDataset]);

  const buildPrepConfig = () => ({
    numeric_missing_strategy: numericStrategy,
    categorical_missing_strategy: categoricalStrategy,
    scaling_strategy: scalingStrategy,
    encoding_strategy: encodingStrategy,
    outlier_strategy: outlierStrategy,
    imbalance_strategy: imbalanceStrategy,
    random_seed: randomSeed,
  });

  const handleInspect = async () => {
    if (!datasetId || demoMode) return;
    setInspecting(true);
    setError(null);
    setApplyRes(null);
    try {
      const res = await api.inspectDatasetPreparation(datasetId, {
        model_id: modelId || null,
        trust_model: trustModel,
        domain,
        target_column: targetColumn || undefined,
        mode,
        preparation_config: buildPrepConfig(),
      });
      setInspectRes(res);
      const defaults = res.inspection.plan.steps
        .filter((s) => s.safety === "safe" && (mode !== "manual" || s.default_enabled_in_assisted))
        .map((s) => s.step_id);
      setApprovedStepIds(mode === "manual" ? [] : defaults);
      setRejectedStepIds([]);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setInspecting(false);
    }
  };

  const handleToggleStep = (stepId: string, checked: boolean) => {
    if (checked) {
      setApprovedStepIds((prev) => Array.from(new Set([...prev, stepId])));
      setRejectedStepIds((prev) => prev.filter((id) => id !== stepId));
    } else {
      setApprovedStepIds((prev) => prev.filter((id) => id !== stepId));
      setRejectedStepIds((prev) => Array.from(new Set([...prev, stepId])));
    }
  };

  const handleApply = async () => {
    if (!datasetId || demoMode) return;
    setApplying(true);
    setError(null);
    try {
      const res = await api.applyDatasetPreparation(datasetId, {
        model_id: modelId || null,
        trust_model: trustModel,
        domain,
        target_column: targetColumn || undefined,
        mode,
        approved_step_ids: approvedStepIds,
        rejected_step_ids: rejectedStepIds,
        preparation_config: buildPrepConfig(),
        export_format: exportFormat,
        register_prepared: registerPrepared,
      });
      setApplyRes(res);
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setApplying(false);
    }
  };

  const compat = applyRes?.outcome.compatibility_after ?? inspectRes?.inspection.compatibility ?? null;
  const origSummary = applyRes?.outcome.original_summary ?? inspectRes?.inspection.original_summary;
  const plan = inspectRes?.inspection.plan;

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="flex items-center gap-2 text-base font-semibold">
              <Sparkles className="h-4 w-4 text-sky-600" />
              Intelligent Data Preparation &amp; Model Compatibility Workbench
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              Profile real-world messy datasets, separate data quality vs model schema/limitation issues,
              and generate a leakage-safe prepared dataset copy without mutating the original file.
            </p>
          </div>
          <span className="rounded-full bg-emerald-50 px-3 py-1 text-xs font-medium text-emerald-700 dark:bg-emerald-950/40 dark:text-emerald-300">
            Local-First · Original Dataset Preserved
          </span>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
              Dataset to Prepare
            </label>
            <select
              value={datasetId}
              onChange={(e) => setDatasetId(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="">Select dataset...</option>
              {datasets.map((d) => (
                <option key={d.dataset_id} value={d.dataset_id}>
                  {d.name} ({d.row_count ?? "?"} rows)
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
              Target Model (Compatibility Check)
            </label>
            <select
              value={modelId}
              onChange={(e) => setModelId(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="">No model (Data Quality only)</option>
              {models.map((m) => (
                <option key={m.model_id} value={m.model_id}>
                  {m.name} ({m.framework})
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
              Preparation Mode
            </label>
            <select
              value={mode}
              onChange={(e) => setMode(e.target.value as PreparationMode)}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="assisted">Assisted (Default · Safe Auto + Gated Approvals)</option>
              <option value="automatic">Automatic (Run Safe Steps Only)</option>
              <option value="manual">Manual (Explicit Step Approval)</option>
            </select>
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
              Target Column (optional)
            </label>
            <input
              type="text"
              value={targetColumn}
              onChange={(e) => setTargetColumn(e.target.value)}
              placeholder="Auto-detect target"
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            />
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
          <label className="flex items-center gap-2 text-xs text-slate-600 dark:text-slate-300">
            <input
              type="checkbox"
              checked={trustModel}
              onChange={(e) => setTrustModel(e.target.checked)}
            />
            Inspect model weights/pipeline metadata (trust artifact)
          </label>
          <button
            type="button"
            disabled={!datasetId || inspecting || demoMode}
            onClick={handleInspect}
            className="inline-flex items-center gap-2 rounded-xl bg-sky-600 px-4 py-2 text-xs font-medium text-white shadow-sm hover:bg-sky-700 disabled:opacity-50"
          >
            <Sparkles className="h-3.5 w-3.5" />
            {inspecting ? "Inspecting Dataset..." : "Inspect Dataset & Compatibility"}
          </button>
        </div>

        {demoMode && (
          <div className="mt-3 rounded-lg border border-amber-200 bg-amber-50 p-2.5 text-xs text-amber-800 dark:border-amber-900 dark:bg-amber-950/40 dark:text-amber-200">
            Demo Mode active: switch Demo Mode off to inspect live Local-First datasets.
          </div>
        )}
        {error && (
          <div className="mt-3 rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-700 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-200">
            {error}
          </div>
        )}
      </div>

      {origSummary && (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          <div className="rounded-xl border border-slate-200 bg-white p-3.5 dark:border-slate-800 dark:bg-slate-900">
            <div className="text-[11px] uppercase text-slate-500">Rows × Cols</div>
            <div className="mt-1 text-lg font-bold">
              {origSummary.row_count} × {origSummary.column_count}
            </div>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white p-3.5 dark:border-slate-800 dark:bg-slate-900">
            <div className="text-[11px] uppercase text-slate-500">Missing Cells</div>
            <div className="mt-1 text-lg font-bold">
              {origSummary.missing_cell_count} ({(origSummary.missing_pct * 100).toFixed(1)}%)
            </div>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white p-3.5 dark:border-slate-800 dark:bg-slate-900">
            <div className="text-[11px] uppercase text-slate-500">Exact Duplicates</div>
            <div className="mt-1 text-lg font-bold">{origSummary.duplicate_row_count}</div>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white p-3.5 dark:border-slate-800 dark:bg-slate-900">
            <div className="text-[11px] uppercase text-slate-500">Infinite (+/-inf)</div>
            <div className="mt-1 text-lg font-bold">{origSummary.infinite_value_count}</div>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white p-3.5 dark:border-slate-800 dark:bg-slate-900">
            <div className="text-[11px] uppercase text-slate-500">Invalid Tokens</div>
            <div className="mt-1 text-lg font-bold">{origSummary.invalid_numeric_count}</div>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white p-3.5 dark:border-slate-800 dark:bg-slate-900">
            <div className="text-[11px] uppercase text-slate-500">Data Health Score</div>
            <div className="mt-1 text-lg font-bold">
              {origSummary.data_quality_score != null
                ? `${origSummary.data_quality_score.toFixed(1)}/100`
                : "N/A"}
            </div>
          </div>
        </div>
      )}

      {compat && (
        <div className="space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              {compat.status === "compatible" ? (
                <ShieldCheck className="h-5 w-5 text-emerald-600" />
              ) : compat.status === "requires_preprocessing" ? (
                <AlertTriangle className="h-5 w-5 text-amber-600" />
              ) : (
                <ShieldAlert className="h-5 w-5 text-rose-600" />
              )}
              <div>
                <h3 className="text-sm font-semibold">
                  Model Compatibility Verdict: {compat.status.toUpperCase()}
                </h3>
                <p className="text-xs text-slate-500">{compat.summary}</p>
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-xs">
              {compat.expected_feature_count != null && (
                <span className="rounded-md bg-slate-100 px-2.5 py-1 dark:bg-slate-800">
                  Features: {compat.actual_feature_count} / {compat.expected_feature_count} expected
                </span>
              )}
              {compat.is_pipeline && (
                <span className="rounded-md bg-sky-100 px-2.5 py-1 font-medium text-sky-800 dark:bg-sky-950/60 dark:text-sky-200">
                  Internal Pipeline Detected
                  {compat.has_internal_scaler ? " · Internal Scaler" : ""}
                  {compat.has_internal_encoder ? " · Internal Encoder" : ""}
                </span>
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
            <CategoryBlock
              title="A. Data Quality Problems"
              subtitle="Repairable dataset issues fixed cleanly without changing semantics."
              tone="amber"
              issues={compat.data_quality_issues}
            />
            <CategoryBlock
              title="B. Model Compatibility Problems"
              subtitle="Schema mismatches, missing required features, or pipeline conflicts."
              tone="rose"
              issues={compat.model_compatibility_issues}
            />
            <CategoryBlock
              title="C. Model Limitations"
              subtitle="Properties of the model itself that dataset editing cannot change."
              tone="slate"
              issues={compat.model_limitations}
            />
          </div>
        </div>
      )}

      {plan && (
        <div className="space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-base font-semibold">
                Proposed Preparation Plan ({plan.steps.length} step(s))
              </h3>
              <p className="text-xs text-slate-500">
                Safe cleaning runs deterministically. Destructive or schema-changing actions require explicit approval.
              </p>
            </div>
            <div className="text-xs text-slate-500">
              {plan.detected_target_column && (
                <span>
                  Target: <code>{plan.detected_target_column}</code>
                </span>
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6">
            <div>
              <label className="block text-[11px] font-medium text-slate-500">Numeric Impute</label>
              <select
                value={numericStrategy}
                onChange={(e) => setNumericStrategy(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-800"
              >
                <option value="median">Median (Train)</option>
                <option value="mean">Mean (Train)</option>
                <option value="zero">Zero</option>
                <option value="drop_rows">Drop Rows</option>
              </select>
            </div>
            <div>
              <label className="block text-[11px] font-medium text-slate-500">
                Categorical Impute
              </label>
              <select
                value={categoricalStrategy}
                onChange={(e) => setCategoricalStrategy(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-800"
              >
                <option value="missing_token">Fill __missing__</option>
                <option value="mode">Mode (Train)</option>
                <option value="drop_rows">Drop Rows</option>
              </select>
            </div>
            <div>
              <label className="block text-[11px] font-medium text-slate-500">Scaling</label>
              <select
                disabled={Boolean(compat?.has_internal_scaler)}
                value={scalingStrategy}
                onChange={(e) => setScalingStrategy(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs disabled:opacity-50 dark:border-slate-700 dark:bg-slate-800"
              >
                <option value="none">None</option>
                <option value="standard">StandardScaler</option>
                <option value="minmax">MinMaxScaler</option>
                <option value="robust">RobustScaler</option>
              </select>
            </div>
            <div>
              <label className="block text-[11px] font-medium text-slate-500">Encoding</label>
              <select
                disabled={Boolean(compat?.has_internal_encoder)}
                value={encodingStrategy}
                onChange={(e) => setEncodingStrategy(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs disabled:opacity-50 dark:border-slate-700 dark:bg-slate-800"
              >
                <option value="none">None</option>
                <option value="onehot">OneHot (unknown-safe)</option>
                <option value="ordinal">Ordinal (-1 unknown)</option>
              </select>
            </div>
            <div>
              <label className="block text-[11px] font-medium text-slate-500">Outliers</label>
              <select
                value={outlierStrategy}
                onChange={(e) => setOutlierStrategy(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-800"
              >
                <option value="none">None</option>
                <option value="winsorize">Winsorize (IQR)</option>
                <option value="clip_zscore">Clip Z-Score</option>
                <option value="remove_rows">Remove Rows</option>
              </select>
            </div>
            <div>
              <label className="block text-[11px] font-medium text-slate-500">Imbalance</label>
              <select
                value={imbalanceStrategy}
                onChange={(e) => setImbalanceStrategy(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-800"
              >
                <option value="none">None</option>
                <option value="class_weight_hint">Class Weight Hint</option>
                <option value="random_oversample">Random Oversample (Train)</option>
                <option value="smote">SMOTE (Train)</option>
              </select>
            </div>
          </div>

          <div className="space-y-2">
            {plan.steps.length === 0 ? (
              <div className="rounded-lg border border-slate-100 p-4 text-xs text-slate-500 dark:border-slate-800">
                Dataset appears clean — no repair transformations required.
              </div>
            ) : (
              plan.steps.map((step) => {
                const blocked = step.safety === "unsafe";
                const checked = !blocked && approvedStepIds.includes(step.step_id);
                return (
                  <label
                    key={step.step_id}
                    className={`flex items-start gap-3 rounded-xl border p-3 text-xs ${
                      blocked
                        ? "border-rose-200 bg-rose-50/40 opacity-75 dark:border-rose-900 dark:bg-rose-950/20"
                        : checked
                          ? "border-sky-300 bg-sky-50/40 dark:border-sky-800 dark:bg-sky-950/20"
                          : "border-slate-200 dark:border-slate-800"
                    }`}
                  >
                    <input
                      type="checkbox"
                      disabled={blocked}
                      checked={checked}
                      onChange={(e) => handleToggleStep(step.step_id, e.target.checked)}
                      className="mt-0.5"
                    />
                    <div className="flex-1 space-y-1">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-semibold text-slate-800 dark:text-slate-100">
                          {step.title}
                        </span>
                        <span className="rounded-full border px-2 py-0.5 text-[10px] font-semibold uppercase">
                          {step.safety}
                        </span>
                      </div>
                      <p className="text-slate-600 dark:text-slate-300">{step.description}</p>
                      <p className="text-[11px] text-slate-500">Reason: {step.reason}</p>
                      {step.side_effect_warning && (
                        <p className="text-[11px] font-medium text-amber-700 dark:text-amber-300">
                          {step.side_effect_warning}
                        </p>
                      )}
                    </div>
                  </label>
                );
              })
            )}
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-4 dark:border-slate-800">
            <div className="flex flex-wrap items-center gap-4 text-xs">
              <label className="flex items-center gap-1.5">
                <span>Export:</span>
                <select
                  value={exportFormat}
                  onChange={(e) => setExportFormat(e.target.value)}
                  className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs dark:border-slate-700 dark:bg-slate-800"
                >
                  <option value="csv">CSV</option>
                  <option value="json">JSON</option>
                  <option value="parquet">Parquet</option>
                  <option value="npz">NPZ</option>
                </select>
              </label>
              <label className="flex items-center gap-1.5">
                <span>Seed:</span>
                <input
                  type="number"
                  value={randomSeed}
                  onChange={(e) => setRandomSeed(Number(e.target.value) || 42)}
                  className="w-20 rounded-md border border-slate-300 bg-white px-2 py-1 text-xs dark:border-slate-700 dark:bg-slate-800"
                />
              </label>
              <label className="flex items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={registerPrepared}
                  onChange={(e) => setRegisterPrepared(e.target.checked)}
                />
                <span>Register as new prepared dataset</span>
              </label>
            </div>
            <button
              type="button"
              disabled={applying || demoMode}
              onClick={handleApply}
              className="inline-flex items-center gap-2 rounded-xl bg-emerald-600 px-5 py-2.5 text-xs font-semibold text-white shadow-sm hover:bg-emerald-700 disabled:opacity-50"
            >
              <CheckCircle2 className="h-4 w-4" />
              {applying ? "Generating Prepared Dataset..." : "Apply Preparation & Save Copy"}
            </button>
          </div>
        </div>
      )}

      {applyRes && (
        <div className="space-y-4 rounded-2xl border border-emerald-200 bg-emerald-50/40 p-5 shadow-sm dark:border-emerald-900 dark:bg-emerald-950/20">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="flex items-center gap-2 text-base font-semibold text-emerald-900 dark:text-emerald-200">
                <CheckCircle2 className="h-4 w-4" />
                Prepared Dataset Created (Original Unmodified)
              </h3>
              <p className="mt-1 text-xs text-slate-600 dark:text-slate-300">
                Saved at <code>{applyRes.prepared_path}</code> (seed={applyRes.outcome.random_seed})
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              {applyRes.prepared_filename && (
                <a
                  href={api.preparedDatasetDownloadUrl(applyRes.prepared_filename)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900"
                >
                  <Download className="h-3.5 w-3.5" />
                  Download Prepared Copy
                </a>
              )}
              <button
                type="button"
                onClick={() => onNavigateToAudit(applyRes.prepared_dataset?.dataset_id)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-sky-700"
              >
                <PlayCircle className="h-3.5 w-3.5" />
                Audit Prepared Dataset
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-4">
            <div className="rounded-lg bg-white p-3 text-xs dark:bg-slate-900">
              <div className="text-slate-500">Rows (Before -&gt; After)</div>
              <div className="mt-1 font-bold">
                {applyRes.outcome.original_summary.row_count} -&gt;{" "}
                {applyRes.outcome.prepared_summary.row_count}
              </div>
            </div>
            <div className="rounded-lg bg-white p-3 text-xs dark:bg-slate-900">
              <div className="text-slate-500">Missing Cells (Before -&gt; After)</div>
              <div className="mt-1 font-bold">
                {applyRes.outcome.original_summary.missing_cell_count} -&gt;{" "}
                {applyRes.outcome.prepared_summary.missing_cell_count}
              </div>
            </div>
            <div className="rounded-lg bg-white p-3 text-xs dark:bg-slate-900">
              <div className="text-slate-500">Infinities (Before -&gt; After)</div>
              <div className="mt-1 font-bold">
                {applyRes.outcome.original_summary.infinite_value_count} -&gt;{" "}
                {applyRes.outcome.prepared_summary.infinite_value_count}
              </div>
            </div>
            <div className="rounded-lg bg-white p-3 text-xs dark:bg-slate-900">
              <div className="text-slate-500">Data Health (Before -&gt; After)</div>
              <div className="mt-1 font-bold">
                {applyRes.outcome.original_summary.data_quality_score?.toFixed(1) ?? "N/A"} -&gt;{" "}
                {applyRes.outcome.prepared_summary.data_quality_score?.toFixed(1) ?? "N/A"}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
