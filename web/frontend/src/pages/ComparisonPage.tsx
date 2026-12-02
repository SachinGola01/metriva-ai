import React, { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { InfoTooltip } from "../components/InfoTooltip";
import { StatusBadge } from "../components/StatusBadge";
import { api } from "../services/api";
import type {
  ComparisonRecord,
  ExecutionMode,
  RegisteredDataset,
  RegisteredModel,
} from "../types/api";

interface Props {
  models: RegisteredModel[];
  datasets: RegisteredDataset[];
  comparisons: ComparisonRecord[];
  serverEnabled: boolean;
  onCompared: () => void;
  demoMode: boolean;
}

export const ComparisonPage: React.FC<Props> = ({
  models,
  datasets,
  comparisons,
  serverEnabled,
  onCompared,
  demoMode,
}) => {
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [datasetId, setDatasetId] = useState(datasets[0]?.dataset_id ?? "");
  const [mode, setMode] = useState<ExecutionMode>("local_first");
  const [trustModel, setTrustModel] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [latest, setLatest] = useState<ComparisonRecord | null>(comparisons[0] ?? null);

  useEffect(() => {
    if (!datasetId && datasets.length > 0) {
      setDatasetId(datasets[0].dataset_id);
    }
  }, [datasetId, datasets]);

  useEffect(() => {
    if (!latest && comparisons.length > 0) {
      setLatest(comparisons[0]);
    }
  }, [latest, comparisons]);

  const toggleModel = (id: string) => {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id],
    );
  };

  const handleCompare = async (e: React.FormEvent) => {
    e.preventDefault();
    if (demoMode) return;
    setSubmitting(true);
    setError(null);
    try {
      const rec = await api.runComparison({
        model_ids: selectedIds,
        dataset_id: datasetId,
        execution_mode: mode,
        trust_model: trustModel,
      });
      setLatest(rec);
      onCompared();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  const ranking = latest?.payload?.ranking ?? [];

  return (
    <div className="space-y-6">
      <form
        onSubmit={handleCompare}
        className="space-y-4 rounded-xl border border-slate-200 bg-white p-4 sm:p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="min-w-0">
            <div className="flex items-center gap-1">
              <h2 className="text-base font-semibold">Compare Multiple Models</h2>
              <InfoTooltip text="Evaluates 2+ registered models on the same dataset and ranks them using the MetrivaAI Comparison Engine." />
            </div>
            <p className="mt-0.5 text-xs text-slate-500">
              Select two or more models to benchmark side-by-side health, accuracy, and ranking tradeoffs.
            </p>
          </div>
          <StatusBadge value={mode} />
        </div>
        {error && (
          <div className="rounded-lg bg-rose-50 p-3 text-xs text-rose-700 dark:bg-rose-950/50 dark:text-rose-300">
            {error}
          </div>
        )}

        <div>
          <div className="mb-2 text-xs font-medium text-slate-600 dark:text-slate-300">
            Select 2+ Registered Models ({selectedIds.length} selected)
          </div>
          {models.length < 2 && (
            <div className="mb-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800 dark:border-amber-900/60 dark:bg-amber-950/30 dark:text-amber-300">
              Register at least 2 models on the Models page to unlock side-by-side comparison.
            </div>
          )}
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
            {models.map((m) => (
              <label
                key={m.model_id}
                className={`flex cursor-pointer items-center justify-between gap-2 rounded-lg border p-2.5 text-sm transition ${
                  selectedIds.includes(m.model_id)
                    ? "border-sky-500 bg-sky-50/70 dark:border-sky-600 dark:bg-sky-950/30"
                    : "border-slate-200 hover:bg-slate-50 dark:border-slate-800 dark:hover:bg-slate-800/40"
                }`}
              >
                <span className="flex items-center gap-2">
                  <input
                    type="checkbox"
                    checked={selectedIds.includes(m.model_id)}
                    onChange={() => toggleModel(m.model_id)}
                  />
                  <span>
                    {m.name} ({m.artifact_format})
                  </span>
                </span>
                <span className="text-[11px] text-slate-500">{m.framework}</span>
              </label>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
              Dataset
            </label>
            <select
              required
              value={datasetId}
              onChange={(e) => setDatasetId(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="">Select dataset...</option>
              {datasets.map((d) => (
                <option key={d.dataset_id} value={d.dataset_id}>
                  {d.name}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
              Execution Mode
            </label>
            <select
              value={mode}
              onChange={(e) => setMode(e.target.value as ExecutionMode)}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="local_first">Local-First (Agent)</option>
              <option value="server" disabled={!serverEnabled}>
                Server {serverEnabled ? "" : "(Disabled)"}
              </option>
            </select>
          </div>
          <div className="flex items-end">
            <label className="flex items-center gap-2 text-xs">
              <input
                type="checkbox"
                checked={trustModel}
                onChange={(e) => setTrustModel(e.target.checked)}
              />
              Trust pickle/joblib models
            </label>
          </div>
        </div>

        <button
          type="submit"
          disabled={submitting || demoMode || selectedIds.length < 2 || !datasetId}
          className="rounded-lg bg-sky-600 px-4 py-2 text-sm font-medium text-white hover:bg-sky-700 disabled:opacity-50"
        >
          {submitting ? "Comparing..." : "Run Model Comparison"}
        </button>
      </form>

      {latest && (
        <div className="space-y-4 rounded-xl border border-slate-200 bg-white p-4 sm:p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="min-w-0">
              <h3 className="text-base font-semibold break-words">
                Comparison Result — Winner: {latest.winner_name ?? "Inconclusive"}
              </h3>
              <p className="break-all text-xs text-slate-500">
                Mode: {latest.execution_mode} · ID: {latest.comparison_id}
              </p>
            </div>
            <StatusBadge value={latest.status} />
          </div>

          {ranking.length > 0 && (
            <>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={ranking}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="model_name" />
                    <YAxis domain={[0, 100]} />
                    <Tooltip />
                    <Bar dataKey="overall_score" fill="#0284c7" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-sm dark:divide-slate-800">
                  <thead className="bg-slate-50 text-xs uppercase text-slate-500 dark:bg-slate-800/60">
                    <tr>
                      <th className="px-3 py-2 text-left">Rank</th>
                      <th className="px-3 py-2 text-left">Model</th>
                      <th className="px-3 py-2 text-left">Eligible</th>
                      <th className="px-3 py-2 text-left">Overall Score</th>
                      <th className="px-3 py-2 text-left">Primary Metric</th>
                      <th className="px-3 py-2 text-left">Ranking Factors</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                    {ranking.map((r, idx) => (
                      <tr key={idx}>
                        <td className="px-3 py-2 font-semibold">#{String(r.rank)}</td>
                        <td className="px-3 py-2 font-medium">{String(r.model_name)}</td>
                        <td className="px-3 py-2">{r.eligible ? "Yes" : "No"}</td>
                        <td className="px-3 py-2 font-mono">{String(r.overall_score ?? "N/A")}</td>
                        <td className="px-3 py-2 font-mono">
                          {String(r.primary_metric_value ?? "N/A")}
                        </td>
                        <td className="px-3 py-2 text-xs text-slate-600 dark:text-slate-300">
                          {String(r.rank_explanation ?? "")}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
};
