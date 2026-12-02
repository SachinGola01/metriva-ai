import React from "react";
import { InfoTooltip } from "../components/InfoTooltip";
import { StatusBadge } from "../components/StatusBadge";
import type { DashboardOverview } from "../types/api";

interface Props {
  data: DashboardOverview | null;
  loading: boolean;
  error: string | null;
  onOpenAudit: (auditId: string) => void;
  onNavigate: (tab: string) => void;
}

export const DashboardPage: React.FC<Props> = ({
  data,
  loading,
  error,
  onOpenAudit,
  onNavigate,
}) => {
  if (loading && !data) {
    return (
      <div className="space-y-4">
        <div className="flex items-center gap-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-card dark:border-slate-800 dark:bg-slate-900">
          <div className="flex h-12 w-12 shrink-0 items-center justify-center overflow-hidden rounded-xl bg-slate-950 ring-1 ring-cyan-400/30">
            <img
              src="/metriva-logo.png"
              alt="MetrivaAI Official Logo"
              className="h-full w-full object-contain"
            />
          </div>
          <div>
            <div className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Loading MetrivaAI Workspace...
            </div>
            <div className="text-xs text-slate-500">
              Fetching local models, datasets, and audit health telemetry.
            </div>
          </div>
        </div>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {[0, 1, 2, 3].map((idx) => (
            <div
              key={idx}
              className="h-28 animate-pulse rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900"
            />
          ))}
        </div>
        <div className="p-2 text-sm text-slate-500">Loading dashboard metrics...</div>
      </div>
    );
  }
  if (error && !data) {
    return (
      <div className="rounded-lg border border-rose-300 bg-rose-50 p-4 text-sm text-rose-800 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-300">
        Failed to load dashboard: {error}
      </div>
    );
  }
  if (!data) return null;

  const avgHealth =
    data.average_health_score !== null ? `${data.average_health_score.toFixed(1)}/100` : "N/A";
  const agentConnected = data.agent_status.connected || data.agent_status.status === "connected";

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-card dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-start gap-3.5 min-w-0">
            <div className="hidden h-12 w-12 shrink-0 overflow-hidden rounded-xl bg-slate-950 ring-1 ring-cyan-400/30 sm:flex">
              <img
                src="/metriva-logo.png"
                alt="MetrivaAI Official Logo"
                className="h-full w-full object-contain"
              />
            </div>
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-base font-semibold">Quick Workflow</h2>
                <StatusBadge value={data.agent_status.execution_mode_default || "local_first"} />
              </div>
              <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                Upload a local model and labelled or unlabelled dataset (no target column required), then run an interactive local-first ML audit.
              </p>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => onNavigate("models")}
              className="rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
            >
              1. Upload Model
            </button>
            <button
              type="button"
              onClick={() => onNavigate("datasets")}
              className="rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
            >
              2. Add Dataset
            </button>
            <button
              type="button"
              onClick={() => onNavigate("new-audit")}
              className="rounded-xl bg-gradient-to-r from-cyan-500 via-blue-600 to-violet-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-glow transition hover:opacity-95"
            >
              3. Run Audit
            </button>
          </div>
        </div>
        {!agentConnected && (
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800 dark:border-amber-900/60 dark:bg-amber-950/30 dark:text-amber-300">
            <span>
              Local Agent is currently offline. Pair it in Settings so uploads and audits stay on your
              machine.
            </span>
            <button
              type="button"
              onClick={() => onNavigate("settings")}
              className="font-semibold underline hover:no-underline"
            >
              Pair in Settings
            </button>
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-2xl border border-sky-200/70 bg-gradient-to-br from-sky-50 to-white p-5 shadow-card dark:border-slate-800 dark:from-slate-900 dark:to-slate-900">
          <div className="flex items-center text-xs font-medium uppercase text-slate-500">
            <span>Total Audits</span>
            <InfoTooltip text="Total audit jobs tracked in your workspace database, including active and completed runs." />
          </div>
          <div className="mt-2 text-3xl font-bold tabular-nums text-slate-900 dark:text-white">{data.total_audits}</div>
          <div className="mt-1 text-xs text-slate-500">
            Active now: {data.active_audits}
          </div>
        </div>
        <div className="rounded-2xl border border-emerald-200/70 bg-gradient-to-br from-emerald-50 to-white p-5 shadow-card dark:border-slate-800 dark:from-slate-900 dark:to-slate-900">
          <div className="flex items-center text-xs font-medium uppercase text-slate-500">
            <span>Successful Audits</span>
            <InfoTooltip text="Audits that completed and produced a Model Health Score and interactive report." />
          </div>
          <div className="mt-2 text-3xl font-bold tabular-nums text-emerald-600 dark:text-emerald-400">
            {data.successful_audits}
          </div>
          <div className="mt-1 text-xs text-slate-500">
            Models: {data.total_models} | Datasets: {data.total_datasets}
          </div>
        </div>
        <div className="rounded-2xl border border-rose-200/70 bg-gradient-to-br from-rose-50 to-white p-5 shadow-card dark:border-slate-800 dark:from-slate-900 dark:to-slate-900">
          <div className="flex items-center text-xs font-medium uppercase text-slate-500">
            <span>Failed Audits</span>
            <InfoTooltip text="Only genuine engine or validation failures are counted here—no synthetic placeholder metrics." />
          </div>
          <div className="mt-2 text-3xl font-bold tabular-nums text-rose-600 dark:text-rose-400">
            {data.failed_audits}
          </div>
          <div className="mt-1 text-xs text-slate-500">Real failure telemetry only</div>
        </div>
        <div className="rounded-2xl border border-violet-200/70 bg-gradient-to-br from-violet-50 to-white p-5 shadow-card dark:border-slate-800 dark:from-slate-900 dark:to-slate-900">
          <div className="flex items-center text-xs font-medium uppercase text-slate-500">
            <span>Avg Health Score</span>
            <InfoTooltip text="Mean 0–100 Model Health Score across completed audits in this workspace." />
          </div>
          <div className="mt-2 text-3xl font-bold tabular-nums text-blue-600 dark:text-cyan-400">
            {avgHealth}
          </div>
          <div className="mt-1 text-xs text-slate-500">
            Agent: <StatusBadge value={data.agent_status.status} />
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-base font-semibold">Recent Audit Activity</h2>
            <button
              type="button"
              onClick={() => onNavigate("new-audit")}
              className="rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-sky-700"
            >
              + New Audit
            </button>
          </div>
          {data.recent_audits.length === 0 ? (
            <div className="rounded-lg border border-dashed border-slate-300 p-4 text-sm text-slate-500 dark:border-slate-700">
              No audits executed yet. Register a model &amp; dataset or launch a new audit.
            </div>
          ) : (
            <div className="space-y-2">
              {data.recent_audits.map((a) => (
                <button
                  key={a.audit_id}
                  type="button"
                  onClick={() => onOpenAudit(a.audit_id)}
                  className="flex w-full items-center justify-between rounded-lg border border-slate-100 p-3 text-left transition hover:bg-slate-50 dark:border-slate-800 dark:hover:bg-slate-800/60"
                >
                  <div>
                    <div className="font-medium text-sm">{a.model_name}</div>
                    <div className="text-xs text-slate-500">
                      {a.domain} · {a.dataset_name || "dataset"}
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    {a.health_score !== null && (
                      <span className="text-xs font-semibold">
                        {a.health_score.toFixed(1)}/100
                      </span>
                    )}
                    <StatusBadge value={a.status} />
                  </div>
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="space-y-6">
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="text-base font-semibold">Model Comparison Overview</h2>
              <button
                type="button"
                onClick={() => onNavigate("comparison")}
                className="text-xs font-medium text-sky-600 hover:underline dark:text-sky-400"
              >
                Open Comparison
              </button>
            </div>
            {data.recent_comparisons.length === 0 ? (
              <p className="text-sm text-slate-500">No model comparisons run yet.</p>
            ) : (
              <div className="space-y-2">
                {data.recent_comparisons.map((c) => (
                  <div
                    key={c.comparison_id}
                    className="flex items-center justify-between rounded-lg border border-slate-100 p-3 text-sm dark:border-slate-800"
                  >
                    <div>
                      <div className="font-medium">
                        Winner: {c.winner_name ?? "Inconclusive"}
                      </div>
                      <div className="text-xs text-slate-500">
                        {c.model_ids.length} models compared
                      </div>
                    </div>
                    <StatusBadge value={c.status} />
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <h2 className="mb-3 text-base font-semibold">Recent Recommendations</h2>
            {data.recent_recommendations.length === 0 ? (
              <p className="text-sm text-slate-500">
                No recommendations generated yet. Complete an audit to view prioritized advisor guidance.
              </p>
            ) : (
              <ul className="space-y-2">
                {data.recent_recommendations.slice(0, 5).map((r, idx) => (
                  <li
                    key={`${r.title}-${idx}`}
                    className="rounded-lg border border-slate-100 p-3 text-sm dark:border-slate-800"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-medium">{r.title}</span>
                      <StatusBadge value={r.priority} />
                    </div>
                    {r.suggested_action && (
                      <p className="mt-1 text-xs text-slate-500">{r.suggested_action}</p>
                    )}
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
