import React from "react";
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
    return <div className="p-6 text-sm text-slate-500">Loading dashboard metrics...</div>;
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

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="text-xs font-medium uppercase text-slate-500">Total Audits</div>
          <div className="mt-2 text-3xl font-semibold">{data.total_audits}</div>
          <div className="mt-1 text-xs text-slate-500">
            Active now: {data.active_audits}
          </div>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="text-xs font-medium uppercase text-slate-500">Successful Audits</div>
          <div className="mt-2 text-3xl font-semibold text-emerald-600 dark:text-emerald-400">
            {data.successful_audits}
          </div>
          <div className="mt-1 text-xs text-slate-500">
            Models: {data.total_models} | Datasets: {data.total_datasets}
          </div>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="text-xs font-medium uppercase text-slate-500">Failed Audits</div>
          <div className="mt-2 text-3xl font-semibold text-rose-600 dark:text-rose-400">
            {data.failed_audits}
          </div>
          <div className="mt-1 text-xs text-slate-500">Real failure telemetry only</div>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="text-xs font-medium uppercase text-slate-500">Avg Health Score</div>
          <div className="mt-2 text-3xl font-semibold text-sky-600 dark:text-sky-400">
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
            <p className="text-sm text-slate-500">
              No audits executed yet. Register a model &amp; dataset or launch a new audit.
            </p>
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
