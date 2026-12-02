import React from "react";
import { InfoTooltip } from "../components/InfoTooltip";
import { StatusBadge } from "../components/StatusBadge";
import { api } from "../services/api";
import type { WebAuditRecord } from "../types/api";

interface Props {
  audits: WebAuditRecord[];
  search: string;
  statusFilter: string;
  domainFilter: string;
  onSearchChange: (v: string) => void;
  onStatusFilterChange: (v: string) => void;
  onDomainFilterChange: (v: string) => void;
  onOpenAudit: (auditId: string) => void;
  demoMode: boolean;
}

export const HistoryPage: React.FC<Props> = ({
  audits,
  search,
  statusFilter,
  domainFilter,
  onSearchChange,
  onStatusFilterChange,
  onDomainFilterChange,
  onOpenAudit,
  demoMode,
}) => {
  const filtered = audits.filter((a) => {
    const matchSearch =
      !search ||
      a.model_name.toLowerCase().includes(search.toLowerCase()) ||
      a.audit_id.toLowerCase().includes(search.toLowerCase());
    const matchStatus = !statusFilter || a.status === statusFilter;
    const matchDomain = !domainFilter || a.domain === domainFilter;
    return matchSearch && matchStatus && matchDomain;
  });

  const hasFilters = Boolean(search || statusFilter || domainFilter);

  return (
    <div className="space-y-4">
      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1 text-xs font-medium text-slate-600 dark:text-slate-300">
            <span>
              Showing {filtered.length} of {audits.length} audit record(s)
            </span>
            <InfoTooltip text="Click Inspect on any completed audit to open its Health Score, charts, recommendations, and export buttons." />
          </div>
          {hasFilters && (
            <button
              type="button"
              onClick={() => {
                onSearchChange("");
                onStatusFilterChange("");
                onDomainFilterChange("");
              }}
              className="text-xs font-medium text-sky-600 hover:underline dark:text-sky-400"
            >
              Clear filters
            </button>
          )}
        </div>
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          <input
            type="search"
            value={search}
            onChange={(e) => onSearchChange(e.target.value)}
            placeholder="Filter by model name or audit ID..."
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
          />
          <select
            value={statusFilter}
            onChange={(e) => onStatusFilterChange(e.target.value)}
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
          >
            <option value="">All Statuses</option>
            <option value="completed">Completed</option>
            <option value="completed_with_warnings">Completed With Warnings</option>
            <option value="running">Running</option>
            <option value="failed">Failed</option>
            <option value="cancelled">Cancelled</option>
          </select>
          <select
            value={domainFilter}
            onChange={(e) => onDomainFilterChange(e.target.value)}
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
          >
            <option value="">All Domains</option>
            <option value="tabular">Tabular</option>
            <option value="vision">Vision</option>
            <option value="nlp">NLP</option>
            <option value="time_series">Time Series</option>
          </select>
        </div>
      </div>

      <div className="min-w-0 overflow-x-auto rounded-xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <table className="min-w-full divide-y divide-slate-200 text-sm dark:divide-slate-800">
          <thead className="bg-slate-50 text-xs uppercase text-slate-500 dark:bg-slate-800/60">
            <tr>
              <th className="px-4 py-3 text-left">Timestamp / ID</th>
              <th className="px-4 py-3 text-left">Model / Dataset</th>
              <th className="px-4 py-3 text-left">Domain / Mode</th>
              <th className="px-4 py-3 text-left">Health Score</th>
              <th className="px-4 py-3 text-left">Status</th>
              <th className="px-4 py-3 text-right">Report</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
            {filtered.length === 0 ? (
              <tr>
                <td colSpan={6} className="px-4 py-6 text-center text-slate-500">
                  No matching audit records found.
                </td>
              </tr>
            ) : (
              filtered.map((a) => (
                <tr key={a.audit_id}>
                  <td className="px-4 py-3">
                    <div className="text-xs">{new Date(a.created_at).toLocaleString()}</div>
                    <div className="text-xs font-mono text-slate-500">{a.audit_id.slice(0, 12)}</div>
                  </td>
                  <td className="px-4 py-3 font-medium">
                    <div>{a.model_name}</div>
                    <div className="text-xs text-slate-500">{a.dataset_name}</div>
                  </td>
                  <td className="px-4 py-3 space-x-1">
                    <span>{a.domain}</span>
                    <StatusBadge value={a.execution_mode} />
                  </td>
                  <td className="px-4 py-3 font-mono">
                    {a.health_score !== null ? `${a.health_score.toFixed(1)}/100` : "—"}
                  </td>
                  <td className="px-4 py-3">
                    <StatusBadge value={a.status} />
                  </td>
                  <td className="px-4 py-3 text-right space-x-2">
                    <button
                      type="button"
                      onClick={() => onOpenAudit(a.audit_id)}
                      className="text-xs font-medium text-sky-600 hover:underline dark:text-sky-400"
                    >
                      Inspect
                    </button>
                    {!demoMode && a.report_payload && (
                      <a
                        href={api.reportDownloadUrl(a.audit_id, "html")}
                        target="_blank"
                        rel="noreferrer"
                        className="text-xs text-slate-500 hover:underline"
                      >
                        HTML
                      </a>
                    )}
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
};
