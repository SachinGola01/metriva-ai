import React, { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { InfoTooltip } from "../components/InfoTooltip";
import { StatusBadge } from "../components/StatusBadge";
import { api } from "../services/api";
import type { ChartSpec, WebAuditRecord } from "../types/api";

interface Props {
  audit: WebAuditRecord | null;
  onCancel: (auditId: string) => void;
  demoMode: boolean;
}

export const AuditResultsPage: React.FC<Props> = ({ audit, onCancel, demoMode }) => {
  const [exportError, setExportError] = useState<string | null>(null);
  const [exportingFmt, setExportingFmt] = useState<string | null>(null);

  if (!audit) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500 dark:border-slate-800 dark:bg-slate-900">
        Select an audit from Dashboard or Audit History, or start a new audit to inspect results.
      </div>
    );
  }

  const handleExport = async (fmt: "html" | "json" | "pdf" | "csv") => {
    setExportError(null);
    setExportingFmt(fmt);
    try {
      const resp = await fetch(api.reportDownloadUrl(audit.audit_id, fmt));
      if (!resp.ok) {
        const body = await resp.json().catch(() => ({}));
        throw new Error(body.message || body.detail || `Report export failed (${resp.status})`);
      }
      const blob = await resp.blob();
      const objUrl = window.URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = objUrl;
      link.download = `metriva_audit_${audit.audit_id}.${fmt}`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.URL.revokeObjectURL(objUrl);
    } catch (err) {
      setExportError(err instanceof Error ? err.message : String(err));
    } finally {
      setExportingFmt(null);
    }
  };

  const isRunning = audit.status === "queued" || audit.status === "running";
  const report = audit.report_payload;
  const ex = report?.executive_summary;

  const findChart = (id: string): ChartSpec | undefined =>
    report?.visualizations?.find((c) => c.chart_id === id && c.status === "available");

  const rocChart = findChart("roc_curve");
  const prChart = findChart("pr_curve");
  const lcChart = findChart("learning_curves");

  const toPoints = (c?: ChartSpec) => {
    const pts = c?.data?.points;
    return Array.isArray(pts) ? (pts as Array<Record<string, number>>) : [];
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-200 bg-white p-4 sm:p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-lg font-semibold break-words">{audit.model_name}</h2>
            <StatusBadge value={audit.status} />
            <StatusBadge value={audit.execution_mode} />
          </div>
          <div className="mt-1 break-all text-xs text-slate-500">
            Audit ID: <code>{audit.audit_id}</code> · Stage: {audit.current_stage} (
            {audit.progress_pct.toFixed(0)}%)
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {isRunning && !demoMode && (
            <button
              type="button"
              onClick={() => onCancel(audit.audit_id)}
              className="rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-rose-700"
            >
              Cancel Audit
            </button>
          )}
          {report && !demoMode && (
            <>
              {(["html", "json", "pdf", "csv"] as const).map((fmt) => (
                <button
                  key={fmt}
                  type="button"
                  disabled={exportingFmt !== null}
                  onClick={() => handleExport(fmt)}
                  className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-medium hover:bg-slate-100 disabled:opacity-50 dark:border-slate-700 dark:hover:bg-slate-800"
                >
                  {exportingFmt === fmt ? `Exporting ${fmt.toUpperCase()}...` : `Export ${fmt.toUpperCase()}`}
                </button>
              ))}
            </>
          )}
        </div>
      </div>

      {exportError && (
        <div className="rounded-xl border border-rose-300 bg-rose-50 p-3 text-xs text-rose-800 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-300">
          Export error: {exportError}
        </div>
      )}

      {isRunning && (
        <div className="rounded-xl border border-sky-200 bg-sky-50 p-4 dark:border-sky-900 dark:bg-sky-950/30">
          <div className="mb-2 flex justify-between text-xs font-medium">
            <span>Executing Core Engine stage: {audit.current_stage}</span>
            <span>{audit.progress_pct.toFixed(0)}%</span>
          </div>
          <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
            <div
              className="h-full bg-sky-600 transition-all"
              style={{ width: `${Math.min(100, Math.max(5, audit.progress_pct))}%` }}
            />
          </div>
        </div>
      )}

      {audit.error_message && (
        <div className="rounded-xl border border-rose-300 bg-rose-50 p-4 text-sm text-rose-800 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-300">
          Error: {audit.error_message}
        </div>
      )}

      {report && ex && (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
              <div className="flex items-center text-xs text-slate-500">
                <span>Model Health Score</span>
                <InfoTooltip text="Weighted 0–100 summary score computed strictly from dimensions with real audit evidence." />
              </div>
              <div className="mt-1 text-3xl font-semibold text-sky-600 dark:text-sky-400">
                {ex.overall_health_score !== null
                  ? `${ex.overall_health_score.toFixed(1)}/100`
                  : "INCONCLUSIVE"}
              </div>
              <div className="mt-1 text-xs text-slate-500">
                Coverage: {(ex.score_coverage * 100).toFixed(0)}% ({ex.evaluated_dimension_count}/
                {ex.total_dimension_count} dims)
              </div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
              <div className="text-xs text-slate-500">Domain / Task</div>
              <div className="mt-1 text-base font-semibold">
                {ex.domain ?? audit.domain} / {ex.task_type}
              </div>
              <div className="mt-1 text-xs text-slate-500">Framework: {ex.framework}</div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
              <div className="text-xs text-slate-500">Findings (Critical / Total)</div>
              <div className="mt-1 text-2xl font-semibold">
                {ex.critical_findings_count} / {ex.total_findings_count}
              </div>
              <div className="mt-1 text-xs text-slate-500">
                Recommendations: {ex.recommendation_count}
              </div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
              <div className="flex items-center text-xs text-slate-500">
                <span>Deployment Readiness</span>
                <InfoTooltip text="Go/No-Go assessment combining accuracy, robustness, latency, and operational risks." />
              </div>
              <div className="mt-1 text-sm font-semibold">{ex.deployment_readiness}</div>
              <p className="mt-1 text-xs text-slate-500">{ex.plain_language_summary}</p>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <div className="mb-3 flex items-center gap-1">
              <h3 className="text-base font-semibold">6-Dimension Health Breakdown</h3>
              <InfoTooltip text="Shows each individual audit pillar. Unavailable dimensions are never replaced with synthetic scores." />
            </div>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
              {Object.entries(report.health.dimensions ?? {}).map(([dim, info]) => (
                <div
                  key={dim}
                  className="rounded-lg border border-slate-100 p-3 dark:border-slate-800"
                >
                  <div className="flex items-center justify-between text-xs font-medium uppercase text-slate-500">
                    <span>{dim.replace(/_/g, " ")}</span>
                    {info.status && <StatusBadge value={info.status} />}
                  </div>
                  <div className="mt-1 text-xl font-semibold">
                    {info.available && info.score !== null
                      ? `${info.score.toFixed(1)}/100`
                      : "Unavailable"}
                  </div>
                  <div className="mt-1 text-xs text-slate-500">
                    {info.unavailable_reason ?? info.explanation ?? ""}
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            {report.performance.available && report.performance.metrics && (
              <div className="min-w-0 rounded-xl border border-slate-200 bg-white p-4 sm:p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
                <h3 className="mb-3 text-base font-semibold">Evaluation Metrics</h3>
                <div className="grid grid-cols-1 gap-2 text-sm sm:grid-cols-2">
                  {Object.entries(report.performance.metrics).map(([k, v]) => (
                    <div
                      key={k}
                      className="flex items-center justify-between gap-2 rounded-lg bg-slate-50 px-3 py-2 dark:bg-slate-800/60"
                    >
                      <span className="truncate text-slate-600 dark:text-slate-300">{k}</span>
                      <span className="shrink-0 font-mono font-semibold">{Number(v).toFixed(4)}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {report.performance.confusion_matrix && (
              <div className="min-w-0 rounded-xl border border-slate-200 bg-white p-4 sm:p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
                <h3 className="mb-3 text-base font-semibold">Confusion Matrix</h3>
                <div className="overflow-x-auto">
                  <table className="w-full min-w-[260px] border-collapse text-center text-xs">
                  <thead>
                    <tr>
                      <th className="p-2" />
                      {report.performance.confusion_matrix.labels.map((lbl) => (
                        <th key={String(lbl)} className="border p-2 dark:border-slate-700">
                          Pred {String(lbl)}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {report.performance.confusion_matrix.matrix.map((row, rIdx) => (
                      <tr key={rIdx}>
                        <th className="border p-2 dark:border-slate-700">
                          True {String(report.performance.confusion_matrix?.labels[rIdx] ?? rIdx)}
                        </th>
                        {row.map((val, cIdx) => (
                          <td key={cIdx} className="border p-2 font-mono dark:border-slate-700">
                            {val}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            {rocChart && toPoints(rocChart).length > 0 && (
              <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
                <h3 className="mb-3 text-base font-semibold">{rocChart.title}</h3>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={toPoints(rocChart)}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="x" />
                      <YAxis domain={[0, 1]} />
                      <Tooltip />
                      <Line type="monotone" dataKey="y" stroke="#0284c7" dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}

            {prChart && toPoints(prChart).length > 0 && (
              <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
                <h3 className="mb-3 text-base font-semibold">{prChart.title}</h3>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={toPoints(prChart)}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="x" />
                      <YAxis domain={[0, 1]} />
                      <Tooltip />
                      <Line type="monotone" dataKey="y" stroke="#0d9488" dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}

            {lcChart && toPoints(lcChart).length > 0 && (
              <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
                <h3 className="mb-3 text-base font-semibold">{lcChart.title}</h3>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={toPoints(lcChart)}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="train_size" />
                      <YAxis />
                      <Tooltip />
                      <Line type="monotone" dataKey="train_score" stroke="#0284c7" />
                      <Line type="monotone" dataKey="validation_score" stroke="#f59e0b" />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}

            {report.explainability.available &&
              (report.explainability.feature_importances?.length ?? 0) > 0 && (
                <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
                  <h3 className="mb-3 text-base font-semibold">
                    Explainability ({report.explainability.primary_method})
                  </h3>
                  <div className="h-56">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={report.explainability.feature_importances}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="feature" />
                        <YAxis />
                        <Tooltip />
                        <Bar dataKey="importance" fill="#0284c7" />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-xl border border-slate-200 bg-white p-4 text-sm shadow-sm dark:border-slate-800 dark:bg-slate-900">
              <div className="font-semibold">Data Quality</div>
              <div className="mt-1 text-slate-600 dark:text-slate-300">
                {report.data_quality.available
                  ? `Score: ${
                      typeof report.data_quality.overall_score === "number"
                        ? report.data_quality.overall_score.toFixed(1)
                        : "N/A"
                    } | Leakage findings: ${
                      report.data_quality.leakage_findings?.length ?? 0
                    }`
                  : report.data_quality.reason ?? "Unavailable"}
              </div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-4 text-sm shadow-sm dark:border-slate-800 dark:bg-slate-900">
              <div className="font-semibold">Generalization</div>
              <div className="mt-1 text-slate-600 dark:text-slate-300">
                {report.generalization.available
                  ? `Diagnosis: ${report.generalization.diagnosis} (gap=${
                      typeof report.generalization.generalization_gap === "number"
                        ? report.generalization.generalization_gap.toFixed(4)
                        : String(report.generalization.generalization_gap ?? "N/A")
                    })`
                  : report.generalization.reason ?? "Unavailable (requires train/test split)"}
              </div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-4 text-sm shadow-sm dark:border-slate-800 dark:bg-slate-900">
              <div className="font-semibold">Robustness &amp; Drift</div>
              <div className="mt-1 text-slate-600 dark:text-slate-300">
                {(() => {
                  const robustnessScore =
                    report.robustness.overall_score ??
                    (report.robustness as { score?: { overall_score?: number | null } }).score
                      ?.overall_score ??
                    report.health?.dimensions?.robustness?.score ??
                    null;
                  const robustnessText =
                    report.robustness.available && typeof robustnessScore === "number"
                      ? `${robustnessScore.toFixed(1)}/100`
                      : report.robustness.available
                        ? "Evaluated"
                        : "Unavailable";
                  const driftText = report.drift.available
                    ? `${report.drift.drifted_feature_count ?? 0}/${
                        report.drift.tested_feature_count ?? 0
                      } drifted`
                    : "No split";
                  return `Robustness: ${robustnessText} | Drift: ${driftText}`;
                })()}
              </div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-4 text-sm shadow-sm dark:border-slate-800 dark:bg-slate-900">
              <div className="font-semibold">Deployment Readiness</div>
              <div className="mt-1 text-slate-600 dark:text-slate-300">
                {report.deployment.available
                  ? `${report.deployment.readiness_status} | P95=${
                      typeof report.deployment.p95_latency_ms === "number"
                        ? report.deployment.p95_latency_ms.toFixed(2)
                        : String(report.deployment.p95_latency_ms ?? "N/A")
                    }ms`
                  : report.deployment.reason ?? "Not evaluated"}
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <h3 className="mb-3 text-base font-semibold">Improvement Recommendations</h3>
            {(report.advisor.recommendations?.length ?? 0) === 0 ? (
              <p className="text-sm text-slate-500">No improvement recommendations flagged.</p>
            ) : (
              <div className="space-y-3">
                {report.advisor.recommendations?.map((rec, idx) => (
                  <div
                    key={`${rec.title}-${idx}`}
                    className="rounded-lg border border-slate-100 p-3 text-sm dark:border-slate-800"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-medium">{rec.title}</span>
                      <StatusBadge value={rec.priority} />
                    </div>
                    {rec.suggested_action && (
                      <p className="mt-1 text-xs text-slate-600 dark:text-slate-300">
                        Action: {rec.suggested_action}
                      </p>
                    )}
                    {rec.expected_benefit && (
                      <p className="mt-0.5 text-xs text-slate-500">Benefit: {rec.expected_benefit}</p>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>

          {report.data_preparation?.available && (
            <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-base font-semibold">
                  Data Preparation &amp; Compatibility Provenance
                </h3>
                <span className="text-xs text-slate-500">
                  Mode: {String(report.data_preparation.config?.mode ?? "assisted")} · Seed:{" "}
                  {report.data_preparation.random_seed ?? 42}
                </span>
              </div>
              <div className="mt-3 grid grid-cols-1 gap-3 text-xs sm:grid-cols-4">
                <div className="rounded-lg bg-slate-50 p-3 dark:bg-slate-800/50">
                  <div className="text-slate-500">Rows (Before -&gt; After)</div>
                  <div className="mt-1 font-semibold">
                    {report.data_preparation.original_summary?.row_count ?? "?"} -&gt;{" "}
                    {report.data_preparation.prepared_summary?.row_count ?? "?"}
                  </div>
                </div>
                <div className="rounded-lg bg-slate-50 p-3 dark:bg-slate-800/50">
                  <div className="text-slate-500">Missing Cells</div>
                  <div className="mt-1 font-semibold">
                    {report.data_preparation.original_summary?.missing_cell_count ?? 0} -&gt;{" "}
                    {report.data_preparation.prepared_summary?.missing_cell_count ?? 0}
                  </div>
                </div>
                <div className="rounded-lg bg-slate-50 p-3 dark:bg-slate-800/50">
                  <div className="text-slate-500">Data Health Score</div>
                  <div className="mt-1 font-semibold">
                    {report.data_preparation.original_summary?.data_quality_score?.toFixed(1) ?? "N/A"}{" "}
                    -&gt;{" "}
                    {report.data_preparation.prepared_summary?.data_quality_score?.toFixed(1) ?? "N/A"}
                  </div>
                </div>
                <div className="rounded-lg bg-slate-50 p-3 dark:bg-slate-800/50">
                  <div className="text-slate-500">Approved Steps</div>
                  <div className="mt-1 font-semibold">
                    {(report.data_preparation.approved_step_ids ?? []).length} applied
                  </div>
                </div>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
};
