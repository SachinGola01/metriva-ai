import React, { useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Calendar,
  CheckCircle2,
  Clock,
  Cpu,
  Download,
  FileBarChart2,
  Gauge,
  Info,
  Lightbulb,
  Shield,
  ShieldAlert,
  Sparkles,
  Target,
  TrendingUp,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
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
  audits?: WebAuditRecord[];
  onCancel: (auditId: string) => void;
  demoMode: boolean;
}

const CHART_PALETTE = ["#2563eb", "#7c3aed", "#10b981", "#f59e0b", "#06b6d4", "#6366f1"];

function barSeriesFromChart(chart?: ChartSpec): Array<Record<string, string | number | null>> {
  if (!chart || chart.status !== "available") return [];
  const labels = chart.labels ?? [];
  const firstSeries = chart.series?.[0];
  const values = firstSeries?.values ?? [];
  const proportions = Array.isArray(chart.metadata?.proportions)
    ? (chart.metadata?.proportions as number[])
    : null;
  return labels.map((lbl, idx) => ({
    name: String(lbl),
    value: typeof values[idx] === "number" ? Number(values[idx]) : 0,
    ...(proportions && typeof proportions[idx] === "number"
      ? { proportionPct: Number((proportions[idx] * 100).toFixed(1)) }
      : {}),
  }));
}

function xySeriesFromChart(chart?: ChartSpec): Array<Record<string, number>> {
  if (!chart || chart.status !== "available") return [];
  const first = chart.series?.[0];
  if (first?.x && first?.y) {
    return first.x.map((xVal, idx) => ({
      x: Number(xVal),
      y: typeof first.y?.[idx] === "number" ? Number(first.y[idx]) : 0,
    }));
  }
  const legacyPts = chart.data?.points;
  return Array.isArray(legacyPts) ? (legacyPts as Array<Record<string, number>>) : [];
}

function learningCurveSeries(chart?: ChartSpec): Array<Record<string, number>> {
  if (!chart || chart.status !== "available" || !chart.series?.length) return [];
  const trainSeries = chart.series[0];
  const valSeries = chart.series[1];
  if (trainSeries?.x && trainSeries?.y) {
    return trainSeries.x.map((sz, idx) => ({
      train_size: Number(sz),
      train_score: typeof trainSeries.y?.[idx] === "number" ? Number(trainSeries.y[idx]) : 0,
      validation_score: typeof valSeries?.y?.[idx] === "number" ? Number(valSeries.y[idx]) : 0,
    }));
  }
  const legacyPts = chart.data?.points;
  return Array.isArray(legacyPts) ? (legacyPts as Array<Record<string, number>>) : [];
}

function normalizeDeploymentStatus(raw?: string | null): "READY" | "READY WITH WARNINGS" | "NOT READY" | "INCONCLUSIVE" {
  const low = (raw ?? "").trim().toLowerCase();
  if (low === "ready" || low.startsWith("ready (")) return "READY";
  if (low.includes("ready_with_warnings") || low.includes("ready with warnings") || low.includes("caution") || low.includes("conditional")) {
    return "READY WITH WARNINGS";
  }
  if (low.includes("not_ready") || low.includes("not ready")) return "NOT READY";
  return "INCONCLUSIVE";
}

function formatAuditTimestamp(iso?: string | null): string {
  const target = iso ? new Date(iso) : null;
  if (!target || Number.isNaN(target.getTime())) return "Recently audited";
  return target.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function severityDotClass(sev?: string): string {
  const s = (sev ?? "").toLowerCase();
  if (s === "critical" || s === "high") return "bg-rose-500";
  if (s === "medium") return "bg-amber-500";
  if (s === "low") return "bg-sky-500";
  return "bg-indigo-500";
}

const PRIORITY_RANK: Record<string, number> = {
  critical: 0,
  high: 1,
  medium: 2,
  low: 3,
  informational: 4,
};

export const AuditResultsPage: React.FC<Props> = ({ audit, audits = [], onCancel, demoMode }) => {
  const [exportError, setExportError] = useState<string | null>(null);
  const [exportingFmt, setExportingFmt] = useState<string | null>(null);
  const [downloadMenuOpen, setDownloadMenuOpen] = useState(false);

  const historySeries = useMemo(() => {
    if (!audit) return [];
    const matching = audits
      .filter(
        (a) =>
          a.model_name === audit.model_name &&
          (a.status === "completed" || a.status === "completed_with_warnings") &&
          a.report_payload,
      )
      .slice()
      .sort(
        (a, b) =>
          new Date(a.completed_at ?? a.created_at).getTime() -
          new Date(b.completed_at ?? b.created_at).getTime(),
      );

    return matching.map((item, idx) => {
      const m = item.report_payload?.performance?.metrics ?? {};
      return {
        run: `Run ${idx + 1}`,
        health: item.report_payload?.executive_summary?.overall_health_score ?? item.health_score ?? null,
        accuracy: typeof m.accuracy === "number" ? Number((m.accuracy * 100).toFixed(2)) : null,
        precision:
          typeof (m.precision ?? m.precision_macro) === "number"
            ? Number(((m.precision ?? m.precision_macro) * 100).toFixed(2))
            : null,
        recall:
          typeof (m.recall ?? m.recall_macro) === "number"
            ? Number(((m.recall ?? m.recall_macro) * 100).toFixed(2))
            : null,
        f1:
          typeof (m.f1 ?? m.f1_macro) === "number"
            ? Number(((m.f1 ?? m.f1_macro) * 100).toFixed(2))
            : null,
      };
    });
  }, [audit, audits]);

  if (!audit) {
    return (
      <div className="rounded-2xl border border-slate-200 bg-white p-10 text-center text-sm text-slate-500 shadow-card dark:border-slate-800 dark:bg-slate-900">
        Select an audit from Dashboard or Audit History, or start a new audit to inspect results.
      </div>
    );
  }

  const handleExport = async (fmt: "html" | "json" | "pdf" | "csv") => {
    setExportError(null);
    setExportingFmt(fmt);
    setDownloadMenuOpen(false);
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
  const findChartAny = (id: string): ChartSpec | undefined =>
    report?.visualizations?.find((c) => c.chart_id === id);

  const metricsMap = report?.performance?.available ? report.performance.metrics ?? {} : {};
  const isUnlabelled =
    report?.performance?.audit_mode === "unlabelled" ||
    (!report?.performance?.available && Boolean(report?.performance?.inference_diagnostics));

  const accuracyVal = typeof metricsMap.accuracy === "number" ? metricsMap.accuracy : null;
  const precisionVal =
    typeof (metricsMap.precision ?? metricsMap.precision_macro) === "number"
      ? Number(metricsMap.precision ?? metricsMap.precision_macro)
      : null;
  const f1Val =
    typeof (metricsMap.f1 ?? metricsMap.f1_macro ?? metricsMap.f1_weighted) === "number"
      ? Number(metricsMap.f1 ?? metricsMap.f1_macro ?? metricsMap.f1_weighted)
      : null;
  const r2Val = typeof metricsMap.r2 === "number" ? metricsMap.r2 : null;
  const rmseVal = typeof metricsMap.rmse === "number" ? metricsMap.rmse : null;

  const depMeanLatency =
    report?.deployment?.mean_latency_ms ??
    report?.deployment?.single_sample_latency?.mean_ms ??
    report?.deployment?.batch_latency?.mean_ms ??
    null;
  const depP95Latency =
    report?.deployment?.p95_latency_ms ??
    report?.deployment?.single_sample_latency?.p95_ms ??
    report?.deployment?.batch_latency?.p95_ms ??
    null;
  const depThroughput =
    report?.deployment?.throughput_samples_per_sec ??
    report?.deployment?.batch_throughput_samples_per_sec ??
    null;
  const depMemoryMb =
    report?.deployment?.memory_mb ??
    report?.deployment?.resources?.process_rss_mb ??
    (typeof report?.deployment?.resources?.tracemalloc_peak_kb === "number"
      ? report.deployment.resources.tracemalloc_peak_kb / 1024
      : null);
  const depArtifactMb =
    report?.deployment?.artifact_size_mb ?? report?.deployment?.resources?.artifact_size_mb ?? null;

  const dataHealthScore =
    report?.data_quality?.available && typeof report.data_quality.overall_score === "number"
      ? report.data_quality.overall_score
      : null;
  const robustnessScore =
    report?.robustness?.available &&
    typeof (report.robustness.robustness_score ?? report.robustness.overall_score ?? report.robustness.prediction_stability_score) === "number"
      ? Number(report.robustness.robustness_score ?? report.robustness.overall_score ?? report.robustness.prediction_stability_score)
      : null;

  const readinessCategory = normalizeDeploymentStatus(
    report?.deployment?.readiness_status ?? ex?.deployment_readiness,
  );
  const readinessReason =
    report?.deployment?.diagnosis_rationale ??
    (report?.deployment?.available ? ex?.plain_language_summary : report?.deployment?.reason) ??
    ex?.plain_language_summary ??
    "Run deployment assessment to verify production latency and environment constraints.";

  const metricsChartData = !report?.performance?.available
    ? []
    : barSeriesFromChart(findChart("metrics_comparison")).length
      ? barSeriesFromChart(findChart("metrics_comparison"))
      : Object.entries(metricsMap).map(([k, v]) => ({ name: k, value: Number(v) }));

  const predDistData = (() => {
    const specData = barSeriesFromChart(findChart("prediction_distribution"));
    if (specData.length > 0) return specData;
    const counts = report?.performance?.inference_diagnostics?.prediction_distribution?.counts ?? [];
    return counts.map((c) => ({
      name: String(c.label),
      value: c.count,
      proportionPct: Number((c.proportion * 100).toFixed(1)),
    }));
  })();

  const confDistData = (() => {
    const specData = barSeriesFromChart(findChart("confidence_distribution"));
    if (specData.length > 0) return specData;
    const bins = report?.performance?.inference_diagnostics?.confidence_distribution?.bins ?? [];
    return bins.map((b) => ({
      name: b.range,
      value: b.count,
      proportionPct: Number((b.proportion * 100).toFixed(1)),
    }));
  })();

  const dqOverviewData = (() => {
    const specData = barSeriesFromChart(findChart("data_quality_overview"));
    if (specData.length > 0) return specData;
    if (!report?.data_quality?.available) return [];
    const missPct = Number((report.data_quality.missing_values?.overall_missing_pct ?? 0) * 100);
    const dupPct = Number((report.data_quality.duplicates?.duplicate_row_pct ?? 0) * 100);
    const outPct = Number((report.data_quality.outliers?.overall_outlier_pct ?? 0) * 100);
    return [
      { name: "Missing %", value: Number(missPct.toFixed(2)) },
      { name: "Duplicates %", value: Number(dupPct.toFixed(2)) },
      { name: "Outliers %", value: Number(outPct.toFixed(2)) },
    ];
  })();

  const featureImpData = (() => {
    const specData = barSeriesFromChart(findChart("feature_importance"));
    if (specData.length > 0) return specData;
    const list =
      report?.explainability?.global_importances ?? report?.explainability?.feature_importances ?? [];
    return list.slice(0, 10).map((item) => ({ name: item.feature, value: Number(item.importance) }));
  })();

  const robustnessData = (() => {
    const specData = barSeriesFromChart(findChart("robustness_perturbation"));
    if (specData.length > 0) return specData;
    const scenarios = report?.robustness?.scenarios ?? [];
    return scenarios
      .filter((s) => s.applied && typeof s.scenario_score === "number")
      .slice(0, 10)
      .map((s) => ({
        name: `${String(s.strategy)} (${String(s.intensity)})`,
        value: Number(s.scenario_score),
      }));
  })();

  const latencyChartData = (() => {
    const specData = barSeriesFromChart(findChart("prediction_latency"));
    if (specData.length > 0) return specData;
    const rows: Array<{ name: string; value: number }> = [];
    if (typeof depMeanLatency === "number") rows.push({ name: "Mean (ms)", value: Number(depMeanLatency.toFixed(2)) });
    if (typeof depP95Latency === "number") rows.push({ name: "P95 (ms)", value: Number(depP95Latency.toFixed(2)) });
    if (typeof report?.deployment?.p99_latency_ms === "number") {
      rows.push({ name: "P99 (ms)", value: Number(report.deployment.p99_latency_ms.toFixed(2)) });
    }
    return rows;
  })();

  const rocPoints = xySeriesFromChart(findChart("roc_curve"));
  const prPoints = xySeriesFromChart(findChart("pr_curve"));
  const lcPoints = learningCurveSeries(findChart("learning_curves"));

  const keyInsights = [
    ...(report?.advisor?.issues ?? []).map((iss) => ({
      title: iss.title,
      detail: iss.observed_evidence?.[0]?.summary || iss.description || "",
      severity: iss.severity,
    })),
    ...(report?.deployment?.bottleneck_findings ?? []).map((b) => ({
      title: b.title || "Deployment Bottleneck",
      detail: b.description || "",
      severity: b.severity || "medium",
    })),
  ];

  const sortedRecommendations = [...(report?.advisor?.recommendations ?? [])].sort(
    (a, b) =>
      (PRIORITY_RANK[a.priority.toLowerCase()] ?? 9) - (PRIORITY_RANK[b.priority.toLowerCase()] ?? 9),
  );

  const cmMatrix = report?.performance?.confusion_matrix;
  const cmMax = cmMatrix
    ? Math.max(1, ...cmMatrix.matrix.flatMap((row) => row.map((v) => Number(v))))
    : 1;

  const healthSparkline = historySeries
    .filter((pt) => typeof pt.health === "number")
    .map((pt) => ({ run: pt.run, v: pt.health as number }));

  return (
    <div className="space-y-6">
      {/* Header matching Reference Image 1 */}
      <div className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-card dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-start gap-3.5 min-w-0">
            <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-2xl bg-gradient-to-br from-cyan-500 via-blue-600 to-violet-600 text-white shadow-glow">
              <BarChart3 className="h-6 w-6" />
            </div>
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-xl font-bold tracking-tight text-slate-900 dark:text-white">
                  Model Audit Results
                </h2>
                <StatusBadge value={audit.status} />
                <StatusBadge value={audit.execution_mode} />
                {report && <StatusBadge value={isUnlabelled ? "unlabelled" : "labelled"} />}
              </div>
              <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-slate-500">
                <span className="font-semibold text-slate-700 dark:text-slate-200">
                  {audit.model_name}
                </span>
                <span>·</span>
                <span>Dataset: {audit.dataset_name ?? "N/A"}</span>
                {ex && (
                  <>
                    <span>·</span>
                    <span>
                      {ex.domain ?? audit.domain} / {ex.task_type} ({ex.framework})
                    </span>
                  </>
                )}
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs text-slate-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300">
              <Calendar className="h-3.5 w-3.5 text-blue-600" />
              <span>Tested on: {formatAuditTimestamp(audit.completed_at ?? audit.created_at)}</span>
            </div>

            {isRunning && !demoMode && (
              <button
                type="button"
                onClick={() => onCancel(audit.audit_id)}
                className="rounded-xl bg-rose-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-rose-700"
              >
                Cancel Audit
              </button>
            )}

            {report && !demoMode && (
              <div className="relative flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setDownloadMenuOpen((prev) => !prev)}
                  disabled={exportingFmt !== null}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-blue-600 to-violet-600 px-4 py-2 text-xs font-semibold text-white shadow-glow hover:opacity-95 disabled:opacity-50"
                >
                  <Download className="h-3.5 w-3.5" />
                  {exportingFmt ? `Exporting ${exportingFmt.toUpperCase()}...` : "Download Report"}
                </button>
                {(["html", "pdf", "json", "csv"] as const).map((fmt) => (
                  <button
                    key={fmt}
                    type="button"
                    disabled={exportingFmt !== null}
                    onClick={() => handleExport(fmt)}
                    className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
                  >
                    Export {fmt.toUpperCase()}
                  </button>
                ))}
                {downloadMenuOpen && (
                  <div className="absolute right-0 top-10 z-20 w-44 rounded-xl border border-slate-200 bg-white p-1.5 shadow-lg dark:border-slate-700 dark:bg-slate-900">
                    {(["html", "pdf", "json", "csv"] as const).map((fmt) => (
                      <button
                        key={`menu-${fmt}`}
                        type="button"
                        onClick={() => handleExport(fmt)}
                        className="flex w-full items-center justify-between rounded-lg px-3 py-1.5 text-left text-xs font-medium text-slate-700 hover:bg-slate-100 dark:text-slate-200 dark:hover:bg-slate-800"
                      >
                        <span>Download {fmt.toUpperCase()}</span>
                        <span className="text-[10px] text-slate-400">.{fmt}</span>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
        <div className="mt-2 break-all text-[11px] text-slate-400">
          Audit ID: <code>{audit.audit_id}</code> · Stage: {audit.current_stage} (
          {audit.progress_pct.toFixed(0)}%)
        </div>
      </div>

      {exportError && (
        <div className="rounded-xl border border-rose-300 bg-rose-50 p-3 text-xs text-rose-800 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-300">
          Export error: {exportError}
        </div>
      )}

      {isRunning && (
        <div className="rounded-2xl border border-sky-200 bg-sky-50 p-4 dark:border-sky-900 dark:bg-sky-950/30">
          <div className="mb-2 flex justify-between text-xs font-medium">
            <span>Executing Core Engine stage: {audit.current_stage}</span>
            <span>{audit.progress_pct.toFixed(0)}%</span>
          </div>
          <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
            <div
              className="h-full bg-gradient-to-r from-cyan-500 via-blue-600 to-violet-600 transition-all"
              style={{ width: `${Math.min(100, Math.max(5, audit.progress_pct))}%` }}
            />
          </div>
        </div>
      )}

      {audit.error_message && (
        <div className="rounded-2xl border border-rose-300 bg-rose-50 p-4 text-sm text-rose-800 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-300">
          Error: {audit.error_message}
        </div>
      )}

      {report && ex && (
        <>
          {/* Mode B Honest Banner */}
          {isUnlabelled && (
            <div className="flex items-start gap-3 rounded-2xl border border-cyan-200 bg-cyan-50/75 p-4 text-xs text-cyan-950 dark:border-cyan-900 dark:bg-cyan-950/30 dark:text-cyan-200">
              <Info className="mt-0.5 h-4 w-4 shrink-0 text-cyan-600" />
              <div>
                <div className="font-semibold">
                  Mode B — Unlabelled Model Audit (No Ground-Truth Target Supplied)
                </div>
                <p className="mt-0.5 leading-relaxed">
                  {report.performance.reason ??
                    "Supervised metrics (accuracy, precision, recall, F1, ROC-AUC, confusion matrix) are omitted because target labels were not provided. Prediction distribution, confidence scores, data quality, perturbation stability, feature importance, and inference benchmarks are measured cleanly."}
                </p>
              </div>
            </div>
          )}

          {/* Top Dynamic Metric Cards */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-5">
            {/* 1. Overall Model Health Score */}
            <div className="rounded-2xl border border-emerald-200/80 bg-gradient-to-br from-emerald-50 via-teal-50/60 to-white p-4 shadow-card dark:border-emerald-900/60 dark:from-emerald-950/30 dark:to-slate-900">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-emerald-500 text-white">
                    <CheckCircle2 className="h-5 w-5" />
                  </div>
                  <span className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                    Overall Health Score
                  </span>
                </div>
                <InfoTooltip text="Weighted 0–100 ModelHealthEngine score calculated strictly across measured dimensions." />
              </div>
              <div className="mt-3 flex items-baseline gap-1.5">
                <span className="text-3xl font-bold tabular-nums text-slate-900 dark:text-white">
                  {ex.overall_health_score !== null ? ex.overall_health_score.toFixed(1) : "INCONCLUSIVE"}
                </span>
                {ex.overall_health_score !== null && <span className="text-sm font-medium text-slate-500">/ 100</span>}
              </div>
              <div className="mt-1.5 flex items-center justify-between text-xs">
                <StatusBadge value={ex.health_status} />
                <span className="text-slate-500">
                  {(ex.score_coverage * 100).toFixed(0)}% ({ex.evaluated_dimension_count}/{ex.total_dimension_count})
                </span>
              </div>
              {healthSparkline.length >= 2 && (
                <div className="mt-2 h-8">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={healthSparkline}>
                      <Line type="monotone" dataKey="v" stroke="#10b981" strokeWidth={2} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>

            {/* 2. Accuracy (labelled only) */}
            {accuracyVal !== null && (
              <div className="rounded-2xl border border-rose-200/80 bg-gradient-to-br from-rose-50 via-pink-50/50 to-white p-4 shadow-card dark:border-rose-900/60 dark:from-rose-950/30 dark:to-slate-900">
                <div className="flex items-center gap-2">
                  <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-blue-100 text-blue-600 dark:bg-blue-950 dark:text-blue-300">
                    <Target className="h-5 w-5" />
                  </div>
                  <span className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                    Accuracy
                  </span>
                </div>
                <div className="mt-3 text-3xl font-bold tabular-nums text-slate-900 dark:text-white">
                  {(accuracyVal * 100).toFixed(2)}%
                </div>
                <div className="mt-1.5 text-xs text-slate-500">
                  Evaluated on {report.performance.sample_count ?? "?"} labelled samples
                </div>
              </div>
            )}

            {/* 3. Precision (labelled only) */}
            {precisionVal !== null && (
              <div className="rounded-2xl border border-violet-200/80 bg-gradient-to-br from-indigo-50 via-violet-50/50 to-white p-4 shadow-card dark:border-violet-900/60 dark:from-violet-950/30 dark:to-slate-900">
                <div className="flex items-center gap-2">
                  <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-violet-100 text-violet-600 dark:bg-violet-950 dark:text-violet-300">
                    <BarChart3 className="h-5 w-5" />
                  </div>
                  <span className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                    Precision
                  </span>
                </div>
                <div className="mt-3 text-3xl font-bold tabular-nums text-slate-900 dark:text-white">
                  {(precisionVal * 100).toFixed(2)}%
                </div>
                <div className="mt-1.5 text-xs text-slate-500">Positive predictive precision</div>
              </div>
            )}

            {/* 4. F1-Score (labelled only) */}
            {f1Val !== null && (
              <div className="rounded-2xl border border-amber-200/80 bg-gradient-to-br from-amber-50 via-orange-50/50 to-white p-4 shadow-card dark:border-amber-900/60 dark:from-amber-950/30 dark:to-slate-900">
                <div className="flex items-center gap-2">
                  <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-amber-100 text-amber-600 dark:bg-amber-950 dark:text-amber-300">
                    <Sparkles className="h-5 w-5" />
                  </div>
                  <span className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                    F1-Score
                  </span>
                </div>
                <div className="mt-3 text-3xl font-bold tabular-nums text-slate-900 dark:text-white">
                  {(f1Val * 100).toFixed(2)}%
                </div>
                <div className="mt-1.5 text-xs text-slate-500">Harmonic precision-recall mean</div>
              </div>
            )}

            {/* Regression KPIs when regression audit */}
            {r2Val !== null && accuracyVal === null && (
              <div className="rounded-2xl border border-blue-200/80 bg-gradient-to-br from-blue-50 to-white p-4 shadow-card dark:border-blue-900/60 dark:from-blue-950/30 dark:to-slate-900">
                <div className="flex items-center gap-2">
                  <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-blue-100 text-blue-600">
                    <TrendingUp className="h-5 w-5" />
                  </div>
                  <span className="text-xs font-semibold text-slate-600 dark:text-slate-300">R² Score</span>
                </div>
                <div className="mt-3 text-3xl font-bold tabular-nums text-slate-900 dark:text-white">
                  {r2Val.toFixed(4)}
                </div>
                <div className="mt-1.5 text-xs text-slate-500">Explained variance fit</div>
              </div>
            )}

            {rmseVal !== null && precisionVal === null && (
              <div className="rounded-2xl border border-violet-200/80 bg-gradient-to-br from-violet-50 to-white p-4 shadow-card dark:border-violet-900/60 dark:from-violet-950/30 dark:to-slate-900">
                <div className="flex items-center gap-2">
                  <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-violet-100 text-violet-600">
                    <Activity className="h-5 w-5" />
                  </div>
                  <span className="text-xs font-semibold text-slate-600 dark:text-slate-300">RMSE</span>
                </div>
                <div className="mt-3 text-3xl font-bold tabular-nums text-slate-900 dark:text-white">
                  {rmseVal.toFixed(4)}
                </div>
                <div className="mt-1.5 text-xs text-slate-500">Root mean squared error</div>
              </div>
            )}

            {/* 5. Inference Time (when measured) */}
            {depMeanLatency !== null && (
              <div className="rounded-2xl border border-cyan-200/80 bg-gradient-to-br from-cyan-50 via-sky-50/50 to-white p-4 shadow-card dark:border-cyan-900/60 dark:from-cyan-950/30 dark:to-slate-900">
                <div className="flex items-center gap-2">
                  <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-cyan-100 text-cyan-700 dark:bg-cyan-950 dark:text-cyan-300">
                    <Clock className="h-5 w-5" />
                  </div>
                  <span className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                    Inference Time
                  </span>
                </div>
                <div className="mt-3 text-3xl font-bold tabular-nums text-slate-900 dark:text-white">
                  {depMeanLatency.toFixed(2)} ms
                </div>
                <div className="mt-1.5 text-xs text-slate-500">
                  {depP95Latency !== null ? `P95: ${depP95Latency.toFixed(2)} ms` : "Single sample mean"}
                </div>
              </div>
            )}

            {/* 6. Data Health Score */}
            {dataHealthScore !== null && (
              <div className="rounded-2xl border border-sky-200/80 bg-gradient-to-br from-sky-50 to-white p-4 shadow-card dark:border-sky-900/60 dark:from-sky-950/30 dark:to-slate-900">
                <div className="flex items-center gap-2">
                  <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-sky-100 text-sky-700 dark:bg-sky-950 dark:text-sky-300">
                    <FileBarChart2 className="h-5 w-5" />
                  </div>
                  <span className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                    Data Health Score
                  </span>
                </div>
                <div className="mt-3 text-3xl font-bold tabular-nums text-slate-900 dark:text-white">
                  {dataHealthScore.toFixed(1)}
                  <span className="ml-1 text-sm font-medium text-slate-500">/ 100</span>
                </div>
                <div className="mt-1.5 text-xs text-slate-500">
                  {report.data_quality.row_count ?? "?"} rows × {report.data_quality.column_count ?? "?"} cols
                </div>
              </div>
            )}

            {/* 7. Robustness Score */}
            {robustnessScore !== null && (
              <div className="rounded-2xl border border-purple-200/80 bg-gradient-to-br from-purple-50 to-white p-4 shadow-card dark:border-purple-900/60 dark:from-purple-950/30 dark:to-slate-900">
                <div className="flex items-center gap-2">
                  <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-purple-100 text-purple-700 dark:bg-purple-950 dark:text-purple-300">
                    <Shield className="h-5 w-5" />
                  </div>
                  <span className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                    Robustness Score
                  </span>
                </div>
                <div className="mt-3 text-3xl font-bold tabular-nums text-slate-900 dark:text-white">
                  {robustnessScore.toFixed(1)}
                  <span className="ml-1 text-sm font-medium text-slate-500">/ 100</span>
                </div>
                <div className="mt-1.5 text-xs text-slate-500">
                  {typeof report.robustness.prediction_stability_score === "number"
                    ? `Stability: ${report.robustness.prediction_stability_score.toFixed(1)}%`
                    : "Perturbation resilience"}
                </div>
              </div>
            )}

            {/* 8. Deployment Readiness */}
            {report.deployment?.available && (
              <div className="rounded-2xl border border-indigo-200/80 bg-gradient-to-br from-slate-50 to-white p-4 shadow-card dark:border-indigo-900/60 dark:from-slate-800/60 dark:to-slate-900">
                <div className="flex items-center gap-2">
                  <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-100 text-indigo-700 dark:bg-indigo-950 dark:text-indigo-300">
                    <Gauge className="h-5 w-5" />
                  </div>
                  <span className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                    Deployment Readiness
                  </span>
                </div>
                <div className="mt-3">
                  <StatusBadge value={readinessCategory} />
                </div>
                <div className="mt-2 text-xs text-slate-500">
                  {typeof report.deployment.readiness_score === "number"
                    ? `Score: ${report.deployment.readiness_score.toFixed(1)}/100`
                    : "Operational check"}
                </div>
              </div>
            )}
          </div>

          {/* Interactive Visualizations Grid */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            {/* 1. Model Performance Trend (real history only) */}
            <div className="min-w-0 rounded-2xl border border-slate-200/80 bg-white p-5 shadow-card dark:border-slate-800 dark:bg-slate-900">
              <div className="mb-3 flex items-center justify-between gap-2">
                <div>
                  <h3 className="text-base font-semibold">Model Performance Trend</h3>
                  <p className="text-xs text-slate-500">
                    Accuracy, Precision, Recall, and F1 across genuine workspace audits
                  </p>
                </div>
                <InfoTooltip text="Plots real completed audits for this model sorted chronologically. Empty when fewer than 2 runs exist." />
              </div>
              {historySeries.length >= 2 &&
              historySeries.some((s) => s.accuracy !== null || s.health !== null) ? (
                <div className="h-60">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={historySeries}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="run" tick={{ fontSize: 11 }} />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      {historySeries.some((s) => s.accuracy !== null) && (
                        <Line type="monotone" dataKey="accuracy" name="Accuracy (%)" stroke="#2563eb" strokeWidth={2} />
                      )}
                      {historySeries.some((s) => s.precision !== null) && (
                        <Line type="monotone" dataKey="precision" name="Precision (%)" stroke="#7c3aed" strokeWidth={2} />
                      )}
                      {historySeries.some((s) => s.recall !== null) && (
                        <Line type="monotone" dataKey="recall" name="Recall (%)" stroke="#06b6d4" strokeWidth={2} />
                      )}
                      {historySeries.some((s) => s.f1 !== null) && (
                        <Line type="monotone" dataKey="f1" name="F1-Score (%)" stroke="#10b981" strokeWidth={2} />
                      )}
                      {!historySeries.some((s) => s.accuracy !== null) && (
                        <Line type="monotone" dataKey="health" name="Health Score" stroke="#2563eb" strokeWidth={2} />
                      )}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="flex h-60 flex-col items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50/70 p-6 text-center text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-800/30">
                  <TrendingUp className="mb-2 h-6 w-6 text-slate-400" />
                  <p className="font-medium text-slate-700 dark:text-slate-300">
                    No Historical Trend Available Yet
                  </p>
                  <p className="mt-1 max-w-sm">
                    At least 2 completed audits for <strong>{audit.model_name}</strong> are needed to chart genuine longitudinal changes. MetrivaAI never generates synthetic trend lines.
                  </p>
                </div>
              )}
            </div>

            {/* 2. Metrics Comparison */}
            <div className="min-w-0 rounded-2xl border border-slate-200/80 bg-white p-5 shadow-card dark:border-slate-800 dark:bg-slate-900">
              <div className="mb-3 flex items-center justify-between gap-2">
                <div>
                  <h3 className="text-base font-semibold">Metrics Comparison</h3>
                  <p className="text-xs text-slate-500">
                    {report.performance.available
                      ? "Evaluated supervised metrics from current dataset"
                      : "Supervised metrics require ground-truth labels"}
                  </p>
                </div>
              </div>
              {metricsChartData.length > 0 ? (
                <div className="h-60">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={metricsChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                      <YAxis tick={{ fontSize: 11 }} />
                      <Tooltip formatter={(val: number) => val.toFixed(4)} />
                      <Bar dataKey="value" radius={[6, 6, 0, 0]}>
                        {metricsChartData.map((_, idx) => (
                          <Cell key={idx} fill={CHART_PALETTE[idx % CHART_PALETTE.length]} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="flex h-60 flex-col items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50/70 p-6 text-center text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-800/30">
                  <Info className="mb-2 h-6 w-6 text-cyan-500" />
                  <p className="font-medium text-slate-700 dark:text-slate-300">
                    Supervised Evaluation Metrics Unavailable
                  </p>
                  <p className="mt-1 max-w-sm">
                    {findChartAny("metrics_comparison")?.unavailable_reason ??
                      "Ground-truth target labels were not supplied. Labelled accuracy, precision, recall, F1, and ROC-AUC cannot be measured on unlabelled inputs."}
                  </p>
                </div>
              )}
            </div>

            {/* 3. Confusion Matrix (labelled classification only) */}
            <div className="min-w-0 rounded-2xl border border-slate-200/80 bg-white p-5 shadow-card dark:border-slate-800 dark:bg-slate-900">
              <div className="mb-3 flex items-center justify-between gap-2">
                <div>
                  <h3 className="text-base font-semibold">Confusion Matrix</h3>
                  <p className="text-xs text-slate-500">True class rows vs predicted class columns</p>
                </div>
              </div>
              {cmMatrix && cmMatrix.matrix.length > 0 ? (
                <div className="overflow-x-auto">
                  <table className="w-full min-w-[260px] border-separate border-spacing-1 text-center text-xs">
                    <thead>
                      <tr>
                        <th className="p-2 text-left text-[11px] text-slate-500">Actual \ Pred</th>
                        {cmMatrix.labels.map((lbl) => (
                          <th key={String(lbl)} className="rounded-lg bg-slate-100 p-2 font-semibold text-slate-700 dark:bg-slate-800 dark:text-slate-200">
                            {String(lbl)}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {cmMatrix.matrix.map((row, rIdx) => (
                        <tr key={rIdx}>
                          <th className="rounded-lg bg-slate-100 p-2 text-left font-semibold text-slate-700 dark:bg-slate-800 dark:text-slate-200">
                            {String(cmMatrix.labels[rIdx] ?? rIdx)}
                          </th>
                          {row.map((val, cIdx) => {
                            const ratio = Number(val) / cmMax;
                            const isHigh = ratio > 0.55;
                            return (
                              <td
                                key={cIdx}
                                style={{
                                  backgroundColor: `rgba(37, 99, 235, ${0.08 + ratio * 0.84})`,
                                }}
                                className={`rounded-lg p-3 font-mono font-bold ${
                                  isHigh ? "text-white" : "text-slate-900 dark:text-slate-100"
                                }`}
                              >
                                {val}
                              </td>
                            );
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="flex h-52 flex-col items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50/70 p-6 text-center text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-800/30">
                  {findChartAny("confusion_matrix")?.unavailable_reason ??
                    "Confusion matrix applies only to labelled classification evaluation."}
                </div>
              )}
            </div>

            {/* 4. Feature Importance */}
            <div className="min-w-0 rounded-2xl border border-slate-200/80 bg-white p-5 shadow-card dark:border-slate-800 dark:bg-slate-900">
              <div className="mb-3 flex items-center justify-between gap-2">
                <div>
                  <h3 className="text-base font-semibold">Feature Importance</h3>
                  <p className="text-xs text-slate-500">
                    {report.explainability.available
                      ? `Method: ${report.explainability.primary_method ?? "model_agnostic"} (${report.explainability.primary_origin ?? "computed"})`
                      : "Explainability output"}
                  </p>
                </div>
              </div>
              {featureImpData.length > 0 ? (
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={featureImpData} layout="vertical" margin={{ left: 20 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis type="number" tick={{ fontSize: 11 }} />
                      <YAxis type="category" dataKey="name" width={95} tick={{ fontSize: 11 }} />
                      <Tooltip formatter={(val: number) => val.toFixed(4)} />
                      <Bar dataKey="value" fill="#2563eb" radius={[0, 6, 6, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="flex h-56 items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50/70 p-6 text-center text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-800/30">
                  {report.explainability.reason ?? "Feature importances unavailable for this model/input."}
                </div>
              )}
            </div>

            {/* 5. Prediction Distribution */}
            <div className="min-w-0 rounded-2xl border border-slate-200/80 bg-white p-5 shadow-card dark:border-slate-800 dark:bg-slate-900">
              <div className="mb-3 flex items-center justify-between gap-2">
                <div>
                  <h3 className="text-base font-semibold">Prediction Distribution</h3>
                  <p className="text-xs text-slate-500">
                    Predicted class counts and output range across evaluated samples
                  </p>
                </div>
              </div>
              {predDistData.length > 0 ? (
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={predDistData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                      <YAxis tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Bar dataKey="value" name="Sample Count" radius={[6, 6, 0, 0]}>
                        {predDistData.map((_, idx) => (
                          <Cell key={idx} fill={CHART_PALETTE[(idx + 4) % CHART_PALETTE.length]} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="flex h-56 items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50/70 p-6 text-center text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-800/30">
                  Prediction distribution was not recorded for this audit.
                </div>
              )}
            </div>

            {/* 6. Confidence Distribution */}
            <div className="min-w-0 rounded-2xl border border-slate-200/80 bg-white p-5 shadow-card dark:border-slate-800 dark:bg-slate-900">
              <div className="mb-3 flex items-center justify-between gap-2">
                <div>
                  <h3 className="text-base font-semibold">Confidence Distribution</h3>
                  <p className="text-xs text-slate-500">
                    {report.performance.inference_diagnostics?.confidence_distribution?.available
                      ? `Mean confidence: ${(
                          (report.performance.inference_diagnostics.confidence_distribution.mean_confidence ?? 0) *
                          100
                        ).toFixed(1)}% · Low confidence (<60%): ${(
                          (report.performance.inference_diagnostics.confidence_distribution.low_confidence_share ?? 0) *
                          100
                        ).toFixed(1)}%`
                      : "Predicted probability histogram"}
                  </p>
                </div>
              </div>
              {confDistData.length > 0 ? (
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={confDistData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                      <YAxis tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Bar dataKey="value" name="Samples" fill="#7c3aed" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="flex h-56 items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50/70 p-6 text-center text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-800/30">
                  {report.performance.inference_diagnostics?.confidence_distribution?.reason ??
                    findChartAny("confidence_distribution")?.unavailable_reason ??
                    "Confidence scores unavailable (model does not expose probability estimates)."}
                </div>
              )}
            </div>

            {/* 7. Data Quality Overview */}
            <div className="min-w-0 rounded-2xl border border-slate-200/80 bg-white p-5 shadow-card dark:border-slate-800 dark:bg-slate-900">
              <div className="mb-3 flex items-center justify-between gap-2">
                <div>
                  <h3 className="text-base font-semibold">Data Quality Overview</h3>
                  <p className="text-xs text-slate-500">
                    Missingness, duplicates, outliers, invalid tokens &amp; Data Health Score
                  </p>
                </div>
                {dataHealthScore !== null && (
                  <span className="rounded-lg bg-cyan-50 px-2.5 py-1 text-xs font-semibold text-cyan-800 dark:bg-cyan-950 dark:text-cyan-200">
                    Score: {dataHealthScore.toFixed(1)}/100
                  </span>
                )}
              </div>
              {dqOverviewData.length > 0 ? (
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={dqOverviewData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                      <Tooltip formatter={(val: number) => `${val.toFixed(2)}%`} />
                      <Bar dataKey="value" name="Rate (%)" fill="#06b6d4" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="flex h-56 items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50/70 p-6 text-center text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-800/30">
                  {report.data_quality.reason ?? "Data quality audit was not executed."}
                </div>
              )}
            </div>

            {/* 8. Robustness Analysis */}
            <div className="min-w-0 rounded-2xl border border-slate-200/80 bg-white p-5 shadow-card dark:border-slate-800 dark:bg-slate-900">
              <div className="mb-3 flex items-center justify-between gap-2">
                <div>
                  <h3 className="text-base font-semibold">Robustness Analysis</h3>
                  <p className="text-xs text-slate-500">
                    {robustnessScore !== null
                      ? `Overall Robustness / Stability: ${robustnessScore.toFixed(1)}/100`
                      : "Baseline vs perturbed stability"}
                  </p>
                </div>
              </div>
              {robustnessData.length > 0 ? (
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={robustnessData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Bar dataKey="value" name="Scenario Score" fill="#6366f1" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="flex h-56 flex-col items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50/70 p-6 text-center text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-800/30">
                  <p className="font-medium text-slate-700 dark:text-slate-300">
                    {typeof report.robustness.prediction_stability_score === "number"
                      ? `Unlabelled Perturbation Stability: ${report.robustness.prediction_stability_score.toFixed(1)}/100`
                      : "Perturbation degradation scenarios unavailable"}
                  </p>
                  <p className="mt-1">
                    {typeof report.robustness.mean_label_flip_rate === "number"
                      ? `Mean prediction flip rate under perturbation: ${(report.robustness.mean_label_flip_rate * 100).toFixed(2)}%`
                      : report.robustness.reason ?? "Requires perturbation or labelled robustness scenarios."}
                  </p>
                </div>
              )}
            </div>

            {/* 9. Inference Performance */}
            <div className="min-w-0 rounded-2xl border border-slate-200/80 bg-white p-5 shadow-card dark:border-slate-800 dark:bg-slate-900 lg:col-span-2">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="text-base font-semibold">Inference Performance &amp; Footprint</h3>
                  <p className="text-xs text-slate-500">
                    Measured single-sample and batch latency, throughput, memory usage, and artifact size
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  {depThroughput !== null && (
                    <span className="rounded-lg bg-blue-50 px-2.5 py-1 font-semibold text-blue-700 dark:bg-blue-950 dark:text-blue-300">
                      Throughput: {depThroughput.toFixed(1)} samples/s
                    </span>
                  )}
                  {depMemoryMb !== null && (
                    <span className="rounded-lg bg-purple-50 px-2.5 py-1 font-semibold text-purple-700 dark:bg-purple-950 dark:text-purple-300">
                      <Cpu className="mr-1 inline h-3 w-3" />
                      Memory: {depMemoryMb.toFixed(1)} MB
                    </span>
                  )}
                  {depArtifactMb !== null && (
                    <span className="rounded-lg bg-slate-100 px-2.5 py-1 font-semibold text-slate-700 dark:bg-slate-800 dark:text-slate-300">
                      Artifact: {depArtifactMb.toFixed(3)} MB
                    </span>
                  )}
                </div>
              </div>
              {latencyChartData.length > 0 ? (
                <div className="h-52">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={latencyChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                      <YAxis tick={{ fontSize: 11 }} />
                      <Tooltip formatter={(val: number) => `${val.toFixed(2)} ms`} />
                      <Bar dataKey="value" name="Latency (ms)" fill="#0284c7" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="flex h-40 items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50/70 p-6 text-center text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-800/30">
                  {report.deployment.reason ?? "Inference latency benchmark was not executed for this run."}
                </div>
              )}
            </div>
          </div>

          {/* Optional Diagnostic Curves (ROC, PR, Learning Curve) when available */}
          {(rocPoints.length > 0 || prPoints.length > 0 || lcPoints.length > 0) && (
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
              {rocPoints.length > 0 && (
                <div className="min-w-0 rounded-2xl border border-slate-200/80 bg-white p-5 shadow-card dark:border-slate-800 dark:bg-slate-900">
                  <h3 className="mb-3 text-sm font-semibold">{findChart("roc_curve")?.title}</h3>
                  <div className="h-48">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={rocPoints}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="x" tick={{ fontSize: 10 }} />
                        <YAxis domain={[0, 1]} tick={{ fontSize: 10 }} />
                        <Tooltip />
                        <Line type="monotone" dataKey="y" stroke="#2563eb" dot={false} strokeWidth={2} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
              {prPoints.length > 0 && (
                <div className="min-w-0 rounded-2xl border border-slate-200/80 bg-white p-5 shadow-card dark:border-slate-800 dark:bg-slate-900">
                  <h3 className="mb-3 text-sm font-semibold">{findChart("pr_curve")?.title}</h3>
                  <div className="h-48">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={prPoints}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="x" tick={{ fontSize: 10 }} />
                        <YAxis domain={[0, 1]} tick={{ fontSize: 10 }} />
                        <Tooltip />
                        <Line type="monotone" dataKey="y" stroke="#06b6d4" dot={false} strokeWidth={2} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
              {lcPoints.length > 0 && (
                <div className="min-w-0 rounded-2xl border border-slate-200/80 bg-white p-5 shadow-card dark:border-slate-800 dark:bg-slate-900">
                  <h3 className="mb-3 text-sm font-semibold">{findChart("learning_curves")?.title}</h3>
                  <div className="h-48">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={lcPoints}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="train_size" tick={{ fontSize: 10 }} />
                        <YAxis tick={{ fontSize: 10 }} />
                        <Tooltip />
                        <Line type="monotone" dataKey="train_score" stroke="#2563eb" strokeWidth={2} />
                        <Line type="monotone" dataKey="validation_score" stroke="#7c3aed" strokeWidth={2} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Evaluation Metrics Table (preserved cleanly for quick numerical inspection) */}
          {report.performance.available && report.performance.metrics && (
            <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-card dark:border-slate-800 dark:bg-slate-900">
              <h3 className="mb-3 text-base font-semibold">Evaluation Metrics</h3>
              <div className="grid grid-cols-1 gap-2 text-sm sm:grid-cols-2 lg:grid-cols-5">
                {Object.entries(report.performance.metrics).map(([k, v]) => (
                  <div
                    key={k}
                    className="flex items-center justify-between gap-2 rounded-xl bg-slate-50 px-3 py-2 dark:bg-slate-800/60"
                  >
                    <span className="truncate text-slate-600 dark:text-slate-300">{k}</span>
                    <span className="shrink-0 font-mono font-semibold tabular-nums">{Number(v).toFixed(4)}</span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* 6-Dimension Model Health Score Breakdown */}
          <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-card dark:border-slate-800 dark:bg-slate-900">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <h3 className="text-base font-semibold">6-Dimension Health Breakdown</h3>
                <InfoTooltip text="Uses ModelHealthEngine strictly across measured dimensions; unavailable dimensions are explicitly explained and never treated as zero." />
              </div>
              <div className="text-xs text-slate-500">
                Overall:{" "}
                <strong className="text-slate-900 dark:text-white">
                  {ex.overall_health_score !== null ? `${ex.overall_health_score.toFixed(1)}/100` : "INCONCLUSIVE"}
                </strong>{" "}
                ({ex.health_status.toUpperCase()}) · Coverage {(ex.score_coverage * 100).toFixed(0)}%
              </div>
            </div>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
              {Object.entries(report.health.dimensions ?? {}).map(([dim, info]) => (
                <div
                  key={dim}
                  className="rounded-xl border border-slate-200/80 bg-slate-50/40 p-3.5 dark:border-slate-800 dark:bg-slate-800/30"
                >
                  <div className="flex items-center justify-between text-xs font-semibold uppercase text-slate-500">
                    <span>{dim.replace(/_/g, " ")}</span>
                    {info.status && <StatusBadge value={info.status} />}
                  </div>
                  <div className="mt-1.5 flex items-baseline justify-between">
                    <span className="text-xl font-bold tabular-nums">
                      {info.available && info.score !== null ? `${info.score.toFixed(1)}/100` : "Unavailable"}
                    </span>
                    {typeof info.effective_weight === "number" && (
                      <span className="text-[11px] text-slate-500">
                        eff. weight {(info.effective_weight * 100).toFixed(0)}%
                      </span>
                    )}
                  </div>
                  <div className="mt-1.5 text-xs leading-relaxed text-slate-500">
                    {info.unavailable_reason ?? info.explanation ?? ""}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Key Insights & Improvement Advisor Recommendations */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-card dark:border-slate-800 dark:bg-slate-900">
              <div className="mb-3 flex items-center gap-2">
                <Lightbulb className="h-4 w-4 text-amber-500" />
                <h3 className="text-base font-semibold">Key Insights</h3>
              </div>
              {keyInsights.length === 0 ? (
                <div className="rounded-xl border border-dashed border-slate-200 p-4 text-xs text-slate-500 dark:border-slate-800">
                  No critical or elevated risk issues detected across the evaluated modules.
                </div>
              ) : (
                <ul className="space-y-3">
                  {keyInsights.map((ins, idx) => (
                    <li
                      key={`${ins.title}-${idx}`}
                      className="flex items-start gap-2.5 rounded-xl border border-slate-100 bg-slate-50/60 p-3 text-xs dark:border-slate-800 dark:bg-slate-800/40"
                    >
                      <span className={`mt-1 h-2.5 w-2.5 shrink-0 rounded-full ${severityDotClass(ins.severity)}`} />
                      <div className="min-w-0">
                        <div className="font-semibold text-slate-800 dark:text-slate-100">{ins.title}</div>
                        {ins.detail && (
                          <p className="mt-0.5 text-slate-600 dark:text-slate-300">{ins.detail}</p>
                        )}
                      </div>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-card dark:border-slate-800 dark:bg-slate-900">
              <h3 className="mb-3 text-base font-semibold">Improvement Recommendations</h3>
              {sortedRecommendations.length === 0 ? (
                <p className="text-sm text-slate-500">No improvement recommendations flagged.</p>
              ) : (
                <div className="space-y-3">
                  {sortedRecommendations.map((rec, idx) => (
                    <div
                      key={`${rec.title}-${idx}`}
                      className="rounded-xl border border-slate-200/80 bg-slate-50/40 p-3.5 text-xs dark:border-slate-800 dark:bg-slate-800/30"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-sm font-semibold text-slate-800 dark:text-slate-100">
                          {rec.title}
                        </span>
                        <StatusBadge value={rec.priority} />
                      </div>
                      {rec.description && (
                        <p className="mt-1.5 text-slate-600 dark:text-slate-300">
                          <strong>What happened:</strong> {rec.description}
                        </p>
                      )}
                      {(rec.expected_benefit || rec.why_recommended) && (
                        <p className="mt-1 text-slate-600 dark:text-slate-300">
                          <strong>Why it matters:</strong> {rec.expected_benefit ?? rec.why_recommended}
                        </p>
                      )}
                      {rec.suggested_action && (
                        <p className="mt-1 text-blue-700 dark:text-cyan-300">
                          <strong>Recommended action:</strong> {rec.suggested_action}
                        </p>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>

          {/* Data Preparation Provenance */}
          {report.data_preparation?.available && (
            <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-card dark:border-slate-800 dark:bg-slate-900">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-base font-semibold">Data Preparation &amp; Compatibility Provenance</h3>
                <span className="text-xs text-slate-500">
                  Mode: {String(report.data_preparation.config?.mode ?? "assisted")} · Seed:{" "}
                  {report.data_preparation.random_seed ?? 42}
                </span>
              </div>
              <div className="mt-3 grid grid-cols-1 gap-3 text-xs sm:grid-cols-4">
                <div className="rounded-xl bg-slate-50 p-3 dark:bg-slate-800/50">
                  <div className="text-slate-500">Rows (Before -&gt; After)</div>
                  <div className="mt-1 font-semibold">
                    {report.data_preparation.original_summary?.row_count ?? "?"} -&gt;{" "}
                    {report.data_preparation.prepared_summary?.row_count ?? "?"}
                  </div>
                </div>
                <div className="rounded-xl bg-slate-50 p-3 dark:bg-slate-800/50">
                  <div className="text-slate-500">Missing Cells</div>
                  <div className="mt-1 font-semibold">
                    {report.data_preparation.original_summary?.missing_cell_count ?? 0} -&gt;{" "}
                    {report.data_preparation.prepared_summary?.missing_cell_count ?? 0}
                  </div>
                </div>
                <div className="rounded-xl bg-slate-50 p-3 dark:bg-slate-800/50">
                  <div className="text-slate-500">Data Health Score</div>
                  <div className="mt-1 font-semibold">
                    {report.data_preparation.original_summary?.data_quality_score?.toFixed(1) ?? "N/A"} -&gt;{" "}
                    {report.data_preparation.prepared_summary?.data_quality_score?.toFixed(1) ?? "N/A"}
                  </div>
                </div>
                <div className="rounded-xl bg-slate-50 p-3 dark:bg-slate-800/50">
                  <div className="text-slate-500">Approved Steps</div>
                  <div className="mt-1 font-semibold">
                    {(report.data_preparation.approved_step_ids ?? []).length} applied
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Bottom Deployment Status Banner (Reference Image 1) */}
          <div
            className={`flex flex-wrap items-center justify-between gap-4 rounded-2xl border p-4 shadow-card ${
              readinessCategory === "READY"
                ? "border-emerald-200 bg-emerald-50/80 dark:border-emerald-900 dark:bg-emerald-950/30"
                : readinessCategory === "READY WITH WARNINGS"
                  ? "border-amber-200 bg-amber-50/80 dark:border-amber-900 dark:bg-amber-950/30"
                  : readinessCategory === "NOT READY"
                    ? "border-rose-200 bg-rose-50/85 dark:border-rose-900 dark:bg-rose-950/30"
                    : "border-slate-200 bg-slate-100/80 dark:border-slate-700 dark:bg-slate-900"
            }`}
          >
            <div className="flex items-start gap-3 min-w-0">
              {readinessCategory === "READY" ? (
                <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-emerald-600" />
              ) : readinessCategory === "NOT READY" ? (
                <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-rose-600" />
              ) : (
                <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600" />
              )}
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2 text-sm font-bold text-slate-900 dark:text-white">
                  <span>Deployment Status: {readinessCategory}</span>
                  {typeof report.deployment?.readiness_score === "number" && (
                    <span className="rounded-md bg-white/80 px-2 py-0.5 text-xs font-semibold text-slate-700 dark:bg-slate-800 dark:text-slate-200">
                      Readiness Score: {report.deployment.readiness_score.toFixed(1)}/100
                    </span>
                  )}
                </div>
                <p className="mt-0.5 text-xs text-slate-700 dark:text-slate-300">{readinessReason}</p>
              </div>
            </div>
            {!demoMode && (
              <button
                type="button"
                onClick={() => handleExport("html")}
                disabled={exportingFmt !== null}
                className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-blue-600 to-violet-600 px-4 py-2 text-xs font-semibold text-white shadow-sm hover:opacity-95 disabled:opacity-50"
              >
                View Detailed Report -&gt;
              </button>
            )}
          </div>
        </>
      )}
    </div>
  );
};
