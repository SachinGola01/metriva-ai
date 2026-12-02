import React from "react";

const TONE_CLASSES: Record<string, string> = {
  completed: "bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300",
  excellent: "bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300",
  good: "bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300",
  online: "bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300",
  ready: "bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300",
  labelled: "bg-blue-100 text-blue-800 dark:bg-blue-950 dark:text-blue-300",
  unlabelled: "bg-cyan-100 text-cyan-800 dark:bg-cyan-950 dark:text-cyan-300",
  local_first: "bg-sky-100 text-sky-800 dark:bg-sky-950 dark:text-sky-300",
  completed_with_warnings: "bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-300",
  ready_with_warnings: "bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-300",
  moderate: "bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-300",
  running: "bg-blue-100 text-blue-800 dark:bg-blue-950 dark:text-blue-300",
  queued: "bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300",
  inconclusive: "bg-slate-200 text-slate-700 dark:bg-slate-800 dark:text-slate-300",
  high: "bg-orange-100 text-orange-800 dark:bg-orange-950 dark:text-orange-300",
  critical: "bg-rose-100 text-rose-800 dark:bg-rose-950 dark:text-rose-300",
  failed: "bg-rose-100 text-rose-800 dark:bg-rose-950 dark:text-rose-300",
  not_ready: "bg-rose-100 text-rose-800 dark:bg-rose-950 dark:text-rose-300",
  poor: "bg-rose-100 text-rose-800 dark:bg-rose-950 dark:text-rose-300",
  disconnected: "bg-rose-100 text-rose-800 dark:bg-rose-950 dark:text-rose-300",
  cancelled: "bg-slate-200 text-slate-700 dark:bg-slate-800 dark:text-slate-400",
  server: "bg-purple-100 text-purple-800 dark:bg-purple-950 dark:text-purple-300",
};

export const StatusBadge: React.FC<{ value: string }> = ({ value }) => {
  const key = value.toLowerCase();
  const cls =
    TONE_CLASSES[key] ?? "bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300";
  return (
    <span className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-medium ${cls}`}>
      {value.replace(/_/g, " ").toUpperCase()}
    </span>
  );
};
