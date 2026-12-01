import React, { useState } from "react";
import { StatusBadge } from "../components/StatusBadge";
import { api } from "../services/api";
import type { ExecutionMode, RegisteredDataset } from "../types/api";

interface Props {
  datasets: RegisteredDataset[];
  serverEnabled: boolean;
  onRefresh: () => void;
  demoMode: boolean;
}

export const DatasetsPage: React.FC<Props> = ({
  datasets,
  serverEnabled,
  onRefresh,
  demoMode,
}) => {
  const [name, setName] = useState("");
  const [localPath, setLocalPath] = useState("");
  const [domain, setDomain] = useState("tabular");
  const [targetCol, setTargetCol] = useState("");
  const [timestampCol, setTimestampCol] = useState("");
  const [textCol, setTextCol] = useState("");
  const [mode, setMode] = useState<ExecutionMode>("local_first");
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (demoMode) return;
    setSubmitting(true);
    setError(null);
    try {
      if (mode === "server" && uploadFile) {
        await api.uploadDataset(uploadFile, domain, targetCol || undefined);
      } else {
        await api.registerDataset({
          name: name || undefined,
          domain,
          local_path: localPath,
          execution_mode: mode,
          target_column: targetCol || undefined,
          timestamp_column: timestampCol || undefined,
          text_column: textCol || undefined,
        });
      }
      setName("");
      setLocalPath("");
      setUploadFile(null);
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-6">
      <form
        onSubmit={handleSubmit}
        className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900"
      >
        <h2 className="text-base font-semibold">Register Dataset</h2>
        <p className="mt-1 text-xs text-slate-500">
          Validates schema and features safely without persisting raw rows in the database.
        </p>

        {error && (
          <div className="mt-3 rounded-lg bg-rose-50 p-3 text-xs text-rose-700 dark:bg-rose-950/50 dark:text-rose-300">
            {error}
          </div>
        )}

        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-3">
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
              Execution Mode
            </label>
            <select
              value={mode}
              onChange={(e) => setMode(e.target.value as ExecutionMode)}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="local_first">Mode A: Local-First (Default)</option>
              <option value="server" disabled={!serverEnabled}>
                Mode B: Server Upload {serverEnabled ? "(Enabled)" : "(Disabled)"}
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
              <option value="tabular">Tabular</option>
              <option value="vision">Vision</option>
              <option value="nlp">NLP</option>
              <option value="time_series">Time Series</option>
            </select>
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
              Target Column
            </label>
            <input
              type="text"
              value={targetCol}
              onChange={(e) => setTargetCol(e.target.value)}
              placeholder="e.g. target or label"
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            />
          </div>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-3">
          {mode === "local_first" ? (
            <div>
              <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
                Local Dataset Path / Image Directory
              </label>
              <input
                type="text"
                required
                value={localPath}
                onChange={(e) => setLocalPath(e.target.value)}
                placeholder="./data/eval.csv"
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
              />
            </div>
          ) : (
            <div>
              <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
                Upload Dataset File
              </label>
              <input
                type="file"
                onChange={(e) => setUploadFile(e.target.files?.[0] ?? null)}
                className="mt-1 w-full text-sm"
              />
            </div>
          )}

          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
              Dataset Name (optional)
            </label>
            <input
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="eval_split"
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
              Timestamp / Text Column (if TS or NLP)
            </label>
            <input
              type="text"
              value={domain === "nlp" ? textCol : timestampCol}
              onChange={(e) =>
                domain === "nlp" ? setTextCol(e.target.value) : setTimestampCol(e.target.value)
              }
              placeholder={domain === "nlp" ? "text" : "timestamp"}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            />
          </div>
        </div>

        <div className="mt-4">
          <button
            type="submit"
            disabled={submitting || demoMode}
            className="rounded-lg bg-sky-600 px-4 py-2 text-sm font-medium text-white hover:bg-sky-700 disabled:opacity-50"
          >
            {submitting ? "Validating..." : "Register Dataset"}
          </button>
        </div>
      </form>

      <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <table className="min-w-full divide-y divide-slate-200 text-sm dark:divide-slate-800">
          <thead className="bg-slate-50 text-xs uppercase text-slate-500 dark:bg-slate-800/60">
            <tr>
              <th className="px-4 py-3 text-left">Name</th>
              <th className="px-4 py-3 text-left">Domain / Format</th>
              <th className="px-4 py-3 text-left">Shape / Features</th>
              <th className="px-4 py-3 text-left">Target / Status</th>
              <th className="px-4 py-3 text-right">Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
            {datasets.length === 0 ? (
              <tr>
                <td colSpan={5} className="px-4 py-6 text-center text-slate-500">
                  No registered datasets yet.
                </td>
              </tr>
            ) : (
              datasets.map((d) => (
                <tr key={d.dataset_id}>
                  <td className="px-4 py-3 font-medium">
                    <div>{d.name}</div>
                    <div className="text-xs text-slate-500">{d.local_path}</div>
                  </td>
                  <td className="px-4 py-3">
                    {d.domain} / {d.dataset_format} ({(d.size_bytes / 1024).toFixed(1)} KB)
                  </td>
                  <td className="px-4 py-3">
                    <div>
                      {d.row_count ?? "?"} rows x {d.feature_count ?? "?"} features
                    </div>
                    {d.feature_names.length > 0 && (
                      <div className="text-xs text-slate-500">
                        {d.feature_names.slice(0, 5).join(", ")}
                        {d.feature_names.length > 5 ? "..." : ""}
                      </div>
                    )}
                  </td>
                  <td className="px-4 py-3 space-x-1">
                    {d.target_column && (
                      <span className="text-xs font-mono">target={d.target_column}</span>
                    )}
                    <StatusBadge value={d.validation_status} />
                    <StatusBadge value={d.execution_mode} />
                  </td>
                  <td className="px-4 py-3 text-right">
                    <button
                      type="button"
                      disabled={demoMode}
                      onClick={async () => {
                        setError(null);
                        try {
                          await api.deleteDataset(d.dataset_id);
                          onRefresh();
                        } catch (err) {
                          setError(err instanceof Error ? err.message : String(err));
                        }
                      }}
                      className="text-xs text-rose-600 hover:underline disabled:opacity-40"
                    >
                      Delete
                    </button>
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
