import React, { useState } from "react";
import { StatusBadge } from "../components/StatusBadge";
import { api } from "../services/api";
import type { ExecutionMode, RegisteredModel, WebAuditRecord } from "../types/api";

interface Props {
  models: RegisteredModel[];
  audits: WebAuditRecord[];
  serverEnabled: boolean;
  onRefresh: () => void;
  demoMode: boolean;
}

export const ModelsPage: React.FC<Props> = ({
  models,
  audits,
  serverEnabled,
  onRefresh,
  demoMode,
}) => {
  const [name, setName] = useState("");
  const [localPath, setLocalPath] = useState("");
  const [domain, setDomain] = useState("tabular");
  const [mode, setMode] = useState<ExecutionMode>("local_first");
  const [trustModel, setTrustModel] = useState(false);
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
        await api.uploadModel(uploadFile, domain, trustModel);
      } else {
        await api.registerModel({
          name: name || undefined,
          domain,
          local_path: localPath,
          execution_mode: mode,
          trust_model: trustModel,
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

  const handleDelete = async (id: string) => {
    if (demoMode) return;
    setError(null);
    try {
      await api.deleteModel(id);
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div className="space-y-6">
      <form
        onSubmit={handleSubmit}
        className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900"
      >
        <h2 className="text-base font-semibold">Register or Import Model Artifact</h2>
        <p className="mt-1 text-xs text-slate-500">
          Local-First inspects artifacts cleanly via your Local Agent without uploading weights.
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
                Mode B: Server Upload {serverEnabled ? "(Enabled)" : "(Disabled on Server)"}
              </option>
            </select>
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
              Model Domain
            </label>
            <select
              value={domain}
              onChange={(e) => setDomain(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="tabular">Tabular ML</option>
              <option value="vision">Computer Vision</option>
              <option value="nlp">NLP / Text</option>
              <option value="time_series">Time Series</option>
            </select>
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
              Model Name (optional)
            </label>
            <input
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="e.g. fraud_classifier_v2"
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            />
          </div>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
          {mode === "local_first" ? (
            <div>
              <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
                Local Artifact Path (inside Agent approved directory)
              </label>
              <input
                type="text"
                required
                value={localPath}
                onChange={(e) => setLocalPath(e.target.value)}
                placeholder="./models/classifier.onnx or ./models/model.joblib"
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
              />
            </div>
          ) : (
            <div>
              <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
                Upload Model File (Server Mode Opt-In)
              </label>
              <input
                type="file"
                onChange={(e) => setUploadFile(e.target.files?.[0] ?? null)}
                className="mt-1 w-full text-sm"
              />
            </div>
          )}

          <div className="flex items-end">
            <label className="flex items-center gap-2 text-xs text-slate-600 dark:text-slate-300">
              <input
                type="checkbox"
                checked={trustModel}
                onChange={(e) => setTrustModel(e.target.checked)}
              />
              Explicitly trust executable pickle/joblib/torch deserialization when auditing
            </label>
          </div>
        </div>

        <div className="mt-4">
          <button
            type="submit"
            disabled={submitting || demoMode}
            className="rounded-lg bg-sky-600 px-4 py-2 text-sm font-medium text-white hover:bg-sky-700 disabled:opacity-50"
          >
            {submitting ? "Registering..." : "Register Model"}
          </button>
        </div>
      </form>

      <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <table className="min-w-full divide-y divide-slate-200 text-sm dark:divide-slate-800">
          <thead className="bg-slate-50 text-xs uppercase text-slate-500 dark:bg-slate-800/60">
            <tr>
              <th className="px-4 py-3 text-left">Name</th>
              <th className="px-4 py-3 text-left">Framework / Domain</th>
              <th className="px-4 py-3 text-left">Format / Size</th>
              <th className="px-4 py-3 text-left">Inspection / Mode</th>
              <th className="px-4 py-3 text-left">Audits</th>
              <th className="px-4 py-3 text-right">Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
            {models.length === 0 ? (
              <tr>
                <td colSpan={6} className="px-4 py-6 text-center text-slate-500">
                  No registered models yet.
                </td>
              </tr>
            ) : (
              models.map((m) => {
                const count = audits.filter((a) => a.model_id === m.model_id).length;
                return (
                  <tr key={m.model_id}>
                    <td className="px-4 py-3 font-medium">
                      <div>{m.name}</div>
                      <div className="text-xs text-slate-500">{m.local_path}</div>
                    </td>
                    <td className="px-4 py-3">
                      {m.framework} / {m.domain}
                    </td>
                    <td className="px-4 py-3">
                      {m.artifact_format} ({(m.size_bytes / 1024).toFixed(1)} KB)
                    </td>
                    <td className="px-4 py-3 space-x-1">
                      <StatusBadge value={m.inspection_status} />
                      <StatusBadge value={m.execution_mode} />
                      {m.requires_trust_opt_in && !m.trust_approved && (
                        <StatusBadge value="needs_trust" />
                      )}
                    </td>
                    <td className="px-4 py-3">{count}</td>
                    <td className="px-4 py-3 text-right">
                      <button
                        type="button"
                        disabled={demoMode}
                        onClick={() => handleDelete(m.model_id)}
                        className="text-xs text-rose-600 hover:underline disabled:opacity-40"
                      >
                        Delete
                      </button>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
};
