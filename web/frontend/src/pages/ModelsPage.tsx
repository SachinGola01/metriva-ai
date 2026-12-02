import React, { useMemo, useState } from "react";
import { AlertTriangle, CheckCircle2, Lock, ShieldAlert, Trash2, UploadCloud } from "lucide-react";
import { FileDropzone, formatBytes } from "../components/FileDropzone";
import { InfoTooltip } from "../components/InfoTooltip";
import { StatusBadge } from "../components/StatusBadge";
import { api, isExecutableModelExtension, MODEL_EXTENSIONS } from "../services/api";
import type { AgentStatus, ExecutionMode, RegisteredModel, WebAuditRecord } from "../types/api";

interface Props {
  models: RegisteredModel[];
  audits: WebAuditRecord[];
  agentStatus: AgentStatus | null;
  maxUploadSizeMb: number;
  serverEnabled: boolean;
  onRefresh: () => void;
  onOpenSettings: () => void;
  demoMode: boolean;
}

function inferPreviewFromFilename(filename: string): { framework: string; format: string; missingHint: string | null } {
  const lower = filename.toLowerCase();
  if (lower.endsWith(".joblib")) return { framework: "scikit_learn / xgboost / lightgbm", format: "joblib", missingHint: null };
  if (lower.endsWith(".pkl") || lower.endsWith(".pickle")) return { framework: "scikit_learn / pickle", format: "pickle", missingHint: null };
  if (lower.endsWith(".onnx")) return { framework: "onnx", format: "onnx", missingHint: 'Requires optional `pip install "metriva-ai[onnx]"` for auditing.' };
  if (lower.endsWith(".pt") || lower.endsWith(".pth")) return { framework: "pytorch", format: "torch_checkpoint", missingHint: 'Requires optional `pip install "metriva-ai[pytorch]"` for auditing.' };
  if (lower.endsWith(".keras")) return { framework: "tensorflow / keras", format: "keras", missingHint: 'Requires optional `pip install "metriva-ai[tensorflow]"` for auditing.' };
  if (lower.endsWith(".h5")) return { framework: "tensorflow / keras", format: "hdf5", missingHint: 'Requires optional `pip install "metriva-ai[tensorflow]"` for auditing.' };
  if (lower.endsWith(".json") || lower.endsWith(".ubj")) return { framework: "xgboost", format: lower.endsWith(".ubj") ? "xgboost_ubj" : "xgboost_json", missingHint: 'Requires optional `pip install "metriva-ai[xgboost]"` for native Booster loading.' };
  if (lower.endsWith(".txt")) return { framework: "lightgbm", format: "lightgbm_text", missingHint: 'Requires optional `pip install "metriva-ai[lightgbm]"` for Booster loading.' };
  return { framework: "auto", format: "unknown", missingHint: null };
}

export const ModelsPage: React.FC<Props> = ({
  models,
  audits,
  agentStatus,
  maxUploadSizeMb,
  serverEnabled,
  onRefresh,
  onOpenSettings,
  demoMode,
}) => {
  const [inputMethod, setInputMethod] = useState<"upload" | "manual">("upload");
  const [mode, setMode] = useState<ExecutionMode>("local_first");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [domain, setDomain] = useState("tabular");
  const [localPath, setLocalPath] = useState("");
  const [notes, setNotes] = useState("");
  const [trustModel, setTrustModel] = useState(false);
  const [overwriteExisting, setOverwriteExisting] = useState(false);

  const [uploadPct, setUploadPct] = useState<number | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);

  const agentConnected = agentStatus?.connected ?? false;
  const activeFilename = selectedFile?.name || localPath.split(/[\\/]/).pop() || "";
  const filePreview = useMemo(
    () => (activeFilename ? inferPreviewFromFilename(activeFilename) : null),
    [activeFilename],
  );
  const needsTrustWarning = activeFilename ? isExecutableModelExtension(activeFilename) : false;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (demoMode) return;
    setError(null);
    setSuccessMsg(null);

    if (mode === "local_first" && !agentConnected) {
      setError(
        "Local Agent is disconnected. Connect and pair your Local Agent in Settings before uploading or registering models locally (MetrivaAI will never silently fall back to server upload).",
      );
      return;
    }

    if (inputMethod === "upload" && !selectedFile) {
      setError("Please select or drag & drop a model file first.");
      return;
    }

    setSubmitting(true);
    setUploadPct(null);
    try {
      let registered: RegisteredModel;
      if (mode === "server" && selectedFile) {
        registered = await api.uploadModel(selectedFile, domain, trustModel);
      } else if (inputMethod === "upload" && selectedFile) {
        setUploadPct(5);
        const uploaded = await api.uploadModelToAgent(selectedFile, {
          overwrite: overwriteExisting,
          onProgress: (pct) => setUploadPct(pct),
        });
        registered = await api.registerModel({
          name: name.trim() || selectedFile.name.replace(/\.[^.]+$/, ""),
          domain,
          framework: uploaded.inferred_framework,
          artifact_format: uploaded.detected_format,
          local_path: uploaded.resolved_path,
          execution_mode: "local_first",
          trust_model: trustModel,
          metadata: {
            ...(notes.trim() ? { notes: notes.trim() } : {}),
            ...(uploaded.missing_dependencies.length > 0
              ? { missing_dependencies: uploaded.missing_dependencies }
              : {}),
            ...(uploaded.warnings.length > 0 ? { warnings: uploaded.warnings } : {}),
            original_filename: uploaded.filename,
          },
        });
      } else {
        registered = await api.registerModel({
          name: name.trim() || undefined,
          domain,
          local_path: localPath.trim(),
          execution_mode: mode,
          trust_model: trustModel,
          metadata: notes.trim() ? { notes: notes.trim() } : {},
        });
      }

      const missingDeps = (registered.metadata?.missing_dependencies as string[] | undefined) ?? [];
      setSuccessMsg(
        `Registered '${registered.name}' (${registered.framework} · ${registered.artifact_format}) in ${registered.execution_mode} mode.` +
          (missingDeps.length > 0
            ? ` Note: missing optional package(s) [${missingDeps.join(", ")}] needed before executing audits on this format.`
            : ""),
      );
      setName("");
      setLocalPath("");
      setNotes("");
      setSelectedFile(null);
      setOverwriteExisting(false);
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setUploadPct(null);
      setSubmitting(false);
    }
  };

  const handleDelete = async (id: string) => {
    if (demoMode) return;
    setError(null);
    setSuccessMsg(null);
    try {
      await api.deleteModel(id);
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div className="space-y-6">
      {!agentConnected && mode === "local_first" && !demoMode && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-300 bg-amber-50 p-4 text-sm text-amber-900 dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-200">
          <div className="flex items-start gap-2.5">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
            <div>
              <div className="font-semibold">Local Agent Disconnected</div>
              <p className="text-xs text-amber-800 dark:text-amber-300">
                Start <code>metriva agent start --workspace . --port 8765</code> and pair it in Settings so selected model files remain strictly on your computer.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onOpenSettings}
            className="rounded-lg bg-amber-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-amber-700"
          >
            Go to Settings &amp; Pair
          </button>
        </div>
      )}

      <form
        onSubmit={handleSubmit}
        className="space-y-6 rounded-2xl border border-slate-200 bg-white p-4 sm:p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900"
      >
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <h2 className="text-lg font-semibold">Register or Import Model Artifact</h2>
            <p className="mt-1 text-xs text-slate-500">
              Select a model directly from your computer. In Mode A (Local-First), files transfer directly to your localhost Local Agent — never to a remote server.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <StatusBadge value={mode} />
            <div className="inline-flex rounded-lg border border-slate-200 p-0.5 text-xs dark:border-slate-700">
              <button
                type="button"
                onClick={() => setInputMethod("upload")}
                className={`rounded-md px-2.5 py-1 font-medium transition ${
                  inputMethod === "upload"
                    ? "bg-sky-600 text-white"
                    : "text-slate-600 dark:text-slate-300"
                }`}
              >
                Browse / Drag &amp; Drop
              </button>
              <button
                type="button"
                onClick={() => setInputMethod("manual")}
                className={`rounded-md px-2.5 py-1 font-medium transition ${
                  inputMethod === "manual"
                    ? "bg-sky-600 text-white"
                    : "text-slate-600 dark:text-slate-300"
                }`}
              >
                Advanced: Manual Path
              </button>
            </div>
          </div>
        </div>

        {successMsg && (
          <div className="flex items-start gap-2 rounded-xl border border-emerald-200 bg-emerald-50 p-3 text-xs text-emerald-800 dark:border-emerald-900 dark:bg-emerald-950/40 dark:text-emerald-300">
            <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{successMsg}</span>
          </div>
        )}
        {error && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs text-rose-700 dark:border-rose-900 dark:bg-rose-950/50 dark:text-rose-300">
            {error}
          </div>
        )}

        {/* Step 1: Select Model File */}
        <section className="space-y-3 rounded-xl border border-slate-200/80 bg-slate-50/50 p-4 dark:border-slate-800 dark:bg-slate-800/30">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold">Step 1: Select Model File</h3>
            <span className="text-[11px] text-slate-500">
              {inputMethod === "upload" ? "Direct localhost file transfer" : "Reference existing approved workspace path"}
            </span>
          </div>

          {inputMethod === "upload" ? (
            <FileDropzone
              label="Select Trained Model File"
              acceptExtensions={MODEL_EXTENSIONS}
              maxSizeMb={maxUploadSizeMb}
              selectedFile={selectedFile}
              onFileSelected={(file) => {
                setSelectedFile(file);
                setError(null);
                setSuccessMsg(null);
                if (file && !name) {
                  setName(file.name.replace(/\.[^.]+$/, ""));
                }
              }}
              disabled={submitting || demoMode}
              progressPct={uploadPct}
              helperText="Supported: scikit-learn/XGBoost/LightGBM (.joblib, .pkl, .pickle, .json, .ubj, .txt), ONNX (.onnx), PyTorch (.pt, .pth), TensorFlow/Keras (.keras, .h5)"
            />
          ) : (
            <div>
              <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
                Local Artifact Path (inside Agent approved directory)
              </label>
              <input
                type="text"
                required
                value={localPath}
                onChange={(e) => setLocalPath(e.target.value)}
                placeholder="./models/classifier.onnx or E:\path\to\model.joblib"
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
              />
            </div>
          )}
        </section>

        {/* Step 2: Configure Model */}
        <section className="space-y-3 rounded-xl border border-slate-200/80 bg-slate-50/50 p-4 dark:border-slate-800 dark:bg-slate-800/30">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold">Step 2: Configure Model</h3>
            {filePreview && (
              <div className="flex flex-wrap items-center gap-2 text-[11px]">
                <span className="rounded-md bg-sky-100 px-2 py-0.5 font-medium text-sky-800 dark:bg-sky-900/50 dark:text-sky-300">
                  Detected Format: {filePreview.format}
                </span>
                <span className="rounded-md bg-slate-200 px-2 py-0.5 font-medium text-slate-700 dark:bg-slate-700 dark:text-slate-200">
                  Candidate Framework: {filePreview.framework}
                </span>
              </div>
            )}
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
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
                Model Name
              </label>
              <input
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="e.g. fraud_classifier_v2"
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
              />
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
                Optional Tag / Notes
              </label>
              <input
                type="text"
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="v1 baseline, staging..."
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
              />
            </div>
          </div>

          {filePreview?.missingHint && (
            <p className="text-[11px] text-slate-500">
              Runtime dependency info: {filePreview.missingHint}
            </p>
          )}
        </section>

        {/* Step 3: Security Confirmation */}
        <section className="space-y-3 rounded-xl border border-amber-200/80 bg-amber-50/40 p-4 dark:border-amber-900/50 dark:bg-amber-950/20">
          <div className="flex items-center gap-2 text-sm font-semibold text-amber-900 dark:text-amber-200">
            <ShieldAlert className="h-4 w-4 text-amber-600" />
            Step 3: Security Confirmation
            <InfoTooltip text="Pickle (.pkl/.pickle), Joblib (.joblib), PyTorch (.pt/.pth), and Keras (.h5/.keras) files can execute embedded code when deserialized. MetrivaAI inspects headers safely without loading them until you explicitly confirm trust." />
          </div>
          <p className="text-xs text-slate-600 dark:text-slate-300">
            {needsTrustWarning
              ? "Executable serialization format detected. MetrivaAI inspects artifact headers safely without running code during upload/registration, and requires explicit trust before evaluating or comparing weights."
              : "Declarative formats (.onnx, .json, .ubj, .txt) load without arbitrary Python pickle execution, and all uploaded files stay inside your Local Agent workspace."}
          </p>

          <div className="space-y-2">
            <label className="flex items-center gap-2 text-xs font-medium text-slate-700 dark:text-slate-200">
              <input
                type="checkbox"
                checked={trustModel}
                onChange={(e) => setTrustModel(e.target.checked)}
              />
              Explicitly trust executable pickle/joblib/torch/keras deserialization when auditing
            </label>
            {inputMethod === "upload" && (
              <label className="flex items-center gap-2 text-xs text-slate-600 dark:text-slate-300">
                <input
                  type="checkbox"
                  checked={overwriteExisting}
                  onChange={(e) => setOverwriteExisting(e.target.checked)}
                />
                Allow replacing an existing workspace upload with the exact same filename (disabled by default)
              </label>
            )}
          </div>
        </section>

        {/* Step 4: Register Model */}
        <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
          <div className="flex items-center gap-2 text-xs text-slate-500">
            <Lock className="h-3.5 w-3.5 text-emerald-600" />
            <span>Step 4: Register securely into local SQLite catalog (zero weights persisted in DB)</span>
          </div>
          <button
            type="submit"
            disabled={submitting || demoMode || (inputMethod === "upload" && !selectedFile)}
            className="inline-flex items-center gap-2 rounded-xl bg-sky-600 px-5 py-2.5 text-sm font-medium text-white shadow-sm hover:bg-sky-700 disabled:opacity-50"
          >
            <UploadCloud className="h-4 w-4" />
            {submitting
              ? uploadPct !== null
                ? `Uploading (${uploadPct}%)...`
                : "Registering..."
              : "Register Model"}
          </button>
        </div>
      </form>

      {/* Registered Models Table */}
      <div className="overflow-x-auto rounded-2xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="border-b border-slate-100 px-5 py-3.5 text-sm font-semibold dark:border-slate-800">
          Registered Models ({models.length})
        </div>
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
                <td colSpan={6} className="px-4 py-10 text-center text-sm text-slate-500">
                  No registered models yet. Use <strong>Browse Files</strong> above to select a <code>.joblib</code>, <code>.pkl</code>, <code>.onnx</code>, <code>.pt</code>, or <code>.keras</code> model.
                </td>
              </tr>
            ) : (
              models.map((m) => {
                const count = audits.filter((a) => a.model_id === m.model_id).length;
                const missingDeps = (m.metadata?.missing_dependencies as string[] | undefined) ?? [];
                return (
                  <tr key={m.model_id} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/40">
                    <td className="px-4 py-3 font-medium">
                      <div>{m.name}</div>
                      <div className="max-w-[220px] sm:max-w-xs truncate text-xs text-slate-500" title={m.local_path ?? ""}>
                        {m.local_path}
                      </div>
                    </td>
                    <td className="px-4 py-3">
                      <div>{m.framework} / {m.domain}</div>
                      {missingDeps.length > 0 && (
                        <div className="text-[11px] text-amber-600 dark:text-amber-400">
                          Missing extra: {missingDeps.join(", ")}
                        </div>
                      )}
                    </td>
                    <td className="px-4 py-3">
                      {m.artifact_format} ({formatBytes(m.size_bytes)})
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
                        className="inline-flex items-center gap-1 text-xs text-rose-600 hover:underline disabled:opacity-40"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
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
