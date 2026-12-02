import React, { useState } from "react";
import { AlertTriangle, CheckCircle2, Image, Sparkles, Trash2, UploadCloud } from "lucide-react";
import { FileDropzone, formatBytes } from "../components/FileDropzone";
import { InfoTooltip } from "../components/InfoTooltip";
import { StatusBadge } from "../components/StatusBadge";
import { api, DATASET_EXTENSIONS } from "../services/api";
import type { AgentStatus, ExecutionMode, RegisteredDataset } from "../types/api";

interface Props {
  datasets: RegisteredDataset[];
  agentStatus: AgentStatus | null;
  maxUploadSizeMb: number;
  serverEnabled: boolean;
  onRefresh: () => void;
  onOpenSettings: () => void;
  onPrepareDataset?: (datasetId: string) => void;
  demoMode: boolean;
}

export const DatasetsPage: React.FC<Props> = ({
  datasets,
  agentStatus,
  maxUploadSizeMb,
  serverEnabled,
  onRefresh,
  onOpenSettings,
  onPrepareDataset,
  demoMode,
}) => {
  const [inputMethod, setInputMethod] = useState<"upload" | "manual">("upload");
  const [mode, setMode] = useState<ExecutionMode>("local_first");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [localPath, setLocalPath] = useState("");
  const [domain, setDomain] = useState("tabular");
  const [targetCol, setTargetCol] = useState("");
  const [timestampCol, setTimestampCol] = useState("");
  const [textCol, setTextCol] = useState("");
  const [overwriteExisting, setOverwriteExisting] = useState(false);

  const [uploadPct, setUploadPct] = useState<number | null>(null);
  const [previewRows, setPreviewRows] = useState<Array<Record<string, unknown>>>([]);
  const [previewCols, setPreviewCols] = useState<string[]>([]);
  const [suggestedTarget, setSuggestedTarget] = useState<{
    column: string;
    reason: string | null;
  } | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);

  const agentConnected = agentStatus?.connected ?? false;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (demoMode) return;
    setError(null);
    setSuccessMsg(null);

    if (mode === "local_first" && !agentConnected) {
      setError(
        "Local Agent is disconnected. Start and pair your Local Agent in Settings so dataset files stay on your machine.",
      );
      return;
    }
    if (inputMethod === "upload" && !selectedFile) {
      setError("Please select or drag & drop a dataset file first.");
      return;
    }

    setSubmitting(true);
    setUploadPct(null);
    try {
      let saved: RegisteredDataset;
      if (mode === "server" && selectedFile) {
        saved = await api.uploadDataset(selectedFile, domain, targetCol || undefined);
        setPreviewRows([]);
        setPreviewCols([]);
      } else if (inputMethod === "upload" && selectedFile) {
        setUploadPct(5);
        const uploaded = await api.uploadDatasetToAgent(selectedFile, {
          domain,
          targetColumn: targetCol.trim() || undefined,
          timestampColumn: timestampCol.trim() || undefined,
          textColumn: textCol.trim() || undefined,
          overwrite: overwriteExisting,
          onProgress: (pct) => setUploadPct(pct),
        });
        setPreviewRows(uploaded.preview_rows ?? []);
        setPreviewCols(uploaded.available_columns ?? uploaded.feature_names ?? []);
        if (uploaded.suggested_target_column) {
          setSuggestedTarget({
            column: uploaded.suggested_target_column,
            reason: uploaded.suggested_target_reason ?? null,
          });
        } else {
          setSuggestedTarget(null);
        }
        saved = await api.registerDataset({
          name: name.trim() || selectedFile.name,
          domain,
          local_path: uploaded.resolved_path,
          execution_mode: "local_first",
          target_column: targetCol.trim() || undefined,
          timestamp_column: timestampCol.trim() || undefined,
          text_column: textCol.trim() || undefined,
          metadata: {
            ...(uploaded.available_columns ? { available_columns: uploaded.available_columns } : {}),
            ...(uploaded.suggested_target_column
              ? {
                  suggested_target_column: uploaded.suggested_target_column,
                  suggested_target_reason: uploaded.suggested_target_reason,
                }
              : {}),
          },
        });
      } else {
        setPreviewRows([]);
        setPreviewCols([]);
        setSuggestedTarget(null);
        saved = await api.registerDataset({
          name: name.trim() || undefined,
          domain,
          local_path: localPath.trim(),
          execution_mode: mode,
          target_column: targetCol.trim() || undefined,
          timestamp_column: timestampCol.trim() || undefined,
          text_column: textCol.trim() || undefined,
        });
      }

      setSuccessMsg(
        `Registered '${saved.name}' (${saved.row_count ?? "?"} rows × ${saved.feature_count ?? "?"} features)${
          saved.target_column
            ? ` with target '${saved.target_column}'`
            : " cleanly without target column (ready for unlabelled or optional-target audits)"
        }.`,
      );
      setName("");
      setLocalPath("");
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

  return (
    <div className="space-y-6">
      {!agentConnected && mode === "local_first" && !demoMode && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-300 bg-amber-50 p-4 text-sm text-amber-900 dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-200">
          <div className="flex items-start gap-2.5">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
            <div>
              <div className="font-semibold">Local Agent Required for Local-First Datasets</div>
              <p className="text-xs text-amber-800 dark:text-amber-300">
                Pair your Local Agent in Settings before selecting or registering local dataset files. Raw dataset rows are never persisted in SQLite.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onOpenSettings}
            className="rounded-lg bg-amber-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-amber-700"
          >
            Connect Local Agent
          </button>
        </div>
      )}

      <form
        onSubmit={handleSubmit}
        className="space-y-5 rounded-2xl border border-slate-200 bg-white p-4 sm:p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900"
      >
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <h2 className="text-lg font-semibold">Register Dataset</h2>
            <p className="mt-1 text-xs text-slate-500">
              Select a dataset from your computer or reference an approved folder path. MetrivaAI inspects schema &amp; column counts without saving raw dataset rows into SQLite.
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
                Manual Path / Image Dir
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

        {inputMethod === "upload" ? (
          <FileDropzone
            label="Select Dataset File"
            acceptExtensions={DATASET_EXTENSIONS}
            maxSizeMb={maxUploadSizeMb}
            selectedFile={selectedFile}
            onFileSelected={(file) => {
              setSelectedFile(file);
              setError(null);
              setSuccessMsg(null);
              if (file && !name) {
                setName(file.name);
              }
            }}
            disabled={submitting || demoMode}
            progressPct={uploadPct}
            helperText="Supported tabular & array formats: .csv, .json, .parquet (requires pandas/pyarrow), .npz, .npy (safe allow_pickle=False)"
          />
        ) : (
          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
              Local Dataset Path or Vision Image Directory
            </label>
            <input
              type="text"
              required
              value={localPath}
              onChange={(e) => setLocalPath(e.target.value)}
              placeholder="./data/eval.csv or ./vision_images/"
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            />
          </div>
        )}

        {domain === "vision" && (
          <div className="flex items-start gap-2.5 rounded-xl border border-sky-200 bg-sky-50/70 p-3 text-xs text-sky-900 dark:border-sky-900 dark:bg-sky-950/30 dark:text-sky-200">
            <Image className="mt-0.5 h-4 w-4 shrink-0 text-sky-600" />
            <div>
              <strong>Computer Vision datasets:</strong> Upload a single <code>.npz</code>/<code>.npy</code> tensor archive or CSV/JSON manifest via Browse Files, or switch to <strong>Manual Path / Image Dir</strong> to point directly to a local folder containing images (<code>.png</code>, <code>.jpg</code>, <code>.bmp</code>).
            </div>
          </div>
        )}

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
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
            <label className="flex items-center text-xs font-medium text-slate-600 dark:text-slate-300">
              Target Column (optional)
              <InfoTooltip text="Optional ground-truth label column (e.g. 'target' or 'label'). Leave blank for unlabelled datasets — MetrivaAI will never block uploads or force a target column." />
            </label>
            <input
              type="text"
              value={targetCol}
              onChange={(e) => setTargetCol(e.target.value)}
              placeholder="Leave blank if unlabelled"
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            />
          </div>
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
              Timestamp / Text Column (TS or NLP)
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
          {inputMethod === "upload" && (
            <div className="flex items-end">
              <label className="flex items-center gap-2 text-xs text-slate-600 dark:text-slate-300">
                <input
                  type="checkbox"
                  checked={overwriteExisting}
                  onChange={(e) => setOverwriteExisting(e.target.checked)}
                />
                Allow replacing duplicate filename
              </label>
            </div>
          )}
        </div>

        {suggestedTarget && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-cyan-200 bg-cyan-50/70 p-3 text-xs text-cyan-950 dark:border-cyan-900 dark:bg-cyan-950/30 dark:text-cyan-200">
            <div>
              <strong>Optional Target Suggestion:</strong> Column <code>{suggestedTarget.column}</code>{" "}
              detected ({suggestedTarget.reason ?? "consistent target naming & distribution"}). Keep unlabelled or pick this target when launching an audit.
            </div>
            <button
              type="button"
              onClick={() => setTargetCol(suggestedTarget.column)}
              className="rounded-lg bg-cyan-600 px-2.5 py-1 font-medium text-white hover:bg-cyan-700"
            >
              Use &quot;{suggestedTarget.column}&quot;
            </button>
          </div>
        )}

        <div className="flex justify-end">
          <button
            type="submit"
            disabled={submitting || demoMode || (inputMethod === "upload" && !selectedFile)}
            className="inline-flex items-center gap-2 rounded-xl bg-sky-600 px-5 py-2.5 text-sm font-medium text-white shadow-sm hover:bg-sky-700 disabled:opacity-50"
          >
            <UploadCloud className="h-4 w-4" />
            {submitting ? "Validating & Registering..." : "Register Dataset"}
          </button>
        </div>
      </form>

      {previewRows.length > 0 && (
        <div className="overflow-x-auto rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <h3 className="text-sm font-semibold">
            Dataset Preview (First {previewRows.length} rows — ephemeral view only, never stored in DB)
          </h3>
          {previewCols.length > 0 && (
            <div className="mt-2 flex flex-wrap gap-1.5">
              {previewCols.map((c) => (
                <span
                  key={c}
                  className="rounded-md bg-slate-100 px-2 py-0.5 text-[11px] font-mono text-slate-700 dark:bg-slate-800 dark:text-slate-300"
                >
                  {c}
                </span>
              ))}
            </div>
          )}
          <table className="mt-3 min-w-full divide-y divide-slate-200 text-xs dark:divide-slate-800">
            <thead>
              <tr>
                {Object.keys(previewRows[0]).map((k) => (
                  <th key={k} className="px-3 py-2 text-left font-semibold text-slate-500">
                    {k}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {previewRows.map((row, idx) => (
                <tr key={idx}>
                  {Object.values(row).map((v, cIdx) => (
                    <td key={cIdx} className="px-3 py-1.5 font-mono">
                      {String(v ?? "null")}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <div className="overflow-x-auto rounded-2xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="border-b border-slate-100 px-5 py-3.5 text-sm font-semibold dark:border-slate-800">
          Registered Datasets ({datasets.length})
        </div>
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
                <td colSpan={5} className="px-4 py-10 text-center text-sm text-slate-500">
                  No registered datasets yet. Upload a <code>.csv</code>, <code>.json</code>, <code>.parquet</code>, or <code>.npz/.npy</code> file above.
                </td>
              </tr>
            ) : (
              datasets.map((d) => (
                <tr key={d.dataset_id} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/40">
                  <td className="px-4 py-3 font-medium">
                    <div>{d.name}</div>
                    <div className="max-w-[220px] sm:max-w-xs truncate text-xs text-slate-500" title={d.local_path ?? ""}>
                      {d.local_path}
                    </div>
                  </td>
                  <td className="px-4 py-3">
                    {d.domain} / {d.dataset_format} ({formatBytes(d.size_bytes)})
                  </td>
                  <td className="px-4 py-3">
                    <div>
                      {d.row_count ?? "?"} rows × {d.feature_count ?? "?"} features
                    </div>
                    {d.feature_names.length > 0 && (
                      <div className="text-xs text-slate-500">
                        {d.feature_names.slice(0, 5).join(", ")}
                        {d.feature_names.length > 5 ? "..." : ""}
                      </div>
                    )}
                  </td>
                  <td className="px-4 py-3 space-x-1">
                    {d.target_column ? (
                      <span className="rounded bg-blue-50 px-1.5 py-0.5 text-xs font-mono text-blue-700 dark:bg-blue-950 dark:text-blue-300">
                        target={d.target_column}
                      </span>
                    ) : (
                      <span className="rounded bg-slate-100 px-1.5 py-0.5 text-xs text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                        unlabelled
                      </span>
                    )}
                    {!d.target_column && typeof d.metadata?.suggested_target_column === "string" && (
                      <span
                        title={String(d.metadata?.suggested_target_reason ?? "Suggested optional target column")}
                        className="rounded bg-cyan-50 px-1.5 py-0.5 text-[11px] font-mono text-cyan-700 dark:bg-cyan-950 dark:text-cyan-300"
                      >
                        suggested: {String(d.metadata.suggested_target_column)}
                      </span>
                    )}
                    <StatusBadge value={d.validation_status} />
                    <StatusBadge value={d.execution_mode} />
                  </td>
                  <td className="px-4 py-3 text-right space-x-3">
                    {onPrepareDataset && (
                      <button
                        type="button"
                        onClick={() => onPrepareDataset(d.dataset_id)}
                        className="inline-flex items-center gap-1 text-xs font-medium text-sky-600 hover:underline"
                      >
                        <Sparkles className="h-3.5 w-3.5" />
                        Prepare Data
                      </button>
                    )}
                    <button
                      type="button"
                      disabled={demoMode}
                      onClick={async () => {
                        setError(null);
                        setSuccessMsg(null);
                        try {
                          await api.deleteDataset(d.dataset_id);
                          onRefresh();
                        } catch (err) {
                          setError(err instanceof Error ? err.message : String(err));
                        }
                      }}
                      className="inline-flex items-center gap-1 text-xs text-rose-600 hover:underline disabled:opacity-40"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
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
