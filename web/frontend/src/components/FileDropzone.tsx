import React, { useRef, useState } from "react";
import { AlertCircle, CheckCircle2, FileUp, FolderOpen, X } from "lucide-react";

interface Props {
  label: string;
  acceptExtensions: readonly string[];
  maxSizeMb: number;
  selectedFile: File | null;
  onFileSelected: (file: File | null) => void;
  disabled?: boolean;
  progressPct?: number | null;
  statusMessage?: string | null;
  errorMessage?: string | null;
  helperText?: string;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export const FileDropzone: React.FC<Props> = ({
  label,
  acceptExtensions,
  maxSizeMb,
  selectedFile,
  onFileSelected,
  disabled = false,
  progressPct = null,
  statusMessage = null,
  errorMessage = null,
  helperText,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  const validateAndPick = (file: File | null) => {
    if (!file) {
      setLocalError(null);
      onFileSelected(null);
      return;
    }
    const lower = file.name.toLowerCase();
    const dotIdx = lower.lastIndexOf(".");
    const ext = dotIdx >= 0 ? lower.slice(dotIdx) : "";
    if (!ext || !acceptExtensions.includes(ext)) {
      setLocalError(
        `Unsupported file extension '${ext || "none"}'. Allowed formats: ${acceptExtensions.join(", ")}`,
      );
      onFileSelected(null);
      return;
    }
    if (file.size === 0) {
      setLocalError("Selected file is empty (0 bytes). Please choose a non-empty artifact.");
      onFileSelected(null);
      return;
    }
    const maxBytes = maxSizeMb * 1024 * 1024;
    if (file.size > maxBytes) {
      setLocalError(
        `Selected file (${formatBytes(file.size)}) exceeds the maximum limit (${maxSizeMb} MB).`,
      );
      onFileSelected(null);
      return;
    }
    setLocalError(null);
    onFileSelected(file);
  };

  const activeError = errorMessage || localError;

  return (
    <div className="space-y-2.5">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          if (!disabled) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          if (disabled) return;
          const file = e.dataTransfer.files?.[0] ?? null;
          validateAndPick(file);
        }}
        className={`rounded-xl border-2 border-dashed p-5 text-center transition ${
          dragging
            ? "border-sky-500 bg-sky-50/70 dark:bg-sky-950/30"
            : "border-slate-300 bg-slate-50/60 hover:border-sky-400 dark:border-slate-700 dark:bg-slate-800/40"
        } ${disabled ? "cursor-not-allowed opacity-60" : "cursor-pointer"}`}
        onClick={() => {
          if (!disabled) inputRef.current?.click();
        }}
      >
        <input
          ref={inputRef}
          type="file"
          aria-label={label}
          accept={acceptExtensions.join(",")}
          disabled={disabled}
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0] ?? null;
            validateAndPick(file);
            e.target.value = "";
          }}
        />
        <div className="mx-auto mb-2 flex h-10 w-10 items-center justify-center rounded-full bg-sky-100 text-sky-600 dark:bg-sky-900/50 dark:text-sky-300">
          <FileUp className="h-5 w-5" />
        </div>
        <div className="text-sm font-medium text-slate-800 dark:text-slate-100">{label}</div>
        <p className="mt-1 text-xs text-slate-500">
          Drag &amp; drop a file here, or click to select from your computer (max {maxSizeMb} MB).
        </p>
        <div className="mt-3 flex flex-wrap items-center justify-center gap-2">
          <button
            type="button"
            disabled={disabled}
            onClick={(e) => {
              e.stopPropagation();
              inputRef.current?.click();
            }}
            className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3.5 py-1.5 text-xs font-medium text-white shadow-sm hover:bg-sky-700 disabled:opacity-50"
          >
            <FolderOpen className="h-3.5 w-3.5" />
            Browse Files
          </button>
          <span className="text-[11px] text-slate-500">
            Formats: {acceptExtensions.join(", ")}
          </span>
        </div>
        {helperText && <p className="mt-2 text-[11px] text-slate-400">{helperText}</p>}
      </div>

      {selectedFile && (
        <div className="flex items-center justify-between gap-3 rounded-lg border border-slate-200 bg-white px-3.5 py-2.5 text-sm shadow-sm dark:border-slate-700 dark:bg-slate-800">
          <div className="min-w-0">
            <div className="truncate font-medium text-slate-800 dark:text-slate-100">
              {selectedFile.name}
            </div>
            <div className="text-xs text-slate-500">{formatBytes(selectedFile.size)}</div>
          </div>
          <button
            type="button"
            aria-label="Clear selected file"
            disabled={disabled}
            onClick={() => {
              setLocalError(null);
              onFileSelected(null);
            }}
            className="inline-flex items-center gap-1 rounded-md border border-slate-200 px-2 py-1 text-xs text-slate-600 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-700"
          >
            <X className="h-3.5 w-3.5" />
            Clear
          </button>
        </div>
      )}

      {progressPct !== null && (
        <div className="space-y-1">
          <div className="flex justify-between text-xs font-medium text-sky-700 dark:text-sky-300">
            <span>Transferring directly to Local Agent...</span>
            <span>{Math.min(100, Math.max(0, Math.round(progressPct)))}%</span>
          </div>
          <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-700">
            <div
              className="h-full bg-sky-600 transition-all"
              style={{ width: `${Math.min(100, Math.max(0, progressPct))}%` }}
            />
          </div>
        </div>
      )}

      {statusMessage && !activeError && (
        <div className="flex items-start gap-2 rounded-lg border border-emerald-200 bg-emerald-50 p-2.5 text-xs text-emerald-800 dark:border-emerald-900 dark:bg-emerald-950/40 dark:text-emerald-300">
          <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{statusMessage}</span>
        </div>
      )}

      {activeError && (
        <div className="flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 p-2.5 text-xs text-rose-700 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-300">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{activeError}</span>
        </div>
      )}
    </div>
  );
};
