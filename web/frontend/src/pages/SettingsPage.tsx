import React, { useState } from "react";
import { InfoTooltip } from "../components/InfoTooltip";
import { StatusBadge } from "../components/StatusBadge";
import { api } from "../services/api";
import type { SettingsPayload } from "../types/api";

interface Props {
  settings: SettingsPayload | null;
  darkMode: boolean;
  demoMode: boolean;
  onToggleDark: () => void;
  onToggleDemo: () => void;
  onRefresh: () => void;
}

export const SettingsPage: React.FC<Props> = ({
  settings,
  darkMode,
  demoMode,
  onToggleDark,
  onToggleDemo,
  onRefresh,
}) => {
  const [host, setHost] = useState("127.0.0.1");
  const [port, setPort] = useState(8765);
  const [secret, setSecret] = useState("");
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handlePair = async (e: React.FormEvent) => {
    e.preventDefault();
    if (demoMode) return;
    setError(null);
    setMessage(null);
    try {
      const res = await api.pairAgent({ host, port, pairing_secret: secret });
      setMessage(`Connected to Local Agent ${res.agent_id ?? ""}`);
      setSecret("");
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleCleanup = async () => {
    if (demoMode) return;
    setError(null);
    setMessage(null);
    try {
      const res = await api.cleanupStorage();
      setMessage(`Retention cleanup removed ${res.removed_audits} old terminal audit(s).`);
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center gap-1">
            <h2 className="text-base font-semibold">Local Agent Status &amp; Pairing</h2>
            <InfoTooltip text="In Local-First Mode, uploaded models and datasets travel directly to this paired agent over localhost and stay inside your approved workspace directory." />
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Start locally with <code>metriva agent start --workspace ./your_workspace</code> and
            enter the displayed pairing secret once.
          </p>

          {message && (
            <div className="mt-3 rounded-lg bg-emerald-50 p-3 text-xs text-emerald-800 dark:bg-emerald-950/40 dark:text-emerald-300">
              {message}
            </div>
          )}
          {error && (
            <div className="mt-3 rounded-lg bg-rose-50 p-3 text-xs text-rose-700 dark:bg-rose-950/50 dark:text-rose-300">
              {error}
            </div>
          )}

          <div className="mt-4 space-y-2.5 text-sm">
            <div className="flex flex-wrap items-center justify-between gap-1">
              <span className="text-slate-500">Status</span>
              <StatusBadge value={settings?.agent.status ?? "disconnected"} />
            </div>
            <div className="flex flex-col gap-0.5 sm:flex-row sm:items-center sm:justify-between sm:gap-4">
              <span className="text-slate-500">Agent Endpoint</span>
              <span className="break-all font-mono text-xs sm:text-sm sm:text-right">
                {settings?.agent.base_url ?? "Not paired"}
              </span>
            </div>
            <div className="flex flex-col gap-0.5 sm:flex-row sm:items-center sm:justify-between sm:gap-4">
              <span className="text-slate-500">Approved Roots</span>
              <span className="break-all font-mono text-xs sm:text-right">
                {settings?.agent.approved_roots?.join(", ") || "None"}
              </span>
            </div>
          </div>

          <form onSubmit={handlePair} className="mt-4 space-y-3 border-t pt-4 dark:border-slate-800">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <input
                type="text"
                value={host}
                onChange={(e) => setHost(e.target.value)}
                placeholder="127.0.0.1"
                className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
              />
              <input
                type="number"
                value={port}
                onChange={(e) => setPort(Number(e.target.value))}
                placeholder="8765"
                className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
              />
            </div>
            <input
              type="password"
              required
              value={secret}
              onChange={(e) => setSecret(e.target.value)}
              placeholder="Local Agent Pairing Secret"
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            />
            <button
              type="submit"
              disabled={demoMode}
              className="rounded-lg bg-sky-600 px-4 py-2 text-sm font-medium text-white hover:bg-sky-700 disabled:opacity-50"
            >
              Pair Local Agent
            </button>
          </form>
        </div>

        <div className="space-y-6">
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <h2 className="text-base font-semibold">Platform &amp; Storage Configuration</h2>
            <dl className="mt-3 space-y-2.5 text-sm">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <dt className="text-slate-500">Default Execution Mode</dt>
                <dd>
                  <StatusBadge value={settings?.default_execution_mode ?? "local_first"} />
                </dd>
              </div>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <dt className="text-slate-500">Server Execution</dt>
                <dd>{settings?.allow_server_execution ? "Opt-In Enabled" : "Disabled"}</dd>
              </div>
              <div className="flex flex-col gap-0.5 sm:flex-row sm:items-center sm:justify-between sm:gap-4">
                <dt className="text-slate-500">Storage Engine</dt>
                <dd className="break-all font-mono text-xs sm:text-sm sm:text-right">
                  {settings?.storage_backend ?? "sqlite"} ({settings?.db_path})
                </dd>
              </div>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <dt className="text-slate-500">Telemetry</dt>
                <dd>{settings?.telemetry_enabled ? "Enabled" : "Disabled (Local-First)"}</dd>
              </div>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <dt className="text-slate-500">MetrivaAI Version</dt>
                <dd className="font-mono">{settings?.version ?? "0.1.0"}</dd>
              </div>
            </dl>
            <button
              type="button"
              disabled={demoMode}
              onClick={handleCleanup}
              className="mt-4 rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-medium hover:bg-slate-100 disabled:opacity-50 dark:border-slate-700 dark:hover:bg-slate-800"
            >
              Run Retention Cleanup
            </button>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <h2 className="text-base font-semibold">UI Preferences</h2>
            <div className="mt-3 space-y-3 text-sm">
              <div className="flex items-center justify-between">
                <span>Color Theme</span>
                <button
                  type="button"
                  onClick={onToggleDark}
                  className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-medium dark:border-slate-700"
                >
                  {darkMode ? "Switch to Light Mode" : "Switch to Dark Mode"}
                </button>
              </div>
              <div className="flex items-center justify-between">
                <div>
                  <div>Development Demo Mode</div>
                  <div className="text-xs text-slate-500">
                    Separated synthetic sample state; disabled cleanly in real audits.
                  </div>
                </div>
                <button
                  type="button"
                  onClick={onToggleDemo}
                  className={`rounded-lg px-3 py-1.5 text-xs font-medium ${
                    demoMode
                      ? "bg-amber-500 text-white"
                      : "border border-slate-300 dark:border-slate-700"
                  }`}
                >
                  {demoMode ? "Exit Demo Mode" : "Enable Demo Mode"}
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
