import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  Box,
  Database,
  History,
  LayoutDashboard,
  PlayCircle,
  RefreshCw,
  Settings,
  ShieldCheck,
  WifiOff,
} from "lucide-react";
import { InfoTooltip } from "./components/InfoTooltip";
import { StatusBadge } from "./components/StatusBadge";
import {
  DEMO_AUDITS,
  DEMO_COMPARISONS,
  DEMO_DASHBOARD,
  DEMO_DATASETS,
  DEMO_MODELS,
} from "./data/demoData";
import { AuditResultsPage } from "./pages/AuditResultsPage";
import { ComparisonPage } from "./pages/ComparisonPage";
import { DashboardPage } from "./pages/DashboardPage";
import { DatasetsPage } from "./pages/DatasetsPage";
import { HistoryPage } from "./pages/HistoryPage";
import { ModelsPage } from "./pages/ModelsPage";
import { NewAuditPage } from "./pages/NewAuditPage";
import { SettingsPage } from "./pages/SettingsPage";
import { api } from "./services/api";
import type {
  ComparisonRecord,
  DashboardOverview,
  RegisteredDataset,
  RegisteredModel,
  SettingsPayload,
  WebAuditRecord,
} from "./types/api";

const NAV_ITEMS = [
  { id: "dashboard", label: "Dashboard", icon: LayoutDashboard, subtitle: "Health overview, agent status, and recent runs" },
  { id: "models", label: "Models", icon: Box, subtitle: "Select, upload, inspect, and manage local ML models" },
  { id: "datasets", label: "Datasets", icon: Database, subtitle: "Upload or register evaluation & drift datasets locally" },
  { id: "new-audit", label: "New Audit", icon: PlayCircle, subtitle: "Configure and run a local-first ML audit pipeline" },
  { id: "results", label: "Audit Results", icon: Activity, subtitle: "Inspect Model Health Score, metrics, and reports" },
  { id: "comparison", label: "Model Comparison", icon: BarChart3, subtitle: "Benchmark and rank multiple candidate models" },
  { id: "history", label: "Audit History", icon: History, subtitle: "Search and revisit historical audit runs" },
  { id: "settings", label: "Settings", icon: Settings, subtitle: "Local Agent pairing, storage retention, and UI preferences" },
];

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState("dashboard");
  const [darkMode, setDarkMode] = useState(false);
  const [demoMode, setDemoMode] = useState(false);

  const [dashboard, setDashboard] = useState<DashboardOverview | null>(null);
  const [models, setModels] = useState<RegisteredModel[]>([]);
  const [datasets, setDatasets] = useState<RegisteredDataset[]>([]);
  const [audits, setAudits] = useState<WebAuditRecord[]>([]);
  const [comparisons, setComparisons] = useState<ComparisonRecord[]>([]);
  const [settings, setSettings] = useState<SettingsPayload | null>(null);
  const [selectedAudit, setSelectedAudit] = useState<WebAuditRecord | null>(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [search, setSearch] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [domainFilter, setDomainFilter] = useState("");

  useEffect(() => {
    document.documentElement.classList.toggle("dark", darkMode);
  }, [darkMode]);

  const loadAll = useCallback(async () => {
    if (demoMode) {
      setDashboard(DEMO_DASHBOARD);
      setModels(DEMO_MODELS);
      setDatasets(DEMO_DATASETS);
      setAudits(DEMO_AUDITS);
      setComparisons(DEMO_COMPARISONS);
      setSettings({
        default_execution_mode: "local_first",
        allow_server_execution: false,
        max_upload_size_mb: 50,
        storage_backend: "demo",
        db_path: "demo-memory",
        retention_max_age_days: 30,
        retention_max_audits: 200,
        telemetry_enabled: false,
        version: "0.1.0",
        agent: DEMO_DASHBOARD.agent_status,
      });
      setSelectedAudit(DEMO_AUDITS[0]);
      setError(null);
      return;
    }

    setLoading(true);
    try {
      const [dashRes, modRes, dsRes, audRes, compRes, setRes] = await Promise.all([
        api.getDashboard(),
        api.listModels(),
        api.listDatasets(),
        api.listAudits({ limit: 50 }),
        api.listComparisons(),
        api.getSettings(),
      ]);
      setDashboard(dashRes);
      setModels(modRes.items);
      setDatasets(dsRes.items);
      setAudits(audRes.items);
      setComparisons(compRes.items);
      setSettings(setRes);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, [demoMode]);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  useEffect(() => {
    if (
      demoMode ||
      !selectedAudit ||
      (selectedAudit.status !== "queued" && selectedAudit.status !== "running")
    ) {
      return;
    }
    const timer = window.setInterval(async () => {
      try {
        const fresh = await api.getAudit(selectedAudit.audit_id);
        setSelectedAudit(fresh);
        if (fresh.status !== "queued" && fresh.status !== "running") {
          loadAll();
        }
      } catch {
        // ignore transient polling error
      }
    }, 1000);
    return () => window.clearInterval(timer);
  }, [demoMode, selectedAudit, loadAll]);

  const handleOpenAudit = async (auditId: string) => {
    if (demoMode) {
      const hit = DEMO_AUDITS.find((a) => a.audit_id === auditId) ?? DEMO_AUDITS[0];
      setSelectedAudit(hit);
      setActiveTab("results");
      return;
    }
    try {
      const rec = await api.getAudit(auditId);
      setSelectedAudit(rec);
      setError(null);
      setActiveTab("results");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const currentNav = NAV_ITEMS.find((n) => n.id === activeTab);
  const agentOnline = dashboard?.agent_status.connected ?? false;

  return (
    <div className="flex min-h-screen flex-col bg-slate-50 text-slate-900 md:flex-row dark:bg-slate-950 dark:text-slate-100">
      <aside className="w-full shrink-0 border-b border-slate-200 bg-white p-5 md:w-68 md:border-b-0 md:border-r dark:border-slate-800 dark:bg-slate-900">
        <div className="mb-7 flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-sky-600 text-white shadow-sm">
            <ShieldCheck className="h-5 w-5" />
          </div>
          <div>
            <div className="text-base font-bold tracking-tight">MetrivaAI</div>
            <div className="text-xs text-slate-500">Local-First ML Auditing</div>
          </div>
        </div>

        <nav aria-label="Primary Navigation" className="space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`flex w-full items-center gap-2.5 rounded-xl px-3.5 py-2.5 text-sm font-medium transition ${
                  active
                    ? "bg-sky-600 text-white shadow-sm"
                    : "text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800"
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="mt-7 rounded-xl border border-slate-200 bg-slate-50/70 p-3.5 text-xs dark:border-slate-800 dark:bg-slate-800/40">
          <div className="flex items-center font-semibold text-slate-700 dark:text-slate-200">
            Execution Posture
            <InfoTooltip text="Mode A (Local-First) keeps all models and datasets on your computer using your localhost Local Agent. MetrivaAI never silently switches to remote server uploads." />
          </div>
          <div className="mt-2.5 flex items-center justify-between">
            <span className="text-slate-500">Mode:</span>
            <StatusBadge value={settings?.default_execution_mode ?? "local_first"} />
          </div>
          <div className="mt-2 flex items-center justify-between">
            <span className="text-slate-500">Agent:</span>
            <StatusBadge value={dashboard?.agent_status.status ?? "disconnected"} />
          </div>
          {!agentOnline && !demoMode && (
            <button
              type="button"
              onClick={() => setActiveTab("settings")}
              className="mt-3 flex w-full items-center justify-center gap-1.5 rounded-lg border border-amber-300 bg-amber-50 px-2.5 py-1.5 text-[11px] font-medium text-amber-800 hover:bg-amber-100 dark:border-amber-800 dark:bg-amber-950/50 dark:text-amber-300"
            >
              <WifiOff className="h-3.5 w-3.5" />
              Connect Local Agent
            </button>
          )}
        </div>
      </aside>

      <main className="min-w-0 flex-1 p-5 md:p-8">
        <header className="mb-6 flex flex-wrap items-center justify-between gap-4 border-b border-slate-200/80 pb-5 dark:border-slate-800">
          <div>
            <h1 className="text-2xl font-bold tracking-tight">
              {currentNav?.label ?? "MetrivaAI"}
            </h1>
            <p className="mt-1 text-xs text-slate-500">
              {currentNav?.subtitle ??
                "Shared Core Engine · Zero Hidden Telemetry · Local Agent Backed"}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2.5">
            {demoMode && (
              <div className="rounded-lg border border-amber-300 bg-amber-50 px-3 py-1.5 text-xs font-semibold text-amber-800 dark:border-amber-800 dark:bg-amber-950/50 dark:text-amber-300">
                DEVELOPMENT DEMO MODE (Synthetic Data Only)
              </div>
            )}
            <button
              type="button"
              onClick={loadAll}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 shadow-sm hover:bg-slate-100 disabled:opacity-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
              Refresh
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("new-audit")}
              className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3.5 py-1.5 text-xs font-medium text-white shadow-sm hover:bg-sky-700"
            >
              <PlayCircle className="h-3.5 w-3.5" />
              Launch New Audit
            </button>
          </div>
        </header>

        {error && activeTab !== "dashboard" && (
          <div className="mb-5 rounded-xl border border-rose-300 bg-rose-50 p-3.5 text-xs text-rose-800 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-300">
            Backend connection / API error: {error}
          </div>
        )}

        {activeTab === "dashboard" && (
          <DashboardPage
            data={dashboard}
            loading={loading}
            error={error}
            onOpenAudit={handleOpenAudit}
            onNavigate={setActiveTab}
          />
        )}
        {activeTab === "models" && (
          <ModelsPage
            models={models}
            audits={audits}
            agentStatus={dashboard?.agent_status ?? null}
            maxUploadSizeMb={settings?.max_upload_size_mb ?? 500}
            serverEnabled={settings?.allow_server_execution ?? false}
            onRefresh={loadAll}
            onOpenSettings={() => setActiveTab("settings")}
            demoMode={demoMode}
          />
        )}
        {activeTab === "datasets" && (
          <DatasetsPage
            datasets={datasets}
            agentStatus={dashboard?.agent_status ?? null}
            maxUploadSizeMb={settings?.max_upload_size_mb ?? 100}
            serverEnabled={settings?.allow_server_execution ?? false}
            onRefresh={loadAll}
            onOpenSettings={() => setActiveTab("settings")}
            demoMode={demoMode}
          />
        )}
        {activeTab === "new-audit" && (
          <NewAuditPage
            models={models}
            datasets={datasets}
            agentStatus={dashboard?.agent_status ?? null}
            serverEnabled={settings?.allow_server_execution ?? false}
            onAuditStarted={(rec) => {
              setSelectedAudit(rec);
              setActiveTab("results");
              loadAll();
            }}
            onNavigate={setActiveTab}
            demoMode={demoMode}
          />
        )}
        {activeTab === "results" && (
          <AuditResultsPage
            audit={selectedAudit}
            demoMode={demoMode}
            onCancel={async (id) => {
              try {
                await api.cancelAudit(id);
                const fresh = await api.getAudit(id);
                setSelectedAudit(fresh);
                setError(null);
                loadAll();
              } catch (err) {
                setError(err instanceof Error ? err.message : String(err));
              }
            }}
          />
        )}
        {activeTab === "comparison" && (
          <ComparisonPage
            models={models}
            datasets={datasets}
            comparisons={comparisons}
            serverEnabled={settings?.allow_server_execution ?? false}
            onCompared={loadAll}
            demoMode={demoMode}
          />
        )}
        {activeTab === "history" && (
          <HistoryPage
            audits={audits}
            search={search}
            statusFilter={statusFilter}
            domainFilter={domainFilter}
            onSearchChange={setSearch}
            onStatusFilterChange={setStatusFilter}
            onDomainFilterChange={setDomainFilter}
            onOpenAudit={handleOpenAudit}
            demoMode={demoMode}
          />
        )}
        {activeTab === "settings" && (
          <SettingsPage
            settings={settings}
            darkMode={darkMode}
            demoMode={demoMode}
            onToggleDark={() => setDarkMode((d) => !d)}
            onToggleDemo={() => setDemoMode((d) => !d)}
            onRefresh={loadAll}
          />
        )}
      </main>
    </div>
  );
};

export default App;
