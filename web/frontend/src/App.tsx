import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  Box,
  ChevronsLeft,
  ChevronsRight,
  Database,
  History,
  LayoutDashboard,
  Menu,
  PlayCircle,
  RefreshCw,
  Settings,
  Sparkles,
  WifiOff,
  X,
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
import { DataPreparationPage } from "./pages/DataPreparationPage";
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
  { id: "prepare", label: "Prepare Data", icon: Sparkles, subtitle: "Inspect messy datasets, check model compatibility, and apply safe repairs" },
  { id: "new-audit", label: "New Audit", icon: PlayCircle, subtitle: "Configure and run a local-first ML audit pipeline" },
  { id: "results", label: "Audit Results", icon: Activity, subtitle: "Inspect Model Health Score, metrics, and reports" },
  { id: "comparison", label: "Model Comparison", icon: BarChart3, subtitle: "Benchmark and rank multiple candidate models" },
  { id: "history", label: "Audit History", icon: History, subtitle: "Search and revisit historical audit runs" },
  { id: "settings", label: "Settings", icon: Settings, subtitle: "Local Agent pairing, storage retention, and UI preferences" },
];

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState("dashboard");
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [tabletExpanded, setTabletExpanded] = useState(false);
  const [darkMode, setDarkMode] = useState(false);
  const [demoMode, setDemoMode] = useState(false);

  const [dashboard, setDashboard] = useState<DashboardOverview | null>(null);
  const [models, setModels] = useState<RegisteredModel[]>([]);
  const [datasets, setDatasets] = useState<RegisteredDataset[]>([]);
  const [audits, setAudits] = useState<WebAuditRecord[]>([]);
  const [comparisons, setComparisons] = useState<ComparisonRecord[]>([]);
  const [settings, setSettings] = useState<SettingsPayload | null>(null);
  const [selectedAudit, setSelectedAudit] = useState<WebAuditRecord | null>(null);
  const [prepDatasetId, setPrepDatasetId] = useState<string | null>(null);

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
  const handleSelectTab = (tabId: string) => {
    setActiveTab(tabId);
    setMobileNavOpen(false);
  };

  return (
    <div className="flex min-h-screen w-full bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100">
      {mobileNavOpen && (
        <button
          type="button"
          aria-label="Close navigation backdrop"
          onClick={() => setMobileNavOpen(false)}
          className="fixed inset-0 z-30 bg-slate-950/50 backdrop-blur-[1px] md:hidden"
        />
      )}

      <aside
        aria-label="Sidebar Navigation"
        className={`metriva-sidebar-bg fixed inset-y-0 left-0 z-40 flex h-screen shrink-0 flex-col border-r border-slate-800/90 text-slate-100 transition-all duration-200 md:sticky md:top-0 md:z-20 md:translate-x-0 ${
          mobileNavOpen ? "w-[260px] translate-x-0 shadow-2xl" : "w-[260px] -translate-x-full"
        } ${tabletExpanded ? "md:w-[260px]" : "md:w-20"} lg:w-[260px]`}
      >
        <div
          className={`flex items-center border-b border-white/10 p-4 ${
            tabletExpanded ? "justify-between" : "justify-between md:justify-center lg:justify-between"
          }`}
        >
          <div className="flex items-center gap-3 min-w-0">
            <div className="flex h-11 w-11 shrink-0 items-center justify-center overflow-hidden rounded-xl bg-slate-950/90 ring-1 ring-cyan-400/30 shadow-glow">
              <img
                src="/metriva-logo.png"
                alt="MetrivaAI Official Logo"
                className="h-full w-full object-contain"
              />
            </div>
            <div className={tabletExpanded ? "block min-w-0" : "min-w-0 md:hidden lg:block"}>
              <div className="truncate text-base font-bold tracking-tight text-white">
                Metriva<span className="bg-gradient-to-r from-cyan-400 to-violet-400 bg-clip-text text-transparent">AI</span>
              </div>
              <div className="truncate text-[11px] text-slate-400">Local-First ML Auditing</div>
            </div>
          </div>

          <button
            type="button"
            aria-label="Close navigation menu"
            onClick={() => setMobileNavOpen(false)}
            className="rounded-lg p-1.5 text-slate-300 hover:bg-white/10 md:hidden"
          >
            <X className="h-5 w-5" />
          </button>

          <button
            type="button"
            aria-label={tabletExpanded ? "Collapse sidebar" : "Expand sidebar"}
            onClick={() => setTabletExpanded((prev) => !prev)}
            className="hidden rounded-lg p-1.5 text-slate-300 hover:bg-white/10 md:inline-flex lg:hidden"
          >
            {tabletExpanded ? <ChevronsLeft className="h-4 w-4" /> : <ChevronsRight className="h-4 w-4" />}
          </button>
        </div>

        <nav aria-label="Primary Navigation" className="flex-1 space-y-1 overflow-y-auto px-3 py-4">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                title={item.label}
                aria-current={active ? "page" : undefined}
                onClick={() => handleSelectTab(item.id)}
                className={`flex w-full items-center gap-2.5 rounded-xl px-3 py-2.5 text-sm font-medium transition ${
                  tabletExpanded ? "justify-start" : "justify-start md:justify-center lg:justify-start"
                } ${
                  active
                    ? "metriva-active-nav text-white shadow-glow"
                    : "text-slate-300 hover:bg-white/10 hover:text-white"
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span className={tabletExpanded ? "truncate" : "truncate md:sr-only lg:not-sr-only"}>
                  {item.label}
                </span>
              </button>
            );
          })}
        </nav>

        <div className="mt-auto border-t border-white/10 p-3.5">
          <div
            className={`rounded-xl border border-white/10 bg-white/[0.04] p-3 text-xs backdrop-blur-sm ${
              tabletExpanded ? "block" : "md:hidden lg:block"
            }`}
          >
            <div className="flex items-center font-semibold text-slate-100">
              Execution Posture
              <InfoTooltip text="Mode A (Local-First) keeps all models and datasets on your computer using your localhost Local Agent. MetrivaAI never silently switches to remote server uploads." />
            </div>
            <div className="mt-2.5 flex items-center justify-between gap-2">
              <span className="text-slate-400">Mode:</span>
              <StatusBadge value={settings?.default_execution_mode ?? "local_first"} />
            </div>
            <div className="mt-2 flex items-center justify-between gap-2">
              <span className="text-slate-400">Agent:</span>
              <StatusBadge value={dashboard?.agent_status.status ?? "disconnected"} />
            </div>
            {!agentOnline && !demoMode && (
              <button
                type="button"
                onClick={() => handleSelectTab("settings")}
                className="mt-3 flex w-full items-center justify-center gap-1.5 rounded-lg border border-cyan-400/30 bg-cyan-500/15 px-2.5 py-1.5 text-[11px] font-medium text-cyan-200 hover:bg-cyan-500/25"
              >
                <WifiOff className="h-3.5 w-3.5" />
                Connect Local Agent
              </button>
            )}
          </div>

          {!tabletExpanded && (
            <div className="hidden flex-col items-center gap-2 md:flex lg:hidden">
              <span
                title={`Execution Mode: ${settings?.default_execution_mode ?? "local_first"} | Agent: ${
                  dashboard?.agent_status.status ?? "disconnected"
                }`}
                className={`h-2.5 w-2.5 rounded-full ${
                  agentOnline ? "bg-emerald-400" : "bg-rose-400"
                }`}
              />
              {!agentOnline && !demoMode && (
                <button
                  type="button"
                  title="Connect Local Agent"
                  aria-label="Connect Local Agent in Settings"
                  onClick={() => handleSelectTab("settings")}
                  className="rounded-lg border border-cyan-400/30 bg-cyan-500/15 p-1.5 text-cyan-200 hover:bg-cyan-500/25"
                >
                  <WifiOff className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
          )}
        </div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <div className="metriva-sidebar-bg sticky top-0 z-20 flex items-center justify-between gap-3 border-b border-slate-800 px-4 py-3 text-white md:hidden">
          <div className="flex items-center gap-2.5 min-w-0">
            <button
              type="button"
              aria-label="Open navigation menu"
              onClick={() => setMobileNavOpen(true)}
              className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-white/15 text-slate-200 hover:bg-white/10"
            >
              <Menu className="h-4 w-4" />
            </button>
            <div className="flex h-8 w-8 shrink-0 items-center justify-center overflow-hidden rounded-lg bg-slate-950 ring-1 ring-cyan-400/30">
              <img
                src="/metriva-logo.png"
                alt="MetrivaAI Official Logo"
                className="h-full w-full object-contain"
              />
            </div>
            <span className="truncate text-sm font-bold tracking-tight">MetrivaAI</span>
          </div>
          <StatusBadge value={dashboard?.agent_status.status ?? "disconnected"} />
        </div>

        <main className="min-w-0 flex-1 p-4 sm:p-6 lg:p-8">
          <header className="mb-6 flex flex-wrap items-center justify-between gap-4 border-b border-slate-200/80 pb-5 dark:border-slate-800">
            <div className="min-w-0">
              <h1 className="text-xl font-bold tracking-tight sm:text-2xl">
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
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 shadow-sm hover:bg-slate-100 disabled:opacity-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
                Refresh
              </button>
              <button
                type="button"
                onClick={() => handleSelectTab("new-audit")}
                className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-cyan-500 via-blue-600 to-violet-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-glow hover:opacity-95"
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
            onPrepareDataset={(id) => {
              setPrepDatasetId(id);
              handleSelectTab("prepare");
            }}
            demoMode={demoMode}
          />
        )}
        {activeTab === "prepare" && (
          <DataPreparationPage
            datasets={datasets}
            models={models}
            initialDatasetId={prepDatasetId}
            onRefresh={loadAll}
            onNavigateToAudit={(id) => {
              if (id) setPrepDatasetId(id);
              handleSelectTab("new-audit");
            }}
            demoMode={demoMode}
          />
        )}
        {activeTab === "new-audit" && (
          <NewAuditPage
            models={models}
            datasets={datasets}
            initialDatasetId={prepDatasetId}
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
            audits={audits}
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
    </div>
  );
};

export default App;
