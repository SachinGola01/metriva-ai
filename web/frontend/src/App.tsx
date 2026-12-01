import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  Box,
  Database,
  History,
  LayoutDashboard,
  PlayCircle,
  Settings,
  ShieldCheck,
} from "lucide-react";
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
  { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
  { id: "models", label: "Models", icon: Box },
  { id: "datasets", label: "Datasets", icon: Database },
  { id: "new-audit", label: "New Audit", icon: PlayCircle },
  { id: "results", label: "Audit Results", icon: Activity },
  { id: "comparison", label: "Model Comparison", icon: BarChart3 },
  { id: "history", label: "Audit History", icon: History },
  { id: "settings", label: "Settings", icon: Settings },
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

  return (
    <div className="flex min-h-screen flex-col md:flex-row">
      <aside className="w-full border-b border-slate-200 bg-white p-4 md:w-64 md:border-b-0 md:border-r dark:border-slate-800 dark:bg-slate-900">
        <div className="mb-6 flex items-center gap-2.5">
          <ShieldCheck className="h-6 w-6 text-sky-600" />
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
                className={`flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium transition ${
                  active
                    ? "bg-sky-50 text-sky-700 dark:bg-sky-950/60 dark:text-sky-300"
                    : "text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800"
                }`}
              >
                <Icon className="h-4 w-4" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="mt-8 rounded-lg border border-slate-200 p-3 text-xs dark:border-slate-800">
          <div className="font-semibold text-slate-600 dark:text-slate-300">Execution Posture</div>
          <div className="mt-1.5 flex items-center justify-between">
            <span>Mode:</span>
            <StatusBadge value={settings?.default_execution_mode ?? "local_first"} />
          </div>
          <div className="mt-1.5 flex items-center justify-between">
            <span>Agent:</span>
            <StatusBadge value={dashboard?.agent_status.status ?? "disconnected"} />
          </div>
        </div>
      </aside>

      <main className="flex-1 p-4 md:p-8">
        <header className="mb-6 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-2xl font-bold tracking-tight">
              {NAV_ITEMS.find((n) => n.id === activeTab)?.label ?? "MetrivaAI"}
            </h1>
            <p className="text-xs text-slate-500">
              Shared Core Engine · Zero Hidden Telemetry · Python &amp; Local Agent Backed
            </p>
          </div>
          {demoMode && (
            <div className="rounded-lg border border-amber-300 bg-amber-50 px-3 py-1.5 text-xs font-semibold text-amber-800 dark:border-amber-800 dark:bg-amber-950/50 dark:text-amber-300">
              DEVELOPMENT DEMO MODE (Synthetic Data Only)
            </div>
          )}
        </header>

        {error && activeTab !== "dashboard" && (
          <div className="mb-4 rounded-lg border border-rose-300 bg-rose-50 p-3 text-xs text-rose-800 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-300">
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
            serverEnabled={settings?.allow_server_execution ?? false}
            onRefresh={loadAll}
            demoMode={demoMode}
          />
        )}
        {activeTab === "datasets" && (
          <DatasetsPage
            datasets={datasets}
            serverEnabled={settings?.allow_server_execution ?? false}
            onRefresh={loadAll}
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
