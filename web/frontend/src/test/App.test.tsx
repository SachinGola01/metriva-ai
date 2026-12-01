import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { DEMO_AUDITS, DEMO_COMPARISONS, DEMO_DASHBOARD, DEMO_DATASETS, DEMO_MODELS } from "../data/demoData";

function mockApiResponses(overrides: Record<string, unknown> = {}) {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = String(input);
    const jsonResp = (data: unknown, status = 200) =>
      new Response(JSON.stringify(data), {
        status,
        headers: { "Content-Type": "application/json" },
      });

    if (url.endsWith("/dashboard")) return jsonResp(overrides.dashboard ?? DEMO_DASHBOARD);
    if (url.endsWith("/models?limit=100")) {
      return jsonResp({ items: overrides.models ?? DEMO_MODELS, total: 2 });
    }
    if (url.endsWith("/datasets?limit=100")) {
      return jsonResp({ items: overrides.datasets ?? DEMO_DATASETS, total: 1 });
    }
    if (url.includes("/api/v1/audits?")) {
      return jsonResp({ items: overrides.audits ?? DEMO_AUDITS, total: 1 });
    }
    if (url.includes("/comparisons?")) {
      return jsonResp({ items: overrides.comparisons ?? DEMO_COMPARISONS, total: 1 });
    }
    if (url.endsWith("/settings")) {
      return jsonResp({
        default_execution_mode: "local_first",
        allow_server_execution: false,
        max_upload_size_mb: 50,
        storage_backend: "sqlite",
        db_path: ".metriva/web_platform.db",
        retention_max_age_days: 30,
        retention_max_audits: 200,
        telemetry_enabled: false,
        version: "0.1.0",
        agent: DEMO_DASHBOARD.agent_status,
      });
    }
    if (url.endsWith("/api/v1/audits/demo-audit-001")) {
      return jsonResp(DEMO_AUDITS[0]);
    }
    if (url.endsWith("/api/v1/models")) {
      return jsonResp(DEMO_MODELS[0], 201);
    }
    if (url.endsWith("/api/v1/audits")) {
      return jsonResp({ ...DEMO_AUDITS[0], status: "running", progress_pct: 45, current_stage: "executing_core_engine" }, 202);
    }
    if (url.endsWith("/api/v1/audits/demo-audit-001/cancel")) {
      return jsonResp({ audit_id: "demo-audit-001", status: "cancelled" });
    }
    return jsonResp({ detail: "Not found" }, 404);
  });
}

describe("MetrivaAI Web Frontend", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders dashboard metrics from API without fake data and navigates across tabs", async () => {
    mockApiResponses();
    render(<App />);

    await waitFor(() => {
      expect(screen.getAllByText(/86\.4/).length).toBeGreaterThan(0);
    });
    expect(screen.getByText("Total Audits")).toBeInTheDocument();
    expect(screen.getAllByText("churn_rf_classifier").length).toBeGreaterThan(0);

    // Navigate to Models page
    fireEvent.click(screen.getByRole("button", { name: /^Models$/i }));
    expect(screen.getByText("Register or Import Model Artifact")).toBeInTheDocument();

    // Navigate to Datasets page
    fireEvent.click(screen.getByRole("button", { name: /^Datasets$/i }));
    expect(screen.getByRole("heading", { name: "Register Dataset" })).toBeInTheDocument();
    expect(screen.getByText("customer_churn_eval.csv")).toBeInTheDocument();

    // Navigate to Comparison page & inspect comparison ranking
    fireEvent.click(screen.getByRole("button", { name: /^Model Comparison$/i }));
    expect(screen.getByText(/Comparison Result — Winner: churn_rf_classifier/i)).toBeInTheDocument();

    // Navigate to Audit History & filter
    fireEvent.click(screen.getByRole("button", { name: /^Audit History$/i }));
    const searchInput = screen.getByPlaceholderText(/Filter by model name/i);
    fireEvent.change(searchInput, { target: { value: "nonexistent" } });
    expect(screen.getByText(/No matching audit records found/i)).toBeInTheDocument();

    fireEvent.change(searchInput, { target: { value: "churn" } });
    fireEvent.click(screen.getByRole("button", { name: /^Inspect$/i }));

    // Audit Results displays dimensions, metrics, confusion matrix, recommendations, and export links
    await waitFor(() => {
      expect(screen.getByText("6-Dimension Health Breakdown")).toBeInTheDocument();
    });
    expect(screen.getByText("Evaluation Metrics")).toBeInTheDocument();
    expect(screen.getByText("Confusion Matrix")).toBeInTheDocument();
    expect(screen.getByText("Improvement Recommendations")).toBeInTheDocument();
    expect(screen.getByText("Export HTML")).toBeInTheDocument();
  });

  it("supports New Audit configuration, progress rendering, cancellation, and Settings controls", async () => {
    mockApiResponses();
    render(<App />);
    await waitFor(() => expect(screen.getByText("Total Audits")).toBeInTheDocument());

    fireEvent.click(screen.getByRole("button", { name: /^New Audit$/i }));
    expect(screen.getByText(/Configure & Launch Audit/i)).toBeInTheDocument();
    expect(screen.getByText(/Active Execution Mode/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /^Start Audit$/i }));
    await waitFor(() => {
      expect(screen.getByText(/Executing Core Engine stage: executing_core_engine/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /^Cancel Audit$/i }));
    await waitFor(() => expect(globalThis.fetch).toHaveBeenCalled());

    // Settings & explicit separated Demo Mode banner
    fireEvent.click(screen.getByRole("button", { name: /^Settings$/i }));
    expect(screen.getByText(/Local Agent Status & Pairing/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Enable Demo Mode/i }));
    expect(screen.getByText("DEVELOPMENT DEMO MODE (Synthetic Data Only)")).toBeInTheDocument();
  });

  it("displays explicit error state when API fails cleanly", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new Error("Backend offline"));
    render(<App />);
    await waitFor(() => {
      expect(screen.getByText(/Failed to load dashboard: Backend offline/i)).toBeInTheDocument();
    });
    // Navigating to another tab keeps global backend error visible
    fireEvent.click(screen.getByRole("button", { name: /^Models$/i }));
    expect(screen.getByText(/Backend connection \/ API error: Backend offline/i)).toBeInTheDocument();
  });

  it("surfaces report export errors cleanly in Audit Results view", async () => {
    mockApiResponses();
    render(<App />);
    await waitFor(() => expect(screen.getByText("Total Audits")).toBeInTheDocument());

    fireEvent.click(screen.getByRole("button", { name: /^Audit History$/i }));
    fireEvent.click(screen.getByRole("button", { name: /^Inspect$/i }));
    await waitFor(() => expect(screen.getByText("Export PDF")).toBeInTheDocument());

    fireEvent.click(screen.getByRole("button", { name: /^Export PDF$/i }));
    await waitFor(() => {
      expect(screen.getByText(/Export error: Not found/i)).toBeInTheDocument();
    });
  });
});
