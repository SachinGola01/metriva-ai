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
    if (url.endsWith("/api/v1/agent/session")) {
      return jsonResp({
        agent_id: "agent-demo",
        base_url: "http://127.0.0.1:8765",
        access_token: "ephemeral-agent-token",
        max_model_size_mb: 500,
        max_dataset_size_mb: 100,
        approved_roots: ["E:/MetrivaAi/metriva-ai"],
        execution_mode: "local_first",
      });
    }
    return jsonResp({ detail: "Not found" }, 404);
  });
}

describe("MetrivaAI Web Frontend", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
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

  it("uploads a valid model directly to Local Agent without calling server fallback", async () => {
    const fetchSpy = mockApiResponses();
    const xhrCalls: Array<{ method: string; url: string; auth: string | null }> = [];

    class MockXHR {
      upload = { onprogress: null as ((evt: ProgressEvent) => void) | null };
      onload: (() => void) | null = null;
      onerror: (() => void) | null = null;
      onabort: (() => void) | null = null;
      status = 200;
      responseText = JSON.stringify({
        resolved_path: "E:/MetrivaAi/metriva-ai/.metriva_uploads/models/abc12345_classifier.joblib",
        filename: "classifier.joblib",
        sanitized_filename: "classifier.joblib",
        size_bytes: 128,
        detected_format: "joblib",
        inferred_framework: "scikit_learn",
        candidate_frameworks: ["scikit_learn"],
        missing_dependencies: [],
        requires_trust_opt_in: true,
        sha256_prefix: "deadbeef12345678",
        warnings: [],
        overwritten: false,
      });
      private _method = "";
      private _url = "";
      private _auth: string | null = null;

      open(method: string, url: string) {
        this._method = method;
        this._url = url;
      }

      setRequestHeader(key: string, value: string) {
        if (key.toLowerCase() === "authorization") {
          this._auth = value;
        }
      }

      send(_body: Document | XMLHttpRequestBodyInit | null) {
        xhrCalls.push({ method: this._method, url: this._url, auth: this._auth });
        if (this.upload.onprogress) {
          this.upload.onprogress({
            lengthComputable: true,
            loaded: 128,
            total: 128,
          } as ProgressEvent);
        }
        this.onload?.();
      }
    }

    vi.stubGlobal("XMLHttpRequest", MockXHR);

    render(<App />);
    await waitFor(() => expect(screen.getByText("Total Audits")).toBeInTheDocument());

    fireEvent.click(screen.getByRole("button", { name: /^Models$/i }));
    const fileInput = screen.getByLabelText("Select Trained Model File") as HTMLInputElement;

    // Rejects unsupported extension client-side
    const badFile = new File([new Uint8Array([1, 2])], "bad.exe", { type: "application/octet-stream" });
    fireEvent.change(fileInput, { target: { files: [badFile] } });
    expect(screen.getByText(/Unsupported file extension '\.exe'/i)).toBeInTheDocument();

    // Rejects empty 0-byte file client-side
    const emptyFile = new File([], "empty.joblib", { type: "application/octet-stream" });
    fireEvent.change(fileInput, { target: { files: [emptyFile] } });
    expect(screen.getByText(/Selected file is empty \(0 bytes\)/i)).toBeInTheDocument();

    // Selects valid model file
    const validFile = new File([new Uint8Array([1, 2, 3, 4])], "classifier.joblib", {
      type: "application/octet-stream",
    });
    fireEvent.change(fileInput, { target: { files: [validFile] } });
    expect(screen.getByText("classifier.joblib")).toBeInTheDocument();
    expect(screen.getByText(/Detected Format: joblib/i)).toBeInTheDocument();

    // Confirm trust and submit registration
    const trustBox = screen.getByLabelText(/Explicitly trust executable/i);
    fireEvent.click(trustBox);
    fireEvent.click(screen.getByRole("button", { name: /^Register Model$/i }));

    await waitFor(() => {
      expect(xhrCalls).toHaveLength(1);
    });
    expect(xhrCalls[0].url).toBe("http://127.0.0.1:8765/upload/model");
    expect(xhrCalls[0].auth).toBe("Bearer ephemeral-agent-token");
    expect(fetchSpy.mock.calls.some(([u]) => String(u).includes("/api/v1/models/upload"))).toBe(false);
    await waitFor(() => {
      expect(screen.getByText(/Registered 'churn_rf_classifier'/i)).toBeInTheDocument();
    });
  });

  it("blocks local-first upload without server fallback when Local Agent is disconnected and renders New Audit guidance", async () => {
    const fetchSpy = mockApiResponses({
      dashboard: {
        ...DEMO_DASHBOARD,
        agent_status: { ...DEMO_DASHBOARD.agent_status, connected: false, status: "disconnected" },
      },
    });
    render(<App />);
    await waitFor(() => expect(screen.getByText("Total Audits")).toBeInTheDocument());

    fireEvent.click(screen.getByRole("button", { name: /^Models$/i }));
    expect(screen.getByText("Local Agent Disconnected")).toBeInTheDocument();

    const fileInput = screen.getByLabelText("Select Trained Model File") as HTMLInputElement;
    const validFile = new File([new Uint8Array([1, 2, 3])], "local_model.onnx", {
      type: "application/octet-stream",
    });
    fireEvent.change(fileInput, { target: { files: [validFile] } });
    fireEvent.click(screen.getByRole("button", { name: /^Register Model$/i }));

    expect(screen.getByText(/Local Agent is disconnected/i)).toBeInTheDocument();
    expect(fetchSpy.mock.calls.some(([u]) => String(u).includes("/api/v1/models/upload"))).toBe(false);

    // Clear selected file works
    fireEvent.click(screen.getByRole("button", { name: /Clear selected file/i }));
    expect(screen.queryByText("local_model.onnx")).not.toBeInTheDocument();

    // Datasets Browse / Drag & Drop renders
    fireEvent.click(screen.getByRole("button", { name: /^Datasets$/i }));
    expect(screen.getByText("Select Dataset File")).toBeInTheDocument();

    // New Audit displays beginner module guidance
    fireEvent.click(screen.getByRole("button", { name: /^New Audit$/i }));
    expect(screen.getByText(/5\. Choose Audit Modules/i)).toBeInTheDocument();
    expect(screen.getByText(/Data Quality/i)).toBeInTheDocument();
  });

  it("enforces fixed desktop sidebar, tablet compact rail toggle, and mobile collapsible drawer", async () => {
    mockApiResponses();
    render(<App />);
    await waitFor(() => expect(screen.getByText("Total Audits")).toBeInTheDocument());

    const sidebar = screen.getByLabelText("Sidebar Navigation");
    const main = screen.getByRole("main");

    // Fixed ~260px desktop width, never invalid Tailwind class w-68, and flex-1 main content
    expect(sidebar.className).toContain("lg:w-[260px]");
    expect(sidebar.className).toContain("md:w-20");
    expect(sidebar.className).not.toContain("w-68");
    expect(main.className).toContain("min-w-0");
    expect(main.className).toContain("flex-1");

    // Mobile drawer starts closed (-translate-x-full), opens on menu click, closes on nav selection
    expect(sidebar.className).toContain("-translate-x-full");
    fireEvent.click(screen.getByRole("button", { name: /Open navigation menu/i }));
    expect(sidebar.className).toContain("translate-x-0");
    fireEvent.click(screen.getByRole("button", { name: /^Models$/i }));
    expect(sidebar.className).toContain("-translate-x-full");

    // Tablet compact rail expands and collapses cleanly
    fireEvent.click(screen.getByRole("button", { name: /Expand sidebar/i }));
    expect(sidebar.className).toContain("md:w-[260px]");
    fireEvent.click(screen.getByRole("button", { name: /Collapse sidebar/i }));
    expect(sidebar.className).toContain("md:w-20");
  });
});
