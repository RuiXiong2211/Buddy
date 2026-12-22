import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import {
  ApiContext,
  ModelsApiError,
  createMockApi,
  type ModelsStatus,
  type VoiceAgentApi,
} from "../src/api";
import { ModelsChip, formatUnloadCountdown } from "../src/components/ModelsChip";
import { ReviewChatPanel } from "../src/components/ReviewChatPanel";
import { ScorecardStatus } from "../src/components/ScorecardStatus";
import { TopBar } from "../src/components/TopBar";
import { ModelsProvider } from "../src/hooks/useModelsStatus";
import { HomePage } from "../src/pages/HomePage";
import { formatSessionError } from "../src/protocol/messages";

function makeStatus(overrides: Partial<ModelsStatus> = {}): ModelsStatus {
  return {
    state: "loaded",
    idle_unload_s: 900,
    idle_unload_default_s: 900,
    loaded_at: "2026-12-12T10:00:00Z",
    loading_started_at: null,
    last_activity_at: "2026-12-12T10:00:00Z",
    unload_in_s: 720,
    footprint_gb: 21.8,
    last_error: null,
    busy_reason: null,
    ...overrides,
  };
}

function makeApi(
  status: ModelsStatus,
  overrides: Partial<VoiceAgentApi> = {},
): VoiceAgentApi {
  const base = createMockApi({
    delayMs: 0,
    health: {
      modelsReady: status.state === "loaded",
      modelsState: status.state,
      modelsLoaded: status.state === "loaded" ? "Ready" : "Unloaded",
    },
  });
  return {
    ...base,
    getModelsStatus: vi.fn(async () => status),
    loadModels: vi.fn(async () => makeStatus({ state: "loading" })),
    unloadModels: vi.fn(async () => makeStatus({ state: "unloaded", unload_in_s: null, footprint_gb: 0 })),
    updateModelsSettings: vi.fn(async (s: number) => makeStatus({ idle_unload_s: s })),
    ...overrides,
  };
}

describe("Models residency UI", () => {
  it("formats countdown minutes cleanly", () => {
    expect(formatUnloadCountdown(720)).toBe("unloads in 12 min");
    expect(formatUnloadCountdown(15)).toBe("unloads in 1 min");
    expect(formatUnloadCountdown(null)).toBeNull();
  });

  it("renders TopBar chip states, countdown, and responsive classes", async () => {
    const api = makeApi(makeStatus({ state: "loaded", unload_in_s: 720 }));
    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/review"]}>
          <ModelsProvider>
            <TopBar />
          </ModelsProvider>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    const chip = await screen.findByTestId("models-chip");
    expect(chip).toHaveAttribute("data-state", "loaded");
    expect(screen.getByText("Loaded")).toHaveClass("models-chip-label");
    expect(screen.getByText("unloads in 12 min")).toHaveClass("models-chip-countdown");
    const unloadBtn = screen.getByRole("button", { name: "Unload models" });
    expect(unloadBtn).toBeEnabled();

    fireEvent.click(unloadBtn);
    await waitFor(() => expect(api.unloadModels).toHaveBeenCalledTimes(1));
  });

  it("disables Unload with tooltip when session or job is active", async () => {
    const apiSession = makeApi(
      makeStatus({ state: "loaded", busy_reason: "session_active", unload_in_s: null }),
    );
    const { unmount } = render(
      <ApiContext.Provider value={apiSession}>
        <ModelsProvider>
          <ModelsChip />
        </ModelsProvider>
      </ApiContext.Provider>,
    );

    const btn = await screen.findByRole("button", { name: "Unload models" });
    expect(btn).toBeDisabled();
    expect(btn).toHaveAttribute("title", "Cannot unload while a session is active");
    unmount();

    const apiJob = makeApi(
      makeStatus({ state: "loaded", busy_reason: "job_running", unload_in_s: null }),
    );
    render(
      <ApiContext.Provider value={apiJob}>
        <ModelsProvider>
          <ModelsChip />
        </ModelsProvider>
      </ApiContext.Provider>,
    );

    const jobBtn = await screen.findByRole("button", { name: "Unload models" });
    expect(jobBtn).toBeDisabled();
    expect(jobBtn).toHaveAttribute("title", "Cannot unload while a job is running");
  });

  it("renders Loading and Unloading chip states with disabled button", async () => {
    const apiLoading = makeApi(makeStatus({ state: "loading", unload_in_s: null }));
    const { unmount } = render(
      <ApiContext.Provider value={apiLoading}>
        <ModelsProvider>
          <ModelsChip />
        </ModelsProvider>
      </ApiContext.Provider>,
    );
    const chip = await screen.findByTestId("models-chip");
    expect(chip).toHaveAttribute("data-state", "loading");
    expect(screen.getByRole("button", { name: "Loading…" })).toBeDisabled();
    unmount();

    const apiUnloading = makeApi(makeStatus({ state: "unloading", unload_in_s: null }));
    render(
      <ApiContext.Provider value={apiUnloading}>
        <ModelsProvider>
          <ModelsChip />
        </ModelsProvider>
      </ApiContext.Provider>,
    );
    const chip2 = await screen.findByTestId("models-chip");
    expect(chip2).toHaveAttribute("data-state", "unloading");
    expect(screen.getByRole("button", { name: "Unloading…" })).toBeDisabled();
  });

  it("shows Home banner with Load button, insufficient_memory force option, and idle select", async () => {
    const loadModels = vi
      .fn()
      .mockRejectedValueOnce(
        new ModelsApiError(
          "insufficient_memory",
          "Available memory 12.0 GB is below 24 GB required to load models.",
          409,
          { availableGb: 12.0, requiredGb: 24.0 },
        ),
      )
      .mockResolvedValueOnce(makeStatus({ state: "loading", loading_started_at: new Date().toISOString() }));

    const api = makeApi(
      makeStatus({ state: "unloaded", unload_in_s: null, footprint_gb: 0, idle_unload_s: 900 }),
      { loadModels },
    );

    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter>
          <ModelsProvider>
            <HomePage />
          </ModelsProvider>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    const banner = await screen.findByTestId("models-banner");
    expect(banner).toHaveTextContent("Models are unloaded.");
    const startBtn = screen.getByRole("button", { name: "Start session" });
    fireEvent.change(screen.getByPlaceholderText("Type a topic or a theme"), {
      target: { value: "Design a distributed lock" },
    });
    fireEvent.click(startBtn);
    expect(
      screen.getByText("Models are unloaded. Load models to start a session."),
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Load models" }));
    await screen.findByText(/Available memory 12\.0 GB is below 24 GB/i);
    const forceBtn = screen.getByRole("button", { name: "Load anyway" });
    fireEvent.click(forceBtn);
    await waitFor(() => expect(loadModels).toHaveBeenCalledWith({ force: true }));

    const select = screen.getByRole("combobox", { name: "Unload after idle" });
    expect(select).toHaveTextContent("15 min");
    fireEvent.click(select);
    fireEvent.click(screen.getByRole("option", { name: "30 min" }));
    await waitFor(() => expect(api.updateModelsSettings).toHaveBeenCalledWith(1800));
  });

  it("shows Review chat inline Load button and Scorecard Waiting for models when unloaded", async () => {
    const api = makeApi(makeStatus({ state: "unloaded", unload_in_s: null, footprint_gb: 0 }));

    render(
      <ApiContext.Provider value={api}>
        <ModelsProvider>
          <ReviewChatPanel sessionId="s-1" />
          <ScorecardStatus scorecard={{ status: "pending" }} />
        </ModelsProvider>
      </ApiContext.Provider>,
    );

    const chatBanner = await screen.findByTestId("chat-models-banner");
    expect(chatBanner).toHaveTextContent(/Models are unloaded/i);
    expect(screen.getByText(/Waiting for models/i)).toBeInTheDocument();
    expect(screen.queryByText(/Scorecard failed/i)).not.toBeInTheDocument();

    const loadButtons = screen.getAllByRole("button", { name: "Load models" });
    expect(loadButtons.length).toBeGreaterThanOrEqual(2);
    fireEvent.click(loadButtons[0]);
    await waitFor(() => expect(api.loadModels).toHaveBeenCalledTimes(1));
  });

  it("formats friendly session errors for residency codes", () => {
    expect(
      formatSessionError({ code: "models_unloaded", message: "models_unloaded", recoverable: true }),
    ).toMatch(/unloaded/i);
    expect(
      formatSessionError({ code: "models_loading", message: "models_loading", recoverable: true }),
    ).toMatch(/loading/i);
    expect(
      formatSessionError({
        code: "insufficient_memory",
        message: "insufficient_memory",
        recoverable: true,
      }),
    ).toMatch(/free memory/i);
  });
});
