import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  ApiContext,
  createMockApi,
  type ModelsStatus,
  type SystemHealth,
  type VoiceAgentApi,
} from "../src/api";
import { ModelsChip } from "../src/components/ModelsChip";
import {
  MIN_TRANSITION_VISIBLE_MS,
  MODELS_POLL_TRANSITION_MS,
  ModelsProvider,
} from "../src/hooks/useModelsStatus";
import { HomePage } from "../src/pages/HomePage";
import { LiveSystemDesignPage } from "../src/pages/LiveSystemDesignPage";
import { LiveToastmastersPage } from "../src/pages/LiveToastmastersPage";
import type { WebSocketLike } from "../src/protocol/session-client";

vi.mock("../src/audio/capture", async () => {
  const actual = await vi.importActual<typeof import("../src/audio/capture")>(
    "../src/audio/capture",
  );
  return {
    ...actual,
    startMicCapture: vi.fn(async () => ({
      stop: vi.fn(async () => undefined),
      setPaused: vi.fn(),
    })),
    listMicDevices: vi.fn(async () => [{ deviceId: "default", label: "Mic" }]),
    checkMicPermission: vi.fn(async () => "granted" as const),
  };
});

vi.mock("../src/components/WorkspacePanel", async () => {
  const React = await import("react");
  return {
    WorkspacePanel: React.forwardRef(function MockWorkspacePanel(_props: unknown, ref: unknown) {
      React.useImperativeHandle(ref as React.Ref<unknown>, () => ({
        exportDiagramPng: async () => null,
        flushSave: async () => undefined,
      }));
      return React.createElement("div", { "data-testid": "mock-workspace" }, "Workspace");
    }),
  };
});

class FakeWebSocket implements WebSocketLike {
  readyState = 0;
  binaryType = "arraybuffer";
  onopen: ((event: unknown) => void) | null = null;
  onmessage: ((event: { data: unknown }) => void) | null = null;
  onerror: ((event: unknown) => void) | null = null;
  onclose: ((event: { code?: number; reason?: string }) => void) | null = null;
  sent: Array<Record<string, unknown>> = [];
  closed = false;

  send(data: string | Uint8Array | ArrayBuffer): void {
    if (typeof data === "string") {
      this.sent.push(JSON.parse(data) as Record<string, unknown>);
    }
  }

  close(code = 1000, reason = ""): void {
    if (this.closed) return;
    this.closed = true;
    this.readyState = 3;
    this.onclose?.({ code, reason });
  }

  open(): void {
    this.readyState = 1;
    this.onopen?.({});
  }
}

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
  healthOverrides: Partial<SystemHealth> = {},
): VoiceAgentApi {
  const base = createMockApi({
    delayMs: 0,
    health: {
      modelsReady: status.state === "loaded" && status.busy_reason !== "analysis_running",
      modelsState: status.state,
      busyReason: status.busy_reason ?? null,
      modelsLoaded: status.state === "loaded" ? "Ready" : "Unloaded",
      ...healthOverrides,
    },
  });
  return {
    ...base,
    getModelsStatus: vi.fn(async () => status),
    loadModels: vi.fn(async () => makeStatus({ state: "loading" })),
    unloadModels: vi.fn(async () =>
      makeStatus({ state: "unloaded", unload_in_s: null, footprint_gb: 0 }),
    ),
    updateModelsSettings: vi.fn(async (s: number) => makeStatus({ idle_unload_s: s })),
    ...overrides,
  };
}

describe("Minor issue fixes", () => {
  const origWebSocket = globalThis.WebSocket;
  let sockets: FakeWebSocket[] = [];

  beforeEach(() => {
    sockets = [];
    const MockWsCtor = function () {
      const ws = new FakeWebSocket();
      sockets.push(ws);
      return ws;
    } as unknown as typeof WebSocket;
    globalThis.WebSocket = MockWsCtor;
  });

  afterEach(() => {
    globalThis.WebSocket = origWebSocket;
    vi.useRealTimers();
  });

  it("shows optimistic Unloading state for at least 1 s before server state wins", async () => {
    vi.useFakeTimers();
    const api = makeApi(makeStatus({ state: "loaded", unload_in_s: 600 }));

    render(
      <ApiContext.Provider value={api}>
        <ModelsProvider>
          <ModelsChip />
        </ModelsProvider>
      </ApiContext.Provider>,
    );

    await act(async () => {
      await Promise.resolve();
    });
    expect(screen.getByTestId("models-chip")).toHaveAttribute("data-state", "loaded");

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Unload models" }));
      await Promise.resolve();
    });

    expect(screen.getByTestId("models-chip")).toHaveAttribute("data-state", "unloading");
    expect(screen.getByText("Unloading…", { selector: ".models-chip-label" })).toBeInTheDocument();

    await act(async () => {
      vi.advanceTimersByTime(MIN_TRANSITION_VISIBLE_MS - 100);
      await Promise.resolve();
    });
    expect(screen.getByTestId("models-chip")).toHaveAttribute("data-state", "unloading");

    await act(async () => {
      vi.advanceTimersByTime(200);
      await Promise.resolve();
    });
    expect(screen.getByTestId("models-chip")).toHaveAttribute("data-state", "unloaded");
    expect(screen.getByText("Unloaded")).toBeInTheDocument();
  });

  it("shows Image analysis running with disabled Load button and polls every 3 s", async () => {
    vi.useFakeTimers();
    const getModelsStatus = vi.fn(async () =>
      makeStatus({
        state: "unloaded",
        busy_reason: "analysis_running",
        unload_in_s: null,
        footprint_gb: 0,
      }),
    );
    const api = makeApi(
      makeStatus({ state: "unloaded", busy_reason: "analysis_running" }),
      { getModelsStatus },
    );

    render(
      <ApiContext.Provider value={api}>
        <ModelsProvider>
          <ModelsChip />
        </ModelsProvider>
      </ApiContext.Provider>,
    );

    await act(async () => {
      await Promise.resolve();
    });
    expect(screen.getByText("Image analysis running")).toBeInTheDocument();
    const btn = screen.getByRole("button", { name: "Load models" });
    expect(btn).toBeDisabled();
    expect(btn).toHaveAttribute(
      "title",
      "Image analysis is running; models will reload automatically when it finishes",
    );

    const callsBefore = getModelsStatus.mock.calls.length;
    await act(async () => {
      vi.advanceTimersByTime(MODELS_POLL_TRANSITION_MS);
      await Promise.resolve();
    });
    expect(getModelsStatus.mock.calls.length).toBeGreaterThan(callsBefore);
  });

  it("renders inline Load models on LiveSystemDesignPage and auto-retries once when loaded", async () => {
    let current = makeStatus({ state: "unloaded", unload_in_s: null, footprint_gb: 0 });
    const getModelsStatus = vi.fn(async () => current);
    const loadModels = vi.fn(async () => {
      current = makeStatus({
        state: "loading",
        loading_started_at: new Date().toISOString(),
        unload_in_s: null,
      });
      return current;
    });
    const api = makeApi(current, { getModelsStatus, loadModels });

    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter
          initialEntries={[
            {
              pathname: "/live/system-design",
              state: { topic: "Design a URL shortener", autoStart: true },
            },
          ]}
        >
          <ModelsProvider>
            <Routes>
              <Route path="/live/system-design" element={<LiveSystemDesignPage />} />
            </Routes>
          </ModelsProvider>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    await waitFor(() => expect(sockets.length).toBe(1));
    act(() => {
      sockets[0].close(4003, "models_unloaded");
    });

    const loadBtn = await screen.findByRole("button", { name: "Load models" });
    fireEvent.click(loadBtn);
    await screen.findByTestId("inline-load-progress");
    expect(screen.getByTestId("inline-load-progress")).toHaveTextContent(/Loading models…/i);

    current = makeStatus({ state: "loaded" });
    await act(async () => {
      window.dispatchEvent(new Event("focus"));
    });

    await waitFor(() => expect(sockets.length).toBe(2), { timeout: 3000 });
    act(() => {
      sockets[1].open();
    });
    expect(sockets.length).toBe(2);
  });

  it("renders inline Load models on LiveToastmastersPage and auto-retries once when loaded", async () => {
    let current = makeStatus({ state: "unloaded", unload_in_s: null, footprint_gb: 0 });
    const getModelsStatus = vi.fn(async () => current);
    const loadModels = vi.fn(async () => {
      current = makeStatus({
        state: "loading",
        loading_started_at: new Date().toISOString(),
        unload_in_s: null,
      });
      return current;
    });
    const api = makeApi(current, { getModelsStatus, loadModels });

    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter
          initialEntries={[
            {
              pathname: "/live/toastmasters",
              state: { topic: "My speech", autoStart: true },
            },
          ]}
        >
          <ModelsProvider>
            <Routes>
              <Route path="/live/toastmasters" element={<LiveToastmastersPage />} />
            </Routes>
          </ModelsProvider>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    await waitFor(() => expect(sockets.length).toBe(1));
    act(() => {
      sockets[0].close(4003, "models_unloaded");
    });

    const loadBtn = await screen.findByRole("button", { name: "Load models" });
    fireEvent.click(loadBtn);
    await screen.findByTestId("inline-load-progress");

    current = makeStatus({ state: "loaded" });
    await act(async () => {
      window.dispatchEvent(new Event("focus"));
    });

    await waitFor(() => expect(sockets.length).toBe(2), { timeout: 3000 });
  });

  it("shows Home readiness badge matching models state", async () => {
    const cases: Array<{
      status: ModelsStatus;
      health?: Partial<SystemHealth>;
      expected: string;
    }> = [
      {
        status: makeStatus({ state: "unloaded", unload_in_s: null }),
        expected: "Models unloaded",
      },
      {
        status: makeStatus({ state: "loading", unload_in_s: null }),
        expected: "Loading models",
      },
      {
        status: makeStatus({ state: "unloading", unload_in_s: null }),
        expected: "Unloading",
      },
      {
        status: makeStatus({ state: "unloaded", busy_reason: "analysis_running", unload_in_s: null }),
        expected: "Image analysis running",
      },
      {
        status: makeStatus({ state: "loaded" }),
        health: { modelsReady: false, modelsState: undefined, modelsLoaded: "Warming up…" },
        expected: "Starting up",
      },
    ];

    for (const item of cases) {
      const api = makeApi(item.status, {}, item.health);
      const { unmount } = render(
        <ApiContext.Provider value={api}>
          <MemoryRouter>
            <ModelsProvider>
              <HomePage />
            </ModelsProvider>
          </MemoryRouter>
        </ApiContext.Provider>,
      );

      const badge = await screen.findByTestId("readiness-badge");
      await waitFor(() => expect(badge).toHaveTextContent(item.expected));
      unmount();
    }
  });

  it("aborts in-flight Home requests on unmount and swallows AbortError", async () => {
    const signals: Array<AbortSignal | undefined> = [];
    const base = makeApi(makeStatus({ state: "loaded" }));
    const api: VoiceAgentApi = {
      ...base,
      listSessions: vi.fn((_mode, opts) => {
        signals.push(opts?.signal);
        return new Promise((_resolve, reject) => {
          opts?.signal?.addEventListener("abort", () => {
            reject(new DOMException("Aborted", "AbortError"));
          });
        }) as ReturnType<VoiceAgentApi["listSessions"]>;
      }),
      getHealth: vi.fn((opts) => {
        signals.push(opts?.signal);
        return new Promise((_resolve, reject) => {
          opts?.signal?.addEventListener("abort", () => {
            reject(new DOMException("Aborted", "AbortError"));
          });
        }) as ReturnType<VoiceAgentApi["getHealth"]>;
      }),
    };

    const { unmount } = render(
      <ApiContext.Provider value={api}>
        <MemoryRouter>
          <ModelsProvider>
            <HomePage />
          </ModelsProvider>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    await waitFor(() => expect(signals.length).toBeGreaterThanOrEqual(2));
    expect(signals.every((s) => s && !s.aborted)).toBe(true);
    unmount();
    expect(signals.every((s) => s && s.aborted)).toBe(true);
  });
});
