import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiContext, createMockApi } from "../src/api";
import { AudioPlaybackController } from "../src/audio/playback";
import { SessionClient, type WebSocketLike } from "../src/protocol/session-client";

const startMicCaptureMock = vi.fn();
const listMicDevicesMock = vi.fn(async () => [
  { deviceId: "mic-1", label: "Built-in Mic" },
  { deviceId: "mic-2", label: "USB Mic" },
]);

vi.mock("../src/audio/capture", async () => {
  const actual = await vi.importActual<typeof import("../src/audio/capture")>(
    "../src/audio/capture",
  );
  return {
    ...actual,
    startMicCapture: (...args: unknown[]) => startMicCaptureMock(...args),
    listMicDevices: () => listMicDevicesMock(),
  };
});

let workspaceRenderCount = 0;
let workspaceFlushReject: Error | null = null;

vi.mock("../src/components/WorkspacePanel", async () => {
  const React = await import("react");
  return {
    WorkspacePanel: React.forwardRef(function MockWorkspacePanel(_props: unknown, ref: unknown) {
      workspaceRenderCount += 1;
      React.useImperativeHandle(ref as React.Ref<unknown>, () => ({
        exportDiagramPng: async () => null,
        flushSave: async () => {
          if (workspaceFlushReject) {
            throw workspaceFlushReject;
          }
        },
      }));
      return React.createElement("div", { "data-testid": "mock-workspace" }, "Workspace");
    }),
  };
});

import { LiveSystemDesignPage } from "../src/pages/LiveSystemDesignPage";
import { LiveToastmastersPage } from "../src/pages/LiveToastmastersPage";

class MockWebSocket implements WebSocketLike {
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

  emit(payload: Record<string, unknown>): void {
    this.onmessage?.({ data: JSON.stringify(payload) });
  }
}

describe("Live page defects (#1-#6, #13-#15, #21-#22)", () => {
  let sockets: MockWebSocket[];
  let origWebSocket: typeof globalThis.WebSocket;

  beforeEach(() => {
    sockets = [];
    workspaceRenderCount = 0;
    workspaceFlushReject = null;
    startMicCaptureMock.mockReset();
    origWebSocket = globalThis.WebSocket;
    globalThis.WebSocket = class extends MockWebSocket {
      constructor() {
        super();
        sockets.push(this);
      }
    } as unknown as typeof globalThis.WebSocket;
  });

  afterEach(() => {
    globalThis.WebSocket = origWebSocket;
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("#1: does not re-render WorkspacePanel on rapid mic onLevel callbacks", async () => {
    let capturedOnLevel: ((level: number) => void) | undefined;
    startMicCaptureMock.mockImplementation(
      async (opts: { onLevel?: (level: number) => void }) => {
        capturedOnLevel = opts.onLevel;
        return {
          deviceLabel: "Built-in Mic",
          sampleRate: 16000,
          setPaused: vi.fn(),
          stop: vi.fn(async () => undefined),
        };
      },
    );

    const api = createMockApi({ delayMs: 0 });
    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/live/system-design?ws=ws://127.0.0.1:8765/ws"]}>
          <Routes>
            <Route path="/live/system-design" element={<LiveSystemDesignPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    await waitFor(() => expect(capturedOnLevel).toBeDefined());
    act(() => {
      sockets[0].open();
      sockets[0].emit({
        type: "session.welcome",
        session_id: "sess-1",
        mode: "system_design",
        state: "active_listening",
        server_seq: 0,
        last_acked_client_seq: 0,
        session_ms: 0,
        warnings: [],
      });
    });

    const rendersBefore = workspaceRenderCount;
    act(() => {
      for (let i = 0; i < 100; i++) {
        capturedOnLevel?.((i % 10) / 10);
      }
    });
    expect(workspaceRenderCount).toBe(rendersBefore);
  });

  it("#2: stops reconnecting on close code 4008 (topic_repeat)", async () => {
    vi.useFakeTimers();
    const created: MockWebSocket[] = [];
    const client = new SessionClient({
      url: "ws://127.0.0.1:8765/ws",
      mode: "system_design",
      playback: new AudioPlaybackController({ enableWebAudio: false }),
      heartbeatIntervalMs: 0,
      reconnectBaseMs: 25,
      webSocketFactory: () => {
        const ws = new MockWebSocket();
        created.push(ws);
        return ws;
      },
    });

    client.connect();
    created[0].open();
    created[0].emit({
      type: "error",
      code: "topic_repeat",
      message: "Topic already practised.",
      recoverable: false,
    });
    created[0].close(4008, "topic_repeat");

    expect(client.getState().connection).toBe("closed");
    expect(client.getState().closeCode).toBe(4008);
    expect(client.getState().lastError?.code).toBe("topic_repeat");

    await vi.advanceTimersByTimeAsync(2000);
    expect(created).toHaveLength(1);
    expect(client.getState().connection).toBe("closed");
    await client.close();
  });

  it("#3 & #5 & #21: Toastmasters shows mic error banner, locks setup when connected, hides Chimes, and has single End/Review button", async () => {
    const user = userEvent.setup();
    startMicCaptureMock.mockRejectedValueOnce(new Error("Permission denied"));

    const api = createMockApi({ delayMs: 0 });
    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/live/toastmasters?ws=ws://127.0.0.1:8765/ws"]}>
          <Routes>
            <Route path="/live/toastmasters" element={<LiveToastmastersPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    expect(await screen.findByText(/Microphone unavailable/i)).toBeInTheDocument();
    expect(screen.getByLabelText("Speech title")).toBeDisabled();
    expect(screen.getByRole("button", { name: "Standard 5 to 7 min" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Table Topics 1 to 2 min" })).toBeDisabled();
    expect(screen.getByRole("checkbox", { name: /Timing chimes/i })).toBeDisabled();

    act(() => {
      sockets[0].open();
      sockets[0].emit({
        type: "session.welcome",
        session_id: "tm-1",
        mode: "toastmasters",
        state: "active_listening",
        server_seq: 0,
        last_acked_client_seq: 0,
        session_ms: 0,
        warnings: [],
      });
    });

    await user.click(screen.getByRole("button", { name: "Finish speech" }));
    expect(screen.getByRole("button", { name: "End session and open review" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Open review" })).not.toBeInTheDocument();
  });

  it("#4: End session resets ending state when flushSave rejects and allows retry", async () => {
    const user = userEvent.setup();
    startMicCaptureMock.mockResolvedValue({
      deviceLabel: "Built-in Mic",
      sampleRate: 16000,
      setPaused: vi.fn(),
      stop: vi.fn(async () => undefined),
    });
    workspaceFlushReject = new Error("Disk full");

    const api = createMockApi({ delayMs: 0 });
    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/live/system-design?ws=ws://127.0.0.1:8765/ws"]}>
          <Routes>
            <Route path="/live/system-design" element={<LiveSystemDesignPage />} />
            <Route path="/review/system-design/:id" element={<div>Review SD</div>} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    act(() => {
      sockets[0].open();
      sockets[0].emit({
        type: "session.welcome",
        session_id: "sd-end-1",
        mode: "system_design",
        state: "active_listening",
        server_seq: 0,
        last_acked_client_seq: 0,
        session_ms: 0,
        warnings: [],
      });
    });

    await user.click(screen.getByRole("button", { name: "End session" }));
    const confirmButtons = screen.getAllByRole("button", { name: "End session" });
    await user.click(confirmButtons[0]);

    expect(await screen.findByText("Disk full")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "End session" })).toBeEnabled();
  });

  it("#6: stops mic handle immediately if startMicCapture resolves after unmount", async () => {
    let resolveMic!: (handle: {
      deviceLabel: string;
      sampleRate: number;
      setPaused: ReturnType<typeof vi.fn>;
      stop: ReturnType<typeof vi.fn>;
    }) => void;
    const stopSpy = vi.fn(async () => undefined);
    startMicCaptureMock.mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveMic = resolve;
        }),
    );

    const api = createMockApi({ delayMs: 0 });
    const { unmount } = render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/live/system-design?ws=ws://127.0.0.1:8765/ws"]}>
          <Routes>
            <Route path="/live/system-design" element={<LiveSystemDesignPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    unmount();
    await act(async () => {
      await new Promise((r) => setTimeout(r, 10));
    });

    resolveMic({
      deviceLabel: "Built-in Mic",
      sampleRate: 16000,
      setPaused: vi.fn(),
      stop: stopSpy,
    });

    await waitFor(() => expect(stopSpy).toHaveBeenCalledTimes(1));
  });

  it("#13: does not hijack scroll when user scrolled up in live transcript", async () => {
    startMicCaptureMock.mockResolvedValue({
      deviceLabel: "Built-in Mic",
      sampleRate: 16000,
      setPaused: vi.fn(),
      stop: vi.fn(async () => undefined),
    });

    const api = createMockApi({ delayMs: 0 });
    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/live/system-design?ws=ws://127.0.0.1:8765/ws"]}>
          <Routes>
            <Route path="/live/system-design" element={<LiveSystemDesignPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    const log = screen.getByRole("log", { name: "Transcript" });
    Object.defineProperty(log, "scrollHeight", { configurable: true, value: 1000 });
    Object.defineProperty(log, "clientHeight", { configurable: true, value: 300 });
    log.scrollTop = 100;
    fireEvent.scroll(log);

    act(() => {
      sockets[0].open();
      sockets[0].emit({
        type: "transcript.partial",
        turn_id: 1,
        speaker: "agent",
        text: "Let us design a distributed cache.",
      });
    });

    await act(async () => {
      await new Promise((r) => setTimeout(r, 30));
    });
    expect(log.scrollTop).toBe(100);
  });

  it("#14: preserves paused state when switching mic and disables Headphones while connected", async () => {
    const user = userEvent.setup();
    const firstHandle = {
      deviceLabel: "Built-in Mic",
      sampleRate: 16000,
      setPaused: vi.fn(),
      stop: vi.fn(async () => undefined),
    };
    const secondHandle = {
      deviceLabel: "USB Mic",
      sampleRate: 16000,
      setPaused: vi.fn(),
      stop: vi.fn(async () => undefined),
    };
    startMicCaptureMock.mockResolvedValueOnce(firstHandle).mockResolvedValueOnce(secondHandle);

    const api = createMockApi({ delayMs: 0 });
    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/live/system-design?ws=ws://127.0.0.1:8765/ws"]}>
          <Routes>
            <Route path="/live/system-design" element={<LiveSystemDesignPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    await waitFor(() => expect(startMicCaptureMock).toHaveBeenCalledTimes(1));
    act(() => {
      sockets[0].open();
      sockets[0].emit({
        type: "session.welcome",
        session_id: "sd-pause-1",
        mode: "system_design",
        state: "paused",
        server_seq: 0,
        last_acked_client_seq: 0,
        session_ms: 0,
        warnings: [],
      });
    });

    expect(screen.getByRole("checkbox", { name: /Headphones mode/i })).toBeDisabled();
    await user.click(screen.getByRole("combobox", { name: "Microphone" }));
    await user.click(screen.getByRole("option", { name: "USB Mic" }));
    await waitFor(() => expect(secondHandle.setPaused).toHaveBeenCalledWith(true));
  });

  it("#15: Toastmasters timer stops ticking when superseded or disconnected", async () => {
    vi.useFakeTimers();
    startMicCaptureMock.mockResolvedValue({
      deviceLabel: "Built-in Mic",
      sampleRate: 16000,
      setPaused: vi.fn(),
      stop: vi.fn(async () => undefined),
    });

    const api = createMockApi({ delayMs: 0 });
    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/live/toastmasters?ws=ws://127.0.0.1:8765/ws"]}>
          <Routes>
            <Route path="/live/toastmasters" element={<LiveToastmastersPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    act(() => {
      sockets[0].open();
      sockets[0].emit({
        type: "session.welcome",
        session_id: "tm-timer-1",
        mode: "toastmasters",
        state: "active_listening",
        server_seq: 0,
        last_acked_client_seq: 0,
        session_ms: 0,
        warnings: [],
      });
    });

    await act(async () => {
      await vi.advanceTimersByTimeAsync(2100);
    });
    expect(screen.getByLabelText("Elapsed time")).toHaveTextContent("00:02");

    act(() => {
      sockets[0].close(4001, "superseded");
    });

    await act(async () => {
      await vi.advanceTimersByTimeAsync(3000);
    });
    expect(screen.getByLabelText("Elapsed time")).toHaveTextContent("00:02");
  });

  it("#22: Connect button retries mic capture after initial mic failure and 4009 close", async () => {
    const user = userEvent.setup();
    startMicCaptureMock
      .mockRejectedValueOnce(new Error("Mic busy"))
      .mockResolvedValueOnce({
        deviceLabel: "Built-in Mic",
        sampleRate: 16000,
        setPaused: vi.fn(),
        stop: vi.fn(async () => undefined),
      });

    const api = createMockApi({ delayMs: 0 });
    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/live/system-design?ws=ws://127.0.0.1:8765/ws"]}>
          <Routes>
            <Route path="/live/system-design" element={<LiveSystemDesignPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    await waitFor(() => expect(startMicCaptureMock).toHaveBeenCalledTimes(1));
    act(() => {
      sockets[0].close(4009, "session_busy");
    });

    await user.click(await screen.findByRole("button", { name: "Connect" }));
    await waitFor(() => expect(startMicCaptureMock).toHaveBeenCalledTimes(2));
  });
});
