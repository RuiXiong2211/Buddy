import { StrictMode } from "react";
import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiContext, createMockApi } from "../src/api";
import { AppRoutes } from "../src/App";
import { AudioPlaybackController } from "../src/audio/playback";
import { SessionClient, type WebSocketLike } from "../src/protocol/session-client";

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

describe("SessionClient.endAndWait", () => {
  it("waits for CONNECTING socket to open before sending session.end", async () => {
    const sockets: MockWebSocket[] = [];
    const client = new SessionClient({
      url: "ws://127.0.0.1:8765/ws",
      mode: "toastmasters",
      playback: new AudioPlaybackController({ enableWebAudio: false }),
      heartbeatIntervalMs: 0,
      webSocketFactory: () => {
        const ws = new MockWebSocket();
        sockets.push(ws);
        return ws;
      },
    });

    client.connect();
    expect(sockets).toHaveLength(1);
    const ws = sockets[0];
    expect(ws.readyState).toBe(0);

    const endPromise = client.endAndWait(1000);
    expect(ws.sent).toEqual([]);

    ws.open();
    expect(ws.sent.map((m) => m.type)).toEqual(["session.hello", "session.end"]);

    ws.emit({
      type: "session.state",
      state: "ended",
      session_ms: 100,
      turn_id: 0,
      mode: "toastmasters",
    });

    await expect(endPromise).resolves.toBe("ended");
    await client.close();
  });

  it("resolves honestly as not_connected when socket is closed", async () => {
    const sockets: MockWebSocket[] = [];
    const client = new SessionClient({
      url: "ws://127.0.0.1:8765/ws",
      mode: "toastmasters",
      playback: new AudioPlaybackController({ enableWebAudio: false }),
      heartbeatIntervalMs: 0,
      webSocketFactory: () => {
        const ws = new MockWebSocket();
        sockets.push(ws);
        return ws;
      },
    });

    await expect(client.endAndWait(500)).resolves.toBe("not_connected");

    client.connect();
    sockets[0].close(4002, "protocol_error");
    await expect(client.endAndWait(500)).resolves.toBe("not_connected");
    await client.close();
  });
});

describe("Live pages lifecycle and honest Toastmasters Finish speech", () => {
  let sockets: MockWebSocket[];
  let origWebSocket: typeof globalThis.WebSocket;
  let errorSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    sockets = [];
    origWebSocket = globalThis.WebSocket;
    globalThis.WebSocket = class extends MockWebSocket {
      constructor() {
        super();
        sockets.push(this);
      }
    } as unknown as typeof globalThis.WebSocket;
    errorSpy = vi.spyOn(console, "error").mockImplementation(() => undefined);
  });

  afterEach(() => {
    globalThis.WebSocket = origWebSocket;
    expect(errorSpy).not.toHaveBeenCalled();
    errorSpy.mockRestore();
  });

  it("unmount pauses an active Toastmasters session once and StrictMode remount does not", async () => {
    const api = createMockApi({ delayMs: 0 });
    const { unmount } = render(
      <StrictMode>
        <ApiContext.Provider value={api}>
          <MemoryRouter initialEntries={["/live/toastmasters?ws=ws://127.0.0.1:8765/ws"]}>
            <AppRoutes />
          </MemoryRouter>
        </ApiContext.Provider>
      </StrictMode>,
    );

    expect(sockets).toHaveLength(1);
    const ws = sockets[0];
    act(() => {
      ws.open();
      ws.emit({
        type: "session.welcome",
        session_id: "20261211T070000Z-tm0001",
        mode: "toastmasters",
        state: "active_listening",
        server_seq: 0,
        last_acked_client_seq: 0,
        session_ms: 0,
        warnings: [],
      });
    });

    await new Promise((resolve) => setTimeout(resolve, 25));
    expect(ws.sent.filter((m) => m.type === "session.end")).toHaveLength(0);
    expect(ws.closed).toBe(false);

    unmount();

    await waitFor(() => {
      expect(ws.sent.filter((m) => m.type === "session.pause")).toHaveLength(1);
    });
    expect(ws.sent.filter((m) => m.type === "session.end")).toHaveLength(0);
  });

  it("unmount pauses an active System Design session once and StrictMode remount does not", async () => {
    const api = createMockApi({ delayMs: 0 });
    const { unmount } = render(
      <StrictMode>
        <ApiContext.Provider value={api}>
          <MemoryRouter initialEntries={["/live/system-design?ws=ws://127.0.0.1:8765/ws"]}>
            <AppRoutes />
          </MemoryRouter>
        </ApiContext.Provider>
      </StrictMode>,
    );

    expect(sockets).toHaveLength(1);
    const ws = sockets[0];
    act(() => {
      ws.open();
      ws.emit({
        type: "session.welcome",
        session_id: "20261211T070100Z-sd0001",
        mode: "system_design",
        state: "active_listening",
        server_seq: 0,
        last_acked_client_seq: 0,
        session_ms: 0,
        warnings: [],
      });
    });

    await new Promise((resolve) => setTimeout(resolve, 25));
    expect(ws.sent.filter((m) => m.type === "session.end")).toHaveLength(0);

    unmount();

    await waitFor(() => {
      expect(ws.sent.filter((m) => m.type === "session.pause")).toHaveLength(1);
    });
    expect(ws.sent.filter((m) => m.type === "session.end")).toHaveLength(0);
  });

  it("Toastmasters Finish speech with zero turns shows honest info message and no canned text or Ask a question", async () => {
    const user = userEvent.setup();
    const api = createMockApi({ delayMs: 0 });
    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/live/toastmasters?ws=ws://127.0.0.1:8765/ws"]}>
          <AppRoutes />
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    expect(screen.getByRole("heading", { name: "Untitled speech" })).toBeInTheDocument();
    expect(screen.queryByText("149")).not.toBeInTheDocument();
    expect(screen.queryByText("14")).not.toBeInTheDocument();

    const ws = sockets[0];
    act(() => {
      ws.open();
      ws.emit({
        type: "session.welcome",
        session_id: "20261211T070200Z-tm0002",
        mode: "toastmasters",
        state: "active_listening",
        server_seq: 0,
        last_acked_client_seq: 0,
        session_ms: 0,
        warnings: [],
      });
    });

    await user.click(screen.getByRole("button", { name: "Finish and hear evaluation" }));
    expect(ws.sent.some((m) => m.type === "toastmasters.finish_speech")).toBe(true);

    act(() => {
      ws.emit({
        type: "info",
        code: "no_speech",
        message: "You did not speak, so there is nothing to evaluate.",
      });
    });

    expect(
      await screen.findByText("You did not speak, so there is nothing to evaluate."),
    ).toBeInTheDocument();
    expect(screen.queryByText(/2 a\.m\. cleaner/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/6:12/)).not.toBeInTheDocument();
    expect(screen.queryByText(/130/)).not.toBeInTheDocument();
    expect(screen.queryByText("149")).not.toBeInTheDocument();
    expect(screen.queryByText("Speaking")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Ask a question" })).not.toBeInTheDocument();
  });

  it("Toastmasters Finish speech with not_implemented error shows server message and no canned text", async () => {
    const user = userEvent.setup();
    const api = createMockApi({ delayMs: 0 });
    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/live/toastmasters?ws=ws://127.0.0.1:8765/ws"]}>
          <AppRoutes />
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    const ws = sockets[0];
    act(() => {
      ws.open();
      ws.emit({
        type: "session.welcome",
        session_id: "20261211T070300Z-tm0003",
        mode: "toastmasters",
        state: "active_listening",
        server_seq: 0,
        last_acked_client_seq: 0,
        session_ms: 0,
        warnings: [],
      });
    });

    await user.click(screen.getByRole("button", { name: "Finish and hear evaluation" }));

    act(() => {
      ws.emit({
        type: "error",
        code: "not_implemented",
        message: "Spoken evaluation is not built yet",
        recoverable: true,
      });
    });

    expect(await screen.findByText("Spoken evaluation is not built yet")).toBeInTheDocument();
    expect(screen.queryByText(/2 a\.m\. cleaner/i)).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Ask a question" })).not.toBeInTheDocument();
  });
});
