import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, type InitialEntry } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiContext, createMockApi, type VoiceAgentApi } from "../src/api";
import type { RestoreInfo } from "../src/api/types";
import { AppRoutes } from "../src/App";
import { parseServerMessage } from "../src/protocol/messages";

class MockWebSocket {
  readyState = 0;
  binaryType = "arraybuffer";
  onopen: ((event: unknown) => void) | null = null;
  onmessage: ((event: { data: unknown }) => void) | null = null;
  onerror: ((event: unknown) => void) | null = null;
  onclose: ((event: { code?: number; reason?: string }) => void) | null = null;
  sent: Array<Record<string, unknown>> = [];
  closed = false;

  send(data: string | Uint8Array | ArrayBuffer): void {
    if (typeof data === "string") this.sent.push(JSON.parse(data) as Record<string, unknown>);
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

const RESTORE: RestoreInfo = {
  topic: "Design a link shortener",
  activeDurationMs: 2465000,
  turns: [
    { speaker: "agent", text: "Where would you start with the key space?", status: "final", turnId: 1, atMs: 1000 },
    { speaker: "user", text: "I would hash the long url and take the first seven characters", status: "final", turnId: 2, atMs: 9000 },
    { speaker: "agent", text: "And what about collisions when two urls hash alike", status: "interrupted", turnId: 3, atMs: 20000, playedMs: 1500 },
  ],
};

function apiWithRestore(restore: RestoreInfo | undefined): VoiceAgentApi {
  const base = createMockApi({ delayMs: 0 });
  return {
    ...base,
    async getSession(id: string) {
      const detail = await base.getSession(id);
      if (!detail) return detail;
      return restore ? { ...detail, restore } : detail;
    },
  };
}

function resumeEntry(path = "/live/system-design"): InitialEntry {
  return {
    pathname: path,
    search: "?ws=ws://127.0.0.1:8765/ws",
    state: { sessionId: "2", topic: "Design a link shortener", autoStart: true },
  };
}

function renderApp(api: VoiceAgentApi, entry: InitialEntry) {
  return render(
    <ApiContext.Provider value={api}>
      <MemoryRouter initialEntries={[entry]}>
        <AppRoutes />
      </MemoryRouter>
    </ApiContext.Provider>,
  );
}

describe("resume actions on session lists and detail pages", () => {
  it("review list shows Resume only for resumable sessions and routes into the live page", async () => {
    const user = userEvent.setup();
    renderApp(apiWithRestore(RESTORE), "/review/system-design");

    const row = (await screen.findByText("Design a link shortener")).closest(".sess-item") as HTMLElement;
    expect(within(row).getByText(/Resume or review/)).toBeInTheDocument();
    const resume = within(row).getByRole("link", { name: "Resume" });
    expect(resume).toHaveAttribute("href", "/live/system-design");

    const endedRow = screen.getByText("Design a rate limiter").closest(".sess-item") as HTMLElement;
    expect(within(endedRow).queryByRole("link", { name: "Resume" })).not.toBeInTheDocument();
    expect(within(endedRow).getByText(/Open/)).toBeInTheDocument();

    await user.click(resume);
    expect(await screen.findByText("Where would you start with the key space?")).toBeInTheDocument();
  });

  it("review detail shows the paused note and Resume link only for resumable sessions", async () => {
    renderApp(apiWithRestore(RESTORE), "/review/system-design/2");
    expect(await screen.findByTestId("paused-note")).toHaveTextContent("Resume it");
    expect(screen.getByRole("link", { name: "Resume this session" })).toHaveAttribute(
      "href",
      "/live/system-design",
    );
  });

  it("review detail of an ended session offers no Resume", async () => {
    renderApp(apiWithRestore(undefined), "/review/system-design/3");
    await screen.findByRole("button", { name: "Delete session" });
    expect(screen.queryByTestId("paused-note")).not.toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Resume this session" })).not.toBeInTheDocument();
  });

  it("home recent sessions list offers Resume for the paused session", async () => {
    renderApp(apiWithRestore(RESTORE), "/");
    const links = await screen.findAllByRole("link", { name: "Resume" });
    expect(links.length).toBeGreaterThanOrEqual(1);
    expect(links[0]).toHaveAttribute("href", "/live/system-design");
  });
});

describe("live page resume", () => {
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
    errorSpy.mockRestore();
  });

  function welcome(extra: Record<string, unknown> = {}) {
    return {
      type: "session.welcome",
      session_id: "2",
      mode: "system_design",
      state: "active_listening",
      server_seq: 0,
      last_acked_client_seq: 0,
      session_ms: 2465000,
      warnings: [],
      ...extra,
    };
  }

  it("shows the stored transcript, sends a resume hello and shows then clears the restoring banner", async () => {
    renderApp(apiWithRestore(RESTORE), resumeEntry());

    expect(await screen.findByText("I would hash the long url and take the first seven characters")).toBeInTheDocument();
    await waitFor(() => expect(sockets).toHaveLength(1));
    const ws = sockets[0];

    act(() => ws.open());
    const hello = ws.sent.find((m) => m.type === "session.hello");
    expect(hello).toMatchObject({ mode: "resume", session_id: "2", session_mode: "system_design" });

    act(() => {
      ws.emit(welcome({ restoring: true }));
      ws.emit({
        type: "session.restoring",
        status: "restoring",
        turns: 3,
        history_tokens: 400,
        speech_ended: false,
        speech_eval_delivered: false,
      });
    });
    const banner = await screen.findByTestId("restoring-banner");
    expect(banner).toHaveTextContent("Restoring the conversation");
    expect(banner).toHaveTextContent("3 earlier turns");
    expect(screen.getByText("Where would you start with the key space?")).toBeInTheDocument();

    act(() => {
      ws.emit({
        type: "session.restoring",
        status: "ready",
        turns: 3,
        history_tokens: 400,
        speech_ended: false,
        speech_eval_delivered: false,
      });
    });
    await waitFor(() => expect(screen.queryByTestId("restoring-banner")).not.toBeInTheDocument());
    expect(screen.getByText("Where would you start with the key space?")).toBeInTheDocument();
  });

  it("a session that cannot be resumed shows an error with Back to sessions and never reconnects", async () => {
    const user = userEvent.setup();
    renderApp(apiWithRestore(RESTORE), resumeEntry());
    await waitFor(() => expect(sockets).toHaveLength(1));
    const ws = sockets[0];
    act(() => ws.open());

    act(() => ws.close(4004, "session_not_found"));

    expect(await screen.findByText(/can no longer be resumed/)).toBeInTheDocument();
    await new Promise((resolve) => setTimeout(resolve, 60));
    expect(sockets).toHaveLength(1);
    await user.click(screen.getByRole("button", { name: "Back to sessions" }));
    expect(await screen.findByRole("heading", { name: /sessions|review/i })).toBeInTheDocument();
  });

  it("a failed rehydration shows the server error without reconnecting", async () => {
    renderApp(apiWithRestore(RESTORE), resumeEntry());
    await waitFor(() => expect(sockets).toHaveLength(1));
    const ws = sockets[0];
    act(() => {
      ws.open();
      ws.emit(welcome({ restoring: true }));
      ws.emit({
        type: "session.restoring",
        status: "failed",
        turns: 3,
        history_tokens: 400,
        speech_ended: false,
        speech_eval_delivered: false,
      });
      ws.emit({
        type: "error",
        code: "resume_failed",
        message: "Could not restore the conversation. The session is still paused.",
        recoverable: true,
      });
    });
    expect(await screen.findByText(/Could not restore the conversation/)).toBeInTheDocument();
    expect(screen.queryByTestId("restoring-banner")).not.toBeInTheDocument();
    await new Promise((resolve) => setTimeout(resolve, 60));
    expect(sockets).toHaveLength(1);
  });

  it("when the stored session cannot be loaded no socket is opened and Back to sessions is offered", async () => {
    renderApp(apiWithRestore(undefined), resumeEntry());
    expect(await screen.findByTestId("resume-error")).toHaveTextContent("can no longer be resumed");
    expect(screen.getByRole("button", { name: "Back to sessions" })).toBeInTheDocument();
    await new Promise((resolve) => setTimeout(resolve, 60));
    expect(sockets).toHaveLength(0);
  });

  it("toastmasters resume restores the stored clock before connecting", async () => {
    const tmRestore: RestoreInfo = {
      topic: "Why cities need night buses",
      preset: "tm_standard",
      activeDurationMs: 120000,
      turns: [{ speaker: "user", text: "Good evening everyone tonight I want to talk about buses", status: "final", turnId: 1, atMs: 2000 }],
    };
    const base = createMockApi({ delayMs: 0 });
    const api: VoiceAgentApi = {
      ...base,
      async getSession(id: string) {
        const detail = await base.getSession(id);
        return detail ? { ...detail, restore: tmRestore } : detail;
      },
    };
    renderApp(api, {
      pathname: "/live/toastmasters",
      search: "?ws=ws://127.0.0.1:8765/ws",
      state: { sessionId: "1", topic: "Why cities need night buses", autoStart: true },
    });
    expect((await screen.findAllByText("02:00")).length).toBeGreaterThan(0);
    await waitFor(() => expect(sockets).toHaveLength(1));
    act(() => sockets[0].open());
    expect(sockets[0].sent.find((m) => m.type === "session.hello")).toMatchObject({
      mode: "resume",
      session_id: "1",
      session_mode: "toastmasters",
    });
  });
});

describe("session.restoring protocol message", () => {
  it("parses all three statuses and rejects unknown ones", () => {
    for (const status of ["restoring", "ready", "failed"]) {
      const msg = parseServerMessage(
        JSON.stringify({
          type: "session.restoring",
          status,
          turns: 4,
          history_tokens: 900,
          speech_ended: true,
          speech_eval_delivered: false,
        }),
      );
      expect(msg).toMatchObject({
        type: "session.restoring",
        status,
        turns: 4,
        history_tokens: 900,
        speech_ended: true,
        speech_eval_delivered: false,
      });
    }
    expect(parseServerMessage(JSON.stringify({ type: "session.restoring", status: "later" }))).toBeNull();
  });

  it("parses the welcome restoring flag", () => {
    const msg = parseServerMessage(
      JSON.stringify({
        type: "session.welcome",
        session_id: "x",
        mode: "system_design",
        state: "active_listening",
        server_seq: 0,
        last_acked_client_seq: 0,
        session_ms: 0,
        warnings: [],
        restoring: true,
      }),
    );
    expect(msg).toMatchObject({ type: "session.welcome", restoring: true });
  });
});
