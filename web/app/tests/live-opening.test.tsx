import { act, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiContext, createMockApi } from "../src/api";
import { AppRoutes } from "../src/App";

class MockWebSocket {
  static instances: MockWebSocket[] = [];
  readyState = 1;
  binaryType = "arraybuffer";
  onopen: ((event: unknown) => void) | null = null;
  onmessage: ((event: { data: unknown }) => void) | null = null;
  onerror: ((event: unknown) => void) | null = null;
  onclose: ((event: { code?: number; reason?: string }) => void) | null = null;
  sent: Array<string | Uint8Array | ArrayBuffer> = [];

  constructor(public readonly url: string) {
    MockWebSocket.instances.push(this);
  }

  send(data: string | Uint8Array | ArrayBuffer): void {
    this.sent.push(data);
  }

  close(code?: number, reason?: string): void {
    this.readyState = 3;
    this.onclose?.({ code, reason });
  }

  emitOpen(): void {
    this.onopen?.({});
  }

  emitJson(payload: Record<string, unknown>): void {
    this.onmessage?.({ data: JSON.stringify(payload) });
  }
}

describe("LiveSystemDesignPage opening agent turn before any user turn", () => {
  let errorSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    MockWebSocket.instances = [];
    vi.stubGlobal("WebSocket", MockWebSocket);
    errorSpy = vi.spyOn(console, "error").mockImplementation(() => undefined);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    expect(errorSpy).not.toHaveBeenCalled();
    errorSpy.mockRestore();
  });

  it("renders thinking, clause partials, and final agent turn before any user turn, and clears stale agent partial on return to listening", () => {
    const api = createMockApi({ delayMs: 0, random: () => 0 });
    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter
          initialEntries={["/live/system-design?ws=ws://127.0.0.1:8765/ws&topic=Rate%20limiter"]}
        >
          <AppRoutes />
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    expect(MockWebSocket.instances).toHaveLength(1);
    const sock = MockWebSocket.instances[0];

    act(() => {
      sock.emitOpen();
      sock.emitJson({
        type: "session.welcome",
        session_id: "sess-1",
        mode: "system_design",
        state: "active_listening",
        server_seq: 0,
        last_acked_client_seq: 0,
        session_ms: 0,
        warnings: [],
      });
      sock.emitJson({
        type: "session.state",
        seq: 1,
        state: "active_listening",
        session_ms: 0,
        turn_id: 0,
        mode: "system_design",
      });
      sock.emitJson({
        type: "session.state",
        seq: 2,
        state: "active_thinking",
        session_ms: 10,
        turn_id: 1,
        mode: "system_design",
      });
    });

    expect(screen.getByTestId("state-pill")).toHaveTextContent("Thinking");
    expect(
      screen.queryByText("Waiting for speech. Start talking whenever you're ready."),
    ).not.toBeInTheDocument();

    act(() => {
      sock.emitJson({
        type: "session.state",
        seq: 3,
        state: "active_speaking",
        session_ms: 50,
        turn_id: 1,
        mode: "system_design",
      });
      sock.emitJson({
        type: "transcript.partial",
        turn_id: 1,
        speaker: "agent",
        text: "Design a rate limiter.",
      });
    });

    const partialEl = screen.getByTestId("live-partial");
    expect(partialEl).toHaveTextContent("Agent");
    expect(partialEl).toHaveTextContent("Design");

    act(() => {
      sock.emitJson({
        type: "transcript.partial",
        turn_id: 1,
        speaker: "agent",
        text: "Design a rate limiter. How would you begin?",
      });
    });

    expect(screen.getByTestId("live-partial")).toHaveTextContent("Agent");

    act(() => {
      sock.emitJson({
        type: "transcript.final",
        seq: 4,
        turn_id: 1,
        utterance_id: "sess-1:1",
        speaker: "agent",
        status: "final",
        text: "Design a rate limiter. How would you begin?",
        played_ms: 1800,
        session_start_ms: 50,
      });
      sock.emitJson({
        type: "session.state",
        seq: 5,
        state: "active_listening",
        session_ms: 1850,
        turn_id: 1,
        mode: "system_design",
      });
    });

    expect(screen.queryByTestId("live-partial")).not.toBeInTheDocument();
    expect(
      screen.getByText("Design a rate limiter. How would you begin?"),
    ).toBeInTheDocument();
    expect(screen.getByTestId("state-pill")).toHaveTextContent("Listening");

    act(() => {
      sock.emitJson({
        type: "session.state",
        seq: 6,
        state: "active_speaking",
        session_ms: 2000,
        turn_id: 2,
        mode: "system_design",
      });
      sock.emitJson({
        type: "transcript.partial",
        turn_id: 2,
        speaker: "agent",
        text: "Interrupted partial.",
      });
      sock.emitJson({
        type: "error",
        code: "tts_error",
        message: "tts failed",
        recoverable: true,
      });
      sock.emitJson({
        type: "session.state",
        seq: 7,
        state: "active_listening",
        session_ms: 2100,
        turn_id: 2,
        mode: "system_design",
      });
    });

    expect(screen.queryByTestId("live-partial")).not.toBeInTheDocument();
  });
});
