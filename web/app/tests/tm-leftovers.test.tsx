import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiContext, createMockApi, type DeliveryMetrics } from "../src/api";
import {
  CHIME_WARNING_TEXT,
  TOASTMASTERS_PRESETS,
  TimingChimePlayer,
  type ChimeAudioContext,
} from "../src/audio/chimes";
import { DeliveryReportPanel } from "../src/components/DeliveryReportPanel";
import { HomePage } from "../src/pages/HomePage";
import { LiveToastmastersPage } from "../src/pages/LiveToastmastersPage";
import { SessionClient, type WebSocketLike } from "../src/protocol/session-client";

interface FakeOscRecord {
  type: OscillatorType;
  freqs: number[];
  gains: number[];
  startedAt: number[];
  stoppedAt: number[];
}

function makeFakeAudioContext() {
  const oscillators: FakeOscRecord[] = [];
  let closed = false;
  const ctx: ChimeAudioContext = {
    currentTime: 1.0,
    state: "running",
    destination: { kind: "destination" },
    createOscillator() {
      const rec: FakeOscRecord = {
        type: "sine",
        freqs: [],
        gains: [],
        startedAt: [],
        stoppedAt: [],
      };
      oscillators.push(rec);
      return {
        get type() {
          return rec.type;
        },
        set type(v: OscillatorType) {
          rec.type = v;
        },
        frequency: {
          setValueAtTime(val: number) {
            rec.freqs.push(val);
          },
          linearRampToValueAtTime(val: number) {
            rec.freqs.push(val);
          },
        },
        connect() {
          undefined;
        },
        start(when = 0) {
          rec.startedAt.push(when);
        },
        stop(when = 0) {
          rec.stoppedAt.push(when);
        },
      };
    },
    createGain() {
      const latest = oscillators[oscillators.length - 1];
      return {
        gain: {
          setValueAtTime(val: number) {
            latest?.gains.push(val);
          },
          linearRampToValueAtTime(val: number) {
            latest?.gains.push(val);
          },
        },
        connect() {
          undefined;
        },
      };
    },
    close() {
      closed = true;
    },
  };
  return { ctx, oscillators, isClosed: () => closed };
}

class FakeWebSocket implements WebSocketLike {
  static instances: FakeWebSocket[] = [];
  readyState = 0;
  binaryType = "arraybuffer";
  sentText: string[] = [];
  sentBinary: ArrayBufferLike[] = [];
  onopen: ((event: unknown) => void) | null = null;
  onmessage: ((event: { data: unknown }) => void) | null = null;
  onerror: ((event: unknown) => void) | null = null;
  onclose: ((event: { code?: number; reason?: string }) => void) | null = null;

  constructor(public readonly url: string) {
    FakeWebSocket.instances.push(this);
  }

  send(data: string | ArrayBuffer | ArrayBufferView): void {
    if (typeof data === "string") {
      this.sentText.push(data);
    } else if (data instanceof ArrayBuffer) {
      this.sentBinary.push(data);
    } else {
      this.sentBinary.push(data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength));
    }
  }

  close(code = 1000, reason = ""): void {
    this.readyState = 3;
    this.onclose?.({ code, reason });
  }

  open(): void {
    this.readyState = 1;
    this.onopen?.({});
  }

  receiveJson(payload: Record<string, unknown>): void {
    this.onmessage?.({ data: JSON.stringify(payload) });
  }
}

afterEach(() => {
  cleanup();
  FakeWebSocket.instances = [];
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("TimingChimePlayer", () => {
  it("plays distinct soft tones once each at yellow, red, and overtime for Table Topics and Standard", () => {
    const fake = makeFakeAudioContext();
    const player = new TimingChimePlayer(() => fake.ctx);

    expect(
      player.checkAndPlay({
        elapsedSeconds: 89,
        preset: "tm_topics",
        enabled: true,
        active: true,
      }),
    ).toBeNull();
    expect(fake.oscillators).toHaveLength(0);

    expect(
      player.checkAndPlay({
        elapsedSeconds: 90,
        preset: "tm_topics",
        enabled: true,
        active: true,
      }),
    ).toBe("yellow");
    expect(fake.oscillators).toHaveLength(1);
    expect(
      player.checkAndPlay({
        elapsedSeconds: 91,
        preset: "tm_topics",
        enabled: true,
        active: true,
      }),
    ).toBeNull();

    expect(
      player.checkAndPlay({
        elapsedSeconds: 120,
        preset: "tm_topics",
        enabled: true,
        active: true,
      }),
    ).toBe("red");
    expect(fake.oscillators).toHaveLength(3);

    expect(
      player.checkAndPlay({
        elapsedSeconds: 150,
        preset: "tm_topics",
        enabled: true,
        active: true,
      }),
    ).toBe("overtime");
    expect(fake.oscillators).toHaveLength(6);

    const yellowFreqs = fake.oscillators[0].freqs;
    const redFreqs = fake.oscillators.slice(1, 3).flatMap((o) => o.freqs);
    const overFreqs = fake.oscillators.slice(3, 6).flatMap((o) => o.freqs);
    expect(yellowFreqs).not.toEqual(redFreqs);
    expect(redFreqs).not.toEqual(overFreqs);
    for (const osc of fake.oscillators) {
      expect(Math.max(...osc.gains)).toBeLessThanOrEqual(0.1);
    }

    player.reset();
    expect(
      player.checkAndPlay({
        elapsedSeconds: 360,
        preset: "tm_standard",
        enabled: true,
        active: true,
      }),
    ).toBe("yellow");
    player.close();
    expect(fake.isClosed()).toBe(true);
  });

  it("never fires when disabled, paused/disconnected/finished, or already seeded", () => {
    const fake = makeFakeAudioContext();
    const player = new TimingChimePlayer(() => fake.ctx);

    expect(
      player.checkAndPlay({
        elapsedSeconds: 150,
        preset: "tm_topics",
        enabled: false,
        active: true,
      }),
    ).toBeNull();
    expect(
      player.checkAndPlay({
        elapsedSeconds: 150,
        preset: "tm_topics",
        enabled: true,
        active: false,
      }),
    ).toBeNull();
    expect(fake.oscillators).toHaveLength(0);

    player.seedElapsed(125, "tm_topics");
    expect(
      player.checkAndPlay({
        elapsedSeconds: 125,
        preset: "tm_topics",
        enabled: true,
        active: true,
      }),
    ).toBeNull();
    expect(
      player.checkAndPlay({
        elapsedSeconds: 150,
        preset: "tm_topics",
        enabled: true,
        active: true,
      }),
    ).toBe("overtime");
  });

  it("preset constants match Toastmasters windows and overtime = target_max + 30 s", () => {
    expect(TOASTMASTERS_PRESETS.tm_standard).toEqual({
      green: 300,
      yellow: 360,
      red: 420,
      over: 450,
      end: 510,
    });
    expect(TOASTMASTERS_PRESETS.tm_topics).toEqual({
      green: 60,
      yellow: 90,
      red: 120,
      over: 150,
      end: 180,
    });
  });
});

describe("Home and Live Toastmasters timing chimes & evaluation edge cases", () => {
  it("shows timing chimes toggle with warning on Home and read-only on Live page", async () => {
    vi.stubGlobal("WebSocket", FakeWebSocket as unknown as typeof WebSocket);
    const api = createMockApi();
    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/"]}>
          <Routes>
            <Route path="/" element={<HomePage />} />
            <Route path="/live/toastmasters" element={<LiveToastmastersPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    fireEvent.click(screen.getByRole("button", { name: /Toastmasters speech/i }));
    expect(screen.getByText(CHIME_WARNING_TEXT)).toBeTruthy();

    const chimeToggle = screen.getByRole("checkbox", { name: /Timing chimes/i }) as HTMLInputElement;
    expect(chimeToggle.checked).toBe(false);
    fireEvent.click(chimeToggle);
    expect(chimeToggle.checked).toBe(true);

    const topicInput = screen.getByPlaceholderText(/Type your own/i);
    fireEvent.change(topicInput, { target: { value: "My timed speech" } });
    const startBtn = screen.getByRole("button", { name: /Start session/i }) as HTMLButtonElement;
    await waitFor(() =>
      expect(screen.getByTestId("readiness-badge")).toHaveTextContent(/^Ready/),
    );
    fireEvent.click(startBtn);

    const liveChimes = await screen.findByTestId("live-timing-chimes");
    const liveInput = liveChimes.querySelector("input") as HTMLInputElement;
    expect(liveInput.checked).toBe(true);
    expect(liveInput.disabled).toBe(true);
    expect(liveChimes.textContent).toContain(CHIME_WARNING_TEXT);

    const ws = await waitFor(() => {
      const socket = FakeWebSocket.instances[0];
      expect(socket).toBeDefined();
      return socket;
    });
    act(() => ws.open());
    const hello = JSON.parse(ws.sentText[0]);
    expect(hello.mode_config.timing_chimes).toBe(true);
  });

  it("queues finishSpeech during reconnect and sends it on welcome", () => {
    vi.useFakeTimers();
    const client = new SessionClient({
      url: "ws://localhost/ws",
      mode: "toastmasters",
      reconnectBaseMs: 100,
      reconnectMaxMs: 100,
      webSocketFactory: (url) => new FakeWebSocket(url),
    });
    client.connect();
    const ws1 = FakeWebSocket.instances[0];
    ws1.open();
    ws1.receiveJson({
      type: "session.welcome",
      session_id: "s-reconn",
      mode: "toastmasters",
      state: "active_listening",
      server_seq: 1,
      last_acked_client_seq: 0,
      session_ms: 5000,
    });

    ws1.close(1006, "dropped");
    client.finishSpeech();

    vi.advanceTimersByTime(150);
    const ws2 = FakeWebSocket.instances[1];
    expect(ws2).toBeDefined();
    ws2.open();
    ws2.receiveJson({
      type: "session.welcome",
      session_id: "s-reconn",
      mode: "toastmasters",
      state: "active_listening",
      server_seq: 2,
      last_acked_client_seq: 0,
      session_ms: 5000,
    });

    const sent = ws2.sentText.map((s) => JSON.parse(s));
    expect(sent.some((m) => m.type === "toastmasters.finish_speech")).toBe(true);
    void client.close();
  });

  it("shows Try the evaluation again on evaluation error and retries on click", () => {
    vi.stubGlobal("WebSocket", FakeWebSocket as unknown as typeof WebSocket);
    render(
      <ApiContext.Provider value={createMockApi()}>
        <MemoryRouter
          initialEntries={[
            {
              pathname: "/live/toastmasters",
              state: { topic: "Retry eval test", preset: "tm_topics", autoStart: true },
            },
          ]}
        >
          <Routes>
            <Route path="/live/toastmasters" element={<LiveToastmastersPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    const ws = FakeWebSocket.instances[0];
    act(() => {
      ws.open();
      ws.receiveJson({
        type: "session.welcome",
        session_id: "tm-retry-1",
        mode: "toastmasters",
        state: "active_listening",
        server_seq: 1,
        last_acked_client_seq: 0,
        session_ms: 0,
      });
    });

    const finishBtn = screen.getByRole("button", { name: "Finish speech" });
    fireEvent.click(finishBtn);
    const finishCallsBefore = ws.sentText.filter(
      (t) => JSON.parse(t).type === "toastmasters.finish_speech",
    );
    expect(finishCallsBefore).toHaveLength(1);

    act(() => {
      ws.receiveJson({
        type: "error",
        code: "llm_error",
        message: "model error",
        recoverable: true,
      });
    });

    const retryBtn = screen.getByRole("button", { name: "Try the evaluation again" });
    fireEvent.click(retryBtn);

    const finishCallsAfter = ws.sentText.filter(
      (t) => JSON.parse(t).type === "toastmasters.finish_speech",
    );
    expect(finishCallsAfter).toHaveLength(2);
  });
});

describe("DeliveryReportPanel pause and silence reporting", () => {
  it("renders pause count, pause positions, and separate lead-in/trailing silence", () => {
    const metrics: DeliveryMetrics = {
      duration_s: 48.0,
      target_window: { min_s: 60, max_s: 120 },
      within_window: "under",
      total_words: 80,
      words_per_minute: 100.0,
      filler_counts: { uh: 1 },
      filler_total: 1,
      filler_per_minute: 1.3,
      long_pauses: 1,
      pauses_measured: true,
      pause_positions_ms: [30_000],
      lead_in_s: 28.0,
      trailing_s: 8.0,
    };
    render(<DeliveryReportPanel metrics={metrics} />);
    expect(screen.getByText(/Long pauses \(2 s\+\) at 00:30/)).toBeTruthy();
    const silence = screen.getByTestId("silence-summary");
    expect(silence.textContent).toContain("Lead-in silence: 28.0 s");
    expect(silence.textContent).toContain("Trailing silence: 8.0 s");
  });
});
