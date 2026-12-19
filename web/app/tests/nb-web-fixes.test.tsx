import fs from "node:fs";
import path from "node:path";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  ApiContext,
  createMockApi,
  type SystemDesignDetail,
  type SystemHealth,
  type VoiceAgentApi,
} from "../src/api";
import { DeliveryReportPanel } from "../src/components/DeliveryReportPanel";
import {
  MicMeter,
  createMicLevelBus,
  levelToBars,
  scaleMicLevel,
} from "../src/components/MicMeter";
import { HEALTH_POLL_NOT_READY_MS, HEALTH_POLL_READY_MS } from "../src/hooks/useHomeData";
import { HomePage } from "../src/pages/HomePage";
import { LiveSystemDesignPage } from "../src/pages/LiveSystemDesignPage";
import { LiveToastmastersPage } from "../src/pages/LiveToastmastersPage";
import { ReviewListPage } from "../src/pages/ReviewListPage";
import { ReviewSystemDesignPage } from "../src/pages/ReviewSystemDesignPage";
import { formatSessionError } from "../src/protocol/messages";

class FakeSocket {
  static instances: FakeSocket[] = [];
  readyState = 0;
  binaryType = "arraybuffer";
  onopen: ((event: unknown) => void) | null = null;
  onmessage: ((event: { data: unknown }) => void) | null = null;
  onerror: ((event: unknown) => void) | null = null;
  onclose: ((event: { code?: number; reason?: string }) => void) | null = null;
  sent: Array<string | Uint8Array | ArrayBuffer> = [];

  constructor(public readonly url: string) {
    FakeSocket.instances.push(this);
  }

  send(data: string | Uint8Array | ArrayBuffer) {
    this.sent.push(data);
    if (typeof data === "string") {
      try {
        const parsed = JSON.parse(data) as { type?: string };
        if (parsed.type === "session.end") {
          this.emitJson({
            type: "session.state",
            seq: 99,
            state: "ended",
            session_ms: 1000,
            turn_id: 1,
            mode: "system_design",
          });
        }
      } catch {
        undefined;
      }
    }
  }

  close(code = 1000, reason = "") {
    this.readyState = 3;
    this.onclose?.({ code, reason });
  }

  open() {
    this.readyState = 1;
    this.onopen?.({});
  }

  emitJson(payload: Record<string, unknown>) {
    this.onmessage?.({ data: JSON.stringify(payload) });
  }
}

describe("HomePage health polling", () => {
  afterEach(() => {
    cleanup();
    vi.useRealTimers();
  });

  it("polls /health every 3 s while not ready, flips panel and enables Start, then slows and stops on unmount", async () => {
    vi.useFakeTimers();
    let healthResp: SystemHealth = {
      lowPowerMode: false,
      databaseRunning: true,
      modelsReady: false,
      modelsLoaded: "Scoring your session, back in about a minute",
      memoryFree: "Local",
      diskFree: "Local disk",
    };
    const getHealth = vi.fn(async () => healthResp);
    const api: VoiceAgentApi = {
      ...createMockApi({ delayMs: 0 }),
      getHealth,
    };

    const { unmount } = render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/"]}>
          <HomePage />
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(screen.getByText("Starting up")).toBeInTheDocument();
    expect(
      screen.getByText("Scoring your session, back in about a minute"),
    ).toBeInTheDocument();

    fireEvent.change(screen.getByPlaceholderText("Type your own, or generate one"), {
      target: { value: "Design a distributed lock" },
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(250);
    });
    const startBtn = screen.getByRole("button", { name: "Start session" });
    fireEvent.click(startBtn);
    expect(screen.getByText("Models are not ready yet.")).toBeInTheDocument();

    healthResp = {
      lowPowerMode: false,
      databaseRunning: true,
      modelsReady: true,
      modelsLoaded: "Ready",
      memoryFree: "Local",
      diskFree: "Local disk",
    };

    await act(async () => {
      await vi.advanceTimersByTimeAsync(HEALTH_POLL_NOT_READY_MS);
    });

    expect(screen.getByTestId("readiness-badge")).toHaveTextContent("Ready");
    expect(screen.queryByText("Models are not ready yet.")).not.toBeInTheDocument();

    const callsAfterReady = getHealth.mock.calls.length;
    await act(async () => {
      await vi.advanceTimersByTimeAsync(HEALTH_POLL_NOT_READY_MS * 2);
    });
    expect(getHealth.mock.calls.length).toBe(callsAfterReady);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(HEALTH_POLL_READY_MS);
    });
    expect(getHealth.mock.calls.length).toBe(callsAfterReady + 1);

    const beforeFocus = getHealth.mock.calls.length;
    await act(async () => {
      window.dispatchEvent(new Event("focus"));
      await Promise.resolve();
    });
    expect(getHealth.mock.calls.length).toBe(beforeFocus + 1);

    const beforeUnmount = getHealth.mock.calls.length;
    unmount();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(HEALTH_POLL_READY_MS * 2);
    });
    expect(getHealth.mock.calls.length).toBe(beforeUnmount);
  });
});

describe("Error code mapping and opening-turn timeout UX", () => {
  const originalWs = globalThis.WebSocket;

  beforeEach(() => {
    FakeSocket.instances = [];
    globalThis.WebSocket = FakeSocket as unknown as typeof WebSocket;
  });

  afterEach(() => {
    cleanup();
    globalThis.WebSocket = originalWs;
  });

  it("maps raw server error codes to short friendly sentences without raw watchdog text", () => {
    const llmMsg = formatSessionError({
      code: "llm_timeout",
      message: "watchdog triggered: llm_timeout",
      recoverable: true,
    });
    expect(llmMsg).not.toMatch(/watchdog|llm_timeout/i);
    expect(llmMsg).toMatch(/too long/i);

    expect(
      formatSessionError({ code: "tts_timeout", message: "raw", recoverable: true }),
    ).toMatch(/Voice synthesis timed out/i);
    expect(
      formatSessionError({ code: "stt_stream_error", message: "raw", recoverable: true }),
    ).toMatch(/transcribe/i);
    expect(
      formatSessionError({ code: "resume_failed", message: "raw", recoverable: true }),
    ).toMatch(/Could not restore the conversation/i);
  });

  it("shows friendly opening-failed state on System Design and restarts cleanly while deleting failed empty session", async () => {
    const deleteSession = vi.fn(async () => undefined);
    const api: VoiceAgentApi = {
      ...createMockApi({ delayMs: 0 }),
      deleteSession,
    };

    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter
          initialEntries={[
            {
              pathname: "/live/system-design",
              state: {
                topic: "Design a link shortener",
                persona: "strict",
                autoStart: true,
              },
            },
          ]}
        >
          <Routes>
            <Route path="/live/system-design" element={<LiveSystemDesignPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    await waitFor(() => expect(FakeSocket.instances.length).toBe(1));
    const firstSock = FakeSocket.instances[0];
    act(() => {
      firstSock.open();
      firstSock.emitJson({
        type: "session.welcome",
        session_id: "20261212T032946Z-empty1",
        mode: "system_design",
        state: "active_thinking",
        server_seq: 0,
        last_acked_client_seq: 0,
        session_ms: 0,
        warnings: [],
      });
      firstSock.emitJson({
        type: "error",
        code: "llm_timeout",
        message: "watchdog triggered: llm_timeout",
        recoverable: true,
      });
      firstSock.emitJson({
        type: "session.state",
        seq: 1,
        state: "active_listening",
        session_ms: 35000,
        turn_id: 1,
        mode: "system_design",
      });
    });

    const banner = await screen.findByTestId("opening-failed-banner");
    expect(banner).toHaveTextContent("The agent didn't start speaking. Try again.");
    expect(screen.queryByText(/watchdog/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/llm_timeout/i)).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Try again" }));

    await waitFor(() => expect(deleteSession).toHaveBeenCalledWith("20261212T032946Z-empty1"));
    await waitFor(() => expect(FakeSocket.instances.length).toBe(2));

    const secondSock = FakeSocket.instances[1];
    act(() => {
      secondSock.open();
    });
    const hello = JSON.parse(String(secondSock.sent[0])) as {
      type: string;
      mode: string;
      topic: string;
      persona: string;
    };
    expect(hello.type).toBe("session.hello");
    expect(hello.mode).toBe("new");
    expect(hello.topic).toBe("Design a link shortener");
    expect(hello.persona).toBe("strict");
  });

  it("shows friendly mapped error on LiveToastmastersPage without raw code prefix", async () => {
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

    await waitFor(() => expect(FakeSocket.instances.length).toBe(1));
    const sock = FakeSocket.instances[0];
    act(() => {
      sock.open();
      sock.emitJson({
        type: "session.welcome",
        session_id: "20261212T040000Z-tm01",
        mode: "toastmasters",
        state: "active_listening",
        server_seq: 0,
        last_acked_client_seq: 0,
        session_ms: 0,
        warnings: [],
      });
      sock.emitJson({
        type: "error",
        code: "llm_timeout",
        message: "watchdog triggered: llm_timeout",
        recoverable: true,
      });
    });

    expect(await screen.findByText(/The model took too long to reply/i)).toBeInTheDocument();
    expect(screen.queryByText(/watchdog/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/llm_timeout/i)).not.toBeInTheDocument();
  });
});

describe("Favicon, phone-width placeholders, and WPM label", () => {
  afterEach(() => cleanup());

  it("index.html declares an inline data URI SVG favicon", () => {
    const html = fs.readFileSync(path.resolve(__dirname, "../index.html"), "utf8");
    expect(html).toMatch(/<link[^>]*rel="icon"[^>]*href="data:image\/svg\+xml,/i);
  });

  it("uses short non-clipping placeholders on HomePage and ReviewListPage", async () => {
    const api = createMockApi({ delayMs: 0 });
    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/"]}>
          <HomePage />
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    const themeInput = (await screen.findByLabelText(
      "Theme for the generated topic (optional)",
    )) as HTMLInputElement;
    expect(themeInput.placeholder.length).toBeLessThanOrEqual(32);

    cleanup();

    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/review"]}>
          <ReviewListPage />
        </MemoryRouter>
      </ApiContext.Provider>,
    );
    const listSearch = (await screen.findByLabelText("Search sessions")) as HTMLInputElement;
    expect(listSearch.placeholder.length).toBeLessThanOrEqual(32);
  });

  it("DeliveryReportPanel states WPM is over the whole speech with silence included", () => {
    render(
      <DeliveryReportPanel
        metrics={{
          duration_s: 93.9,
          target_window: { min_s: 60, max_s: 120 },
          within_window: "within",
          total_words: 120,
          words_per_minute: 76.7,
          filler_counts: { um: 1 },
          filler_total: 1,
          filler_per_minute: 0.6,
          long_pauses: null,
          pauses_measured: false,
        }}
      />,
    );
    expect(
      screen.getByText(/words per minute over the whole speech \(silence included\)/i),
    ).toBeInTheDocument();
    expect(screen.queryByText(/active speaking minutes/i)).not.toBeInTheDocument();
  });
});

describe("Scorecard evidence numbering and click-to-highlight", () => {
  afterEach(() => cleanup());

  it("numbers Review transcript lines 1..N and jumps to and highlights the cited turn when an evidence chip is clicked", async () => {
    const detail: SystemDesignDetail = {
      mode: "system_design",
      session: {
        id: "20261212T050000Z-sd01",
        mode: "system_design",
        title: "Design a link shortener",
        when: "12 Dec 2026, 05:00",
        dur: "03:00",
        durationSeconds: 180,
        status: "ended",
        pill: ["ok", "Ended"],
        stat: "3 turns",
        snip: "",
        turns: 3,
        isMock: false,
      },
      dateLabel: "12 Dec 2026, 05:00",
      turnCount: 3,
      statusPill: ["ok", "Ended"],
      turns: [
        { who: "Agent", at: 0, kind: "agent", text: "Please design a link shortener." },
        { who: "You", at: 15, text: "I will use base 62 encoding." },
        { who: "You", at: 45, text: "We shard the database by key prefix." },
      ],
      overallLabel: "",
      overallTone: "ok",
      overallSummary: "",
      axes: [],
      drills: [],
      notes: "",
      diagramSnapshot: null,
      hasDiagramPng: false,
      diagramPngUrl: null,
      diagramAnalysis: { status: "none" },
      scorecard: {
        status: "done",
        overall_score: 4.0,
        overall: { bar: "meets", summary: "Solid design." },
        axes: [
          {
            id: "scaling",
            covered: true,
            score: 4,
            summary: "Clear sharding plan.",
            evidence: [{ turn: 3, quote: "shard the database by key prefix" }],
            gap: "Discuss hot keys.",
          },
        ],
        drills: [],
      },
      isMock: false,
    };

    const api: VoiceAgentApi = {
      ...createMockApi({ delayMs: 0 }),
      async getSession() {
        return detail;
      },
    };

    const scrollSpy = vi.fn();
    Element.prototype.scrollIntoView = scrollSpy;

    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/review/system-design/20261212T050000Z-sd01?tab=scorecard"]}>
          <Routes>
            <Route path="/review/system-design/:id" element={<ReviewSystemDesignPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    const chip = await screen.findByRole("button", { name: "Turn 3" });
    fireEvent.click(chip);

    expect(await screen.findByText("Turn 1")).toBeInTheDocument();
    expect(screen.getByText("Turn 2")).toBeInTheDocument();
    expect(screen.getByText("Turn 3")).toBeInTheDocument();

    const row3 = document.querySelector('[data-turn-number="3"]');
    expect(row3).not.toBeNull();
    expect(row3?.className).toContain("now");
    expect(scrollSpy).toHaveBeenCalled();
  });
});

describe("MicMeter level-to-bars mapping", () => {
  afterEach(() => cleanup());

  it("maps silence to flat inactive bars and realistic speech RMS levels to lit moving bars", () => {
    expect(scaleMicLevel(0)).toBe(0);
    expect(scaleMicLevel(0.002)).toBe(0);

    const silentBars = levelToBars(0, true, 16);
    expect(silentBars.every((bar) => bar.height === 18 && !bar.on)).toBe(true);

    const speechBars = levelToBars(0.06, true, 16);
    expect(speechBars.some((bar) => bar.on)).toBe(true);
    expect(Math.max(...speechBars.map((b) => b.height))).toBeGreaterThan(40);

    const loudBars = levelToBars(0.25, true, 16);
    expect(Math.max(...loudBars.map((b) => b.height))).toBeGreaterThan(80);
  });

  it("updates rendered bars from MicLevelBus emissions and resets when inactive", () => {
    const bus = createMicLevelBus();
    const { container, rerender } = render(<MicMeter bus={bus} active minIntervalMs={0} />);

    expect(container.querySelectorAll(".meter i.on").length).toBe(0);

    act(() => {
      bus.emit(0.08);
    });
    expect(container.querySelectorAll(".meter i.on").length).toBeGreaterThan(0);

    rerender(<MicMeter bus={bus} active={false} minIntervalMs={0} />);
    expect(container.querySelectorAll(".meter i.on").length).toBe(0);
  });
});
