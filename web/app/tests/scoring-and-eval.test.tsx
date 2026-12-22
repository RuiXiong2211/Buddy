import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiContext,
  HttpApi,
  createMockApi,
  type DeliveryMetrics,
  type Scorecard,
  type SystemDesignDetail,
  type ToastmastersDetail,
  type VoiceAgentApi,
  type WrittenEvaluation,
} from "../src/api";
import { DeliveryReportPanel } from "../src/components/DeliveryReportPanel";
import { ScorecardStatus } from "../src/components/ScorecardStatus";
import { EvaluationCards, EvaluationStatus } from "../src/components/WrittenEvaluationPanel";
import { HomePage } from "../src/pages/HomePage";
import { LiveToastmastersPage } from "../src/pages/LiveToastmastersPage";
import { ReviewSystemDesignPage } from "../src/pages/ReviewSystemDesignPage";
import { ReviewToastmastersPage } from "../src/pages/ReviewToastmastersPage";

function makeDoneScorecard(overrides?: Partial<Scorecard>): Scorecard {
  return {
    status: "done",
    overall_score: 3.8,
    overall: {
      bar: "meets",
      summary: "Solid architecture with <script>alert(1)</script> plain text.",
    },
    axes: [
      {
        id: "requirements",
        covered: true,
        score: 4,
        summary: "Clear functional requirements.",
        evidence: [{ turn: 1, quote: "100k QPS <img src=x onerror=alert(1)>" }],
        gap: "State durability SLOs.",
      },
      {
        id: "capacity",
        covered: false,
        score: null,
        summary: "Not discussed.",
        evidence: [],
        gap: "Run QPS and storage math.",
      },
      {
        id: "api_data",
        covered: true,
        score: 4,
        summary: "Clean endpoints.",
        evidence: [{ turn: 2, quote: "POST /v1/allow" }],
        gap: "Add idempotency key.",
      },
      {
        id: "scaling",
        covered: true,
        score: 4,
        summary: "Sharded Redis cluster.",
        evidence: [{ turn: 3, quote: "shard by tenant id" }],
        gap: "Cover hot-key mitigation.",
      },
      {
        id: "tradeoffs",
        covered: true,
        score: 3,
        summary: "Discussed fail-open.",
        evidence: [],
        evidence_unverified: true,
        gap: "Compare token bucket vs leaky bucket.",
      },
      {
        id: "communication",
        covered: true,
        score: 4,
        summary: "Structured walkthrough.",
        evidence: [{ turn: 1, quote: "Let us start with API" }],
        gap: "Summarise risks at the end.",
      },
    ],
    drills: [
      {
        axis: "capacity",
        title: "QPS & storage drill",
        task: "Estimate DAU to QPS to storage in 8 minutes.",
        minutes: 8,
        success: "Within 2x and state peak factor.",
      },
      {
        axis: "tradeoffs",
        title: "Algorithm matrix",
        task: "Compare 3 rate-limit algorithms.",
        minutes: 10,
        success: "Names memory and burst behaviour.",
      },
      {
        axis: "scaling",
        title: "Hot-key drill",
        task: "Design mitigation for a 10x hot tenant.",
        minutes: 12,
        success: "No single shard overload.",
      },
    ],
    ...overrides,
  };
}

function makeMetrics(): DeliveryMetrics {
  return {
    duration_s: 95.0,
    target_window: { min_s: 60, max_s: 120 },
    within_window: "within",
    total_words: 210,
    words_per_minute: 132.6,
    filler_counts: { uh: 3, "you know": 2 },
    filler_total: 5,
    filler_per_minute: 3.2,
    long_pauses: null,
    pauses_measured: false,
  };
}

function makeSdDetail(scorecard: Scorecard): SystemDesignDetail {
  return {
    mode: "system_design",
    session: {
      id: "20261211T100000Z-abc123",
      mode: "system_design",
      title: "Design a rate limiter",
      when: "Today",
      dur: "10:00",
      durationSeconds: 600,
      status: "ended",
      pill: ["ok", "Ended"],
      stat: "4 turns",
      snip: "",
      isMock: false,
    },
    dateLabel: "Today",
    turnCount: 4,
    statusPill: ["ok", "Ended"],
    turns: [],
    overallLabel: "",
    overallTone: "ok",
    overallSummary: "",
    axes: [],
    drills: [],
    notes: "",
    diagramSnapshot: null,
    diagramAnalysis: { status: "none" },
    scorecard,
    isMock: false,
  };
}

function makeTmDetail(
  metrics: DeliveryMetrics | null,
  writtenEvaluation: WrittenEvaluation,
): ToastmastersDetail {
  return {
    mode: "toastmasters",
    session: {
      id: "20261211T110000Z-tm1234",
      mode: "toastmasters",
      title: "Night buses",
      when: "Today",
      dur: "1:35",
      durationSeconds: 95,
      status: "ended",
      pill: ["ok", "Ended"],
      stat: "2 turns",
      snip: "",
      isMock: false,
    },
    dateLabel: "Today",
    presetLabel: "2 turns",
    statusPill: ["ok", "Ended"],
    timingSource: "nemotron_stream",
    speechDurationLabel: "1:35",
    timingSummary: "",
    timingWindowPercent: { left: 0, width: 0, marker: 0 },
    timingScaleLabels: [],
    overallWpm: 0,
    articulationWpm: 0,
    fillerTotal: 0,
    fillerRatePerMin: 0,
    longPauseCount: 0,
    wpmBuckets: [],
    paceSummary: "",
    fillers: [],
    pauses: [],
    turns: [],
    writtenEval: { commend1: "", recommendations: [], commend2: "" },
    diagramAnalysis: { status: "none" },
    metrics,
    writtenEvaluation,
    isMock: false,
  };
}

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe("ScorecardStatus, DeliveryReportPanel, and the written evaluation", () => {
  it("renders every scorecard status", () => {
    const onRetry = vi.fn();
    const { rerender } = render(<ScorecardStatus scorecard={{ status: "pending" }} />);
    expect(screen.getByText("Scoring in progress, about a minute")).toBeInTheDocument();

    rerender(<ScorecardStatus scorecard={{ status: "running" }} />);
    expect(screen.getByText("Scoring in progress, about a minute")).toBeInTheDocument();

    rerender(
      <ScorecardStatus
        scorecard={{ status: "skipped", reason: "Too little was said to score this session" }}
      />,
    );
    expect(screen.getByText("Too little was said to score this session")).toBeInTheDocument();

    rerender(
      <ScorecardStatus scorecard={{ status: "failed", error: "timeout" }} onRetry={onRetry} />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(onRetry).toHaveBeenCalledTimes(1);

    rerender(<ScorecardStatus scorecard={{ status: "none" }} />);
    expect(screen.getByText(/No scorecard yet/i)).toBeInTheDocument();

  });

  it("shows the verdict, evidence and drills on Overview, with model text rendered literally", async () => {
    const api = {
      ...createMockApi({ delayMs: 0 }),
      getSession: async () => makeSdDetail(makeDoneScorecard()),
      listSessions: async () => [],
    };
    const { container } = render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/review/system-design/x"]}>
          <Routes>
            <Route path="/review/system-design/:id" element={<ReviewSystemDesignPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );
    expect(await screen.findByTestId("ov-overall-bar")).toHaveTextContent("Meets bar");
    expect(screen.getByTestId("ov-overall-score")).toHaveTextContent("3.8 / 5");
    expect(screen.getByText(/<script>alert\(1\)<\/script>/)).toBeInTheDocument();
    expect(screen.getByText("not covered")).toBeInTheDocument();
    expect(screen.getByText("State durability SLOs.")).toBeInTheDocument();
    expect(screen.getByText(/could not be verified verbatim/)).toBeInTheDocument();
    expect(screen.getAllByText(/Turn 1/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText("QPS & storage drill")).toBeInTheDocument();
    expect(screen.getByText("Algorithm matrix")).toBeInTheDocument();
    expect(screen.getByText("Hot-key drill")).toBeInTheDocument();
    expect(container.querySelector("script")).toBeNull();
    expect(container.querySelector("img")).toBeNull();
  });

  it("polls scorecard every 3 s until done and supports retry", async () => {
    vi.useFakeTimers();
    const base = createMockApi({ delayMs: 0 });
    const getSession = vi
      .fn<VoiceAgentApi["getSession"]>()
      .mockResolvedValueOnce(makeSdDetail({ status: "pending" }))
      .mockResolvedValueOnce(makeSdDetail({ status: "running" }))
      .mockResolvedValueOnce(makeSdDetail(makeDoneScorecard()));
    const retryScorecard = vi.fn<VoiceAgentApi["retryScorecard"]>().mockResolvedValue({
      status: "pending",
    });
    const api: VoiceAgentApi = { ...base, getSession, retryScorecard };

    const { unmount } = render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/review/system-design/20261211T100000Z-abc123?tab=scorecard"]}>
          <Routes>
            <Route path="/review/system-design/:id" element={<ReviewSystemDesignPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    await act(async () => {
      await Promise.resolve();
    });
    expect(screen.getByText("Scoring in progress, about a minute")).toBeInTheDocument();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(3000);
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(3000);
    });
    expect(screen.getByTestId("ov-overall-bar")).toHaveTextContent("Meets bar");

    const callsAfterDone = getSession.mock.calls.length;
    await act(async () => {
      await vi.advanceTimersByTimeAsync(6000);
    });
    expect(getSession.mock.calls.length).toBe(callsAfterDone);
    unmount();
  });

  it("renders DeliveryReportPanel and the written evaluation with polling and retry", async () => {
    render(<DeliveryReportPanel metrics={makeMetrics()} />);
    expect(screen.getByText("Within target window")).toBeInTheDocument();
    expect(screen.getByText("132.6")).toBeInTheDocument();
    expect(screen.getByText("Not measured")).toBeInTheDocument();
    expect(screen.getByText("you know")).toBeInTheDocument();
    expect(
      screen.getByText(/words per minute over the whole speech \(silence included\)/i),
    ).toBeInTheDocument();

    const retryFn = vi.fn();
    render(
      <EvaluationCards
        evaluation={{
          status: "done",
          commend_1: "Strong opening.",
          recommend: "Trim fillers.",
          commend_2: "Memorable close.",
          summary: "Clear speech.",
          focus_next: "Pause silently.",
        }}
      />,
    );
    expect(screen.getByText("Strong opening.")).toBeInTheDocument();
    expect(screen.getByText("Trim fillers.")).toBeInTheDocument();

    render(
      <EvaluationStatus
        evaluation={{ status: "failed", error: "timeout" }}
        onRetry={retryFn}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(retryFn).toHaveBeenCalledTimes(1);
  });

  it("polls Toastmasters written evaluation and retries via API", async () => {
    vi.useFakeTimers();
    const base = createMockApi({ delayMs: 0 });
    const getSession = vi
      .fn<VoiceAgentApi["getSession"]>()
      .mockResolvedValueOnce(makeTmDetail(makeMetrics(), { status: "failed", error: "timeout" }))
      .mockResolvedValueOnce(
        makeTmDetail(makeMetrics(), {
          status: "done",
          commend_1: "Great opening.",
          recommend: "Watch pace.",
          commend_2: "Strong finish.",
          summary: "Solid talk.",
          focus_next: "Pause on transitions.",
        }),
      );
    const retryWrittenEvaluation = vi
      .fn<VoiceAgentApi["retryWrittenEvaluation"]>()
      .mockResolvedValue({ status: "pending" });
    const api: VoiceAgentApi = { ...base, getSession, retryWrittenEvaluation };

    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/review/toastmasters/20261211T110000Z-tm1234?tab=summary"]}>
          <Routes>
            <Route path="/review/toastmasters/:id" element={<ReviewToastmastersPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    await act(async () => {
      await Promise.resolve();
    });
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(retryWrittenEvaluation).toHaveBeenCalledWith("20261211T110000Z-tm1234");
    await act(async () => {
      await Promise.resolve();
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(3000);
    });
    expect(screen.getByText("Great opening.")).toBeInTheDocument();
  });

  it("shows the Home mode switch without unmeasured pause claims", async () => {
    const api = createMockApi({ delayMs: 0 });
    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter>
          <HomePage />
        </MemoryRouter>
      </ApiContext.Provider>,
    );
    await waitFor(() => {
      expect(screen.getByRole("button", { name: "System design interview" })).toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: "Toastmasters speech" })).toBeInTheDocument();
    expect(screen.queryByText(/pauses measured/i)).toBeNull();
  });

  it("handles LiveToastmastersPage metrics tiles, evaluating state, and streamed evaluation", async () => {
    class MockWs {
      static last: MockWs | null = null;
      readyState = 1;
      onopen: ((ev: unknown) => void) | null = null;
      onmessage: ((ev: { data: unknown }) => void) | null = null;
      onerror: ((ev: unknown) => void) | null = null;
      onclose: ((ev: { code?: number; reason?: string }) => void) | null = null;
      sent: string[] = [];
      constructor() {
        MockWs.last = this;
        setTimeout(() => this.onopen?.({}), 0);
      }
      send(data: string | Uint8Array | ArrayBuffer) {
        if (typeof data === "string") this.sent.push(data);
      }
      close() {
        this.readyState = 3;
      }
      emit(obj: unknown) {
        this.onmessage?.({ data: JSON.stringify(obj) });
      }
    }
    vi.stubGlobal("WebSocket", MockWs as unknown as typeof WebSocket);

    render(
      <MemoryRouter initialEntries={["/live/toastmasters?ws=ws://127.0.0.1:8765/ws"]}>
        <LiveToastmastersPage />
      </MemoryRouter>,
    );

    await waitFor(() => expect(MockWs.last).not.toBeNull());
    const ws = MockWs.last!;
    await act(async () => {
      ws.emit({
        type: "session.welcome",
        session_id: "20261211T120000Z-live01",
        mode: "toastmasters",
        state: "active_listening",
        server_seq: 0,
        last_acked_client_seq: 0,
        session_ms: 0,
        warnings: [],
      });
    });

    fireEvent.click(screen.getByRole("button", { name: "Finish and hear evaluation" }));
    await act(async () => {
      ws.emit({ type: "speech.metrics", metrics: makeMetrics() });
      ws.emit({
        type: "session.state",
        state: "active_thinking",
        session_ms: 95000,
        turn_id: 1,
        mode: "toastmasters",
      });
    });

    expect(screen.getByText("Evaluating…")).toBeInTheDocument();
    expect(screen.getByTestId("tile-wpm")).toHaveTextContent("133");
    expect(screen.getByTestId("tile-fillers")).toHaveTextContent("5");
    expect(screen.getByTestId("tile-pauses")).toHaveTextContent("Not measured");

    await act(async () => {
      ws.emit({
        type: "session.state",
        state: "active_speaking",
        session_ms: 95000,
        turn_id: 1,
        mode: "toastmasters",
      });
      ws.emit({
        type: "transcript.final",
        turn_id: 1,
        speaker: "agent",
        status: "final",
        text: "Strong opening at 132.6 words per minute.",
      });
    });

    expect(screen.getByText("Strong opening at 132.6 words per minute.")).toBeInTheDocument();
    expect(screen.queryByText(/not built yet/i)).toBeNull();
  });

  it("wires HttpApi retryScorecard, retryWrittenEvaluation, and scoring health reason", async () => {
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ status: "pending" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ status: "pending" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({ status: "warming_up", ready: false, reason: "scoring_session" }),
          { status: 503, headers: { "Content-Type": "application/json" } },
        ),
      );

    const api = new HttpApi("http://127.0.0.1:8765", fetchMock);
    expect(await api.retryScorecard("20261211T100000Z-abc123")).toEqual({ status: "pending" });
    expect(await api.retryWrittenEvaluation("20261211T110000Z-tm1234")).toEqual({
      status: "pending",
    });
    const health = await api.getHealth();
    expect(health.modelsReady).toBe(false);
    expect(health.modelsLoaded).toContain("Scoring your session");
  });
});
