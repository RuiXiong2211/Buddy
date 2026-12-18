import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiContext,
  HttpApi,
  createMockApi,
  type DiagramAnalysis,
  type SystemDesignDetail,
  type VoiceAgentApi,
} from "../src/api";
import { DIAGRAM_ANALYSIS_POLL_MS } from "../src/components/DiagramAnalysisCard";
import { HomePage } from "../src/pages/HomePage";
import { ReviewSystemDesignPage } from "../src/pages/ReviewSystemDesignPage";

function makeRealDetail(analysis: DiagramAnalysis): SystemDesignDetail {
  return {
    mode: "system_design",
    session: {
      id: "20261211T100000Z-abc123",
      mode: "system_design",
      title: "Design a URL shortener",
      when: "11 Dec 2026, 10:00",
      dur: "05:00",
      durationSeconds: 300,
      status: "ended",
      pill: ["ok", "Ended"],
      stat: "2 turns",
      snip: "",
      isMock: false,
    },
    dateLabel: "11 Dec 2026, 10:00",
    turnCount: 2,
    statusPill: ["ok", "Ended"],
    turns: [{ who: "You", at: 2, text: "We put Redis in front of Postgres." }],
    overallLabel: "",
    overallTone: "ok",
    overallSummary: "",
    axes: [],
    drills: [],
    notes: "Redis cache",
    diagramSnapshot: null,
    hasDiagramPng: true,
    diagramPngUrl: "/api/sessions/20261211T100000Z-abc123/diagram.png",
    diagramAnalysis: analysis,
    isMock: false,
  };
}

function renderReviewPage(api: VoiceAgentApi) {
  return render(
    <ApiContext.Provider value={api}>
      <MemoryRouter initialEntries={["/review/system-design/20261211T100000Z-abc123"]}>
        <Routes>
          <Route path="/review/system-design/:id" element={<ReviewSystemDesignPage />} />
        </Routes>
      </MemoryRouter>
    </ApiContext.Provider>,
  );
}

describe("Diagram analysis polling, retry, XSS safety, and health 503", () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("polls every 3s while pending/running, transitions to done, and stops polling", async () => {
    vi.useFakeTimers();
    const responses: DiagramAnalysis[] = [
      { status: "pending" },
      { status: "running" },
      { status: "done", text: "Line one\nLine two <script>alert(1)</script><img src=x onerror=alert(2)>" },
    ];
    let calls = 0;
    const base = createMockApi({ delayMs: 0 });
    const api: VoiceAgentApi = {
      ...base,
      getSession: vi.fn(async () => {
        const analysis = responses[Math.min(calls, responses.length - 1)];
        calls += 1;
        return makeRealDetail(analysis);
      }),
    };

    const { container, unmount } = renderReviewPage(api);
    await act(async () => {
      await Promise.resolve();
    });
    expect(screen.getByText("Diagram analysis in progress, about a minute")).toBeInTheDocument();
    expect(api.getSession).toHaveBeenCalledTimes(1);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(DIAGRAM_ANALYSIS_POLL_MS);
    });
    expect(api.getSession).toHaveBeenCalledTimes(2);
    expect(screen.getByText("Diagram analysis in progress, about a minute")).toBeInTheDocument();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(DIAGRAM_ANALYSIS_POLL_MS);
    });
    expect(api.getSession).toHaveBeenCalledTimes(3);
    expect(screen.getByRole("heading", { name: "Diagram analysis" })).toBeInTheDocument();
    expect(
      screen.getByText(/Line one\s+Line two <script>alert\(1\)<\/script><img src=x onerror=alert\(2\)>/),
    ).toBeInTheDocument();
    expect(container.querySelector("script")).toBeNull();
    expect(container.querySelector("img")).toBeNull();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(DIAGRAM_ANALYSIS_POLL_MS * 3);
    });
    expect(api.getSession).toHaveBeenCalledTimes(3);
    unmount();
  });

  it("stops polling immediately on unmount", async () => {
    vi.useFakeTimers();
    const base = createMockApi({ delayMs: 0 });
    const api: VoiceAgentApi = {
      ...base,
      getSession: vi.fn(async () => makeRealDetail({ status: "pending" })),
    };

    const { unmount } = renderReviewPage(api);
    await act(async () => {
      await Promise.resolve();
    });
    expect(api.getSession).toHaveBeenCalledTimes(1);
    unmount();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(DIAGRAM_ANALYSIS_POLL_MS * 3);
    });
    expect(api.getSession).toHaveBeenCalledTimes(1);
  });

  it("retries a failed diagram analysis and polls until done", async () => {
    vi.useFakeTimers();
    let retried = false;
    const base = createMockApi({ delayMs: 0 });
    const api: VoiceAgentApi = {
      ...base,
      getSession: vi.fn(async () =>
        makeRealDetail(retried ? { status: "done", text: "Recovered analysis." } : { status: "failed" }),
      ),
      retryDiagramAnalysis: vi.fn(async () => {
        retried = true;
        return { status: "pending" as const };
      }),
    };

    renderReviewPage(api);
    await act(async () => {
      await Promise.resolve();
    });
    expect(screen.getByText("Diagram analysis failed")).toBeInTheDocument();
    const retryBtn = screen.getByRole("button", { name: "Retry" });

    await act(async () => {
      fireEvent.click(retryBtn);
      await Promise.resolve();
    });
    expect(api.retryDiagramAnalysis).toHaveBeenCalledWith("20261211T100000Z-abc123");
    expect(screen.getByText("Diagram analysis in progress, about a minute")).toBeInTheDocument();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(DIAGRAM_ANALYSIS_POLL_MS);
    });
    expect(screen.getByText("Recovered analysis.")).toBeInTheDocument();
  });

  it("HttpApi.retryDiagramAnalysis POSTs and getHealth handles 503 analysis reason", async () => {
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ status: "pending" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            status: "warming_up",
            ready: false,
            reason: "analyzing_diagram",
          }),
          { status: 503, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ status: "warming_up", ready: false }), {
          status: 503,
          headers: { "Content-Type": "application/json" },
        }),
      );

    const api = new HttpApi("", fetchMock);
    const res = await api.retryDiagramAnalysis("20261211T100000Z-abc123");
    expect(res).toEqual({ status: "pending" });
    expect(fetchMock).toHaveBeenNthCalledWith(
      1,
      "/api/sessions/20261211T100000Z-abc123/diagram-analysis/retry",
      { method: "POST", credentials: "same-origin" },
    );

    const healthAnalyzing = await api.getHealth();
    expect(healthAnalyzing.modelsLoaded).toBe("Analysing your diagram, back in about a minute");

    const healthWarming = await api.getHealth();
    expect(healthWarming.modelsLoaded).toBe("Warming up…");
  });

  it("HomePage renders health-503 analysis message without hammering /health", async () => {
    const base = createMockApi({ delayMs: 0 });
    const getHealth = vi.fn(async () => ({
      lowPowerMode: false,
      databaseRunning: true,
      modelsLoaded: "Analysing your diagram, back in about a minute",
      memoryFree: "Local",
      diskFree: "Local disk",
    }));
    const api: VoiceAgentApi = {
      ...base,
      getHealth,
      listSessions: vi.fn(async () => []),
      suggestTopics: vi.fn(async () => ({ topics: [] })),
    };

    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/"]}>
          <HomePage />
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    await waitFor(() => {
      expect(getHealth).toHaveBeenCalledTimes(1);
    });
  });
});
