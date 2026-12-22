import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import {
  ApiContext,
  createMockApi,
  type ChatStreamEvent,
  type ImageReviewItem,
  type ModelsStatus,
  type SystemDesignDetail,
  type ToastmastersDetail,
  type VoiceAgentApi,
} from "../src/api";
import { ImageReviewTab } from "../src/components/ImageReviewTab";
import { ImportSessionButton } from "../src/components/ImportSessionButton";
import { ReviewChatPanel } from "../src/components/ReviewChatPanel";
import { ModelsProvider } from "../src/hooks/useModelsStatus";
import { ReviewSystemDesignPage } from "../src/pages/ReviewSystemDesignPage";
import { ReviewToastmastersPage } from "../src/pages/ReviewToastmastersPage";

function makeModelsStatus(overrides: Partial<ModelsStatus> = {}): ModelsStatus {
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

function makeSdDetail(
  scorecardStatus: "pending" | "running" | "done" | "failed",
): SystemDesignDetail {
  return {
    mode: "system_design",
    isMock: false,
    session: {
      id: "sd-1",
      mode: "system_design",
      title: "Rate limiter",
      persona: "neutral",
      when: "Today",
      dur: "10:00",
      durationSeconds: 600,
      status: "ended",
      pill: ["ok", "Ended"],
      stat: "2 turns",
      snip: "",
      resumable: false,
    },
    dateLabel: "Today",
    statusPill: ["ok", "Ended"],
    turnCount: 2,
    turns: [
      { who: "You", at: 1, text: "Token bucket." },
      { who: "Agent", kind: "agent", at: 4, text: "How do you shard it?" },
    ],
    overallLabel: "Meets",
    overallTone: "ok",
    overallSummary: "",
    axes: [],
    drills: [],
    notes: "",
    diagramSnapshot: null,
    hasDiagramPng: false,
    scorecard:
      scorecardStatus === "failed"
        ? { status: "failed", error: "Scoring timed out." }
        : { status: scorecardStatus },
    diagramAnalysis: { status: "none" },
    audio: { recorded: false, durationSeconds: 0, formats: [], compression: "none", urls: {} },
  };
}

function makeTmDetail(
  evalStatus: "pending" | "running" | "done" | "failed",
): ToastmastersDetail {
  return {
    mode: "toastmasters",
    isMock: false,
    session: {
      id: "tm-1",
      mode: "toastmasters",
      title: "Table Topics",
      persona: "neutral",
      when: "Today",
      dur: "01:22",
      durationSeconds: 82,
      status: "ended",
      pill: ["ok", "Ended"],
      stat: "1 turn",
      snip: "",
      resumable: false,
    },
    dateLabel: "Today",
    statusPill: ["ok", "Ended"],
    presetLabel: "Table Topics",
    timingSource: "nemotron_stream",
    speechDurationLabel: "01:22",
    timingSummary: "Within target window",
    timingWindowPercent: { left: 25, width: 50, marker: 50 },
    timingScaleLabels: [{ left: 0, text: "0:00" }],
    overallWpm: 120,
    articulationWpm: 130,
    fillerTotal: 0,
    fillerRatePerMin: 0,
    longPauseCount: 0,
    wpmBuckets: [120, 125],
    paceSummary: "Steady",
    fillers: [],
    pauses: [],
    turns: [{ who: "You", at: 1, segs: [["t", "Hello everyone."]] }],
    writtenEval: { commend1: "", recommendations: [], commend2: "" },
    notes: "",
    writtenEvaluation:
      evalStatus === "failed"
        ? { status: "failed", error: "Written eval failed." }
        : { status: evalStatus },
    diagramAnalysis: { status: "none" },
    hasDiagramPng: false,
    audio: { recorded: false, durationSeconds: 0, formats: [], compression: "none", urls: {} },
  };
}

function makeApi(overrides: Partial<VoiceAgentApi> = {}, status = makeModelsStatus()): VoiceAgentApi {
  const base = createMockApi({ delayMs: 0 });
  return {
    ...base,
    getModelsStatus: vi.fn(async () => status),
    ...overrides,
  };
}

describe("QA fix UI behaviors", () => {
  it("shows Review-page scoring banner across tabs on System Design and switches to Overview", async () => {
    const retryScorecard = vi.fn(async () => ({ status: "pending" as const }));
    const api = makeApi({
      getSession: vi.fn(async () => makeSdDetail("running")),
      retryScorecard,
    });

    render(
      <ApiContext.Provider value={api}>
        <ModelsProvider>
          <MemoryRouter initialEntries={["/review/system-design/sd-1?tab=transcript"]}>
            <Routes>
              <Route path="/review/system-design/:id" element={<ReviewSystemDesignPage />} />
            </Routes>
          </MemoryRouter>
        </ModelsProvider>
      </ApiContext.Provider>,
    );

    const banner = await screen.findByTestId("scoring-status-banner");
    expect(banner).toHaveTextContent("Scoring in progress, about a minute");
    const viewBtn = screen.getByRole("button", { name: "View Overview" });
    fireEvent.click(viewBtn);
    await waitFor(() => {
      expect(screen.getByRole("tab", { name: "Overview" })).toHaveAttribute(
        "aria-selected",
        "true",
      );
    });
  });

  it("shows failed scoring banner with retry and hides banner when done on Toastmasters", async () => {
    const retryWrittenEvaluation = vi.fn(async () => ({ status: "pending" as const }));
    const apiFailed = makeApi({
      getSession: vi.fn(async () => makeTmDetail("failed")),
      retryWrittenEvaluation,
    });

    const { unmount } = render(
      <ApiContext.Provider value={apiFailed}>
        <ModelsProvider>
          <MemoryRouter initialEntries={["/review/toastmasters/tm-1?tab=transcript"]}>
            <Routes>
              <Route path="/review/toastmasters/:id" element={<ReviewToastmastersPage />} />
            </Routes>
          </MemoryRouter>
        </ModelsProvider>
      </ApiContext.Provider>,
    );

    const banner = await screen.findByTestId("scoring-status-banner");
    expect(banner).toHaveTextContent("Written eval failed.");
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    await waitFor(() => expect(retryWrittenEvaluation).toHaveBeenCalledWith("tm-1"));
    unmount();

    const apiDone = makeApi({
      getSession: vi.fn(async () => makeTmDetail("done")),
    });
    render(
      <ApiContext.Provider value={apiDone}>
        <ModelsProvider>
          <MemoryRouter initialEntries={["/review/toastmasters/tm-1?tab=transcript"]}>
            <Routes>
              <Route path="/review/toastmasters/:id" element={<ReviewToastmastersPage />} />
            </Routes>
          </MemoryRouter>
        </ModelsProvider>
      </ApiContext.Provider>,
    );

    await screen.findByRole("heading", { name: "Table Topics" });
    expect(screen.queryByTestId("scoring-status-banner")).toBeNull();
  });

  it("keeps Thought for N s label frozen when answer finishes with different server thinking_ms", async () => {
    let nowMs = 1_000_000;
    const nowSpy = vi.spyOn(Date, "now").mockImplementation(() => nowMs);
    const doneGate: { release: (() => void) | null } = { release: null };

    async function* fakeChat(): AsyncGenerator<ChatStreamEvent> {
      yield { type: "thinking", text: "Let me check turn 2." };
      nowMs += 16_000;
      yield { type: "answer", text: "Your biggest mistake was skipping capacity math." };
      await new Promise<void>((resolve) => {
        doneGate.release = resolve;
      });
      yield {
        type: "done",
        message_id: "m-1",
        thinking_ms: 13_000,
        answer_tokens: 12,
        truncated: false,
        truncated_context: false,
      };
    }

    const api = makeApi({
      chatHistory: vi.fn(async () => []),
      chat: vi.fn(() => fakeChat()),
    });

    try {
      render(
        <ApiContext.Provider value={api}>
          <ModelsProvider>
            <ReviewChatPanel sessionId="sd-1" />
          </ModelsProvider>
        </ApiContext.Provider>,
      );

      const input = await screen.findByLabelText("Chat message");
      fireEvent.change(input, { target: { value: "What was my biggest mistake?" } });
      fireEvent.click(screen.getByRole("button", { name: "Send" }));

      expect(await screen.findByText("Thought for 16 s")).toBeInTheDocument();
      doneGate.release?.();
      await waitFor(() => {
        expect(screen.getByRole("button", { name: "Send" })).toBeInTheDocument();
      });
      expect(screen.getByText("Thought for 16 s")).toBeInTheDocument();
      expect(screen.queryByText("Thought for 13 s")).toBeNull();
    } finally {
      nowSpy.mockRestore();
    }
  });

  it("scrolls active review tab into view inside scrollable tab strip", async () => {
    const scrollIntoView = vi.fn();
    const orig = Element.prototype.scrollIntoView;
    Element.prototype.scrollIntoView = scrollIntoView;
    const api = makeApi({
      getSession: vi.fn(async () => makeSdDetail("done")),
    });

    try {
      const { container } = render(
        <ApiContext.Provider value={api}>
          <ModelsProvider>
            <MemoryRouter initialEntries={["/review/system-design/sd-1"]}>
              <Routes>
                <Route path="/review/system-design/:id" element={<ReviewSystemDesignPage />} />
              </Routes>
            </MemoryRouter>
          </ModelsProvider>
        </ApiContext.Provider>,
      );

      await screen.findByRole("tablist", { name: "Review sections" });
      expect(container.querySelector(".tabs-scroll")).not.toBeNull();
      scrollIntoView.mockClear();
      fireEvent.click(screen.getByRole("tab", { name: "Image review" }));
      await waitFor(() => expect(scrollIntoView).toHaveBeenCalled());
    } finally {
      Element.prototype.scrollIntoView = orig;
    }
  });

  it("shows image review offline notice only while running or models loading", async () => {
    const idleApi = makeApi(
      { listImageReviews: vi.fn(async () => []) },
      makeModelsStatus({ state: "loaded", busy_reason: null }),
    );

    const { unmount } = render(
      <ApiContext.Provider value={idleApi}>
        <ModelsProvider>
          <ImageReviewTab sessionId="sd-1" hasDiagramPng={false} />
        </ModelsProvider>
      </ApiContext.Provider>,
    );

    await screen.findByText("No image reviews yet.");
    expect(
      screen.queryByText(
        "The assistant is offline for about a minute while the vision model loads.",
      ),
    ).toBeNull();
    expect(
      screen.getByText("Images are reviewed locally using the vision model."),
    ).toBeInTheDocument();
    unmount();

    const runningItem: ImageReviewItem = {
      id: "img-1",
      filename: "arch.png",
      question: "",
      status: "running",
      text: null,
      error: null,
      created_at: "2026-12-12T10:00:00Z",
      finished_at: null,
      model: null,
      image_url: "/api/sessions/sd-1/image-reviews/img-1/image",
    };
    const busyApi = makeApi(
      { listImageReviews: vi.fn(async () => [runningItem]) },
      makeModelsStatus({ state: "loaded", busy_reason: "job_running" }),
    );
    render(
      <ApiContext.Provider value={busyApi}>
        <ModelsProvider>
          <ImageReviewTab sessionId="sd-1" hasDiagramPng={false} />
        </ModelsProvider>
      </ApiContext.Provider>,
    );

    await screen.findByTestId("image-review-img-1");
    expect(
      screen.getAllByText(
        "The assistant is offline for about a minute while the vision model loads.",
      ).length,
    ).toBeGreaterThan(0);
  });

  it("offers Import as copy when import finds an existing session", async () => {
    const importSession = vi
      .fn()
      .mockResolvedValueOnce({ id: "sess-1", created: false })
      .mockResolvedValueOnce({ id: "sess-copy-2", created: true });
    const onImported = vi.fn();
    const api = makeApi({ importSession });

    render(
      <ApiContext.Provider value={api}>
        <ImportSessionButton onImported={onImported} />
      </ApiContext.Provider>,
    );

    const input = screen.getByLabelText("Import session JSON") as HTMLInputElement;
    const payload = JSON.stringify({ schema_version: 1, session: { id: "sess-1" } });
    const file = new File([payload], "transcript.json", { type: "application/json" });
    Object.defineProperty(file, "text", { value: async () => payload });
    fireEvent.change(input, { target: { files: [file] } });

    expect(
      await screen.findByText("Session sess-1 already exists (no changes)."),
    ).toBeInTheDocument();
    const copyBtn = screen.getByRole("button", { name: "Import as copy" });
    fireEvent.click(copyBtn);

    expect(await screen.findByText("Imported copy as sess-copy-2.")).toBeInTheDocument();
    expect(importSession).toHaveBeenNthCalledWith(2, payload, { asCopy: true });
    expect(onImported).toHaveBeenCalledWith({ id: "sess-copy-2", created: true });
  });
});
