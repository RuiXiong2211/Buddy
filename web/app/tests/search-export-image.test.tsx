import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import {
  ApiContext,
  createMockApi,
  type ImageReviewItem,
  type SearchResponse,
  type SystemDesignDetail,
  type VoiceAgentApi,
} from "../src/api";
import { HomePage } from "../src/pages/HomePage";
import { ReviewListPage } from "../src/pages/ReviewListPage";
import { ReviewSystemDesignPage } from "../src/pages/ReviewSystemDesignPage";
import { ImageReviewTab } from "../src/components/ImageReviewTab";

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

function makeRealDetail(id: string): SystemDesignDetail {
  return {
    mode: "system_design",
    session: {
      id,
      mode: "system_design",
      title: "Rate limiter",
      when: "Today",
      dur: "10:00",
      durationSeconds: 600,
      status: "ended",
      pill: ["ok", "Ended"],
      stat: "2 turns",
      snip: "",
      turns: 2,
    },
    dateLabel: "Today",
    turnCount: 2,
    statusPill: ["ok", "Ended"],
    turns: [
      { who: "You", at: 1, audioStart: 1, audioEnd: 4, text: "First turn about Redis." },
      { who: "Agent", at: 5, audioStart: 5, audioEnd: 9, text: "Second turn about token buckets." },
    ],
    overallLabel: "Meets",
    overallTone: "ok",
    overallSummary: "",
    axes: [],
    drills: [],
    notes: "Notes here",
    diagramSnapshot: null,
    hasDiagramPng: true,
    diagramPngUrl: `/api/sessions/${id}/diagram.png`,
    audio: {
      recorded: true,
      durationSeconds: 10,
      compression: "done",
      formats: ["opus"],
      urls: { opus: `/api/sessions/${id}/audio?format=opus` },
    },
    isMock: false,
  };
}

describe("S3 search, export/import, and image review UI", () => {
  it("debounces search, aborts stale requests, renders literal XSS highlights, and clicks through", async () => {
    vi.useFakeTimers();
    const signals: AbortSignal[] = [];
    const queries: string[] = [];
    const base = createMockApi();
    const api: VoiceAgentApi = {
      ...base,
      listSessions: async () => [makeRealDetail("20260410T100000Z-abc123").session],
      getSession: async (id) => makeRealDetail(id),
      exportSessionUrl: (id) => `/api/sessions/${id}/export`,
      searchSessions: vi.fn(
        async (q: string, opts?: { signal?: AbortSignal }): Promise<SearchResponse> => {
          queries.push(q);
          if (opts?.signal) signals.push(opts.signal);
          return {
            hits: [
              {
                session_id: "20260410T100000Z-abc123",
                title: "Rate limiter",
                mode: "system_design",
                started_at: "2026-04-10T10:00:00Z",
                kind: "utterance",
                turn: 2,
                speaker: "agent",
                at_ms: 5000,
                snippet: 'Second turn <script>alert(1)</script> about token buckets.',
                matches: [{ start: 44, end: 57 }],
              },
            ],
            sessions: {},
          };
        },
      ),
    };

    const { container } = render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/"]}>
          <Routes>
            <Route path="/" element={<HomePage />} />
            <Route path="/review/system-design/:id" element={<ReviewSystemDesignPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    await act(async () => {
      await Promise.resolve();
    });

    expect(screen.getByText("Search covers every word you and the agent said.")).toBeTruthy();

    const input = screen.getByLabelText("Search sessions");
    fireEvent.change(input, { target: { value: "tok" } });
    await act(async () => {
      vi.advanceTimersByTime(100);
    });
    expect(queries).toHaveLength(0);

    fireEvent.change(input, { target: { value: "token" } });
    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(queries).toEqual(["token"]);
    expect(signals[0]?.aborted).toBe(false);

    fireEvent.change(input, { target: { value: "token buckets" } });
    expect(signals[0]?.aborted).toBe(true);
    await act(async () => {
      vi.advanceTimersByTime(250);
    });

    expect(container.querySelectorAll("script")).toHaveLength(0);
    const marks = container.querySelectorAll("mark");
    expect(marks.length).toBeGreaterThan(0);
    expect(marks[0]?.textContent).toBe("token buckets");

    const openLink = screen.getByRole("link", { name: /Open match/i });
    expect(openLink.getAttribute("href")).toBe(
      "/review/system-design/20260410T100000Z-abc123?turn=2&at_ms=5000",
    );
    fireEvent.click(openLink);
    await act(async () => {
      await Promise.resolve();
    });

    const exportLink = screen.getByRole("link", { name: "Export" });
    expect(exportLink.getAttribute("href")).toBe(
      "/api/sessions/20260410T100000Z-abc123/export",
    );
    expect(exportLink.getAttribute("download")).toBe("transcript.json");

    const turnRow = container.querySelector('[data-turn-number="2"]');
    expect(turnRow?.className).toContain("now");
  });

  it("handles import session success and error messages on ReviewListPage", async () => {
    const base = createMockApi();
    const importMock = vi
      .fn()
      .mockResolvedValueOnce({ id: "20260411T090000Z-imp001", created: true })
      .mockRejectedValueOnce(new Error("Unsupported schema_version 99"));
    const api: VoiceAgentApi = {
      ...base,
      listSessions: async () => [],
      importSession: importMock,
    };

    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/review/system-design"]}>
          <ReviewListPage />
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    const fileInput = screen.getByLabelText("Import session JSON");
    const goodFile = new File(['{"schema_version":1}'], "transcript.json", {
      type: "application/json",
    });
    await act(async () => {
      fireEvent.change(fileInput, { target: { files: [goodFile] } });
      await Promise.resolve();
    });
    expect(screen.getByText(/Imported session 20260411T090000Z-imp001/)).toBeTruthy();

    const badFile = new File(['{"schema_version":99}'], "bad.json", {
      type: "application/json",
    });
    await act(async () => {
      fireEvent.change(fileInput, { target: { files: [badFile] } });
      await Promise.resolve();
    });
    expect(screen.getByRole("alert").textContent).toContain("Unsupported schema_version 99");
  });

  it("polls pending image reviews every 3s, stops on done, renders literal XSS, retries and deletes", async () => {
    vi.useFakeTimers();
    const base = createMockApi();
    const pendingItem: ImageReviewItem = {
      id: "0123456789abcdef",
      filename: "diagram.png",
      question: "Is caching clear?",
      status: "pending",
      text: null,
      error: null,
      created_at: "2026-04-12T10:00:00Z",
      finished_at: null,
      model: null,
      image_url: "/api/sessions/20260412T100000Z-img001/image-reviews/0123456789abcdef/image",
    };
    const doneItem: ImageReviewItem = {
      ...pendingItem,
      status: "done",
      text: 'Looks good <img src=x onerror=alert(1)> overall.',
      finished_at: "2026-04-12T10:01:00Z",
      model: "fake-vlm",
    };
    const failedItem: ImageReviewItem = {
      id: "fedcba9876543210",
      filename: "whiteboard.png",
      question: "",
      status: "failed",
      text: null,
      error: "timeout",
      created_at: "2026-04-12T09:55:00Z",
      finished_at: "2026-04-12T09:56:00Z",
      model: null,
      image_url: "/api/sessions/20260412T100000Z-img001/image-reviews/fedcba9876543210/image",
    };

    const listMock = vi
      .fn()
      .mockResolvedValueOnce([failedItem])
      .mockResolvedValueOnce([doneItem, failedItem]);
    const createMock = vi.fn().mockResolvedValue(pendingItem);
    const retryMock = vi.fn().mockResolvedValue({ ...failedItem, status: "pending", error: null });
    const deleteMock = vi.fn().mockResolvedValue(undefined);

    const api: VoiceAgentApi = {
      ...base,
      listImageReviews: listMock,
      createImageReview: createMock,
      retryImageReview: retryMock,
      deleteImageReview: deleteMock,
    };

    const { container } = render(
      <ApiContext.Provider value={api}>
        <ImageReviewTab sessionId="20260412T100000Z-img001" hasDiagramPng />
      </ApiContext.Provider>,
    );

    await act(async () => {
      await Promise.resolve();
    });

    expect(
      screen.queryByText(
        "The assistant is offline for about a minute while the vision model loads.",
      ),
    ).toBeNull();
    expect(screen.getByText("Images are reviewed locally using the vision model.")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Use this session's diagram" }));
    fireEvent.click(screen.getByRole("button", { name: "Review image" }));
    await act(async () => {
      await Promise.resolve();
    });
    expect(createMock).toHaveBeenCalledWith("20260412T100000Z-img001", {
      file: undefined,
      useSessionDiagram: true,
      question: "",
    });
    expect(screen.getByText("Pending")).toBeTruthy();
    expect(
      screen.getAllByText(
        "The assistant is offline for about a minute while the vision model loads.",
      ).length,
    ).toBeGreaterThan(0);

    await act(async () => {
      vi.advanceTimersByTime(3000);
      await Promise.resolve();
    });
    expect(listMock).toHaveBeenCalledTimes(2);
    expect(screen.getByText("Done")).toBeTruthy();
    expect(screen.getByText("Looks good <img src=x onerror=alert(1)> overall.")).toBeTruthy();
    expect(container.querySelectorAll('img[src="x"]')).toHaveLength(0);

    await act(async () => {
      vi.advanceTimersByTime(6000);
      await Promise.resolve();
    });
    expect(listMock).toHaveBeenCalledTimes(2);

    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    await act(async () => {
      await Promise.resolve();
    });
    expect(retryMock).toHaveBeenCalledWith("20260412T100000Z-img001", "fedcba9876543210");

    const deleteButtons = screen.getAllByRole("button", { name: "Delete" });
    fireEvent.click(deleteButtons[0]);
    fireEvent.click(screen.getByRole("button", { name: "Confirm delete" }));
    await act(async () => {
      await Promise.resolve();
    });
    expect(deleteMock).toHaveBeenCalledWith("20260412T100000Z-img001", "0123456789abcdef");
  });
});
