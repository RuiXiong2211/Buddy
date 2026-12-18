import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import {
  ApiContext,
  ChatApiError,
  HttpApi,
  createMockApi,
  type ChatStreamEvent,
  type CheckTopicResponse,
  type GenerateTopicResponse,
  type VoiceAgentApi,
} from "../src/api";
import { DeleteSessionConfirm } from "../src/components/DeleteSessionConfirm";
import { ReviewChatPanel } from "../src/components/ReviewChatPanel";
import { WorkspacePanel } from "../src/components/WorkspacePanel";
import { HomePage } from "../src/pages/HomePage";
import { ReviewListPage } from "../src/pages/ReviewListPage";
import { ReviewToastmastersPage } from "../src/pages/ReviewToastmastersPage";

describe("UI audit fixes (#7-#9, #11-#12, #16-#20, copy 4-10, WorkspacePanel)", () => {
  it("#9a: disables Start immediately while topic check is pending", async () => {
    const user = userEvent.setup();
    let resolveCheck!: (res: CheckTopicResponse) => void;
    const base = createMockApi({ delayMs: 0 });
    const api: VoiceAgentApi = {
      ...base,
      checkTopic: vi.fn(
        () =>
          new Promise<CheckTopicResponse>((resolve) => {
            resolveCheck = resolve;
          }),
      ),
    };

    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/"]}>
          <HomePage />
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    const input = await screen.findByLabelText("Topic");
    const startBtn = screen.getByRole("button", { name: "Start session" });
    await user.type(input, "Design a URL shortener");
    await user.click(startBtn);
    expect(screen.getByText("Checking the topic…")).toBeInTheDocument();

    await act(async () => {
      await new Promise((r) => setTimeout(r, 210));
    });
    await user.click(startBtn);
    expect(screen.getByText("Checking the topic…")).toBeInTheDocument();

    await act(async () => {
      resolveCheck({ ok: false, when: "10 Dec" });
    });
    expect(await screen.findByText(/You already did this on 10 Dec/i)).toBeInTheDocument();
    expect(screen.queryByText("Checking the topic…")).toBeNull();
    expect(screen.getAllByText(/Pick a different one/)).toHaveLength(1);
    await user.click(startBtn);
    expect(screen.getByRole("button", { name: "Start session" })).toBeInTheDocument();
  });

  it("#9b: ignores stale topic generation response after switching mode", async () => {
    const user = userEvent.setup();
    let resolveGenerate!: (res: GenerateTopicResponse) => void;
    const base = createMockApi({ delayMs: 0 });
    const api: VoiceAgentApi = {
      ...base,
      generateTopic: vi.fn(
        () =>
          new Promise<GenerateTopicResponse>((resolve) => {
            resolveGenerate = resolve;
          }),
      ),
    };

    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/"]}>
          <HomePage />
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    await user.click(await screen.findByRole("button", { name: /Generate with the local model/i }));
    await user.click(screen.getByRole("button", { name: /Toastmasters speech/i }));

    await act(async () => {
      resolveGenerate({ topic: "Design a distributed lock", source: "model" });
    });

    expect(screen.getByLabelText("Speech title")).toHaveValue("");
  });

  it("#11 & copy 4 & copy 6: shows Starting up on /health 503, refuses Start, and removes PostgreSQL text", async () => {
    const fetch503 = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/health")) {
        return new Response(JSON.stringify({ ready: false, status: "starting" }), {
          status: 503,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/api/sessions")) {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(JSON.stringify({ topics: [] }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    const httpApi = new HttpApi("http://127.0.0.1:8765", fetch503 as unknown as typeof fetch);
    const { unmount } = render(
      <ApiContext.Provider value={httpApi}>
        <MemoryRouter initialEntries={["/"]}>
          <HomePage />
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    expect(await screen.findByText("Starting up")).toBeInTheDocument();
    expect(screen.queryByText(/Database/i)).not.toBeInTheDocument();
    fireEvent.change(screen.getByPlaceholderText(/Type your own/i), {
      target: { value: "Design a cache" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Start session" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Models are not ready yet.");
    expect(screen.getByRole("button", { name: "Start session" })).toBeInTheDocument();
    unmount();

    const fetchDown = vi.fn(async () => {
      throw new Error("Network error");
    });
    const downApi = new HttpApi("http://127.0.0.1:8765", fetchDown as unknown as typeof fetch);
    render(
      <ApiContext.Provider value={downApi}>
        <MemoryRouter initialEntries={["/"]}>
          <HomePage />
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    expect(await screen.findByText(/The local server is not reachable/i)).toBeInTheDocument();
    expect(screen.queryByText(/postgresql/i)).not.toBeInTheDocument();
    fireEvent.change(screen.getByPlaceholderText(/Type your own/i), {
      target: { value: "Design a cache" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Start session" }));
    expect(await screen.findByText("Local server is not reachable")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Start session" })).toBeInTheDocument();
  });

  it("#12: guards double-click starter chip with ref and preserves prompt on live_session error", async () => {
    const user = userEvent.setup();
    let releaseStream!: () => void;
    const chatSpy = vi.fn(async function* (): AsyncIterable<ChatStreamEvent> {
      await new Promise<void>((resolve) => {
        releaseStream = resolve;
      });
      yield {
        type: "done",
        message_id: "m1",
        thinking_ms: 10,
        answer_tokens: 5,
        truncated: false,
      };
    });

    const base = createMockApi({ delayMs: 0 });
    const api: VoiceAgentApi = {
      ...base,
      chatHistory: vi.fn(async () => []),
      chat: chatSpy,
    };

    const { unmount } = render(
      <ApiContext.Provider value={api}>
        <ReviewChatPanel sessionId="s-1" />
      </ApiContext.Provider>,
    );

    const chip = await screen.findByRole("button", { name: "Where did I ramble?" });
    fireEvent.click(chip);
    fireEvent.click(chip);
    expect(chatSpy).toHaveBeenCalledTimes(1);
    releaseStream();
    unmount();

    const liveErrApi: VoiceAgentApi = {
      ...base,
      chatHistory: vi.fn(async () => []),
      chat: async function* () {
        throw new ChatApiError("live_session", "Live session active", 409);
      },
    };
    render(
      <ApiContext.Provider value={liveErrApi}>
        <ReviewChatPanel sessionId="s-2" />
      </ApiContext.Provider>,
    );

    const textarea = await screen.findByLabelText("Chat message");
    await user.type(textarea, "How did I explain sharding?");
    await user.click(screen.getByRole("button", { name: "Send" }));

    expect(await screen.findByText(/Chat is unavailable while a voice session is live/i)).toBeInTheDocument();
    expect(textarea).toHaveValue("How did I explain sharding?");
  });

  it("#18 & #19 & copy 10: Toastmasters review hides empty Notes tab, uses Toastmasters chat chips, and supports keyboard tab navigation", async () => {
    const user = userEvent.setup();
    const base = createMockApi({ delayMs: 0 });
    const api: VoiceAgentApi = {
      ...base,
      chatHistory: vi.fn(async () => []),
      getSession: vi.fn(async () => ({
        mode: "toastmasters" as const,
        session: {
          id: "tm-real-1",
          mode: "toastmasters" as const,
          title: "My Leadership Speech",
          when: "11 Dec",
          dur: "05:30",
          durationSeconds: 330,
          status: "ended" as const,
          pill: ["ok", "Ended"] as ["ok", string],
          stat: "1 turn",
          snip: "",
          isMock: false,
        },
        dateLabel: "11 Dec",
        presetLabel: "Standard 5 to 7 min",
        statusPill: ["ok", "Ended"] as ["ok", string],
        timingSource: "nemotron_stream" as const,
        speechDurationLabel: "05:30",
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
        isMock: false,
      })),
    };

    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/review/toastmasters/tm-real-1"]}>
          <Routes>
            <Route path="/review/toastmasters/:id" element={<ReviewToastmastersPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    const tablist = await screen.findByRole("tablist", { name: "Review sections" });
    expect(tablist).toBeInTheDocument();
    expect(screen.queryByRole("tab", { name: "Notes and diagram" })).not.toBeInTheDocument();

    const transcriptTab = screen.getByRole("tab", { name: "Transcript" });
    transcriptTab.focus();
    await user.keyboard("{ArrowRight}");

    const chatTab = screen.getByRole("tab", { name: "Chat" });
    expect(chatTab).toHaveAttribute("aria-selected", "true");
    expect(await screen.findByRole("button", { name: "What was my strongest point?" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Summarise my design" })).not.toBeInTheDocument();
    expect(screen.getByText(/Uses the transcript of your speech/i)).toBeInTheDocument();
  });

  it("#19 & copy 9: Escape closes DeleteSessionConfirm, copy mentions notes and diagram, and ReviewListPage trash button toggles", async () => {
    const user = userEvent.setup();
    const onCancel = vi.fn();
    const { unmount } = render(
      <DeleteSessionConfirm
        deleting={false}
        error={null}
        onConfirm={vi.fn()}
        onCancel={onCancel}
      />,
    );

    expect(
      screen.getByText(/This removes the transcript, notes and diagram and cannot be undone/i),
    ).toBeInTheDocument();
    await user.keyboard("{Escape}");
    expect(onCancel).toHaveBeenCalledTimes(1);
    unmount();

    const base = createMockApi({ delayMs: 0 });
    render(
      <ApiContext.Provider value={base}>
        <MemoryRouter initialEntries={["/review/system-design"]}>
          <Routes>
            <Route path="/review/system-design" element={<ReviewListPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    const deleteButtons = await screen.findAllByRole("button", { name: /^Delete /i });
    await user.click(deleteButtons[0]);
    expect(screen.getByText(/Delete this session/i)).toBeInTheDocument();
    await user.click(deleteButtons[0]);
    expect(screen.queryByText(/Delete this session/i)).not.toBeInTheDocument();
  });

  it("handles WorkspacePanel store.load rejection without unhandled rejection", async () => {
    const store = {
      load: vi.fn(async () => {
        throw new Error("Load failed");
      }),
      save: vi.fn(async () => undefined),
    };

    render(<WorkspacePanel sessionId="ws-err-1" store={store} />);
    await waitFor(() => expect(store.load).toHaveBeenCalledWith("ws-err-1"));
  });

  it("#7, #8, #16, #17, #20 & .confirm .grow: CSS layout and contrast rules are present", () => {
    const appCss = readFileSync(resolve(__dirname, "../src/styles/app.css"), "utf8");
    const resizeCss = readFileSync(resolve(__dirname, "../src/styles/resize.css"), "utf8");

    expect(appCss).toContain(".confirm .grow {\n  flex: 1 1 14rem;");
    expect(appCss).toContain(".topbar .nav {\n    order: 3;\n    flex-basis: 100%;");
    expect(appCss).toContain(".review-header-title {\n  flex: 1 1 240px;");
    expect(appCss).toContain(".ticks .tick-over {\n    display: none;");
    expect(appCss).toContain("overflow-wrap: anywhere;");
    expect(appCss).toContain("--fg-faint: #5e6a7a;");
    expect(appCss).toContain("--fg-faint: #8591a2;");
    expect(resizeCss).toContain("minmax(320px, var(--split-left, 0.45fr))");
    expect(resizeCss).toContain("body:has(.work.split) .topbar");
  });
});
