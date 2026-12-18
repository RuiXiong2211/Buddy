import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  ApiContext,
  ChatApiError,
  HttpApi,
  createMockApi,
  parseSseStream,
  type ChatMessage,
  type ChatRequestOptions,
  type ChatStreamEvent,
  type VoiceAgentApi,
} from "../src/api";
import {
  CHAT_THINKING_STORAGE_KEY,
  ReviewChatPanel,
  STARTER_CHIPS,
} from "../src/components/ReviewChatPanel";
import { SafeMarkdown } from "../src/components/SafeMarkdown";
import { ReviewSystemDesignPage } from "../src/pages/ReviewSystemDesignPage";
import { ReviewToastmastersPage } from "../src/pages/ReviewToastmastersPage";

function streamFromChunks(chunks: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  return new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(encoder.encode(chunk));
      }
      controller.close();
    },
  });
}

describe("parseSseStream and HttpApi chat", () => {
  it("parses SSE events split mid-event and ignores keepalive comments", async () => {
    const stream = streamFromChunks([
      ": keepalive\n\neve",
      'nt: thinking\ndata: {"text":"step ',
      '1"}\n\nevent: ans',
      'wer\ndata: {"text":"hi"}\n\n',
      'event: done\ndata: {"message_id":"m1","thinking_ms":1400,"answer_tokens":1,"truncated":false}\n\n',
    ]);
    const events: Array<{ event: string; data: string }> = [];
    for await (const ev of parseSseStream(stream)) {
      events.push(ev);
    }
    expect(events).toEqual([
      { event: "thinking", data: '{"text":"step 1"}' },
      { event: "answer", data: '{"text":"hi"}' },
      {
        event: "done",
        data: '{"message_id":"m1","thinking_ms":1400,"answer_tokens":1,"truncated":false}',
      },
    ]);
  });

  it("streams HttpApi.chat events and throws ChatApiError on 409/503", async () => {
    const fetchMock = vi.fn(async (_input: string, init?: RequestInit) => {
      if (init?.method === "POST") {
        const body = JSON.parse(String(init.body)) as { message: string };
        if (body.message === "trigger-live") {
          return new Response(
            JSON.stringify({ code: "live_session", message: "Voice session is live." }),
            { status: 409, headers: { "Content-Type": "application/json" } },
          );
        }
        return new Response(
          streamFromChunks([
            'event: thinking\ndata: {"text":"plan"}\n\n',
            'event: answer\ndata: {"text":"done"}\n\n',
            'event: done\ndata: {"message_id":"a1","thinking_ms":1200,"answer_tokens":1,"truncated":false,"truncated_context":true}\n\n',
          ]),
          { status: 200, headers: { "Content-Type": "text/event-stream" } },
        );
      }
      if (init?.method === "DELETE") {
        return new Response(null, { status: 204 });
      }
      return new Response(JSON.stringify([]), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    const api = new HttpApi("", fetchMock as unknown as typeof fetch);
    expect(await api.chatHistory("s1")).toEqual([]);
    await api.clearChat("s1");

    const received: ChatStreamEvent[] = [];
    for await (const ev of api.chat("s1", "hello", { thinking: true })) {
      received.push(ev);
    }
    expect(received).toEqual([
      { type: "thinking", text: "plan" },
      { type: "answer", text: "done" },
      {
        type: "done",
        message_id: "a1",
        thinking_ms: 1200,
        answer_tokens: 1,
        truncated: false,
        truncated_context: true,
      },
    ]);

    let caught: unknown;
    try {
      for await (const _ev of api.chat("s1", "trigger-live")) {
        undefined;
      }
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(ChatApiError);
    expect((caught as ChatApiError).code).toBe("live_session");
  });
});

describe("SafeMarkdown", () => {
  afterEach(() => cleanup());

  it("renders markdown elements and keeps XSS payloads as literal text", () => {
    const md = [
      "Paragraph with **bold**, *italic*, and `code`.",
      "",
      "- Bullet one",
      "- Bullet <script>alert(1)</script>",
      "",
      "1. First item",
      "2. <img src=x onerror=alert(1)>",
      "",
      "```",
      "const x = '<script>bad()</script>';",
      "```",
    ].join("\n");

    const { container } = render(<SafeMarkdown text={md} />);
    expect(container.querySelector("script")).toBeNull();
    expect(container.querySelector("img")).toBeNull();
    expect(container.querySelector("strong")?.textContent).toBe("bold");
    expect(container.querySelector("em")?.textContent).toBe("italic");
    expect(container.querySelector("pre code")?.textContent).toContain("<script>bad()</script>");
    expect(container.textContent).toContain("<script>alert(1)</script>");
    expect(container.textContent).toContain("<img src=x onerror=alert(1)>");
  });
});

describe("ReviewChatPanel", () => {
  beforeEach(() => {
    localStorage.clear();
  });

  afterEach(() => {
    cleanup();
    localStorage.clear();
  });

  it("keeps thinking collapsed by default while streaming and after answer, persists toggle, and shows truncated context", async () => {
    let releaseAnswer!: () => void;
    const waitAnswer = new Promise<void>((resolve) => {
      releaseAnswer = resolve;
    });
    const sent: Array<{ message: string; thinking?: boolean }> = [];

    const api: VoiceAgentApi = {
      ...createMockApi({ delayMs: 0 }),
      async chatHistory() {
        return [];
      },
      async clearChat() {
        return;
      },
      async *chat(_id: string, message: string, options?: ChatRequestOptions) {
        sent.push({ message, thinking: options?.thinking });
        yield { type: "thinking", text: "Checking turn 2 numbers." };
        await waitAnswer;
        yield { type: "answer", text: "Strongest point was **turn 2**." };
        yield {
          type: "done",
          message_id: "m-1",
          thinking_ms: 2400,
          answer_tokens: 5,
          truncated: false,
          truncated_context: true,
        };
      },
    };

    render(
      <ApiContext.Provider value={api}>
        <ReviewChatPanel sessionId="20261210T145448Z-abc123" />
      </ApiContext.Provider>,
    );

    const notesChip = await screen.findByRole("button", { name: "Review my notes" });
    expect(screen.getByRole("button", { name: "Review my notes and diagram" })).toBeTruthy();

    fireEvent.click(notesChip);

    const liveToggle = await screen.findByRole("button", { name: "Thinking…" });
    expect(liveToggle.getAttribute("aria-expanded")).toBe("false");
    expect(screen.queryByText("Checking turn 2 numbers.")).toBeNull();

    releaseAnswer();

    const collapsedToggle = await screen.findByRole("button", { name: /^Thought for \d+ s$/ });
    expect(collapsedToggle.getAttribute("aria-expanded")).toBe("false");
    expect(screen.queryByText("Checking turn 2 numbers.")).toBeNull();
    expect(screen.getByText("turn 2")).toBeTruthy();
    expect(screen.getByText("Earlier turns were omitted to fit the context limit.")).toBeTruthy();

    fireEvent.click(collapsedToggle);
    expect(screen.getByText("Checking turn 2 numbers.")).toBeTruthy();

    expect(sent[0]).toEqual({
      message: STARTER_CHIPS[0].prompt,
      thinking: true,
    });

    const toggle = screen.getByLabelText("Thinking") as HTMLInputElement;
    expect(toggle.checked).toBe(true);
    fireEvent.click(toggle);
    expect(toggle.checked).toBe(false);
    expect(localStorage.getItem(CHAT_THINKING_STORAGE_KEY)).toBe("false");
  });

  it("hides raw reasoning from a fake SSE stream behind a collapsed Thought for N s disclosure", async () => {
    const encoder = new TextEncoder();
    let streamController!: ReadableStreamDefaultController<Uint8Array>;
    const sseStream = new ReadableStream<Uint8Array>({
      start(controller) {
        streamController = controller;
      },
    });
    const fetchMock = vi.fn(async (_url: string, init?: RequestInit) => {
      if (init?.method === "POST") {
        return new Response(sseStream, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        });
      }
      return new Response(JSON.stringify([]), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });
    const api = new HttpApi("", fetchMock as unknown as typeof fetch);

    render(
      <ApiContext.Provider value={api}>
        <ReviewChatPanel sessionId="20261212T033839Z-yuidi4" />
      </ApiContext.Provider>,
    );

    const input = await screen.findByLabelText("Chat message");
    fireEvent.change(input, { target: { value: "What was the main weakness?" } });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));

    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));
    streamController.enqueue(
      encoder.encode(
        'event: thinking\ndata: {"text":"Here\'s a thinking process: 1. Analyze User Input"}\n\n',
      ),
    );

    const thinkingBtn = await screen.findByRole("button", { name: "Thinking…" });
    expect(thinkingBtn.getAttribute("aria-expanded")).toBe("false");
    expect(screen.queryByText(/Here's a thinking process/i)).toBeNull();

    streamController.enqueue(
      encoder.encode(
        'event: answer\ndata: {"text":"You skipped capacity estimates in turn 11."}\n\n',
      ),
    );
    streamController.enqueue(
      encoder.encode(
        'event: done\ndata: {"message_id":"m-sse","thinking_ms":23000,"answer_tokens":8,"truncated":false}\n\n',
      ),
    );
    streamController.close();

    expect(
      await screen.findByText("You skipped capacity estimates in turn 11."),
    ).toBeInTheDocument();
    const disclosure = screen.getByRole("button", { name: /^Thought for \d+ s$/ });
    expect(disclosure.getAttribute("aria-expanded")).toBe("false");
    expect(screen.queryByText(/Here's a thinking process/i)).toBeNull();

    fireEvent.click(disclosure);
    expect(disclosure.getAttribute("aria-expanded")).toBe("true");
    expect(screen.getByText(/Here's a thinking process/i)).toBeInTheDocument();
  });

  it("supports Stop cancellation, Error + Retry, Clear chat confirm, and disabled states", async () => {
    let attempt = 0;
    let aborted = false;
    const clearSpy = vi.fn(async () => undefined);
    const history: ChatMessage[] = [];

    const api: VoiceAgentApi = {
      ...createMockApi({ delayMs: 0 }),
      async chatHistory() {
        return history;
      },
      clearChat: clearSpy,
      async *chat(_id: string, message: string, options?: ChatRequestOptions) {
        attempt += 1;
        if (message === "slow-stop") {
          yield { type: "thinking", text: "Working..." };
          yield { type: "answer", text: "Partial answer" };
          await new Promise<void>((resolve) => {
            options?.signal?.addEventListener("abort", () => {
              aborted = true;
              resolve();
            });
          });
          return;
        }
        if (message === "flaky" && attempt === 2) {
          throw new Error("Temporary glitch");
        }
        if (message === "live-err") {
          throw new ChatApiError("live_session", "Voice session live.", 409);
        }
        yield { type: "answer", text: `Recovered: ${message}` };
        yield {
          type: "done",
          message_id: `m-${attempt}`,
          thinking_ms: null,
          answer_tokens: 2,
          truncated: false,
        };
      },
    };

    render(
      <ApiContext.Provider value={api}>
        <ReviewChatPanel sessionId="20261210T145448Z-abc123" />
      </ApiContext.Provider>,
    );

    const input = await screen.findByLabelText("Chat message");
    fireEvent.change(input, { target: { value: "slow-stop" } });
    fireEvent.keyDown(input, { key: "Enter", shiftKey: false });

    const stopBtn = await screen.findByRole("button", { name: "Stop" });
    await screen.findByText("Partial answer");
    fireEvent.click(stopBtn);

    await waitFor(() => {
      expect(aborted).toBe(true);
      expect(screen.getByText("Stopped early")).toBeTruthy();
    });

    fireEvent.change(input, { target: { value: "flaky" } });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));

    await screen.findByText("Temporary glitch");
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    await screen.findByText("Recovered: flaky");

    fireEvent.click(screen.getByRole("button", { name: "Clear chat" }));
    await screen.findByText("Clear all messages in this chat?");
    fireEvent.click(screen.getByRole("button", { name: "Confirm clear" }));
    await waitFor(() => {
      expect(clearSpy).toHaveBeenCalledWith("20261210T145448Z-abc123");
      expect(screen.getByRole("button", { name: "Review my notes" })).toBeTruthy();
    });

    fireEvent.change(input, { target: { value: "live-err" } });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));
    await screen.findByText("Chat is unavailable while a voice session is live.");
    expect((screen.getByLabelText("Chat message") as HTMLTextAreaElement).disabled).toBe(true);
  });

  it("shows Chat tab only on real review detail pages, not mock pages", async () => {
    const mockApi = createMockApi({ delayMs: 0 });
    const mockSessions = await mockApi.listSessions("system_design");
    const mockId = mockSessions[0].id;

    render(
      <ApiContext.Provider value={mockApi}>
        <MemoryRouter initialEntries={[`/review/system-design/${mockId}`]}>
          <Routes>
            <Route path="/review/system-design/:id" element={<ReviewSystemDesignPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    await screen.findByRole("heading", { level: 1 });
    expect(screen.queryByRole("tab", { name: "Chat" })).toBeNull();
    cleanup();

    const realSessionId = "20261210T145448Z-real01";
    const realFetch = vi.fn(async (url: string) => {
      if (url.endsWith("/chat")) {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(
        JSON.stringify({
          schema_version: 1,
          id: realSessionId,
          mode: "toastmasters",
          title: "My Speech",
          topic: "My Speech",
          started_at: "2026-12-10T14:54:48Z",
          ended_at: "2026-12-10T15:00:00Z",
          active_duration_ms: 300000,
          status: "ended",
          turns: 1,
          transcript: [
            {
              speaker: "user",
              text: "Hello Toastmasters.",
              status: "final",
              turn_id: 1,
              played_ms: null,
              at_ms: 1000,
            },
          ],
          notes: "Opening hook",
          diagram: null,
          has_diagram_png: false,
          diagram_analysis: { status: "none" },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    });

    const realApi = new HttpApi("", realFetch as unknown as typeof fetch);
    render(
      <ApiContext.Provider value={realApi}>
        <MemoryRouter initialEntries={[`/review/toastmasters/${realSessionId}`]}>
          <Routes>
            <Route path="/review/toastmasters/:id" element={<ReviewToastmastersPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    const chatTab = await screen.findByRole("tab", { name: "Chat" });
    fireEvent.click(chatTab);
    await screen.findByRole("button", { name: "What was my strongest point?" });
  });
});
