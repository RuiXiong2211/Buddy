import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiContext,
  createMockApi,
  type CheckTopicRequest,
  type GenerateTopicRequest,
  type GenerateTopicResponse,
  type SuggestTopicsRequest,
  type VoiceAgentApi,
} from "../src/api";
import { HomePage } from "../src/pages/HomePage";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

function renderHome(api: VoiceAgentApi) {
  return render(
    <ApiContext.Provider value={api}>
      <MemoryRouter initialEntries={["/"]}>
        <HomePage />
      </MemoryRouter>
    </ApiContext.Provider>,
  );
}

describe("HomePage topic picker (select, suggest, randomise)", () => {
  it("loads suggestion chips, fills the field on click, shuffles, and refreshes on mode/preset switch", async () => {
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    const base = createMockApi({ delayMs: 0, sessions: [] });
    let sdShuffle = 0;
    const suggestCalls: SuggestTopicsRequest[] = [];
    const api: VoiceAgentApi = {
      ...base,
      async suggestTopics(req) {
        suggestCalls.push(req);
        if (req.mode === "system_design") {
          sdShuffle += 1;
          if (sdShuffle === 1) {
            return {
              topics: [
                "Design a URL shortener",
                "Design a rate limiter",
                "Design a chat service",
                "Design a web crawler",
                "Design a notification service",
                "Design a job scheduler",
              ],
            };
          }
          return {
            topics: [
              "Design a payment ledger",
              "Design a search engine",
              "Design a file sync client",
              "Design a metrics pipeline",
              "Design a feature flag service",
              "Design a lock manager",
            ],
          };
        }
        if (req.preset === "tm_topics") {
          return {
            topics: [
              "What everyday object could you not live without?",
              "Describe a meal that reminds you of home",
            ],
          };
        }
        return {
          topics: [
            "The quiet power of saying no",
            "What a missed train taught me about patience",
          ],
        };
      },
    };

    renderHome(api);

    const firstChip = await screen.findByRole("button", { name: "Design a URL shortener" });
    fireEvent.click(firstChip);
    const topicInput = screen.getByPlaceholderText(
      "Type a topic or a theme",
    ) as HTMLInputElement;
    expect(topicInput.value).toBe("Design a URL shortener");

    fireEvent.click(screen.getByRole("button", { name: "Shuffle" }));
    expect(await screen.findByRole("button", { name: "Design a payment ledger" })).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /Toastmasters speech/i }));
    expect(
      await screen.findByRole("button", { name: "The quiet power of saying no" }),
    ).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /Table Topics 1 to 2 min/i }));
    expect(
      await screen.findByRole("button", {
        name: "What everyday object could you not live without?",
      }),
    ).toBeTruthy();

    expect(suggestCalls.some((c) => c.mode === "toastmasters" && c.preset === "tm_standard")).toBe(
      true,
    );
    expect(suggestCalls.some((c) => c.mode === "toastmasters" && c.preset === "tm_topics")).toBe(
      true,
    );
    expect(errorSpy).not.toHaveBeenCalled();
  });

  it("shows repeat banner and blocks Start when user types a used topic", async () => {
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    const base = createMockApi({ delayMs: 0, sessions: [] });
    const checkCalls: CheckTopicRequest[] = [];
    const api: VoiceAgentApi = {
      ...base,
      async checkTopic(req) {
        checkCalls.push(req);
        if (req.topic.toLowerCase().includes("rate limiter")) {
          return {
            ok: false,
            session_id: "20261210T091500Z-abc123",
            matched_title: "Design a distributed rate limiter",
            when: "10 Dec, 09:15",
          };
        }
        return { ok: true };
      },
    };

    renderHome(api);

    const topicInput = screen.getByPlaceholderText(
      "Type a topic or a theme",
    ) as HTMLInputElement;
    fireEvent.change(topicInput, { target: { value: "Design a distributed rate limiter" } });

    await waitFor(() => {
      expect(
        screen.getByText(/You already did this on 10 Dec, 09:15\. Pick a different one\./),
      ).toBeTruthy();
    });
    const startBtn = screen.getByRole("button", { name: "Start session" }) as HTMLButtonElement;
    expect(startBtn.disabled).toBe(false);
    fireEvent.click(startBtn);
    expect(topicInput).toHaveFocus();
    expect(screen.getAllByText(/Pick a different one/)).toHaveLength(1);

    fireEvent.change(topicInput, { target: { value: "Design a brand new ledger" } });
    await waitFor(() => {
      expect(screen.queryByText(/Pick a different one/)).toBeNull();
    });
    expect(checkCalls.length).toBeGreaterThanOrEqual(2);
    expect(errorSpy).not.toHaveBeenCalled();
  });

  it("handles generate success, failure without clearing field, and built-in list fallback label", async () => {
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    const base = createMockApi({ delayMs: 0, sessions: [] });
    const queue: Array<GenerateTopicResponse | Error> = [
      { topic: "Design a streaming telemetry pipeline", source: "model" },
      new Error("Couldn't write a new topic, try again or type one"),
      {
        topic: "Design a URL shortener",
        source: "list",
        fallbackReason: "live_session",
      },
    ];
    const genCalls: GenerateTopicRequest[] = [];
    const api: VoiceAgentApi = {
      ...base,
      async generateTopic(req) {
        genCalls.push(req);
        const next = queue.shift();
        if (next instanceof Error) throw next;
        return next ?? { topic: "Design a fallback", source: "model" };
      },
    };

    renderHome(api);
    const topicInput = screen.getByPlaceholderText(
      "Type a topic or a theme",
    ) as HTMLInputElement;

    fireEvent.change(topicInput, { target: { value: "telemetry" } });
    const genBtn = screen.getByRole("button", { name: "Write one for me" });
    fireEvent.click(genBtn);
    await waitFor(() => {
      expect(topicInput.value).toBe("Design a streaming telemetry pipeline");
    });
    expect(
      screen.getByRole("button", { name: "Write one for me" }),
    ).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Write one for me" }));
    expect(
      await screen.findByText("Couldn't write a new topic, try again or type one"),
    ).toBeTruthy();
    expect(topicInput.value).toBe("Design a streaming telemetry pipeline");

    fireEvent.click(screen.getByRole("button", { name: "Write one for me" }));
    await waitFor(() => {
      expect(topicInput.value).toBe("Design a URL shortener");
    });
    expect(screen.getByRole("button", { name: "Pick a random topic" })).toBeTruthy();
    expect(
      screen.getByText("Using the built-in list while a session is live"),
    ).toBeTruthy();
    expect(genCalls).toHaveLength(3);
    expect(genCalls.map((call) => call.theme)).toEqual(["telemetry", "telemetry", "telemetry"]);
    expect(errorSpy).not.toHaveBeenCalled();
  });
});
