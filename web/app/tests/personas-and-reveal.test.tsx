import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiContext, PERSONA_STORAGE_KEY, createMockApi, type VoiceAgentApi } from "../src/api";
import { SmoothRevealScheduler } from "../src/hooks/useSmoothReveal";
import { HomePage } from "../src/pages/HomePage";
import { LiveSystemDesignPage } from "../src/pages/LiveSystemDesignPage";
import { LiveToastmastersPage } from "../src/pages/LiveToastmastersPage";
import { ReviewSystemDesignPage } from "../src/pages/ReviewSystemDesignPage";
import { ReviewToastmastersPage } from "../src/pages/ReviewToastmastersPage";

class FakeSocket {
  static instances: FakeSocket[] = [];
  readyState = 1;
  binaryType = "arraybuffer";
  onopen: ((event: unknown) => void) | null = null;
  onmessage: ((event: { data: unknown }) => void) | null = null;
  onerror: ((event: unknown) => void) | null = null;
  onclose: ((event: { code?: number; reason?: string }) => void) | null = null;
  sent: Array<string | Uint8Array> = [];

  constructor(_url: string) {
    FakeSocket.instances.push(this);
    queueMicrotask(() => {
      this.onopen?.({});
    });
  }

  send(data: string | Uint8Array | ArrayBuffer): void {
    if (typeof data === "string") {
      this.sent.push(data);
    } else if (data instanceof Uint8Array) {
      this.sent.push(data);
    } else {
      this.sent.push(new Uint8Array(data));
    }
  }

  close(code = 1000, reason = ""): void {
    this.readyState = 3;
    this.onclose?.({ code, reason });
  }
}

describe("SmoothRevealScheduler", () => {
  it("paces word-by-word with a fake clock and bounds render emissions", () => {
    let now = 0;
    const sched = new SmoothRevealScheduler({
      nowMs: () => now,
      wordsPerSec: 2.5,
      minRenderIntervalMs: 50,
    });

    const first = sched.pushPartial("One two three four");
    expect(first.fullText.trim()).toBe("One");
    expect(first.isRevealing).toBe(true);

    now = 399;
    expect(sched.tick().changed).toBe(false);

    now = 400;
    const second = sched.tick();
    expect(second.changed).toBe(true);
    expect(second.snapshot.fullText.trim()).toBe("One two");

    now = 800;
    const third = sched.tick();
    expect(third.changed).toBe(true);
    expect(third.snapshot.fullText.trim()).toBe("One two three");

    now = 1200;
    const fourth = sched.tick();
    expect(fourth.changed).toBe(true);
    expect(fourth.snapshot.fullText.trim()).toBe("One two three four");
    expect(fourth.snapshot.isRevealing).toBe(false);
  });

  it("catches up when the next clause arrives while words are still pending", () => {
    let now = 0;
    const sched = new SmoothRevealScheduler({
      nowMs: () => now,
      wordsPerSec: 2.5,
      minRenderIntervalMs: 50,
    });

    sched.pushPartial("Alpha beta gamma delta");
    now = 100;
    sched.pushPartial("Alpha beta gamma delta epsilon zeta", 600);

    let revealedAt600 = "";
    for (let t = 150; t <= 750; t += 50) {
      now = t;
      revealedAt600 = sched.tick().snapshot.fullText;
    }
    expect(revealedAt600).toBe("Alpha beta gamma delta epsilon zeta");
  });

  it("caps render emissions under rapid animation frames", () => {
    let now = 0;
    const sched = new SmoothRevealScheduler({
      nowMs: () => now,
      minRenderIntervalMs: 50,
    });

    sched.pushPartial("a b c d e f g h i j k l m n o p", 200);
    let emitCount = 0;
    for (let frame = 1; frame <= 100; frame += 1) {
      now = frame;
      if (sched.tick().changed) emitCount += 1;
    }
    expect(emitCount).toBeLessThanOrEqual(3);
  });

  it("snaps on final, stops immediately on barge-in, supports reduced-motion, and resets on non-prefix", () => {
    let now = 0;
    const sched = new SmoothRevealScheduler({ nowMs: () => now });
    sched.pushPartial("First clause words here");
    const snapped = sched.snapFinal("First clause words here and final.");
    expect(snapped.fullText).toBe("First clause words here and final.");
    expect(snapped.isRevealing).toBe(false);

    sched.pushPartial("Another long spoken response");
    const stopped = sched.stopImmediate("Another long");
    expect(stopped.fullText).toBe("Another long");
    expect(stopped.isRevealing).toBe(false);

    sched.pushPartial("Old prefix sentence");
    const replaced = sched.pushPartial("Completely different text");
    expect(replaced.fullText.trim()).toBe("Completely");
    expect(replaced.totalCount).toBe(3);

    const reduced = new SmoothRevealScheduler({ nowMs: () => now, reducedMotion: true });
    const immediate = reduced.pushPartial("Full clause shown immediately.");
    expect(immediate.fullText).toBe("Full clause shown immediately.");
    expect(immediate.isRevealing).toBe(false);
  });
});

describe("Persona selector, Live header, and Review label", () => {
  const OriginalWs = globalThis.WebSocket;

  beforeEach(() => {
    FakeSocket.instances = [];
    window.localStorage.clear();
    Object.defineProperty(globalThis, "WebSocket", {
      configurable: true,
      writable: true,
      value: FakeSocket,
    });
  });

  afterEach(() => {
    Object.defineProperty(globalThis, "WebSocket", {
      configurable: true,
      writable: true,
      value: OriginalWs,
    });
    vi.restoreAllMocks();
  });

  it("renders three personas, defaults to Neutral, remembers choice, and sends persona in session.hello", async () => {
    const user = userEvent.setup();
    const previewSpy = vi.fn().mockResolvedValue(new Blob([new Uint8Array(44)], { type: "audio/wav" }));
    const baseApi = createMockApi({ delayMs: 0 });
    const api: VoiceAgentApi = {
      ...baseApi,
      previewPersona: previewSpy,
    };

    const { unmount } = render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/"]}>
          <Routes>
            <Route path="/" element={<HomePage />} />
            <Route path="/live/system-design" element={<LiveSystemDesignPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    const neutralBtn = screen.getByRole("button", { name: /^Neutral\b/i });
    const strictBtn = screen.getByRole("button", { name: /^Strict\b/i });
    const encouragingBtn = screen.getByRole("button", { name: /^Encouraging\b/i });

    expect(neutralBtn).toHaveAttribute("aria-pressed", "true");
    expect(strictBtn).toHaveAttribute("aria-pressed", "false");
    expect(encouragingBtn).toHaveAttribute("aria-pressed", "false");

    await user.click(screen.getByRole("button", { name: "Hear Strict voice" }));
    expect(previewSpy).toHaveBeenCalledWith("strict");

    await user.click(strictBtn);
    expect(strictBtn).toHaveAttribute("aria-pressed", "true");
    expect(window.localStorage.getItem(PERSONA_STORAGE_KEY)).toBe("strict");

    unmount();

    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/"]}>
          <Routes>
            <Route path="/" element={<HomePage />} />
            <Route path="/live/system-design" element={<LiveSystemDesignPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    expect(screen.getByRole("button", { name: /^Strict\b/i })).toHaveAttribute(
      "aria-pressed",
      "true",
    );

    await user.type(screen.getByPlaceholderText(/Type a topic/i), "Design a search engine");
    const startButton = screen.getByRole("button", { name: "Start session" });
    await waitFor(() =>
      expect(screen.getByTestId("readiness-badge")).toHaveTextContent(/^Ready/),
    );
    await user.click(startButton);

    expect(await screen.findByTestId("live-persona")).toHaveTextContent("Interviewer: Strict");

    await act(async () => {
      await Promise.resolve();
    });
    expect(FakeSocket.instances.length).toBe(1);
    const hello = JSON.parse(String(FakeSocket.instances[0].sent[0])) as {
      type: string;
      persona?: string;
    };
    expect(hello.type).toBe("session.hello");
    expect(hello.persona).toBe("strict");
  });

  it("hides the persona picker in Toastmasters and starts with the neutral persona", async () => {
    const user = userEvent.setup();
    window.localStorage.setItem(PERSONA_STORAGE_KEY, "strict");
    render(
      <ApiContext.Provider value={createMockApi({ delayMs: 0 })}>
        <MemoryRouter initialEntries={["/"]}>
          <Routes>
            <Route path="/" element={<HomePage />} />
            <Route path="/live/toastmasters" element={<LiveToastmastersPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    expect(screen.getByRole("button", { name: /^Strict\b/i })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Toastmasters speech/i }));
    expect(screen.queryByRole("button", { name: /^Strict\b/i })).not.toBeInTheDocument();
    expect(screen.queryByText("Interviewer style")).not.toBeInTheDocument();

    await user.type(screen.getByPlaceholderText(/Type a topic/i), "My speech");
    const startButton = screen.getByRole("button", { name: "Start session" });
    await waitFor(() =>
      expect(screen.getByTestId("readiness-badge")).toHaveTextContent(/^Ready/),
    );
    await user.click(startButton);

    await screen.findByTestId("live-persona");
    await act(async () => {
      await Promise.resolve();
    });
    const hello = JSON.parse(String(FakeSocket.instances[0].sent[0])) as { persona?: string };
    expect(hello.persona).toBe("neutral");
    expect(window.localStorage.getItem(PERSONA_STORAGE_KEY)).toBe("strict");
  });

  it("shows persona in LiveToastmastersPage header and sends it in session.hello", async () => {
    render(
      <MemoryRouter
        initialEntries={[
          {
            pathname: "/live/toastmasters",
            state: { topic: "My speech", persona: "encouraging", autoStart: true },
          },
        ]}
      >
        <Routes>
          <Route path="/live/toastmasters" element={<LiveToastmastersPage />} />
        </Routes>
      </MemoryRouter>,
    );

    expect(screen.getByTestId("live-persona")).toHaveTextContent("Evaluator: Encouraging");
    await act(async () => {
      await Promise.resolve();
    });
    const hello = JSON.parse(String(FakeSocket.instances[0].sent[0])) as { persona?: string };
    expect(hello.persona).toBe("encouraging");
  });

  it("shows persona label on Review pages when present and hides it when absent", async () => {
    const base = createMockApi({ delayMs: 0 });
    const withPersona: VoiceAgentApi = {
      ...base,
      async getSession(id) {
        if (id === "sd-strict") {
          return {
            mode: "system_design",
            session: {
              id,
              mode: "system_design",
              title: "Design a queue",
              when: "10 Dec",
              dur: "05:00",
              durationSeconds: 300,
              status: "ended",
              pill: ["ok", "Ended"],
              stat: "2 turns",
              snip: "",
              persona: "strict",
              isMock: false,
            },
            dateLabel: "10 Dec",
            turnCount: 0,
            statusPill: ["ok", "Ended"],
            turns: [],
            overallLabel: "",
            overallTone: "ok",
            overallSummary: "",
            axes: [],
            drills: [],
            notes: "",
            diagramSnapshot: null,
            isMock: false,
          };
        }
        return {
          mode: "toastmasters",
          session: {
            id,
            mode: "toastmasters",
            title: "Legacy speech",
            when: "10 Dec",
            dur: "03:00",
            durationSeconds: 180,
            status: "ended",
            pill: ["ok", "Ended"],
            stat: "1 turn",
            snip: "",
            isMock: false,
          },
          dateLabel: "10 Dec",
          presetLabel: "1 turn",
          statusPill: ["ok", "Ended"],
          timingSource: "nemotron_stream",
          speechDurationLabel: "03:00",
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
        };
      },
    };

    const { unmount } = render(
      <ApiContext.Provider value={withPersona}>
        <MemoryRouter initialEntries={["/review/system-design/sd-strict"]}>
          <Routes>
            <Route path="/review/system-design/:id" element={<ReviewSystemDesignPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    expect(await screen.findByTestId("review-persona")).toHaveTextContent("Interviewer: Strict");
    unmount();

    render(
      <ApiContext.Provider value={withPersona}>
        <MemoryRouter initialEntries={["/review/toastmasters/tm-legacy"]}>
          <Routes>
            <Route path="/review/toastmasters/:id" element={<ReviewToastmastersPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    expect(await screen.findByText("Legacy speech")).toBeInTheDocument();
    expect(screen.queryByTestId("review-persona")).not.toBeInTheDocument();
  });

  it("stops persona preview audio and revokes object URLs on switch, Start, and unmount", async () => {
    const user = userEvent.setup();
    const createdUrls: string[] = [];
    const revokedUrls: string[] = [];
    const origCreate = URL.createObjectURL;
    const origRevoke = URL.revokeObjectURL;
    let urlCounter = 0;
    URL.createObjectURL = vi.fn(() => {
      const next = `blob:preview-${++urlCounter}`;
      createdUrls.push(next);
      return next;
    });
    URL.revokeObjectURL = vi.fn((u: string) => {
      revokedUrls.push(u);
    });

    const audioInstances: Array<{ pause: ReturnType<typeof vi.fn>; play: ReturnType<typeof vi.fn> }> = [];
    const OrigAudio = globalThis.Audio;
    class FakeAudio {
      onended: (() => void) | null = null;
      onerror: (() => void) | null = null;
      pause = vi.fn();
      play = vi.fn(() => Promise.resolve());
      constructor(_src?: string) {
        audioInstances.push(this);
      }
    }
    Object.defineProperty(globalThis, "Audio", {
      configurable: true,
      writable: true,
      value: FakeAudio,
    });

    try {
      const base = createMockApi();
      const api: VoiceAgentApi = {
        ...base,
        previewPersona: vi.fn(async () => new Blob(["wav"], { type: "audio/wav" })),
      };

      const { unmount } = render(
        <ApiContext.Provider value={api}>
          <MemoryRouter initialEntries={["/"]}>
            <Routes>
              <Route path="/" element={<HomePage />} />
              <Route path="/live/system-design" element={<div>Live SD</div>} />
            </Routes>
          </MemoryRouter>
        </ApiContext.Provider>,
      );

      await user.click(await screen.findByRole("button", { name: "Hear Neutral voice" }));
      expect(audioInstances).toHaveLength(1);
      expect(createdUrls).toEqual(["blob:preview-1"]);

      await user.click(screen.getByRole("button", { name: "Hear Strict voice" }));
      expect(audioInstances).toHaveLength(2);
      expect(audioInstances[0].pause).toHaveBeenCalledTimes(1);
      expect(revokedUrls).toEqual(["blob:preview-1"]);

      await user.type(screen.getByLabelText("Topic"), "Design a cache");
      const startBtn = screen.getByRole("button", { name: "Start session" });
      await waitFor(() =>
        expect(screen.getByTestId("readiness-badge")).toHaveTextContent(/^Ready/),
      );
      await user.click(startBtn);
      await waitFor(() => expect(audioInstances[1].pause).toHaveBeenCalledTimes(1));
      expect(revokedUrls).toEqual(["blob:preview-1", "blob:preview-2"]);
      unmount();

      const view2 = render(
        <ApiContext.Provider value={api}>
          <MemoryRouter initialEntries={["/"]}>
            <HomePage />
          </MemoryRouter>
        </ApiContext.Provider>,
      );
      await user.click(await screen.findByRole("button", { name: "Hear Neutral voice" }));
      expect(audioInstances).toHaveLength(3);
      view2.unmount();
      expect(audioInstances[2].pause).toHaveBeenCalledTimes(1);
      await waitFor(() =>
        expect(revokedUrls).toEqual(["blob:preview-1", "blob:preview-2", "blob:preview-3"]),
      );
    } finally {
      URL.createObjectURL = origCreate;
      URL.revokeObjectURL = origRevoke;
      Object.defineProperty(globalThis, "Audio", {
        configurable: true,
        writable: true,
        value: OrigAudio,
      });
    }
  });
});
