import { act, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  ApiContext,
  PERSONA_STORAGE_KEY,
  createMockApi,
  type VoiceAgentApi,
} from "../src/api";
import { PersonaAvatar } from "../src/components/PersonaAvatar";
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

  emitJson(payload: Record<string, unknown>): void {
    this.onmessage?.({ data: JSON.stringify(payload) });
  }

  close(code = 1000, reason = ""): void {
    this.readyState = 3;
    this.onclose?.({ code, reason });
  }
}

function normalizeIds(html: string): string {
  return html.replace(/va-avatar-clip-[^"')]+/g, "va-avatar-clip-ID");
}

describe("PersonaAvatar", () => {
  it("renders distinct SVGs for neutral, strict, encouraging, and a safe fallback for unknown ids", () => {
    const neutralLarge = render(<PersonaAvatar persona="neutral" size={112} />);
    const strictLarge = render(<PersonaAvatar persona="strict" size={112} />);
    const encouragingLarge = render(<PersonaAvatar persona="encouraging" size={112} />);
    const unknownLarge = render(<PersonaAvatar persona="nonexistent" size={112} />);

    const nHtml = normalizeIds(neutralLarge.container.innerHTML);
    const sHtml = normalizeIds(strictLarge.container.innerHTML);
    const eHtml = normalizeIds(encouragingLarge.container.innerHTML);
    const uHtml = normalizeIds(unknownLarge.container.innerHTML);

    expect(new Set([nHtml, sHtml, eHtml, uHtml]).size).toBe(4);
    expect(unknownLarge.container.querySelector("svg")).toHaveAttribute("data-persona", "unknown");
    expect(unknownLarge.container.querySelectorAll("path").length).toBe(0);

    const neutralSmall = render(<PersonaAvatar persona="neutral" size={32} />);
    const strictSmall = render(<PersonaAvatar persona="strict" size={32} />);
    const encouragingSmall = render(<PersonaAvatar persona="encouraging" size={32} />);

    expect(normalizeIds(neutralSmall.container.innerHTML)).not.toBe(nHtml);
    expect(normalizeIds(strictSmall.container.innerHTML)).not.toBe(sHtml);
    expect(normalizeIds(encouragingSmall.container.innerHTML)).not.toBe(eHtml);
  });

  it("enforces accessible-name rules for standalone vs decorative avatars", () => {
    const { rerender } = render(<PersonaAvatar persona="strict" />);
    const standalone = screen.getByRole("img", { name: "Strict" });
    expect(standalone).not.toHaveAttribute("aria-hidden");
    expect(standalone).toHaveAttribute("width", "40");
    expect(standalone).toHaveAttribute("height", "40");

    rerender(<PersonaAvatar persona="encouraging" title="Warm evaluator" />);
    const withTitle = screen.getByRole("img", { name: "Warm evaluator" });
    expect(withTitle.querySelector("title")?.textContent).toBe("Warm evaluator");

    rerender(<PersonaAvatar persona="neutral" decorative />);
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
    const hiddenSvg = document.querySelector("svg.persona-avatar");
    expect(hiddenSvg).toHaveAttribute("aria-hidden", "true");
    expect(hiddenSvg).not.toHaveAttribute("aria-label");
  });

  it("assigns unique SVG ids when several avatars render together and supports speaking pulse", () => {
    const { container } = render(
      <div>
        <PersonaAvatar persona="neutral" size={32} />
        <PersonaAvatar persona="strict" size={32} speaking />
        <PersonaAvatar persona="encouraging" size={112} />
        <PersonaAvatar persona="neutral" size={40} />
      </div>,
    );

    const clipPaths = Array.from(container.querySelectorAll("clipPath"));
    expect(clipPaths.length).toBe(4);
    const ids = clipPaths.map((node) => node.getAttribute("id"));
    expect(ids.every((id) => Boolean(id))).toBe(true);
    expect(new Set(ids).size).toBe(4);

    const groups = Array.from(container.querySelectorAll("g[clip-path]"));
    expect(groups.length).toBe(4);
    for (let i = 0; i < groups.length; i += 1) {
      expect(groups[i].getAttribute("clip-path")).toBe(`url(#${ids[i]})`);
    }

    const speakingSvgs = container.querySelectorAll("svg.persona-avatar-speaking");
    expect(speakingSvgs.length).toBe(1);
    expect(speakingSvgs[0]).toHaveAttribute("data-persona", "strict");
    expect(speakingSvgs[0]).toHaveAttribute("data-speaking", "true");
  });
});

describe("Persona avatars across Home, Live, and Review pages", () => {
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

  it("shows three 32 px avatars on Home cards and preserves keyboard selection", async () => {
    const user = userEvent.setup();
    const api = createMockApi({ delayMs: 0 });
    const { container } = render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/"]}>
          <HomePage />
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    const cardAvatars = Array.from(container.querySelectorAll(".persona-card svg.persona-avatar"));
    expect(cardAvatars.length).toBe(3);
    expect(cardAvatars.map((el) => el.getAttribute("data-persona"))).toEqual([
      "neutral",
      "strict",
      "encouraging",
    ]);
    for (const svg of cardAvatars) {
      expect(svg).toHaveAttribute("width", "32");
      expect(svg).toHaveAttribute("height", "32");
      expect(svg).toHaveAttribute("aria-hidden", "true");
    }

    const encouragingBtn = screen.getByRole("button", { name: /^Encouraging\b/i });
    encouragingBtn.focus();
    expect(encouragingBtn).toHaveFocus();
    await user.keyboard("{Enter}");

    expect(encouragingBtn).toHaveAttribute("aria-pressed", "true");
    expect(encouragingBtn.closest(".persona-card")).toHaveClass("selected");
    expect(window.localStorage.getItem(PERSONA_STORAGE_KEY)).toBe("encouraging");

    const strictBtn = screen.getByRole("button", { name: /^Strict\b/i });
    strictBtn.focus();
    await user.keyboard(" ");

    expect(strictBtn).toHaveAttribute("aria-pressed", "true");
    expect(strictBtn.closest(".persona-card")).toHaveClass("selected");
    expect(encouragingBtn.closest(".persona-card")).not.toHaveClass("selected");
  });

  it("shows avatars in Live system design header and beside agent thinking, partial, and final lines but not user lines", async () => {
    const { container } = render(
      <MemoryRouter
        initialEntries={[
          {
            pathname: "/live/system-design",
            state: { topic: "Design a CDN", persona: "strict", autoStart: true },
          },
        ]}
      >
        <Routes>
          <Route path="/live/system-design" element={<LiveSystemDesignPage />} />
        </Routes>
      </MemoryRouter>,
    );

    const badge = screen.getByTestId("live-persona");
    const headerAvatar = badge.querySelector("svg.persona-avatar");
    expect(headerAvatar).not.toBeNull();
    expect(headerAvatar).toHaveAttribute("data-persona", "strict");
    expect(headerAvatar).toHaveAttribute("width", "64");
    expect(headerAvatar).toHaveAttribute("aria-hidden", "true");

    await act(async () => {
      await Promise.resolve();
    });
    const ws = FakeSocket.instances[0];
    expect(ws).toBeDefined();

    await act(async () => {
      ws.emitJson({
        type: "session.welcome",
        session_id: "sd-1",
        mode: "system_design",
        persona: "strict",
        state: "active_listening",
        session_ms: 0,
      });
      ws.emitJson({
        type: "transcript.partial",
        turn_id: 1,
        speaker: "user",
        text: "I would use edge caches",
        session_ms: 1000,
      });
    });

    const userPartial = screen.getByTestId("live-partial");
    expect(userPartial.querySelector("svg.persona-avatar")).toBeNull();

    await act(async () => {
      ws.emitJson({
        type: "transcript.final",
        turn_id: 1,
        speaker: "user",
        text: "I would use edge caches.",
        session_start_ms: 1000,
        session_end_ms: 2000,
      });
      ws.emitJson({
        type: "session.state",
        state: "active_thinking",
        session_ms: 2100,
      });
    });

    const thinking = screen.getByTestId("live-thinking");
    const thinkingAvatar = thinking.querySelector("svg.persona-avatar");
    expect(thinkingAvatar).not.toBeNull();
    expect(thinkingAvatar).toHaveAttribute("data-persona", "strict");
    expect(thinkingAvatar).toHaveAttribute("width", "32");

    await act(async () => {
      ws.emitJson({
        type: "session.state",
        state: "active_speaking",
        session_ms: 2400,
      });
      ws.emitJson({
        type: "transcript.partial",
        turn_id: 2,
        speaker: "agent",
        text: "What cache hit ratio are you targeting?",
        session_ms: 2500,
      });
    });

    expect(headerAvatar).toHaveClass("persona-avatar-speaking");
    const agentPartial = screen.getByTestId("live-partial");
    const partialAvatar = agentPartial.querySelector("svg.persona-avatar");
    expect(partialAvatar).not.toBeNull();
    expect(partialAvatar).toHaveAttribute("data-persona", "strict");
    expect(partialAvatar).toHaveClass("persona-avatar-speaking");

    await act(async () => {
      ws.emitJson({
        type: "transcript.final",
        turn_id: 2,
        speaker: "agent",
        text: "What cache hit ratio are you targeting?",
        session_start_ms: 2500,
        session_end_ms: 4000,
      });
      ws.emitJson({
        type: "session.state",
        state: "active_listening",
        session_ms: 4100,
      });
    });

    const turns = Array.from(container.querySelectorAll(".log .turn"));
    expect(turns.length).toBe(2);
    expect(within(turns[0] as HTMLElement).getByText("You")).toBeInTheDocument();
    expect(turns[0].querySelector("svg.persona-avatar")).toBeNull();
    expect(within(turns[1] as HTMLElement).getByText("Agent")).toBeInTheDocument();
    const finalAgentAvatar = turns[1].querySelector("svg.persona-avatar");
    expect(finalAgentAvatar).not.toBeNull();
    expect(finalAgentAvatar).toHaveAttribute("data-persona", "strict");
    expect(finalAgentAvatar).not.toHaveClass("persona-avatar-speaking");
  });

  it("shows avatars in Live Toastmasters header and spoken evaluation lines", async () => {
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

    const setupBadge = screen.getByTestId("live-persona");
    expect(setupBadge.querySelector("svg.persona-avatar")).toHaveAttribute(
      "data-persona",
      "encouraging",
    );

    await act(async () => {
      await Promise.resolve();
    });
    const ws = FakeSocket.instances[0];
    await act(async () => {
      ws.emitJson({
        type: "session.welcome",
        session_id: "tm-1",
        mode: "toastmasters",
        persona: "encouraging",
        state: "active_speaking",
        session_ms: 5000,
      });
      ws.emitJson({
        type: "transcript.partial",
        turn_id: 2,
        speaker: "agent",
        text: "Great opening hook.",
        session_ms: 5200,
      });
    });

    const evalPartial = screen.getByTestId("live-partial");
    const evalRow = evalPartial.closest(".crc-turn");
    expect(evalRow).not.toBeNull();
    const evalAvatar = evalRow?.querySelector("svg.persona-avatar");
    expect(evalAvatar).toHaveAttribute("data-persona", "encouraging");
    expect(evalAvatar).toHaveClass("persona-avatar-speaking");
  });

  it("shows avatars on Review pages when session has a persona and omits them with no gap when absent", async () => {
    const base = createMockApi({ delayMs: 0 });
    const api: VoiceAgentApi = {
      ...base,
      async getSession(id) {
        if (id === "sd-with") {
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
            turnCount: 2,
            statusPill: ["ok", "Ended"],
            turns: [
              { at: 10, who: "You", text: "I will use partitions." },
              { at: 20, who: "Agent", kind: "agent", text: "How many partitions?" },
            ],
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
            stat: "2 turns",
            snip: "",
            isMock: false,
          },
          dateLabel: "10 Dec",
          presetLabel: "2 turns",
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
          turns: [
            { at: 5, who: "You", segs: [["t", "Hello everyone."]] },
            { at: 60, who: "Agent", kind: "agent", segs: [["t", "Nice pace."]] },
          ],
          writtenEval: { commend1: "", recommendations: [], commend2: "" },
          isMock: false,
        };
      },
    };

    const withRes = render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/review/system-design/sd-with?tab=transcript"]}>
          <Routes>
            <Route path="/review/system-design/:id" element={<ReviewSystemDesignPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    const badge = await screen.findByTestId("review-persona");
    const badgeAvatar = badge.querySelector("svg.persona-avatar");
    expect(badgeAvatar).toHaveAttribute("data-persona", "strict");
    expect(badgeAvatar).toHaveAttribute("width", "24");
    expect(badgeAvatar).toHaveAttribute("aria-hidden", "true");

    const turnsWith = Array.from(withRes.container.querySelectorAll(".turn"));
    expect(turnsWith.length).toBe(2);
    expect(turnsWith[0].querySelector("svg.persona-avatar")).toBeNull();
    expect(turnsWith[0]).not.toHaveClass("has-avatar");
    expect(turnsWith[1].querySelector("svg.persona-avatar")).toHaveAttribute(
      "data-persona",
      "strict",
    );
    expect(turnsWith[1]).toHaveClass("has-avatar");
    withRes.unmount();

    const withoutRes = render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/review/toastmasters/tm-without"]}>
          <Routes>
            <Route path="/review/toastmasters/:id" element={<ReviewToastmastersPage />} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    expect(await screen.findByText("Legacy speech")).toBeInTheDocument();
    expect(screen.queryByTestId("review-persona")).not.toBeInTheDocument();
    expect(withoutRes.container.querySelectorAll("svg.persona-avatar").length).toBe(0);
    expect(withoutRes.container.querySelectorAll(".turn.has-avatar").length).toBe(0);
  });
});
