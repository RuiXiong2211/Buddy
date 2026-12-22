import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiContext, HttpApi, type SessionAudio } from "../src/api";
import { AppRoutes } from "../src/App";
import {
  PLAYBACK_RATES,
  SessionAudioPlayer,
  activeTurnIndex,
  isNearViewport,
  pickAudioSource,
} from "../src/components/SessionAudioPlayer";
import { AUDIO_POLL_MS } from "../src/hooks/useTranscriptAudio";

const SD_ID = "20261210T100000Z-sd0001";
const TM_ID = "20261210T110000Z-tm0001";

function makeAudio(overrides: Partial<SessionAudio> = {}): SessionAudio {
  return {
    recorded: true,
    durationSeconds: 100,
    compression: "done",
    formats: ["opus"],
    urls: { opus: "/api/sessions/x/audio?format=opus" },
    ...overrides,
  };
}

let canPlayOpus = true;
let playSpy: ReturnType<typeof vi.spyOn>;
let pauseSpy: ReturnType<typeof vi.spyOn>;

beforeEach(() => {
  canPlayOpus = true;
  playSpy = vi.spyOn(HTMLMediaElement.prototype, "play").mockImplementation(function (
    this: HTMLMediaElement,
  ) {
    Object.defineProperty(this, "paused", { value: false, configurable: true });
    this.dispatchEvent(new Event("play"));
    return Promise.resolve();
  });
  pauseSpy = vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(function (
    this: HTMLMediaElement,
  ) {
    Object.defineProperty(this, "paused", { value: true, configurable: true });
    this.dispatchEvent(new Event("pause"));
  });
  vi.spyOn(HTMLMediaElement.prototype, "canPlayType").mockImplementation((type: string) =>
    type.includes("opus") && !canPlayOpus ? "" : "maybe",
  );
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.useRealTimers();
});

function mediaElement(): HTMLAudioElement {
  const el = document.querySelector("audio");
  if (!el) throw new Error("no audio element");
  return el;
}

describe("audio source selection", () => {
  it("prefers opus when the browser can play it", () => {
    const audio = makeAudio({
      formats: ["opus", "wav"],
      urls: { opus: "/o", wav: "/w" },
    });
    expect(pickAudioSource(audio, () => true)).toEqual({ url: "/o", format: "opus" });
  });

  it("falls back to the wav mix when opus is unsupported and a wav mix exists", () => {
    const audio = makeAudio({
      formats: ["opus", "wav"],
      urls: { opus: "/o", wav: "/w" },
    });
    expect(pickAudioSource(audio, () => false)).toEqual({ url: "/w", format: "wav" });
  });

  it("uses wav alone while compression is still running and opus alone when only opus exists", () => {
    expect(
      pickAudioSource(makeAudio({ formats: ["wav"], urls: { wav: "/w" } }), () => true)?.format,
    ).toBe("wav");
    expect(pickAudioSource(makeAudio(), () => false)?.format).toBe("opus");
    expect(pickAudioSource(makeAudio({ formats: [], urls: {} }), () => true)).toBeNull();
  });

  it("renders the wav mix url in the audio element when opus is not playable", () => {
    canPlayOpus = false;
    render(
      <SessionAudioPlayer
        audio={makeAudio({ formats: ["opus", "wav"], urls: { opus: "/o", wav: "/w" } })}
      />,
    );
    expect(mediaElement()).toHaveAttribute("src", "/w");
    expect(mediaElement()).toHaveAttribute("data-format", "wav");
  });
});

describe("transcript audio helpers", () => {
  it("finds the turn that covers a position", () => {
    const turns = [
      { audioStart: 0, audioEnd: 5 },
      { audioStart: 6, audioEnd: 10 },
      {},
    ];
    expect(activeTurnIndex(turns, 0)).toBe(0);
    expect(activeTurnIndex(turns, 4.99)).toBe(0);
    expect(activeTurnIndex(turns, 5.5)).toBe(-1);
    expect(activeTurnIndex(turns, 6)).toBe(1);
    expect(activeTurnIndex(turns, 10)).toBe(-1);
  });

  it("treats rows within half a viewport as near", () => {
    expect(isNearViewport({ top: 100, bottom: 160 }, 800)).toBe(true);
    expect(isNearViewport({ top: 1100, bottom: 1160 }, 800)).toBe(true);
    expect(isNearViewport({ top: 1300, bottom: 1360 }, 800)).toBe(false);
    expect(isNearViewport({ top: -900, bottom: -840 }, 800)).toBe(false);
  });
});

describe("SessionAudioPlayer controls", () => {
  it("shows an honest message when nothing was recorded", () => {
    render(<SessionAudioPlayer audio={makeAudio({ recorded: false, formats: [], urls: {} })} />);
    expect(screen.getByText("No audio was recorded for this session.")).toBeInTheDocument();
    expect(document.querySelector("audio")).toBeNull();
  });

  it("toggles play and pause from the button", async () => {
    const user = userEvent.setup();
    render(<SessionAudioPlayer audio={makeAudio()} />);
    await user.click(screen.getByRole("button", { name: "Play" }));
    expect(playSpy).toHaveBeenCalledTimes(1);
    expect(await screen.findByRole("button", { name: "Pause" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Pause" }));
    expect(pauseSpy).toHaveBeenCalledTimes(1);
    expect(await screen.findByRole("button", { name: "Play" })).toBeInTheDocument();
  });

  it("seeks from the bar by click and by arrow keys and shows elapsed and total", () => {
    render(<SessionAudioPlayer audio={makeAudio({ durationSeconds: 100 })} />);
    const slider = screen.getByRole("slider", { name: "Seek" });
    vi.spyOn(slider, "getBoundingClientRect").mockReturnValue({
      left: 0,
      width: 200,
      right: 200,
      top: 0,
      bottom: 28,
      height: 28,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    });
    fireEvent.click(slider, { clientX: 50 });
    expect(mediaElement().currentTime).toBe(25);
    expect(screen.getByText("00:25")).toBeInTheDocument();
    expect(screen.getByText("01:40")).toBeInTheDocument();
    fireEvent.keyDown(slider, { key: "ArrowRight" });
    expect(mediaElement().currentTime).toBe(30);
    fireEvent.keyDown(slider, { key: "ArrowLeft" });
    fireEvent.keyDown(slider, { key: "ArrowLeft" });
    expect(mediaElement().currentTime).toBe(20);
    fireEvent.keyDown(slider, { key: "End" });
    expect(mediaElement().currentTime).toBe(100);
  });

  it("offers the four playback speeds and applies them", async () => {
    const user = userEvent.setup();
    render(<SessionAudioPlayer audio={makeAudio()} />);
    const select = screen.getByRole("combobox", { name: "Playback speed" });
    expect(select).toHaveTextContent("1x");
    await user.click(select);
    const list = screen.getByRole("listbox", { name: "Playback speed" });
    expect(within(list).getAllByRole("option").map((o) => Number.parseFloat(o.textContent ?? "")))
      .toEqual([0.75, 1, 1.25, 1.5]);
    expect(PLAYBACK_RATES).toEqual([0.75, 1, 1.25, 1.5]);
    await user.click(within(list).getByRole("option", { name: "1.5x" }));
    expect(mediaElement().playbackRate).toBe(1.5);
    expect(select).toHaveTextContent("1.5x");
    expect(screen.queryByRole("listbox")).toBeNull();
  });

  it("toggles on space unless focus is in an input", async () => {
    const user = userEvent.setup();
    render(
      <>
        <input aria-label="Search" />
        <SessionAudioPlayer audio={makeAudio()} />
      </>,
    );
    await user.click(document.body);
    await user.keyboard(" ");
    expect(playSpy).toHaveBeenCalledTimes(1);
    await user.click(screen.getByLabelText("Search"));
    await user.keyboard(" ");
    expect(playSpy).toHaveBeenCalledTimes(1);
    expect(screen.getByLabelText("Search")).toHaveValue(" ");
  });

  it("notes compression while it plays from the wav mix and has the phone-width layout rule", () => {
    render(
      <SessionAudioPlayer
        audio={makeAudio({
          compression: "running",
          formats: ["wav"],
          urls: { wav: "/w" },
        })}
      />,
    );
    expect(screen.getByText(/Compressing audio/)).toBeInTheDocument();
    expect(screen.getByRole("group", { name: "Session audio" })).toHaveClass("session-audio");
    const css = readFileSync(resolve(__dirname, "../src/styles/app.css"), "utf8");
    const phone = css.slice(css.lastIndexOf("@media (max-width: 640px) {\n  .session-audio"));
    expect(phone).toMatch(/\.session-audio \{\s+flex-wrap: wrap;/);
    expect(phone).toMatch(/\.session-audio \.seek \{\s+order: 5;\s+flex: 1 1 100%;/);
  });

  it("reports an unplayable file instead of failing silently", () => {
    render(<SessionAudioPlayer audio={makeAudio()} />);
    fireEvent.error(mediaElement());
    expect(screen.getByRole("alert")).toHaveTextContent("could not play");
  });
});

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function serverAudio(overrides: Record<string, unknown> = {}) {
  return {
    recorded: true,
    duration_ms: 60000,
    bytes: 1,
    compression: { status: "done" },
    formats: ["opus"],
    ...overrides,
  };
}

function serverSession(mode: "system_design" | "toastmasters", id: string, audio: unknown) {
  return {
    schema_version: 1,
    id,
    mode,
    title: "Audio review",
    topic: "Audio review",
    started_at: "2026-12-10T10:00:00.000000Z",
    ended_at: "2026-12-10T10:15:00.000000Z",
    active_duration_ms: 60000,
    status: "ended",
    turns: 4,
    transcript: [
      {
        speaker: "agent",
        text: "Opening question first",
        status: "final",
        turn_id: 1,
        played_ms: 4000,
        at_ms: 5000,
        audio_start_ms: 1000,
        audio_end_ms: 5000,
      },
      {
        speaker: "user",
        text: "My answer is a cache",
        status: "final",
        turn_id: 1,
        played_ms: null,
        at_ms: 13000,
        audio_start_ms: 7000,
        audio_end_ms: 12500,
      },
      {
        speaker: "agent",
        text: "FAR follow up interrupted",
        status: "interrupted",
        turn_id: 2,
        played_ms: 3000,
        at_ms: 20000,
        audio_start_ms: 14000,
        audio_end_ms: 17000,
      },
      {
        speaker: "user",
        text: "An older line without audio",
        status: "final",
        turn_id: 2,
        played_ms: null,
        at_ms: 30000,
      },
    ],
    notes: "",
    diagram: null,
    has_diagram_png: false,
    diagram_analysis: { status: "none" },
    audio,
  };
}

function renderReview(path: string, detail: unknown, extra?: (url: string) => Response | null) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    const custom = extra?.(url);
    if (custom) return custom;
    return jsonResponse(detail);
  });
  const api = new HttpApi("", fetchMock as unknown as typeof fetch);
  render(
    <ApiContext.Provider value={api}>
      <MemoryRouter initialEntries={[path]}>
        <AppRoutes />
      </MemoryRouter>
    </ApiContext.Provider>,
  );
  return fetchMock;
}

describe.each([
  ["system_design", SD_ID, `/review/system-design/${SD_ID}?tab=transcript`],
  ["toastmasters", TM_ID, `/review/toastmasters/${TM_ID}?tab=transcript`],
] as const)("%s review page with recorded audio", (mode, id, path) => {
  it("clicking a transcript label seeks to that turn and plays", async () => {
    renderReview(path, serverSession(mode, id, serverAudio()));
    const user = userEvent.setup();
    const playUser = await screen.findByRole("button", { name: "Play You turn from 00:07" });
    await user.click(playUser);
    expect(mediaElement().currentTime).toBe(7);
    expect(playSpy).toHaveBeenCalled();
    await user.click(screen.getByRole("button", { name: "Play from 00:01" }));
    expect(mediaElement().currentTime).toBe(1);
    expect(mediaElement()).toHaveAttribute(
      "src",
      `/api/sessions/${id}/audio?format=opus`,
    );
  });

  it("highlights the playing turn, marks where an interrupted agent stopped", async () => {
    renderReview(path, serverSession(mode, id, serverAudio()));
    await screen.findByRole("group", { name: "Session audio" });
    const rows = () => Array.from(document.querySelectorAll(".turn"));
    expect(rows().filter((row) => row.classList.contains("now"))).toHaveLength(0);
    const el = mediaElement();
    el.currentTime = 8;
    fireEvent.timeUpdate(el);
    await waitFor(() => expect(rows()[1]).toHaveClass("now"));
    expect(rows().filter((row) => row.classList.contains("now"))).toHaveLength(1);
    el.currentTime = 15;
    fireEvent.timeUpdate(el);
    await waitFor(() => expect(rows()[2]).toHaveClass("now"));
    expect(rows()[1]).not.toHaveClass("now");
    el.currentTime = 20;
    fireEvent.timeUpdate(el);
    await waitFor(() => expect(rows().some((row) => row.classList.contains("now"))).toBe(false));
    const markers = document.querySelectorAll(".seek .mk.cut");
    expect(markers).toHaveLength(1);
    expect(Number.parseFloat((markers[0] as HTMLElement).style.left)).toBeCloseTo((17 / 60) * 100, 2);
    expect(screen.getByText("Interrupted at 3.0 s")).toBeInTheDocument();
  });

  it("auto-scrolls the playing turn only when it is near the viewport", async () => {
    const scroll = vi.fn();
    HTMLElement.prototype.scrollIntoView = scroll;
    const rect = (top: number) => ({
      top,
      bottom: top + 60,
      left: 0,
      right: 100,
      width: 100,
      height: 60,
      x: 0,
      y: top,
      toJSON: () => ({}),
    });
    vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (
      this: HTMLElement,
    ) {
      return rect(this.textContent?.includes("FAR") ? 5000 : 100);
    });
    renderReview(path, serverSession(mode, id, serverAudio()));
    await screen.findByRole("group", { name: "Session audio" });
    const el = mediaElement();
    el.currentTime = 8;
    fireEvent.timeUpdate(el);
    await waitFor(() => expect(scroll).toHaveBeenCalledTimes(1));
    el.currentTime = 15;
    fireEvent.timeUpdate(el);
    await waitFor(() =>
      expect(document.querySelectorAll(".turn")[2]).toHaveClass("now"),
    );
    expect(scroll).toHaveBeenCalledTimes(1);
  });

  it("turns without audio spans stay plain text", async () => {
    renderReview(path, serverSession(mode, id, serverAudio()));
    await screen.findByRole("group", { name: "Session audio" });
    const plain = screen.getByText("An older line without audio").closest(".turn") as HTMLElement;
    expect(within(plain).queryAllByRole("button")).toHaveLength(0);
  });

  it("says plainly when no audio was recorded and shows no transcript buttons", async () => {
    renderReview(
      path,
      serverSession(mode, id, serverAudio({ recorded: false, formats: [], duration_ms: 0 })),
    );
    expect(await screen.findByText("No audio was recorded for this session.")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /^Play .* turn from/ })).toBeNull();
  });

  it("plays the wav mix while compressing, then switches to opus when it finishes", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    let done = false;
    const running = serverAudio({ compression: { status: "running" }, formats: ["wav"] });
    const finished = serverAudio({ formats: ["opus"] });
    renderReview(path, serverSession(mode, id, running), (url) =>
      url.endsWith(`/api/sessions/${id}`) && done
        ? jsonResponse(serverSession(mode, id, finished))
        : null,
    );
    await screen.findByText(/Compressing audio/);
    expect(mediaElement()).toHaveAttribute("src", `/api/sessions/${id}/audio?format=wav`);
    done = true;
    await act(async () => {
      await vi.advanceTimersByTimeAsync(AUDIO_POLL_MS + 50);
    });
    await waitFor(() => expect(screen.queryByText(/Compressing audio/)).toBeNull());
    expect(mediaElement()).toHaveAttribute("src", `/api/sessions/${id}/audio?format=opus`);
  });
});
