import { render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiContext, HttpApi, createMockApi, type SessionListItem } from "../src/api";
import { AppRoutes } from "../src/App";
import { loadHomePrefs, saveHomePrefs, savedAudioSetup } from "../src/utils/home-prefs";
import { overallChanges, scoredInterviews } from "../src/utils/progress";

function session(day: number, overall: number | null, title = `Design ${day}`): SessionListItem {
  return {
    id: `s-${day}`,
    mode: "system_design",
    title,
    when: `${day} Dec, 09:00`,
    startedAt: `2026-12-${String(day).padStart(2, "0")}T09:00:00Z`,
    dur: "20:00",
    durationSeconds: 1200,
    status: "ended",
    pill: ["ok", "Ended"],
    stat: "10 turns",
    snip: "",
    ...(overall === null
      ? {}
      : { scores: { overall, axes: { requirements: 4, capacity: null } } }),
  };
}

const HISTORY = [
  session(14, 3.6),
  session(12, null),
  session(10, 3.2),
  session(13, 1, "Drill: Estimate storage"),
];

function renderAt(path: string, sessions: SessionListItem[]) {
  const api = createMockApi({ delayMs: 0, sessions: [] });
  render(
    <ApiContext.Provider
      value={{
        ...api,
        listSessions: async (mode) => sessions.filter((item) => !mode || item.mode === mode),
        getSession: async () => null,
      }}
    >
      <MemoryRouter initialEntries={[path]}>
        <AppRoutes />
      </MemoryRouter>
    </ApiContext.Provider>,
  );
}

describe("score history", () => {
  let errorSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    errorSpy = vi.spyOn(console, "error").mockImplementation(() => undefined);
  });

  afterEach(() => {
    expect(errorSpy).not.toHaveBeenCalled();
    errorSpy.mockRestore();
  });

  it("orders scored interviews oldest first and leaves out drills", () => {
    const interviews = scoredInterviews(HISTORY);
    expect(interviews.map((item) => item.id)).toEqual(["s-10", "s-14"]);
    const changes = overallChanges(interviews);
    expect(changes.get("s-10")).toBeNull();
    expect(changes.get("s-14")).toBeCloseTo(0.4);
    expect(changes.has("s-12")).toBe(false);
  });

  it("shows scores, changes and the skills panel in the list", async () => {
    renderAt("/review/system-design", HISTORY);
    const latest = (await screen.findByText("Design 14")).closest(".sess-item") as HTMLElement;
    expect(within(latest).getByText("3.6")).toBeInTheDocument();
    expect(within(latest).getByText("▲ 0.4 vs last")).toBeInTheDocument();
    const first = screen.getByText("Design 10").closest(".sess-item") as HTMLElement;
    expect(within(first).getByText("First scored")).toBeInTheDocument();
    const panel = screen.getByRole("region", { name: "Skills, last 2 interviews" });
    expect(
      within(panel).getAllByRole("img", {
        name: "Oldest to newest: not covered, not covered",
      }).length,
    ).toBeGreaterThan(0);
    expect(
      within(panel).getByRole("img", { name: "Oldest to newest: 4, 4" }),
    ).toBeInTheDocument();
  });

  it("shows the overall trend on Home once two interviews are scored", async () => {
    renderAt("/", HISTORY);
    const card = await screen.findByRole("region", { name: "Last 2 interviews" });
    expect(card).toHaveTextContent("3.2");
    expect(card).toHaveTextContent("▲ 0.4 vs last");
  });

  it("leaves the trend out with a single score", async () => {
    renderAt("/review/system-design", [session(14, 3.6)]);
    await screen.findByText("Design 14");
    expect(screen.queryByRole("region", { name: /^Skills, last/ })).toBeNull();
  });
});

describe("server list mapping", () => {
  it("maps scores and speech pace", async () => {
    const row = {
      id: "20261214T090000Z-abc123",
      mode: "toastmasters",
      title: "A walk",
      started_at: "2026-12-14T09:00:00Z",
      ended_at: null,
      active_duration_ms: 60000,
      status: "ended",
      turns: 2,
      scores: { overall: 3.6, axes: { requirements: 4 } },
      words_per_minute: 131.5,
    };
    const api = new HttpApi("", (async () => Response.json([row])) as typeof fetch);
    const [item] = await api.listSessions();
    expect(item.scores).toEqual(row.scores);
    expect(item.stat).toBe("2 turns · 132 words per minute");
  });
});

describe("remembered setup", () => {
  it("round-trips the setup and feeds the audio choice to other start links", () => {
    saveHomePrefs({
      mode: "toastmasters",
      preset: "tm_topics",
      headphones: true,
      timingChimes: true,
      deviceId: "usb-mic",
    });
    expect(loadHomePrefs()).toEqual({
      mode: "toastmasters",
      preset: "tm_topics",
      headphones: true,
      timingChimes: true,
      deviceId: "usb-mic",
    });
    expect(savedAudioSetup()).toEqual({ headphones: true, deviceId: "usb-mic" });
  });

  it("falls back to defaults on unreadable or odd values", () => {
    const defaults = {
      mode: "system_design",
      preset: "tm_standard",
      headphones: false,
      timingChimes: false,
    };
    localStorage.setItem("va.home.prefs", "{oops");
    expect(loadHomePrefs()).toEqual(defaults);
    localStorage.setItem("va.home.prefs", '{"mode":"x","preset":3,"headphones":"yes","deviceId":9}');
    expect(loadHomePrefs()).toEqual(defaults);
  });
});
