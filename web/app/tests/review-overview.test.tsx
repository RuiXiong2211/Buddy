import { render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import {
  ApiContext,
  createMockApi,
  type Scorecard,
  type ScorecardAxisItem,
  type SessionListItem,
  type SystemDesignDetail,
  type VoiceAgentApi,
} from "../src/api";
import { axisDelta } from "../src/components/ReviewOverview";
import { changeText } from "../src/utils/progress";
import { ReviewSystemDesignPage } from "../src/pages/ReviewSystemDesignPage";

const axis = (id: ScorecardAxisItem["id"], score: number | null): ScorecardAxisItem => ({
  id,
  covered: score !== null,
  score,
  summary: "",
  evidence: [],
  gap: "",
});

function card(scores: Array<number | null>): Scorecard {
  const ids = ["requirements", "capacity", "api_data", "scaling", "tradeoffs", "communication"] as const;
  return {
    status: "done",
    overall_score: 3.5,
    overall: { bar: "meets", summary: "ok" },
    axes: ids.map((id, i) => axis(id, scores[i])),
    drills: [
      { axis: "capacity", title: "Drill A", task: "Do A", minutes: 8, success: "A done" },
      { axis: "scaling", title: "Drill B", task: "Do B", minutes: 10, success: "B done" },
      { axis: "tradeoffs", title: "Drill C", task: "Do C", minutes: 12, success: "C done" },
    ],
  };
}

function detail(id: string, startedAt: string, scorecard: Scorecard): SystemDesignDetail {
  return {
    mode: "system_design",
    session: {
      id,
      mode: "system_design",
      title: "Design a rate limiter",
      when: "Today",
      dur: "10:00",
      durationSeconds: 600,
      status: "ended",
      pill: ["ok", "Ended"],
      stat: "",
      snip: "",
      startedAt,
    },
    dateLabel: "Today",
    statusPill: ["ok", "Ended"],
    turnCount: 0,
    turns: [],
    scorecard,
  } as unknown as SystemDesignDetail;
}

function item(d: SystemDesignDetail): SessionListItem {
  return d.session;
}

function renderPage(current: SystemDesignDetail, others: SystemDesignDetail[], path = "") {
  const all = [current, ...others];
  const api: VoiceAgentApi = {
    ...createMockApi(),
    getSession: vi.fn(async (id: string) => all.find((d) => d.session.id === id) ?? null),
    listSessions: vi.fn(async () => all.map(item)),
  };
  render(
    <ApiContext.Provider value={api}>
      <MemoryRouter initialEntries={[`/review/system-design/${current.session.id}${path}`]}>
        <Routes>
          <Route path="/review/system-design/:id" element={<ReviewSystemDesignPage />} />
        </Routes>
      </MemoryRouter>
    </ApiContext.Provider>,
  );
}

describe("axisDelta", () => {
  const prev = [axis("requirements", 3), axis("capacity", null), axis("scaling", 2)];

  it("computes the change for covered axes on both sides", () => {
    expect(axisDelta(axis("requirements", 4), prev)).toBe(1);
    expect(axisDelta(axis("scaling", 1), prev)).toBe(-1);
    expect(axisDelta(axis("requirements", 3), prev)).toBe(0);
  });

  it("has no delta when either side is uncovered", () => {
    expect(axisDelta(axis("capacity", 4), prev)).toBeNull();
    expect(axisDelta(axis("requirements", null), prev)).toBeNull();
  });

  it("has no delta without a previous scored session", () => {
    expect(axisDelta(axis("requirements", 4), null)).toBeNull();
  });

  it("formats with symbols, not colour", () => {
    expect(changeText(1)).toBe("▲ 1 vs last");
    expect(changeText(-2)).toBe("▼ 2 vs last");
    expect(changeText(0)).toBe("± 0 vs last");
    expect(changeText(3.6 - 3.2)).toBe("▲ 0.4 vs last");
  });
});

describe("Review Overview tab", () => {
  it("is the default tab and shows deltas against the previous scored session", async () => {
    const previous = detail("prev", "2026-12-10T10:00:00Z", card([3, 4, 2, 4, 3, 4]));
    const current = detail("cur", "2026-12-11T10:00:00Z", card([4, null, 2, 3, 3, 4]));
    renderPage(current, [previous]);

    expect(await screen.findByRole("tab", { name: "Overview" })).toHaveAttribute(
      "aria-selected",
      "true",
    );
    expect(screen.getAllByRole("tab")[0]).toHaveTextContent("Overview");
    expect(await screen.findByTestId("ov-delta-requirements")).toHaveTextContent("▲ 1");
    expect(screen.getByTestId("ov-delta-scaling")).toHaveTextContent("▼ 1");
    expect(screen.getByTestId("ov-delta-api_data")).toHaveTextContent("± 0");
    expect(screen.queryByTestId("ov-delta-capacity")).toBeNull();
    expect(screen.getByTestId("ov-axis-capacity")).toHaveTextContent("not covered");
    expect(screen.getByTestId("ov-overall-score")).toHaveTextContent("3.5 / 5");
    expect(screen.getByText("Drill A")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Practise, 8 min: Drill A" })).toHaveAttribute(
      "href",
      "/live/system-design",
    );
  });

  it("opens the weakest skill and compares the overall score", async () => {
    const previous = detail("prev", "2026-12-10T10:00:00Z", {
      ...card([3, 4, 2, 4, 3, 4]),
      overall_score: 3.1,
    });
    const current = detail("cur", "2026-12-11T10:00:00Z", card([4, null, 2, 3, 3, 4]));
    renderPage(current, [previous]);
    expect(await screen.findByTestId("ov-overall-delta")).toHaveTextContent("▲ 0.4 vs last");
    expect(screen.getByTestId("ov-axis-api_data")).toHaveAttribute("open");
    expect(screen.getByTestId("ov-axis-requirements")).not.toHaveAttribute("open");
  });

  it("does not compare an interview with a practice drill", async () => {
    const drill = detail("drill", "2026-12-10T12:00:00Z", card([1, 1, 1, 1, 1, 1]));
    drill.session.title = "Drill: Sizing";
    const previous = detail("prev", "2026-12-10T10:00:00Z", card([3, 4, 2, 4, 3, 4]));
    const current = detail("cur", "2026-12-11T10:00:00Z", card([4, 4, 2, 3, 3, 4]));
    renderPage(current, [drill, previous]);
    expect(await screen.findByTestId("ov-delta-requirements")).toHaveTextContent("▲ 1");
  });

  it("sends old Scorecard links to Overview", async () => {
    renderPage(detail("cur", "2026-12-11T10:00:00Z", card([4, 3, 2, 3, 3, 4])), [], "?tab=scorecard");
    expect(await screen.findByRole("tab", { name: "Overview" })).toHaveAttribute(
      "aria-selected",
      "true",
    );
    expect(screen.queryByRole("tab", { name: "Scorecard" })).not.toBeInTheDocument();
  });

  it("shows no deltas for the first scored session", async () => {
    const current = detail("cur", "2026-12-11T10:00:00Z", card([4, 3, 2, 3, 3, 4]));
    const later = detail("later", "2026-12-12T10:00:00Z", card([1, 1, 1, 1, 1, 1]));
    renderPage(current, [later]);
    expect(await screen.findByTestId("ov-first-scored")).toHaveTextContent("First scored session");
    await waitFor(() => expect(screen.queryByTestId(/^ov-delta-/)).toBeNull());
  });

  it("does not claim a first session when earlier sessions were not scored", async () => {
    const skipped = detail("skip", "2026-12-10T10:00:00Z", {
      status: "skipped",
      reason: "Too little was said to score this session",
    });
    const current = detail("cur", "2026-12-11T10:00:00Z", card([4, 3, 2, 3, 3, 4]));
    renderPage(current, [skipped]);
    expect(await screen.findByTestId("ov-first-scored")).toHaveTextContent(
      "No recent scored session to compare",
    );
    expect(screen.queryByTestId(/^ov-delta-/)).toBeNull();
  });

  it("shows the scoring status instead of empty panels while pending", async () => {
    const current = detail("cur", "2026-12-11T10:00:00Z", { status: "running" });
    renderPage(current, []);
    expect(await screen.findByText("Scoring in progress, about a minute")).toBeInTheDocument();
    expect(screen.queryByTestId("review-overview")).toBeNull();
  });

  it("opens the transcript tab when ?tab=transcript", async () => {
    const current = detail("cur", "2026-12-11T10:00:00Z", card([4, 3, 2, 3, 3, 4]));
    renderPage(current, [], "?tab=transcript");
    expect(await screen.findByRole("tab", { name: "Transcript" })).toHaveAttribute(
      "aria-selected",
      "true",
    );
  });
});
