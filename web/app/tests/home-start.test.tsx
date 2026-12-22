import { act, cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiContext,
  type CheckTopicResponse,
  createMockApi,
  type SessionListItem,
  type SystemDesignDetail,
  type VoiceAgentApi,
} from "../src/api";
import { TopBar } from "../src/components/TopBar";
import { HomePage } from "../src/pages/HomePage";

afterEach(() => {
  cleanup();
});

function renderHome(api: VoiceAgentApi) {
  return render(
    <ApiContext.Provider value={api}>
      <MemoryRouter initialEntries={["/"]}>
        <TopBar />
        <HomePage />
      </MemoryRouter>
    </ApiContext.Provider>,
  );
}

function item(overrides: Partial<SessionListItem>): SessionListItem {
  return {
    id: "s-1",
    mode: "system_design",
    title: "Design a link shortener",
    when: "12 Dec",
    dur: "05:31",
    durationSeconds: 331,
    status: "ended",
    pill: ["ok", "Ended"],
    stat: "",
    snip: "",
    startedAt: "2026-12-12T09:00:00Z",
    ...overrides,
  };
}

describe("Home start flow", () => {
  it("starts with one click made while the topic check is still running", async () => {
    const user = userEvent.setup();
    let resolveCheck!: (value: CheckTopicResponse) => void;
    const api = createMockApi({ delayMs: 0, sessions: [] });
    api.checkTopic = vi.fn(
      () =>
        new Promise<CheckTopicResponse>((resolve) => {
          resolveCheck = resolve;
        }),
    );
    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/"]}>
          <Routes>
            <Route path="/" element={<HomePage />} />
            <Route path="/live/system-design" element={<p>live page</p>} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>,
    );
    await waitFor(() =>
      expect(screen.getByTestId("readiness-badge")).toHaveTextContent(/^Ready/),
    );
    await user.type(screen.getByPlaceholderText(/Type a topic/i), "Design a tide gauge network");
    await user.click(screen.getByRole("button", { name: "Start session" }));
    expect(await screen.findByText("Checking the topic…")).toBeInTheDocument();
    expect(screen.queryByText("live page")).toBeNull();
    await waitFor(() => expect(api.checkTopic).toHaveBeenCalled());
    expect(screen.queryByText("live page")).toBeNull();
    await act(async () => {
      resolveCheck({ ok: true });
    });
    expect(await screen.findByText("live page")).toBeInTheDocument();
  });

  it("nav shows only Start and Review", () => {
    renderHome(createMockApi({ delayMs: 0, sessions: [] }));
    const nav = screen.getByRole("navigation", { name: "Screens" });
    expect(Array.from(nav.querySelectorAll("a")).map((a) => a.textContent)).toEqual([
      "Start",
      "Review",
    ]);
  });

  it("focuses the topic and explains when Start is clicked with no topic", async () => {
    const user = userEvent.setup();
    renderHome(createMockApi({ delayMs: 0, sessions: [] }));
    const start = screen.getByRole("button", { name: "Start session" });
    expect(start).toBeEnabled();
    await user.click(start);
    expect(screen.getByLabelText("Topic")).toHaveFocus();
    expect(screen.getByText("Pick or type a topic")).toBeInTheDocument();
  });

  it("opens readiness details automatically when models are not ready", async () => {
    const api = createMockApi({
      delayMs: 0,
      sessions: [],
      health: { modelsReady: false, modelsState: "unloaded", modelsLoaded: "Unloaded" },
    });
    renderHome(api);
    const pill = await screen.findByTestId("readiness-badge");
    await waitFor(() => expect(pill).toHaveAttribute("aria-expanded", "true"));
    expect(document.getElementById("readiness-details")).not.toBeNull();
  });

  it("keeps readiness folded when ready and expands on click", async () => {
    const user = userEvent.setup();
    renderHome(createMockApi({ delayMs: 0, sessions: [] }));
    const pill = await screen.findByTestId("readiness-badge");
    expect(pill).toHaveAttribute("aria-expanded", "false");
    expect(pill).toHaveTextContent("Ready");
    await user.click(pill);
    expect(pill).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByLabelText("Microphone")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Check mic" })).toBeInTheDocument();
  });

  it("shows persona chips with avatars for system design only", async () => {
    const user = userEvent.setup();
    const api = {
      ...createMockApi({ delayMs: 0, sessions: [] }),
      previewPersona: vi.fn(async () => new Blob(["wav"])),
    };
    const { container } = renderHome(api);
    expect(container.querySelectorAll(".home-persona-chip svg.persona-avatar")).toHaveLength(3);
    expect(screen.getByRole("button", { name: "Hear Strict voice" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Toastmasters speech" }));
    expect(container.querySelectorAll(".home-persona-chip")).toHaveLength(0);
    expect(screen.getByRole("group", { name: "Speech length" })).toBeInTheDocument();
  });

  it("shows the resume card and next drill, and hides them when there is nothing", async () => {
    const detail = {
      mode: "system_design",
      scorecard: {
        status: "done",
        drills: [
          {
            axis: "capacity",
            title: "Estimate driver-location QPS",
            task: "Work out writes per second.",
            minutes: 10,
            success: "ok",
          },
        ],
      },
    } as unknown as SystemDesignDetail;
    const base = createMockApi({ delayMs: 0, sessions: [] });
    const api: VoiceAgentApi = {
      ...base,
      listSessions: async () => [
        item({ id: "s-old", startedAt: "2026-12-10T09:00:00Z" }),
        item({
          id: "s-paused",
          title: "Design a job scheduler",
          status: "paused",
          resumable: true,
          pill: ["warn", "Paused"],
          startedAt: "2026-12-13T09:00:00Z",
        }),
      ],
      getSession: vi.fn(async () => detail),
    };
    renderHome(api);
    expect(await screen.findByText("Pick up where you left off")).toBeInTheDocument();
    expect(screen.getByText("Design a job scheduler")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Resume" })).toBeInTheDocument();
    expect(await screen.findByText("Estimate driver-location QPS")).toBeInTheDocument();
    expect(screen.getByText("Work out writes per second.")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /^Practise, 10 min/ })).toHaveAttribute(
      "href",
      "/live/system-design",
    );
    expect(api.getSession).toHaveBeenCalledTimes(1);
    expect(api.getSession).toHaveBeenCalledWith("s-old");
    cleanup();

    renderHome({ ...base, listSessions: async () => [] });
    await screen.findByLabelText("Topic");
    expect(screen.queryByText("Pick up where you left off")).toBeNull();
    expect(screen.queryByText(/next drill/i)).toBeNull();
  });

  it("hides the drill card when detail fails", async () => {
    const base = createMockApi({ delayMs: 0, sessions: [] });
    renderHome({
      ...base,
      listSessions: async () => [item({})],
      getSession: async () => {
        throw new Error("boom");
      },
    });
    await screen.findByLabelText("Topic");
    await waitFor(() => expect(screen.queryByText(/next drill/i)).toBeNull());
  });

  it("tab order runs mode, topic, persona, Start", async () => {
    const user = userEvent.setup();
    renderHome(createMockApi({ delayMs: 0, sessions: [] }));
    screen.getByRole("button", { name: "System design interview" }).focus();
    await user.tab();
    expect(screen.getByRole("button", { name: "Toastmasters speech" })).toHaveFocus();
    await user.tab();
    expect(screen.getByLabelText("Topic")).toHaveFocus();
    const persona = screen.getByRole("button", { name: /^Neutral\b/ });
    let guard = 0;
    while (document.activeElement !== persona && guard++ < 20) await user.tab();
    expect(persona).toHaveFocus();
    guard = 0;
    const start = screen.getByRole("button", { name: "Start session" });
    while (document.activeElement !== start && guard++ < 20) await user.tab();
    expect(start).toHaveFocus();
  });
});
