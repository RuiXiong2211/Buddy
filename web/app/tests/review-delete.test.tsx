import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiContext, HttpApi, createMockApi, type VoiceAgentApi } from "../src/api";
import { AppRoutes } from "../src/App";

const CONFIRM_TEXT =
  "Delete this session? This removes the transcript, notes and diagram and cannot be undone.";

function renderApp(api: VoiceAgentApi, initialEntry: string) {
  return render(
    <ApiContext.Provider value={api}>
      <MemoryRouter initialEntries={[initialEntry]}>
        <AppRoutes />
      </MemoryRouter>
    </ApiContext.Provider>,
  );
}

describe("deleteSession API", () => {
  it("removes the session from listSessions, getSession, and checkTopic", async () => {
    const api = createMockApi({ delayMs: 0 });

    const beforeCheck = await api.checkTopic({
      mode: "system_design",
      topic: "Design a rate limiter",
    });
    expect(beforeCheck.ok).toBe(false);

    await api.deleteSession("3");

    const remainingSd = await api.listSessions("system_design");
    expect(remainingSd.map((item) => item.id)).not.toContain("3");
    await expect(api.getSession("3")).rejects.toThrow(/not found/i);

    const afterCheck = await api.checkTopic({
      mode: "system_design",
      topic: "Design a rate limiter",
    });
    expect(afterCheck.ok).toBe(true);
  });

  it("rejects deleting an unknown id or deleting twice", async () => {
    const api = createMockApi({ delayMs: 0 });

    await expect(api.deleteSession("does-not-exist")).rejects.toThrow(/not found/i);
    await api.deleteSession("5");
    await expect(api.deleteSession("5")).rejects.toThrow(/not found/i);
  });

  it("rejects deleting an in-progress session", async () => {
    const api = createMockApi({
      delayMs: 0,
      sessions: [
        {
          id: "live-1",
          mode: "system_design",
          title: "Design a chat app",
          when: "Now",
          dur: "05:00",
          durationSeconds: 300,
          status: "in_progress",
          pill: ["accent", "Live"],
          stat: "In progress",
          snip: "",
        },
        {
          id: "paused-1",
          mode: "system_design",
          title: "Design a link shortener",
          when: "Today, 09:15",
          dur: "41:05",
          durationSeconds: 2465,
          status: "paused",
          pill: ["warn", "Paused"],
          stat: "In progress, not scored yet",
          snip: "",
        },
      ],
    });

    await expect(api.deleteSession("live-1")).rejects.toThrow(/in progress/i);
    await expect(api.deleteSession("paused-1")).resolves.toBeUndefined();
  });

  it("HttpApi.deleteSession calls DELETE /api/sessions/:id and handles 409/404", async () => {
    const calls: Array<{ url: string; method?: string }> = [];
    const stubFetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      calls.push({ url, method: init?.method });
      if (url.endsWith("/live-1")) {
        return new Response(JSON.stringify({ detail: "cannot delete live session" }), {
          status: 409,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.endsWith("/missing")) {
        return new Response(JSON.stringify({ detail: "session not found" }), {
          status: 404,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(null, { status: 204 });
    }) as typeof fetch;

    const http = new HttpApi("", stubFetch);
    await http.deleteSession("20261210T100000Z-abc123");
    expect(calls[0]).toEqual({
      url: "/api/sessions/20261210T100000Z-abc123",
      method: "DELETE",
    });
    await expect(http.deleteSession("live-1")).rejects.toThrow(/in progress/i);
    await expect(http.deleteSession("missing")).rejects.toThrow(/not found/i);
  });
});

describe("ReviewListPage delete flow", () => {
  let errorSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    errorSpy = vi.spyOn(console, "error").mockImplementation(() => undefined);
  });

  afterEach(() => {
    expect(errorSpy).not.toHaveBeenCalled();
    errorSpy.mockRestore();
  });

  it("opens inline confirm, cancels cleanly, confirms removal, updates tab count, and keeps tab and search", async () => {
    const user = userEvent.setup();
    const confirmSpy = vi.spyOn(window, "confirm").mockReturnValue(true);
    const scrollSpy = vi.spyOn(window, "scrollTo").mockImplementation(() => undefined);
    const api = createMockApi({ delayMs: 0 });

    renderApp(api, "/review/system-design");

    expect(await screen.findByText("Design a rate limiter")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /System design 3/i })).toHaveAttribute(
      "aria-current",
      "true",
    );

    const search = screen.getByRole("searchbox", { name: "Search sessions" });
    await user.type(search, "Design");

    await user.click(screen.getByRole("button", { name: "Delete Design a rate limiter" }));
    expect(confirmSpy).not.toHaveBeenCalled();
    expect(screen.getByText(CONFIRM_TEXT)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.queryByText(CONFIRM_TEXT)).not.toBeInTheDocument();
    expect(screen.getByText("Design a rate limiter")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /System design 3/i })).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Delete Design a rate limiter" }));
    await user.click(screen.getByRole("button", { name: "Delete" }));

    await waitFor(() => {
      expect(screen.queryByText("Design a rate limiter")).not.toBeInTheDocument();
    });
    expect(screen.getByRole("link", { name: /System design 2/i })).toHaveAttribute(
      "aria-current",
      "true",
    );
    expect(screen.getByRole("status")).toHaveTextContent("Deleted");
    expect(search).toHaveValue("Design");
    expect(screen.getByText("Design a news feed")).toBeInTheDocument();
    expect(scrollSpy).not.toHaveBeenCalled();

    confirmSpy.mockRestore();
    scrollSpy.mockRestore();
  });

  it("keeps the row and shows inline error when delete fails", async () => {
    const user = userEvent.setup();
    const baseApi = createMockApi({ delayMs: 0 });
    const failingApi: VoiceAgentApi = {
      ...baseApi,
      deleteSession: async () => {
        throw new Error("Disk busy, could not delete");
      },
    };

    renderApp(failingApi, "/review/system-design");

    expect(await screen.findByText("Design a rate limiter")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Delete Design a rate limiter" }));
    await user.click(screen.getByRole("button", { name: "Delete" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Disk busy, could not delete");
    expect(screen.getByText("Design a rate limiter")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /System design 3/i })).toBeInTheDocument();
  });

  it("disables delete button only for in_progress and allows deleting paused real sessions (showing 409 inline)", async () => {
    const user = userEvent.setup();
    const deleteCalls: string[] = [];
    const baseApi = createMockApi({
      delayMs: 0,
      sessions: [
        {
          id: "20261211T062401Z-wnyje5",
          mode: "toastmasters",
          title: "Paused real speech",
          when: "Today, 06:24",
          dur: "00:04",
          durationSeconds: 4,
          status: "paused",
          pill: ["warn", "Paused"],
          stat: "0 turns",
          snip: "",
          isMock: false,
        },
        {
          id: "20261211T062500Z-live01",
          mode: "toastmasters",
          title: "Live active speech",
          when: "Now",
          dur: "01:10",
          durationSeconds: 70,
          status: "in_progress",
          pill: ["accent", "In progress"],
          stat: "1 turn",
          snip: "",
          isMock: false,
        },
      ],
    });
    const stubFetch = (async () =>
      new Response(JSON.stringify({ detail: "cannot delete live session" }), {
        status: 409,
        headers: { "Content-Type": "application/json" },
      })) as typeof fetch;
    const http409 = new HttpApi("", stubFetch);

    let failWith409 = true;
    const api: VoiceAgentApi = {
      ...baseApi,
      deleteSession: async (id: string) => {
        deleteCalls.push(id);
        if (failWith409) {
          await http409.deleteSession(id);
          return;
        }
        await baseApi.deleteSession(id);
      },
    };

    renderApp(api, "/review/toastmasters");

    const pausedBtn = await screen.findByRole("button", {
      name: "Delete Paused real speech",
    });
    expect(pausedBtn).toBeEnabled();

    const liveBtn = screen.getByRole("button", { name: "Delete Live active speech" });
    expect(liveBtn).toBeDisabled();
    expect(liveBtn).toHaveAttribute("title", expect.stringMatching(/in-progress/i));

    await user.click(pausedBtn);
    await user.click(screen.getByRole("button", { name: "Delete" }));
    expect(deleteCalls).toEqual(["20261211T062401Z-wnyje5"]);
    expect(await screen.findByRole("alert")).toHaveTextContent(/in progress/i);
    expect(screen.getByText("Paused real speech")).toBeInTheDocument();

    failWith409 = false;
    await user.click(screen.getByRole("button", { name: "Delete" }));
    await waitFor(() => {
      expect(screen.queryByText("Paused real speech")).not.toBeInTheDocument();
    });
    expect(deleteCalls).toEqual(["20261211T062401Z-wnyje5", "20261211T062401Z-wnyje5"]);
  });
});

describe("Review detail pages delete flow", () => {
  let errorSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    errorSpy = vi.spyOn(console, "error").mockImplementation(() => undefined);
  });

  afterEach(() => {
    expect(errorSpy).not.toHaveBeenCalled();
    errorSpy.mockRestore();
  });

  it("deletes from system design detail, disables while in flight, and returns to system design tab", async () => {
    const user = userEvent.setup();
    const baseApi = createMockApi({ delayMs: 0 });
    let resolveDelete!: () => void;
    const deferredApi: VoiceAgentApi = {
      ...baseApi,
      deleteSession: (id: string) =>
        new Promise<void>((resolve, reject) => {
          resolveDelete = () => {
            void baseApi.deleteSession(id).then(resolve, reject);
          };
        }),
    };

    renderApp(deferredApi, "/review/system-design/3");

    expect(
      await screen.findByRole("heading", { name: "Design a rate limiter" }),
    ).toBeInTheDocument();

    const headerDelete = screen.getByRole("button", { name: "Delete session" });
    await user.click(headerDelete);
    expect(screen.getByText(CONFIRM_TEXT)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.queryByText(CONFIRM_TEXT)).not.toBeInTheDocument();

    await user.click(headerDelete);
    const confirmBtn = screen.getByRole("button", { name: "Delete" });
    await user.click(confirmBtn);

    expect(headerDelete).toBeDisabled();
    expect(confirmBtn).toBeDisabled();

    resolveDelete();

    expect(await screen.findByRole("heading", { name: "Review" })).toBeInTheDocument();
    expect(await screen.findByRole("link", { name: /System design 2/i })).toHaveAttribute(
      "aria-current",
      "true",
    );
    expect(screen.getByRole("status")).toHaveTextContent("Deleted");
    expect(screen.queryByText("Design a rate limiter")).not.toBeInTheDocument();
  });

  it("deletes from toastmasters detail and returns to toastmasters tab", async () => {
    const user = userEvent.setup();
    const api = createMockApi({ delayMs: 0 });

    renderApp(api, "/review/toastmasters/1");

    expect(
      await screen.findByRole("heading", { name: "Why cities need night buses" }),
    ).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Delete session" }));
    await user.click(screen.getByRole("button", { name: "Delete" }));

    expect(await screen.findByRole("heading", { name: "Review" })).toBeInTheDocument();
    expect(await screen.findByRole("link", { name: /Toastmasters 2/i })).toHaveAttribute(
      "aria-current",
      "true",
    );
    expect(screen.getByRole("status")).toHaveTextContent("Deleted");
    expect(screen.queryByText("Why cities need night buses")).not.toBeInTheDocument();
  });

  it("keeps detail page open and shows inline error if delete fails", async () => {
    const user = userEvent.setup();
    const baseApi = createMockApi({ delayMs: 0 });
    const failingApi: VoiceAgentApi = {
      ...baseApi,
      deleteSession: async () => {
        throw new Error("Delete failed");
      },
    };

    renderApp(failingApi, "/review/toastmasters/1");

    expect(
      await screen.findByRole("heading", { name: "Why cities need night buses" }),
    ).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Delete session" }));
    await user.click(screen.getByRole("button", { name: "Delete" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Delete failed");
    expect(
      screen.getByRole("heading", { name: "Why cities need night buses" }),
    ).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Delete" })).toBeEnabled();
  });

  it("disables Delete session on detail page for in_progress session", async () => {
    const baseApi = createMockApi({ delayMs: 0 });
    const api: VoiceAgentApi = {
      ...baseApi,
      getSession: async (id: string) => {
        const detail = await baseApi.getSession(id);
        if (!detail) return null;
        return { ...detail, session: { ...detail.session, status: "in_progress" } };
      },
    };

    renderApp(api, "/review/system-design/2");

    expect(
      await screen.findByRole("heading", { name: "Design a link shortener" }),
    ).toBeInTheDocument();
    const deleteBtn = screen.getByRole("button", { name: "Delete session" });
    expect(deleteBtn).toBeDisabled();
    expect(deleteBtn).toHaveAttribute("title", expect.stringMatching(/in-progress/i));
  });

  it("shows not-found state cleanly when opening a deleted session", async () => {
    const api = createMockApi({ delayMs: 0 });
    await api.deleteSession("3");

    renderApp(api, "/review/system-design/3");

    expect(await screen.findByText(/Session not found/i)).toBeInTheDocument();
  });
});
