import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  ApiContext,
  HttpApi,
  MOCK_API_STORAGE_KEY,
  createDefaultApi,
  type VoiceAgentApi,
} from "../src/api";
import { App, AppRoutes } from "../src/App";
import {
  MAX_DIAGRAM_PNG_LONG_SIDE,
  exportEditorToPngBase64,
  type ExportableEditor,
} from "../src/components/diagram-export";

const REAL_SD_ID = "20261210T100000Z-sd0001";
const REAL_TM_ID = "20261210T110000Z-tm0001";
const REAL_ABANDONED_ID = "20261210T090000Z-ab0001";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function makeServerSummary(overrides: Record<string, unknown> = {}) {
  return {
    id: REAL_SD_ID,
    mode: "system_design",
    title: "Design a URL shortener",
    started_at: "2026-12-10T10:00:00.000000Z",
    ended_at: "2026-12-10T10:15:00.000000Z",
    active_duration_ms: 900000,
    status: "ended",
    turns: 3,
    ...overrides,
  };
}

function makeServerDetail(overrides: Record<string, unknown> = {}) {
  return {
    schema_version: 1,
    ...makeServerSummary(),
    topic: "Design a URL shortener",
    transcript: [
      {
        speaker: "agent",
        text: "Let us design a URL shortener. Where do you start?",
        status: "final",
        turn_id: 1,
        played_ms: 2100,
        at_ms: 1000,
      },
      {
        speaker: "user",
        text: "Base62 encoding with a Redis cache for hot links.",
        status: "final",
        turn_id: 1,
        played_ms: null,
        at_ms: 8000,
      },
      {
        speaker: "agent",
        text: "How would you handle",
        status: "interrupted",
        turn_id: 2,
        played_ms: 1400,
        at_ms: 15000,
      },
    ],
    notes: "Key length 7 chars\nRedis LRU for reads",
    diagram: { document: { store: {} } },
    has_diagram_png: false,
    diagram_analysis: { status: "none" },
    ...overrides,
  };
}

class MockWebSocket {
  static instances: MockWebSocket[] = [];
  readyState = 1;
  binaryType = "arraybuffer";
  onopen: ((event: unknown) => void) | null = null;
  onmessage: ((event: { data: unknown }) => void) | null = null;
  onerror: ((event: unknown) => void) | null = null;
  onclose: ((event: { code?: number; reason?: string }) => void) | null = null;
  sent: Array<Record<string, unknown>> = [];
  onSend?: (msg: Record<string, unknown>, sock: MockWebSocket) => void;

  constructor(public readonly url: string) {
    MockWebSocket.instances.push(this);
  }

  send(data: string | Uint8Array | ArrayBuffer): void {
    if (typeof data === "string") {
      const parsed = JSON.parse(data) as Record<string, unknown>;
      this.sent.push(parsed);
      this.onSend?.(parsed, this);
    }
  }

  close(code?: number, reason?: string): void {
    this.readyState = 3;
    this.onclose?.({ code, reason });
  }

  emitOpen(): void {
    this.onopen?.({});
  }

  emitJson(payload: Record<string, unknown>): void {
    this.onmessage?.({ data: JSON.stringify(payload) });
  }
}

describe("HttpApi and default API selection", () => {
  it("defaults to HttpApi and selects MockApi only when localStorage va.api=mock", async () => {
    expect(createDefaultApi()).toBeInstanceOf(HttpApi);

    localStorage.setItem(MOCK_API_STORAGE_KEY, "mock");
    const mock = createDefaultApi();
    expect(mock).not.toBeInstanceOf(HttpApi);
    const items = await mock.listSessions("system_design");
    expect(items.some((s) => s.title === "Design a rate limiter")).toBe(true);
  });

  it("calls listSessions, getSession, saveWorkspace (with diagram_png), deleteSession, and getHealth", async () => {
    const requests: Array<{ url: string; method: string; body?: string }> = [];
    const stubFetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      const body = typeof init?.body === "string" ? init.body : undefined;
      requests.push({ url, method, body });

      if (url === "/api/sessions?mode=system_design" && method === "GET") {
        return jsonResponse([makeServerSummary()]);
      }
      if (url === `/api/sessions/${REAL_SD_ID}` && method === "GET") {
        return jsonResponse(makeServerDetail({ has_diagram_png: true }));
      }
      if (url === "/api/sessions/20261210T000000Z-missing" && method === "GET") {
        return jsonResponse({ detail: "session not found" }, 404);
      }
      if (url === `/api/sessions/${REAL_SD_ID}/workspace` && method === "PUT") {
        return new Response(null, { status: 204 });
      }
      if (url === `/api/sessions/${REAL_SD_ID}` && method === "DELETE") {
        return new Response(null, { status: 204 });
      }
      if (url === "/health" && method === "GET") {
        return jsonResponse({ status: "ready", ready: true });
      }
      return jsonResponse({ detail: "unexpected" }, 500);
    }) as typeof fetch;

    const api = new HttpApi("", stubFetch);

    const list = await api.listSessions("system_design");
    expect(list).toHaveLength(1);
    expect(list[0]).toMatchObject({
      id: REAL_SD_ID,
      title: "Design a URL shortener",
      dur: "15:00",
      stat: "3 turns",
      status: "ended",
      pill: ["ok", "Ended"],
      isMock: false,
    });

    const detail = await api.getSession(REAL_SD_ID);
    expect(detail).not.toBeNull();
    expect(detail?.mode).toBe("system_design");
    if (detail?.mode === "system_design") {
      expect(detail.notes).toBe("Key length 7 chars\nRedis LRU for reads");
      expect(detail.hasDiagramPng).toBe(true);
      expect(detail.diagramPngUrl).toBe(`/api/sessions/${REAL_SD_ID}/diagram.png`);
      expect(detail.diagramAnalysis).toEqual({ status: "none" });
      expect(detail.turns[2].note).toBe("Interrupted at 1.4 s");
    }

    expect(await api.getSession("20261210T000000Z-missing")).toBeNull();

    await api.saveWorkspace(REAL_SD_ID, {
      notes: "updated",
      diagram: { v: 2 },
      diagramPng: "iVBORw0KGgo=",
    });
    const putReq = requests.find((r) => r.method === "PUT");
    expect(putReq?.url).toBe(`/api/sessions/${REAL_SD_ID}/workspace`);
    expect(JSON.parse(putReq?.body ?? "{}")).toEqual({
      notes: "updated",
      diagram: { v: 2 },
      diagram_png: "iVBORw0KGgo=",
    });

    await api.deleteSession(REAL_SD_ID);
    expect(requests.some((r) => r.method === "DELETE" && r.url === `/api/sessions/${REAL_SD_ID}`)).toBe(
      true,
    );

    const health = await api.getHealth();
    expect(health.databaseRunning).toBe(true);
    expect(health.modelsLoaded).toBe("Ready");
  });

  it("checks topic repeats and generates topics via server /api/topics endpoints", async () => {
    const stubFetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/api/topics/check") {
        const body = JSON.parse(String(init?.body ?? "{}")) as { topic?: string };
        if ((body.topic ?? "").toLowerCase().includes("rate limiter")) {
          return jsonResponse({
            ok: false,
            session_id: REAL_SD_ID,
            matched_title: "Design a distributed rate limiter",
            started_at: "2026-12-10T09:15:00Z",
          });
        }
        return jsonResponse({ ok: true });
      }
      if (url === "/api/topics/generate") {
        return jsonResponse({
          topic: "Design a global payment ledger",
          source: "model",
        });
      }
      return jsonResponse({ detail: "not found" }, 404);
    }) as typeof fetch;

    const api = new HttpApi("", stubFetch, () => 0);
    const repeat = await api.checkTopic({
      mode: "system_design",
      topic: "Design distributed rate limiter",
    });
    expect(repeat.ok).toBe(false);
    expect(repeat.matched_title).toBe("Design a distributed rate limiter");

    const okTopic = await api.checkTopic({
      mode: "system_design",
      topic: "Design a payment ledger",
    });
    expect(okTopic.ok).toBe(true);

    const generated = await api.generateTopic({ mode: "system_design" });
    expect(generated.topic).toBe("Design a global payment ledger");
    expect(generated.source).toBe("model");
  });
});

describe("diagram PNG export helper", () => {
  it("skips export when canvas has no shapes", async () => {
    const toImageDataUrl = vi.fn();
    const editor: ExportableEditor = {
      getCurrentPageShapeIds: () => [],
      getCurrentPageBounds: () => undefined,
      toImageDataUrl,
    };
    expect(await exportEditorToPngBase64(editor)).toBeNull();
    expect(toImageDataUrl).not.toHaveBeenCalled();
  });

  it("exports white background scale 1 PNG and caps long side at 1568 px", async () => {
    const calls: Array<Record<string, unknown>> = [];
    const smallEditor: ExportableEditor = {
      getCurrentPageShapeIds: () => ["shape:1"],
      getCurrentPageBounds: () => ({ width: 800, height: 500 }),
      async toImageDataUrl(_shapes, opts) {
        calls.push((opts ?? {}) as Record<string, unknown>);
        return { url: "data:image/png;base64,QUJDRA==", width: 864, height: 564 };
      },
    };
    const small = await exportEditorToPngBase64(smallEditor);
    expect(small).toBe("QUJDRA==");
    expect(calls[0]).toMatchObject({
      format: "png",
      background: true,
      darkMode: false,
      pixelRatio: 1,
      scale: 1,
    });

    const largeCalls: Array<Record<string, unknown>> = [];
    const largeEditor: ExportableEditor = {
      getCurrentPageShapeIds: () => ["shape:1", "shape:2"],
      getCurrentPageBounds: () => ({ width: 3200, height: 1200 }),
      async toImageDataUrl(_shapes, opts) {
        largeCalls.push((opts ?? {}) as Record<string, unknown>);
        const sc = opts?.scale ?? 1;
        return {
          url: "data:image/png;base64,TEFSR0U=",
          width: Math.round(3264 * sc),
          height: Math.round(1264 * sc),
        };
      },
    };
    const large = await exportEditorToPngBase64(largeEditor);
    expect(large).toBe("TEFSR0U=");
    expect(Number(largeCalls[0].scale)).toBeLessThan(1);
    expect(Math.round(3264 * Number(largeCalls[0].scale))).toBeLessThanOrEqual(
      MAX_DIAGRAM_PNG_LONG_SIDE,
    );
  });
});

describe("Real sessions UI: list, detail, delete, errors with retry, and End navigation", () => {
  let errorSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    MockWebSocket.instances = [];
    vi.stubGlobal("WebSocket", MockWebSocket);
    errorSpy = vi.spyOn(console, "error").mockImplementation(() => undefined);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    expect(errorSpy).not.toHaveBeenCalled();
    errorSpy.mockRestore();
  });

  it("renders empty state per tab on ReviewListPage and HomePage when no sessions exist", async () => {
    const user = userEvent.setup();
    const stubFetch = (async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "/health") return jsonResponse({ status: "ready", ready: true });
      return jsonResponse([]);
    }) as typeof fetch;
    const api = new HttpApi("", stubFetch);

    const { unmount } = render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/review/system-design"]}>
          <AppRoutes />
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    expect(
      await screen.findByText("No sessions yet. Finish one and it shows up here."),
    ).toBeInTheDocument();
    expect(screen.queryByText("Design a rate limiter")).not.toBeInTheDocument();

    await user.click(screen.getByRole("link", { name: /Toastmasters 0/i }));
    expect(
      await screen.findByText("No sessions yet. Finish one and it shows up here."),
    ).toBeInTheDocument();
    unmount();

    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/"]}>
          <AppRoutes />
        </MemoryRouter>
      </ApiContext.Provider>,
    );
    expect(
      await screen.findByText("No sessions yet. Finish one and it shows up here."),
    ).toBeInTheDocument();
    expect(screen.getByText(/0 done so far in this mode/i)).toBeInTheDocument();
  });

  it("renders populated ReviewListPage with status badges, allows deleting abandoned, and blocks in_progress", async () => {
    const user = userEvent.setup();
    let sdRows = [
      makeServerSummary({ id: REAL_SD_ID, status: "ended", turns: 5 }),
      makeServerSummary({
        id: "20261210T103000Z-live01",
        title: "Live interview",
        status: "in_progress",
        turns: 1,
      }),
      makeServerSummary({
        id: REAL_ABANDONED_ID,
        title: "Crashed interview",
        status: "abandoned",
        turns: 2,
      }),
    ];
    const stubFetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (init?.method === "DELETE") {
        const id = url.split("/").pop();
        sdRows = sdRows.filter((row) => row.id !== id);
        return new Response(null, { status: 204 });
      }
      if (url.includes("mode=toastmasters")) return jsonResponse([]);
      return jsonResponse(sdRows);
    }) as typeof fetch;

    const api = new HttpApi("", stubFetch);
    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/review/system-design"]}>
          <AppRoutes />
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    expect(await screen.findByText("Design a URL shortener")).toBeInTheDocument();
    expect(screen.getByText("5 turns")).toBeInTheDocument();
    expect(screen.getByText("Ended")).toBeInTheDocument();
    expect(screen.getByText("In progress")).toBeInTheDocument();
    expect(screen.getByText("Abandoned")).toBeInTheDocument();
    expect(screen.queryByText(/Opus/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Lean hire/i)).not.toBeInTheDocument();

    expect(screen.getByRole("button", { name: "Delete Live interview" })).toBeDisabled();
    const delAbandoned = screen.getByRole("button", { name: "Delete Crashed interview" });
    expect(delAbandoned).toBeEnabled();
    await user.click(delAbandoned);
    await user.click(screen.getByRole("button", { name: "Delete" }));

    await waitFor(() => {
      expect(screen.queryByText("Crashed interview")).not.toBeInTheDocument();
    });
  });

  it("renders real System Design and Toastmasters detail pages with P2 placeholders, search, and diagram analysis states", async () => {
    const user = userEvent.setup();
    const sdDetail = makeServerDetail({
      has_diagram_png: true,
      diagram_analysis: {
        status: "done",
        text: "Clear separation between API gateway and cache. <script>alert(1)</script>",
      },
    });
    const tmDetail = makeServerDetail({
      id: REAL_TM_ID,
      mode: "toastmasters",
      title: "Why we need night trains",
      notes: "Opening hook: midnight platform",
      diagram: null,
      diagram_analysis: { status: "running" },
      transcript: [
        {
          speaker: "user",
          text: "Picture a platform at midnight with one train left.",
          status: "final",
          turn_id: 0,
          played_ms: null,
          at_ms: 2000,
        },
      ],
      turns: 1,
    });
    const failedSd = makeServerDetail({
      id: "20261210T120000Z-fail01",
      diagram: null,
      notes: "",
      diagram_analysis: { status: "failed", error: "vlm failed" },
    });

    const stubFetch = (async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith(REAL_SD_ID)) return jsonResponse(sdDetail);
      if (url.endsWith(REAL_TM_ID)) return jsonResponse(tmDetail);
      if (url.endsWith("20261210T120000Z-fail01")) return jsonResponse(failedSd);
      return jsonResponse({ detail: "not found" }, 404);
    }) as typeof fetch;

    const api = new HttpApi("", stubFetch);

    const { unmount } = render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={[`/review/system-design/${REAL_SD_ID}`]}>
          <AppRoutes />
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    expect(
      await screen.findByRole("heading", { name: "Design a URL shortener" }),
    ).toBeInTheDocument();
    expect(screen.getByText("No audio was recorded for this session.")).toBeInTheDocument();
    expect(screen.getByText("Interrupted at 1.4 s")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Diagram analysis" })).toBeInTheDocument();
    expect(
      screen.getByText("Clear separation between API gateway and cache. <script>alert(1)</script>"),
    ).toBeInTheDocument();

    const search = screen.getByRole("searchbox", { name: "Search this session" });
    await user.type(search, "Base62");
    expect(screen.getByText(/1 of 3 turns/i)).toBeInTheDocument();
    expect(screen.queryByText(/How would you handle/i)).not.toBeInTheDocument();

    await user.click(screen.getByRole("tab", { name: "Scorecard" }));
    expect(screen.getByText(/No scorecard yet/i)).toBeInTheDocument();
    expect(screen.queryByText(/Lean hire/i)).not.toBeInTheDocument();

    await user.click(screen.getByRole("tab", { name: "Notes and diagram" }));
    expect(screen.getByText(/Key length 7 chars/)).toBeInTheDocument();
    const img = screen.getByRole("img", { name: "Saved session diagram" });
    expect(img).toHaveAttribute("src", `/api/sessions/${REAL_SD_ID}/diagram.png`);

    await user.click(screen.getByRole("tab", { name: "Image review" }));
    expect(screen.getByRole("heading", { name: "Ask about an image" })).toBeInTheDocument();
    unmount();

    const tmRender = render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={[`/review/toastmasters/${REAL_TM_ID}`]}>
          <AppRoutes />
        </MemoryRouter>
      </ApiContext.Provider>,
    );
    expect(
      await screen.findByRole("heading", { name: "Why we need night trains" }),
    ).toBeInTheDocument();
    expect(screen.getByText("Diagram analysis in progress, about a minute")).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Delivery report" }));
    expect(screen.getByText(/No delivery metrics were recorded/i)).toBeInTheDocument();
    expect(screen.queryByText(/149/)).not.toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Written evaluation" }));
    expect(screen.getByText(/No written evaluation yet/i)).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Notes and diagram" }));
    expect(screen.getByText("Opening hook: midnight platform")).toBeInTheDocument();
    expect(screen.getByText("No diagram saved for this session.")).toBeInTheDocument();
    tmRender.unmount();

    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/review/system-design/20261210T120000Z-fail01"]}>
          <AppRoutes />
        </MemoryRouter>
      </ApiContext.Provider>,
    );
    expect(await screen.findByText("Diagram analysis failed")).toBeInTheDocument();
  });

  it("omits diagram analysis when status is none and recovers HomePage error on Retry", async () => {
    const user = userEvent.setup();
    let homeAttempts = 0;
    const stubFetch = (async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "/health") return jsonResponse({ status: "ready", ready: true });
      if (url === "/api/sessions") {
        homeAttempts += 1;
        if (homeAttempts === 1) {
          return jsonResponse({ detail: "sessions dir unreadable" }, 500);
        }
        return jsonResponse([makeServerSummary()]);
      }
      if (url === `/api/sessions/${REAL_SD_ID}`) {
        return jsonResponse(makeServerDetail({ diagram_analysis: { status: "none" } }));
      }
      return jsonResponse([]);
    }) as typeof fetch;

    const api = new HttpApi("", stubFetch);

    const home = render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/"]}>
          <AppRoutes />
        </MemoryRouter>
      </ApiContext.Provider>,
    );
    expect(await screen.findByRole("alert")).toHaveTextContent("sessions dir unreadable");
    await user.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByText("Design a URL shortener")).toBeInTheDocument();
    expect(screen.getByText(/1 done so far in this mode/i)).toBeInTheDocument();
    home.unmount();

    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={[`/review/system-design/${REAL_SD_ID}`]}>
          <AppRoutes />
        </MemoryRouter>
      </ApiContext.Provider>,
    );
    expect(
      await screen.findByRole("heading", { name: "Design a URL shortener" }),
    ).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Diagram analysis" })).not.toBeInTheDocument();
    expect(screen.queryByText(/Diagram analysis/i)).not.toBeInTheDocument();
  });

  it("shows inline error with Retry on list and detail failures and recovers on retry", async () => {
    const user = userEvent.setup();
    let listAttempts = 0;
    let detailAttempts = 0;
    const stubFetch = (async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.startsWith("/api/sessions?")) {
        listAttempts += 1;
        if (listAttempts <= 2) {
          return jsonResponse({ detail: "storage temporarily unavailable" }, 500);
        }
        return jsonResponse([makeServerSummary()]);
      }
      if (url === `/api/sessions/${REAL_SD_ID}`) {
        detailAttempts += 1;
        if (detailAttempts === 1) {
          return jsonResponse({ detail: "disk read failed" }, 500);
        }
        return jsonResponse(makeServerDetail());
      }
      return jsonResponse([]);
    }) as typeof fetch;

    const api = new HttpApi("", stubFetch);

    const { unmount } = render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/review/system-design"]}>
          <AppRoutes />
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    expect(await screen.findByRole("alert")).toHaveTextContent("storage temporarily unavailable");
    await user.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByText("Design a URL shortener")).toBeInTheDocument();
    unmount();

    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={[`/review/system-design/${REAL_SD_ID}`]}>
          <AppRoutes />
        </MemoryRouter>
      </ApiContext.Provider>,
    );
    expect(await screen.findByRole("alert")).toHaveTextContent("disk read failed");
    await user.click(screen.getByRole("button", { name: "Retry" }));
    expect(
      await screen.findByRole("heading", { name: "Design a URL shortener" }),
    ).toBeInTheDocument();
  });

  it("flushes workspace PUT before sending session.end and navigates to the new session id", async () => {
    const user = userEvent.setup();
    const eventsOrder: string[] = [];

    const stubFetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === `/api/sessions/${REAL_SD_ID}/workspace` && init?.method === "PUT") {
        eventsOrder.push("workspace.put");
        return new Response(null, { status: 204 });
      }
      if (url === `/api/sessions/${REAL_SD_ID}` && (!init?.method || init.method === "GET")) {
        return jsonResponse(makeServerDetail({ notes: "Custom live notes" }));
      }
      return jsonResponse([]);
    }) as typeof fetch;

    const api = new HttpApi("", stubFetch);
    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter
          initialEntries={[`/live/system-design?ws=ws://127.0.0.1:8765/ws&topic=URL%20shortener`]}
        >
          <AppRoutes />
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    expect(MockWebSocket.instances).toHaveLength(1);
    const sock = MockWebSocket.instances[0];
    sock.onSend = (msg, s) => {
      if (msg.type === "session.end") {
        eventsOrder.push("ws.session.end");
        s.emitJson({
          type: "session.state",
          seq: 9,
          state: "ended",
          session_ms: 5000,
          turn_id: 1,
          mode: "system_design",
        });
      }
    };

    act(() => {
      sock.emitOpen();
      sock.emitJson({
        type: "session.welcome",
        session_id: REAL_SD_ID,
        mode: "system_design",
        state: "active_listening",
        server_seq: 0,
        last_acked_client_seq: 0,
        session_ms: 0,
        warnings: [],
      });
    });

    const notesBox = screen.getByRole("textbox", { name: "Notes" });
    await user.clear(notesBox);
    await user.type(notesBox, "Custom live notes");

    await user.click(screen.getByRole("button", { name: "End session" }));
    const confirmButtons = screen.getAllByRole("button", { name: "End session" });
    await user.click(confirmButtons[0]);

    expect(
      await screen.findByRole("heading", { name: "Design a URL shortener" }),
    ).toBeInTheDocument();
    expect(eventsOrder.indexOf("workspace.put")).toBeGreaterThanOrEqual(0);
    expect(eventsOrder.indexOf("ws.session.end")).toBeGreaterThan(
      eventsOrder.indexOf("workspace.put"),
    );
  });

  it("ends LiveToastmastersPage cleanly and navigates to the new session id", async () => {
    const user = userEvent.setup();
    const tmDetail = makeServerDetail({
      id: REAL_TM_ID,
      mode: "toastmasters",
      title: "Why we need night trains",
      turns: 0,
      transcript: [],
    });
    const stubFetch = (async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith(REAL_TM_ID)) return jsonResponse(tmDetail);
      return jsonResponse([]);
    }) as typeof fetch;

    const api = new HttpApi("", stubFetch);
    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter
          initialEntries={[
            "/live/toastmasters?ws=ws://127.0.0.1:8765/ws&topic=Why%20we%20need%20night%20trains",
          ]}
        >
          <AppRoutes />
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    expect(MockWebSocket.instances).toHaveLength(1);
    const sock = MockWebSocket.instances[0];
    sock.onSend = (msg, s) => {
      if (msg.type === "session.end") {
        s.emitJson({
          type: "session.state",
          seq: 2,
          state: "ended",
          session_ms: 1200,
          turn_id: 0,
          mode: "toastmasters",
        });
      }
    };

    act(() => {
      sock.emitOpen();
      sock.emitJson({
        type: "session.welcome",
        session_id: REAL_TM_ID,
        mode: "toastmasters",
        state: "active_listening",
        server_seq: 0,
        last_acked_client_seq: 0,
        session_ms: 0,
        warnings: [],
      });
    });

    await user.click(screen.getByRole("button", { name: "End session" }));
    expect(
      await screen.findByRole("heading", { name: "Why we need night trains" }),
    ).toBeInTheDocument();
  });

  it("uses MockApi in App when localStorage va.api=mock", async () => {
    localStorage.setItem(MOCK_API_STORAGE_KEY, "mock");
    window.location.hash = "#/review/system-design";
    const apiOverride: VoiceAgentApi | undefined = undefined;
    render(<App api={apiOverride} />);
    expect(await screen.findByText("Design a rate limiter")).toBeInTheDocument();
    window.location.hash = "";
  });
});
