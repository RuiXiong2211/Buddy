import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiContext, createMockApi } from "../src/api";
import { AppRoutes } from "../src/App";
import { WorkspacePanel } from "../src/components/WorkspacePanel";

class FakeSocket {
  static instances: FakeSocket[] = [];
  readyState = 0;
  binaryType = "blob";
  sent: Array<{ type: string }> = [];
  onopen: ((ev: unknown) => void) | null = null;
  onmessage: ((ev: { data: unknown }) => void) | null = null;
  onclose: ((ev: { code: number; reason: string }) => void) | null = null;
  onerror: ((ev: unknown) => void) | null = null;

  constructor() {
    FakeSocket.instances.push(this);
  }

  send(data: unknown) {
    if (typeof data !== "string") return;
    const message = JSON.parse(data) as { type: string };
    this.sent.push(message);
    if (message.type === "session.pause") this.emitState("paused");
    if (message.type === "session.end") this.emitState("ended");
  }

  close() {
    this.readyState = 3;
  }

  emit(message: unknown) {
    this.onmessage?.({ data: JSON.stringify(message) });
  }

  emitState(state: string) {
    this.emit({ type: "session.state", state, session_ms: 1000, server_seq: 1 });
  }

  count(type: string) {
    return this.sent.filter((message) => message.type === type).length;
  }
}

function renderLive(
  mode: "system_design" | "toastmasters",
  { routeState, state = "active_listening" }: { routeState?: object; state?: string } = {},
) {
  const api = createMockApi({ delayMs: 0 });
  const path = mode === "toastmasters" ? "/live/toastmasters" : "/live/system-design";
  render(
    <ApiContext.Provider value={api}>
      <MemoryRouter initialEntries={[{ pathname: path, search: "?ws=ws://127.0.0.1:8765/ws", state: routeState }]}>
        <AppRoutes />
      </MemoryRouter>
    </ApiContext.Provider>,
  );
  const socket = FakeSocket.instances[0];
  act(() => {
    socket.readyState = 1;
    socket.onopen?.({});
    socket.emit({
      type: "session.welcome",
      session_id: "20261222T070000Z-live01",
      mode,
      state,
      server_seq: 0,
      last_acked_client_seq: 0,
      session_ms: 0,
      warnings: [],
    });
  });
  return socket;
}

const button = (name: string) => screen.getByRole("button", { name });
const home = () => screen.findByRole("heading", { name: "What are we practising?" });

describe("live screens", () => {
  const originalWebSocket = globalThis.WebSocket;

  beforeEach(() => {
    FakeSocket.instances = [];
    globalThis.WebSocket = FakeSocket as unknown as typeof globalThis.WebSocket;
  });

  afterEach(() => {
    globalThis.WebSocket = originalWebSocket;
    document.documentElement.removeAttribute("data-theme");
  });

  it("hides the site navigation, asks before leaving, then pauses instead of ending", async () => {
    const user = userEvent.setup();
    const socket = renderLive("system_design");
    expect(screen.queryByRole("link", { name: "Review" })).not.toBeInTheDocument();

    await user.click(button("Leave"));
    expect(button("Keep going")).toHaveFocus();
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("button", { name: "Pause and leave" })).not.toBeInTheDocument();
    expect(socket.count("session.pause")).toBe(0);

    await user.click(button("Leave"));
    await user.click(button("Pause and leave"));
    await home();
    expect(socket.count("session.pause")).toBe(1);
    expect(socket.count("session.end")).toBe(0);
  });

  it("asks before ending a speech without an evaluation", async () => {
    const user = userEvent.setup();
    const socket = renderLive("toastmasters");
    await user.click(button("End without evaluation"));
    await user.click(button("Keep speaking"));
    expect(socket.count("session.end")).toBe(0);

    await user.click(button("End without evaluation"));
    await user.click(button("End session"));
    await waitFor(() => expect(socket.count("session.end")).toBe(1));
  });

  it("pauses an unfinished speech when leaving", async () => {
    const user = userEvent.setup();
    const unfinished = renderLive("toastmasters");
    await user.click(button("Leave"));
    await user.click(button("Pause and leave"));
    await home();
    expect(unfinished.count("session.pause")).toBe(1);
    expect(unfinished.count("session.end")).toBe(0);
  });

  it("ends a finished speech when leaving", async () => {
    const user = userEvent.setup();
    const socket = renderLive("toastmasters");
    await user.click(button("Finish and hear evaluation"));
    await user.click(button("Leave"));
    await user.click(button("End and leave"));
    await home();
    expect(socket.count("session.end")).toBe(1);
  });

  it("starts a drill with its own length and permission to repeat", () => {
    const drill = { task: "Size the cache.", success: "Shows sums.", minutes: 10 };
    const socket = renderLive("system_design", {
      routeState: { topic: "Drill: Sizing", drill, autoStart: true },
    });
    expect(socket.sent[0]).toMatchObject({
      type: "session.hello",
      topic: "Drill: Sizing",
      mode_config: { allow_repeat: true, drill },
    });
    expect(screen.getByText("Practice drill")).toBeInTheDocument();
    expect(screen.getByLabelText("Active time, of 10 minutes")).toBeInTheDocument();
  });

  it("only allows a repeated speech when asked to", () => {
    const first = renderLive("toastmasters", { routeState: { topic: "Night buses" } });
    expect(first.sent[0]).not.toHaveProperty("mode_config.allow_repeat");
    FakeSocket.instances = [];
    const again = renderLive("toastmasters", {
      routeState: { topic: "Night buses", allowRepeat: true },
    });
    expect(again.sent[0]).toMatchObject({ mode_config: { allow_repeat: true } });
  });

  it("changes the theme from the settings drawer and returns focus on close", async () => {
    const user = userEvent.setup();
    renderLive("system_design");
    await user.click(button("Settings"));
    expect(button("Close")).toHaveFocus();
    await user.click(screen.getByRole("combobox", { name: "Theme" }));
    await user.click(screen.getByRole("option", { name: "Dark" }));
    expect(document.documentElement).toHaveAttribute("data-theme", "dark");
    await user.click(button("Close"));
    expect(screen.queryByRole("dialog", { name: "Session settings" })).not.toBeInTheDocument();
    expect(button("Settings")).toHaveFocus();
  });
});

describe("notes sections", () => {
  const store = { load: vi.fn(async () => null), save: vi.fn(async () => undefined) };

  it("moves to an existing section without adding a duplicate", async () => {
    const user = userEvent.setup();
    render(<WorkspacePanel sessionId={null} store={store} />);
    const notes = screen.getByRole<HTMLTextAreaElement>("textbox", { name: "Notes" });
    const before = notes.value;

    await user.click(button("Functional"));
    expect(notes).toHaveValue(before);
    expect(notes.selectionStart).toBe("FUNCTIONAL REQUIREMENTS\n- ".length);
    expect(notes).toHaveFocus();
  });

  it("adds a section that was deleted", async () => {
    const user = userEvent.setup();
    render(<WorkspacePanel sessionId={null} store={store} initialNotes={"my own notes\n"} />);
    const notes = screen.getByRole<HTMLTextAreaElement>("textbox", { name: "Notes" });

    await user.click(button("Deep dives"));
    expect(notes).toHaveValue("my own notes\n\nDEEP DIVES\n- ");
    expect(notes.selectionStart).toBe(notes.value.length);
  });
});
