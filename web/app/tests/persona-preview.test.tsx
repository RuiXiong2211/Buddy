import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiContext, createMockApi } from "../src/api";
import { HomePage } from "../src/pages/HomePage";

class FakeAudio {
  static instances: FakeAudio[] = [];
  static play: () => Promise<void> = async () => undefined;
  onended: (() => void) | null = null;
  onerror: (() => void) | null = null;
  pause = vi.fn();
  constructor() {
    FakeAudio.instances.push(this);
  }
  play() {
    return FakeAudio.play();
  }
}

function chip(name: string) {
  return document.querySelector(`[data-persona="${name}"]`) as HTMLElement;
}

function renderHome() {
  const api = createMockApi({ delayMs: 0, sessions: [] });
  render(
    <ApiContext.Provider value={{ ...api, previewPersona: async () => new Blob(["wav"]) }}>
      <MemoryRouter>
        <HomePage />
      </MemoryRouter>
    </ApiContext.Provider>,
  );
}

describe("Hear a persona voice", () => {
  beforeEach(() => {
    FakeAudio.instances = [];
    FakeAudio.play = async () => undefined;
    vi.stubGlobal("Audio", FakeAudio);
    vi.stubGlobal(
      "URL",
      Object.assign(URL, { createObjectURL: () => "blob:x", revokeObjectURL: () => undefined }),
    );
  });

  afterEach(() => vi.unstubAllGlobals());

  it("marks the voice that is playing until the clip ends, without selecting it", async () => {
    const user = userEvent.setup();
    renderHome();
    await user.click(await screen.findByRole("button", { name: "Hear Strict voice" }));
    expect(screen.getByRole("button", { name: /^Playing Strict voice/ })).toBeInTheDocument();
    await waitFor(() => expect(FakeAudio.instances).toHaveLength(1));
    expect(chip("strict")).toHaveClass("playing");
    expect(chip("neutral")).not.toHaveClass("playing");
    expect(screen.getByRole("button", { name: /^Neutral:/ })).toHaveAttribute("aria-pressed", "true");

    act(() => FakeAudio.instances[0].onended?.());
    expect(await screen.findByRole("button", { name: "Hear Strict voice" })).toBeInTheDocument();
    expect(chip("strict")).not.toHaveClass("playing");
  });

  it("switches to another voice, and stops on a second click", async () => {
    const user = userEvent.setup();
    renderHome();
    await user.click(await screen.findByRole("button", { name: "Hear Strict voice" }));
    await waitFor(() => expect(FakeAudio.instances).toHaveLength(1));
    await user.click(screen.getByRole("button", { name: "Hear Encouraging voice" }));
    await waitFor(() => expect(FakeAudio.instances).toHaveLength(2));
    expect(FakeAudio.instances[0].pause).toHaveBeenCalledTimes(1);
    expect(chip("strict")).not.toHaveClass("playing");
    expect(chip("encouraging")).toHaveClass("playing");

    await user.click(screen.getByRole("button", { name: /^Playing Encouraging voice/ }));
    expect(FakeAudio.instances[1].pause).toHaveBeenCalledTimes(1);
    expect(FakeAudio.instances).toHaveLength(2);
    expect(chip("encouraging")).not.toHaveClass("playing");
  });

  it("says so when the browser blocks the sound", async () => {
    FakeAudio.play = async () => {
      throw new DOMException("blocked", "NotAllowedError");
    };
    const user = userEvent.setup();
    renderHome();
    await user.click(await screen.findByRole("button", { name: "Hear Neutral voice" }));
    expect(await screen.findByText(/browser could not play the voice/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Hear Neutral voice" })).toBeInTheDocument();
  });
});
