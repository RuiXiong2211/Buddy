import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import { SplitView } from "../src/components/resize";

describe("resize handles", () => {
  beforeEach(() => window.localStorage.clear());

  it("split view resizes with the keyboard, persists, and resets on double-click", () => {
    const { unmount } = render(
      <SplitView storageKey="t.split">
        <div>left</div>
        <div>right</div>
      </SplitView>,
    );
    const handle = screen.getByRole("separator", { name: /resize conversation/i });
    expect(handle.getAttribute("aria-valuenow")).toBe("45");

    fireEvent.keyDown(handle, { key: "ArrowRight" });
    fireEvent.keyDown(handle, { key: "ArrowRight" });
    expect(handle.getAttribute("aria-valuenow")).toBe("49");
    expect(window.localStorage.getItem("t.split")).toBe("0.49");

    fireEvent.keyDown(handle, { key: "End" });
    expect(handle.getAttribute("aria-valuenow")).toBe("70");
    fireEvent.keyDown(handle, { key: "Home" });
    expect(handle.getAttribute("aria-valuenow")).toBe("30");

    fireEvent.doubleClick(handle);
    expect(handle.getAttribute("aria-valuenow")).toBe("45");

    fireEvent.keyDown(handle, { key: "ArrowLeft" });
    unmount();
    render(
      <SplitView storageKey="t.split">
        <div>left</div>
        <div>right</div>
      </SplitView>,
    );
    expect(
      screen.getByRole("separator", { name: /resize conversation/i }).getAttribute("aria-valuenow"),
    ).toBe("43");
  });

  it("split view ignores a corrupt stored value", () => {
    window.localStorage.setItem("t.bad", "not-a-number");
    render(
      <SplitView storageKey="t.bad">
        <div>left</div>
        <div>right</div>
      </SplitView>,
    );
    expect(
      screen.getByRole("separator", { name: /resize conversation/i }).getAttribute("aria-valuenow"),
    ).toBe("45");
  });
});
