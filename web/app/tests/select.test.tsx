import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { describe, expect, it } from "vitest";
import { Select } from "../src/components/Select";

const OPTIONS = [
  { value: "a", label: "Alpha" },
  { value: "b", label: "Bravo" },
  { value: "c", label: "Charlie" },
];

function Harness() {
  const [value, setValue] = useState("a");
  return (
    <>
      <label>
        Pick <Select label="Letter" value={value} options={OPTIONS} onChange={setValue} />
      </label>
      <button type="button">Outside</button>
    </>
  );
}

describe("Select", () => {
  it("opens below the field and picks with the mouse, even inside a label", async () => {
    const user = userEvent.setup();
    render(<Harness />);
    const box = screen.getByRole("combobox", { name: "Letter" });
    expect(box).toHaveAttribute("aria-expanded", "false");
    await user.click(box);
    expect(screen.getByRole("option", { name: "Alpha" })).toHaveAttribute("aria-selected", "true");
    await user.click(screen.getByRole("option", { name: "Charlie" }));
    expect(box).toHaveTextContent("Charlie");
    expect(box).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByRole("listbox")).toBeNull();
  });

  it("works from the keyboard", () => {
    render(<Harness />);
    const box = screen.getByRole("combobox", { name: "Letter" });
    fireEvent.keyDown(box, { key: "ArrowDown" });
    expect(screen.getByRole("listbox")).toBeInTheDocument();
    fireEvent.keyDown(box, { key: "ArrowDown" });
    expect(box.getAttribute("aria-activedescendant")).toBe(
      screen.getByRole("option", { name: "Bravo" }).id,
    );
    fireEvent.keyDown(box, { key: "End" });
    fireEvent.keyDown(box, { key: "Enter" });
    expect(box).toHaveTextContent("Charlie");
    fireEvent.keyDown(box, { key: "Enter" });
    fireEvent.keyDown(box, { key: "Escape" });
    expect(screen.queryByRole("listbox")).toBeNull();
    expect(box).toHaveTextContent("Charlie");
  });

  it("closes when clicking outside", async () => {
    const user = userEvent.setup();
    render(<Harness />);
    await user.click(screen.getByRole("combobox", { name: "Letter" }));
    await user.click(screen.getByRole("button", { name: "Outside" }));
    expect(screen.queryByRole("listbox")).toBeNull();
  });
});
