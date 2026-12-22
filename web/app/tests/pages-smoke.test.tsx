import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiContext, createMockApi } from "../src/api";
import { AppRoutes } from "../src/App";

function renderRoute(initialEntry: string) {
  const api = createMockApi({ delayMs: 0, random: () => 0 });
  return render(
    <ApiContext.Provider value={api}>
      <MemoryRouter initialEntries={[initialEntry]}>
        <AppRoutes />
      </MemoryRouter>
    </ApiContext.Provider>,
  );
}

describe("all pages render without console errors", () => {
  let errorSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    errorSpy = vi.spyOn(console, "error").mockImplementation(() => undefined);
  });

  afterEach(() => {
    expect(errorSpy).not.toHaveBeenCalled();
    errorSpy.mockRestore();
  });

  it("renders HomePage and blocks repeated topic", async () => {
    const user = userEvent.setup();
    renderRoute("/");

    expect(await screen.findByRole("heading", { name: "What are we practising?" })).toBeInTheDocument();
    const input = screen.getByPlaceholderText("Type a topic or a theme");
    await user.type(input, "Design a link shortener");
    expect(
      await screen.findByText("You already did this on Today, 09:15. Pick a different one."),
    ).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Start session" }));
    expect(screen.getAllByText(/Pick a different one/)).toHaveLength(1);
    expect(input).toHaveFocus();
  });

  it("renders LiveSystemDesignPage", () => {
    renderRoute("/live/system-design");
    expect(screen.getByText("System design interview")).toBeInTheDocument();
    expect(screen.getByTestId("state-pill")).toBeInTheDocument();
    expect(screen.getByTestId("interview-clock")).toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: "Notes" })).toBeInTheDocument();
  });

  it("renders LiveToastmastersPage", async () => {
    const user = userEvent.setup();
    renderRoute("/live/toastmasters");
    expect(screen.getByLabelText("Elapsed time")).toHaveTextContent("00:00");
    await user.click(screen.getByRole("button", { name: "Finish and hear evaluation" }));
    expect(screen.getByRole("heading", { name: "Spoken evaluation" })).toBeInTheDocument();
    expect(screen.queryByText(/2 a\.m\. cleaner/i)).not.toBeInTheDocument();
  });

  it("renders ReviewListPage", async () => {
    renderRoute("/review/system-design");
    expect(await screen.findByRole("heading", { name: "Review" })).toBeInTheDocument();
  });

  it("renders ReviewSystemDesignPage across tabs", async () => {
    const user = userEvent.setup();
    renderRoute("/review/system-design/3");
    expect(await screen.findByRole("heading", { name: "Design a rate limiter" })).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Scorecard" }));
    expect(screen.getByRole("heading", { name: "Six points" })).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Notes and diagram" }));
    expect(screen.getByRole("heading", { name: "Diagram" })).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Image review" }));
    expect(screen.getByRole("heading", { name: "Ask about an image" })).toBeInTheDocument();
  });

  it("renders ReviewToastmastersPage across tabs", async () => {
    const user = userEvent.setup();
    renderRoute("/review/toastmasters/1");
    expect(
      await screen.findByRole("heading", { name: "Why cities need night buses" }),
    ).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Delivery report" }));
    expect(screen.getByRole("heading", { name: "Pace over time" })).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Written evaluation" }));
    expect(screen.getByRole("heading", { name: "Written evaluation" })).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Image review" }));
    expect(screen.getByRole("heading", { name: "Ask about an image" })).toBeInTheDocument();
  });
});
