import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { ApiContext, createMockApi } from "../src/api";
import { AppRoutes } from "../src/App";

describe("ReviewListPage tabs and links", () => {
  it("renders system design and toastmasters tabs with session links and search", async () => {
    const user = userEvent.setup();
    const api = createMockApi({ delayMs: 0 });

    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/review/system-design"]}>
          <AppRoutes />
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    const rateLimiter = await screen.findByText("Design a rate limiter");
    expect(rateLimiter.closest("a")).toHaveAttribute("href", "/review/system-design/3");
    expect(screen.queryByText("Why cities need night buses")).not.toBeInTheDocument();

    const tmTab = screen.getByRole("link", { name: /Toastmasters 3/i });
    await user.click(tmTab);

    const nightBuses = await screen.findByText("Why cities need night buses");
    expect(nightBuses.closest("a")).toHaveAttribute("href", "/review/toastmasters/1");
    expect(screen.queryByText("Design a rate limiter")).not.toBeInTheDocument();

    const search = screen.getByRole("searchbox", { name: "Search sessions" });
    await user.type(search, "fish");
    expect(screen.getByText("Table Topics: a place I'd go back to")).toBeInTheDocument();
    expect(screen.queryByText("Why cities need night buses")).not.toBeInTheDocument();
  });

  it("supports direct #toastmasters route alias", async () => {
    const api = createMockApi({ delayMs: 0 });

    render(
      <ApiContext.Provider value={api}>
        <MemoryRouter initialEntries={["/toastmasters"]}>
          <AppRoutes />
        </MemoryRouter>
      </ApiContext.Provider>,
    );

    expect(await screen.findByText("Why cities need night buses")).toBeInTheDocument();
  });
});
