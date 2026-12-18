import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { ApiContext, createMockApi } from "../src/api";
import { AppRoutes } from "../src/App";

describe("product name", () => {
  it("uses Buddy as the document title", () => {
    const html = readFileSync(resolve(__dirname, "../index.html"), "utf8");
    expect(html).toContain("<title>Buddy</title>");
    expect(html).not.toMatch(/voice[ -]agent/i);
  });

  it("shows the Buddy brand and the About line on the home page", async () => {
    render(
      <ApiContext.Provider value={createMockApi({ delayMs: 0, sessions: [] })}>
        <MemoryRouter initialEntries={["/"]}>
          <AppRoutes />
        </MemoryRouter>
      </ApiContext.Provider>,
    );
    expect(screen.getByRole("link", { name: "Buddy" })).toBeInTheDocument();
    expect(screen.queryByText(/voice-agent/i)).not.toBeInTheDocument();
    expect(
      await screen.findByText(/personal experiment in building voice agents that run fully on this Mac/),
    ).toBeInTheDocument();
  });
});
