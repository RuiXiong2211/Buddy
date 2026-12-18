import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { TOASTMASTERS_PRESETS } from "../src/audio/chimes";
import { TimingLight } from "../src/components/TimingLight";
import { signalForElapsed } from "../src/pages/LiveToastmastersPage";

const cfg = TOASTMASTERS_PRESETS.tm_topics;

describe("TimingLight", () => {
  it.each([
    [30, "none", "Before green · keep going", "00:30"],
    [60, "green", "GREEN · in the window", "01:00"],
    [90, "yellow", "YELLOW · start wrapping up", "01:30"],
    [120, "red", "RED · finish now", "02:00"],
    [150, "overtime", "OVERTIME", "02:30"],
  ])("at %is shows %s", (elapsed, signal, words, clock) => {
    expect(signalForElapsed(elapsed, "tm_topics", [])).toBe(signal);
    render(
      <TimingLight
        signal={signalForElapsed(elapsed, "tm_topics", [])}
        elapsedSeconds={elapsed}
        cfg={cfg}
      />,
    );
    expect(screen.getByTestId("timing-card")).toHaveAttribute("data-signal", signal);
    expect(screen.getByTestId("timing-state")).toHaveTextContent(words);
    expect(screen.getByLabelText("Elapsed time")).toHaveTextContent(clock);
    const next = signal === "none" ? "Green at 1:00 · Yellow at 1:30 · Red at 2:00" : "Yellow at 1:30 · Red at 2:00";
    expect(screen.getByText(next)).toBeInTheDocument();
    expect(screen.getByTestId("timing-announce")).toHaveTextContent(words);
  });
});
