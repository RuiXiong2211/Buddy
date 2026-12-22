import { act, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { InterviewClock } from "../src/components/InterviewClock";

describe("InterviewClock", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("freezes while paused and triggers wrap-up at 55:00 and time-up at 60:00", () => {
    const { rerender } = render(<InterviewClock initialSeconds={3298} active />);
    expect(screen.getByTestId("interview-clock")).toHaveTextContent("54:58");
    expect(screen.queryByTestId("wrap-up-banner")).not.toBeInTheDocument();

    act(() => {
      vi.advanceTimersByTime(2000);
    });
    expect(screen.getByTestId("interview-clock")).toHaveTextContent("55:00");
    expect(screen.getByTestId("wrap-up-banner")).toHaveTextContent("5 minutes left.");

    rerender(<InterviewClock initialSeconds={3298} active={false} />);
    act(() => {
      vi.advanceTimersByTime(10000);
    });
    expect(screen.getByTestId("interview-clock")).toHaveTextContent("55:00");

    rerender(<InterviewClock initialSeconds={3298} active />);
    act(() => {
      vi.advanceTimersByTime(300000);
    });
    expect(screen.getByTestId("interview-clock")).toHaveTextContent("1:00:00");
    expect(screen.getByTestId("time-up-banner")).toHaveTextContent("Time is up.");

    act(() => {
      vi.advanceTimersByTime(5000);
    });
    expect(screen.getByTestId("interview-clock")).toHaveTextContent("1:00:05");
  });

  it("uses the drill length for the limit and the warning", () => {
    render(<InterviewClock initialSeconds={539} active limitMinutes={10} />);
    expect(screen.getByLabelText("Active time, of 10 minutes")).toHaveTextContent("/ 10 min");
    expect(screen.queryByTestId("wrap-up-banner")).not.toBeInTheDocument();
    act(() => {
      vi.advanceTimersByTime(1000);
    });
    expect(screen.getByTestId("wrap-up-banner")).toHaveTextContent("1 minute left.");
    act(() => {
      vi.advanceTimersByTime(60000);
    });
    expect(screen.getByTestId("time-up-banner")).toBeInTheDocument();
  });
});
