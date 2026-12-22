import type { ScorecardAxisId, SessionListItem } from "../api";
import { isDrillTitle } from "./drill";

export const TREND_LENGTH = 4;

export interface ScoredInterview {
  id: string;
  title: string;
  when: string;
  overall: number;
  axes: Partial<Record<ScorecardAxisId, number | null>>;
}

export function scoredInterviews(sessions: SessionListItem[]): ScoredInterview[] {
  return sessions
    .filter((session) => session.mode === "system_design" && !isDrillTitle(session.title))
    .sort((a, b) => (a.startedAt ?? "").localeCompare(b.startedAt ?? ""))
    .flatMap(({ id, title, when, scores }) =>
      typeof scores?.overall === "number"
        ? [{ id, title, when, overall: scores.overall, axes: scores.axes }]
        : [],
    );
}

export function overallChanges(interviews: ScoredInterview[]): Map<string, number | null> {
  return new Map(
    interviews.map((item, idx) => [
      item.id,
      idx === 0 ? null : item.overall - interviews[idx - 1].overall,
    ]),
  );
}

export function changeText(change: number): string {
  const size = Math.round(Math.abs(change) * 10) / 10;
  if (size === 0) return "± 0 vs last";
  return `${change > 0 ? "▲" : "▼"} ${size} vs last`;
}
