export const DRILL_TITLE_PREFIX = "Drill: ";

export interface DrillRequest {
  task: string;
  success: string;
  minutes: number;
}

export function isDrillTitle(title: string): boolean {
  return title.startsWith(DRILL_TITLE_PREFIX);
}
