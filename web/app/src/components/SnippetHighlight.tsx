import { Fragment, type ReactNode } from "react";
import type { SearchMatchSpan } from "../api";

export interface SnippetHighlightProps {
  snippet: string;
  matches: SearchMatchSpan[];
}

export function SnippetHighlight({ snippet, matches }: SnippetHighlightProps) {
  if (!snippet || matches.length === 0) {
    return <>{snippet}</>;
  }
  const sorted = [...matches]
    .filter((m) => m.end > m.start && m.start < snippet.length && m.end > 0)
    .sort((a, b) => a.start - b.start);
  if (sorted.length === 0) {
    return <>{snippet}</>;
  }
  const parts: ReactNode[] = [];
  let cursor = 0;
  for (let i = 0; i < sorted.length; i += 1) {
    const start = Math.max(cursor, Math.min(sorted[i].start, snippet.length));
    const end = Math.max(start, Math.min(sorted[i].end, snippet.length));
    if (start > cursor) {
      parts.push(<Fragment key={`t-${i}`}>{snippet.slice(cursor, start)}</Fragment>);
    }
    if (end > start) {
      parts.push(<mark key={`m-${i}`}>{snippet.slice(start, end)}</mark>);
    }
    cursor = end;
  }
  if (cursor < snippet.length) {
    parts.push(<Fragment key="t-end">{snippet.slice(cursor)}</Fragment>);
  }
  return <>{parts}</>;
}
