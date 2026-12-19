import { useEffect, useState } from "react";
import type { SearchHit, VoiceAgentApi } from "../api";
import type { SessionMode } from "../protocol/messages";
import { errorMessage } from "../utils/errors";

export const SEARCH_DEBOUNCE_MS = 200;

export interface SessionSearchState {
  hits: SearchHit[];
  searching: boolean;
  error: string | null;
}

export function searchHitHref(hit: SearchHit): string {
  const base =
    hit.mode === "toastmasters"
      ? `/review/toastmasters/${hit.session_id}`
      : `/review/system-design/${hit.session_id}`;
  const params = new URLSearchParams();
  if (hit.kind === "utterance" && hit.turn > 0) {
    params.set("turn", String(hit.turn));
    if (hit.at_ms >= 0) {
      params.set("at_ms", String(hit.at_ms));
    }
  } else if (hit.kind === "notes") {
    params.set("tab", "work");
  } else if (hit.kind === "scorecard") {
    params.set("tab", "scorecard");
  } else if (hit.kind === "written_evaluation") {
    params.set("tab", "summary");
  }
  const qs = params.toString();
  return qs ? `${base}?${qs}` : base;
}

export function useSessionSearch(
  api: VoiceAgentApi,
  query: string,
  mode?: SessionMode,
): SessionSearchState {
  const [hits, setHits] = useState<SearchHit[]>([]);
  const [searching, setSearching] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const trimmed = query.trim();
    if (trimmed.length < 2 || !api.searchSessions) {
      setHits([]);
      setSearching(false);
      setError(null);
      return;
    }
    const controller = new AbortController();
    setSearching(true);
    setError(null);
    const timer = setTimeout(() => {
      void api
        .searchSessions?.(trimmed, { mode, limit: 30, signal: controller.signal })
        .then((res) => {
          if (controller.signal.aborted) return;
          setHits(res.hits);
          setSearching(false);
        })
        .catch((err) => {
          if (controller.signal.aborted) return;
          setHits([]);
          setSearching(false);
          setError(errorMessage(err, "Search failed."));
        });
    }, SEARCH_DEBOUNCE_MS);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [api, query, mode]);

  return { hits, searching, error };
}
