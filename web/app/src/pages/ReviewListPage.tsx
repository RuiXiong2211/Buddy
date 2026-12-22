import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import { ResumeSessionLink } from "../components/ResumeSessionLink";
import { isSessionInProgress, useApi, type SessionListItem } from "../api";
import {
  DeleteSessionConfirm,
  IN_PROGRESS_DELETE_REASON,
} from "../components/DeleteSessionConfirm";
import { SkillsTrend } from "../components/ProgressCharts";
import { MoreMenu } from "../components/review/MoreMenu";
import { ImportSessionButton } from "../components/ImportSessionButton";
import { SnippetHighlight } from "../components/SnippetHighlight";
import { useMountedRef } from "../hooks/useMountedRef";
import { searchHitHref, useSessionSearch } from "../hooks/useSessionSearch";
import type { SessionMode } from "../protocol/messages";
import { errorMessage } from "../utils/errors";
import { changeText, overallChanges, scoredInterviews } from "../utils/progress";

interface ReviewListLocationState {
  deleted?: boolean;
}

const STATUS_DISPLAY_MS = 4000;

function resolveTabMode(pathname: string, hash: string): SessionMode {
  if (
    pathname.endsWith("/toastmasters") ||
    hash === "#toastmasters" ||
    hash === "#/toastmasters"
  ) {
    return "toastmasters";
  }
  return "system_design";
}

export function ReviewListPage() {
  const api = useApi();
  const location = useLocation();
  const locationState = (location.state as ReviewListLocationState | null) ?? null;
  const activeMode = resolveTabMode(location.pathname, location.hash);

  const [sdSessions, setSdSessions] = useState<SessionListItem[]>([]);
  const [tmSessions, setTmSessions] = useState<SessionListItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [confirmingId, setConfirmingId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(() =>
    locationState?.deleted ? "Deleted" : null,
  );

  const mountedRef = useMountedRef();
  const statusTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  function scheduleStatusClear() {
    if (statusTimerRef.current) clearTimeout(statusTimerRef.current);
    statusTimerRef.current = setTimeout(() => {
      statusTimerRef.current = null;
      if (mountedRef.current) setStatusMessage(null);
    }, STATUS_DISPLAY_MS);
  }

  function showDeletedStatus() {
    setStatusMessage("Deleted");
    scheduleStatusClear();
  }

  const loadSessions = useCallback(
    (resetState = true) => {
      if (resetState) {
        setLoading(true);
        setLoadError(null);
      }
      void Promise.all([
        api.listSessions("system_design"),
        api.listSessions("toastmasters"),
      ])
        .then(([sd, tm]) => {
          if (!mountedRef.current) return;
          setSdSessions(sd);
          setTmSessions(tm);
          setLoading(false);
        })
        .catch((err) => {
          if (!mountedRef.current) return;
          setLoading(false);
          setLoadError(errorMessage(err, "Could not load sessions."));
        });
    },
    [api],
  );

  useEffect(() => {
    loadSessions(false);
    return () => {
      if (statusTimerRef.current) clearTimeout(statusTimerRef.current);
    };
  }, [loadSessions]);

  useEffect(() => {
    if (!locationState?.deleted) return;
    showDeletedStatus();
  }, [location.key]);

  useEffect(() => {
    setConfirmingId(null);
    setDeleteError(null);
  }, [activeMode]);

  function openConfirm(sessionId: string) {
    if (deletingId !== null) return;
    setDeleteError(null);
    setConfirmingId((current) => (current === sessionId ? null : sessionId));
  }

  function closeConfirm() {
    if (deletingId !== null) return;
    setConfirmingId(null);
    setDeleteError(null);
  }

  async function handleConfirmDelete(session: SessionListItem) {
    if (deletingId !== null || isSessionInProgress(session.status)) return;
    setDeletingId(session.id);
    setDeleteError(null);
    try {
      await api.deleteSession(session.id);
      if (!mountedRef.current) return;
      setSdSessions((prev) => prev.filter((item) => item.id !== session.id));
      setTmSessions((prev) => prev.filter((item) => item.id !== session.id));
      setConfirmingId(null);
      setDeletingId(null);
      showDeletedStatus();
    } catch (err) {
      if (!mountedRef.current) return;
      setDeletingId(null);
      setDeleteError(errorMessage(err, "Could not delete session."));
    }
  }

  const interviews = scoredInterviews(sdSessions);
  const changes = overallChanges(interviews);
  const rows = activeMode === "toastmasters" ? tmSessions : sdSessions;
  const trimmed = query.trim().toLowerCase();
  const searchState = useSessionSearch(api, query, activeMode);
  const visible = rows.filter(
    (session) =>
      !trimmed || `${session.title} ${session.snip}`.toLowerCase().includes(trimmed),
  );
  const hasScores = rows.some((session) => typeof session.scores?.overall === "number");
  const hitSessionIds = new Set(searchState.hits.map((hit) => hit.session_id));
  const titleOnly =
    trimmed.length >= 2
      ? visible.filter((session) => !hitSessionIds.has(session.id))
      : visible;

  return (
    <main className="wrap stack" style={{ gap: 18 }}>
      <div>
        <div className="row" style={{ gap: 10, flexWrap: "wrap" }}>
          <h1 className="grow">Review</h1>
          <span role="status" aria-live="polite">
            {statusMessage && <span className="pill ok">{statusMessage}</span>}
          </span>
          <ImportSessionButton onImported={() => loadSessions(false)} />
        </div>
        <p className="dim" style={{ marginTop: 6 }}>
          Open a session to see how it went, or resume one you paused.
        </p>
      </div>

      <div className="review-list-bar">
        <nav className="tabs" aria-label="Session type">
          <Link
            to="/review/system-design"
            aria-current={activeMode === "system_design" ? "true" : undefined}
          >
            Interviews <span className="n">{sdSessions.length}</span>
          </Link>
          <Link
            to="/review/toastmasters"
            aria-current={activeMode === "toastmasters" ? "true" : undefined}
          >
            Speeches <span className="n">{tmSessions.length}</span>
          </Link>
        </nav>

        <input
          type="search"
          placeholder="Search titles and transcripts"
          aria-label="Search sessions"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
        />
      </div>

      <div className="review-list-grid">
        <section className="card list" aria-live="polite">
          {loadError ? (
            <div className="banner bad" role="alert" style={{ margin: 16 }}>
              <div className="grow">{loadError}</div>
              <button className="btn" type="button" onClick={() => loadSessions(true)}>
                Retry
              </button>
            </div>
          ) : loading ? (
            <p className="dim" style={{ padding: 16 }}>
              Loading sessions…
            </p>
          ) : searchState.hits.length === 0 && titleOnly.length === 0 ? (
            <EmptyList searching={searchState.searching} searched={Boolean(trimmed)} />
          ) : (
            <>
              {trimmed.length >= 2 &&
                searchState.hits.map((hit, idx) => (
                  <div
                    className="sess-item"
                    key={`hit-${hit.session_id}-${hit.kind}-${hit.turn}-${idx}`}
                    data-testid="search-hit"
                  >
                    <div className="sess-main">
                      <Link className="sess" to={searchHitHref(hit)}>
                        <span className="title">{hit.title}</span>
                        <span className="stat">
                          <SnippetHighlight snippet={hit.snippet} matches={hit.matches} />
                        </span>
                        <span className="meta">
                          {hit.kind === "utterance"
                            ? `${hit.speaker === "user" ? "You" : "Agent"} · Turn ${hit.turn}`
                            : hit.kind.replace("_", " ")}
                        </span>
                        <span className="side">
                          <span className="go">Open match →</span>
                        </span>
                      </Link>
                    </div>
                  </div>
                ))}
              {titleOnly.map((session) => {
              const detailPath =
                activeMode === "toastmasters"
                  ? `/review/toastmasters/${session.id}`
                  : `/review/system-design/${session.id}`;
              const overall = session.scores?.overall;
              const change = changes.get(session.id);
              const inProgress = isSessionInProgress(session.status);
              const isConfirming = confirmingId === session.id;
              const isDeleting = deletingId === session.id;
              return (
                <div className="sess-item" key={session.id}>
                  <div className="sess-main">
                    <Link className={hasScores ? "sess scored" : "sess"} to={detailPath}>
                      {hasScores && (
                        <span className="sess-score">
                          {typeof overall === "number" ? (
                            <>
                              {overall.toFixed(1)}
                              <span className="sr-only"> out of 5</span>
                            </>
                          ) : (
                            <span className="dim" aria-label="Not scored">
                              –
                            </span>
                          )}
                        </span>
                      )}
                      <span className="title">{session.title}</span>
                      <span className="stat">{session.stat}</span>
                      <span className="meta">
                        {session.when} · {session.dur}
                      </span>
                      <span className="side">
                        {session.status !== "ended" && (
                          <span className={`pill ${session.pill[0]} plain`}>{session.pill[1]}</span>
                        )}
                        {change !== undefined && (
                          <span className="sess-change">
                            {change === null ? "First scored" : changeText(change)}
                          </span>
                        )}
                      </span>
                    </Link>
                    <div className="sess-actions">
                      {session.resumable && (
                        <ResumeSessionLink session={session} className="btn">
                          Resume
                        </ResumeSessionLink>
                      )}
                      <MoreMenu about={session.title}>
                        <button
                          className="btn danger"
                          type="button"
                          disabled={inProgress || deletingId !== null}
                          aria-label={`Delete ${session.title}`}
                          title={inProgress ? IN_PROGRESS_DELETE_REASON : undefined}
                          onClick={() => openConfirm(session.id)}
                        >
                          Delete
                        </button>
                      </MoreMenu>
                    </div>
                  </div>
                  {isConfirming && (
                    <DeleteSessionConfirm
                      className="sess-confirm"
                      deleting={isDeleting}
                      error={deleteError}
                      onConfirm={() => void handleConfirmDelete(session)}
                      onCancel={closeConfirm}
                    />
                  )}
                </div>
              );
            })}
            </>
          )}
        </section>
        {activeMode === "system_design" && <SkillsTrend interviews={interviews} />}
      </div>
    </main>
  );
}

function EmptyList({ searching, searched }: { searching: boolean; searched: boolean }) {
  if (searching) return <p className="dim review-list-empty">Searching…</p>;
  if (searched) {
    return (
      <p className="dim review-list-empty">Nothing in this list matches. Try fewer words.</p>
    );
  }
  return (
    <div className="review-list-empty">
      <h2>No sessions yet</h2>
      <p className="dim">Finish one and it shows up here.</p>
      <Link className="btn primary" to="/">
        Start a session
      </Link>
    </div>
  );
}
