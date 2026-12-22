import { useEffect, useRef, type KeyboardEvent, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { isSessionInProgress, personaLabel, useApi, type SessionDetail } from "../../api";
import {
  DeleteSessionConfirm,
  IN_PROGRESS_DELETE_REASON,
  useDetailSessionDelete,
} from "../DeleteSessionConfirm";
import { PersonaAvatar } from "../PersonaAvatar";
import { ResumeSessionLink } from "../ResumeSessionLink";
import { MoreMenu } from "./MoreMenu";

export interface ReviewTab<T extends string> {
  id: T;
  label: string;
}

export interface ReviewBack {
  to: string;
  label: string;
}

function BackLink({ back }: { back: ReviewBack }) {
  return (
    <Link to={back.to} className="dim back-link">
      ← {back.label}
    </Link>
  );
}

export function ReviewFallback({
  back,
  loadError,
  onRetry,
}: {
  back: ReviewBack;
  loadError: string | null;
  onRetry: () => void;
}) {
  if (!loadError) {
    return (
      <main className="wrap">
        <p className="dim">Loading session…</p>
      </main>
    );
  }
  return (
    <main className="wrap stack review-header">
      <BackLink back={back} />
      <div className="card row" role="alert">
        <p className="dim grow">{loadError}</p>
        <button className="btn" type="button" onClick={onRetry}>
          Retry
        </button>
      </div>
    </main>
  );
}

interface ReviewHeaderProps {
  detail: SessionDetail;
  back: ReviewBack;
  eyebrow: string;
  personaRole: string;
  children: ReactNode;
}

export function ReviewHeader({ detail, back, eyebrow, personaRole, children }: ReviewHeaderProps) {
  const api = useApi();
  const { session } = detail;
  const inProgress = isSessionInProgress(session.status);
  const sessionDelete = useDetailSessionDelete(session.id, inProgress, back.to);

  return (
    <header className="stack review-header">
      <BackLink back={back} />
      <div className="row">
        <div className="grow review-header-title">
          <div className="row gap-8">
            <div className="eyebrow">{eyebrow}</div>
            {session.persona && (
              <span className="tag persona-badge" data-testid="review-persona">
                <PersonaAvatar persona={session.persona} size={24} decorative />
                <span>
                  {personaRole}: {personaLabel(session.persona)}
                </span>
              </span>
            )}
          </div>
          <h1>{session.title}</h1>
        </div>
        <div className="row header-actions">
          <span className={`pill ${detail.statusPill[0]}`}>{detail.statusPill[1]}</span>
          {session.resumable && (
            <ResumeSessionLink session={session}>Resume this session</ResumeSessionLink>
          )}
          <MoreMenu>
            {!detail.isMock && api.exportSessionUrl && (
              <a className="btn" href={api.exportSessionUrl(session.id)} download="transcript.json">
                Export
              </a>
            )}
            <button
              className="btn danger"
              type="button"
              disabled={inProgress || sessionDelete.deleting}
              title={inProgress ? IN_PROGRESS_DELETE_REASON : undefined}
              onClick={sessionDelete.openConfirm}
            >
              Delete session
            </button>
          </MoreMenu>
        </div>
      </div>
      {sessionDelete.confirming && (
        <DeleteSessionConfirm
          className="header-confirm"
          deleting={sessionDelete.deleting}
          error={sessionDelete.error}
          onConfirm={() => void sessionDelete.confirmDelete()}
          onCancel={sessionDelete.cancelConfirm}
        />
      )}
      {session.resumable && (
        <p className="dim" data-testid="paused-note">
          This session was paused. Resume it to pick up where you stopped, or delete it.
        </p>
      )}
      <div className="dim row review-meta">{children}</div>
    </header>
  );
}

export function resolveTab<T extends string>(
  tabs: Array<ReviewTab<T>>,
  requested: string | null,
  fallback: T,
): T {
  const match = tabs.find((tab) => tab.id === requested);
  return match ? match.id : fallback;
}

const KEY_STEPS = new Map<string, (idx: number, count: number) => number>([
  ["ArrowRight", (idx, count) => (idx + 1) % count],
  ["ArrowLeft", (idx, count) => (idx - 1 + count) % count],
  ["Home", () => 0],
  ["End", (_idx, count) => count - 1],
]);

interface ReviewTabsProps<T extends string> {
  tabs: Array<ReviewTab<T>>;
  active: T;
  onSelect: (id: T) => void;
}

export function ReviewTabs<T extends string>({ tabs, active, onSelect }: ReviewTabsProps<T>) {
  const navRef = useRef<HTMLElement | null>(null);
  const prevActiveRef = useRef(active);

  useEffect(() => {
    if (prevActiveRef.current === active) return;
    prevActiveRef.current = active;
    navRef.current
      ?.querySelector<HTMLButtonElement>('[role="tab"][aria-selected="true"]')
      ?.scrollIntoView?.({ inline: "nearest", block: "nearest", behavior: "smooth" });
  }, [active]);

  function handleKeyDown(event: KeyboardEvent<HTMLElement>) {
    const idx = tabs.findIndex((tab) => tab.id === active);
    const step = KEY_STEPS.get(event.key);
    if (idx < 0 || !step) return;
    event.preventDefault();
    const nextIdx = step(idx, tabs.length);
    onSelect(tabs[nextIdx].id);
    event.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]')[nextIdx]?.focus();
  }

  return (
    <div className="tabs-scroll review-tabs">
      <nav
        ref={navRef}
        className="tabs"
        role="tablist"
        aria-label="Review sections"
        onKeyDown={handleKeyDown}
      >
        {tabs.map((tab) => (
          <button
            key={tab.id}
            type="button"
            role="tab"
            aria-selected={active === tab.id}
            onClick={() => onSelect(tab.id)}
          >
            {tab.label}
          </button>
        ))}
      </nav>
    </div>
  );
}
