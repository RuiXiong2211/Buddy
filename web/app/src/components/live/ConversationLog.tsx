import { useEffect, useRef } from "react";
import type { PersonaId } from "../../api/personas";
import type { SmoothRevealSnapshot as SmoothReveal } from "../../hooks/useSmoothReveal";
import type { SessionSnapshot } from "../../protocol/session-client";
import { formatClock } from "../../utils/format";
import { PersonaAvatar } from "../PersonaAvatar";

const PIN_THRESHOLD_PX = 48;

type TranscriptEntry = SessionSnapshot["transcript"][number];

interface ConversationLogProps {
  session: SessionSnapshot;
  persona: PersonaId;
  agentReveal: SmoothReveal;
  emptyMessage: string;
}

export function ConversationLog({
  session,
  persona,
  agentReveal,
  emptyMessage,
}: ConversationLogProps) {
  const logRef = useRef<HTMLDivElement | null>(null);
  const pinnedRef = useRef(true);
  const { transcript, partial, state } = session;
  const isSpeaking = state === "active_speaking";
  const isThinking = state === "active_thinking";

  useEffect(() => {
    const node = logRef.current;
    if (!node || !pinnedRef.current) return;
    const rafId = window.requestAnimationFrame(() => {
      if (pinnedRef.current) node.scrollTop = node.scrollHeight;
    });
    return () => window.cancelAnimationFrame(rafId);
  }, [transcript, partial, state, agentReveal.fullText]);

  function handleScroll() {
    const node = logRef.current;
    if (!node) return;
    pinnedRef.current = node.scrollHeight - node.scrollTop - node.clientHeight < PIN_THRESHOLD_PX;
  }

  return (
    <div
      className="log"
      ref={logRef}
      onScroll={handleScroll}
      role="log"
      aria-live="polite"
      aria-label="Transcript"
      tabIndex={0}
    >
      {transcript.length === 0 && !partial && !isThinking && (
        <p className="dim empty-note">{emptyMessage}</p>
      )}

      {transcript.map((turn, idx) => (
        <FinalTurn
          key={turn.id}
          turn={turn}
          persona={persona}
          latest={idx === transcript.length - 1}
          speaking={isSpeaking && !partial}
        />
      ))}

      {partial && (
        <PartialTurn
          session={session}
          persona={persona}
          agentReveal={agentReveal}
          speaking={isSpeaking}
        />
      )}

      {isThinking && (
        <div className="turn agent has-avatar" data-testid="live-thinking">
          <div className="who">Agent</div>
          <div className="turn-avatar">
            <PersonaAvatar persona={persona} size={32} />
          </div>
          <div className="body">
            <span className="dots">
              <span />
              <span />
              <span />
            </span>
          </div>
        </div>
      )}
    </div>
  );
}

interface FinalTurnProps {
  turn: TranscriptEntry;
  persona: PersonaId;
  latest: boolean;
  speaking: boolean;
}

function FinalTurn({ turn, persona, latest, speaking }: FinalTurnProps) {
  const isAgent = turn.speaker === "agent";
  const interrupted = turn.status === "interrupted";
  const latestFinalAgent = isAgent && turn.status === "final" && latest;
  const classes = [
    "turn",
    isAgent ? "agent has-avatar" : "",
    interrupted ? "cut" : "",
    latestFinalAgent ? "final-snap" : "",
  ];
  const heard =
    turn.playedMs !== undefined ? `, you heard ${(turn.playedMs / 1000).toFixed(1)} s` : "";

  return (
    <div className={classes.filter(Boolean).join(" ")}>
      <div className="who">{isAgent ? "Agent" : "You"}</div>
      {isAgent && (
        <div className="turn-avatar">
          <PersonaAvatar persona={persona} size={32} speaking={speaking && latestFinalAgent} />
        </div>
      )}
      <div className="body">{turn.text}</div>
      <div className="time">{formatClock(turn.sessionStartMs / 1000)}</div>
      {interrupted && (
        <div className="meta">
          <span className="pill warn plain">Interrupted{heard}</span>
        </div>
      )}
    </div>
  );
}

interface PartialTurnProps {
  session: SessionSnapshot;
  persona: PersonaId;
  agentReveal: SmoothReveal;
  speaking: boolean;
}

function PartialTurn({ session, persona, agentReveal, speaking }: PartialTurnProps) {
  const isAgent = session.partial?.speaker === "agent";
  return (
    <div
      className={`turn partial${isAgent ? " agent has-avatar" : ""}`}
      data-testid="live-partial"
    >
      <div className="who">{isAgent ? "Agent" : "You"}</div>
      {isAgent && (
        <div className="turn-avatar">
          <PersonaAvatar persona={persona} size={32} speaking={speaking} />
        </div>
      )}
      <div className="body">
        {isAgent ? (
          <RevealText reveal={agentReveal} />
        ) : (
          <>
            {session.partial?.text}
            {session.state === "active_listening" && <span className="caret" />}
          </>
        )}
      </div>
      <div className="time">live</div>
      <div className="meta">
        <span className="tag">Partial</span>
      </div>
    </div>
  );
}

export function RevealText({ reveal }: { reveal: SmoothReveal }) {
  return (
    <>
      {reveal.settledText}
      {reveal.newestWord && <span className="reveal-word">{reveal.newestWord}</span>}
      {reveal.isRevealing && <span className="agent-caret" aria-hidden="true" />}
    </>
  );
}
