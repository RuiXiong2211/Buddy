import type { KeyboardEvent, ReactNode } from "react";
import type { TurnAudioSpan } from "../../api";
import type { ReviewTranscript } from "../../hooks/useReviewSession";
import { formatClock } from "../../utils/format";
import { PersonaAvatar } from "../PersonaAvatar";
import { TurnSeekButton } from "../SessionAudioPlayer";

export interface TranscriptTurn extends TurnAudioSpan {
  who: "You" | "Agent";
  at: number;
  kind?: "agent" | "agent cut";
  cut?: number;
  note?: string;
}

export interface MockPlayback {
  pos: number;
  seek: (seconds: number) => void;
}

interface TranscriptCardProps<T extends TranscriptTurn> {
  turns: T[];
  persona?: string;
  query: string;
  onQueryChange: (query: string) => void;
  matches: (turn: T, needle: string) => boolean;
  renderBody: (turn: T) => ReactNode;
  transcript: ReviewTranscript<T>;
  showTurnNumber?: boolean;
  mock?: MockPlayback;
}

export function TranscriptCard<T extends TranscriptTurn>({
  turns,
  persona,
  query,
  onQueryChange,
  matches,
  renderBody,
  transcript,
  showTurnNumber = false,
  mock,
}: TranscriptCardProps<T>) {
  const needle = query.trim().toLowerCase();
  const shown = turns
    .map((turn, idx) => ({ turn, turnNumber: idx + 1 }))
    .filter(({ turn }) => !needle || matches(turn, needle));
  const mockActiveAt = mock
    ? shown.reduce((latest, { turn }) => (turn.at <= mock.pos ? turn.at : latest), -1)
    : -1;

  return (
    <section className="card">
      <div className="row transcript-search">
        <input
          type="search"
          className="grow"
          placeholder="Search this session"
          aria-label="Search this session"
          value={query}
          onChange={(event) => onQueryChange(event.target.value)}
        />
        {needle && (
          <span className="dim small">
            {shown.length} of {turns.length} turns
          </span>
        )}
      </div>
      <div>
        {turns.length === 0 && (
          <p className="dim empty-note">No spoken turns were recorded in this session.</p>
        )}
        {turns.length > 0 && shown.length === 0 && (
          <p className="dim empty-note">Nothing in this session matches that.</p>
        )}
        {shown.map(({ turn, turnNumber }) => (
          <TranscriptRow
            key={`${turn.at}-${turnNumber}`}
            turn={turn}
            turnNumber={turnNumber}
            persona={persona}
            transcript={transcript}
            showTurnNumber={showTurnNumber}
            mock={mock}
            mockActive={turn.at === mockActiveAt}
          >
            {renderBody(turn)}
          </TranscriptRow>
        ))}
      </div>
    </section>
  );
}

function isAgentTurn(turn: TranscriptTurn): boolean {
  return turn.kind?.split(" ").includes("agent") ?? false;
}

interface TranscriptRowProps<T extends TranscriptTurn> {
  turn: T;
  turnNumber: number;
  persona?: string;
  transcript: ReviewTranscript<T>;
  showTurnNumber: boolean;
  mock?: MockPlayback;
  mockActive: boolean;
  children: ReactNode;
}

function TranscriptRow<T extends TranscriptTurn>({
  turn,
  turnNumber,
  persona,
  transcript,
  showTurnNumber,
  mock,
  mockActive,
  children,
}: TranscriptRowProps<T>) {
  const { audio } = transcript;
  const showAvatar = Boolean(persona && isAgentTurn(turn));
  const seekable = audio.isSeekable(turn);
  const now =
    (mock ? mockActive : audio.activeTurn === turn) || transcript.highlightedTurn === turnNumber;
  const classes = [
    "turn",
    mock ? "clickable" : "",
    turn.kind ?? "",
    showAvatar ? "has-avatar" : "",
    now ? "now" : "",
  ];
  const clock = formatClock(turn.audioStart ?? 0);
  const play = () => audio.playTurn(turn);
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key === "Enter" || event.key === " ") mock?.seek(turn.at);
  };

  return (
    <div
      data-turn-number={turnNumber}
      ref={transcript.rowRef(turn, turnNumber)}
      className={classes.filter(Boolean).join(" ")}
      tabIndex={mock ? 0 : undefined}
      onClick={mock ? () => mock.seek(turn.at) : undefined}
      onKeyDown={mock ? onKeyDown : undefined}
    >
      <div className="who">
        {seekable ? (
          <TurnSeekButton label={`Play ${turn.who} turn from ${clock}`} onPlay={play}>
            {turn.who}
          </TurnSeekButton>
        ) : (
          turn.who
        )}
        {showTurnNumber && <span className="faint mono turn-num">Turn {turnNumber}</span>}
      </div>
      {showAvatar && persona && (
        <div className="turn-avatar">
          <PersonaAvatar persona={persona} size={32} />
        </div>
      )}
      <div className="body">{children}</div>
      <div className="time">
        {seekable ? (
          <TurnSeekButton label={`Play from ${clock}`} onPlay={play}>
            {formatClock(turn.audioStart ?? turn.at)}
          </TurnSeekButton>
        ) : (
          formatClock(turn.at)
        )}
      </div>
      {turn.note && (
        <div className="meta">
          <span className="pill warn plain">{turn.note}</span>
        </div>
      )}
    </div>
  );
}
