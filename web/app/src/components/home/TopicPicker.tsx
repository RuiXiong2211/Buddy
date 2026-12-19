import type { RefObject } from "react";
import type { HomeTopic } from "../../hooks/useHomeTopic";

interface TopicPickerProps {
  label: string;
  topic: HomeTopic;
  inputRef: RefObject<HTMLInputElement | null>;
  showHint: boolean;
  onEdited: () => void;
}

export function TopicPicker({ label, topic, inputRef, showHint, onEdited }: TopicPickerProps) {
  function choose(next: string) {
    topic.changeTopic(next);
    onEdited();
  }

  return (
    <>
      <div className="stack gap-6">
        <label className="dim home-field-label" htmlFor="topic-input">
          {label}
        </label>
        <input
          id="topic-input"
          ref={inputRef}
          type="text"
          autoComplete="off"
          placeholder="Type your own, or generate one"
          aria-invalid={showHint}
          aria-describedby={showHint ? "topic-hint" : undefined}
          value={topic.topic}
          onChange={(event) => choose(event.target.value)}
        />
        {showHint && (
          <span className="home-inline-msg" id="topic-hint" role="alert">
            Pick or type a topic
          </span>
        )}
      </div>

      <div className="topic-suggestions stack gap-8">
        <div className="row gap-10">
          <span className="dim home-field-label" id="pick-one-label">
            Pick one
          </span>
          <button
            className="btn topic-shuffle-btn"
            type="button"
            disabled={topic.loadingSuggestions}
            onClick={() => topic.reloadSuggestions()}
          >
            {topic.loadingSuggestions ? "Shuffling…" : "Shuffle"}
          </button>
        </div>
        <Suggestions topic={topic} onPick={choose} />
      </div>

      <div className="row">
        <input
          type="text"
          className="grow home-theme-input"
          autoComplete="off"
          aria-label="Theme for the generated topic (optional)"
          placeholder="Optional theme (e.g. caching)"
          value={topic.theme}
          onChange={(event) => topic.setTheme(event.target.value)}
        />
        <button
          className="btn topic-generate-btn"
          type="button"
          disabled={topic.generating}
          onClick={() => void topic.generate()}
        >
          {topic.generating && <span className="btn-spinner" aria-hidden="true" />}
          {topic.generating ? "Writing a topic…" : generateLabel(topic)}
        </button>
      </div>
    </>
  );
}

function generateLabel(topic: HomeTopic): string {
  return topic.source === "list" ? "Pick a random topic" : "Generate with the local model";
}

function Suggestions({ topic, onPick }: { topic: HomeTopic; onPick: (item: string) => void }) {
  if (topic.suggestions.length === 0) {
    if (topic.loadingSuggestions) return null;
    return (
      <div className="faint small">
        No unused suggestions left in the built-in list. Type your own or generate one.
      </div>
    );
  }
  const current = topic.topic.trim();
  return (
    <div className="topic-chips" role="group" aria-labelledby="pick-one-label">
      {topic.suggestions.map((item) => (
        <button
          key={item}
          type="button"
          className="topic-chip"
          aria-pressed={current === item}
          onClick={() => onPick(item)}
        >
          {item}
        </button>
      ))}
    </div>
  );
}
