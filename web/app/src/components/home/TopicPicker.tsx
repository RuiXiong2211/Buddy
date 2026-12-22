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
  return (
    <div className="stack gap-10">
      <label className="dim home-field-label" htmlFor="topic-input">
        {label}
      </label>
      <input
        id="topic-input"
        ref={inputRef}
        type="text"
        autoComplete="off"
        placeholder="Type a topic or a theme"
        aria-invalid={showHint}
        aria-describedby={showHint ? "topic-hint" : undefined}
        value={topic.topic}
        onChange={(event) => {
          topic.typeTopic(event.target.value);
          onEdited();
        }}
      />
      {showHint && (
        <span className="home-inline-msg" id="topic-hint" role="alert">
          Pick or type a topic
        </span>
      )}
      <Suggestions
        topic={topic}
        onPick={(item) => {
          topic.pickTopic(item);
          onEdited();
        }}
      />
      <div className="row gap-8">
        <button
          className="btn"
          type="button"
          disabled={topic.loadingSuggestions}
          onClick={() => topic.reloadSuggestions()}
        >
          {topic.loadingSuggestions ? "Shuffling…" : "Shuffle"}
        </button>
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
    </div>
  );
}

function generateLabel(topic: HomeTopic): string {
  return topic.source === "list" ? "Pick a random topic" : "Write one for me";
}

function Suggestions({ topic, onPick }: { topic: HomeTopic; onPick: (item: string) => void }) {
  if (topic.suggestions.length === 0) {
    if (topic.loadingSuggestions) return null;
    return (
      <div className="faint small">
        No unused suggestions left in the built-in list. Type your own or have one written.
      </div>
    );
  }
  const current = topic.topic.trim();
  return (
    <div className="topic-chips" role="group" aria-label="Suggested topics">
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
