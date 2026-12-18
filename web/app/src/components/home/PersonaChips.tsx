import { PERSONAS, type PersonaId } from "../../api";
import { PersonaAvatar } from "../PersonaAvatar";

interface PersonaChipsProps {
  persona: PersonaId;
  previewing: PersonaId | null;
  canPreview: boolean;
  onSelect: (id: PersonaId) => void;
  onPreview: (id: PersonaId) => void;
}

export function PersonaChips({
  persona,
  previewing,
  canPreview,
  onSelect,
  onPreview,
}: PersonaChipsProps) {
  return (
    <div className="home-persona-row">
      <span className="dim home-field-label" id="persona-style-label">
        Interviewer style
      </span>
      <div
        className="home-persona-chips"
        role="group"
        aria-labelledby="persona-style-label"
      >
        {PERSONAS.map((item) => {
          const selected = persona === item.id;
          return (
            <div
              key={item.id}
              className={`persona-card home-persona-chip${selected ? " selected" : ""}`}
              data-persona={item.id}
            >
              <button
                type="button"
                className="home-persona-select"
                aria-label={`${item.label}: ${item.description}`}
                aria-pressed={selected}
                title={item.description}
                onClick={() => onSelect(item.id)}
              >
                <PersonaAvatar persona={item.id} size={32} decorative />
                <span className="persona-label">{item.label}</span>
              </button>
              {canPreview && (
                <button
                  type="button"
                  className="home-persona-hear"
                  disabled={previewing !== null}
                  aria-label={`${previewing === item.id ? "Playing" : "Hear"} ${item.label} voice`}
                  onClick={() => onPreview(item.id)}
                >
                  <span aria-hidden="true">{previewing === item.id ? "…" : "▶"}</span>
                  <span className="home-hear-text">
                    {previewing === item.id ? "Playing" : "Hear"}
                  </span>
                </button>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
