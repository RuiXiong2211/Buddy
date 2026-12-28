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
        className={`home-persona-chips${previewing ? " previewing" : ""}`}
        role="group"
        aria-labelledby="persona-style-label"
      >
        {PERSONAS.map((item) => {
          const selected = persona === item.id;
          const playing = previewing === item.id;
          return (
            <div
              key={item.id}
              className={`persona-card home-persona-chip${selected ? " selected" : ""}${playing ? " playing" : ""}`}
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
                  aria-label={
                    playing ? `Playing ${item.label} voice, click to stop` : `Hear ${item.label} voice`
                  }
                  title={playing ? "Stop" : undefined}
                  onClick={() => onPreview(item.id)}
                >
                  <span aria-hidden="true">{playing ? "■" : "▶"}</span>
                  <span className="home-hear-text">{playing ? "Playing" : "Hear"}</span>
                </button>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
