interface ReadinessPillProps {
  open: boolean;
  tone: "ok" | "warn" | "bad";
  label: string;
  onToggle: () => void;
}

export function ReadinessPill({ open, tone, label, onToggle }: ReadinessPillProps) {
  return (
    <button
      type="button"
      className={`home-ready-pill ${tone}`}
      aria-expanded={open}
      aria-controls="readiness-details"
      data-testid="readiness-badge"
      onClick={onToggle}
    >
      <span className="home-ready-dot" aria-hidden="true" />
      <span>{label}</span>
      <span className="home-ready-caret" aria-hidden="true">
        {open ? "▴" : "▾"}
      </span>
    </button>
  );
}
