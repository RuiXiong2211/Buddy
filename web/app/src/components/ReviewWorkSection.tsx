import { Suspense, lazy, useState } from "react";

const LazyTldrawCanvas = lazy(() => import("./TldrawCanvas"));

export function SampleDiagramSvg() {
  return (
    <div className="snap">
      <svg
        viewBox="0 0 640 260"
        role="img"
        aria-label="Client to API gateway to rate limiter service, with Redis counters beside it, then the backend service"
      >
        <defs>
          <marker
            id="sd-arrow"
            viewBox="0 0 10 10"
            refX="9"
            refY="5"
            markerWidth="7"
            markerHeight="7"
            orient="auto"
          >
            <path className="ah" d="M0 0L10 5L0 10z" />
          </marker>
        </defs>
        <path className="edge" d="M110 130H170" markerEnd="url(#sd-arrow)" />
        <path className="edge" d="M290 130H350" markerEnd="url(#sd-arrow)" />
        <path className="edge" d="M470 130H530" markerEnd="url(#sd-arrow)" />
        <path className="edge" d="M410 100V60" markerEnd="url(#sd-arrow)" />
        <rect className="nd" x="20" y="108" width="90" height="44" rx="6" />
        <text x="65" y="135" textAnchor="middle">
          Client
        </text>
        <rect className="nd" x="170" y="108" width="120" height="44" rx="6" />
        <text x="230" y="135" textAnchor="middle">
          API gateway
        </text>
        <rect className="nd" x="350" y="108" width="120" height="44" rx="6" />
        <text x="410" y="131" textAnchor="middle">
          Rate limiter
        </text>
        <text className="sub" x="410" y="144" textAnchor="middle">
          token bucket
        </text>
        <rect className="nd" x="530" y="108" width="90" height="44" rx="6" />
        <text x="575" y="135" textAnchor="middle">
          Backend
        </text>
        <rect className="nd" x="350" y="16" width="120" height="44" rx="22" />
        <text x="410" y="43" textAnchor="middle">
          Redis counters
        </text>
        <text x="145" y="214" className="sub">
          ~10k req/s peak, limit 100 req/min per user
        </text>
      </svg>
    </div>
  );
}

export interface ReviewWorkSectionProps {
  notes: string;
  diagramSnapshot: unknown | null;
  diagramPngUrl?: string | null;
  isMock?: boolean;
}

export function ReviewWorkSection({
  notes,
  diagramSnapshot,
  diagramPngUrl,
  isMock = false,
}: ReviewWorkSectionProps) {
  const [showInteractive, setShowInteractive] = useState(false);
  const hasPng = Boolean(diagramPngUrl);

  return (
    <section className="stack" style={{ marginTop: 16 }}>
      <div className="card stack">
        <div className="row">
          <h2>Diagram</h2>
          {hasPng && diagramSnapshot ? (
            <button
              className="btn"
              type="button"
              style={{ marginLeft: "auto" }}
              onClick={() => setShowInteractive((prev) => !prev)}
            >
              {showInteractive ? "Show PNG" : "Open interactive snapshot"}
            </button>
          ) : (
            <span className="faint" style={{ fontSize: "0.8125rem", marginLeft: "auto" }}>
              Saved with the session on this computer.
            </span>
          )}
        </div>
        {hasPng && !showInteractive ? (
          <img
            src={diagramPngUrl ?? ""}
            alt="Saved session diagram"
            style={{
              maxWidth: "100%",
              height: "auto",
              background: "#ffffff",
              borderRadius: 6,
            }}
          />
        ) : diagramSnapshot ? (
          <Suspense
            fallback={
              <div
                className="whiteboard-shell readonly"
                style={{ display: "grid", placeItems: "center" }}
              >
                <span className="dim">Loading diagram snapshot…</span>
              </div>
            }
          >
            <LazyTldrawCanvas initialSnapshot={diagramSnapshot} readOnly />
          </Suspense>
        ) : isMock ? (
          <SampleDiagramSvg />
        ) : (
          <p className="dim">No diagram saved for this session.</p>
        )}
      </div>

      <div className="card stack">
        <div className="row">
          <h2>Notes</h2>
          <span className="tag">Plain text</span>
        </div>
        {notes ? (
          <pre className="notes">{notes}</pre>
        ) : (
          <p className="dim">No notes saved for this session.</p>
        )}
      </div>
    </section>
  );
}
