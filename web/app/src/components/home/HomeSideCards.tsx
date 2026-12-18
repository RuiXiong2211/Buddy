import { useEffect, useState } from "react";
import { useApi, type ScorecardDrill, type SessionListItem } from "../../api";
import { ResumeSessionLink } from "../ResumeSessionLink";
import { AXIS_LABELS } from "../ScorecardPanel";

function byRecent(a: SessionListItem, b: SessionListItem): number {
  return (b.startedAt ?? "").localeCompare(a.startedAt ?? "");
}

export function pickResumable(sessions: SessionListItem[]): SessionListItem | undefined {
  return sessions.filter((s) => s.resumable).sort(byRecent)[0];
}

const DRILL_LOOKBACK = 3;

export function pickDrillSources(sessions: SessionListItem[]): SessionListItem[] {
  return sessions
    .filter((s) => s.mode === "system_design" && s.status === "ended")
    .sort(byRecent)
    .slice(0, DRILL_LOOKBACK);
}

function ResumeCard({ session }: { session: SessionListItem }) {
  const modeLabel = session.mode === "toastmasters" ? "Toastmasters" : "System design";
  return (
    <section className="card home-side-card" aria-labelledby="resume-h">
      <h2 id="resume-h">Pick up where you left off</h2>
      <div className="home-resume-row">
        <div className="grow">
          <div className="home-side-title">{session.title}</div>
          <div className="faint mono home-side-meta">
            {modeLabel} · {session.pill[1]} · {session.dur} · {session.when}
          </div>
        </div>
        <ResumeSessionLink session={session} />
      </div>
    </section>
  );
}

function NextDrillCard({ sources }: { sources: SessionListItem[] }) {
  const api = useApi();
  const [drill, setDrill] = useState<ScorecardDrill | null>(null);
  const sourceKey = sources.map((s) => s.id).join(",");

  useEffect(() => {
    let live = true;
    setDrill(null);
    const find = async () => {
      for (const id of sourceKey.split(",")) {
        const detail = await api.getSession(id);
        const first = detail?.mode === "system_design" ? detail.scorecard?.drills?.[0] : undefined;
        if (first) return first;
      }
      return null;
    };
    find()
      .then((found) => {
        if (live) setDrill(found);
      })
      .catch(() => undefined);
    return () => {
      live = false;
    };
  }, [api, sourceKey]);

  if (!drill) return null;
  return (
    <section className="card home-side-card" aria-labelledby="drill-h">
      <h2 id="drill-h">
        Next drill <span className="faint home-h-sub">from your last scorecard</span>
      </h2>
      <div className="home-drill">
        <div className="home-side-title">
          {AXIS_LABELS[drill.axis] ?? drill.axis} · {drill.title}
        </div>
        <p>
          {drill.task} <span className="dim">{drill.minutes} min</span>
        </p>
      </div>
    </section>
  );
}

export function HomeSideCards({ sessions }: { sessions: SessionListItem[] }) {
  const resumable = pickResumable(sessions);
  const drillSources = pickDrillSources(sessions);
  if (!resumable && drillSources.length === 0) return null;
  return (
    <aside className="home-side" aria-label="Continue practising">
      {resumable && <ResumeCard session={resumable} />}
      {drillSources.length > 0 && <NextDrillCard sources={drillSources} />}
    </aside>
  );
}
