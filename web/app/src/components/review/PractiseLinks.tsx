import { Link } from "react-router-dom";
import type { ScorecardDrill, ToastmastersDetail } from "../../api";
import { DRILL_TITLE_PREFIX, type DrillRequest } from "../../utils/drill";
import { savedAudioSetup } from "../../utils/home-prefs";

interface DrillLinkProps {
  drill: ScorecardDrill;
  persona?: string;
  primary?: boolean;
}

export function DrillLink({ drill, persona, primary = false }: DrillLinkProps) {
  const request: DrillRequest = {
    task: drill.task,
    success: drill.success,
    minutes: drill.minutes,
  };
  return (
    <Link
      className={primary ? "btn primary" : "btn"}
      to="/live/system-design"
      state={{
        topic: `${DRILL_TITLE_PREFIX}${drill.title}`,
        drill: request,
        ...(persona ? { persona } : {}),
        ...savedAudioSetup(),
        autoStart: true,
      }}
    >
      Practise, {drill.minutes} min<span className="sr-only">: {drill.title}</span>
    </Link>
  );
}

export function TryAgainLink({ detail }: { detail: ToastmastersDetail }) {
  return (
    <Link
      className="btn primary big"
      to="/live/toastmasters"
      state={{
        topic: detail.session.title,
        preset: detail.preset,
        timingChimes: detail.timingChimes,
        allowRepeat: true,
        ...savedAudioSetup(),
        autoStart: true,
      }}
    >
      Try it again
    </Link>
  );
}
