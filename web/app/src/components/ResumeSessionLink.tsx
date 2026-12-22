import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import type { SessionListItem } from "../api";
import { savedAudioSetup } from "../utils/home-prefs";

export function liveResumePath(session: Pick<SessionListItem, "mode">): string {
  return session.mode === "toastmasters" ? "/live/toastmasters" : "/live/system-design";
}

interface ResumeSessionLinkProps {
  session: SessionListItem;
  className?: string;
  children?: ReactNode;
}

export function ResumeSessionLink({ session, className, children }: ResumeSessionLinkProps) {
  return (
    <Link
      className={className ?? "btn primary"}
      to={liveResumePath(session)}
      state={{
        sessionId: session.id,
        topic: session.title,
        ...(session.persona ? { persona: session.persona } : {}),
        ...savedAudioSetup(),
        autoStart: true,
      }}
    >
      {children ?? "Resume"}
    </Link>
  );
}
