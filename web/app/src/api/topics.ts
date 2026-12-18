import type { SessionMode } from "../protocol/messages";
import { MOCK_TOPICS } from "./mock-data";
import { isTopicRepeat } from "./topic-repeat";
import type {
  CheckTopicRequest,
  CheckTopicResponse,
  GenerateTopicRequest,
  GenerateTopicResponse,
  SessionListItem,
  SuggestTopicsRequest,
  SuggestTopicsResponse,
  ToastmastersPreset,
} from "./types";

const CANNED_THEME_BUILDERS: Record<
  "system_design" | ToastmastersPreset,
  Array<(theme: string) => string>
> = {
  system_design: [
    (theme) => `Design a ${theme} service`,
    (theme) => `Design a distributed ${theme} platform`,
    (theme) => `Design a resilient ${theme} system`,
  ],
  tm_standard: [
    (theme) => `Why ${theme} matters more than you think`,
    (theme) => `What ${theme} taught me this year`,
    (theme) => `Rethinking ${theme} from first principles`,
  ],
  tm_topics: [
    (theme) => `Tell us about ${theme}`,
    (theme) => `A memory shaped by ${theme}`,
    (theme) => `Why ${theme} still surprises you`,
  ],
};

function poolKey(
  mode: SessionMode,
  preset?: ToastmastersPreset,
): "system_design" | ToastmastersPreset {
  if (mode === "toastmasters") return preset ?? "tm_standard";
  return "system_design";
}

function findRepeat(
  sessions: SessionListItem[],
  mode: SessionMode,
  topic: string,
): SessionListItem | null {
  for (const session of sessions) {
    if (session.mode !== mode) continue;
    if (isTopicRepeat(topic, session.title)) return session;
  }
  return null;
}

export function checkTopicAgainstSessions(
  req: CheckTopicRequest,
  sessions: SessionListItem[],
): CheckTopicResponse {
  const trimmed = req.topic.trim();
  if (!trimmed) return { ok: true };
  const hit = findRepeat(sessions, req.mode, trimmed);
  if (!hit) return { ok: true };
  return {
    ok: false,
    session_id: hit.id,
    when: hit.when,
    matched_title: hit.title,
  };
}

export function generateTopicAgainstSessions(
  req: GenerateTopicRequest,
  sessions: SessionListItem[],
  random: () => number = Math.random,
): GenerateTopicResponse {
  const kind = poolKey(req.mode, req.preset);
  const theme = req.theme?.trim();
  const suggestion = req.suggestion?.trim();

  if (theme) {
    const builders = CANNED_THEME_BUILDERS[kind];
    for (let attempt = 0; attempt < Math.min(3, builders.length); attempt++) {
      const candidate = builders[attempt](theme);
      if (!findRepeat(sessions, req.mode, candidate)) {
        return { topic: candidate, source: "list" };
      }
    }
    throw new Error("Couldn't write a new topic, try again or type one");
  }

  if (suggestion && !findRepeat(sessions, req.mode, suggestion)) {
    return { topic: suggestion, source: "list" };
  }

  const unused = MOCK_TOPICS[kind].filter((topic) => !findRepeat(sessions, req.mode, topic));
  if (unused.length === 0) {
    throw new Error("Couldn't write a new topic, try again or type one");
  }
  const index = Math.floor(random() * unused.length) % unused.length;
  return { topic: unused[index], source: "list" };
}

export function suggestTopicsAgainstSessions(
  req: SuggestTopicsRequest,
  sessions: SessionListItem[],
  random: () => number = Math.random,
): SuggestTopicsResponse {
  const kind = poolKey(req.mode, req.preset);
  const count = req.count ?? 6;
  const unused = MOCK_TOPICS[kind].filter((topic) => !findRepeat(sessions, req.mode, topic));
  const pool = [...unused];
  for (let i = pool.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1)) % (i + 1);
    const tmp = pool[i];
    pool[i] = pool[j];
    pool[j] = tmp;
  }
  return { topics: pool.slice(0, Math.max(0, count)) };
}
