import type {
  SessionDetail,
  SessionListItem,
  SystemDesignDetail,
  ToastmastersDetail,
} from "./types";

export const MOCK_SESSIONS: SessionListItem[] = (
  [
    {
      id: "1",
      mode: "toastmasters",
      preset: "tm_standard",
      title: "Why cities need night buses",
      when: "Today, 10:42",
      dur: "07:20",
      durationSeconds: 440,
      status: "ended",
      pill: ["ok", "Opus 14.2 MB"],
      stat: "6:12 speech · 149 wpm · 14 fillers",
      snip: "…a night route runs about four hundred thousand dollars a year, um, which is less than we spend on one underpass…",
    },
    {
      id: "2",
      mode: "system_design",
      title: "Design a link shortener",
      when: "Today, 09:15",
      dur: "41:05",
      durationSeconds: 2465,
      status: "paused",
      resumable: true,
      pill: ["warn", "Paused"],
      stat: "In progress, not scored yet",
      snip: "…I would put a cache in front of the database, like Redis, with a least recently used eviction policy…",
    },
    {
      id: "3",
      mode: "system_design",
      title: "Design a rate limiter",
      when: "Yesterday, 20:30",
      dur: "36:48",
      durationSeconds: 2208,
      status: "ended",
      pill: ["accent", "Compressing…"],
      stat: "Lean hire · weakest: capacity estimates",
      snip: "…token bucket per user, with the counters in Redis and a short TTL so cache eviction cleans up for us…",
    },
    {
      id: "4",
      mode: "toastmasters",
      preset: "tm_topics",
      title: "Table Topics: a place I'd go back to",
      when: "7 Dec, 18:02",
      dur: "01:48",
      durationSeconds: 108,
      status: "ended",
      pill: ["ok", "Opus 1.3 MB"],
      stat: "1:48 speech · 158 wpm · 5 fillers",
      snip: "…the market at six in the morning, when the fish arrives and nobody is talking yet…",
    },
    {
      id: "5",
      mode: "system_design",
      title: "Design a news feed",
      when: "5 Dec, 11:20",
      dur: "52:10",
      durationSeconds: 3130,
      status: "ended",
      pill: ["ok", "Opus 19.8 MB"],
      stat: "Hire · weakest: reliability",
      snip: "…fan out on write for most users, but for accounts with millions of followers we switch to fan out on read…",
    },
    {
      id: "6",
      mode: "toastmasters",
      preset: "tm_standard",
      title: "The best advice I ignored",
      when: "2 Dec, 19:10",
      dur: "06:05",
      durationSeconds: 365,
      status: "ended",
      pill: ["ok", "Opus 11.6 MB"],
      stat: "5:48 speech · 141 wpm · 9 fillers",
      snip: "…my first manager told me to write things down, and I nodded, and I did not, for six years…",
    },
  ] satisfies SessionListItem[]
).map((item) => ({ ...item, isMock: true }));

export const MOCK_TOPICS = {
  system_design: [
    "Design a link shortener",
    "Design a rate limiter",
    "Design a news feed",
    "Design a chat app",
    "Design a notification service",
    "Design a web crawler",
    "Design a key-value store",
    "Design a ride-hailing dispatcher",
    "Design a video streaming service",
    "Design a distributed cache",
    "Design search autocomplete",
    "Design a file sync service",
    "Design a payment system",
    "Design a game leaderboard",
    "Design a ticket booking system",
    "Design a metrics and monitoring system",
    "Design a pastebin",
    "Design an API gateway",
    "Design a unique ID generator",
    "Design a food delivery service",
  ],
  tm_standard: [
    "Why cities need night buses",
    "The best advice I ignored",
    "A skill everyone should learn by thirty",
    "Why we should all write letters",
    "The case for boring technology",
    "What a bad boss taught me",
    "Why you should take the long way home",
    "The meeting that should have been an email",
    "Why curiosity beats talent",
    "A small habit that changed my year",
  ],
  tm_topics: [
    "A place I'd go back to",
    "A rule worth breaking",
    "Your first job",
    "Something you changed your mind about",
    "The best meal you have had",
    "A teacher you remember",
    "If you could live in another decade",
    "A thing you are bad at and enjoy anyway",
    "The last time you got lost",
    "An object you will never throw away",
  ],
};

function buildSystemDesignDetail(session: SessionListItem): SystemDesignDetail {
  return {
    mode: "system_design",
    session,
    dateLabel: session.id === "3" ? "9 Dec 2026, 20:30" : session.when,
    turnCount: 24,
    statusPill:
      session.id === "3"
        ? ["accent", "Compressing to Opus…"]
        : session.pill,
    turns: [
      {
        who: "Agent",
        at: 4,
        kind: "agent",
        text: "Let's design a rate limiter for a public API. Where do you want to start?",
      },
      {
        who: "You",
        at: 14,
        text: "First I want to know who we limit: per user, per IP, or per API key, and whether the limit is global or per endpoint.",
      },
      {
        who: "Agent",
        at: 33,
        kind: "agent",
        text: "Per API key, with a different limit per endpoint. Roughly what traffic are you assuming?",
      },
      {
        who: "You",
        at: 51,
        text: "Say ten thousand requests a second at peak, and a limit of a hundred a minute per key.",
      },
      {
        who: "Agent",
        at: 402,
        kind: "agent cut",
        cut: 2.6,
        text: "Good. Which algorithm, and where does the state live? Remember the counters are hot, so",
        note: "You interrupted at 2.6 s of 6.1 s",
      },
      {
        who: "You",
        at: 409,
        text: "Token bucket, with the counters in Redis and a short TTL so idle keys clean themselves up.",
      },
      {
        who: "Agent",
        at: 428,
        kind: "agent",
        text: "What happens to the limits when Redis restarts?",
      },
      {
        who: "You",
        at: 441,
        text: "I would fail open for a short window and alert, because blocking every customer is worse than a brief overrun.",
      },
    ],
    overallLabel: "Lean hire",
    overallTone: "warn",
    overallSummary: "Strong structure, thin on numbers.",
    axes: [
      {
        name: "Requirements clarity",
        score: 4,
        why: "You asked who is limited and per what before drawing anything.",
      },
      {
        name: "Capacity estimates",
        score: 2,
        why: "Peak rate was stated but storage and Redis memory were never derived.",
      },
      {
        name: "API and data model",
        score: 3,
        why: "Key format was clear. Response headers and error codes were not covered.",
      },
      {
        name: "Scaling and reliability",
        score: 3,
        why: "Fail open was a good call. Sharding the counters was not discussed.",
      },
      {
        name: "Tradeoffs and bottlenecks",
        score: 3,
        why: "Bucket versus sliding window was named but not compared.",
      },
      {
        name: "Communication and structure",
        score: 4,
        why: "Clear order and short answers, with few filler words.",
      },
    ],
    drills: [
      "Before you draw anything, say the daily request count and the peak ratio out loud, then derive storage from it.",
      "Pick one counter design and name its failure mode: what happens to limits when Redis restarts.",
      "Finish by naming the one bottleneck you would measure first.",
    ],
    notes: [
      "Rate limiter",
      "- per user + per IP, 100 req/min",
      "- token bucket in Redis, key = user:{id}",
      "- peak 10k req/s -> ~600k keys hot",
      "- failure: Redis down -> fail open for 30 s?",
      "",
      "TODO: sliding window vs bucket tradeoff",
    ].join("\n"),
    diagramSnapshot: null,
    isMock: true,
  };
}

function buildToastmastersDetail(session: SessionListItem): ToastmastersDetail {
  return {
    mode: "toastmasters",
    session,
    dateLabel: session.id === "1" ? "10 Dec 2026, 10:42" : session.when,
    presetLabel: session.preset === "tm_topics" ? "Table Topics 1 to 2 min" : "Standard 5 to 7 min",
    statusPill:
      session.id === "1"
        ? ["ok", "Compressed to Opus, 14.2 MB"]
        : session.pill,
    timingSource: "nemotron_stream",
    speechDurationLabel: "6:12",
    timingSummary: "You finished 48 seconds before the red light, inside the 5 to 7 minute window.",
    timingWindowPercent: { left: 50, width: 20, marker: 62 },
    timingScaleLabels: [
      { left: 0, text: "0:00" },
      { left: 50, text: "5:00" },
      { left: 70, text: "7:00" },
      { left: 100, text: "10:00" },
    ],
    overallWpm: 149,
    articulationWpm: 163,
    fillerTotal: 14,
    fillerRatePerMin: 2.3,
    longPauseCount: 2,
    wpmBuckets: [128, 134, 130, 138, 141, 145, 150, 152, 158, 166, 172, 170],
    paceSummary:
      "Each point is a 30 second block. Pace climbs steadily. The last 2 minutes average 167 words a minute, 26% faster than the first 2.",
    fillers: [
      { word: "um", count: 6 },
      { word: "uh", count: 5 },
      { word: "you know", count: 2 },
      { word: "like", count: 1 },
    ],
    pauses: [
      { atSeconds: 78, lengthSeconds: 1.6, kind: "long" },
      { atSeconds: 186, lengthSeconds: 1.8, kind: "long" },
      { atSeconds: 279, lengthSeconds: 0.9, kind: "hesitation" },
      { atSeconds: 304, lengthSeconds: 0.8, kind: "hesitation" },
      { atSeconds: 356, lengthSeconds: 0.9, kind: "hesitation" },
    ],
    turns: [
      {
        who: "You",
        at: 2,
        segs: [
          ["t", "Good evening everyone. Picture a cleaner waiting alone at a bus stop at two in the morning,"],
          ["f", "um"],
          ["t", "with no bus for forty minutes."],
        ],
      },
      {
        who: "You",
        at: 41,
        segs: [
          ["t", "Night buses are not a luxury."],
          ["f", "uh"],
          ["t", "They are how the people who keep our city running get home."],
          ["g", 1600],
          ["f", "um"],
          ["t", "In our city, a third of night shift workers have no other way back."],
        ],
      },
      {
        who: "You",
        at: 118,
        segs: [
          ["t", "Here is what it costs. A night route runs about four hundred thousand dollars a year,"],
          ["f", "um"],
          ["t", "which is less than we spend on one underpass."],
          ["g", 1800],
          ["t", "And it pays back in jobs kept."],
        ],
      },
      {
        who: "You",
        at: 236,
        segs: [
          ["t", "Some of you will say nobody rides them."],
          ["f", "you know"],
          ["t", "But ridership follows service, not the other way round."],
          ["f", "uh"],
          ["t", "Cities that doubled frequency saw riders double within a year."],
        ],
      },
      {
        who: "You",
        at: 331,
        segs: [
          ["t", "So I am asking for one thing."],
          ["f", "like"],
          ["t", "a six month trial on three routes."],
          ["g", 900],
          ["t", "Measure it. Then decide. Thank you."],
        ],
      },
      {
        who: "Agent",
        at: 386,
        kind: "agent",
        segs: [
          [
            "t",
            "Commend. You opened with a concrete image, the cleaner at the stop, and it made the case before the argument. Recommend. Your pace rose steadily and you said um six times, mostly at the start of a new point. Commend. You finished inside the window with one clear ask.",
          ],
        ],
      },
      {
        who: "You",
        at: 414,
        segs: [["t", "What was my pace at the start?"]],
      },
      {
        who: "Agent",
        at: 418,
        kind: "agent cut",
        cut: 3.2,
        segs: [
          ["t", "Your first two minutes averaged about"],
          ["r", "one hundred and thirty words a minute, which is comfortable."],
        ],
        note: "You interrupted at 3.2 s of 7.5 s",
      },
    ],
    writtenEval: {
      commend1:
        "The opening works. A single person at a stop at two in the morning gives the audience something to picture before you ask them to agree with anything.",
      recommendations: [
        "Pace climbs from about 128 to 170 words a minute. Slow down before the three statistics in the middle, which is where your longest pauses were also missing.",
        "Six of the fourteen filler words are \"um\", and most open a new point. A one beat silence before each new point would replace them.",
      ],
      commend2:
        "The ending names one action and stops. Finishing at 6:12 left you inside the window without rushing the last paragraph.",
    },
    isMock: true,
  };
}

export function buildMockSessionDetail(session: SessionListItem): SessionDetail {
  return session.mode === "toastmasters"
    ? buildToastmastersDetail(session)
    : buildSystemDesignDetail(session);
}

export function getMockSessionDetail(id: string): SessionDetail | null {
  const session = MOCK_SESSIONS.find((item) => item.id === id);
  if (!session) return null;
  return buildMockSessionDetail(session);
}
