import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  HttpApi,
  createMockApi,
  isTopicRepeat,
  jaccardSimilarity,
  normalizeTopic,
  topicWordSet,
} from "../src/api";
import { checkTopicAgainstSessions } from "../src/api/topics";

interface TopicFixtures {
  normalize_cases: Array<{ input: string; expected: string }>;
  repeat_cases: Array<{
    name: string;
    candidate: string;
    existing: string;
    expected: boolean;
  }>;
  mode_isolation_cases: Array<{
    name: string;
    used: Array<{ mode: "system_design" | "toastmasters"; title: string }>;
    query_mode: "system_design" | "toastmasters";
    query_topic: string;
    expected_repeat: boolean;
  }>;
}

const FIXTURES_PATH = path.resolve(__dirname, "../../../tests/fixtures/topic_cases.json");
const FIXTURES = JSON.parse(fs.readFileSync(FIXTURES_PATH, "utf-8")) as TopicFixtures;

describe("topic repeat rules (shared fixtures) and APIs", () => {
  it("matches all shared normalize and repeat fixtures", () => {
    for (const c of FIXTURES.normalize_cases) {
      expect(normalizeTopic(c.input)).toBe(c.expected);
    }
    for (const c of FIXTURES.repeat_cases) {
      expect(isTopicRepeat(c.candidate, c.existing), c.name).toBe(c.expected);
    }
    const a = topicWordSet(normalizeTopic("Design a fast distributed cache"));
    const b = topicWordSet(normalizeTopic("Design a fast distributed store"));
    expect(jaccardSimilarity(a, b)).toBeCloseTo(4 / 6, 4);
  });

  it("matches all shared mode isolation fixtures", () => {
    for (const c of FIXTURES.mode_isolation_cases) {
      const sessions = c.used.map((item, idx) => ({
        id: `s-${idx}`,
        mode: item.mode,
        title: item.title,
        when: "Today, 10:00",
        dur: "10:00",
        durationSeconds: 600,
        status: "ended" as const,
        pill: ["ok", "Ended"] as ["ok", string],
        stat: "",
        snip: "",
      }));
      const res = checkTopicAgainstSessions(
        { mode: c.query_mode, topic: c.query_topic },
        sessions,
      );
      expect(!res.ok, c.name).toBe(c.expected_repeat);
    }
  });

  it("blocks exact, punctuation-only, reordered, and >=80% word overlap repeats in MockApi", async () => {
    const api = createMockApi({
      delayMs: 0,
      sessions: [
        {
          id: "10",
          mode: "system_design",
          title: "Design a distributed rate limiter",
          when: "Today, 09:15",
          dur: "40:00",
          durationSeconds: 2400,
          status: "ended",
          pill: ["ok", "Opus"],
          stat: "Hire",
          snip: "",
        },
        {
          id: "11",
          mode: "toastmasters",
          preset: "tm_topics",
          title: "Table Topics: a place I'd go back to",
          when: "7 Dec, 18:02",
          dur: "01:48",
          durationSeconds: 108,
          status: "ended",
          pill: ["ok", "Opus"],
          stat: "1:48",
          snip: "",
        },
      ],
    });

    const exact = await api.checkTopic({
      mode: "system_design",
      topic: "Design a distributed rate limiter",
    });
    expect(exact).toMatchObject({ ok: false, when: "Today, 09:15" });

    const punct = await api.checkTopic({
      mode: "system_design",
      topic: "Design a distributed rate limiter?!",
    });
    expect(punct.ok).toBe(false);

    const reordered = await api.checkTopic({
      mode: "system_design",
      topic: "limiter rate distributed a design",
    });
    expect(reordered.ok).toBe(false);

    const overlap80 = await api.checkTopic({
      mode: "system_design",
      topic: "Design distributed rate limiter",
    });
    expect(overlap80.ok).toBe(false);

    const under80 = await api.checkTopic({
      mode: "system_design",
      topic: "Design a global payment ledger",
    });
    expect(under80.ok).toBe(true);

    const tableTopics = await api.checkTopic({
      mode: "toastmasters",
      topic: "A place I'd go back to",
    });
    expect(tableTopics).toMatchObject({ ok: false, when: "7 Dec, 18:02" });

    const crossMode = await api.checkTopic({
      mode: "toastmasters",
      topic: "Design a distributed rate limiter",
    });
    expect(crossMode.ok).toBe(true);

    const suggested = await api.suggestTopics({ mode: "system_design", count: 4 });
    expect(suggested.topics.length).toBeGreaterThan(0);
    expect(suggested.topics.length).toBeLessThanOrEqual(4);
  });

  it("uses server /api/topics/* endpoints in HttpApi and falls back to list on 409/503", async () => {
    const calls: string[] = [];
    let generateStatus = 200;
    const stubFetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      calls.push(`${init?.method ?? "GET"} ${url}`);
      if (url === "/api/topics/check") {
        return new Response(
          JSON.stringify({
            ok: false,
            session_id: "20261210T100000Z-abc123",
            matched_title: "Design a link shortener",
            started_at: "2026-12-10T10:00:00Z",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/topics/generate") {
        if (generateStatus === 200) {
          return new Response(
            JSON.stringify({ topic: "Design a global payment ledger", source: "model" }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        if (generateStatus === 409) {
          return new Response(
            JSON.stringify({ code: "live_session", message: "live" }),
            { status: 409, headers: { "Content-Type": "application/json" } },
          );
        }
        return new Response(
          JSON.stringify({ code: "models_warming_up", message: "warming" }),
          { status: 503, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.startsWith("/api/topics/suggestions")) {
        return new Response(
          JSON.stringify({ topics: ["Design a feature flag service", "Design a web crawler"] }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("not found", { status: 404 });
    }) as typeof fetch;

    const http = new HttpApi("", stubFetch, () => 0);
    const repeat = await http.checkTopic({
      mode: "system_design",
      topic: "Design a link shortener!",
    });
    expect(repeat.ok).toBe(false);
    expect(repeat.session_id).toBe("20261210T100000Z-abc123");

    const fromModel = await http.generateTopic({ mode: "system_design" });
    expect(fromModel).toEqual({ topic: "Design a global payment ledger", source: "model" });

    generateStatus = 409;
    const liveFallback = await http.generateTopic({ mode: "system_design" });
    expect(liveFallback).toEqual({
      topic: "Design a feature flag service",
      source: "list",
      fallbackReason: "live_session",
    });

    generateStatus = 503;
    const warmFallback = await http.generateTopic({ mode: "system_design" });
    expect(warmFallback).toEqual({
      topic: "Design a feature flag service",
      source: "list",
      fallbackReason: "warming_up",
    });
    expect(calls).toContain("POST /api/topics/check");
    expect(calls).toContain("POST /api/topics/generate");
    expect(calls.some((c) => c.startsWith("GET /api/topics/suggestions?"))).toBe(true);
  });
});
