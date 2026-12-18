import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { pathToFileURL } from "node:url";
import type WsType from "ws";
import { AudioPlaybackController } from "../src/audio/playback";
import type { DecodedAudioFrame } from "../src/protocol/codec";
import type { ServerMessage } from "../src/protocol/messages";
import {
  SessionClient,
  type SessionSnapshot,
  type WebSocketLike,
} from "../src/protocol/session-client";

interface CliArgs {
  port: number;
  wavPath: string;
  bargeWavPath: string;
  webAppDir: string;
}

function parseCliArgs(argv: string[]): CliArgs {
  const map = new Map<string, string>();
  for (let i = 0; i < argv.length; i += 2) {
    const key = argv[i];
    const val = argv[i + 1];
    if (key && val) map.set(key, val);
  }
  const port = Number(map.get("--port") ?? "0");
  const wavPath = map.get("--wav") ?? "";
  const bargeWavPath = map.get("--barge-wav") ?? wavPath;
  const webAppDir = map.get("--web-app-dir") ?? process.cwd();
  if (!port || !wavPath) {
    throw new Error("missing required --port or --wav");
  }
  return { port, wavPath, bargeWavPath, webAppDir };
}

function readWavPcmBytes(wavPath: string): Uint8Array {
  const buf = readFileSync(wavPath);
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let offset = 12;
  while (offset + 8 <= buf.byteLength) {
    const id = buf.toString("ascii", offset, offset + 4);
    const size = view.getUint32(offset + 4, true);
    if (id === "data") {
      return new Uint8Array(buf.buffer, buf.byteOffset + offset + 8, size);
    }
    offset += 8 + size + (size % 2);
  }
  throw new Error(`no data chunk in wav: ${wavPath}`);
}

function sliceFrames(pcm: Uint8Array, frameBytes = 640): Uint8Array[] {
  const frames: Uint8Array[] = [];
  for (let offset = 0; offset < pcm.byteLength; offset += frameBytes) {
    const end = Math.min(pcm.byteLength, offset + frameBytes);
    if (end - offset === frameBytes) {
      frames.push(pcm.subarray(offset, end));
    } else {
      const padded = new Uint8Array(frameBytes);
      padded.set(pcm.subarray(offset, end));
      frames.push(padded);
    }
  }
  return frames;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function waitFor(predicate: () => boolean, label: string, timeoutMs = 10000): Promise<void> {
  return new Promise((resolve, reject) => {
    const start = Date.now();
    const timer = setInterval(() => {
      if (predicate()) {
        clearInterval(timer);
        resolve();
        return;
      }
      if (Date.now() - start > timeoutMs) {
        clearInterval(timer);
        reject(new Error(`timed out waiting for: ${label}`));
      }
    }, 15);
  });
}

async function fetchIndexAndCookie(baseUrl: string): Promise<{ status: number; cookie: string }> {
  const resp = await fetch(`${baseUrl}/`);
  const setCookie = resp.headers.get("set-cookie") ?? "";
  const match = setCookie.match(/(va_session=[^;]+)/);
  if (!match) {
    throw new Error(`missing va_session cookie in Set-Cookie: ${setCookie}`);
  }
  return { status: resp.status, cookie: match[1] };
}

async function main(): Promise<void> {
  const args = parseCliArgs(process.argv.slice(2));
  const host = `127.0.0.1:${args.port}`;
  const baseUrl = `http://${host}`;
  const wsUrl = `ws://${host}/ws`;

  const healthResp = await fetch(`${baseUrl}/health`);
  const healthBody = (await healthResp.json()) as Record<string, unknown>;
  const { status: indexStatus, cookie } = await fetchIndexAndCookie(baseUrl);

  const req = createRequire(pathToFileURL(path.join(args.webAppDir, "package.json")).href);
  const WsCtor = req("ws") as typeof WsType;

  const sentJson: Array<Record<string, unknown>> = [];
  const receivedEvents: ServerMessage[] = [];
  const audioFramesByTurn = new Map<
    number,
    { chunks: number; pcmBytes: number; sampleRates: number[]; eotFrames: number }
  >();

  function wsFactory(url: string): WebSocketLike {
    const raw = new WsCtor(url, {
      headers: {
        Host: host,
        Origin: baseUrl,
        Cookie: cookie,
      },
    });
    const origSend = raw.send.bind(raw);
    const wrapped = raw as unknown as WebSocketLike;
    wrapped.send = (data: string | Uint8Array | ArrayBuffer) => {
      if (typeof data === "string") {
        sentJson.push(JSON.parse(data) as Record<string, unknown>);
      }
      origSend(data as never);
    };
    return wrapped;
  }

  let latest!: SessionSnapshot;
  const seenPartials: string[] = [];
  const seenAgentPartials: string[] = [];
  let turn3FirstAudioMs: number | null = null;
  let tsCursorMs = 0;

  const playback = new AudioPlaybackController({
    enableWebAudio: false,
    jitterBufferMs: 40,
  });

  const client = new SessionClient({
    url: wsUrl,
    mode: "system_design",
    headphones: false,
    topic: "Distributed rate limiter",
    playback,
    webSocketFactory: wsFactory,
    heartbeatIntervalMs: 0,
    onServerMessage(msg) {
      receivedEvents.push(msg);
      if (msg.type === "transcript.partial") {
        seenPartials.push(msg.text);
        if (msg.speaker === "agent") {
          seenAgentPartials.push(msg.text);
        }
      }
    },
    onAudioDown(frame: DecodedAudioFrame) {
      const entry = audioFramesByTurn.get(frame.turnId) ?? {
        chunks: 0,
        pcmBytes: 0,
        sampleRates: [],
        eotFrames: 0,
      };
      if (frame.endOfTurn) {
        entry.eotFrames += 1;
      } else {
        entry.chunks += 1;
        entry.pcmBytes += frame.pcm.byteLength;
        if (!entry.sampleRates.includes(frame.sampleRate)) {
          entry.sampleRates.push(frame.sampleRate);
        }
        if (frame.turnId === 3 && turn3FirstAudioMs === null) {
          turn3FirstAudioMs = Date.now();
        }
      }
      audioFramesByTurn.set(frame.turnId, entry);
    },
  });

  client.subscribe((snap) => {
    latest = snap;
  });

  function streamFrames(frames: Uint8Array[]): void {
    for (const pcm of frames) {
      client.sendAudioFrame(pcm, tsCursorMs);
      tsCursorMs += 20;
    }
  }

  const turnFrames = sliceFrames(readWavPcmBytes(args.wavPath));
  const bargeFrames = sliceFrames(readWavPcmBytes(args.bargeWavPath));

  try {
    client.connect();
    await waitFor(
      () => latest.connection === "connected" && latest.sessionId !== null,
      "initial connection",
    );

    await waitFor(
      () =>
        latest.transcript.some((t) => t.speaker === "agent" && t.turnId === 1) &&
        latest.state === "active_listening",
      "opening turn complete",
      10000,
    );

    streamFrames(turnFrames);

    await waitFor(
      () =>
        latest.transcript.some((t) => t.speaker === "agent" && t.turnId === 2) &&
        latest.state === "active_listening",
      "user turn 1 complete",
      10000,
    );

    streamFrames(turnFrames);

    await waitFor(
      () => turn3FirstAudioMs !== null && latest.state === "active_speaking",
      "turn 3 speaking",
      6000,
    );

    await sleep(350);
    streamFrames(bargeFrames);

    await waitFor(
      () =>
        receivedEvents.some((ev) => ev.type === "tts.stop" && ev.turn_id === 3) &&
        latest.transcript.some(
          (t) => t.speaker === "agent" && t.turnId === 3 && t.status === "interrupted",
        ),
      "turn 3 barge-in interrupted transcript",
      6000,
    );

    await waitFor(
      () =>
        latest.transcript.some((t) => t.speaker === "agent" && t.turnId >= 4) &&
        latest.state === "active_listening",
      "post-barge-in turn complete",
      10000,
    );

    client.pause();
    await waitFor(() => latest.state === "paused", "paused state", 5000);

    client.resume();
    await waitFor(() => latest.state === "active_listening", "resumed active_listening", 5000);

    client.end();
    await waitFor(
      () => latest.state === "ended" && latest.connection === "closed",
      "ended and closed",
      5000,
    );

    const summary = {
      healthStatus: healthResp.status,
      healthBody,
      indexStatus,
      cookiePresent: cookie.startsWith("va_session="),
      sessionId: latest.sessionId,
      sentTypes: sentJson.map((m) => String(m.type)),
      sentMessages: sentJson,
      receivedTypes: receivedEvents.map((m) => m.type),
      receivedEvents,
      seenPartials,
      seenAgentPartials,
      transcript: latest.transcript,
      finalPartial: latest.partial,
      audioByTurn: Object.fromEntries(audioFramesByTurn.entries()),
      errors: receivedEvents.filter((m) => m.type === "error"),
    };
    process.stdout.write(`${JSON.stringify(summary)}\n`);
  } finally {
    await client.close();
  }
}

main().catch((err) => {
  process.stderr.write(`${err instanceof Error ? err.stack ?? err.message : String(err)}\n`);
  process.exit(1);
});
