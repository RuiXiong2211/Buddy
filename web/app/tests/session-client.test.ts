import WebSocket from "ws";
import { afterEach, describe, expect, it } from "vitest";
import { createFakeServer } from "../devserver/fake-server.mjs";
import { AudioPlaybackController } from "../src/audio/playback";
import { SessionClient, type SessionSnapshot, type WebSocketLike } from "../src/protocol/session-client";

function makeVoicedFrame(): Int16Array {
  const pcm = new Int16Array(320);
  for (let i = 0; i < pcm.length; i++) {
    pcm[i] = i % 2 === 0 ? 4000 : -4000;
  }
  return pcm;
}

function waitFor(
  predicate: () => boolean,
  timeoutMs = 3000,
  stepMs = 15,
): Promise<void> {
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
        reject(new Error("waitFor timed out"));
      }
    }, stepMs);
  });
}

function wsFactory(url: string): WebSocketLike {
  return new WebSocket(url) as unknown as WebSocketLike;
}

describe("SessionClient against fake-server", () => {
  const servers: Array<ReturnType<typeof createFakeServer>> = [];
  const clients: SessionClient[] = [];

  afterEach(async () => {
    while (clients.length > 0) {
      const client = clients.pop();
      if (client) await client.close();
    }
    while (servers.length > 0) {
      const server = servers.pop();
      if (server) await server.stop();
    }
  });

  it("handles hello, partial-to-final replacement with differing text, end-of-turn ack, and stale turn drop", async () => {
    const server = createFakeServer({ port: 0 });
    servers.push(server);
    const info = await server.start();

    let latest!: SessionSnapshot;
    const seenPartials: string[] = [];
    const playback = new AudioPlaybackController({ enableWebAudio: false, jitterBufferMs: 20 });
    const client = new SessionClient({
      url: `${info.wsUrl}?reply_delay_ms=20&tts_duration_ms=80&chunk_gap_ms=5&emit_warning=low_power`,
      mode: "system_design",
      headphones: true,
      topic: "Design a distributed cache",
      playback,
      webSocketFactory: wsFactory,
      heartbeatIntervalMs: 0,
    });
    clients.push(client);
    client.subscribe((snap) => {
      latest = snap;
      if (snap.partial) seenPartials.push(snap.partial.text);
    });
    client.connect();

    await waitFor(() => latest.connection === "connected");
    expect(latest.lowPowerWarning).toBe(true);
    expect(server.state.receivedMessages[0]).toMatchObject({
      type: "session.hello",
      mode: "new",
      session_mode: "system_design",
      headphones: true,
      topic: "Design a distributed cache",
    });

    server.sendWarning("low_power_mode", "Low Power Mode is enabled.");
    server.sendUnknown({ type: "future.unknown", detail: 42 });
    await new Promise((resolve) => setTimeout(resolve, 25));
    expect(latest.warnings).toHaveLength(1);

    client.sendAudioFrame(makeVoicedFrame(), 0);
    client.sendAudioFrame(makeVoicedFrame(), 20);

    await waitFor(() => latest.transcript.length >= 2);
    expect(seenPartials).toContain("I would put a cash in front");
    expect(latest.partial).toBeNull();
    expect(latest.transcript[0].text).toBe("I would put a cache in front of the database.");
    expect(latest.transcript[1].speaker).toBe("agent");

    await waitFor(() => server.state.receivedAcks.some((a) => a.end_of_turn === true));
    const eotAck = server.state.receivedAcks.find((a) => a.end_of_turn === true);
    expect(eotAck?.turn_id).toBe(1);
    expect(eotAck?.played_ms).toBe(80);
    expect(eotAck?.last_chunk_idx).toBe(1);

    const droppedBefore = latest.droppedAudioFrames;
    server.sendStaleAudio(0, 0);
    await waitFor(() => latest.droppedAudioFrames > droppedBefore);
    expect(latest.droppedAudioFrames).toBe(droppedBefore + 1);
  });

  it("flushes playback immediately on tts.stop and sends real played_ms ack", async () => {
    const server = createFakeServer({ port: 0 });
    servers.push(server);
    const info = await server.start();

    let clockMs = 1000;
    const playback = new AudioPlaybackController({
      enableWebAudio: false,
      nowMs: () => clockMs,
      jitterBufferMs: 40,
    });

    let latest!: SessionSnapshot;
    const client = new SessionClient({
      url: `${info.wsUrl}?reply_delay_ms=10&tts_duration_ms=400&chunk_gap_ms=15&stop_after_chunks=3`,
      mode: "system_design",
      playback,
      webSocketFactory: wsFactory,
      heartbeatIntervalMs: 0,
      onAudioDown() {
        clockMs += 25;
      },
    });
    clients.push(client);
    client.subscribe((snap) => {
      latest = snap;
    });
    client.connect();

    await waitFor(() => latest.connection === "connected");
    client.sendAudioFrame(makeVoicedFrame(), 0);
    client.sendAudioFrame(makeVoicedFrame(), 20);

    await waitFor(() => server.state.receivedAcks.length >= 1);
    const stopAck = server.state.receivedAcks[0];
    expect(stopAck.turn_id).toBe(1);
    expect(stopAck.played_ms).toBeGreaterThan(0);
    expect(stopAck.played_ms).toBeLessThanOrEqual(120);
    expect(stopAck.last_chunk_idx).toBe(2);
    expect(stopAck.end_of_turn).toBeUndefined();
  });

  it("shows reconnecting state, preserves transcript, and reconnects on mid-session drop", async () => {
    const server = createFakeServer({ port: 0 });
    servers.push(server);
    const info = await server.start();

    let latest!: SessionSnapshot;
    let sawReconnecting = false;
    const playback = new AudioPlaybackController({ enableWebAudio: false });
    const client = new SessionClient({
      url: `${info.wsUrl}?reply_delay_ms=10&tts_duration_ms=40&chunk_gap_ms=5`,
      mode: "system_design",
      playback,
      webSocketFactory: wsFactory,
      heartbeatIntervalMs: 0,
      reconnectBaseMs: 30,
      reconnectMaxMs: 60,
      random: () => 0.5,
    });
    clients.push(client);
    client.subscribe((snap) => {
      latest = snap;
      if (snap.connection === "reconnecting") sawReconnecting = true;
    });
    client.connect();

    await waitFor(() => latest.connection === "connected");
    client.sendAudioFrame(makeVoicedFrame(), 0);
    client.sendAudioFrame(makeVoicedFrame(), 20);
    await waitFor(() => latest.transcript.length >= 1);

    const savedTranscript = latest.transcript.map((item) => item.text);
    server.forceCloseAll(1006);

    await waitFor(() => sawReconnecting);
    expect(latest.transcript.map((item) => item.text)).toEqual(savedTranscript);

    await waitFor(() => latest.connection === "connected");
    expect(latest.transcript.map((item) => item.text)).toEqual(savedTranscript);
    const hellos = server.state.receivedMessages.filter((m) => m.type === "session.hello");
    expect(hellos[0].mode).toBe("new");
    expect(hellos[1].mode).toBe("resume");
    expect(hellos[1].session_mode).toBe("system_design");

    server.emitTimerSignal("wrap_up", 3300000);
    await waitFor(() => latest.timerSignals.includes("wrap_up"));
  });

  it.each([
    ["resumes a session that was left paused", "resume", false, 1],
    ["leaves a restoring session to the server", "resume", true, 0],
    ["keeps a new session as the server reports it", "new", false, 0],
  ] as const)("%s", (_name, action, restoring, expected) => {
    const sent: string[] = [];
    const ws = {
      readyState: 1,
      binaryType: "arraybuffer",
      onopen: null,
      onmessage: null,
      onclose: null,
      onerror: null,
      send: (data: unknown) => void (typeof data === "string" && sent.push(data)),
      close: () => undefined,
    } as unknown as WebSocketLike;
    const client = new SessionClient({
      url: "ws://127.0.0.1/ws",
      mode: "system_design",
      action,
      sessionId: action === "resume" ? "s1" : undefined,
      playback: new AudioPlaybackController({ enableWebAudio: false }),
      webSocketFactory: () => ws,
      heartbeatIntervalMs: 0,
    });
    clients.push(client);
    client.connect();
    const welcome = {
      type: "session.welcome",
      session_id: "s1",
      mode: "system_design",
      state: "paused",
      server_seq: 0,
      last_acked_client_seq: 0,
      session_ms: 0,
      warnings: [],
      restoring,
    };
    const resumes = () => sent.filter((item) => item.includes("session.resume")).length;
    ws.onmessage?.({ data: JSON.stringify(welcome) } as never);
    expect(resumes()).toBe(expected);
    expect(client.getState().state).toBe(expected ? "active_listening" : "paused");

    ws.onmessage?.({ data: JSON.stringify(welcome) } as never);
    expect(resumes()).toBe(expected);
  });

  it("does not auto-reconnect when superseded with close code 4001", async () => {
    const server = createFakeServer({ port: 0 });
    servers.push(server);
    const info = await server.start();

    let latest!: SessionSnapshot;
    const playback = new AudioPlaybackController({ enableWebAudio: false });
    const client = new SessionClient({
      url: info.wsUrl,
      mode: "system_design",
      playback,
      webSocketFactory: wsFactory,
      heartbeatIntervalMs: 0,
      reconnectBaseMs: 20,
    });
    clients.push(client);
    client.subscribe((snap) => {
      latest = snap;
    });
    client.connect();

    await waitFor(() => latest.connection === "connected");
    server.forceCloseAll(4001, "session_superseded");
    await waitFor(() => latest.connection === "superseded");
    expect(latest.reconnectAttempt).toBe(0);
    expect(latest.closeCode).toBe(4001);
  });

  it("stops without reconnect storm on 4009, 4002, 4004, and 4008 close codes", async () => {
    for (const [code, expectedCode] of [
      [4009, "session_busy"],
      [4002, "protocol_error"],
      [4004, "session_not_found"],
      [4008, "topic_repeat"],
    ] as const) {
      const server = createFakeServer({ port: 0 });
      servers.push(server);
      const info = await server.start();

      let latest!: SessionSnapshot;
      const playback = new AudioPlaybackController({ enableWebAudio: false });
      const client = new SessionClient({
        url: `${info.wsUrl}?close_code=${code}&close_count=0`,
        mode: "system_design",
        playback,
        webSocketFactory: wsFactory,
        heartbeatIntervalMs: 0,
        reconnectBaseMs: 10,
      });
      clients.push(client);
      client.subscribe((snap) => {
        latest = snap;
      });
      client.connect();

      await waitFor(() => latest.connection === "closed");
      await new Promise((resolve) => setTimeout(resolve, 60));
      expect(latest.closeCode).toBe(code);
      expect(latest.lastError?.code).toBe(expectedCode);
      expect(latest.reconnectAttempt).toBe(0);
      expect(server.state.closeCounts).toBe(1);
    }
  });

  it("retries sensibly on 4003 warming up and bounds retries without storming", async () => {
    const server1 = createFakeServer({ port: 0 });
    servers.push(server1);
    const info1 = await server1.start();

    let latest1!: SessionSnapshot;
    const client1 = new SessionClient({
      url: `${info1.wsUrl}?close_code=4003&close_count=2`,
      mode: "system_design",
      playback: new AudioPlaybackController({ enableWebAudio: false }),
      webSocketFactory: wsFactory,
      heartbeatIntervalMs: 0,
      warmupRetryBaseMs: 15,
      warmupRetryMaxMs: 30,
      maxWarmupRetries: 4,
      random: () => 0.5,
    });
    clients.push(client1);
    client1.subscribe((snap) => {
      latest1 = snap;
    });
    client1.connect();

    await waitFor(() => latest1.connection === "connected");
    expect(server1.state.closeCounts).toBe(3);
    expect(latest1.lastError).toBeNull();

    const server2 = createFakeServer({ port: 0 });
    servers.push(server2);
    const info2 = await server2.start();

    let latest2!: SessionSnapshot;
    const client2 = new SessionClient({
      url: `${info2.wsUrl}?close_code=4003&close_count=0`,
      mode: "system_design",
      playback: new AudioPlaybackController({ enableWebAudio: false }),
      webSocketFactory: wsFactory,
      heartbeatIntervalMs: 0,
      warmupRetryBaseMs: 15,
      warmupRetryMaxMs: 25,
      maxWarmupRetries: 2,
      random: () => 0.5,
    });
    clients.push(client2);
    client2.subscribe((snap) => {
      latest2 = snap;
    });
    client2.connect();

    await waitFor(() => latest2.connection === "closed");
    await new Promise((resolve) => setTimeout(resolve, 60));
    expect(latest2.closeCode).toBe(4003);
    expect(latest2.lastError?.code).toBe("server_warming_up");
    expect(server2.state.closeCounts).toBe(3);
  });
});
