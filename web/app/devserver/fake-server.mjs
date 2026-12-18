import { createServer } from "node:http";
import { pathToFileURL } from "node:url";
import { WebSocketServer } from "ws";
import {
  FLAG_24KHZ,
  FLAG_END_OF_TURN,
  MSG_AUDIO_DOWN,
  MSG_AUDIO_UP,
  decodeFrame,
  encodeFrame,
} from "../../lib/codec.js";

const SAMPLE_RATE_24K = 24000;
const CHUNK_MS = 40;
const CHUNK_SAMPLES = (SAMPLE_RATE_24K * CHUNK_MS) / 1000;

function synthSineChunk(chunkIndex, frequencyHz = 440) {
  const out = new Int16Array(CHUNK_SAMPLES);
  const offset = chunkIndex * CHUNK_SAMPLES;
  for (let i = 0; i < CHUNK_SAMPLES; i++) {
    const t = (offset + i) / SAMPLE_RATE_24K;
    out[i] = Math.round(Math.sin(2 * Math.PI * frequencyHz * t) * 6000);
  }
  return out;
}

function isVoicedPcm(pcmBytes) {
  const view = new DataView(pcmBytes.buffer, pcmBytes.byteOffset, pcmBytes.byteLength);
  let peak = 0;
  for (let i = 0; i + 1 < pcmBytes.byteLength; i += 2) {
    const sample = Math.abs(view.getInt16(i, true));
    if (sample > peak) peak = sample;
  }
  return peak >= 500;
}

function parseQueryInt(params, key, fallback) {
  const raw = params.get(key);
  if (raw === null) return fallback;
  const parsed = Number(raw);
  return Number.isFinite(parsed) ? parsed : fallback;
}

export function createFakeServer(options = {}) {
  const host = options.host ?? "127.0.0.1";
  const port = options.port ?? 0;
  const httpServer = createServer((_req, res) => {
    res.writeHead(200, { "content-type": "application/json" });
    res.end(JSON.stringify({ status: "ok", server: "fake" }));
  });
  const wss = new WebSocketServer({ noServer: true });

  const state = {
    sockets: new Set(),
    receivedMessages: [],
    receivedAcks: [],
    receivedAudioFrames: [],
    timers: new Set(),
    closeCounts: 0,
  };

  function trackTimer(timerId) {
    state.timers.add(timerId);
    return timerId;
  }

  function clearAllTimers() {
    for (const timerId of state.timers) {
      clearTimeout(timerId);
    }
    state.timers.clear();
  }

  function sendJson(ws, payload) {
    if (ws.readyState !== ws.OPEN) return;
    ws.send(JSON.stringify(payload));
  }

  function sendBinary(ws, bytes) {
    if (ws.readyState !== ws.OPEN) return;
    ws.send(bytes, { binary: true });
  }

  httpServer.on("upgrade", (request, socket, head) => {
    const url = new URL(request.url ?? "/ws", `http://${request.headers.host ?? "127.0.0.1"}`);
    if (url.pathname !== "/ws") {
      socket.destroy();
      return;
    }
    wss.handleUpgrade(request, socket, head, (ws) => {
      wss.emit("connection", ws, request, url);
    });
  });

  wss.on("connection", (ws, _request, url) => {
    const params = url.searchParams;
    const replyDelayMs = parseQueryInt(params, "reply_delay_ms", 20);
    const ttsDurationMs = parseQueryInt(params, "tts_duration_ms", 200);
    const chunkGapMs = parseQueryInt(params, "chunk_gap_ms", 10);
    const triggerFrames = parseQueryInt(params, "trigger_frames", 2);
    const wrapUpMs = parseQueryInt(params, "wrap_up_ms", -1);
    const timeUpMs = parseQueryInt(params, "time_up_ms", -1);
    const stopAfterChunks = parseQueryInt(params, "stop_after_chunks", -1);
    const partialText = params.get("partial_text") ?? "I would put a cash in front";
    const finalText = params.get("final_text") ?? "I would put a cache in front of the database.";
    const agentText = params.get("agent_text") ?? "Good call. What hit rate are you assuming?";
    const emitWarning = params.get("emit_warning");
    const closeCodeParam = parseQueryInt(params, "close_code", 0);
    const closeCountParam = parseQueryInt(params, "close_count", 1);
    const closeReasonParam = params.get("close_reason") ?? "";

    if (closeCodeParam > 0) {
      const seen = (state.closeCounts = (state.closeCounts ?? 0) + 1);
      if (closeCountParam <= 0 || seen <= closeCountParam) {
        ws.close(closeCodeParam, closeReasonParam);
        return;
      }
    }

    const conn = {
      ws,
      sessionId: "fake-session-1",
      mode: "system_design",
      sessionState: "active_listening",
      serverSeq: 0,
      lastClientSeq: 0,
      turnId: 0,
      sessionMs: 0,
      voicedCount: 0,
      replying: false,
      stoppedTurns: new Set(),
      sendTimers: [],
    };
    state.sockets.add(conn);

    function nextSeq() {
      conn.serverSeq += 1;
      return conn.serverSeq;
    }

    function cancelPendingChunks() {
      for (const timer of conn.sendTimers) clearTimeout(timer);
      conn.sendTimers = [];
    }

    function emitState(nextState) {
      conn.sessionState = nextState;
      sendJson(ws, {
        type: "session.state",
        seq: nextSeq(),
        state: nextState,
        session_ms: conn.sessionMs,
        turn_id: conn.turnId,
        mode: conn.mode,
      });
    }

    function triggerStop(reason) {
      if (!conn.replying) return;
      const stoppedTurnId = conn.turnId;
      conn.stoppedTurns.add(stoppedTurnId);
      cancelPendingChunks();
      conn.replying = false;
      conn.turnId += 1;
      sendJson(ws, {
        type: "tts.stop",
        seq: nextSeq(),
        turn_id: stoppedTurnId,
        reason,
      });
      emitState("active_listening");
    }

    function runReplyTurn() {
      conn.replying = true;
      conn.voicedCount = 0;
      conn.turnId += 1;
      const turnId = conn.turnId;

      sendJson(ws, {
        type: "transcript.partial",
        turn_id: turnId,
        speaker: "user",
        text: partialText,
      });

      const t1 = trackTimer(
        setTimeout(() => {
          if (ws.readyState !== ws.OPEN) return;
          sendJson(ws, {
            type: "transcript.final",
            seq: nextSeq(),
            turn_id: turnId,
            utterance_id: `u-${turnId}`,
            speaker: "user",
            status: "final",
            text: finalText,
            session_start_ms: conn.sessionMs,
          });
          if (conn.mode === "toastmasters") {
            conn.replying = false;
            return;
          }
          emitState("active_thinking");

          const t2 = trackTimer(
            setTimeout(() => {
              if (ws.readyState !== ws.OPEN || conn.stoppedTurns.has(turnId)) return;
              emitState("active_speaking");
              const totalChunks = Math.max(1, Math.round(ttsDurationMs / CHUNK_MS));

              for (let idx = 0; idx < totalChunks; idx++) {
                const chunkTimer = trackTimer(
                  setTimeout(() => {
                    if (ws.readyState !== ws.OPEN || conn.stoppedTurns.has(turnId)) return;
                    const pcm = synthSineChunk(idx);
                    sendBinary(
                      ws,
                      encodeFrame({
                        msgType: MSG_AUDIO_DOWN,
                        flags: FLAG_24KHZ,
                        seq: idx,
                        turnId,
                        tsMs: idx * CHUNK_MS,
                        pcm,
                      }),
                    );
                    if (stopAfterChunks > 0 && idx + 1 === stopAfterChunks) {
                      triggerStop("barge_in");
                    }
                  }, idx * chunkGapMs),
                );
                conn.sendTimers.push(chunkTimer);
              }

              const eotTimer = trackTimer(
                setTimeout(() => {
                  if (ws.readyState !== ws.OPEN || conn.stoppedTurns.has(turnId)) return;
                  sendBinary(
                    ws,
                    encodeFrame({
                      msgType: MSG_AUDIO_DOWN,
                      flags: FLAG_24KHZ | FLAG_END_OF_TURN,
                      seq: totalChunks,
                      turnId,
                      tsMs: totalChunks * CHUNK_MS,
                      pcm: new Uint8Array(0),
                    }),
                  );
                  sendJson(ws, {
                    type: "transcript.final",
                    seq: nextSeq(),
                    turn_id: turnId,
                    utterance_id: `a-${turnId}`,
                    speaker: "agent",
                    status: "final",
                    text: agentText,
                    played_ms: totalChunks * CHUNK_MS,
                    session_start_ms: conn.sessionMs,
                  });
                  conn.replying = false;
                  emitState("active_listening");
                }, totalChunks * chunkGapMs + 5),
              );
              conn.sendTimers.push(eotTimer);
            }, replyDelayMs),
          );
          conn.sendTimers.push(t2);
        }, replyDelayMs),
      );
      conn.sendTimers.push(t1);
    }

    if (wrapUpMs >= 0) {
      trackTimer(
        setTimeout(() => {
          sendJson(ws, {
            type: "timer.signal",
            seq: nextSeq(),
            signal: "wrap_up",
            elapsed_ms: 3300000,
          });
        }, wrapUpMs),
      );
    }

    if (timeUpMs >= 0) {
      trackTimer(
        setTimeout(() => {
          sendJson(ws, {
            type: "timer.signal",
            seq: nextSeq(),
            signal: "time_up",
            elapsed_ms: 3600000,
          });
        }, timeUpMs),
      );
    }

    ws.on("message", (data, isBinary) => {
      if (isBinary) {
        const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
        const frame = decodeFrame(bytes);
        if (frame.msgType !== MSG_AUDIO_UP) return;
        conn.lastClientSeq = Math.max(conn.lastClientSeq, frame.seq);
        conn.sessionMs += 20;
        state.receivedAudioFrames.push(frame);
        sendJson(ws, { type: "ack", acked_seq: conn.lastClientSeq });

        if (conn.sessionState === "active_speaking" && isVoicedPcm(frame.pcm)) {
          triggerStop("barge_in");
          return;
        }
        if (conn.sessionState === "active_listening" && !conn.replying && isVoicedPcm(frame.pcm)) {
          conn.voicedCount += 1;
          if (conn.voicedCount >= triggerFrames) {
            runReplyTurn();
          }
        }
        return;
      }

      let msg;
      try {
        msg = JSON.parse(data.toString("utf8"));
      } catch {
        sendJson(ws, {
          type: "error",
          code: "invalid_json",
          message: "Could not parse JSON message",
          recoverable: true,
        });
        return;
      }

      state.receivedMessages.push(msg);

      if (msg.type === "session.hello") {
        const resolvedMode =
          msg.session_mode ??
          (msg.mode === "new" || msg.mode === "resume" ? "system_design" : msg.mode) ??
          "system_design";
        conn.mode = resolvedMode;
        if (msg.session_id) conn.sessionId = msg.session_id;
        const warnings =
          emitWarning === "low_power"
            ? [
                {
                  code: "low_power_mode",
                  message: "Low Power Mode is enabled.",
                  recoverable: true,
                },
              ]
            : [];
        sendJson(ws, {
          type: "session.welcome",
          session_id: conn.sessionId,
          mode: conn.mode,
          state: "active_listening",
          server_seq: conn.serverSeq,
          last_acked_client_seq: conn.lastClientSeq,
          session_ms: conn.sessionMs,
          warnings,
        });
        emitState("active_listening");
        return;
      }

      if (msg.type === "tts.playback_ack") {
        state.receivedAcks.push(msg);
        if (conn.stoppedTurns.has(msg.turn_id)) {
          sendJson(ws, {
            type: "transcript.final",
            seq: nextSeq(),
            turn_id: msg.turn_id,
            utterance_id: `a-int-${msg.turn_id}`,
            speaker: "agent",
            status: "interrupted",
            text: "Good call.",
            played_ms: msg.played_ms,
            session_start_ms: conn.sessionMs,
          });
        }
        return;
      }

      if (msg.type === "session.pause") {
        if (conn.replying) triggerStop("pause");
        emitState("paused");
        return;
      }

      if (msg.type === "session.resume") {
        emitState("active_listening");
        return;
      }

      if (msg.type === "session.end") {
        if (conn.replying) triggerStop("cancel");
        emitState("ended");
        return;
      }

      if (msg.type === "toastmasters.finish_speech") {
        emitState("evaluating");
        trackTimer(
          setTimeout(() => {
            if (ws.readyState !== ws.OPEN) return;
            emitState("active_speaking");
            sendJson(ws, {
              type: "transcript.final",
              seq: nextSeq(),
              turn_id: conn.turnId + 1,
              speaker: "agent",
              status: "final",
              text: "Commend. Strong opening image. Recommend. Slow down near the end. Commend. Clear close.",
              played_ms: 4000,
              session_start_ms: conn.sessionMs,
            });
            emitState("active_listening");
          }, replyDelayMs),
        );
        return;
      }

      if (msg.type === "ping") {
        sendJson(ws, { type: "pong", wall_ts_ms: msg.wall_ts_ms ?? Date.now() });
      }
    });

    ws.on("close", () => {
      cancelPendingChunks();
      state.sockets.delete(conn);
    });
  });

  return {
    state,
    async start() {
      await new Promise((resolve) => {
        httpServer.listen(port, host, resolve);
      });
      const address = httpServer.address();
      const boundPort = typeof address === "object" && address ? address.port : port;
      return { host, port: boundPort, wsUrl: `ws://${host}:${boundPort}/ws` };
    },
    emitTimerSignal(signal, elapsedMs) {
      for (const conn of state.sockets) {
        conn.serverSeq += 1;
        sendJson(conn.ws, {
          type: "timer.signal",
          seq: conn.serverSeq,
          signal,
          elapsed_ms: elapsedMs,
        });
      }
    },
    sendStaleAudio(turnId, seq = 0) {
      const pcm = synthSineChunk(0);
      const wire = encodeFrame({
        msgType: MSG_AUDIO_DOWN,
        flags: FLAG_24KHZ,
        seq,
        turnId,
        tsMs: 0,
        pcm,
      });
      for (const conn of state.sockets) {
        sendBinary(conn.ws, wire);
      }
    },
    sendWarning(code, message) {
      for (const conn of state.sockets) {
        sendJson(conn.ws, { type: "warning", code, message, recoverable: true });
      }
    },
    sendUnknown(payload) {
      for (const conn of state.sockets) {
        sendJson(conn.ws, payload);
      }
    },
    forceCloseAll(code = 1006, reason = "") {
      for (const conn of state.sockets) {
        if (code === 1006) {
          conn.ws.terminate();
        } else {
          conn.ws.close(code, reason);
        }
      }
    },
    async stop() {
      clearAllTimers();
      for (const conn of state.sockets) {
        conn.ws.terminate();
      }
      await new Promise((resolve) => wss.close(resolve));
      await new Promise((resolve) => httpServer.close(resolve));
    },
  };
}

const isEntry =
  process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href;

if (isEntry) {
  const port = Number(process.env.FAKE_SERVER_PORT ?? 8766);
  const server = createFakeServer({ port });
  const info = await server.start();
  console.log(`fake-server listening on ${info.wsUrl}`);
}
