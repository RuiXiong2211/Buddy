import { describe, expect, it } from "vitest";
import {
  FLAG_24KHZ,
  FLAG_END_OF_TURN,
  MSG_AUDIO_DOWN,
  MSG_AUDIO_UP,
  decodeAudioFrame,
  encodeAudioUp,
  encodeFrame,
} from "../src/protocol/codec";
import {
  isLowPowerWarning,
  parseServerMessage,
  serializeClientMessage,
} from "../src/protocol/messages";

describe("protocol messages", () => {
  it("serializes client hello and control messages", () => {
    const hello = JSON.parse(
      serializeClientMessage({
        type: "session.hello",
        mode: "new",
        session_mode: "system_design",
        headphones: true,
        topic: "Design a distributed cache",
        client_id: "c-1",
        last_acked_server_seq: 0,
      }),
    );
    expect(hello.type).toBe("session.hello");
    expect(hello.mode).toBe("new");
    expect(hello.session_mode).toBe("system_design");
    expect(hello.headphones).toBe(true);
    expect(hello.topic).toBe("Design a distributed cache");

    const ack = JSON.parse(
      serializeClientMessage({
        type: "tts.playback_ack",
        ctrl_seq: 3,
        turn_id: 2,
        played_ms: 480,
        last_chunk_idx: 11,
        end_of_turn: true,
      }),
    );
    expect(ack).toEqual({
      type: "tts.playback_ack",
      ctrl_seq: 3,
      turn_id: 2,
      played_ms: 480,
      last_chunk_idx: 11,
      end_of_turn: true,
    });

    const nullChunkAck = JSON.parse(
      serializeClientMessage({
        type: "tts.playback_ack",
        ctrl_seq: 4,
        turn_id: 3,
        played_ms: 0,
        last_chunk_idx: null,
      }),
    );
    expect(nullChunkAck.last_chunk_idx).toBeNull();
  });

  it("parses server welcome with defaults and warnings", () => {
    const minimal = parseServerMessage(JSON.stringify({ type: "session.welcome" }));
    expect(minimal).toEqual({
      type: "session.welcome",
      session_id: "local-session",
      mode: "system_design",
      state: "active_listening",
      server_seq: 0,
      last_acked_client_seq: 0,
      session_ms: 0,
      warnings: [],
    });

    const full = parseServerMessage(
      JSON.stringify({
        type: "session.welcome",
        session_id: "s-42",
        mode: "toastmasters",
        state: "paused",
        server_seq: 7,
        last_acked_client_seq: 99,
        session_ms: 12000,
        warnings: [{ code: "low_power_mode", message: "Low Power Mode is on" }],
      }),
    );
    expect(full?.type).toBe("session.welcome");
    if (full?.type === "session.welcome") {
      expect(full.warnings).toHaveLength(1);
      expect(isLowPowerWarning(full.warnings[0])).toBe(true);
    }
  });

  it("parses session state, transcripts, timer signals, tts.stop, warnings, errors", () => {
    expect(
      parseServerMessage(
        JSON.stringify({
          type: "session.state",
          state: "active_thinking",
          session_ms: 5000,
          turn_id: 3,
          mode: "system_design",
        }),
      ),
    ).toMatchObject({ type: "session.state", state: "active_thinking", turn_id: 3 });

    expect(
      parseServerMessage(
        JSON.stringify({
          type: "transcript.partial",
          turn_id: 2,
          speaker: "user",
          text: "cash layer",
        }),
      ),
    ).toEqual({
      type: "transcript.partial",
      turn_id: 2,
      speaker: "user",
      text: "cash layer",
    });

    expect(
      parseServerMessage(
        JSON.stringify({
          type: "transcript.final",
          turn_id: 2,
          speaker: "agent",
          status: "interrupted",
          text: "Good start",
          played_ms: 920,
        }),
      ),
    ).toMatchObject({
      type: "transcript.final",
      speaker: "agent",
      status: "interrupted",
      played_ms: 920,
    });

    expect(
      parseServerMessage(
        JSON.stringify({ type: "timer.signal", signal: "wrap_up", elapsed_ms: 3300000 }),
      ),
    ).toEqual({ type: "timer.signal", signal: "wrap_up", elapsed_ms: 3300000 });

    expect(
      parseServerMessage(
        JSON.stringify({ type: "tts.stop", turn_id: 4, reason: "barge_in" }),
      ),
    ).toEqual({ type: "tts.stop", turn_id: 4, reason: "barge_in" });

    expect(
      parseServerMessage(
        JSON.stringify({
          type: "error",
          code: "llm_timeout",
          message: "Timed out",
          recoverable: true,
        }),
      ),
    ).toEqual({
      type: "error",
      code: "llm_timeout",
      message: "Timed out",
      recoverable: true,
    });
  });

  it("rejects malformed json and unknown message shapes", () => {
    expect(parseServerMessage("not json")).toBeNull();
    expect(parseServerMessage(JSON.stringify({ type: "unknown.msg" }))).toBeNull();
    expect(
      parseServerMessage(JSON.stringify({ type: "session.state", state: "bogus" })),
    ).toBeNull();
    expect(parseServerMessage(JSON.stringify({ type: "tts.stop" }))).toBeNull();
  });

  it("round-trips binary frames through web/lib/codec.js", () => {
    const pcm = new Int16Array([0, 1200, -1200, 32767]);
    const wire = encodeAudioUp(5, 100, pcm);
    const decoded = decodeAudioFrame(wire);
    expect(decoded.msgType).toBe(MSG_AUDIO_UP);
    expect(decoded.seq).toBe(5);
    expect(decoded.tsMs).toBe(100);
    expect(decoded.sampleRate).toBe(16000);
    expect(decoded.endOfTurn).toBe(false);
    expect(decoded.pcm.byteLength).toBe(8);

    const eotWire = encodeFrame({
      msgType: MSG_AUDIO_DOWN,
      flags: FLAG_24KHZ | FLAG_END_OF_TURN,
      seq: 9,
      turnId: 3,
      tsMs: 360,
      pcm: new Uint8Array(0),
    });
    const decodedEot = decodeAudioFrame(eotWire);
    expect(decodedEot.sampleRate).toBe(24000);
    expect(decodedEot.endOfTurn).toBe(true);
    expect(decodedEot.turnId).toBe(3);
  });
});
