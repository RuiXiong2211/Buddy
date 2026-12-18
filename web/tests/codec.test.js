import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { decodeFrame, encodeFrame, MSG_AUDIO_UP } from "../lib/codec.js";

const vectorsUrl = new URL("../../tests/fixtures/codec_vectors.json", import.meta.url);
const vectors = JSON.parse(readFileSync(vectorsUrl, "utf8"));

function fromHex(hex) {
  if (hex.length === 0) return new Uint8Array(0);
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

for (const vector of vectors.valid) {
  test(`golden valid vector: ${vector.name}`, () => {
    const spec = vector.frame;
    const frame = {
      msgType: spec.msg_type,
      flags: spec.flags,
      seq: spec.seq,
      turnId: spec.turn_id,
      tsMs: spec.ts_ms,
      pcm: fromHex(spec.pcm_hex),
    };
    const wire = fromHex(vector.wire_hex);
    assert.deepEqual(encodeFrame(frame), wire);
    assert.deepEqual(decodeFrame(wire), frame);
  });
}

for (const vector of vectors.invalid) {
  test(`golden invalid vector: ${vector.name}`, () => {
    assert.throws(() => decodeFrame(fromHex(vector.wire_hex)), RangeError);
  });
}

test("encodeFrame rejects invalid fields", () => {
  assert.throws(
    () => encodeFrame({ msgType: 3, flags: 0, seq: 0, turnId: 0, tsMs: 0, pcm: new Uint8Array(0) }),
    RangeError,
  );
  assert.throws(
    () =>
      encodeFrame({
        msgType: MSG_AUDIO_UP,
        flags: 4,
        seq: 0,
        turnId: 0,
        tsMs: 0,
        pcm: new Uint8Array(0),
      }),
    RangeError,
  );
  assert.throws(
    () =>
      encodeFrame({
        msgType: MSG_AUDIO_UP,
        flags: 0,
        seq: -1,
        turnId: 0,
        tsMs: 0,
        pcm: new Uint8Array(0),
      }),
    RangeError,
  );
  assert.throws(
    () =>
      encodeFrame({
        msgType: MSG_AUDIO_UP,
        flags: 0,
        seq: 0,
        turnId: 0,
        tsMs: 0,
        pcm: new Uint8Array([1]),
      }),
    RangeError,
  );
});

test("encodeFrame encodes Int16Array as little-endian PCM bytes", () => {
  const samples = new Int16Array([0, 1, -1, 32767, -32768]);
  const wire = encodeFrame({
    msgType: MSG_AUDIO_UP,
    flags: 0,
    seq: 1,
    turnId: 0,
    tsMs: 20,
    pcm: samples,
  });
  const expected = fromHex("a101000000000001000000000000001400000100ffffff7f0080");
  assert.deepEqual(wire, expected);

  const sub = samples.subarray(1, 4);
  const subWire = encodeFrame({
    msgType: MSG_AUDIO_UP,
    flags: 0,
    seq: 2,
    turnId: 0,
    tsMs: 40,
    pcm: sub,
  });
  assert.deepEqual(decodeFrame(subWire).pcm, fromHex("0100ffffff7f"));
});

test("encodeFrame rejects unsupported pcm input types", () => {
  for (const badPcm of [
    [0, 1, 2, 3],
    new Float32Array([0.5, -0.5]),
    new ArrayBuffer(4),
    "abcd",
    null,
    undefined,
  ]) {
    assert.throws(
      () =>
        encodeFrame({
          msgType: MSG_AUDIO_UP,
          flags: 0,
          seq: 0,
          turnId: 0,
          tsMs: 0,
          pcm: badPcm,
        }),
      TypeError,
    );
  }
});
