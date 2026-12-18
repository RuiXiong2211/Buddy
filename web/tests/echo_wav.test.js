import assert from "node:assert/strict";
import { test } from "node:test";
import { concatFloat32, encodeWav } from "../bench/echo_wav.js";

test("concatFloat32 joins chunks in order", () => {
  const out = concatFloat32([new Float32Array([1, 2]), new Float32Array([]), new Float32Array([3])]);
  assert.deepEqual(Array.from(out), [1, 2, 3]);
});

test("encodeWav writes a mono 16-bit PCM header and samples", () => {
  const wav = encodeWav(new Float32Array([0, 1, -1]), 48000);
  const view = new DataView(wav);
  const text = (offset) => String.fromCharCode(...new Uint8Array(wav, offset, 4));
  assert.equal(wav.byteLength, 44 + 6);
  assert.equal(text(0), "RIFF");
  assert.equal(text(8), "WAVE");
  assert.equal(text(36), "data");
  assert.equal(view.getUint32(4, true), 36 + 6);
  assert.equal(view.getUint16(20, true), 1);
  assert.equal(view.getUint16(22, true), 1);
  assert.equal(view.getUint32(24, true), 48000);
  assert.equal(view.getUint32(28, true), 96000);
  assert.equal(view.getUint16(34, true), 16);
  assert.equal(view.getUint32(40, true), 6);
  assert.deepEqual(Array.from(new Int16Array(wav, 44)), [0, 32767, -32768]);
});
