import assert from "node:assert/strict";
import { test } from "node:test";
import { floatToInt16 } from "../lib/pcm.js";

test("floatToInt16 clamps and scales", () => {
  const out = floatToInt16(new Float32Array([0, 1, -1, 2, -2]));
  assert.deepEqual(Array.from(out), [0, 32767, -32768, 32767, -32768]);
});
