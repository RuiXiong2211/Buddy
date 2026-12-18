export const MAGIC = 0xa1;
export const HEADER_SIZE = 16;
export const MSG_AUDIO_UP = 0x01;
export const MSG_AUDIO_DOWN = 0x02;
export const FLAG_24KHZ = 0x0001;
export const FLAG_END_OF_TURN = 0x0002;

const KNOWN_FLAGS = FLAG_24KHZ | FLAG_END_OF_TURN;
const MAX_U32 = 0xffffffff;

function validateFields(msgType, flags, seq, turnId, tsMs, pcmLength) {
  if (msgType !== MSG_AUDIO_UP && msgType !== MSG_AUDIO_DOWN) {
    throw new RangeError(`invalid msgType: ${msgType}`);
  }
  if (!Number.isInteger(flags) || flags < 0 || (flags & ~KNOWN_FLAGS) !== 0) {
    throw new RangeError(`invalid flags: ${flags}`);
  }
  for (const [name, value] of [
    ["seq", seq],
    ["turnId", turnId],
    ["tsMs", tsMs],
  ]) {
    if (!Number.isInteger(value) || value < 0 || value > MAX_U32) {
      throw new RangeError(`${name} out of uint32 range: ${value}`);
    }
  }
  if (pcmLength % 2 !== 0) {
    throw new RangeError(`pcm byte length must be even, got ${pcmLength}`);
  }
}

function toPcmBytes(pcm) {
  if (pcm instanceof Uint8Array) {
    return pcm;
  }
  if (pcm instanceof Int16Array) {
    const out = new Uint8Array(pcm.length * 2);
    const view = new DataView(out.buffer);
    for (let i = 0; i < pcm.length; i++) {
      view.setInt16(i * 2, pcm[i], true);
    }
    return out;
  }
  throw new TypeError("pcm must be a Uint8Array or Int16Array");
}

export function encodeFrame({ msgType, flags, seq, turnId, tsMs, pcm }) {
  const payload = toPcmBytes(pcm);
  validateFields(msgType, flags, seq, turnId, tsMs, payload.byteLength);
  const out = new Uint8Array(HEADER_SIZE + payload.byteLength);
  const view = new DataView(out.buffer, out.byteOffset, out.byteLength);
  view.setUint8(0, MAGIC);
  view.setUint8(1, msgType);
  view.setUint16(2, flags, false);
  view.setUint32(4, seq, false);
  view.setUint32(8, turnId, false);
  view.setUint32(12, tsMs, false);
  out.set(payload, HEADER_SIZE);
  return out;
}

export function decodeFrame(input) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  if (bytes.byteLength < HEADER_SIZE) {
    throw new RangeError(`frame too short: ${bytes.byteLength} bytes`);
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = view.getUint8(0);
  if (magic !== MAGIC) {
    throw new RangeError(`invalid magic: ${magic}`);
  }
  const msgType = view.getUint8(1);
  const flags = view.getUint16(2, false);
  const seq = view.getUint32(4, false);
  const turnId = view.getUint32(8, false);
  const tsMs = view.getUint32(12, false);
  const pcm = bytes.slice(HEADER_SIZE);
  validateFields(msgType, flags, seq, turnId, tsMs, pcm.byteLength);
  return { msgType, flags, seq, turnId, tsMs, pcm };
}
