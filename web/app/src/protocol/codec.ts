import {
  FLAG_24KHZ,
  FLAG_END_OF_TURN,
  HEADER_SIZE,
  MAGIC,
  MSG_AUDIO_DOWN,
  MSG_AUDIO_UP,
  decodeFrame,
  encodeFrame,
} from "../../../lib/codec.js";

export {
  FLAG_24KHZ,
  FLAG_END_OF_TURN,
  HEADER_SIZE,
  MAGIC,
  MSG_AUDIO_DOWN,
  MSG_AUDIO_UP,
  decodeFrame,
  encodeFrame,
};

export interface DecodedAudioFrame {
  msgType: number;
  flags: number;
  seq: number;
  turnId: number;
  tsMs: number;
  pcm: Uint8Array;
  sampleRate: 16000 | 24000;
  endOfTurn: boolean;
}

export function encodeAudioUp(seq: number, tsMs: number, pcm: Int16Array | Uint8Array): Uint8Array {
  return encodeFrame({
    msgType: MSG_AUDIO_UP,
    flags: 0,
    seq,
    turnId: 0,
    tsMs,
    pcm,
  });
}

export function decodeAudioFrame(input: ArrayBuffer | Uint8Array): DecodedAudioFrame {
  const frame = decodeFrame(input);
  return {
    ...frame,
    sampleRate: (frame.flags & FLAG_24KHZ) !== 0 ? 24000 : 16000,
    endOfTurn: (frame.flags & FLAG_END_OF_TURN) !== 0,
  };
}
