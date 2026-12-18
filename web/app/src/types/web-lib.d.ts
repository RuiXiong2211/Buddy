declare module "*lib/codec.js" {
  export const MAGIC: number;
  export const HEADER_SIZE: number;
  export const MSG_AUDIO_UP: number;
  export const MSG_AUDIO_DOWN: number;
  export const FLAG_24KHZ: number;
  export const FLAG_END_OF_TURN: number;

  export interface RawAudioFrameInput {
    msgType: number;
    flags: number;
    seq: number;
    turnId: number;
    tsMs: number;
    pcm: Uint8Array | Int16Array;
  }

  export interface RawAudioFrame {
    msgType: number;
    flags: number;
    seq: number;
    turnId: number;
    tsMs: number;
    pcm: Uint8Array;
  }

  export function encodeFrame(frame: RawAudioFrameInput): Uint8Array;
  export function decodeFrame(input: ArrayBuffer | Uint8Array): RawAudioFrame;
}

declare module "*lib/pcm.js" {
  export function floatToInt16(samples: Float32Array | number[]): Int16Array;
}
