// Turns recordings into what the models need: one channel, 16 kHz, 32-bit samples.

import { FLACDecoder } from '@wasm-audio-decoders/flac';

const RATE = 16_000;

export async function decode(file: Uint8Array): Promise<Float32Array> {
  const flac = String.fromCharCode(...file.subarray(0, 4)) === 'fLaC';
  const { samples, rate } = flac ? await fromFlac(file) : fromWav(file);
  return rate === RATE ? samples : resample(samples, rate, RATE);
}

async function fromFlac(file: Uint8Array): Promise<{ samples: Float32Array; rate: number }> {
  const decoder = new FLACDecoder();
  await decoder.ready;
  const { channelData, sampleRate } = await decoder.decodeFile(file);
  decoder.free();
  return { samples: channelData[0]!, rate: sampleRate };
}

/** The first channel, from 16, 24 or 32 bits, or from numbers with a decimal point. */
function fromWav(file: Uint8Array): { samples: Float32Array; rate: number } {
  const view = new DataView(file.buffer, file.byteOffset, file.byteLength);
  const parts = new Map<string, { at: number; size: number }>();
  for (let at = 12; at + 8 <= file.length && !parts.has('data'); ) {
    const size = view.getUint32(at + 4, true);
    parts.set(String.fromCharCode(...file.subarray(at, at + 4)), { at: at + 8, size: Math.min(size, file.length - at - 8) });
    at += 8 + size + (size % 2);
  }
  const { at: format } = parts.get('fmt ')!;
  const { at: data, size } = parts.get('data')!;
  const kind = view.getUint16(format, true);
  const real = (kind === 0xfffe ? view.getUint16(format + 24, true) : kind) === 3;
  const bits = view.getUint16(format + 14, true);
  const step = (bits / 8) * view.getUint16(format + 2, true);
  const read = (at: number) =>
    real ? view.getFloat32(at, true)
    : bits === 16 ? view.getInt16(at, true) / 2 ** 15
    : bits === 24 ? (view.getUint8(at) | (view.getUint8(at + 1) << 8) | (view.getInt8(at + 2) << 16)) / 2 ** 23
    : view.getInt32(at, true) / 2 ** 31;
  return { samples: Float32Array.from({ length: Math.floor(size / step) }, (_, i) => read(data + i * step)), rate: view.getUint32(format + 4, true) };
}

/** With a windowed sinc function that is 24 waves long on each side. */
function resample(samples: Float32Array, from: number, to: number): Float32Array {
  const divisor = (a: number, b: number): number => (b ? divisor(b, a % b) : a);
  const up = to / divisor(from, to);
  const down = from / divisor(from, to);
  const cut = Math.min(1, to / from) * 0.95;
  const half = Math.ceil(24 / cut);
  const weights = Array.from({ length: up }, (_, phase) => {
    const row = Float32Array.from({ length: 2 * half }, (_, k) => {
      const t = k - half + 1 - phase / up;
      const x = Math.PI * t * cut;
      return (t === 0 ? 1 : Math.sin(x) / x) * (0.5 + 0.5 * Math.cos((Math.PI * t) / (half + 1)));
    });
    const sum = row.reduce((a, b) => a + b);
    return row.map((w) => w / sum);
  });
  const result = new Float32Array(Math.floor((samples.length * up) / down));
  for (let i = 0; i < result.length; i++) {
    const row = weights[(i * down) % up]!;
    const first = Math.floor((i * down) / up) - half + 1;
    let sum = 0;
    for (let k = 0; k < row.length; k++) sum += row[k]! * (samples[first + k] ?? 0);
    result[i] = sum;
  }
  return result;
}
