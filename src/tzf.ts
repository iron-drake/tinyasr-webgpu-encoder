// Reads the model files of TinyASR (.tzf, unpacked): settings, texts, and tensors with 32-bit numbers or with 4-bit or
// 8-bit codes that share a scale in groups. The original reader is `Tensors` in TinyASR's src/model.rs.

export interface Tensor {
  dims: number[];
  /** Numbers per row, and rows. */
  width: number;
  rows: number;
  /** 32 for plain numbers, otherwise the size of a code. */
  bits: 32 | 8 | 4;
  /** So many neighbours in a row share a scale. Rows of codes are filled up to a multiple of it. */
  group: number;
  /** The numbers or codes as they are in the file. Codes of 4 bits: 8 means zero, and the first one is in the low half. */
  bytes: Uint8Array<ArrayBuffer>;
  scales: Float32Array<ArrayBuffer>;
}

export interface ModelFile {
  file: Uint8Array<ArrayBuffer>;
  /** Where the list of tensors begins and ends, and where each of them does. */
  list: { begin: number; end: number; entries: Map<string, { begin: number; end: number }> };
  settings: Map<string, number>;
  texts: Map<string, string>;
  tensors: Map<string, Tensor>;
  /** What the decoder can write. */
  pieces: string[];
}

const VERSIONS = ['TZF3', 'TZF4', 'TZF5', 'TZF6', 'TZF7'];

export function readModel(file: Uint8Array<ArrayBuffer>): ModelFile {
  const view = new DataView(file.buffer, file.byteOffset, file.byteLength);
  const decoder = new TextDecoder();
  let at = 0;
  const u8 = () => view.getUint8(at++);
  const u32 = () => view.getUint32((at += 4) - 4, true);
  const i32 = () => view.getInt32((at += 4) - 4, true);
  const take = (bytes: number) => {
    if (at + bytes > file.length) throw new Error('the model file is cut off.');
    return file.subarray(at, (at += bytes));
  };
  const text = () => decoder.decode(take(view.getUint16((at += 2) - 2, true)));
  const align = () => void (at = Math.ceil(at / 4) * 4);
  const map = <Value>(value: () => Value) => new Map(Array.from({ length: u32() }, () => [text(), value()] as const));

  if (!VERSIONS.includes(decoder.decode(take(4)))) throw new Error('this is not a model file of TinyASR.');
  const settings = map(i32);
  const texts = map(text);
  const list: ModelFile['list'] = { begin: at, end: 0, entries: new Map() };
  const tensor = (): Tensor => {
    const coded = u8() === 1;
    const dims = Array.from({ length: u8() }, u32);
    const count = dims.reduce((a, b) => a * b, 1);
    const rows = dims[0] ?? 1;
    const width = count / rows;
    if (!coded) {
      align();
      return { dims, rows, width, bits: 32, group: width, bytes: take(count * 4), scales: new Float32Array() };
    }
    const bits = u8() as 8 | 4;
    const group = u32();
    const half = u8() === 1; // the scales have 16 bits
    align();
    const filled = Math.ceil(width / group) * group;
    const bytes = take((rows * filled * bits) / 8);
    align();
    const packed = take(((rows * filled) / group) * (half ? 2 : 4));
    const numbers = new DataView(packed.buffer, packed.byteOffset, packed.byteLength);
    const scales = Float32Array.from({ length: (rows * filled) / group }, (_, i) =>
      half ? float16(numbers.getUint16(i * 2, true)) : numbers.getFloat32(i * 4, true),
    );
    return { dims, rows, width, bits, group, bytes, scales };
  };
  const tensors = new Map(
    Array.from({ length: u32() }, () => {
      const begin = at;
      const name = text();
      const entry = [name, tensor()] as const;
      list.entries.set(name, { begin, end: at });
      return entry;
    }),
  );
  list.end = at;
  const pieces = Array.from({ length: u32() }, text);
  return { file, list, settings, texts, tensors, pieces };
}

/** The number of a language in the model: "ja", or "zh" for the first one of "zh-Hans" and "zh-Hant". */
export function languageNumber({ texts }: ModelFile, language: string): number {
  const codes = [...texts].filter(([key]) => /^lang\.\d+$/.test(key)).map(([, code]) => code);
  const same = codes.indexOf(language);
  const number = same < 0 ? codes.findIndex((code) => code.split(/[-_]/)[0] === language) : same;
  if (number < 0) throw new Error(`this model does not know "${language}", only ${codes.join(', ')}.`);
  return number;
}

function float16(half: number): number {
  const sign = half & 0x8000 ? -1 : 1;
  const exponent = (half >> 10) & 31;
  const fraction = half & 1023;
  if (exponent === 31) return fraction ? NaN : sign * Infinity;
  return exponent ? sign * 2 ** (exponent - 15) * (1 + fraction / 1024) : sign * 2 ** -14 * (fraction / 1024);
}

/** All values of a tensor as 32-bit numbers, without what fills up the rows. */
export function dense({ bytes, scales, bits, group, rows, width }: Tensor): Float32Array<ArrayBuffer> {
  if (bits === 32) return new Float32Array(bytes.slice().buffer);
  const values = new Float32Array(rows * width);
  const filled = Math.ceil(width / group) * group;
  for (let row = 0, to = 0; row < rows; row++) {
    for (let column = 0; column < width; column++, to++) {
      const i = row * filled + column;
      const code = bits === 8 ? (bytes[i]! << 24) >> 24 : ((bytes[i >> 1]! >> (i % 2 ? 4 : 0)) & 15) - 8;
      values[to] = code * scales[Math.floor(i / group)]!;
    }
  }
  return values;
}

/**
 * The same file without the encoder, for a decoder on the CPU: 2 to 18 MB instead of 37 to 50. The numbers of a tensor
 * have to start at a multiple of four, so every entry keeps its distance to one.
 */
export function withoutEncoder({ file, list }: ModelFile): Uint8Array<ArrayBuffer> {
  const kept = [...list.entries].filter(([name]) => !name.startsWith('encoder')).map(([, entry]) => entry);
  const size = list.begin + 4 + kept.reduce((sum, { begin, end }) => sum + end - begin + 8, 0) + file.length - list.end;
  const result = new Uint8Array(size);
  const view = new DataView(result.buffer);
  result.set(file.subarray(0, list.begin));
  view.setUint32(list.begin, kept.length, true);
  let at = list.begin + 4;
  for (const { begin, end } of kept) {
    // Names cannot be made longer, so the entry is written anew: its head, and then what is aligned.
    at = copyEntry(file, begin, end, result, at);
  }
  result.set(file.subarray(list.end), at);
  return result.subarray(0, at + file.length - list.end);
}

/** Copies the entry of a tensor to another place, where the gaps before its numbers may have another size. */
function copyEntry(file: Uint8Array, begin: number, end: number, to: Uint8Array, start: number): number {
  const view = new DataView(file.buffer, file.byteOffset, file.byteLength);
  const aligned = (at: number) => Math.ceil(at / 4) * 4;
  let from = begin;
  let at = start;
  const copy = (bytes: number) => {
    to.set(file.subarray(from, from + bytes), at);
    from += bytes;
    at += bytes;
  };
  const gap = () => {
    from = aligned(from);
    at = aligned(at);
  };
  const name = 2 + view.getUint16(begin, true);
  const coded = view.getUint8(begin + name) === 1;
  const count = view.getUint8(begin + name + 1);
  const dims = Array.from({ length: count }, (_, i) => view.getUint32(begin + name + 2 + 4 * i, true));
  copy(name + 2 + 4 * count);
  if (coded) {
    const bits = view.getUint8(from);
    const group = view.getUint32(from + 1, true);
    copy(6);
    gap();
    const width = dims.slice(1).reduce((a, b) => a * b, 1);
    copy((dims[0]! * Math.ceil(width / group) * group * bits) / 8);
  }
  gap();
  copy(end - from);
  return at;
}
