// From sound to text. The encoder runs on the GPU if there is one that calculates correctly, everything else on the CPU.

import type { Engine, Special, Speech } from './engine.ts';
import { GpuEncoder } from './gpu/encoder.ts';
import { usualBonus } from './terms.ts';
import { languageNumber, readModel, withoutEncoder } from './tzf.ts';

export interface Transcript {
  text: string;
  /** How sure the model is of its tokens on average, as a log-probability. */
  sureness: number;
  milliseconds: { features: number; encoder: number; decoder: number; all: number };
}

export interface Settings {
  file: Uint8Array<ArrayBuffer>;
  /** One of the languages of the model, such as "en" or "ja". */
  language: string;
  engine: Engine;
  /** Without one, everything runs on the CPU. */
  device?: GPUDevice;
}

/**
 * How much less likely it becomes at every step that there is nothing. Without this, the English model leaves out every
 * fifth reply in a meeting, such as "Yeah.". With more, the models write words for every cough. Measured for Tabtitles.
 */
const EAGER: Record<string, number> = { en: 1.5, ru: 1 };
const USUALLY_EAGER = 0.5;

/** The CPU rounds more than the GPU, so they never agree completely: 1.4 % apart is usual, and 3 % the most so far. */
const TOLERANCE = 0.1;

export class Recognizer {
  readonly language: string;
  /** What the GPU needs to get ready, in milliseconds. */
  readonly preparation?: number;
  readonly #speech: Speech;
  readonly #gpu?: GpuEncoder;
  /** The number of the language in the model, for the GPU. */
  readonly #number: number;

  private constructor(language: string, speech: Speech, gpu?: GpuEncoder, number = 0, preparation?: number) {
    this.language = language;
    this.#speech = speech;
    this.#gpu = gpu;
    this.#number = number;
    this.preparation = preparation;
  }

  static async create({ file, language, engine, device }: Settings): Promise<Recognizer> {
    if (!device) return new Recognizer(language, engine.open(file, true));
    const startedAt = performance.now();
    const model = readModel(file);
    const number = languageNumber(model, language);
    const gpu = await GpuEncoder.create(device, model);
    // The first phrase takes longer, so it should be one that nobody waits for.
    await gpu.encode(new Float32Array(80 * 100), number);
    return new Recognizer(language, engine.open(withoutEncoder(model), false), gpu, number, performance.now() - startedAt);
  }

  /** Terms to prefer from now on, in all of their forms. */
  expect(terms: readonly string[], bonus = usualBonus(terms.length)): Special {
    return this.#speech.expect(terms.map((term) => term.normalize('NFKC')), this.language, bonus);
  }

  /**
   * `audio`: 16 kHz. `quick`: the text is written with about half the work, and finds slightly fewer terms. That is enough
   * for a text that will soon be replaced, because somebody is still talking.
   */
  async transcribe(audio: Float32Array, { quick = false } = {}): Promise<Transcript> {
    const [a, features] = [performance.now(), this.#speech.features(audio)];
    const b = performance.now();
    const encoded = await this.#encode(features);
    const c = performance.now();
    const written = this.write(encoded, quick);
    const d = performance.now();
    return { ...written, milliseconds: { features: b - a, encoder: c - b, decoder: d - c, all: d - a } };
  }

  /** What the encoder makes of some sound: 512 numbers for every 40 ms. */
  encode = (audio: Float32Array) => this.#encode(this.#speech.features(audio));

  /** Writes the text from that, on the CPU. */
  write = (encoded: Float32Array, quick = false) => this.#speech.decode(encoded, this.language, EAGER[this.language] ?? USUALLY_EAGER, quick);

  /** What the GPU does with its time, see `GpuEncoder`. */
  profile = async (audio: Float32Array, rounds: number) => [...((await this.#gpu?.profile(this.#speech.features(audio), this.#number, rounds)) ?? [])];

  async #encode(features: Float32Array<ArrayBuffer>): Promise<Float32Array<ArrayBuffer>> {
    // Less than 0.16 s is too short for the first convolutions.
    if (features.length < 16 * 80) return new Float32Array();
    return this.#gpu ? (await this.#gpu.encode(features, this.#number)).values : this.#speech.encode(this.language);
  }

  close(): void {
    this.#speech.close();
    this.#gpu?.destroy();
  }
}

/** How far two results of the encoder are apart: 0 if they are the same, 1 if one could as well be silence. */
export function difference(one: Float32Array, other: Float32Array): number {
  if (one.length !== other.length) return Infinity;
  let apart = 0;
  let all = 0;
  for (let i = 0; i < one.length; i++) {
    apart += (one[i]! - other[i]!) ** 2;
    all += other[i]! ** 2;
  }
  return Math.sqrt(apart / all);
}

/** Some drivers calculate wrongly without a word. */
export async function agree(gpu: Recognizer, cpu: Recognizer, clip: Float32Array): Promise<{ ok: boolean; difference: number }> {
  const apart = difference(await gpu.encode(clip), await cpu.encode(clip));
  return { ok: apart < TOLERANCE, difference: apart };
}

/**
 * A recognizer on the GPU, if that agrees with the CPU about a short clip, otherwise on the CPU. `problem` is why the GPU
 * is not used. `makeEngine` is called twice, so that the memory of the engine that only compares can be given back.
 * `imitated`: also use a GPU that the browser only imitates, which is slower than the CPU itself. For tests.
 */
export async function best(
  { imitated: allowed, ...settings }: Omit<Settings, 'engine' | 'device'> & { imitated?: boolean },
  makeEngine: () => Promise<Engine>,
  clip: Float32Array,
): Promise<{ recognizer: Recognizer; gpu: string; problem?: string }> {
  const { device, name: gpu, imitated, problem } = await findGpu();
  const cpu = await Recognizer.create({ ...settings, engine: await makeEngine() });
  if (!device) return { recognizer: cpu, gpu, problem };
  if (imitated && !allowed) {
    device.destroy();
    return { recognizer: cpu, gpu, problem: 'This browser only imitates a GPU.' };
  }
  let recognizer: Recognizer | undefined;
  try {
    recognizer = await Recognizer.create({ ...settings, engine: await makeEngine(), device });
    const { ok, difference } = await agree(recognizer, cpu, clip);
    if (!ok) throw new Error(`it calculates wrongly: ${Math.round(difference * 100)} % off.`);
  } catch (error) {
    recognizer?.close();
    device.destroy();
    return { recognizer: cpu, gpu, problem: `The GPU cannot be used: ${(error as Error).message}` };
  }
  cpu.close();
  return { recognizer, gpu };
}

/** Some drivers never answer. */
const PATIENCE = 5000;

export async function findGpu(): Promise<{ device?: GPUDevice; name: string; imitated?: boolean; problem?: string }> {
  if (!isSecureContext) return { name: '', problem: 'Browsers only let https:// pages and localhost use the GPU.' };
  if (!navigator.gpu) return { name: '', problem: 'This browser does not offer WebGPU.' };
  const tooLate = new Promise<null>((resolve) => setTimeout(resolve, PATIENCE, null));
  const adapter = await Promise.race([navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }).catch(() => null), tooLate]);
  if (!adapter) return { name: '', problem: 'The browser found no GPU that it can use.' };
  const { vendor, architecture, description, isFallbackAdapter: imitated }: Partial<GPUAdapterInfo> = adapter.info ?? {};
  const name = `${[vendor, architecture, description].filter(Boolean).join(' ') || 'unnamed'}${imitated ? ' (imitated on the CPU)' : ''}`;
  // The clock is only for measuring.
  const requiredFeatures: GPUFeatureName[] = adapter.features.has('timestamp-query') ? ['timestamp-query'] : [];
  try {
    return { device: await adapter.requestDevice({ requiredFeatures }), name, imitated };
  } catch (error) {
    return { name, problem: `The GPU cannot be used: ${(error as Error).message}` };
  }
}
