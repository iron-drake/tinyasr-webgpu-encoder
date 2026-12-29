// What an encoder consists of: weights that go to the GPU once, and jobs that run for every phrase.

import { dense, type ModelFile, type Tensor } from '../tzf.ts';
import type { Program } from './wgsl.ts';

/** Where things are in the memory for one phrase, in vec4s, and how many frames it has. */
export interface Layout {
  /** Frames of the sound's features, 100 per second. */
  features: number;
  /** Frames after the front end, 50 per second. */
  frames: number;
  /** Frames of the result, 25 per second. */
  results: number;
  at: Record<string, number>;
  size: number;
}

type Value = number | ((layout: Layout) => number);

export interface Job {
  name: string;
  program: Program;
  values: Record<string, Value>;
  groups: (layout: Layout) => readonly [number, number?, number?];
}

export interface Plan {
  jobs: Job[];
  weights: Weights;
  /** `language`: its number in the model. */
  layout(features: number, language: number): Layout;
  /** Channels of the result, which is at \`at.result\`, frame by frame. */
  width: number;
  /** The longest phrase, in frames of its features. */
  longest: number;
}

export const blocks = (frames: number) => Math.ceil(frames / 4);

/** Hands out memory, piece by piece. */
export class Space {
  size = 0;
  readonly at: Record<string, number> = {};
  take(name: string, vectors: number): number {
    // A multiple of 256 bytes, because what goes in from outside and comes out has to start at one.
    this.at[name] = this.size;
    this.size += Math.ceil(vectors / 16) * 16;
    return this.at[name];
  }
  /** Runs all of these from the same place on, because none is needed at the same time as another. */
  share(...groups: (() => void)[]): void {
    const start = this.size;
    let end = start;
    for (const group of groups) {
      this.size = start;
      group();
      end = Math.max(end, this.size);
    }
    this.size = end;
  }
}

/** Collects the weights for the GPU: 4-bit codes as they are in the file, and 32-bit numbers. */
export class Weights {
  readonly codes: { at: number; bytes: Uint8Array<ArrayBuffer> }[] = [];
  readonly numbers: { at: number; values: Float32Array<ArrayBuffer> }[] = [];
  codeBytes = 0;
  count = 0;
  #model?: ModelFile;

  constructor(model: ModelFile) {
    this.#model = model;
  }

  /** Lets go of the model file, once everything is on the GPU. */
  forget(): void {
    this.codes.length = this.numbers.length = 0;
    this.#model = undefined;
  }

  tensor(name: string): Tensor {
    const tensor = this.#model?.tensors.get(name);
    if (!tensor) throw new Error(`the model file has no "${name}".`);
    return tensor;
  }

  /** The values of a tensor. */
  values = (name: string) => dense(this.tensor(name));
  value = (name: string) => this.values(name)[0]!;
  setting(name: string): number {
    const value = this.#model?.settings.get(name);
    if (value === undefined) throw new Error(`the model file does not say "${name}".`);
    return value;
  }

  /** Puts numbers into the memory of the GPU. Returns where, always a multiple of four. */
  put(values: Float32Array<ArrayBuffer>): number {
    const at = this.count;
    this.numbers.push({ at, values });
    this.count += Math.ceil(values.length / 4) * 4;
    return at;
  }

  /** A matrix with 4-bit weights and its bias, as inputs of a program. */
  matrix(name: string, weight: string, bias?: string): Record<string, number> {
    const tensor = this.tensor(weight);
    if (tensor.bits !== 4 || tensor.group !== 64) throw new Error(`"${weight}" is stored in an unexpected way.`);
    const codes = this.codeBytes / 16;
    this.codes.push({ at: this.codeBytes, bytes: tensor.bytes });
    this.codeBytes += tensor.bytes.length;
    const scales = this.put(tensor.scales);
    return {
      [`${name}.codes`]: codes,
      [`${name}.scales`]: scales,
      ...(bias && { [`${name}.bias`]: this.put(this.values(bias)) }),
    };
  }

  /** How many channels go into a matrix with 4-bit weights, with what fills up its rows. */
  inputs = (name: string) => Math.ceil(this.tensor(name).width / 64) * 64;
}

/** A 32-bit number as the whole number with the same bits. */
export const bits = (value: number) => new Uint32Array(Float32Array.of(value).buffer)[0]!;
