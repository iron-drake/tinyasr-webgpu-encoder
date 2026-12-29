// Runs an encoder on the GPU: weights and programs go there once, and then every phrase is one submission with one
// answer to wait for.

import type { ModelFile } from '../tzf.ts';
import type { Layout, Plan } from './plan.ts';
import { Weights } from './plan.ts';
import type { Program } from './wgsl.ts';
import { zapformer } from './zapformer.ts';
import { zipformer } from './zipformer.ts';

/** Every job has its own numbers, and they have to start at a multiple of this many bytes. */
const NUMBERS = 256;

export interface Encoded {
  /** Frame by frame, \`width\` numbers each. */
  values: Float32Array<ArrayBuffer>;
  frames: number;
  width: number;
}

/** What is in the memory of the GPU after one of the jobs, for tests. */
export interface Probe {
  after: string;
  /** The place in vec4s, how many of them. */
  from: (layout: Layout) => number;
  size: (layout: Layout) => number;
}

export function planFor(model: ModelFile): Plan {
  return (model.settings.get('arch') === 1 ? zapformer : zipformer)(new Weights(model));
}

export class GpuEncoder {
  readonly plan: Plan;
  readonly device: GPUDevice;
  readonly #pipelines: GPUComputePipeline[];
  readonly #layout: GPUBindGroupLayout;
  readonly #codes: GPUBuffer;
  readonly #numbers: GPUBuffer;
  readonly #inputs: GPUBuffer;
  #memory?: GPUBuffer;
  #answer?: GPUBuffer;
  #group?: GPUBindGroup;
  /** The phrase before this one. They share the memory, so each has to wait for the last. */
  #busy: Promise<unknown> = Promise.resolve();
  /** Why the GPU cannot be used any more. */
  #lost?: string;

  private constructor(device: GPUDevice, plan: Plan, pipelines: GPUComputePipeline[], layout: GPUBindGroupLayout) {
    this.device = device;
    this.plan = plan;
    this.#pipelines = pipelines;
    this.#layout = layout;
    const { weights, jobs } = plan;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    this.#codes = device.createBuffer({ label: 'codes', size: weights.codeBytes, usage });
    for (const { at, bytes } of weights.codes) device.queue.writeBuffer(this.#codes, at, bytes);
    this.#numbers = device.createBuffer({ label: 'numbers', size: weights.count * 4, usage });
    for (const { at, values } of weights.numbers) device.queue.writeBuffer(this.#numbers, at * 4, values);
    weights.forget();
    void device.lost.then(({ message }) => (this.#lost = `the browser lost the GPU. ${message}`));
    this.#inputs = device.createBuffer({ label: 'inputs', size: jobs.length * NUMBERS, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  static async create(device: GPUDevice, model: ModelFile): Promise<GpuEncoder> {
    const plan = planFor(model);
    const storage = (binding: number, type: GPUBufferBindingType): GPUBindGroupLayoutEntry => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } });
    const layout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: NUMBERS } },
        storage(1, 'read-only-storage'), storage(2, 'read-only-storage'), storage(3, 'read-only-storage'), storage(4, 'storage'),
      ],
    });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    // Layers of the same size share their program.
    const made = new Map<string, Promise<GPUComputePipeline>>();
    const make = ({ code }: Program, label: string) => {
      let pipeline = made.get(code);
      if (!pipeline) {
        const module = device.createShaderModule({ label, code });
        pipeline = device.createComputePipelineAsync({ label, layout: pipelineLayout, compute: { module, entryPoint: 'main' } }).catch(async (error: Error) => {
          const problems = (await module.getCompilationInfo()).messages.map(({ lineNum, message }) => `${lineNum}: ${message} | ${code.split('\n')[lineNum - 1]?.trim().slice(0, 200)}`);
          throw new Error(`"${label}" does not compile: ${error.message}\n${problems.join('\n')}`);
        });
        made.set(code, pipeline);
      }
      return pipeline;
    };
    const pipelines = await Promise.all(plan.jobs.map(({ name, program }) => make(program, name)));
    return enoughMemory(device, () => new GpuEncoder(device, plan, pipelines, layout));
  }

  /** How many different programs there are. */
  get programs(): number {
    return new Set(this.#pipelines).size;
  }

  /** From the features of a phrase (80 numbers per frame) to what the decoder reads. `language`: its number in the model. */
  encode(features: Float32Array<ArrayBuffer>, language: number, probes: Probe[] = [], seen: Float32Array[] = []): Promise<Encoded> {
    const result = this.#busy.then(() => this.#run(features, language, probes, seen)).catch((error: Error) => {
      throw this.#lost ? new Error(this.#lost, { cause: error }) : error;
    });
    this.#busy = result.catch(() => {});
    return result;
  }

  async #run(features: Float32Array<ArrayBuffer>, language: number, probes: Probe[], seen: Float32Array[]): Promise<Encoded> {
    const { device, plan } = this;
    const layout = await this.#prepare(features, language);
    const memory = this.#memory!;
    const answer = this.#answer!;

    const encoder = device.createCommandEncoder();
    const copies: { buffer: GPUBuffer; probe: number }[] = [];
    let pass = encoder.beginComputePass();
    for (const [i, job] of plan.jobs.entries()) {
      this.#dispatch(pass, i, layout);
      for (const [p, probe] of probes.entries()) {
        if (probe.after !== job.name) continue;
        pass.end();
        const size = probe.size(layout) * 16;
        const buffer = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        encoder.copyBufferToBuffer(memory, probe.from(layout) * 16, buffer, 0, size);
        copies.push({ buffer, probe: p });
        pass = encoder.beginComputePass();
      }
    }
    pass.end();
    const size = layout.results * plan.width * 4;
    encoder.copyBufferToBuffer(memory, layout.at.result! * 16, answer, 0, size);
    device.queue.submit([encoder.finish()]);

    for (const { buffer, probe } of copies) {
      seen[probe] = new Float32Array(await read(device, buffer, buffer.size));
      buffer.destroy();
    }
    return { values: new Float32Array(await read(device, answer, size)), frames: layout.results, width: plan.width };
  }

  /** Sends the features of a phrase to the GPU, and the numbers for every job. */
  async #prepare(features: Float32Array<ArrayBuffer>, language: number): Promise<Layout> {
    const { device, plan } = this;
    const count = features.length / 80;
    if (count > plan.longest) throw new Error(`this is longer than ${plan.longest / 100} seconds.`);
    const layout = plan.layout(count, language);
    await this.#reserve(layout);
    const inputs = new Uint32Array((plan.jobs.length * NUMBERS) / 4);
    for (const [i, { program, values, name }] of plan.jobs.entries()) {
      for (const [k, key] of program.names.entries()) {
        const value = values[key];
        if (value === undefined) throw new Error(`"${name}" does not know "${key}".`);
        const number = typeof value === 'number' ? value : value(layout);
        if (!Number.isInteger(number) || number < 0) throw new Error(`"${name}" got ${number} as "${key}".`);
        inputs[(i * NUMBERS) / 4 + k] = number;
      }
    }
    device.queue.writeBuffer(this.#inputs, 0, inputs);
    device.queue.writeBuffer(this.#memory!, layout.at.features! * 16, features);
    return layout;
  }

  #dispatch(pass: GPUComputePassEncoder, i: number, layout: Layout): void {
    pass.setPipeline(this.#pipelines[i]!);
    pass.setBindGroup(0, this.#group!, [i * NUMBERS]);
    pass.dispatchWorkgroups(...(this.plan.jobs[i]!.groups(layout) as [number, number?, number?]));
  }

  /**
   * How long the GPU works on every kind of job for a phrase, in milliseconds, if it has a clock for that. Every job runs
   * by itself here, so all of them together take longer than usual.
   */
  profile(features: Float32Array<ArrayBuffer>, language: number, rounds: number): Promise<Map<string, number> | undefined> {
    const result = this.#busy.then(() => this.#profile(features, language, rounds));
    this.#busy = result.catch(() => {});
    return result;
  }

  async #profile(features: Float32Array<ArrayBuffer>, language: number, rounds: number): Promise<Map<string, number> | undefined> {
    const { device, plan } = this;
    if (!device.features.has('timestamp-query')) return undefined;
    const layout = await this.#prepare(features, language);
    const count = plan.jobs.length * 2;
    const clock = device.createQuerySet({ type: 'timestamp', count });
    const times = device.createBuffer({ size: count * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const answer = device.createBuffer({ size: count * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const sums = new Map<string, number>();
    for (let round = 0; round < rounds; round++) {
      const encoder = device.createCommandEncoder();
      for (let i = 0; i < plan.jobs.length; i++) {
        const pass = encoder.beginComputePass({ timestampWrites: { querySet: clock, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } });
        this.#dispatch(pass, i, layout);
        pass.end();
      }
      encoder.resolveQuerySet(clock, 0, count, times, 0);
      encoder.copyBufferToBuffer(times, 0, answer, 0, count * 8);
      device.queue.submit([encoder.finish()]);
      const nanoseconds = new BigUint64Array(await read(device, answer, count * 8));
      for (const [i, { name }] of plan.jobs.entries()) {
        const kind = name.replace(/^\d+\.(\d+\.)?/, '');
        // Browsers round these times, so the end can seem to be before the beginning.
        sums.set(kind, (sums.get(kind) ?? 0) + Number(nanoseconds[2 * i + 1]! - nanoseconds[2 * i]!) / 1e6 / rounds);
      }
    }
    for (const each of [clock, times, answer]) each.destroy();
    return sums;
  }

  /** Memory for a phrase. It only grows, so that most phrases need no new one. */
  async #reserve({ size, results }: Layout): Promise<void> {
    const { device, plan } = this;
    const bytes = size * 16;
    if (!this.#memory || this.#memory.size < bytes) {
      this.#memory?.destroy();
      this.#memory = this.#group = undefined;
      const room = Math.min(Math.ceil((bytes * 1.25) / 65536) * 65536, Math.max(bytes, device.limits.maxStorageBufferBindingSize));
      const memory = await enoughMemory(device, () => device.createBuffer({ label: 'memory', size: room, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC }));
      this.#memory = memory;
      this.#group = device.createBindGroup({
        layout: this.#layout,
        entries: [{ buffer: this.#inputs, size: NUMBERS }, { buffer: this.#codes }, { buffer: this.#numbers }, { buffer: this.#numbers }, { buffer: memory }].map((resource, binding) => ({ binding, resource })),
      });
    }
    const answer = results * plan.width * 4;
    if (!this.#answer || this.#answer.size < answer) {
      this.#answer?.destroy();
      this.#answer = undefined;
      this.#answer = await enoughMemory(device, () => device.createBuffer({ label: 'answer', size: Math.ceil((answer * 1.25) / 65536) * 65536, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
    }
  }

  destroy(): void {
    for (const buffer of [this.#codes, this.#numbers, this.#inputs, this.#memory, this.#answer]) buffer?.destroy();
  }
}

/**
 * Makes something in the memory of the GPU. Without this, nobody would notice that there is not enough of it: the GPU
 * would simply do nothing, and the answer to the last phrase would be read again.
 */
async function enoughMemory<Made>(device: GPUDevice, make: () => Made): Promise<Made> {
  device.pushErrorScope('validation');
  device.pushErrorScope('out-of-memory');
  const made = make();
  const problems = await Promise.all([device.popErrorScope(), device.popErrorScope()]);
  const problem = problems.find(Boolean);
  if (problem) throw new Error(`the GPU has not enough memory for this. ${problem.message}`);
  return made;
}

/** Waits for the GPU, and copies what is in the buffer. */
async function read(device: GPUDevice, buffer: GPUBuffer, size: number): Promise<ArrayBuffer> {
  const done = buffer.mapAsync(GPUMapMode.READ, 0, size);
  // Firefox up to 163 looks only every 100 ms whether the GPU is done, but also with every new submission, even with an
  // empty one (https://bugzilla.mozilla.org/show_bug.cgi?id=1870699).
  let waiting = true;
  if (/Firefox/.test(navigator.userAgent)) {
    const look = (pause: number) => {
      if (!waiting) return;
      device.queue.submit([]);
      setTimeout(look, pause, Math.min(4, pause * 1.5));
    };
    look(0.5);
  }
  try {
    await done;
  } finally {
    waiting = false;
  }
  const copy = buffer.getMappedRange(0, size).slice(0);
  buffer.unmap();
  return copy;
}
