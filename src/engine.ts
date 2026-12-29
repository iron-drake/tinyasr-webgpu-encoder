// The part of TinyASR that runs on the CPU, as WebAssembly: it prepares the sound, and writes the text from what the
// encoder heard. It also has the encoder, to compare with the GPU and for devices without one. Made by engine/.

/** What engine/src/lib.rs offers. Everything that is not a number is an address in its memory. */
export interface Exports {
  memory: WebAssembly.Memory;
  reserve(bytes: number): number;
  release(address: number, bytes: number): void;
  open(file: number, bytes: number, encoder: boolean): number;
  close(speech: number): void;
  features(speech: number, audio: number, samples: number): void;
  encode(speech: number, language: number, bytes: number): void;
  decode(speech: number, encoded: number, count: number, language: number, bytes: number, eager: number, quick: boolean): number;
  expect(speech: number, terms: number, termsBytes: number, language: number, bytes: number, first: number, next: number, deeper: number, floor: number, pause: number): void;
  text_address(speech: number): number;
  text_bytes(speech: number): number;
  numbers_address(speech: number): number;
  numbers_count(speech: number): number;
}

/** How strongly terms are preferred, as log-probabilities. */
export interface Bonus {
  /** For the first token of a term. */
  first: number;
  /** The k-th token gets first × (next + deeper × ln k). */
  next: number;
  deeper: number;
  /** Tokens that the model itself finds less likely than this get nothing. */
  floor: number;
  /** So many frames (40 ms) after a term, the same one gets nothing, or unclear sound would become "Paul Paul Paul". */
  pause: number;
}

export interface Special {
  /** Terms that the model cannot write, because it lacks one of their letters. */
  unknown: string[];
  /** Terms that are common words in lower case, such as "Will" and "REST". */
  ordinary: string[];
}

export class Engine {
  readonly exports: Exports;

  constructor(program: WebAssembly.Instance) {
    this.exports = program.exports as unknown as Exports;
  }

  /** Reads a model. Without the encoder, the file does not need to have it. */
  open(file: Uint8Array, encoder: boolean): Speech {
    return this.#speech(this.pass([file], (at) => this.exports.open(at, file.length, encoder)));
  }

  /** The same for a file of this size that comes in parts. */
  async openParts(bytes: number, parts: AsyncIterable<Uint8Array>, encoder: boolean): Promise<Speech> {
    return this.#speech(await this.passParts(bytes, parts, (at) => this.exports.open(at, bytes, encoder)));
  }

  /** Lets the engine use a file that comes in parts, so that there is never a second copy of it. 0 if it is not complete. */
  async passParts(bytes: number, parts: AsyncIterable<Uint8Array>, use: (address: number) => number): Promise<number> {
    const { memory, reserve, release } = this.exports;
    const address = reserve(bytes);
    if (!address) throw new Error('there is not enough memory.');
    try {
      let at = 0;
      for await (const part of parts) {
        if (at + part.length > bytes) return 0;
        // Other parts of the engine can move its memory in the meantime.
        new Uint8Array(memory.buffer, address, bytes).set(part, at);
        at += part.length;
      }
      return at === bytes ? use(address) : 0;
    } finally {
      release(address, bytes);
    }
  }

  #speech(address: number): Speech {
    if (!address) throw new Error('the model file is damaged.');
    return new Speech(this, this.exports, address);
  }

  /** Lets the engine use some data, as addresses. */
  pass<Result>(data: readonly (Uint8Array | Float32Array)[], use: (...addresses: number[]) => Result): Result {
    const { memory, reserve, release } = this.exports;
    const places = data.map((each) => {
      const address = reserve(each.byteLength);
      if (!address) throw new Error('there is not enough memory.');
      return address;
    });
    // Only now, because every piece of memory can move all of it.
    for (const [i, each] of data.entries()) new Uint8Array(memory.buffer).set(new Uint8Array(each.buffer, each.byteOffset, each.byteLength), places[i]);
    try {
      return use(...places);
    } finally {
      for (const [i, each] of data.entries()) release(places[i]!, each.byteLength);
    }
  }
}

const letters = (text: string) => new TextEncoder().encode(text);

/** A model that was read by the engine. */
export class Speech {
  readonly #engine: Engine;
  readonly #exports: Exports;
  readonly #address: number;

  constructor(engine: Engine, exports: Exports, address: number) {
    this.#engine = engine;
    this.#exports = exports;
    this.#address = address;
  }

  /** What the encoder reads: 80 numbers for every 10 ms of sound (16 kHz). */
  features(audio: Float32Array): Float32Array<ArrayBuffer> {
    this.#engine.pass([audio], (at) => this.#exports.features(this.#address, at, audio.length));
    return this.#numbers();
  }

  /** Runs the encoder on the CPU, on the features that were made last. */
  encode(language: string): Float32Array<ArrayBuffer> {
    const name = letters(language);
    this.#engine.pass([name], (at) => this.#exports.encode(this.#address, at, name.length));
    return this.#numbers();
  }

  /** Writes the text, from the output of an encoder. `sureness` is a log-probability. `quick`: with half the work. */
  decode(encoded: Float32Array, language: string, eager: number, quick = false): { text: string; sureness: number } {
    const name = letters(language);
    const sureness = this.#engine.pass([encoded, name], (numbers, at) =>
      this.#exports.decode(this.#address, numbers!, encoded.length, at!, name.length, eager, quick),
    );
    return { text: this.#text(), sureness };
  }

  /** Terms to prefer from now on, in this language. */
  expect(terms: readonly string[], language: string, { first, next, deeper, floor, pause }: Bonus): Special {
    const list = letters(terms.map((term) => term.replace(/\s+/g, ' ').trim()).join('\n'));
    const name = letters(language);
    this.#engine.pass([list, name], (at, where) => this.#exports.expect(this.#address, at!, list.length, where!, name.length, first, next, deeper, floor, pause));
    const [unknown = [], ordinary = []] = this.#text().split('\n\n').map((part) => part.split('\n').filter(Boolean));
    return { unknown, ordinary };
  }

  close(): void {
    this.#exports.close(this.#address);
  }

  #numbers(): Float32Array<ArrayBuffer> {
    const { memory, numbers_address, numbers_count } = this.#exports;
    return new Float32Array(memory.buffer, numbers_address(this.#address), numbers_count(this.#address)).slice();
  }

  #text(): string {
    const { memory, text_address, text_bytes } = this.#exports;
    return new TextDecoder().decode(new Uint8Array(memory.buffer, text_address(this.#address), text_bytes(this.#address)));
  }
}
