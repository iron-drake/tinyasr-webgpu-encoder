import { Engine } from './engine.ts';
import fastEngine from './engine-relaxed.wasm?url';
import plainEngine from './engine.wasm?url';

/** A program that only runs where there are "relaxed" instructions, which make the engine almost twice as fast. */
const RELAXED = Uint8Array.of(
  0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 15, 1, 13, 0, 65, 1, 253, 15, 65, 2, 253, 15, 253,
  128, 2, 11,
);

export const hasRelaxed = () => WebAssembly.validate(RELAXED);

export async function loadEngine(): Promise<Engine> {
  const program = await fetch(hasRelaxed() ? fastEngine : plainEngine);
  return new Engine((await WebAssembly.instantiate(await program.arrayBuffer())).instance);
}
