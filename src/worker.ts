// Does all the work away from the page, so that the page stays responsive.

import type { Bonus, Special } from './engine.ts';
import { loadEngine } from './load-engine.ts';
import { LANGUAGES, loadModel, type Language } from './models.ts';
import { Recognizer, agree, best, findGpu, type Transcript } from './recognizer.ts';
import { sound } from './sound.ts';

export type Place = 'cpu' | 'gpu';
export type Request =
  /** With one place, it is the best one that works. `imitated`: also a GPU that the browser only imitates. */
  | { type: 'load'; language: Language; places: readonly Place[]; imitated?: boolean }
  | { type: 'expect'; terms: readonly string[]; bonus?: Bonus }
  | { type: 'transcribe'; audio: Float32Array; place: Place }
  /** How long the GPU works on every kind of job, in milliseconds. Empty if it has no clock. */
  | { type: 'profile'; audio: Float32Array; rounds: number }
  /** How far the GPU's results are from those of the CPU. */
  | { type: 'compare'; audio: Float32Array };
export interface Answers {
  /** `problem`: why the GPU is not used. */
  load: { gpu: string; imitated?: boolean; problem?: string; preparation?: number };
  expect: Special;
  transcribe: Transcript;
  profile: [kind: string, milliseconds: number][];
  compare: { ok: boolean; difference: number };
}
export type Message = { id: number } & ({ progress: string } | { answer: unknown } | { error: string });

const recognizers: Partial<Record<Place, Recognizer>> = {};

async function load({ language, places, imitated }: Extract<Request, { type: 'load' }>, say: (progress: string) => void): Promise<Answers['load']> {
  const { name, megabytes } = LANGUAGES[language];
  let loaded = 0;
  const file = await loadModel(language, (more) => {
    loaded += more;
    say(`Loading the ${name} model: ${Math.round(loaded / 1e6)} of ${Math.round(megabytes)} MB`);
  });
  say('Preparing it');
  if (!places.includes('cpu')) {
    const { recognizer, gpu, problem } = await best({ file, language, imitated }, loadEngine, await sound('clip-short'));
    recognizers[problem ? 'cpu' : 'gpu'] = recognizer;
    return { gpu, problem, preparation: recognizer.preparation };
  }
  // To compare both.
  const { device, name: gpu, problem, imitated: onlyImitated } = await findGpu();
  recognizers.cpu = await Recognizer.create({ file, language, engine: await loadEngine() });
  if (device) recognizers.gpu = await Recognizer.create({ file, language, engine: await loadEngine(), device });
  return { gpu, problem, imitated: onlyImitated, preparation: recognizers.gpu?.preparation };
}

async function handle(request: Request, say: (progress: string) => void): Promise<Answers[keyof Answers]> {
  const { cpu, gpu } = recognizers;
  switch (request.type) {
    case 'load':
      return load(request, say);
    case 'expect':
      return [cpu, gpu].map((each) => each?.expect(request.terms, request.bonus)).find(Boolean)!;
    case 'transcribe':
      return (recognizers[request.place] ?? cpu ?? gpu)!.transcribe(request.audio);
    case 'profile':
      return gpu!.profile(request.audio, request.rounds);
    case 'compare':
      return agree(gpu!, cpu!, request.audio);
  }
}

self.onmessage = async ({ data: { id, request } }: MessageEvent<{ id: number; request: Request }>) => {
  const post = (message: Message) => self.postMessage(message);
  try {
    post({ id, answer: await handle(request, (progress) => post({ id, progress })) });
  } catch (error) {
    post({ id, error: error instanceof Error ? error.message : String(error) });
  }
};
