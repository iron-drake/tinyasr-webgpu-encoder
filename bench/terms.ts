// node terms.ts <set> [own] [nobody] [200] [--processes=3]: writes the recordings of a set down without and with each of
// these lists of terms, as the test page does it on the CPU, and compares the texts with what was said.

import { fork } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { availableParallelism } from 'node:os';
import { join } from 'node:path';
import { Engine } from '../src/engine.ts';
import { loadModel } from '../src/models.ts';
import { Recognizer } from '../src/recognizer.ts';
import { formsOf, parseTerms, rewrite, usualBonus } from '../src/terms.ts';
import { listsFor, type Kind } from './lists.ts';
import { readings } from './readings.ts';
import { score, sum, type Score } from './score.ts';
import { DATA, SETS, whichSet, type Clip } from './sets.ts';

const [setName, ...others] = process.argv.slice(2).filter((word) => !word.startsWith('--'));
const kinds = (others.length ? others : ['own']) as Kind[];
const option = (name: string) => process.argv.find((word) => word.startsWith(`--${name}=`))?.split('=')[1];
const set = whichSet(setName);
const { language, unit, about } = SETS[set];
const clips = JSON.parse(readFileSync(join(DATA, set, 'clips.json'), 'utf8')) as Clip[];
type Result = Partial<Record<Kind, Record<'without' | 'with', Score>>>;

async function model(): Promise<Uint8Array<ArrayBuffer>> {
  const path = join(DATA, `${language}.tzf`);
  if (!existsSync(path)) writeFileSync(path, await loadModel(language, () => {}));
  return new Uint8Array(readFileSync(path));
}

/** One process measures every n-th clip. */
async function measure(part: number, parts: number): Promise<void> {
  const program = readFileSync(join(import.meta.dirname, '../src/engine-relaxed.wasm'));
  const engine = new Engine((await WebAssembly.instantiate(program)).instance);
  const recognizer = await Recognizer.create({ file: await model(), language, engine });
  const lists = kinds.map((kind) => [kind, listsFor(kind, clips, unit)] as const);
  const sounds = set === 'developers' ? readings() : () => [];
  for (const clip of clips.filter(({ file }) => file).filter((_, i) => i % parts === part)) {
    const heard = await recognizer.encode(new Float32Array(new Uint8Array(readFileSync(join(DATA, set, clip.file!))).buffer));
    recognizer.expect([]);
    const without = recognizer.write(heard).text;
    const result: Result = {};
    for (const [kind, listOf] of lists) {
      const list = listOf(clip);
      const terms = parseTerms(list.map((term) => (sounds(term).length ? `${term} = ${sounds(term).join(', ')}` : term)).join('\n'));
      const { ordinary } = recognizer.expect(terms.flatMap(formsOf), usualBonus(terms.length));
      const written = rewrite(recognizer.write(heard).text, terms, language, ordinary).map(({ text }) => text).join('');
      result[kind] = { without: score(clip, without, list, unit), with: score(clip, written, list, unit) };
    }
    process.send!(result);
  }
}

if (process.send) {
  const [part, parts] = option('part')!.split('/').map(Number);
  await measure(part!, parts!);
  process.disconnect!();
} else {
  await model(); // once, before all processes need it
  const processes = Number(option('processes') ?? Math.max(1, availableParallelism() - 1));
  const results: Result[] = [];
  const total = clips.filter(({ file }) => file).length;
  await Promise.all(Array.from({ length: processes }, (_, part) => new Promise<void>((resolve, reject) => {
    const child = fork(import.meta.filename, [set, ...kinds, `--part=${part}/${processes}`]);
    child.on('message', (result: Result) => {
      results.push(result);
      if (process.stdout.isTTY) process.stdout.write(`\r${results.length} of ${total}`);
    });
    child.on('exit', (code) => (code ? reject(new Error(`A process ended with ${code}.`)) : resolve()));
  })));
  const percent = (part: number, all: number) => (all ? `${((100 * part) / all).toFixed(1)} %` : '–');
  console.log(`\r${about}, ${total} recordings`);
  for (const kind of kinds) {
    console.log(`\nList: ${kind}`);
    console.table(Object.fromEntries((['without', 'with'] as const).map((key) => {
      const { said, wrong, found, missed, invented } = sum(results.map((result) => result[kind]![key]));
      return [`${key} it`, { 'terms found': `${percent(found, found + missed)} (${found} of ${found + missed})`, 'really said': percent(found, found + invented), invented, [`${unit} wrong`]: percent(wrong, said) }];
    })));
  }
}
