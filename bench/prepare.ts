// node prepare.ts <set>: downloads recordings, and writes their sound and clips.json to the folder for data.

import { createWriteStream, existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { basename, join } from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { asyncBufferFromFile, parquetReadObjects } from 'hyparquet';
import { compressors } from 'hyparquet-compressors';
import { decode } from './sound.ts';
import { DATA, SETS, whichSet, type Clip, type SetName, type Term } from './sets.ts';

const name = whichSet(process.argv[2]);
const folder = join(DATA, name);
mkdirSync(folder, { recursive: true });

async function download(url: string, file: string): Promise<string> {
  const path = join(folder, file);
  if (existsSync(path)) return path;
  const response = await fetch(url);
  if (!response.ok || !response.body) throw new Error(`${response.status} for ${url}`);
  console.log(`Downloading ${file}, ${Math.round(Number(response.headers.get('content-length')) / 1e6)} MB`);
  await pipeline(Readable.fromWeb(response.body as never), createWriteStream(`${path}.part`));
  renameSync(`${path}.part`, path);
  return path;
}

/** All rows at once, because these files are a single block. That takes about five times the size of the file in memory. */
async function rows<Row>(columns: (keyof Row & string)[]): Promise<Row[]> {
  const file = await asyncBufferFromFile(join(folder, 'clips.parquet'));
  return (await parquetReadObjects({ file, compressors, columns, utf8: false })) as Row[];
}

type Bytes = Uint8Array;
const text = (value: Bytes | string) => (typeof value === 'string' ? value : new TextDecoder().decode(value));
const list = (value?: (Bytes | string)[] | null) => [...new Set((value ?? []).map(text))];
/** A clip, and how to get its sound if it is needed. */
type Raw = Clip & { sound: () => Promise<Bytes | undefined> };

/** Sentences without a list of their own share one, as if a certain number of them belonged to the same meeting. */
function meetings(clips: Omit<Raw, 'list' | 'group'>[], size: number): Raw[] {
  return clips.map((clip, i) => {
    const first = i - (i % size);
    return { ...clip, group: String(first / size), list: list(clips.slice(first, first + size).flatMap(({ spoken }) => spoken!.map((term) => term.text))) };
  });
}

/** Every second meeting was used to choose the settings. */
const isOdd = ({ group }: Clip) => Number(group) % 2 === 1;

const READERS: Record<SetName, () => Promise<{ clips: Raw[]; measured: (clip: Raw, i: number) => boolean }>> = {
  async calls() {
    type Row = { audio: { bytes: Bytes }; file_id: Bytes; text: Bytes; keywords: Bytes[] };
    const clips = (await rows<Row>(['audio', 'file_id', 'text', 'keywords'])).map((row) => ({
      said: text(row.text),
      group: text(row.file_id).split('_')[0]!,
      list: list(row.keywords),
      sound: async () => row.audio.bytes,
    }));
    const calls = [...new Set(clips.map(({ group }) => group))];
    return { clips, measured: ({ group }) => calls.indexOf(group) >= 22 }; // the others were used to choose the settings
  },

  async software() {
    type Row = { audio: { bytes: Bytes }; text: Bytes; target_terms: Bytes[] };
    const seen = new Set<string>();
    const all = (await rows<Row>(['audio', 'text', 'target_terms']))
      .map((row) => ({ said: text(row.text), spoken: (row.target_terms ?? []).map((term) => ({ text: text(term) })), sound: async () => row.audio.bytes, flac: text(row.audio.bytes.subarray(0, 4)) === 'fLaC' }))
      .filter(({ said }) => !seen.has(said) && seen.add(said))
      .slice(0, 400);
    // In the order in which they were divided into meetings.
    const clips = meetings([...all.filter(({ flac }) => !flac), ...all.filter(({ flac }) => flac)].map(({ flac: _, ...clip }) => clip), 25);
    return { clips, measured: isOdd };
  },

  async news() {
    type Row = { audio: { bytes: Bytes }; id: number; raw_transcription: Bytes };
    const all = await rows<Row>(['audio', 'id', 'raw_transcription']);
    const ids = [...new Set(all.map(({ id }) => Number(id)))].sort((a, b) => a - b);
    // The words that stand out in 40 sentences: longer ones in katakana, and Latin ones.
    const termsOf = (said: string) =>
      [...said.normalize('NFKC').matchAll(/[ァ-ヺー]+(?:・[ァ-ヺー]+)*|[A-Za-z][A-Za-z-]*[A-Za-z]/g)]
        .map(([word]) => word)
        .filter((word) => (/[A-Za-z]/.test(word) ? word.length >= 3 : word.replaceAll('・', '').length >= 5));
    const lists = new Map<string, Set<string>>();
    const clips = all.map((row) => {
      const said = text(row.raw_transcription);
      const group = String(Math.floor(ids.indexOf(Number(row.id)) / 40));
      if (!lists.has(group)) lists.set(group, new Set());
      for (const term of termsOf(said)) lists.get(group)!.add(term);
      return { said, group, list: [] as string[], sound: async () => row.audio.bytes };
    });
    for (const clip of clips) clip.list = [...lists.get(clip.group)!];
    // The settings were chosen with another part of FLEURS. A third is enough to measure.
    return { clips, measured: (_, i) => i % 3 === 0 };
  },

  async developers() {
    type Row = { audio: string; reference: string; terms: Term[] };
    const all = readFileSync(join(folder, 'clips.jsonl'), 'utf8').trim().split('\n').map((line) => JSON.parse(line) as Row);
    const base = SETS.developers.files['clips.jsonl'].replace(/[^/]+$/, '');
    const sound = ({ audio }: Row) => async () => {
      const file = readFileSync(await download(base + audio, basename(audio)));
      // Longer ones do not fit into one phrase.
      return (await decode(file)).length > 30 * 16_000 ? undefined : file;
    };
    const kept: Omit<Raw, 'list' | 'group'>[] = [];
    for (const row of all) {
      const get = sound(row);
      if (await get()) kept.push({ said: row.reference, spoken: row.terms.map(({ text, alternatives }) => ({ text, alternatives })), sound: get });
    }
    return { clips: meetings(kept, 25), measured: isOdd };
  },
};

for (const [file, url] of Object.entries(SETS[name].files)) await download(url, file);
const { clips, measured } = await READERS[name]();
let minutes = 0;
const result: Clip[] = [];
for (const [i, { sound, ...clip }] of clips.entries()) {
  if (measured(clips[i]!, i)) {
    const samples = await decode((await sound())!);
    clip.file = `${String(i).padStart(4, '0')}.f32`;
    writeFileSync(join(folder, clip.file), new Uint8Array(samples.buffer, samples.byteOffset, samples.byteLength));
    minutes += samples.length / 16_000 / 60;
  }
  result.push(clip);
}
writeFileSync(join(folder, 'clips.json'), JSON.stringify(result));
console.log(`${name}: ${result.filter(({ file }) => file).length} recordings to measure with, ${Math.round(minutes)} minutes, in ${folder}`);
