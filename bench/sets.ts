// The recordings for the tests with terms. They are not in this repository: prepare.ts downloads them.

import { join } from 'node:path';

export interface Term {
  text: string;
  /** What is right as well, such as レスポンス for "response". */
  alternatives?: string[];
}

export interface Clip {
  /** Its sound, as 32-bit samples at 16 kHz. Missing if the clip was used to choose the settings. */
  file?: string;
  said: string;
  /** Clips that belong together, such as those of one call, share a list. */
  group: string;
  list: string[];
  /** The terms in it, if somebody has marked them. Otherwise, those from the list count that are in the text. */
  spoken?: Term[];
}

interface Recordings {
  about: string;
  /** The language of the recordings, and TinyASR's model for it. */
  language: 'en' | 'ja';
  /** What can be wrong in the text. */
  unit: 'words' | 'characters';
  files: Record<string, string>;
}

const hub = (path: string) => `https://huggingface.co/datasets/${path}`;

export const SETS = {
  calls: {
    about: 'English business calls: Contextual Earnings-22',
    language: 'en',
    unit: 'words',
    files: { 'clips.parquet': hub('argmaxinc/contextual-earnings22/resolve/40f37a568845c06d26827352b36bdb60a107c494/default/test/0000.parquet') },
  },
  software: {
    about: 'English sentences about software: Tech-Sentences (CC BY 4.0)',
    language: 'en',
    unit: 'words',
    files: { 'clips.parquet': hub('danielrosehill/Tech-Sentences/resolve/8c5be2aa9dfcff973d377e21596fced4ceb61b80/data/test-00000.parquet') },
  },
  news: {
    about: 'Japanese news and encyclopedia sentences: FLEURS (CC BY 4.0)',
    language: 'ja',
    unit: 'characters',
    files: { 'clips.parquet': hub('google/fleurs/resolve/d5f215a493cfee7cb1c6cf53fca907904cd02f61/ja_jp/test/0000.parquet') },
  },
  developers: {
    about: 'Japanese developers: ADLIB (CC BY-NC-SA 4.0), with readings from alkana.py (GPL 2)',
    language: 'ja',
    unit: 'characters',
    files: {
      'clips.jsonl': hub('holotherapper/adlib-devterm/resolve/c00fea2ee9a9ecc50729097aa03cd49ec6ce8078/adlib_test_cases.jsonl'),
      'readings.py': 'https://raw.githubusercontent.com/cod-sushi/alkana.py/master/alkana/data.py',
    },
  },
} as const satisfies Record<string, Recordings>;
export type SetName = keyof typeof SETS;

/** Where everything is kept. BENCH_DATA can name another folder. */
export const DATA = process.env.BENCH_DATA ?? join(import.meta.dirname, 'data');

export function whichSet(name = ''): SetName {
  if (name in SETS) return name as SetName;
  console.log(`Which recordings?\n${Object.entries(SETS).map(([key, { about }]) => `  ${key.padEnd(11)} ${about}`).join('\n')}`);
  process.exit(1);
}
