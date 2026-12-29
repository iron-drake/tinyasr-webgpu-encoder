// Compares a text with what was said.

import type { Clip } from './sets.ts';

export interface Score {
  /** Words or characters that were said, and how many of them are wrong, missing or too many in the text. */
  said: number;
  wrong: number;
  /** Terms that were said and are in the text, that are missing, and that are there although nobody said them. */
  found: number;
  missed: number;
  invented: number;
}
export type Unit = 'words' | 'characters';

/** Without capitals and punctuation. Words have a space on each side, so that "art" is not found in "start". */
export function normal(text: string, unit: Unit): string {
  const plain = text.normalize('NFKC').toLowerCase().replace(/<unk>/g, ' ').replace(/[^\p{L}\p{N}+#]+/gu, unit === 'words' ? ' ' : '');
  return unit === 'words' ? ` ${plain.trim()} ` : plain;
}

export function score({ said, spoken }: Clip, text: string, list: readonly string[], unit: Unit): Score {
  const [right, written] = [normal(said, unit), normal(text, unit)];
  const pieces = (t: string) => (unit === 'words' ? t.trim().split(' ').filter(Boolean) : [...t]);
  const result: Score = { said: pieces(right).length, wrong: distance(pieces(right), pieces(written)), found: 0, missed: 0, invented: 0 };
  const has = (term: string) => written.includes(normal(term, unit));
  const marked = new Set(spoken?.flatMap((term) => [term.text, ...(term.alternatives ?? [])]).map((term) => normal(term, unit)));
  for (const term of spoken ?? []) result[[term.text, ...(term.alternatives ?? [])].some(has) ? 'found' : 'missed']++;
  // The longest first, and what was counted is taken out, so that "York" is not counted again in "New York".
  let [a, b] = [right, written];
  const terms = [...new Set(list.map((term) => normal(term, unit)))].filter((term) => term.trim()).sort((x, y) => y.length - x.length);
  for (const term of terms) {
    const [inSpeech, inText] = [a.split(term).length - 1, b.split(term).length - 1];
    a = a.replaceAll(term, ' | ');
    b = b.replaceAll(term, ' | ');
    if (!spoken) {
      result.found += Math.min(inSpeech, inText);
      result.missed += Math.max(0, inSpeech - inText);
    }
    if (!marked.has(term)) result.invented += Math.max(0, inText - inSpeech);
  }
  return result;
}

/** How many pieces have to be changed, added or removed. */
function distance(a: readonly string[], b: readonly string[]): number {
  let row = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (const [i, piece] of a.entries()) {
    const next = [i + 1];
    for (const [k, other] of b.entries()) next.push(Math.min(row[k + 1]! + 1, next[k]! + 1, row[k]! + (piece === other ? 0 : 1)));
    row = next;
  }
  return row.at(-1)!;
}

export function sum(scores: readonly Score[]): Score {
  const total: Score = { said: 0, wrong: 0, found: 0, missed: 0, invented: 0 };
  for (const each of scores) for (const key of Object.keys(total) as (keyof Score)[]) total[key] += each[key];
  return total;
}
