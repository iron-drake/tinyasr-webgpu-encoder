// Terms that the speaker will probably use, as people type them: one per line, such as "Kubernetes". If the model writes
// something else for it, that can follow: "Tabtitles = tab titles, tap titles".

import type { Bonus } from './engine.ts';

export interface Term {
  written: string;
  /** What the model may write instead. */
  heard: string[];
}

export interface Part {
  text: string;
  /** Whether it is one of the terms. */
  term: boolean;
}

/** Languages that put no spaces between words. A term can be anywhere in their texts. */
export const hasSpaces = (language: string) => !/^(ja|zh|yue|th|lo|km|my)\b/.test(language);

const clean = (text: string) => text.replace(/\s+/g, ' ').trim();

export function parseTerms(list: string): Term[] {
  const terms = new Map<string, Term>();
  // Japanese keyboards type "＝" and "、".
  for (const line of list.replace(/[™®©]/g, '').normalize('NFKC').split('\n')) {
    const [written = '', ...rest] = line.split('=').map(clean);
    if (!written) continue;
    const term = terms.get(written) ?? { written, heard: [] };
    term.heard.push(...rest.join('=').split(/[,、|]/).map(clean).filter(Boolean));
    terms.set(written, term);
  }
  return [...terms.values()];
}

/** "WebGPU" is often written as "Web GPU", and "GitHub" as "Git Hub". */
const apart = (written: string) => written.replace(/(\p{Ll})(\p{Lu})/gu, '$1 $2');

/** Everything that the model may write for a term, its usual form first. */
export const formsOf = ({ written, heard }: Term) => [...new Set([written, apart(written), ...heard])];

/**
 * For so many names, products and other terms. Measured with real meetings, see the README. The more there are, the more
 * of them sound like something else, so every doubling from 50 on makes each of them a little less likely.
 */
export function usualBonus(terms: number): Bonus {
  const first = Math.max(0.6, 1.75 - 0.3 * Math.log2(Math.max(1, terms / 50)));
  return { first, next: 1.5, deeper: 0, floor: -7, pause: 25 };
}

const GAP = /[\s\u2010-\u2015-]+/g;
const escape = (text: string) => text.replace(/[\\^$.*+?()[\]{}|/]/g, '\\$&');
const key = (form: string) => form.toLowerCase().replace(GAP, ' ');
/** What a comparison that ignores case would still tell apart, letter for letter. */
const comparable = (text: string) => text.replaceAll('İ', 'I').replace(/[’‘`´]/g, "'");

/**
 * What must not be around a form. In languages with spaces: other letters. In the others, a term can begin and end
 * anywhere, except in the middle of a Latin word ("line" in "online"), and except for short katakana words, which are a
 * part of many others: ライン in オンライン, ラスト in イラスト. Longer ones are often joined, as in ウェブフックサーバー.
 */
function bounded(form: string, spaces: boolean): string {
  const pattern = escape(form).replace(GAP, '[\\s\\u2010-\\u2015-]+');
  if (spaces) return `(?<![\\p{L}\\p{M}\\p{N}])${pattern}(?=s?(?![\\p{L}\\p{M}\\p{N}]))`;
  if (/^[\p{Script=Katakana}ー]{1,3}$/u.test(form)) return `(?<![\\p{Script=Katakana}ー])${pattern}ー?(?![\\p{Script=Katakana}ー])`;
  const latin = '[\\p{Script=Latin}\\p{N}]';
  return `${/^[\p{Script=Latin}\p{N}]/u.test(form) ? `(?<!${latin})` : ''}${pattern}${/[\p{Script=Latin}\p{N}]$/u.test(form) ? `(?!${latin})` : ''}`;
}

/**
 * Finds the terms in a text, and writes them as they should be written. `ordinary`: those that are also ordinary words
 * in lower case, such as "Will" and "REST". If the model writes them in lower case, it means that word, unless the list
 * says otherwise: "REST = rest".
 */
export function rewrite(text: string, terms: readonly Term[], language: string, ordinary: readonly string[] = []): Part[] {
  const spaces = hasSpaces(language);
  const words = new Set(ordinary.map(key));
  const forms = new Map<string, { form: string; written: string; word: boolean }>();
  for (const term of terms) {
    for (const form of formsOf(term).map(comparable)) {
      const word = words.has(key(form)) && !term.heard.some((heard) => key(comparable(heard)) === key(form));
      if (/[\p{L}\p{N}]/u.test(form) && !forms.has(key(form))) forms.set(key(form), { form, written: term.written, word });
    }
  }
  if (!forms.size) return [{ text, term: false }];
  // The longest first, so that "New York Times" is not found as "New York".
  const any = [...forms.values()].sort((a, b) => b.form.length - a.form.length).map(({ form }) => bounded(form, spaces));
  const parts: Part[] = [];
  const add = (part: string, term: boolean) => {
    if (!part) return;
    // ウィンドウズサーバー should become "Windows server".
    if (!spaces && /^\p{Script=Latin}/u.test(part) && /\p{Script=Latin}$/u.test(parts.at(-1)?.text ?? '')) parts.push({ text: ' ', term: false });
    parts.push({ text: part, term });
  };
  let end = 0;
  for (const { 0: { length }, index } of comparable(text).matchAll(new RegExp(any.join('|'), 'giu'))) {
    const found = text.slice(index, index + length);
    const { written, word } = forms.get(key(comparable(found))) ?? forms.get(key(comparable(found)).replace(/ー$/, ''))!;
    if (word && found === found.toLowerCase() && found !== written) continue;
    add(text.slice(end, index), false);
    add(spell(found, written), true);
    end = index + length;
  }
  add(text.slice(end), false);
  return parts.length ? parts : [{ text, term: false }];
}

/** As in the list, but "npm" can begin a sentence as "Npm". */
function spell(found: string, written: string): string {
  const begins = /^\p{Lu}\P{Lu}*$/u.test(found) && !/\p{Lu}/u.test(written);
  return begins ? written.charAt(0).toUpperCase() + written.slice(1) : written;
}
