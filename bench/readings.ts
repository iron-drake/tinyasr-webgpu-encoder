// How English terms sound in Japanese, for lists such as "Webhook = ウェブフック". From a dictionary, and letter by letter
// for abbreviations, so not from what the model wrote.

import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { DATA } from './sets.ts';

const LETTERS = new Map(
  [...'abcdefghijklmnopqrstuvwxyz'].map((letter, i) => [
    letter,
    'エー ビー シー ディー イー エフ ジー エイチ アイ ジェイ ケー エル エム エヌ オー ピー キュー アール エス ティー ユー ブイ ダブリュー エックス ワイ ゼット'.split(' ')[i]!,
  ]),
);

export function readings(): (term: string) => string[] {
  const dictionary = readFileSync(join(DATA, 'developers', 'readings.py'), 'utf8');
  const words = new Map([...dictionary.matchAll(/^\s*"([^"]+)":\s*'([^']+)'/gm)].map(([, word, sound]) => [word!.toLowerCase(), sound!]));
  return (term) => {
    if (!/^[\x20-\x7e]+$/.test(term)) return [];
    const parts = term.replace(/([a-z])([A-Z])/g, '$1 $2').replace(/([A-Z])([A-Z][a-z])/g, '$1 $2').split(/[^A-Za-z]+/).filter(Boolean);
    const sounds = parts.map((part) => {
      const short = part.length <= 5 && part === part.toUpperCase();
      return words.get(part.toLowerCase()) ?? (short ? [...part.toLowerCase()].map((letter) => LETTERS.get(letter)).join('') : undefined);
    });
    return sounds.length && sounds.every(Boolean) ? spellings(sounds.join('')) : [];
  };
}

/** The usual ways to write the same sounds: メイン and メーン, サーバー and サーバ. */
function spellings(sound: string): string[] {
  let all = [sound];
  for (const change of [
    (s: string) => s.replace(/([オコソトノホモヨロゴゾドボポョ])ウ/g, '$1ー'),
    (s: string) => s.replace(/([エケセテネヘメレゲゼデベペェ])イ/g, '$1ー'),
    (s: string) => s.replace(/ー$/, ''),
  ]) {
    all = [...new Set([...all, ...all.map(change)])];
  }
  return all.slice(0, 6);
}
