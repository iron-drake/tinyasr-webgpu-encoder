import assert from 'node:assert/strict';
import { test } from 'node:test';
import { listsFor } from '../bench/lists.ts';
import { score } from '../bench/score.ts';

const clip = (said: string, list: string[] = [], group = 'a') => ({ said, group, list });

test('counts wrong words and terms', () => {
  assert.deepEqual(score(clip('We moved to New York, near York.'), 'We move to New York near work', ['York', 'New York', 'Boston'], 'words'), { said: 7, wrong: 2, found: 1, missed: 1, invented: 0 });
  assert.deepEqual(score(clip('Start with art'), 'Start with Boston', ['art', 'Boston'], 'words'), { said: 3, wrong: 1, found: 0, missed: 1, invented: 1 });
  assert.deepEqual(score(clip('nothing'), '', ['art'], 'words'), { said: 1, wrong: 1, found: 0, missed: 0, invented: 0 });
});

test('counts characters in Japanese, and other ways to write a marked term', () => {
  const spoken = [{ text: 'response', alternatives: ['レスポンス'] }, { text: 'fetch' }];
  assert.deepEqual(score({ ...clip('responseをfetchする'), spoken }, 'レスポンスをフェッチする', ['response', 'fetch', 'parse'], 'characters'), { said: 16, wrong: 13, found: 1, missed: 1, invented: 0 });
});

test('makes lists that nobody said, and long ones', () => {
  const names = (letter: string) => Array.from({ length: 30 }, (_, i) => `${letter}${i}`);
  const clips = [clip('a1 and b2 are here', names('a'), 'one'), clip('b3', names('b'), 'two'), clip('c4', names('c'), 'three')];
  const nobody = listsFor('nobody', clips, 'words')(clips[0]!);
  assert.deepEqual(nobody, names('b').filter((name) => name !== 'b2'));
  const long = listsFor('200', clips, 'words')(clips[0]!);
  assert.equal(long.length, 30 + 29 + 30);
  assert.ok(names('a').every((name) => long.includes(name)) && !long.includes('b2'));
  assert.deepEqual(long, listsFor('200', clips, 'words')(clips[0]!));
});
