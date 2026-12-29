import assert from 'node:assert/strict';
import { test } from 'node:test';
import { setTimeout as pause } from 'node:timers/promises';
import { Client } from '../src/client.ts';

/** Answers nothing by itself. */
class SilentWorker {
  static last: SilentWorker;
  onmessage?: (event: { data: unknown }) => void;
  ended = false;
  constructor() {
    SilentWorker.last = this;
  }
  postMessage(): void {}
  terminate(): void {
    this.ended = true;
  }
}
Object.assign(globalThis, { Worker: SilentWorker });

const sound = new Float32Array(1);

test('gives up on a worker that is stuck, but not on one that is still busy', async () => {
  const client = new Client();
  const answer = client.ask({ type: 'transcribe', audio: sound, place: 'gpu' }, () => {}, 0.08);
  const seen = assert.rejects(answer, /nothing happened/);
  let given = false;
  answer.catch(() => (given = true));
  for (let i = 0; i < 4; i++) {
    await pause(40);
    SilentWorker.last.onmessage?.({ data: { id: 1, progress: 'still loading' } });
  }
  assert.equal(given, false);
  await seen;
});

test('passes answers and errors on, and ends the worker', async () => {
  const client = new Client();
  const first = client.ask({ type: 'expect', terms: [] });
  const second = client.ask({ type: 'expect', terms: [] });
  const third = client.ask({ type: 'expect', terms: [] });
  SilentWorker.last.onmessage?.({ data: { id: 1, answer: { unknown: [], ordinary: ['Will'] } } });
  SilentWorker.last.onmessage?.({ data: { id: 2, error: 'no memory' } });
  assert.deepEqual((await first).ordinary, ['Will']);
  await assert.rejects(second, /no memory/);
  client.close();
  await assert.rejects(third, /stopped/);
  assert.ok(SilentWorker.last.ended);
});
