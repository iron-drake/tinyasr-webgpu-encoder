// With a real model: TINYASR_MODELS=<folder with en-ru-uk.tzf and ja.tzf, unpacked> npm test
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { Engine, type Speech } from '../src/engine.ts';
import { dense, readModel, withoutEncoder } from '../src/tzf.ts';

const MODELS = process.env.TINYASR_MODELS ?? '';
const skip = !existsSync(`${MODELS}/en-ru-uk.tzf`) && 'no models here';
const engine = async (name: string) => new Engine((await WebAssembly.instantiate(await readFile(new URL(`../src/${name}.wasm`, import.meta.url)))).instance);
const model = async (name: string) => new Uint8Array(await readFile(`${MODELS}/${name}.tzf`));
/** What the encoder says is random here, but the same for everyone. */
const noise = (count: number) => {
  let seed = 7;
  return Float32Array.from({ length: count }, () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.2);
};

test('both versions of the engine start, and refuse damaged files', async () => {
  for (const name of ['engine', 'engine-relaxed']) {
    const one = await engine(name);
    assert.throws(() => one.open(new Uint8Array(100).fill(7), true), /damaged/);
    assert.throws(() => one.open(new Uint8Array(100).fill(7), false), /damaged/);
  }
});

test('the decoder works without the encoder in its file', { skip }, async () => {
  for (const [name, language] of [['en-ru-uk', 'en'], ['ja', 'ja']] as const) {
    const file = await model(name);
    const small = withoutEncoder(readModel(file));
    assert.ok(small.length < file.length / 3, `${small.length} of ${file.length} bytes`);
    const again = readModel(small);
    const whole = readModel(file);
    assert.deepEqual(again.pieces, whole.pieces);
    for (const [key, tensor] of again.tensors) assert.deepEqual(dense(tensor), dense(whole.tensors.get(key)!), key);
    assert.ok(![...again.tensors.keys()].some((key) => key.startsWith('encoder')));

    const one = await engine('engine-relaxed');
    const [with_, without] = [one.open(file, true), one.open(small, false)];
    const sound = noise(16000);
    with_.features(sound);
    const encoded = with_.encode(language);
    assert.equal(encoded.length % 512, 0);
    const texts = [with_, without].map((speech: Speech) => speech.decode(encoded, language, 3));
    assert.deepEqual(texts[0], texts[1]);
  }
});

test('reads a file that comes in parts, and says if one is missing', { skip }, async () => {
  const file = withoutEncoder(readModel(await model('ja')));
  async function* parts(missing = 0) {
    for (let at = missing; at < file.length; at += 1e6) yield file.subarray(at, at + 1e6);
  }
  const one = await engine('engine-relaxed');
  const encoded = noise(512 * 20).map((value) => value * 30);
  const speech = await one.openParts(file.length, parts(), false);
  assert.deepEqual(speech.decode(encoded, 'ja', 3), one.open(file, false).decode(encoded, 'ja', 3));
  await assert.rejects(one.openParts(file.length, parts(1), false), /damaged/);
});

test('says which terms a model cannot write, and which are ordinary words', { skip }, async () => {
  const bonus = { first: 1.5, next: 1.5, deeper: 0, floor: -6, pause: 25 };
  const one = await engine('engine-relaxed');
  const ja = one.open(withoutEncoder(readModel(await model('ja'))), false);
  assert.deepEqual(ja.expect(['WebGPU', '麻雀', 'クバネティス', ''], 'ja', bonus), { unknown: ['麻雀'], ordinary: [] });
  assert.deepEqual(ja.expect([], 'ja', bonus), { unknown: [], ordinary: [] });
  const en = one.open(withoutEncoder(readModel(await model('en-ru-uk'))), false);
  assert.deepEqual(en.expect(['Will', 'REST', 'Kubernetes', 'Will Smith', 'C#', 'WHO', 'Kinesis'], 'en', bonus), { unknown: ['C#'], ordinary: ['Will', 'REST', 'WHO'] });
});
