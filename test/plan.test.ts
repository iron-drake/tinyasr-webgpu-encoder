// Without a GPU: whether the jobs for a phrase are complete and stay within what every browser offers.
// With a real model: TINYASR_MODELS=<folder with en-ru-uk.tzf and ja.tzf, unpacked> npm test
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { planFor } from '../src/gpu/encoder.ts';
import { spread, taps } from '../src/gpu/wgsl.ts';
import { languageNumber, readModel } from '../src/tzf.ts';

const MODELS = process.env.TINYASR_MODELS ?? '';
const skip = !existsSync(`${MODELS}/en-ru-uk.tzf`) && 'no models here';

for (const [name, language] of [['en-ru-uk', 'en'], ['ja', 'ja']] as const) {
  test(`the jobs for ${name} are complete`, { skip }, async () => {
    const model = readModel(new Uint8Array(await readFile(`${MODELS}/${name}.tzf`)));
    const plan = planFor(model, languageNumber(model, language));
    assert.equal(plan.weights.codeBytes % 16, 0);
    const programs = new Map(plan.jobs.map(({ program, name }) => [program.code, name]));
    assert.ok(programs.size <= 13, `${programs.size} programs`);
    for (const [code, name] of programs) assert.ok(code.match(/@group\(0\) @binding\(\d\)/g)!.length === 5, name);

    // From the shortest phrase that the engine passes on to the longest.
    for (const features of [16, 17, 18, 19, 20, 21, 22, 23, 24, 100, 777, plan.longest]) {
      const layout = plan.layout(features);
      const bytes = layout.size * 16;
      assert.ok(bytes < 128 * 2 ** 20, `${features} frames need ${bytes} bytes`);
      for (const { name, program, values, groups } of plan.jobs) {
        for (const key of program.names) {
          const value = values[key];
          assert.notEqual(value, undefined, `${name} does not know ${key}`);
          const number = typeof value === 'number' ? value : value!(layout);
          assert.ok(Number.isInteger(number) && number >= 0 && number < 2 ** 32, `${name} got ${number} as ${key}`);
        }
        for (const count of groups(layout)) assert.ok(count! >= 1 && count! <= 65535, `${name}: ${count} workgroups`);
      }
      for (const [key, at] of Object.entries(layout.at)) if (key !== 'language') assert.ok(at < layout.size, `${key} is outside`);
      assert.ok(layout.at.result! * 16 + layout.results * plan.width * 4 <= bytes);
      assert.equal((layout.at.features! * 16) % 256, 0);
    }
  });
}

test('finds a language by its code or the beginning of it', () => {
  const texts = new Map([['lang.0', 'zh-Hans'], ['lang.0.own', 'x'], ['lang.1', 'zh-Hant'], ['lang.2', 'ja']]);
  const model = { texts } as never;
  assert.deepEqual(['zh', 'zh-Hant', 'ja'].map((code) => languageNumber(model, code)), [0, 1, 2]);
  assert.throws(() => languageNumber(model, 'j'), /only zh-Hans, zh-Hant, ja/);
});

test('the weights of a convolution are found where the programs look for them', () => {
  for (const [length, center] of [[31, 15], [15, 7], [31, 30], [7, 3]] as const) {
    const shape = taps(length, center);
    const weights = Float32Array.from({ length }, (_, i) => i + 1);
    const stored = spread(weights, length, shape);
    assert.equal(stored.length, shape.stride);
    const at = (i: number) => weights[i] ?? 0;
    const x = (frame: number) => ((frame * 37) % 11) - 5;
    for (let lane = 0; lane < 4; lane++) {
      // As the program adds it up, block by block.
      let sum = 0;
      for (let k = 0; k <= shape.before + shape.after; k++) {
        const eight = stored.subarray(4 * k, 4 * k + 8);
        for (let s = 0; s < 4; s++) sum += x(4 * (k - shape.before) + s) * eight[3 - lane + s]!;
      }
      let wanted = 0;
      for (let i = 0; i < length; i++) wanted += at(i) * x(lane + i - center);
      assert.equal(sum, wanted, `${length} weights around ${center}, frame ${lane}`);
    }
  }
});
