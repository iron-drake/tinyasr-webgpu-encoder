// The front end of both encoders: from 80 frequency bands, 100 times per second, to one vector 50 times per second.

import { Inputs, TEAM, barrier, channels, convolve, program, spread, squares, store, taps } from './wgsl.ts';
import { bits, blocks, type Job, type Layout, type Space, type Weights } from './plan.ts';

/** Frequencies after each convolution, and blocks of four of the last ones. */
const [F0, F1, F2] = [80, 39, 19];
const FB = 5;
const C3 = 128;
const HIDDEN = 384;

export interface Front {
  /** The numbers of its three convolutions in the model file, and the channels after the first two. */
  convolutions: readonly [number, number, number];
  channels: readonly [number, number];
  activations: { convolution: string; hidden: string };
  /** Channels of the result, which goes to \`at.front\`. */
  width: number;
  /** BiasNorm at the end, or a fixed factor. */
  norm: { bias: Float32Array<ArrayBuffer>; scale: number } | { factor: number };
}

/** Frames after the front end. */
export const framesOf = (features: number) => Math.floor((features - 7) / 2);

/** Memory that only the front end needs. */
export function frontSpace(space: Space, { channels: [c0, c1] }: Front, features: number): void {
  const frames = framesOf(features);
  space.take('features', features * 20);
  space.take('image0', (features - 2) * F0 * (c0 / 4));
  space.take('image1', (frames + 2) * F1 * (c1 / 4));
  space.take('image2', frames * FB * C3);
  space.take('image3', frames * FB * C3);
}

export function frontJobs(weights: Weights, front: Front): Job[] {
  const [c0, c1] = front.channels;
  const [n0, n1, n2] = front.convolutions.map((i) => `encoder_embed.conv.${i}`) as [string, string, string];
  const next = 'encoder_embed.convnext';
  const { convolution, hidden } = front.activations;
  const bias = (name: string) => weights.put(weights.values(`${name}.bias`));
  const at = (name: string) => (layout: Layout) => layout.at[name]!;
  /** All results of a convolution are computed one by one. */
  const all = (count: (layout: Layout) => number) => (layout: Layout) => [Math.ceil(count(layout) / TEAM)] as const;

  const jobs: Job[] = [];

  // 1 channel to c0, 3 x 3, with zeros around the frequencies.
  {
    const q = c0 / 4;
    const w = weights.values(`${n0}.weight`); // output, 3, 3
    const order = new Float32Array(c0 * 9);
    for (let o = 0; o < c0; o++) for (let i = 0; i < 9; i++) order[(((o >> 2) * 9 + i) << 2) + (o & 3)] = w[o * 9 + i]!;
    const inputs = new Inputs();
    const { u } = inputs;
    const code = `  let i = b * ${TEAM}u + lid; let o = i % ${q}u; let f = (i / ${q}u) % ${F0}u; let t = i / ${q * F0}u;
  if (t >= ${u('frames')}) { return; }
  var y = F4[${u('bias')} + o];
  for (var a = 0u; a < 3u; a++) { for (var e = 0u; e < 3u; e++) {
    let g = f + e - 1u; // wraps around below zero
    if (g < ${F0}u) { let k = (t + a) * ${F0}u + g; y += F4[${u('weights')} + o * 9u + a * 3u + e] * A[${u('from')} + k / 4u][k % 4u]; }
  } }
  A[${u('to')} + i] = ${convolution}(y);`;
    jobs.push({
      name: 'front.0',
      program: program(inputs, code),
      values: { weights: weights.put(order) / 4, bias: bias(n0) / 4, from: at('features'), to: at('image0'), frames: ({ features }) => features - 2 },
      groups: all(({ features }) => (features - 2) * F0 * q),
    });
  }

  // c0 channels to c1, 3 x 3, every second frame and frequency.
  {
    const [p, q] = [c0 / 4, c1 / 4];
    const w = weights.values(`${n1}.weight`); // output, input, 3, 3
    const order = new Float32Array(c1 * c0 * 9);
    for (let o = 0; o < c1; o++) for (let k = 0; k < c0; k++) for (let i = 0; i < 9; i++) order[((((o >> 2) * 9 + i) * c0 + k) << 2) + (o & 3)] = w[(o * c0 + k) * 9 + i]!;
    const inputs = new Inputs();
    const { u } = inputs;
    const code = `  let i = b * ${TEAM}u + lid; let o = i % ${q}u; let f = (i / ${q}u) % ${F1}u; let t = i / ${q * F1}u;
  if (t >= ${u('frames')}) { return; }
  var y = F4[${u('bias')} + o];
  for (var a = 0u; a < 3u; a++) { for (var e = 0u; e < 3u; e++) { for (var k = 0u; k < ${p}u; k++) {
    let x = A[${u('from')} + ((2u * t + a) * ${F0}u + 2u * f + e) * ${p}u + k];
    let w = ${u('weights')} + ((o * 9u + a * 3u + e) * ${p}u + k) * 4u;
    y += F4[w] * x.x + F4[w + 1u] * x.y + F4[w + 2u] * x.z + F4[w + 3u] * x.w;
  } } }
  A[${u('to')} + i] = ${convolution}(y);`;
    jobs.push({
      name: 'front.1',
      program: program(inputs, code),
      values: { weights: weights.put(order) / 4, bias: bias(n1) / 4, from: at('image0'), to: at('image1'), frames: ({ frames }) => frames + 2 },
      groups: all(({ frames }) => (frames + 2) * F1 * q),
    });
  }

  // c1 channels to 128, 3 x 3, every second frequency. From here on, a vec4 holds four neighbouring frequencies.
  {
    const p = c1 / 4;
    const w = weights.values(`${n2}.weight`); // output, input, 3, 3
    const order = new Float32Array(C3 * c1 * 9);
    for (let o = 0; o < C3; o++) for (let k = 0; k < c1; k++) for (let i = 0; i < 9; i++) order[(o * 9 + i) * c1 + k] = w[(o * c1 + k) * 9 + i]!;
    const inputs = new Inputs();
    const { u } = inputs;
    const four = [0, 1, 2, 3];
    const code = `  let i = b * ${TEAM}u + lid; let o = (i % ${C3 / 4}u) * 4u; let f = (i / ${C3 / 4}u) % ${FB}u; let t = i / ${(C3 / 4) * FB}u;
  if (t >= ${u('frames')}) { return; }
  ${four.map((n) => `var y${n} = vec4<f32>(F[${u('bias')} + o + ${n}u]);`).join(' ')}
  for (var a = 0u; a < 3u; a++) { for (var e = 0u; e < 3u; e++) { for (var k = 0u; k < ${p}u; k++) {
    let x = ${u('from')} + (t + a) * ${F1 * p}u + k;
    ${four.map((l) => `let x${l} = A[x + min(8u * f + ${2 * l}u + e, ${F1 - 1}u) * ${p}u];`).join(' ')}
    let w = ${u('weights')} + ((o * 9u + a * 3u + e) * ${p}u + k);
    ${four.map((n) => `let w${n} = F4[w + ${n * 9 * p}u]; y${n} += vec4<f32>(${four.map((l) => `dot(w${n}, x${l})`).join(', ')});`).join('\n    ')}
  } } }
  let real = vec4<u32>(f * 4u, f * 4u + 1u, f * 4u + 2u, f * 4u + 3u) < vec4<u32>(${F2}u); // the last block is not full
  let to = ${u('to')} + (t * ${FB}u + f) * ${C3}u + o;
  ${four.map((n) => `A[to + ${n}u] = select(vec4<f32>(), ${convolution}(y${n}), real);`).join(' ')}`;
    jobs.push({
      name: 'front.2',
      program: program(inputs, code),
      values: { weights: weights.put(order) / 4, bias: bias(n2), from: at('image1'), to: at('image2'), frames: ({ frames }) => frames },
      groups: all(({ frames }) => (frames * FB * C3) / 4),
    });
  }

  // ConvNeXt: 7 x 7 in every channel by itself, then two matrices, added to what went in. One workgroup for four
  // frequencies of a frame.
  {
    const shape = taps(7, 3);
    const w = weights.values(`${next}.depthwise_conv.weight`); // channel, 7 frames, 7 frequencies
    const inputs = new Inputs();
    const { u } = inputs;
    const quads = shape.stride / 4;
    const code = `  let f = wid.x; let t = wid.y;
${channels(C3, `
    var y = vec4<f32>(F[${u('wide.bias')} + c]);
    for (var a = 0u; a < 7u; a++) {
      let row = t + a - 3u; // wraps around below zero
      if (row >= ${u('frames')}) { continue; }
      let w = ${u('wide')} + (c * 7u + a) * ${quads}u;
      var p = F4[w];
      for (var i = 0u; i < ${shape.before + shape.after + 1}u; i++) {
        let q = F4[w + i + 1u];
        let g = f + i - ${shape.before}u;
        if (g < ${FB}u) { let x = A[${u('from')} + (row * ${FB}u + g) * ${C3}u + c]; y += ${convolve('x', 'p', 'q')}; }
        p = q;
      }
    }
    M[c] = y;`)}${barrier}  for (var t4 = lid; t4 < ${HIDDEN / 4}u; t4 += ${TEAM}u) { let o = t4 * 4u; dense_tile_0(${u('up')} + o * ${C3 / 4}u, ${C3 / 4}u, ${C3 / 4}u);
    ${[0, 1, 2, 3].map((i) => `M[${C3 + i}u + o] = ${hidden}(R${i} + F[${u('up.bias')} + o + ${i}u]);`).join(' ')} }
${barrier}  if (lid < ${C3 / 4}u) { let o = lid * 4u; dense_tile_${C3}(${u('down')} + o * ${HIDDEN / 4}u, ${HIDDEN / 4}u, ${HIDDEN / 4}u);
    let real = vec4<u32>(f * 4u, f * 4u + 1u, f * 4u + 2u, f * 4u + 3u) < vec4<u32>(${F2}u);
    let k = (t * ${FB}u + f) * ${C3}u + o;
    ${[0, 1, 2, 3].map((i) => `A[${u('to')} + k + ${i}u] = select(vec4<f32>(), R${i} + F[${u('down.bias')} + o + ${i}u] + A[${u('from')} + k + ${i}u], real);`).join(' ')} }`;
    jobs.push({
      name: 'front.3',
      program: program(inputs, code),
      values: {
        wide: weights.put(spread(w, 7, shape)) / 4,
        'wide.bias': bias(`${next}.depthwise_conv`),
        up: weights.put(weights.values(`${next}.pointwise_conv1.weight`)) / 4,
        'up.bias': bias(`${next}.pointwise_conv1`),
        down: weights.put(weights.values(`${next}.pointwise_conv2.weight`)) / 4,
        'down.bias': bias(`${next}.pointwise_conv2`),
        from: at('image2'),
        to: at('image3'),
        frames: ({ frames }) => frames,
      },
      groups: ({ frames }) => [FB, frames],
    });
  }

  // All frequencies of a frame to one vector, plus the vector that tells the encoder which language it is.
  {
    const { width, norm } = front;
    const w = weights.values('encoder_embed.out.weight'); // output, channel, frequency
    const order = new Float32Array(width * FB * C3 * 4);
    for (let o = 0; o < width; o++) for (let c = 0; c < C3; c++) for (let f = 0; f < F2; f++) order[((o * FB + (f >> 2)) * C3 + c) * 4 + (f & 3)] = w[(o * C3 + c) * F2 + f]!;
    const inputs = new Inputs();
    const { u, f } = inputs;
    const four = [0, 1, 2, 3];
    const code = `  let last = ${u('frames')} - 1u; // stands in for the frames that are missing in the last block
  ${four.map((l) => `let r${l} = ${u('from')} + min(b * 4u + ${l}u, last) * ${FB * C3}u;`).join(' ')}
  for (var t = lid; t < ${width / 4}u; t += ${TEAM}u) { let o = t * 4u; let w = ${u('weights')} + o * ${FB * C3}u;
    ${four.map((n) => `var y${n} = vec4<f32>(F[${u('bias')} + o + ${n}u]);`).join(' ')}
    for (var k = 0u; k < ${FB * C3}u; k++) {
      ${four.map((l) => `let x${l} = A[r${l} + k];`).join(' ')}
      ${four.map((n) => `let w${n} = F4[w + ${n * FB * C3}u + k]; y${n} += vec4<f32>(${four.map((l) => `dot(w${n}, x${l})`).join(', ')});`).join('\n      ')}
    }
    ${four.map((n) => `M[o + ${n}u] = y${n};`).join(' ')} }
${barrier}${
      'bias' in norm
        ? `  {\n${squares(width, `M[c] - F[${u('norm')} + c]`)}  let factor = ${f('scale')} / sqrt(total / ${width}.0);
${channels(width, `M[c] *= factor;`)}  }\n`
        : channels(width, `M[c] *= ${f('scale')};`)
    }${channels(width, `M[c] += F[${u('language')} + c];`)}${store(u('to'), width)}`;
    jobs.push({
      name: 'front.4',
      program: program(inputs, code),
      values: {
        weights: weights.put(order) / 4,
        bias: bias('encoder_embed.out'),
        ...('bias' in norm && { norm: weights.put(norm.bias) }),
        scale: bits('bias' in norm ? norm.scale : norm.factor),
        language: ({ at }) => at.language!,
        from: at('image3'),
        to: at('front'),
        frames: ({ frames }) => frames,
      },
      groups: ({ frames }) => [blocks(frames)],
    });
  }
  return jobs;
}
