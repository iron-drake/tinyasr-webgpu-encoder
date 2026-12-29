// The encoder of the newer models of TinyASR, among them the one for Japanese: a Zapformer. Four stacks of layers, of
// which the inner ones work with fewer frames. The original is in src/zapformer.rs of TinyASR.

import { attended, attention, upTo } from './attention.ts';
import { framesOf, frontJobs, frontSpace, type Front } from './front.ts';
import { bits, blocks, Space, type Job, type Layout, type Plan, type Weights } from './plan.ts';
import {
  HIDDEN, Inputs, TEAM, barrier, channels, convolve, feedForward, load, outputs, program, residual, spread, squares,
  store, taps,
} from './wgsl.ts';

interface Stack {
  s: number;
  base: string;
  /** It works with one of so many frames, which has their channels one after the other. */
  every: number;
  width: number;
  layers: number;
  heads: number;
  query: number;
  position: number;
  /** Channels per head of what the attention passes on. */
  value: number;
  /** Frames that a convolution sees. Zero if there is none. */
  kernel: number;
  /** Hidden channels of the feed-forward layers. */
  hidden: number;
}

type Values = Job['values'];

/** 30 s. The tables of relative positions are made for so many frames. */
const LONGEST = 3000;
/** Channels between the stacks, and after the encoder, which has two frames in one. */
const OUTER = 256;
const at = (name: string) => (layout: Layout) => layout.at[name]!;

export function zapformer(weights: Weights, language: number): Plan {
  const get = (name: string, s: number) => weights.setting(`${name}.${s}`);
  const stacks = Array.from({ length: weights.setting('n_stacks') }, (_, s): Stack => {
    const base = `encoder.encoders.${s}`;
    return {
      s, base,
      every: get('downsampling_factor', s),
      width: get('encoder_dim', s),
      layers: get('num_encoder_layers', s),
      heads: get('num_heads', s),
      query: get('query_head_dim', s),
      position: get('pos_head_dim', s),
      value: get('value_head_dim', s),
      kernel: get('cnn_module_kernel', s),
      hidden: weights.tensor(`${base}.layers.0.feed_forward1.in_proj.weight`).rows,
    };
  });
  if (stacks[0]!.width !== OUTER || weights.setting('output_downsampling_factor') !== 2) throw new Error('a Zapformer of this size is not supported.');
  const front: Front = {
    convolutions: [0, 3, 5],
    channels: [16, 64],
    activations: { convolution: 'swash', hidden: 'swash' },
    width: OUTER,
    norm: { factor: 0.15 },
  };
  const languages = weights.values('lang_embed.weight');
  const languageAt = weights.put(languages.slice(language * OUTER, (language + 1) * OUTER));

  /** The number of frames is always a multiple of four. The front end repeats the last one for that. */
  const own = (every: number) => ({ frames }: Layout) => (blocks(frames) * 4) / every;

  function layout(features: number): Layout {
    const all = framesOf(features);
    const space = new Space();
    space.take('result', blocks(Math.ceil(all / 2)) * OUTER * 2);
    space.take('front', blocks(all) * OUTER + 3 * OUTER);
    space.share(
      () => frontSpace(space, front, features),
      ...stacks.map(({ s, every, width, heads, query, position, value }) => () => {
        const b = blocks((blocks(all) * 4) / every);
        for (const name of ['now', 'before', 'sum', 'sound', 'sound.gate']) space.take(`${name}${s}`, b * width);
        space.take(`queries${s}`, b * heads * (2 * query + position));
        space.take(`attention${s}`, heads * b * 4 * b);
        space.take(`values${s}`, b * heads * value);
        space.take(`gate${s}`, b * heads * value);
        space.take(`power${s}`, b);
      }),
    );
    return { features, frames: all, results: Math.ceil(all / 2), at: { ...space.at, language: languageAt }, size: space.size };
  }

  const weighted = (name: string, weight: string) => weights.matrix(name, `${weight}.weight`, `${weight}.bias`);
  const ff = (name: string, weight: string) => ({ ...weighted(`${name}.in`, `${weight}.in_proj`), ...weighted(`${name}.out`, `${weight}.out_proj`) });
  const small = (name: string) => bits(Math.max(weights.value(name) ** 2, 1e-12));
  const values = ({ s, every, width, heads, value }: Stack): Values => ({
    width,
    ...Object.fromEntries(['now', 'before', 'sum', 'attention', 'values', 'gate', 'power', 'sound', 'sound.gate'].map((name) => [name, at(`${name}${s}`)])),
    'values.count': heads * value,
    'per.head': value,
    blocks: (layout) => blocks(own(every)(layout)),
    front: at('front'),
    every,
  });
  const beginValues = ({ s, base, heads, query, position, hidden }: Stack, l: number): Values => {
    const layer = `${base}.layers.${l}`;
    return {
      'queries.scale': bits(weights.value(`${layer}.self_attn.in_norm.scale`)),
      'queries.small': small(`${layer}.self_attn.in_norm.eps`),
      ...weighted('queries', `${layer}.self_attn.qkp_in_proj`),
      'queries.count': heads * (2 * query + position),
      'to.queries': at(`queries${s}`),
      ...ff('ff1', `${layer}.feed_forward1`),
      'ff1.count': hidden,
      ...weighted('pass', `${layer}.self_attn.vg_in_proj`),
    };
  };
  const between = stacks.map(({ base, width, every }) => {
    const matrix = weights.values(`${base}.proj.weight`); // width x (frames x OUTER)
    const inner = every * OUTER;
    const turned = new Float32Array(matrix.length);
    for (let i = 0; i < width; i++) for (let k = 0; k < inner; k++) turned[k * width + i] = matrix[i * inner + k]!;
    return { in: weights.put(matrix) / 4, out: weights.put(turned) / 4 };
  });

  const jobs = frontJobs(weights, front);
  const programs = { enter: enter(), attend: attend(false), attendAndListen: attend(true), listen: listen(), next: end(false), leave: end(true) };
  for (const stack of stacks) {
    const { s, base, every, heads, query, position, layers, kernel, hidden } = stack;
    const run = (name: string, program: Job['program'], more: Values) =>
      jobs.push({ name: `${s}.${name}`, program, values: { ...values(stack), ...more }, groups: (layout) => [blocks(own(every)(layout))] });
    const keep = weights.values(`${base}.residual_scales`);
    run('in', programs.enter, {
      'all.frames': own(1),
      'enter.inputs': every * OUTER,
      enter: between[s]!.in,
      keep: bits(keep[0]!),
      scale: bits(weights.value(`${base}.input_scale`)),
      ...beginValues(stack, 0),
    });
    const positions = positionTables(weights, stack, framesOf(LONGEST) / every);
    for (let l = 0; l < layers; l++) {
      const layer = `${base}.layers.${l}`;
      jobs.push(
        attention(`${s}.${l}.attention`, {
          heads, query, position,
          table: positions[l]!,
          scale: 1 / Math.sqrt(query),
          queries: at(`queries${s}`),
          attention: at(`attention${s}`),
          frames: own(every),
        }),
      );
      run(`${l}.attend`, kernel ? programs.attendAndListen : programs.attend, {
        ...weighted('out', `${layer}.self_attn.out_proj`),
        mean: weights.put(weights.values(`${layer}.self_attn.weighted_mean.weights`)),
        ...(kernel && weighted('sound', `${layer}.conv_module.in_proj`)),
      });
      if (kernel) {
        const shape = taps(kernel, kernel - 1);
        run(`${l}.listen`, programs.listen, {
          reach: shape.before,
          taps: weights.put(spread(weights.values(`${layer}.conv_module.depthwise_conv.weight`), kernel, shape)) / 4,
          mean: weights.put(weights.values(`${layer}.conv_module.weighted_mean.weights`)),
          ...weighted('out', `${layer}.conv_module.out_proj`),
          ...ff('ff2', `${layer}.feed_forward2`),
          'ff2.count': hidden,
        });
      }
      const last = l === layers - 1;
      const ballast = 100 * Math.abs(weights.value(`${layer}.norm.ballast_frames`));
      run(`${l}.end`, last ? programs.leave : programs.next, {
        scale: bits(weights.value(`${layer}.norm.scale`)),
        offset: bits(weights.value(`${layer}.norm.offset`)),
        ballast: bits(ballast),
        'ballast.power': bits(ballast * weights.value(`${layer}.norm.ballast_rms`) ** 2),
        keep: bits(keep[l + 1]!),
        ...(last ? { leave: between[s]!.out } : beginValues(stack, l + 1)),
      });
    }
  }
  jobs.push({
    name: 'out',
    program: out(),
    values: {
      front: at('front'),
      result: at('result'),
      scale: bits(weights.value('encoder.out_norm.scale')),
      small: small('encoder.out_norm.eps'),
    },
    groups: ({ results }) => [blocks(results)],
  });
  return { jobs, weights, layout, width: 2 * OUTER, longest: LONGEST };
}

const lanes = (value: (r: number) => string) => `vec4<f32>(${[0, 1, 2, 3].map(value).join(', ')})`;

/** Into a stack: the channels of several frames become one vector. */
function enter() {
  const inputs = new Inputs();
  const { u, f } = inputs;
  const width = u('width');
  // A portion of the inputs is always one of these frames.
  const produce = `      let q = first / ${OUTER}u;
      for (var c = lid; c < n; c += ${TEAM}u) { M[${HIDDEN}u + c] = ${lanes((r) => `frame(q + ${r}u * ${u('every')}, c)`)}; }`;
  return program(
    inputs,
    `  start = b * 4u * ${u('every')};\n` +
      residual(inputs, { name: 'enter', inputs: u('enter.inputs'), dense: true }, width, produce) +
      channels(width, `A[${u('sum')} + b * ${width} + c] = M[c] * ${f('keep')}; M[c] *= ${f('scale')};`) + barrier +
      begin(inputs),
    `
var<private> start: u32;
fn frame(i: u32, c: u32) -> f32 { let t = min(start + i, ${u('all.frames')} - 1u); return A[${u('front')} + t / 4u * ${OUTER}u + c][t % 4u]; }
`,
  );
}

/** The first steps of a layer: queries for the attention, a feed-forward layer, and what the attention passes on. */
function begin(inputs: Inputs): string {
  const { u, f } = inputs;
  const width = u('width');
  const count = u('values.count');
  return (
    store(u('before'), width) +
    `  {\n${squares(width, 'M[c]')}  let factor = ${f('queries.scale')} / sqrt(total / f32(${width}) + ${f('queries.small')});\n` +
    outputs(inputs, { name: 'queries', inputs: width }, u('queries.count'), (o, value) => `A[${u('to.queries')} + b * ${u('queries.count')} + ${o}] = ${value};`, { factor: 'factor' }) +
    '  }\n' +
    feedForward(inputs, 'ff1', width, u('ff1.count'), 'silu') +
    outputs(inputs, { name: 'pass', inputs: width }, count, (o, value, before, after) =>
      `A[${u('values')} + b * ${count} + ${o}] = ${value} * sigmoid(${before}); A[${u('gate')} + b * ${count} + ${o}] = sigmoid(${after});`, { sets: 3 }) +
    store(u('now'), width)
  );
}

/** A layer changes only a quarter of the way. The norm after it needs to know how strong all frames before are. */
function finish({ u }: Inputs): string {
  const width = u('width');
  return (
    channels(width, `let old = A[${u('before')} + b * ${width} + c]; M[c] = old + 0.25 * (M[c] - old);`) + barrier +
    `  {\n${squares(width, 'M[c]')}  if (lid == 0u) { A[${u('power')} + b] = total / f32(${width}); }\n  }\n` +
    store(u('now'), width)
  );
}

/** Attention, then either the input of the convolution or the end of the layer. */
function attend(listens: boolean) {
  const inputs = new Inputs();
  const { u } = inputs;
  const width = u('width');
  const count = u('values.count');
  return program(
    inputs,
    load(u('now'), width) +
      residual(inputs, { name: 'out', inputs: count }, width, attended(inputs, { channels: count, perHead: u('per.head'), gate: `A[${u('gate')} + b * ${count} + CHANNEL]`, mean: u('mean') })) +
      (listens
        ? outputs(inputs, { name: 'sound', inputs: width }, width, (o, value, gate) =>
            `A[${u('sound')} + b * ${width} + ${o}] = ${value}; A[${u('sound.gate')} + b * ${width} + ${o}] = sigmoid(${gate});`, { sets: 2, factor: '3.0' }) +
          store(u('now'), width)
        : finish(inputs)),
  );
}

/** A convolution over the past, plus the average of all of it, and a second feed-forward layer. */
function listen() {
  const inputs = new Inputs();
  const { u } = inputs;
  const width = u('width');
  const produce = `      let share = 1.0 / vec4<f32>(vec4<u32>(b * 4u + 1u, b * 4u + 2u, b * 4u + 3u, b * 4u + 4u));
      for (var i = lid; i < n; i += ${TEAM}u) { let c = first + i; let w = ${u('taps')} + c * (${u('reach')} + 2u);
        var y = vec4<f32>(); var all = 0.0; var x = vec4<f32>();
        for (var k = 0u; k <= b; k++) {
          x = A[${u('sound')} + k * ${width} + c];
          if (k + ${u('reach')} >= b) { let t = w + k + ${u('reach')} - b; let p = F4[t]; let q = F4[t + 1u]; y += ${convolve('x', 'p', 'q')}; }
          if (k < b) { all += dot(x, vec4<f32>(1.0)); }
        }
        M[${HIDDEN}u + i] = silu((y + (all + ${upTo('x')}) * share * F[${u('mean')} + c]) * A[${u('sound.gate')} + b * ${width} + c]); }`;
  return program(
    inputs,
    load(u('now'), width) +
      residual(inputs, { name: 'out', inputs: width }, width, produce) +
      feedForward(inputs, 'ff2', width, u('ff2.count'), 'silu') +
      finish(inputs),
  );
}

/** The norm at the end of a layer, then the beginning of the next one, or out of the stack. */
function end(last: boolean) {
  const inputs = new Inputs();
  const { u, f } = inputs;
  const width = u('width');
  const norm =
    load(u('now'), width) +
    `  if (lid == 0u) {
    var sum = ${f('ballast.power')};
    for (var k = 0u; k < b; k++) { sum += dot(A[${u('power')} + k], vec4<f32>(1.0)); }
    let own = A[${u('power')} + b];
    let count = ${f('ballast')} + vec4<f32>(vec4<u32>(b * 4u + 1u, b * 4u + 2u, b * 4u + 3u, b * 4u + 4u));
    M[${HIDDEN}u] = ${f('scale')} * sqrt(count / max(sum + ${upTo('own')}, vec4<f32>(1e-12))) + ${f('offset')};
  }
${barrier}` +
    channels(width, `M[c] = clamp(M[c] * M[${HIDDEN}u], vec4<f32>(-5.0), vec4<f32>(5.0)); let k = ${u('sum')} + b * ${width} + c; let kept = A[k] + ${f('keep')} * M[c]; ${last ? 'M[c]' : 'A[k]'} = kept;`) +
    barrier;
  if (!last) return program(inputs, norm + begin(inputs));
  // One vector becomes the channels of several frames again, which are added to what went in.
  const every = u('every');
  const row = (l: number) => `y[(4u * g + ${l}u) % ${every}][e][(4u * g + ${l}u) / ${every}]`;
  return program(
    inputs,
    `${norm}  { let o = lid * 4u; var y: array<mat4x4<f32>, 4>;
    for (var q = 0u; q < ${every}; q++) { dense_tile_0(${u('leave')} + (q * ${OUTER}u + o) * (${width} / 4u), ${width} / 4u, ${width} / 4u); y[q] = mat4x4<f32>(R0, R1, R2, R3); }
    for (var g = 0u; g < ${every}; g++) { for (var e = 0u; e < 4u; e++) {
      A[${u('front')} + (b * ${every} + g) * ${OUTER}u + o + e] += ${lanes(row)}; } } }\n`,
  );
}

/** Out of the encoder: the channels of two frames become one vector, which is made equally strong everywhere. */
function out() {
  const inputs = new Inputs();
  const { u, f } = inputs;
  const width = 2 * OUTER;
  const body =
    channels(OUTER, `let x = A[${u('front')} + 2u * b * ${OUTER}u + c]; let y = A[${u('front')} + (2u * b + 1u) * ${OUTER}u + c];
    M[c] = vec4<f32>(x.xz, y.xz); M[${OUTER}u + c] = vec4<f32>(x.yw, y.yw);`) +
    barrier +
    squares(width, 'M[c]') +
    `  let factor = ${f('scale')} / sqrt(total / ${width}.0 + ${f('small')});
  for (var t = lid; t < ${width / 4}u; t += ${TEAM}u) {
    let z = transpose(mat4x4<f32>(${[0, 1, 2, 3].map((e) => `M[4u * t + ${e}u] * factor`).join(', ')}));
    for (var l = 0u; l < 4u; l++) { A[${u('result')} + (b * 4u + l) * ${width / 4}u + t] = z[l]; } }\n`;
  return program(inputs, body);
}

/** For every layer: what the attention adds for every distance between two frames, already multiplied by its matrix. */
function positionTables(weights: Weights, { base, layers, heads, position }: Stack, longest: number): { at: number; middle: number; length: number }[] {
  const frames = Math.ceil(longest) + 4;
  const length = 2 * frames - 1;
  // The angular frequencies with triangles around them, as in angular_freq_basis of TinyASR.
  const count = 64;
  const low = 0.001;
  const frequencies = Float64Array.from({ length: count }, (_, k) => (k ? Math.PI * (Math.exp(Math.log(low) + ((Math.log(1 + low) - Math.log(low)) * k) / (count - 1)) - low) : 0));
  const left = frequencies.map((x, k) => (k ? x - frequencies[k - 1]! : frequencies[1]! - x));
  const right = frequencies.map((x, k) => (k + 1 < count ? frequencies[k + 1]! - x : x - frequencies[k - 1]!));
  const basis = new Float64Array(length * 2 * count);
  basis.fill(1, (frames - 1) * 2 * count, (frames - 1) * 2 * count + count);
  for (let d = 1; d < frames; d++) {
    for (let k = 0; k < count; k++) {
      const [x, l, r] = [frequencies[k]!, left[k]!, right[k]!];
      const scale = 1 / (0.5 * (l + r) * d * d);
      const wave = (of: (angle: number) => number) => ((of(x * d) - of((x - r) * d)) / r + (of(x * d) - of((x + l) * d)) / l) * scale;
      const real = wave(Math.cos);
      const imaginary = wave(Math.sin);
      const after = (frames - 1 + d) * 2 * count + k;
      const before = (frames - 1 - d) * 2 * count + k;
      basis[after] = basis[before] = real;
      basis[after + count] = imaginary;
      basis[before + count] = -imaginary;
    }
  }
  return Array.from({ length: layers }, (_, l) => {
    const matrix = weights.values(`${base}.layers.${l}.self_attn.rel_pos.weight`);
    const table = new Float32Array(heads * length * position);
    for (let i = 0; i < length; i++) {
      for (let o = 0; o < heads * position; o++) {
        let sum = 0;
        for (let k = 0; k < 2 * count; k++) sum += matrix[o * 2 * count + k]! * basis[i * 2 * count + k]!;
        table[(Math.floor(o / position) * length + i) * position + (o % position)] = sum;
      }
    }
    return { at: weights.put(table) / 4, middle: frames - 1, length };
  });
}
