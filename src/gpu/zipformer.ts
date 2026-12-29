// The encoder of the older models of TinyASR, among them the one for English, Russian and Ukrainian: a Zipformer2.
// Six stacks of layers, of which the inner ones work with fewer frames. The original is in src/model.rs of TinyASR.

import { attended, attention } from './attention.ts';
import { framesOf, frontJobs, frontSpace, type Front } from './front.ts';
import { bits, blocks, Space, type Job, type Layout, type Plan, type Weights } from './plan.ts';
import {
  HIDDEN, Inputs, TEAM, barrier, channels, convolve, feedForward, frames, load, outputs, program, residual, spread,
  squares, store, taps,
} from './wgsl.ts';

interface Stack {
  s: number;
  base: string;
  /** It works with one of so many frames. */
  every: number;
  width: number;
  layers: number;
  heads: number;
  query: number;
  position: number;
  /** Channels per head of what self-attention passes on. */
  value: number;
  /** Frames that a convolution sees. */
  kernel: number;
  /** Channels of the "nonlinear attention". */
  nonlinear: number;
  /** Hidden channels of the three feed-forward layers. */
  hidden: [number, number, number];
}

type Values = Job['values'];

/** 30 s. The tables of relative positions are made for so many frames. */
const LONGEST = 3000;
const LANES = ['x', 'y', 'z', 'w'] as const;
const at = (name: string) => (layout: Layout) => layout.at[name]!;

export function zipformer(weights: Weights, language: number): Plan {
  const get = (name: string, s: number) => weights.setting(`${name}.${s}`);
  const stacks = Array.from({ length: weights.setting('n_stacks') }, (_, s): Stack => {
    const every = get('downsampling_factor', s);
    const base = `encoder.encoders.${s}${every === 1 ? '' : '.encoder'}.layers`;
    const heads = get('num_heads', s);
    const rows = (name: string) => weights.tensor(`${base}.0.${name}.in_proj.weight`).rows;
    return {
      s, base, every, heads,
      width: get('encoder_dim', s),
      layers: get('num_encoder_layers', s),
      query: get('query_head_dim', s),
      position: get('pos_head_dim', s),
      value: rows('self_attn1') / heads,
      kernel: get('cnn_module_kernel', s),
      nonlinear: rows('nonlin_attention') / 3,
      hidden: [rows('feed_forward1'), rows('feed_forward2'), rows('feed_forward3')],
    };
  });
  const first = stacks[0]!;
  const widest = Math.max(...stacks.map(({ width }) => width));
  const front: Front = {
    convolutions: [0, 4, 7],
    channels: [8, 32],
    activations: { convolution: 'swoosh_r', hidden: 'swoosh_l' },
    width: first.width,
    norm: { bias: weights.values('encoder_embed.out_norm.bias'), scale: Math.exp(weights.value('encoder_embed.out_norm.log_scale')) },
  };
  const languages = weights.values('lang_embed.weight');
  const languageAt = weights.put(languages.slice(language * first.width, (language + 1) * first.width));

  function layout(features: number): Layout {
    const all = framesOf(features);
    const space = new Space();
    space.take('result', blocks(Math.ceil(all / 2)) * widest);
    space.take('front', blocks(all) * first.width);
    for (const { s, width, every } of stacks) {
      space.take(`now${s}`, blocks(Math.ceil(all / every)) * width);
      // Its result, with all frames again.
      if (every > 1) space.take(`full${s}`, blocks(all) * width);
      else space.at[`full${s}`] = space.at[`now${s}`]!;
    }
    space.share(
      () => frontSpace(space, front, features),
      ...stacks.map(({ s, every, width, heads, query, position, value, nonlinear }) => () => {
        const b = blocks(Math.ceil(all / every));
        space.take(`before${s}`, b * width);
        space.take(`queries${s}`, b * heads * (2 * query + position));
        space.take(`attention${s}`, heads * b * 4 * b);
        space.take(`nonlinear${s}`, b * nonlinear);
        space.take(`gate${s}`, b * nonlinear);
        space.take(`values${s}`, b * heads * value);
        space.take(`sound${s}`, b * width);
      }),
    );
    return { features, frames: all, results: Math.ceil(all / 2), at: { ...space.at, language: languageAt }, size: space.size };
  }

  const weighted = (name: string, weight: string) => weights.matrix(name, `${weight}.weight`, `${weight}.bias`);
  const ff = (name: string, layer: string, i: 1 | 2 | 3) => ({
    ...weighted(`${name}.in`, `${layer}.feed_forward${i}.in_proj`),
    ...weighted(`${name}.out`, `${layer}.feed_forward${i}.out_proj`),
  });
  /** As weights for the frames that become one. */
  const shares = (name: string) => {
    const values = weights.values(name).map(Math.exp);
    const sum = values.reduce((a, b) => a + b);
    return weights.put(values.map((value) => value / sum));
  };
  const combine = stacks.map(({ s, every }) => (every > 1 ? weights.put(weights.values(`encoder.encoders.${s}.out_combiner.bypass_scale`)) : 0));

  /** The result of a stack, or of the front end, for \`whole\` in the program. */
  function wholeValues(s: number): Values {
    const stack = stacks[s];
    if (!stack) return { full: at('front'), 'full.width': first.width, 'full.every': 1, less: 0, source: 0, 'source.width': 0, combine: 0 };
    return {
      full: at(`full${s}`),
      'full.width': stack.width,
      'full.every': stack.every,
      less: at(`now${s}`),
      source: at(s ? `full${s - 1}` : 'front'),
      'source.width': (stacks[s - 1] ?? first).width,
      combine: combine[s]!,
    };
  }

  const values = (stack: Stack): Values => ({
    width: stack.width,
    now: at(`now${stack.s}`),
    before: at(`before${stack.s}`),
    frames: ({ frames }) => Math.ceil(frames / stack.every),
    blocks: ({ frames }) => blocks(Math.ceil(frames / stack.every)),
    attention: at(`attention${stack.s}`),
  });
  const beginValues = ({ s, base, heads, query, position, nonlinear, hidden }: Stack, l: number): Values => ({
    ...weighted('queries', `${base}.${l}.self_attn_weights.in_proj`),
    ...ff('ff1', `${base}.${l}`, 1),
    ...weighted('nonlinear', `${base}.${l}.nonlin_attention.in_proj`),
    'queries.count': heads * (2 * query + position),
    'ff1.count': hidden[0],
    'nonlinear.count': nonlinear,
    'to.queries': at(`queries${s}`),
    'to.nonlinear': at(`nonlinear${s}`),
    'to.gate': at(`gate${s}`),
  });
  function convolutionValues({ s, base, width, kernel }: Stack, l: number, i: 1 | 2): Values {
    const name = `${base}.${l}.conv_module${i}`;
    const half = (kernel + 1) / 2;
    const shape = taps(kernel, half - 1);
    const causal = new Float32Array(width * kernel);
    const short = weights.values(`${name}.depthwise_conv.causal_conv.weight`);
    for (let c = 0; c < width; c++) causal.set(short.subarray(c * half, (c + 1) * half), c * kernel);
    const edges = weights.values(`${name}.depthwise_conv.chunkwise_conv_scale`); // side, channel, frame
    const left = new Float32Array(Math.ceil(kernel / 4) * 4 * width);
    const right = new Float32Array(kernel * width);
    for (let c = 0; c < width; c++) {
      for (let k = 0; k < kernel; k++) {
        left[((k >> 2) * width + c) * 4 + (k & 3)] = edges[c * kernel + k]!;
        right[k * width + c] = edges[(width + c) * kernel + k]!;
      }
    }
    return {
      kernel,
      reach: shape.before,
      causal: weights.put(spread(causal, kernel, shape)) / 4,
      'causal.bias': weights.put(weights.values(`${name}.depthwise_conv.causal_conv.bias`)),
      centred: weights.put(spread(weights.values(`${name}.depthwise_conv.chunkwise_conv.weight`), kernel, shape)) / 4,
      'centred.bias': weights.put(weights.values(`${name}.depthwise_conv.chunkwise_conv.bias`)),
      left: weights.put(left) / 4,
      right: weights.put(right),
      ...weighted('conv.out', `${name}.out_proj`),
      sound: at(`sound${s}`),
    };
  }

  const jobs = frontJobs(weights, front);
  const programs = { enter: enter(), nonlinear: nonlinear(), attend: attend(), middle: middle(), end: end() };
  for (const stack of stacks) {
    const { s, base, every, width, layers, heads, query, position, value, hidden } = stack;
    const run = (name: string, program: Job['program'], more: Values) =>
      jobs.push({ name: `${s}.${name}`, program, values: { ...values(stack), ...more }, groups: ({ frames }) => [blocks(Math.ceil(frames / every))] });
    const whole = wholeValues(s - 1);
    run('in', programs.enter, {
      ...whole,
      ...beginValues(stack, 0),
      most: Math.max(width, whole['full.width'] as number),
      every,
      shares: every > 1 ? shares(`encoder.encoders.${s}.downsample.bias`) : weights.put(Float32Array.of(1)),
      'all.frames': ({ frames }) => frames,
      'all.blocks': ({ frames }) => blocks(frames),
    });
    const positions = positionTables(weights, stack, Math.ceil(framesOf(LONGEST) / every) + 4);
    for (let l = 0; l < layers; l++) {
      const layer = `${base}.${l}`;
      const padded = (name: string) => weights.inputs(`${layer}.${name}.weight`);
      jobs.push(
        attention(`${s}.${l}.attention`, {
          heads, query, position,
          table: positions[l]!,
          scale: 1,
          queries: at(`queries${s}`),
          attention: at(`attention${s}`),
          frames: ({ frames }) => Math.ceil(frames / every),
        }),
      );
      run(`${l}.nonlinear`, programs.nonlinear, {
        ...weighted('out', `${layer}.nonlin_attention.out_proj`),
        'out.inputs': padded('nonlin_attention.out_proj'),
        ...weighted('values', `${layer}.self_attn1.in_proj`),
        'values.count': heads * value,
        values: at(`nonlinear${s}`),
        'nonlinear.count': stack.nonlinear,
        gate: at(`gate${s}`),
        'to.values': at(`values${s}`),
      });
      const attending = (i: 1 | 2): Values => ({
        ...weighted('out', `${layer}.self_attn${i}.out_proj`),
        'out.inputs': padded(`self_attn${i}.out_proj`),
        ...weighted('sound', `${layer}.conv_module${i}.in_proj`),
        values: at(`values${s}`),
        'values.count': heads * value,
        'per.head': value,
        'to.sound': at(`sound${s}`),
      });
      run(`${l}.attend1`, programs.attend, attending(1));
      run(`${l}.middle`, programs.middle, {
        ...convolutionValues(stack, l, 1),
        ...ff('ff2', layer, 2),
        'ff2.count': hidden[1],
        middle: weights.put(weights.values(`${layer}.bypass_mid.bypass_scale`)),
        ...weighted('values', `${layer}.self_attn2.in_proj`),
        'values.count': heads * value,
        'to.values': at(`values${s}`),
      });
      run(`${l}.attend2`, programs.attend, attending(2));
      const last = l === layers - 1;
      run(`${l}.end`, last ? programs.end.last : programs.end.usual, {
        ...convolutionValues(stack, l, 2),
        ...ff('ff3', layer, 3),
        'ff3.count': hidden[2],
        norm: weights.put(weights.values(`${layer}.norm.bias`)),
        scale: bits(Math.exp(weights.value(`${layer}.norm.log_scale`))),
        bypass: weights.put(weights.values(`${layer}.bypass.bypass_scale`)),
        ...(!last && beginValues(stack, l + 1)),
      });
    }
  }

  // The channels of the last stack, then those that only wider ones before it have.
  const parts: Stack[] = [];
  for (const stack of stacks.toReversed()) if (stack.width > (parts.at(-1)?.width ?? 0)) parts.push(stack);
  jobs.push({
    name: 'out',
    program: leave(parts, widest),
    values: {
      ...wholeValues(stacks.length - 1),
      ...Object.fromEntries(parts.map(({ s }) => [`full${s}`, at(`full${s}`)])),
      every: 2,
      shares: shares('encoder.downsample_output.bias'),
      'all.frames': ({ frames }) => frames,
      'all.blocks': ({ frames }) => blocks(frames),
      result: at('result'),
    },
    groups: ({ results }) => [blocks(results)],
  });
  return { jobs, weights, layout, width: widest, longest: LONGEST };
}

/**
 * The function \`whole\` returns four frames of the result of a stack, with all frames: block \`g\`, channel \`c\`. If the
 * stack worked with fewer, they are repeated and mixed with what had gone into the stack.
 */
const whole = ({ u }: Inputs) => /* wgsl */ `
fn whole(g: u32, c: u32) -> vec4<f32> {
  let every = ${u('full.every')}; let width = ${u('full.width')};
  if (every == 1u) { return A[${u('full')} + g * width + c]; }
  let z = A[${u('less')} + g / every * width + c];
  var old = vec4<f32>();
  if (c < ${u('source.width')}) { old = A[${u('source')} + g * ${u('source.width')} + c]; }
  let new = vec4<f32>(z[4u * g / every % 4u], z[(4u * g + 1u) / every % 4u], z[(4u * g + 2u) / every % 4u], z[(4u * g + 3u) / every % 4u]);
  return old + (new - old) * F[${u('combine')} + c];
}
`.replaceAll('new', 'fresh');

/**
 * Adds to \`sum\` one frame for every so many ones, for the four frames of the block. After the end, the last frame goes
 * on. \`get\` sets X to the frames of block \`g\`.
 */
const fewer = ({ u }: Inputs, get: string) => /* wgsl */ `var X = vec4<f32>();
      for (var i = 0u; i < ${u('every')}; i++) {
        let g = b * ${u('every')} + i;
        if (g < ${u('all.blocks')}) {
          ${get}
          if (g + 1u == ${u('all.blocks')}) {
            let end = X[(${u('all.frames')} - 1u) % 4u];
            X = select(X, vec4<f32>(end), vec4<u32>(4u * g, 4u * g + 1u, 4u * g + 2u, 4u * g + 3u) >= vec4<u32>(${u('all.frames')}));
          }
        } else { X = vec4<f32>(X.w); }
        for (var l = 0u; l < 4u; l++) { let k = 4u * i + l; sum[k / ${u('every')}] += F[${u('shares')} + k % ${u('every')}] * X[l]; }
      }`;

/** Into a stack. */
function enter() {
  const inputs = new Inputs();
  const { u } = inputs;
  const body = channels(u('most'), `
    var sum = vec4<f32>();
    if (c < ${u('full.width')}) {
      ${fewer(inputs, `X = whole(g, c); if (${u('full.every')} > 1u) { A[${u('full')} + g * ${u('full.width')} + c] = X; }`)}
    }
    if (c < ${u('width')}) { M[c] = sum; }`);
  return program(inputs, body + barrier + begin(inputs), whole(inputs));
}

/** The first steps of a layer: queries for the attention, a feed-forward layer, and input for the nonlinear attention. */
function begin(inputs: Inputs): string {
  const { u } = inputs;
  const width = u('width');
  const count = u('nonlinear.count');
  return (
    store(u('before'), width) +
    outputs(inputs, { name: 'queries', inputs: width }, u('queries.count'), (o, value) => `A[${u('to.queries')} + b * ${u('queries.count')} + ${o}] = ${value};`) +
    feedForward(inputs, 'ff1', width, u('ff1.count'), 'swoosh_l') +
    outputs(inputs, { name: 'nonlinear', inputs: width }, count, (o, gate, value, second) =>
      `A[${u('to.nonlinear')} + b * ${count} + ${o}] = ${value} * squash(${gate}); A[${u('to.gate')} + b * ${count} + ${o}] = ${second};`, { sets: 3 }) +
    store(u('now'), width)
  );
}

/** The nonlinear attention, and what the first self-attention passes on. */
function nonlinear() {
  const inputs = new Inputs();
  const { u } = inputs;
  const count = u('nonlinear.count');
  return program(
    inputs,
    load(u('now'), u('width')) +
      residual(inputs, { name: 'out', inputs: u('out.inputs') }, u('width'), attended(inputs, { channels: count, perHead: count, gate: `A[${u('gate')} + b * ${count} + CHANNEL]` })) +
      passOn(inputs) +
      store(u('now'), u('width')),
  );
}
const passOn = (inputs: Inputs) =>
  outputs(inputs, { name: 'values', inputs: inputs.u('width') }, inputs.u('values.count'), (o, value) => `A[${inputs.u('to.values')} + b * ${inputs.u('values.count')} + ${o}] = ${value};`);

/** Self-attention, and the input of the convolution after it. */
function attend() {
  const inputs = new Inputs();
  const { u } = inputs;
  const width = u('width');
  return program(
    inputs,
    load(u('now'), width) +
      residual(inputs, { name: 'out', inputs: u('out.inputs') }, width, attended(inputs, { channels: u('values.count'), perHead: u('per.head') })) +
      `  let real = ${frames(u('frames'))};\n` +
      outputs(inputs, { name: 'sound', inputs: width }, width, (o, value, gate) => `A[${u('to.sound')} + b * ${width} + ${o}] = ${value} * sigmoid(${gate}) * real;`, { sets: 2 }) +
      store(u('now'), width),
  );
}

/** The first convolution, a feed-forward layer, and what the second self-attention passes on. */
function middle() {
  const inputs = new Inputs();
  const { u } = inputs;
  const width = u('width');
  return program(
    inputs,
    load(u('now'), width) +
      convolution(inputs) +
      feedForward(inputs, 'ff2', width, u('ff2.count'), 'swoosh_l') +
      channels(width, `let old = A[${u('before')} + b * ${width} + c]; M[c] = old + (M[c] - old) * F[${u('middle')} + c];`) + barrier +
      passOn(inputs) +
      store(u('now'), width),
  );
}

/** The second convolution, a feed-forward layer, the end of this layer, and the beginning of the next one. */
function end() {
  const one = (last: boolean) => {
    const inputs = new Inputs();
    const { u, f } = inputs;
    const width = u('width');
    return program(
      inputs,
      load(u('now'), width) +
        convolution(inputs) +
        feedForward(inputs, 'ff3', width, u('ff3.count'), 'swoosh_l') +
        `  {\n${squares(width, `M[c] - F[${u('norm')} + c]`)}  let factor = ${f('scale')} / sqrt(total / f32(${width}));\n` +
        channels(width, `let old = A[${u('before')} + b * ${width} + c]; M[c] = old + (M[c] * factor - old) * F[${u('bypass')} + c];`) + `${barrier}  }\n` +
        (last ? store(u('now'), width) : begin(inputs)),
    );
  };
  return { usual: one(false), last: one(true) };
}

/**
 * A convolution over time, added to the block. It has two parts: one that sees only the past, and one that also sees
 * the future, which is stronger or weaker near the beginning and the end.
 */
function convolution(inputs: Inputs): string {
  const { u } = inputs;
  const width = u('width');
  const quads = `(2u * ${u('reach')} + 2u)`;
  const right = LANES.map((lane, l) => `{ let i = b * 4u + ${u('kernel')} + ${l}u; if (i >= ${u('frames')} && i < ${u('frames')} + ${u('kernel')}) { edge.${lane} += F[${u('right')} + (i - ${u('frames')}) * ${width} + c]; } }`);
  return residual(inputs, { name: 'conv.out', inputs: width }, width, `      for (var i = lid; i < n; i += ${TEAM}u) { let c = first + i;
        var x = vec4<f32>(F[${u('causal.bias')} + c]); var y = vec4<f32>(F[${u('centred.bias')} + c]);
        let v = ${u('causal')} + c * ${quads}; let w = ${u('centred')} + c * ${quads};
        var p = F4[w]; var r = F4[v];
        for (var k = 0u; k <= 2u * ${u('reach')}; k++) {
          let q = F4[w + k + 1u]; let g = b + k - ${u('reach')}; // wraps around below zero
          var s = vec4<f32>(); if (g < ${u('blocks')}) { s = A[${u('sound')} + g * ${width} + c]; }
          y += ${convolve('s', 'p', 'q')};
          if (k <= ${u('reach')}) { let t = F4[v + k + 1u]; x += ${convolve('s', 'r', 't')}; r = t; }
          p = q;
        }
        var edge = vec4<f32>(1.0);
        if (b * 4u < ${u('kernel')}) { edge += F4[${u('left')} + b * ${width} + c]; }
        ${right.join('\n        ')}
        M[${HIDDEN}u + i] = swoosh_r(x + y * edge); }`);
}

/** Out of the encoder: half as many frames, and the channels of several stacks. */
function leave(parts: readonly Stack[], widest: number) {
  const inputs = new Inputs();
  const { u } = inputs;
  // The last stack's result is not in memory with all frames. Those of the others are, since the next stack needed them.
  const get = parts
    .map(({ s, width }, i) => (i ? `if (c < ${width}u) { X = A[${u(`full${s}`)} + g * ${width}u + c]; }` : `if (c < ${width}u) { X = whole(g, c); }`))
    .join(' else ');
  const body = `  for (var t = lid; t < ${widest / 4}u; t += ${TEAM}u) {
    var y: mat4x4<f32>;
    for (var e = 0u; e < 4u; e++) { let c = t * 4u + e; var sum = vec4<f32>();
      ${fewer(inputs, get)}
      y[e] = sum; }
    let z = transpose(y);
    for (var l = 0u; l < 4u; l++) { A[${u('result')} + (b * 4u + l) * ${widest / 4}u + t] = z[l]; } }\n`;
  return program(inputs, body, whole(inputs));
}

/** For every layer: what the attention adds for every distance between two frames, already multiplied by its matrix. */
function positionTables(weights: Weights, { base, layers, heads, position }: Stack, frames: number): { at: number; middle: number; length: number }[] {
  const size = weights.setting('pos_dim');
  const length = 2 * frames - 1;
  // CompactRelPositionalEncoding of icefall.
  const encoding = new Float64Array(length * size);
  const root = Math.sqrt(size);
  for (let i = 0; i < length; i++) {
    const distance = i - (frames - 1);
    const pressed = root * Math.sign(distance) * (Math.log(Math.abs(distance) + root) - Math.log(root));
    const angle = Math.atan(pressed / (size / (2 * Math.PI)));
    for (let k = 0; k < size / 2; k++) {
      encoding[i * size + 2 * k] = Math.cos(angle * (k + 1));
      encoding[i * size + 2 * k + 1] = Math.sin(angle * (k + 1));
    }
    encoding[(i + 1) * size - 1] = 1;
  }
  return Array.from({ length: layers }, (_, l) => {
    const matrix = weights.values(`${base}.${l}.self_attn_weights.linear_pos.weight`);
    const table = new Float32Array(heads * length * position);
    for (let i = 0; i < length; i++) {
      for (let o = 0; o < heads * position; o++) {
        let sum = 0;
        for (let k = 0; k < size; k++) sum += matrix[o * size + k]! * encoding[i * size + k]!;
        table[(Math.floor(o / position) * length + i) * position + (o % position)] = sum;
      }
    }
    return { at: weights.put(table) / 4, middle: frames - 1, length };
  });
}
