// The parts that the GPU programs are put together from.
//
// Sound is processed in blocks of four frames. A matrix with one row per frame is stored block by block, and in a block
// channel by channel, so that one vec4 holds the same channel of four neighbouring frames ("lanes"). One workgroup
// computes one block, and does as many steps as possible in a row: every step that looks at each frame by itself needs
// nothing from other workgroups. Only attention and convolutions over time do, so a new job starts there.
//
// A weight is then read once for four frames, and there are about 100 jobs per phrase instead of 400. Both matter more
// than the arithmetic, because phrases are short.

/** Invocations per workgroup. */
export const TEAM = 64;
/** Hidden channels of a layer are computed in portions of this size, so that they fit into the memory of a workgroup. */
export const PORTION = 256;
/** The channels of the block are at M[0], hidden ones at M[HIDDEN]. Both together are below the 16 KB that every GPU has. */
export const HIDDEN = 512;

/** Collects the names of the numbers that a program gets with every job. */
export class Inputs {
  readonly names: string[] = [];
  /** A whole number. */
  u = (name: string): string => {
    let i = this.names.indexOf(name);
    if (i < 0) i = this.names.push(name) - 1;
    if (i >= 64) throw new Error('too many numbers for one job');
    return `U[${i >> 2}].${'xyzw'[i & 3]}`;
  };
  /** Any number. */
  f = (name: string): string => `bitcast<f32>(${this.u(name)})`;
}

export interface Program {
  code: string;
  names: readonly string[];
}

const PRELUDE = /* wgsl */ `
@group(0) @binding(0) var<uniform> U: array<vec4<u32>, 16>;
@group(0) @binding(1) var<storage, read> C: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> F: array<f32>;
@group(0) @binding(3) var<storage, read> F4: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> A: array<vec4<f32>>;
var<workgroup> M: array<vec4<f32>, ${HIDDEN + PORTION}>;
var<private> R0: vec4<f32>;
var<private> R1: vec4<f32>;
var<private> R2: vec4<f32>;
var<private> R3: vec4<f32>;

fn softplus(x: vec4<f32>) -> vec4<f32> { return max(x, vec4<f32>(0.0)) + log(1.0 + exp(-abs(x))); }
fn swoosh_l(x: vec4<f32>) -> vec4<f32> { return softplus(x - 4.0) - 0.08 * x - 0.035; }
fn swoosh_r(x: vec4<f32>) -> vec4<f32> { return softplus(x - 1.0) - 0.08 * x - 0.3132617; }
fn swash(x: vec4<f32>) -> vec4<f32> { return 0.25 * softplus(4.0 * x - 1.0) - 0.08 * x - 0.07831542; }
fn sigmoid(x: vec4<f32>) -> vec4<f32> { return 1.0 / (1.0 + exp(-clamp(x, vec4<f32>(-80.0), vec4<f32>(80.0)))); }
fn silu(x: vec4<f32>) -> vec4<f32> { return x * sigmoid(x); }
// Some drivers compute tanh of large numbers as infinity divided by infinity.
fn squash(x: vec4<f32>) -> vec4<f32> { return tanh(clamp(x, vec4<f32>(-20.0), vec4<f32>(20.0))); }
`;

/**
 * Four outputs of a matrix with 4-bit weights, for the channels from M[at] on. Codes are 0 to 15, and 8 means zero. They
 * become numbers with the fastest unpacking that GPUs have, which divides by 255. "Minus 8" is done once per group of 64
 * channels, on the sum.
 *
 * There is one such function for every \`at\`. As an argument, it would be a fixed number among others that are not, and
 * then Apple's compiler makes mistakes on the M3 and later (https://bugs.webkit.org/show_bug.cgi?id=329094).
 */
const tile = (at: string) => /* wgsl */ `
fn tile_${at}(codes: u32, next: u32, scales: u32, next_scale: u32, groups: u32) {
  R0 = vec4<f32>(); R1 = vec4<f32>(); R2 = vec4<f32>(); R3 = vec4<f32>();
  for (var g = 0u; g < groups; g++) {
    var a0 = vec4<f32>(); var a1 = vec4<f32>(); var a2 = vec4<f32>(); var a3 = vec4<f32>(); var s = vec4<f32>();
    for (var q = 0u; q < 8u; q++) {
      let c = codes + g * 2u + q / 4u; let e = q % 4u;
      let c0 = C[c][e]; let c1 = C[c + next][e]; let c2 = C[c + 2u * next][e]; let c3 = C[c + 3u * next][e];
      let k = ${at}u + g * 64u + q * 8u;
      ${Array.from({ length: 8 }, (_, i) => `let x${i} = M[k + ${i}u];`).join(' ')}
      s += x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
${[0, 1, 2, 3].map((o) => `      { let l = unpack4x8unorm(c${o} & 0x0f0f0f0fu); let h = unpack4x8unorm((c${o} >> 4u) & 0x0f0f0f0fu);
        a${o} += x0 * l.x + x1 * h.x + x2 * l.y + x3 * h.y + x4 * l.z + x5 * h.z + x6 * l.w + x7 * h.w; }`).join('\n')}
    }
    s *= 8.0;
    let z = scales + g;
    R0 += (a0 * 255.0 - s) * F[z];
    R1 += (a1 * 255.0 - s) * F[z + next_scale];
    R2 += (a2 * 255.0 - s) * F[z + 2u * next_scale];
    R3 += (a3 * 255.0 - s) * F[z + 3u * next_scale];
  }
}
`;

/** The same for a matrix with 32-bit weights. */
const denseTile = (at: string) => /* wgsl */ `
fn dense_tile_${at}(weights: u32, next: u32, quads: u32) {
  R0 = vec4<f32>(); R1 = vec4<f32>(); R2 = vec4<f32>(); R3 = vec4<f32>();
  for (var q = 0u; q < quads; q++) {
    let k = ${at}u + q * 4u;
    let x0 = M[k]; let x1 = M[k + 1u]; let x2 = M[k + 2u]; let x3 = M[k + 3u];
    let w = weights + q;
    let w0 = F4[w]; let w1 = F4[w + next]; let w2 = F4[w + 2u * next]; let w3 = F4[w + 3u * next];
    R0 += x0 * w0.x + x1 * w0.y + x2 * w0.z + x3 * w0.w;
    R1 += x0 * w1.x + x1 * w1.y + x2 * w1.z + x3 * w1.w;
    R2 += x0 * w2.x + x1 * w2.y + x2 * w2.z + x3 * w2.w;
    R3 += x0 * w3.x + x1 * w3.y + x2 * w3.z + x3 * w3.w;
  }
}
`;

/** A number of channels: fixed, or an input, so that layers of different sizes share a program. */
export type Size = number | string;
const size = (value: Size) => (typeof value === 'number' ? `${value}u` : value);

/** Puts a program together. \`b\` is the number of the block, \`lid\` that of the invocation. */
export function program(inputs: Inputs, body: string, more = ''): Program {
  const used = (name: string) => [...new Set([...body.matchAll(new RegExp(`\\b${name}_(\\d+)\\(`, 'g'))].map(([, at]) => at!))];
  const code = /* wgsl */ `${PRELUDE}${used('tile').map(tile).join('')}${used('dense_tile').map(denseTile).join('')}${more}
@compute @workgroup_size(${TEAM})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let b = wid.x;
${body}
}
`;
  return { code, names: inputs.names };
}

/** Every invocation takes every 64th channel. */
export const channels = (count: Size, body: string) => `  for (var c = lid; c < ${size(count)}; c += ${TEAM}u) { ${body} }\n`;
export const barrier = '  workgroupBarrier();\n';
export const load = (from: string, width: Size) => channels(width, `M[c] = A[${from} + b * ${size(width)} + c];`) + barrier;
export const store = (to: string, width: Size) => channels(width, `A[${to} + b * ${size(width)} + c] = M[c];`);

/** A matrix of the model in the memory of the GPU: its name in the inputs, and how many channels go in. */
export interface Matrix {
  name: string;
  inputs: Size;
  /** Its weights have 32 bits instead of 4. Then it has no bias. */
  dense?: boolean;
}

const FOUR = [0, 1, 2, 3];

/** R0 … R3 = outputs j … j + 3 of the matrix, without its bias. \`first\` is the first input, a multiple of 64. */
function times({ u }: Inputs, { name, inputs, dense }: Matrix, j: string, part?: { first: string; count: string; at: number }): string {
  const row = (per: number) => (typeof inputs === 'number' ? `${inputs / per}u` : `(${inputs} / ${per}u)`);
  const from = (per: number) => (part ? ` + ${part.first} / ${per}u` : '');
  if (dense) return `dense_tile_${part?.at ?? 0}(${u(name)} + (${j}) * ${row(4)}${from(4)}, ${row(4)}, ${part ? `${part.count} / 4u` : row(4)});`;
  return (
    `tile_${part?.at ?? 0}(${u(`${name}.codes`)} + (${j}) * ${row(32)}${from(32)}, ${row(32)}, ` +
    `${u(`${name}.scales`)} + (${j}) * ${row(64)}${from(64)}, ${row(64)}, ${part ? `${part.count} / 64u` : row(64)});`
  );
}

/**
 * Computes the outputs of a matrix, and runs \`each\` for every one of them. With \`sets\`, outputs belong together, such
 * as values and their gates: \`count\` of each, one after the other. \`factor\` is what the inputs should have been
 * multiplied by.
 */
export function outputs(
  inputs: Inputs,
  matrix: Matrix,
  count: Size,
  each: (output: string, ...values: string[]) => string,
  { sets = 1, factor = '' } = {},
): string {
  const bias = inputs.u(`${matrix.name}.bias`);
  const compute = Array.from({ length: sets }, (_, set) => {
    const j = set ? `o + ${set}u * ${size(count)}` : 'o';
    return `${times(inputs, matrix, j)} ${FOUR.map((i) => `let v${set}${i} = R${i}${factor && ` * ${factor}`} + F[${bias} + ${j} + ${i}u];`).join(' ')}`;
  });
  return `  for (var o = lid * 4u; o < ${size(count)}; o += ${TEAM * 4}u) {
    ${compute.join('\n    ')}
    ${FOUR.map((i) => each(`(o + ${i}u)`, ...compute.map((_, set) => `v${set}${i}`))).join('\n    ')} }\n`;
}

/**
 * Adds to the channels of the block what a matrix makes of its inputs, which are hidden channels. Those are computed in
 * portions, by \`produce\`: it has to set M[HIDDEN + i] for i = 0 … n - 1 to channel \`first\` + i.
 */
export function residual(inputs: Inputs, matrix: Matrix, width: Size, produce: string): string {
  const hidden = size(matrix.inputs);
  const bias = (o: string) => (matrix.dense ? '' : ` + F[${inputs.u(`${matrix.name}.bias`)} + ${o}]`);
  // Up to 256 channels, four per invocation are enough. Each has its own variables, because GPUs are slow with arrays.
  const each = (body: (sums: string[]) => string) =>
    [0, 1].map((round) => `      { let o = (lid + ${round * TEAM}u) * 4u; if (o < ${size(width)}) { ${body(FOUR.map((i) => `s${round}${i}`))} } }`).join('\n');
  return `  {
    ${[0, 1].flatMap((round) => FOUR.map((i) => `var s${round}${i} = vec4<f32>();`)).join(' ')}
    for (var first = 0u; first < ${hidden}; first += ${PORTION}u) {
      let n = min(${PORTION}u, ${hidden} - first);
${produce}
      workgroupBarrier();
${each((sums) => `${times(inputs, matrix, 'o', { first: 'first', count: 'n', at: HIDDEN })} ${sums.map((s, i) => `${s} += R${i};`).join(' ')}`)}
      workgroupBarrier();
    }
${each((sums) => sums.map((s, i) => `M[o + ${i}u] += ${s}${bias(`o + ${i}u`)};`).join(' '))}
    workgroupBarrier();
  }
`;
}

/** A feed-forward layer, added to the channels of the block. */
export function feedForward(inputs: Inputs, name: string, width: Size, hidden: Size, activation: string): string {
  const matrix = { name: `${name}.in`, inputs: width };
  const bias = inputs.u(`${matrix.name}.bias`);
  return residual(inputs, { name: `${name}.out`, inputs: hidden }, width, `      if (lid * 4u < n) { let j = first + lid * 4u; let m = ${HIDDEN}u + lid * 4u; ${times(inputs, matrix, 'j')}
        ${FOUR.map((i) => `M[m + ${i}u] = ${activation}(R${i} + F[${bias} + j + ${i}u]);`).join(' ')} }`);
}

/** The sum of the squares of something over all channels, for every frame: afterwards, all invocations know \`total\`. */
export const squares = (width: Size, term: string) => `  var part = vec4<f32>();
${channels(width, `let v = ${term}; part += v * v;`)}  M[${HIDDEN}u + lid] = part;
${barrier}  var total = vec4<f32>();
  for (var i = 0u; i < ${TEAM}u; i++) { total += M[${HIDDEN}u + i]; }
${barrier}`;

/** 1 for the frames of the block that exist, 0 for those that only fill it up. */
export const frames = (count: string) =>
  `select(vec4<f32>(), vec4<f32>(1.0), vec4<u32>(b * 4u, b * 4u + 1u, b * 4u + 2u, b * 4u + 3u) < vec4<u32>(${count}))`;

/**
 * A convolution over time or frequency in every channel by itself, for the four frames of a block at once: weights
 * \`center\` + (other frame - this frame). They are stored with zeros around them, so that the ones for a block of other
 * frames start at a multiple of four (\`spread\`).
 */
export interface Taps {
  /** Blocks before and after the own one that it needs. */
  before: number;
  after: number;
  /** Weights per channel with the zeros, a multiple of four. */
  stride: number;
  /** Zeros before the first weight. */
  margin: number;
}

export function taps(length: number, center: number): Taps {
  const before = Math.floor((center + 3) / 4);
  const after = Math.floor((length - 1 - center + 3) / 4);
  const margin = 4 * before + 3 - center;
  return { before, after, margin, stride: 4 * (before + after + 2) };
}

/** Weights per channel (\`length\` each) in the order that \`convolve\` expects. */
export function spread(weights: Float32Array, length: number, { margin, stride }: Taps): Float32Array<ArrayBuffer> {
  const count = weights.length / length;
  const result = new Float32Array(count * stride);
  for (let c = 0; c < count; c++) result.set(weights.subarray(c * length, (c + 1) * length), c * stride + margin);
  return result;
}

/** What one block of other frames adds: \`x\` are its values, \`p\` and \`q\` the weights from here on. */
export const convolve = (x: string, p: string, q: string) =>
  `vec4<f32>(dot(${x}, vec4<f32>(${p}.w, ${q}.xyz)), dot(${x}, vec4<f32>(${p}.zw, ${q}.xy)), dot(${x}, vec4<f32>(${p}.yzw, ${q}.x)), dot(${x}, ${p}))`;
