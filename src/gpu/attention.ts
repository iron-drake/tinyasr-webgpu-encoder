// Attention: how much every frame looks at every other one. Both encoders do it in the same way.

import type { Job, Layout } from './plan.ts';
import { blocks } from './plan.ts';
import { HIDDEN, Inputs, TEAM, barrier, program } from './wgsl.ts';

export interface Attention {
  heads: number;
  /** Channels of a query and of a key, and those of a query that are for the position. */
  query: number;
  position: number;
  /** What is added for the distance between two frames: where it is, for distance zero, and the entries per head. */
  table: { at: number; middle: number; length: number };
  /** The products of queries and keys are multiplied by this. */
  scale: number;
  queries: (layout: Layout) => number;
  attention: (layout: Layout) => number;
  frames: (layout: Layout) => number;
}

/**
 * One workgroup for four frames that look, and one head. It writes, for each of them, one vec4 for every four frames that
 * are looked at. The numbers of a row add up to one.
 */
export function attention(name: string, { heads, query: channels, position, table, scale, queries, attention, frames }: Attention): Job {
  if (position !== 4) throw new Error('attention with this number of channels for the position is not supported.');
  const inputs = new Inputs();
  const { u, f } = inputs;
  const query = u('query');
  const four = [0, 1, 2, 3];
  const n = u('blocks');
  const each = (body: string) => `  for (var k = lid; k < ${n}; k += ${TEAM}u) {
    let real = vec4<u32>(k * 4u, k * 4u + 1u, k * 4u + 2u, k * 4u + 3u) < vec4<u32>(${u('frames')});
    ${body} }\n`;
  const lanes = ['x', 'y', 'z', 'w'];
  const perRow = (value: (r: number) => string) => `vec4<f32>(${four.map(value).join(', ')})`;
  const all = (value: (r: number) => string) => four.map(value).join(' ');
  const code = `  let head = wid.y;
  let keys = ${u('heads')} * ${query}; let width = 2u * keys + ${u('heads')} * 4u;
  let own = ${u('queries')} + b * width + head * ${query};
  let place = ${u('queries')} + b * width + 2u * keys + head * 4u;
  let turned = transpose(mat4x4<f32>(A[place], A[place + 1u], A[place + 2u], A[place + 3u]));
  let distances = ${u('table')} + head * ${u('table.length')} + ${u('table.middle')} - 4u * b;
  let to = ${u('attention')} + (head * ${n} + b) * 4u * ${n};
  var best = vec4<f32>(-1e30);
${each(`${all((r) => `var s${r} = vec4<f32>();`)}
    let key = ${u('queries')} + k * width + keys + head * ${query};
    for (var c = 0u; c < ${query}; c++) { let q = A[own + c]; let v = A[key + c]; ${all((r) => `s${r} += q.${lanes[r]} * v;`)} }
    let d = distances + 4u * k;
    ${Array.from({ length: 7 }, (_, i) => `let e${i} = F4[d + ${i}u - 3u];`).join(' ')}
    ${all((r) => `s${r} = s${r} * ${f('scale')} + vec4<f32>(${four.map((l) => `dot(turned[${r}], e${3 + l - r})`).join(', ')});`)}
    ${all((r) => `A[to + ${r}u * ${n} + k] = s${r}; let m${r} = select(vec4<f32>(-1e30), s${r}, real);`)}
    best = max(best, ${perRow((r) => `max(max(m${r}.x, m${r}.y), max(m${r}.z, m${r}.w))`)});`)}  M[lid] = best;
${barrier}  for (var i = 0u; i < ${TEAM}u; i++) { best = max(best, M[i]); }
  var part = vec4<f32>();
${each(`${all((r) => `let e${r} = select(vec4<f32>(), exp(A[to + ${r}u * ${n} + k] - best[${r}]), real); A[to + ${r}u * ${n} + k] = e${r};`)}
    part += ${perRow((r) => `dot(e${r}, vec4<f32>(1.0))`)};`)}  M[${TEAM}u + lid] = part;
${barrier}  var total = vec4<f32>();
  for (var i = 0u; i < ${TEAM}u; i++) { total += M[${TEAM}u + i]; }
${each(all((r) => `A[to + ${r}u * ${n} + k] /= total[${r}];`)).replace(/let real = [^;]*;/, '')}`;
  return {
    name,
    program: program(inputs, code),
    values: {
      heads,
      query: channels,
      table: table.at,
      'table.middle': table.middle,
      'table.length': table.length,
      scale: new Uint32Array(Float32Array.of(scale).buffer)[0]!,
      queries,
      attention,
      frames,
      blocks: (layout) => blocks(frames(layout)),
    },
    groups: (layout) => [blocks(frames(layout)), heads],
  };
}

/**
 * For \`residual\`: what the frames of the block get to see, by the numbers that \`attention\` wrote. \`gate\` is multiplied
 * with it (CHANNEL stands for the number of the channel). With \`mean\`, the average of all frames up to each one is
 * added, multiplied by weights per channel.
 */
export function attended(
  { u }: Inputs,
  { channels, perHead, gate, mean, activation = '' }: { channels: string; perHead: string; gate?: string; mean?: string; activation?: string },
): string {
  const four = [0, 1, 2, 3];
  const n = u('blocks');
  const result = (i: number) => {
    const channel = `(c + ${i}u)`;
    const value = mean ? `(y${i} + (t${i} + ${upTo(`x${i}`)}) * share * F[${mean} + ${channel}])` : `y${i}`;
    return `${activation}(${value}${gate ? ` * ${gate.replaceAll('CHANNEL', channel)}` : ''})`;
  };
  return `      if (lid * 4u < n) { let c = first + lid * 4u; let m = ${HIDDEN}u + lid * 4u;
        if (c >= ${channels}) { ${four.map((i) => `M[m + ${i}u] = vec4<f32>();`).join(' ')} } else {
          let w = ${u('attention')} + (c / ${perHead} * ${n} + b) * 4u * ${n};
          ${four.map((i) => `var y${i} = vec4<f32>();${mean ? ` var t${i} = 0.0; var x${i} = vec4<f32>();` : ''}`).join(' ')}
          for (var k = 0u; k < ${n}; k++) {
            ${four.map((r) => `let w${r} = A[w + ${r}u * ${n} + k];`).join(' ')}
            let start = ${u('values')} + k * ${channels} + c;
            ${four.map((i) => `let v${i} = A[start + ${i}u]; y${i} += vec4<f32>(${four.map((r) => `dot(w${r}, v${i})`).join(', ')});`).join('\n            ')}
            ${mean ? `if (k < b) { ${four.map((i) => `t${i} += dot(v${i}, vec4<f32>(1.0));`).join(' ')} } else if (k == b) { ${four.map((i) => `x${i} = v${i};`).join(' ')} }` : ''}
          }
          ${mean ? 'let share = 1.0 / vec4<f32>(vec4<u32>(b * 4u + 1u, b * 4u + 2u, b * 4u + 3u, b * 4u + 4u));' : ''}
          ${four.map((i) => `M[m + ${i}u] = ${result(i)};`).join(' ')}
        } }`;
}

/** The sums of the first one, two, three and four numbers. */
export const upTo = (x: string) => `vec4<f32>(${x}.x, ${x}.x + ${x}.y, ${x}.x + ${x}.y + ${x}.z, ${x}.x + ${x}.y + ${x}.z + ${x}.w)`;
