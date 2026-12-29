// The lists of terms for the measurements.

import { normal, type Unit } from './score.ts';
import type { Clip } from './sets.ts';

/** own: those of the recording. nobody: 40 of another call, none of which is said. 200: the own ones among others. */
export type Kind = 'own' | 'nobody' | '200';

export function listsFor(kind: Kind, clips: readonly Clip[], unit: Unit): (clip: Clip) => readonly string[] {
  if (kind === 'own') return ({ list }) => list;
  const groups = [...new Set(clips.map(({ group }) => group))];
  const all = (each: string) => clips.filter(({ group }) => group === each);
  const own = new Map(groups.map((group) => [group, [...new Set(all(group).flatMap(({ list }) => list))]]));
  const said = new Map(groups.map((group) => [group, normal(all(group).map((clip) => clip.said).join(' '), unit)]));
  const unsaid = (terms: readonly string[], group: string) => terms.filter((term) => !said.get(group)!.includes(normal(term, unit)));
  if (kind === 'nobody') {
    const lists = new Map(groups.map((group, i) => {
      const others = groups.map((_, k) => unsaid(own.get(groups[(i + k + 1) % groups.length]!)!, group));
      return [group, (others.find((terms) => terms.length >= 20) ?? []).slice(0, 40)];
    }));
    return ({ group }) => lists.get(group)!;
  }
  const mix = mixer(11);
  const lists = new Map(groups.map((group) => {
    const others = mix([...new Set(unsaid(groups.filter((each) => each !== group).flatMap((each) => own.get(each)!), group))]);
    return [group, mix([...new Set([...own.get(group)!, ...others.slice(0, Math.max(0, 200 - own.get(group)!.length))])])];
  }));
  return ({ group }) => lists.get(group)!;
}

/** Puts things in random order, but always in the same one. */
function mixer(seed: number): <Thing>(things: Thing[]) => Thing[] {
  const random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
  return (things) => {
    for (let i = things.length - 1; i > 0; i--) {
      const k = Math.floor(random() * (i + 1));
      [things[i], things[k]] = [things[k]!, things[i]!];
    }
    return things;
  };
}
