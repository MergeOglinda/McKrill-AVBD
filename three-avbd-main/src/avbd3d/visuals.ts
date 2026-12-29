import type { Rigid } from './ref/body.ts';
import type { Joint } from './ref/forces.ts';
import type { Solver } from './ref/solver.ts';

export interface Visual {
  shape?: 'capsule' | 'ringFlat' | 'ringX' | 'ringY' | 'hidden';
  color?: number;
  metal?: boolean;
}

export const RING = { flat: 0.84, link: 0.66, wire: 0.1 };

export const EYE = {
  path: [
    [-0.8, 0],
    [0.6, 0.35],
    [2.0, 1.25],
    [3.6, 1.45],
    [4.8, 0.9],
    [5.2, 0],
    [4.8, -0.9],
    [3.6, -1.45],
    [2.0, -1.25],
    [0.6, -0.35],
    [-0.8, 0],
  ] as [number, number][],
  tube: 0.8,
  ring: 1.44,
  reach: 5.2 - 0.8 - (0.1 * 1.44) / 0.66,
};

const visuals = new WeakMap<Rigid, Visual>();

export function setVisual(body: Rigid, visual: Visual): Rigid {
  visuals.set(body, { ...visuals.get(body), ...visual });
  return body;
}

export const visualOf = (body: Rigid): Visual | undefined => visuals.get(body);

const cloths = new WeakMap<Solver, Rigid[][][]>();

export function addCloth(solver: Solver, grid: Rigid[][]): void {
  const live = (cloths.get(solver) ?? []).filter((g) => solver.bodies.includes(g[0][0]));
  cloths.set(solver, [...live, grid]);
  for (const row of grid) for (const b of row) setVisual(b, { shape: 'hidden' });
}

export const clothsOf = (solver: Solver): Rigid[][][] => (cloths.get(solver) ?? []).filter((g) => solver.bodies.includes(g[0][0]));

export interface RopeStyle {
  start?: 'tied' | 'eye';
  end?: 'tied' | 'free';
  closed?: boolean;
}

export interface Rope extends RopeStyle {
  links: Rigid[];
  color: number;
}

const ropes = new WeakMap<Solver, Rope[]>();

export function addRope(solver: Solver, links: Rigid[], color: number, style: RopeStyle = {}): void {
  const live = (ropes.get(solver) ?? []).filter((r) => solver.bodies.includes(r.links[0]));
  ropes.set(solver, [...live, { ...style, links, color }]);
  for (const b of links) setVisual(b, { shape: 'hidden' });
}

export const ropesOf = (solver: Solver): Rope[] => (ropes.get(solver) ?? []).filter((r) => solver.bodies.includes(r.links[0]));

export interface Label {
  bodies: Rigid[];
  text: string;
}

const labels = new WeakMap<Solver, Label[]>();

export function addLabel(solver: Solver, bodies: Rigid[], text: string): void {
  const live = (labels.get(solver) ?? []).filter((l) => solver.bodies.includes(l.bodies[0]));
  labels.set(solver, [...live, { bodies, text }]);
}

export const labelsOf = (solver: Solver): Label[] => (labels.get(solver) ?? []).filter((l) => l.bodies.every((b) => solver.bodies.includes(b)));

const cuts = new WeakMap<Solver, Joint[]>();

export function addCut(solver: Solver, joints: Joint[]): void {
  const live = (cuts.get(solver) ?? []).filter((j) => solver.forces.includes(j));
  cuts.set(solver, [...live, ...joints]);
}

export const cutsOf = (solver: Solver): Joint[] => (cuts.get(solver) ?? []).filter((j) => solver.forces.includes(j));

export function hsl(h: number, s: number, l: number): number {
  const a = s * Math.min(l, 1 - l);
  const f = (n: number) => {
    const k = (n + h * 12) % 12;
    return Math.round(255 * (l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1))));
  };
  return (f(0) << 16) | (f(8) << 8) | f(4);
}
