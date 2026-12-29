import type { Decor3D, Emitter3D, Scene3D } from './bench-scenes.ts';
import { sphere } from './shapes.ts';
import { Rigid } from './ref/body.ts';
import type { Solver } from './ref/solver.ts';
import { setVisual } from './visuals.ts';

export const PAINTING_ASPECT = 1.262;
const RADIUS = 0.12;
export const PAINTING_DT = 1 / 120;
const STEP_RADII = 0.8;
const PACKING = 0.92;
const SPILL = 0.07;
const POUR_SECONDS = 20;
const SETTLE_SECONDS = 6;
const SWEEP_SECONDS = 5;
const DROP_SPEED = 0.5;

export interface PaintingLayout {
  bodies: number;
  radius: number;
  width: number;
  height: number;
  boxHeight: number;
  depth: number;
  gravity: number;
  perRow: number;
  period: number;
  speed: number;
  sweepSteps: number;
  steps: number;
}

export function paintingLayout(bodies: number): PaintingLayout {
  const r = RADIUS;
  const area = ((bodies / (1 + SPILL)) * Math.PI * r * r) / PACKING;
  const height = Math.sqrt(area / PAINTING_ASPECT);
  const width = PAINTING_ASPECT * height;
  const boxHeight = height * 1.3;
  const maxSpeed = (STEP_RADII * r) / PAINTING_DT;
  const gravity = (maxSpeed * maxSpeed) / (2 * boxHeight);
  const speed = DROP_SPEED * maxSpeed;
  const spacing = 2.1 * r;
  const period = Math.ceil(spacing / (speed * PAINTING_DT));
  const pourSteps = Math.round(POUR_SECONDS / PAINTING_DT);
  const perRow = Math.min(Math.floor(width / spacing) - 2, Math.ceil((bodies * period) / pourSteps));
  const steps = Math.ceil((bodies / perRow) * period + SETTLE_SECONDS / PAINTING_DT);
  const sweepSteps = Math.round(SWEEP_SECONDS / PAINTING_DT);
  return { bodies, radius: r, width, height, boxHeight, depth: 2 * r * 1.15, gravity, perRow, period, speed, sweepSteps, steps };
}

const BAR = 0.7;
const FRAME_DEPTH = 0.5;
const FRAME_COLOR = 0xc8a24c;
const BACK_COLOR = 0x14161c;
const GLASS = 0.1;
const BACKING = 0.2;

export function buildPainting(solver: Solver, layout: PaintingLayout): void {
  solver.clear();
  const { width: w, height: h, depth: d } = layout;
  const body = (size: [number, number, number], at: [number, number, number]) => setVisual(new Rigid(solver, size, 0, 0.4, at), { shape: 'hidden' });
  new Rigid(solver, [Math.max(200, 4 * w), Math.max(200, 4 * w), 1], 0, 0.5, [0, 0, -0.5 - BAR]);
  for (const box of paintingFrame(layout)) body(box.size, box.center);
  body([w, GLASS, h], [0, -(d + GLASS) / 2, h / 2]);
}

export function paintingFrame(layout: PaintingLayout): Decor3D[] {
  const { width: w, height: h, depth: d } = layout;
  const depth = d + 2 * FRAME_DEPTH;
  const side = (x: number): Decor3D => ({ size: [BAR, depth, h + BAR], center: [x, 0, (h - BAR) / 2], color: FRAME_COLOR, metal: true });
  return [
    { size: [w + 2 * BAR, depth, BAR], center: [0, 0, -BAR / 2], color: FRAME_COLOR, metal: true },
    side(-(w + BAR) / 2),
    side((w + BAR) / 2),
    { size: [w, BACKING, h], center: [0, (d + BACKING) / 2, h / 2], color: BACK_COLOR },
  ];
}

export function paintingEmitter(layout: PaintingLayout): Emitter3D {
  const { radius: r, width: w, boxHeight: h, perRow, period, speed, sweepSteps, bodies } = layout;
  const spacing = 2.1 * r;
  const half = ((perRow - 1) * spacing) / 2;
  const reach = w / 2 - 1.5 * r - half;
  const z = h - 1.5 * r;
  return {
    bodies,
    spawn(step, solver) {
      if (step % period !== 0) return;
      const n = Math.min(perRow, bodies - (step / period) * perRow);
      if (n <= 0) return;
      const t = (step % sweepSteps) / sweepSteps;
      const x = -reach + 2 * reach * (t < 0.5 ? 2 * t : 2 - 2 * t);
      const first = (step / period) * perRow;
      for (let k = 0; k < n; k++) {
        const jitter = ((Math.imul(first + k + 1, 2654435761) >>> 0) / 2 ** 32 - 0.5) * 0.02 * r;
        sphere(solver, r, 1, 0.4, [x - half + k * spacing, jitter, z], [0, 0, -speed]);
      }
    },
  };
}

export function pictureCoords(layout: PaintingLayout, x: ArrayLike<number>, z: ArrayLike<number>): Float32Array {
  const { width: w } = layout;
  const n = x.length;
  const smooth = pileSurface(layout, x, z);
  const bins = smooth.length;
  const uv = new Float32Array(2 * n);
  for (let i = 0; i < n; i++) {
    const u = (x[i] + w / 2) / w;
    if (!inFrame(layout, x[i], z[i])) {
      uv[2 * i] = Math.min(1, Math.max(0, u));
      uv[2 * i + 1] = 0;
      continue;
    }
    const f = Math.min(bins - 1, Math.max(0, u * bins - 0.5));
    const b = Math.floor(f);
    const top = smooth[b] + (smooth[Math.min(bins - 1, b + 1)] - smooth[b]) * (f - b);
    uv[2 * i] = Math.min(1, Math.max(0, u));
    uv[2 * i + 1] = Math.min(1, Math.max(0, 1 - z[i] / top));
  }
  return uv;
}

const inFrame = (layout: PaintingLayout, x: number, z: number) => z > 0 && z < layout.height + layout.radius && Math.abs(x) < layout.width / 2;

function pileSurface(layout: PaintingLayout, x: ArrayLike<number>, z: ArrayLike<number>): number[] {
  const { width: w, radius: r } = layout;
  const n = x.length;
  const bins = Math.max(4, Math.round(w / (8 * r)));
  const binOf = (xi: number) => Math.min(bins - 1, Math.max(0, Math.floor(((xi + w / 2) / w) * bins)));
  const heights: number[][] = Array.from({ length: bins }, () => []);
  for (let i = 0; i < n; i++) if (inFrame(layout, x[i], z[i])) heights[binOf(x[i])].push(z[i]);
  const surface = heights.map((hs) => {
    if (!hs.length) return 0;
    hs.sort((a, b) => a - b);
    return hs[Math.floor(0.98 * (hs.length - 1))] + r;
  });
  const smooth = surface.map((_, b) => {
    let sum = 0;
    let count = 0;
    for (let k = Math.max(0, b - 2); k <= Math.min(bins - 1, b + 2); k++) {
      if (surface[k] > 0) {
        sum += surface[k];
        count++;
      }
    }
    return count ? sum / count : layout.height;
  });
  return smooth;
}

export const starryNight: Scene3D = {
  name: 'Starry Night (20k)',
  build: (solver, o) => buildPainting(solver, paintingLayout(o?.bodies ?? 20_000)),
  options: { bodies: 20_000 },
  gpuOnly: true,
  params: (o) => ({ dt: PAINTING_DT, gravity: -paintingLayout(o.bodies).gravity, iterations: 4 }),
  camera: (o) => {
    const { boxHeight, width } = paintingLayout(o.bodies);
    const [w, h] = [width + 2 * BAR + 4, boxHeight + BAR];
    return { distance: (0.54 * h) / Math.tan((22.5 * Math.PI) / 180), fit: [w, h], target: [0, 0, (boxHeight - BAR) / 2], azimuth: -90, elevation: 0.04 };
  },
  emitter: (o) => paintingEmitter(paintingLayout(o.bodies)),
  capacity: (o) => ({ pairs: 16 * o.bodies, manifolds: 8 * o.bodies, contacts: 8 * o.bodies, colors: 10 }),
  picture: {
    url: '/paintings/starry-night.jpg',
    bodies: 'emitted',
    steps: (o) => paintingLayout(o.bodies).steps,
    coords: (o, p) => {
      const n = p.length / 3;
      const [x, z] = [new Float32Array(n), new Float32Array(n)];
      for (let i = 0; i < n; i++) [x[i], z[i]] = [p[3 * i], p[3 * i + 2]];
      return pictureCoords(paintingLayout(o.bodies), x, z);
    },
    frame: (o) => paintingFrame(paintingLayout(o.bodies)),
  },
};
