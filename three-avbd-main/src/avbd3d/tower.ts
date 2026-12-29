import { brick, type CameraView, type Scene3D } from './bench-scenes.ts';
import { Rigid } from './ref/body.ts';
import type { Solver } from './ref/solver.ts';

const ASPECT = 0.671;
const BRICK_PITCH = 1.02;
const FRAME = 0.06;
const RINGS = 2;
const STEPS = 960;

export interface TowerLayout {
  radius: number;
  courses: number;
  bricks: number;
  steps: number;
}

export function towerLayout(bricks: number): TowerLayout {
  const perCourse = (r: number) => {
    let n = 0;
    for (let j = 0; j < RINGS; j++) n += Math.floor((2 * Math.PI * (r + 0.25 + 0.52 * j - 0.25)) / BRICK_PITCH);
    return n;
  };
  let radius = 4;
  while (perCourse(radius) * Math.round((2.5 * 2 * radius) / 0.5) < bricks) radius += 0.25;
  const courses = Math.max(4, Math.round(bricks / perCourse(radius)));
  return { radius, courses, bricks: courses * perCourse(radius), steps: STEPS };
}

export function buildTower(solver: Solver, layout: TowerLayout): void {
  solver.clear();
  const { radius, courses } = layout;
  const extent = Math.max(300, 12 * radius);
  new Rigid(solver, [extent, extent, 40], 0, 0.5, [0, 0, -19.5]);
  for (let c = 0; c < courses; c++) {
    for (let j = 0; j < RINGS; j++) {
      const r = radius + 0.25 + 0.52 * j;
      const n = Math.floor((2 * Math.PI * (r - 0.25)) / BRICK_PITCH);
      for (let i = 0; i < n; i++) {
        const a = ((i + (c % 2) * 0.5) / n) * 2 * Math.PI;
        brick(solver, r * Math.cos(a), r * Math.sin(a), 0.75 + 0.5 * c, a + Math.PI / 2);
      }
    }
  }
}

export function rubbleCoords(p: Float32Array): Float32Array {
  const n = p.length / 3;
  const { cx, cy, h } = rubblePicture(p);
  const w = ASPECT * h;
  const uv = new Float32Array(2 * n);
  for (let i = 0; i < n; i++) {
    uv[2 * i] = (p[3 * i] - (cx - w / 2)) / w;
    uv[2 * i + 1] = (cy + h / 2 - p[3 * i + 1]) / h;
  }
  return uv;
}

export function rubblePicture(p: Float32Array): { cx: number; cy: number; h: number } {
  const n = p.length / 3;
  const xs = Array.from({ length: n }, (_, i) => p[3 * i]).sort((a, b) => a - b);
  const ys = Array.from({ length: n }, (_, i) => p[3 * i + 1]).sort((a, b) => a - b);
  const [cx, cy] = [xs[n >> 1], ys[n >> 1]];
  const cells = new Set<number>();
  const key = (x: number, y: number) => (Math.floor(x) + 4096) * 8192 + (Math.floor(y) + 4096);
  for (let i = 0; i < n; i++) cells.add(key(p[3 * i], p[3 * i + 1]));
  const coverage = (h: number) => {
    const w = ASPECT * h + 2 * FRAME * h;
    h += 2 * FRAME * h;
    let covered = 0;
    let total = 0;
    for (let x = cx - w / 2; x < cx + w / 2; x += 1) {
      for (let y = cy - h / 2; y < cy + h / 2; y += 1) {
        total++;
        if (cells.has(key(x, y))) covered++;
      }
    }
    return covered / Math.max(total, 1);
  };
  let h = 8;
  while (h < 1000 && coverage(h + 1) >= 0.95) h += 1;
  return { cx, cy, h };
}

const FRAME_COLOR = 0xb8923c;
const STRAY_COLOR = 0xe4d9c4;

export function rubbleSurround(u: number, v: number): number {
  const out = Math.max(ASPECT * Math.max(-u, u - 1), -v, v - 1);
  return out < FRAME ? FRAME_COLOR : STRAY_COLOR;
}

export function towerView(bricks: number): CameraView {
  const height = 0.5 * towerLayout(bricks).courses;
  return { distance: 1.5 * height, target: [0, 0, 0.4 * height], azimuth: -35, elevation: 0.3, fit: [0.9 * height, 1.1 * height] };
}

export function towerTopView(bricks: number): CameraView {
  const height = 0.5 * towerLayout(bricks).courses;
  return { distance: height, target: [0, 0, 0], azimuth: -90, elevation: 1.5, fit: [0.8 * height, 1.05 * height] };
}

export const monaLisaTower: Scene3D = {
  name: 'Mona Lisa Tower (50k)',
  build: (solver, o) => buildTower(solver, towerLayout(o?.bricks ?? 50_000)),
  options: { bricks: 50_000 },
  gpuOnly: true,
  params: { iterations: 4 },
  camera: (o) => towerView(o.bricks),
  capacity: (o) => ({ pairs: 8 * o.bricks, manifolds: 6 * o.bricks, contacts: 24 * o.bricks, colors: 16 }),
  picture: {
    url: '/paintings/mona-lisa.jpg',
    bodies: 'dynamic',
    steps: (o) => towerLayout(o.bricks).steps,
    coords: (_, p) => rubbleCoords(p),
    surround: (_, u, v) => rubbleSurround(u, v),
    frame: () => [],
  },
};
