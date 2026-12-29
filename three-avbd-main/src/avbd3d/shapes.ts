import { Rigid } from './ref/body.ts';
import type { Solver } from './ref/solver.ts';
import { MAX_HULL_VERTICES, type HullShape } from './hull.ts';

export { convexHull, hullFromTriangles, MAX_HULL_VERTICES, type HullShape } from './hull.ts';

const spheres = new WeakSet<Rigid>();

export const isSphere = (body: Rigid): boolean => spheres.has(body);

const sails = new WeakSet<Rigid>();

export function sail(body: Rigid): Rigid {
  sails.add(body);
  return body;
}

export const isSail = (body: Rigid): boolean => sails.has(body);

export function sphere(solver: Solver, r: number, density: number, friction: number, position: ArrayLike<number>, velocity: ArrayLike<number> = [0, 0, 0]): Rigid {
  const body = new Rigid(solver, [2 * r, 2 * r, 2 * r], density, friction, position, velocity);
  body.mass = density > 0 ? (4 / 3) * Math.PI * r * r * r * density : 0;
  const I = 0.4 * body.mass * r * r;
  body.moment.set([I, I, I]);
  body.radius = r;
  spheres.add(body);
  return body;
}

const hulls = new WeakMap<Rigid, HullShape>();

export const hullOf = (body: Rigid): HullShape | undefined => hulls.get(body);

export function hull(
  solver: Solver,
  shape: HullShape,
  density: number,
  friction: number,
  position: ArrayLike<number>,
  rotation: ArrayLike<number> = [0, 0, 0, 1],
  velocity: ArrayLike<number> = [0, 0, 0],
): Rigid {
  if (shape.vertices.length / 3 > MAX_HULL_VERTICES || shape.faces.length > 255 || shape.edges.length > 255) {
    throw new Error(`hull: ${shape.vertices.length / 3} vertices, ${shape.faces.length} faces, ${shape.edges.length} edges (at most ${MAX_HULL_VERTICES} vertices, 255 faces and edges)`);
  }
  const body = new Rigid(solver, shape.size, density, friction, position, velocity);
  body.positionAng.set([rotation[0], rotation[1], rotation[2], rotation[3]]);
  body.mass = density > 0 ? shape.volume * density : 0;
  body.moment.set(shape.moments.map((m) => m * Math.max(density, 0)));
  body.radius = shape.radius;
  hulls.set(body, shape);
  return body;
}
