import { length, mat3, quat, vec3, type M3, type V3 } from './math.ts';
import type { Solver } from './solver.ts';

export const PENALTY_MIN = 1.0;
export const PENALTY_MAX = 10000000000.0;
export const COLLISION_MARGIN = 0.01;
export const STICK_THRESH = 0.00001;

export class Rigid {
  readonly solver: Solver;
  readonly forces: Force[] = [];
  readonly positionLin: V3;
  readonly positionAng = quat();
  readonly initialLin = vec3();
  readonly initialAng = quat();
  readonly inertialLin = vec3();
  readonly inertialAng = quat();
  readonly velocityLin: V3;
  readonly velocityAng = vec3();
  readonly prevVelocityLin: V3;
  readonly size: V3;
  mass: number;
  readonly moment: V3;
  friction: number;
  radius: number;

  constructor(
    solver: Solver,
    size: ArrayLike<number>,
    density: number,
    friction: number,
    position: ArrayLike<number>,
    velocity: ArrayLike<number> = [0, 0, 0],
  ) {
    this.solver = solver;
    this.size = vec3(size[0], size[1], size[2]);
    this.friction = friction;
    this.positionLin = vec3(position[0], position[1], position[2]);
    this.velocityLin = vec3(velocity[0], velocity[1], velocity[2]);
    this.prevVelocityLin = vec3(velocity[0], velocity[1], velocity[2]);

    const [sx, sy, sz] = this.size;
    this.mass = sx * sy * sz * density;
    this.moment = vec3(((sy * sy + sz * sz) / 12) * this.mass, ((sx * sx + sz * sz) / 12) * this.mass, ((sx * sx + sy * sy) / 12) * this.mass);
    this.radius = length([sx * 0.5, sy * 0.5, sz * 0.5]);

    solver.bodies.push(this);
  }

  constrainedTo(other: Rigid): boolean {
    for (const f of this.forces) {
      if ((f.bodyA === this && f.bodyB === other) || (f.bodyA === other && f.bodyB === this)) return true;
    }
    return false;
  }
}

export interface BodySystem {
  lhsLin: M3;
  lhsAng: M3;
  lhsCross: M3;
  rhsLin: V3;
  rhsAng: V3;
}

export const bodySystem = (): BodySystem => ({ lhsLin: mat3(), lhsAng: mat3(), lhsCross: mat3(), rhsLin: vec3(), rhsAng: vec3() });

export abstract class Force {
  readonly solver: Solver;
  readonly bodyA: Rigid | null;
  readonly bodyB: Rigid;

  constructor(solver: Solver, bodyA: Rigid | null, bodyB: Rigid) {
    this.solver = solver;
    this.bodyA = bodyA;
    this.bodyB = bodyB;
    solver.forces.push(this);
    bodyA?.forces.push(this);
    bodyB.forces.push(this);
  }

  destroy(): void {
    const list = this.solver.forces;
    const i = list.indexOf(this);
    if (i >= 0) list.splice(i, 1);
    this.unlinkFromBodies();
  }

  unlinkFromBodies(): void {
    for (const body of [this.bodyA, this.bodyB]) {
      if (!body) continue;
      const i = body.forces.indexOf(this);
      if (i >= 0) body.forces.splice(i, 1);
    }
  }

  abstract initialize(): boolean;
  abstract updatePrimal(body: Rigid, alpha: number, sys: BodySystem): void;
  abstract updateDual(alpha: number): void;
}
