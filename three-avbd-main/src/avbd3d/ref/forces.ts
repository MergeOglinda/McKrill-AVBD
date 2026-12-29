import { Force, PENALTY_MAX, PENALTY_MIN, type BodySystem, type Rigid } from './body.ts';
import {
  abs3,
  addm,
  addScaled3,
  clamp,
  conjugate,
  cross,
  diagonal,
  diagonalize,
  div3,
  length,
  lengthSq,
  mat3,
  min,
  mul,
  mulv,
  neg3,
  outer,
  qangle,
  qmul,
  qnormalize,
  qsub,
  quat,
  rotate,
  scale3,
  scalem,
  set3,
  skew,
  sub3,
  transform,
  transpose,
  vec3,
  type M3,
  type Quat,
  type V3,
} from './math.ts';
import type { Solver } from './solver.ts';

const IDENTITY = quat();
const qRest = quat();

const K = mat3();
const jLin = mat3();
const jAng = mat3();
const jLinT = mat3();
const jAngT = mat3();
const jAngTk = mat3();
const tmp = mat3();
const H = mat3();
const gs = mat3();
const C = vec3();
const F = vec3();
const r = vec3();
const pA = vec3();
const pB = vec3();

function geometricStiffnessBallSocket(out: M3, k: number, v: V3): M3 {
  diagonal(out, -v[k], -v[k], -v[k]);
  out[k] += v[0];
  out[3 + k] += v[1];
  out[6 + k] += v[2];
  return out;
}

const componentMin = (out: V3, a: V3, b: number): V3 => set3(out, min(a[0], b), min(a[1], b), min(a[2], b));

export class Joint extends Force {
  readonly rA: V3;
  readonly rB: V3;
  readonly C0Lin = vec3();
  readonly C0Ang = vec3();
  readonly penaltyLin = vec3();
  readonly penaltyAng = vec3();
  readonly lambdaLin = vec3();
  readonly lambdaAng = vec3();
  stiffnessLin: number;
  stiffnessAng: number;
  fracture: number;
  torqueArm: number;
  broken = false;
  fractureLinear = false;
  rest: Quat | null = null;
  yield = Infinity;
  restStart: Quat | null = null;
  breakBend = Infinity;

  constructor(
    solver: Solver,
    bodyA: Rigid | null,
    bodyB: Rigid,
    rA: ArrayLike<number>,
    rB: ArrayLike<number>,
    stiffnessLin = Infinity,
    stiffnessAng = 0,
    fracture = Infinity,
  ) {
    super(solver, bodyA, bodyB);
    this.rA = vec3(rA[0], rA[1], rA[2]);
    this.rB = vec3(rB[0], rB[1], rB[2]);
    this.stiffnessLin = stiffnessLin;
    this.stiffnessAng = stiffnessAng;
    this.fracture = fracture;
    const s = bodyA ? bodyA.size : [0, 0, 0];
    this.torqueArm = lengthSq([s[0] + bodyB.size[0], s[1] + bodyB.size[1], s[2] + bodyB.size[2]]);
  }

  evaluateLin(out: V3): V3 {
    const { bodyA, bodyB } = this;
    if (bodyA) transform(pA, bodyA.positionLin, bodyA.positionAng, this.rA);
    else pA.set(this.rA);
    return sub3(out, pA, transform(pB, bodyB.positionLin, bodyB.positionAng, this.rB));
  }

  evaluateAng(out: V3): V3 {
    const rotA = this.bodyA ? this.bodyA.positionAng : IDENTITY;
    const rotB = this.bodyB.positionAng;
    const target = this.rest ? qmul(qRest, rotA, this.rest) : rotA;
    qsub(out, target, rotB);
    if (target[0] * rotB[0] + target[1] * rotB[1] + target[2] * rotB[2] + target[3] * rotB[3] < 0) neg3(out, out);
    return scale3(out, out, this.torqueArm);
  }

  holdCurrentRotation(): void {
    const rotA = this.bodyA ? this.bodyA.positionAng : IDENTITY;
    qnormalize(qRest, qmul(qRest, conjugate(qRest, rotA), this.bodyB.positionAng));
    (this.rest ??= quat()).set(qRest);
  }

  get bend(): number {
    return this.restStart ? qangle(this.restStart, this.rest ?? IDENTITY) : 0;
  }

  initialize(): boolean {
    const { solver } = this;
    this.evaluateLin(this.C0Lin);
    this.evaluateAng(this.C0Ang);

    for (let i = 0; i < 3; i++) {
      this.lambdaLin[i] = this.lambdaLin[i] * solver.alpha * solver.gamma;
      this.lambdaAng[i] = this.lambdaAng[i] * solver.alpha * solver.gamma;
      this.penaltyLin[i] = clamp(this.penaltyLin[i] * solver.gamma, PENALTY_MIN, PENALTY_MAX);
      this.penaltyAng[i] = clamp(this.penaltyAng[i] * solver.gamma, PENALTY_MIN, PENALTY_MAX);
    }
    componentMin(this.penaltyLin, this.penaltyLin, this.stiffnessLin);
    componentMin(this.penaltyAng, this.penaltyAng, this.stiffnessAng);

    return !this.broken;
  }

  updatePrimal(body: Rigid, alpha: number, sys: BodySystem): void {
    const isA = body === this.bodyA;

    if (lengthSq(this.penaltyLin) > 0) {
      diagonal(K, this.penaltyLin[0], this.penaltyLin[1], this.penaltyLin[2]);
      this.evaluateLin(C);

      if (this.stiffnessLin === Infinity) addScaled3(C, C, this.C0Lin, -alpha);

      mulv(F, K, C);
      addScaled3(F, F, this.lambdaLin, 1);

      const sgn = isA ? 1 : -1;
      diagonal(jLin, sgn, sgn, sgn);
      if (isA) skew(jAng, neg3(r, rotate(r, this.bodyA!.positionAng, this.rA)));
      else skew(jAng, rotate(r, this.bodyB.positionAng, this.rB));

      transpose(jLinT, jLin);
      transpose(jAngT, jAng);
      mul(jAngTk, jAngT, K);
      addm(sys.lhsLin, mul(tmp, mul(tmp, jLinT, K), jLin));
      addm(sys.lhsAng, mul(tmp, jAngTk, jAng));
      addm(sys.lhsCross, mul(tmp, jAngTk, jLin));

      if (isA) rotate(r, this.bodyA!.positionAng, this.rA);
      else neg3(r, rotate(r, this.bodyB.positionAng, this.rB));
      scalem(H, geometricStiffnessBallSocket(gs, 0, r), F[0]);
      addm(H, scalem(gs, geometricStiffnessBallSocket(gs, 1, r), F[1]));
      addm(H, scalem(gs, geometricStiffnessBallSocket(gs, 2, r), F[2]));
      addm(sys.lhsAng, diagonalize(tmp, H));

      addScaled3(sys.rhsLin, sys.rhsLin, mulv(r, jLinT, F), 1);
      addScaled3(sys.rhsAng, sys.rhsAng, mulv(r, jAngT, F), 1);
    }

    if (lengthSq(this.penaltyAng) > 0) {
      diagonal(K, this.penaltyAng[0], this.penaltyAng[1], this.penaltyAng[2]);
      this.evaluateAng(C);

      if (this.stiffnessAng === Infinity) addScaled3(C, C, this.C0Ang, -alpha);

      mulv(F, K, C);
      addScaled3(F, F, this.lambdaAng, 1);

      const s = (isA ? 1 : -1) * this.torqueArm;
      diagonal(jAng, s, s, s);
      transpose(jAngT, jAng);
      addm(sys.lhsAng, mul(tmp, mul(tmp, jAngT, K), jAng));
      addScaled3(sys.rhsAng, sys.rhsAng, mulv(r, jAngT, F), 1);
    }
  }

  updateDual(alpha: number): void {
    const { solver } = this;

    if (lengthSq(this.penaltyLin) > 0) {
      diagonal(K, this.penaltyLin[0], this.penaltyLin[1], this.penaltyLin[2]);
      this.evaluateLin(C);
      if (this.stiffnessLin === Infinity) {
        addScaled3(C, C, this.C0Lin, -alpha);
        mulv(F, K, C);
        addScaled3(this.lambdaLin, F, this.lambdaLin, 1);
      }
      addScaled3(this.penaltyLin, this.penaltyLin, abs3(r, C), solver.betaLin);
      componentMin(this.penaltyLin, this.penaltyLin, min(this.stiffnessLin, PENALTY_MAX));
    }

    let yielded = false;
    if (lengthSq(this.penaltyAng) > 0) {
      diagonal(K, this.penaltyAng[0], this.penaltyAng[1], this.penaltyAng[2]);
      this.evaluateAng(C);
      if (this.stiffnessAng === Infinity) {
        addScaled3(C, C, this.C0Ang, -alpha);
        mulv(F, K, C);
        addScaled3(this.lambdaAng, F, this.lambdaAng, 1);
        const force2 = lengthSq(this.lambdaAng);
        if (force2 > this.yield * this.yield && force2 <= this.fracture * this.fracture) {
          this.restStart ??= this.rest ? Float64Array.from(this.rest) : quat();
          this.holdCurrentRotation();
          this.C0Ang.fill(0);
          scale3(this.lambdaAng, this.lambdaAng, this.yield / Math.sqrt(force2));
          yielded = true;
        }
      }
      if (!yielded) {
        addScaled3(this.penaltyAng, this.penaltyAng, abs3(r, C), solver.betaAng);
        componentMin(this.penaltyAng, this.penaltyAng, min(this.stiffnessAng, PENALTY_MAX));
      }
    }

    if (
      lengthSq(this.lambdaAng) > this.fracture * this.fracture ||
      (this.fractureLinear && lengthSq(this.lambdaLin) > this.fracture * this.fracture) ||
      (yielded && this.bend > this.breakBend)
    ) {
      this.penaltyLin.fill(0);
      this.penaltyAng.fill(0);
      this.lambdaLin.fill(0);
      this.lambdaAng.fill(0);
      this.broken = true;
    }
  }
}

export class Spring extends Force {
  readonly rA: V3;
  readonly rB: V3;
  rest: number;
  stiffness: number;

  constructor(solver: Solver, bodyA: Rigid, bodyB: Rigid, rA: ArrayLike<number>, rB: ArrayLike<number>, stiffness: number, rest = -1) {
    super(solver, bodyA, bodyB);
    this.rA = vec3(rA[0], rA[1], rA[2]);
    this.rB = vec3(rB[0], rB[1], rB[2]);
    this.stiffness = stiffness;
    this.rest = rest;
    if (this.rest < 0) {
      transform(pA, bodyA.positionLin, bodyA.positionAng, this.rA);
      transform(pB, bodyB.positionLin, bodyB.positionAng, this.rB);
      this.rest = length(sub3(C, pA, pB));
    }
  }

  initialize(): boolean {
    return true;
  }

  updatePrimal(body: Rigid, _alpha: number, sys: BodySystem): void {
    const bodyA = this.bodyA!;
    const bodyB = this.bodyB;
    transform(pA, bodyA.positionLin, bodyA.positionAng, this.rA);
    transform(pB, bodyB.positionLin, bodyB.positionAng, this.rB);
    const d = sub3(C, pA, pB);
    const dLen = length(d);
    if (dLen <= 1.0e-6) return;

    const n = div3(F, d, dLen);
    const c = dLen - this.rest;
    const f = this.stiffness * c;

    const jl = pA;
    const ja = pB;
    if (body === bodyA) {
      rotate(r, bodyA.positionAng, this.rA);
      jl.set(n);
      cross(ja, r, n);
    } else {
      rotate(r, bodyB.positionAng, this.rB);
      neg3(jl, n);
      neg3(ja, cross(ja, r, n));
    }

    addm(sys.lhsLin, scalem(tmp, outer(tmp, jl, jl), this.stiffness));
    addm(sys.lhsAng, scalem(tmp, outer(tmp, ja, ja), this.stiffness));
    addm(sys.lhsCross, scalem(tmp, outer(tmp, ja, jl), this.stiffness));
    addScaled3(sys.rhsLin, sys.rhsLin, scale3(r, jl, f), 1);
    addScaled3(sys.rhsAng, sys.rhsAng, scale3(r, ja, f), 1);
  }

  updateDual(): void {}
}

export class IgnoreCollision extends Force {
  initialize(): boolean {
    return true;
  }
  updatePrimal(): void {}
  updateDual(): void {}
}
