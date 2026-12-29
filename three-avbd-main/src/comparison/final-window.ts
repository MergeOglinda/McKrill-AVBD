import type { Scene } from './scenes.ts';
import type { contactQuality } from './contact-quality.ts';
import { FLOOR_TARGET, passesFloorTarget, percentile, type Quality, STATE_SIZE } from './quality.ts';

export const FINAL_WINDOW = 60;
export const REST_SPEED = 0.01;
export const SETTLED_MAX_SPEED = 0.05;

export function restFraction(scene: Scene, state: Float64Array, restSpeed = REST_SPEED): number {
  let dynamic = 0, resting = 0;
  for (let i = 0; i < scene.bodies.length; i++) {
    if (!scene.bodies[i].mass) continue;
    dynamic++;
    const o = i * STATE_SIZE;
    if (Math.hypot(state[o + 7], state[o + 8], state[o + 9]) < restSpeed) resting++;
  }
  return dynamic ? resting / dynamic : 1;
}

export interface WindowSample {
  step: number; quality: Quality; contacts: ReturnType<typeof contactQuality>;
  restFraction: number;
}
export interface FinalWindow {
  steps: number; firstStep: number; lastStep: number;
  restSpeed: number; settledMaxSpeed: number;
  maxFloorPenetration: number; p95FloorPenetration: number; maxRelativeFloorPenetration: number;
  maxContactDepth: number | null; p95ContactDepth: number | null; maxRelativeContactDepth: number | null;
  maxSpeed: number; maxKineticEnergy: number;
  finalKineticEnergy: number; restFraction: number;
  contactTargetMet: boolean | null;
  settled: boolean | null;
}

function maximum(values: number[]): number {
  return values.reduce((max, value) => Math.max(max, value), -Infinity);
}

export function finalWindow(measured: WindowSample[], window = FINAL_WINDOW): FinalWindow {
  if (!Number.isInteger(window) || window < 1) throw new Error('Invalid final window');
  if (!measured.length) throw new Error('No measured samples');
  const w = measured.slice(-window), last = w[w.length - 1];
  const floor = w.map(s => s.quality.maxFloorPenetration);
  const measuredContacts = w.every(s => s.contacts !== null);
  const pair = measuredContacts ? w.map(s => s.contacts!.maxDepth) : null;
  const maxSpeed = maximum(w.map(s => s.quality.maxSpeed));
  const contactTargetMet = measuredContacts
    ? w.every(s => passesFloorTarget(s.quality) && s.contacts!.maxRelativeDepth <= FLOOR_TARGET) : null;
  return {
    steps: w.length, firstStep: w[0].step, lastStep: last.step, restSpeed: REST_SPEED, settledMaxSpeed: SETTLED_MAX_SPEED,
    maxFloorPenetration: maximum(floor), p95FloorPenetration: percentile(floor, 0.95),
    maxRelativeFloorPenetration: maximum(w.map(s => s.quality.maxRelativeFloorPenetration)),
    maxContactDepth: pair && maximum(pair), p95ContactDepth: pair && percentile(pair, 0.95),
    maxRelativeContactDepth: measuredContacts ? maximum(w.map(s => s.contacts!.maxRelativeDepth)) : null,
    maxSpeed, maxKineticEnergy: maximum(w.map(s => s.quality.translationalKineticEnergy)),
    finalKineticEnergy: last.quality.translationalKineticEnergy, restFraction: last.restFraction,
    contactTargetMet, settled: contactTargetMet === null ? null : contactTargetMet && maxSpeed <= SETTLED_MAX_SPEED,
  };
}
