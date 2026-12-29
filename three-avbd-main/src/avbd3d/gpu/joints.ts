import { qangle } from '../ref/math.ts';
import { J_LAM_ANG, J_LAM_LIN, J_PEN_ANG, J_PEN_LIN, J_REST, J_REST_START, JOINT_FLOATS } from './layout.ts';

export interface JointState {
  linear: number;
  angular: number;
  broken: boolean;
  rest: [number, number, number, number];
  bend: number;
}

export function jointBend(joints: ArrayLike<number>, slot: number): number {
  const o = slot * JOINT_FLOATS;
  return qangle(joints, joints, o + J_REST_START, o + J_REST);
}

export function decodeJoint(joints: ArrayLike<number>, slot: number, into?: JointState): JointState {
  const o = slot * JOINT_FLOATS;
  const state = into ?? { linear: 0, angular: 0, broken: false, rest: [0, 0, 0, 1], bend: 0 };
  state.linear = Math.hypot(joints[o + J_LAM_LIN], joints[o + J_LAM_LIN + 1], joints[o + J_LAM_LIN + 2]);
  state.angular = Math.hypot(joints[o + J_LAM_ANG], joints[o + J_LAM_ANG + 1], joints[o + J_LAM_ANG + 2]);
  state.broken = joints[o + J_PEN_LIN + 3] === 0 && joints[o + J_PEN_ANG + 3] === 0;
  for (let i = 0; i < 4; i++) state.rest[i] = joints[o + J_REST + i];
  state.bend = jointBend(joints, slot);
  return state;
}
