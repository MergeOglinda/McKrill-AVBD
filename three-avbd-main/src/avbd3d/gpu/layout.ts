import { CORE_WGSL } from '../../avbd2d/gpu/layout.ts';

export const BODY_FLOATS = 40;
export const BODY_DIRTY = 1;
export const BODY_DISABLED = 2;
export const BODY_COLD = 4;
export const LIFECYCLE_ABI_VERSION = 1;

export const LIFECYCLE_FLAGS_WGSL = `
fn lifecycleBits(w: f32) -> u32 {
  if (w >= 0.0 && w <= 7.0) { return u32(w); }
  return 0u;
}
`;
export const BODY_LIFECYCLE_WGSL = `
fn bodyEnabled(i: u32) -> bool { return (lifecycleBits(bodies[i].initialPos.w) & 2u) == 0u; }
fn bodyCold(i: u32) -> bool { return (lifecycleBits(bodies[i].initialPos.w) & 4u) != 0u; }
`;
export const BODY_AUX_FLOATS = 4;
export const A_GRAVITY_SCALE = 0;
export const A_LINEAR_DAMPING = 1;
export const A_ANGULAR_DAMPING = 2;
export const BODY_AUX_ABI_VERSION = 1;
export const BODY_AUX_DEFAULT: readonly [number, number, number, number] = Object.freeze([1, 0, 0, 0]) as readonly [number, number, number, number];
export const BODY_AUX_BINDING = 9;
export const B_POS = 0;
export const B_ROT = 4;
export const B_INITIAL_POS = 8;
export const B_INITIAL_ROT = 12;
export const B_SIZE = 16;
export const B_MOMENT = 20;
export const B_INERTIAL_POS = 24;
export const B_INERTIAL_ROT = 28;
export const B_VEL = 32;
export const B_ANGVEL = 36;

export const JOINT_FLOATS = 40;
export const WORLD_ANCHOR_METADATA_VERSION = 1;
export const WORLD_ANCHOR_LEGACY = 0;
export const WORLD_ANCHOR_INERTIAL_HARD = 1;
export const J_PEN_LIN = 0;
export const J_PEN_ANG = 4;
export const J_LAM_LIN = 8;
export const J_LAM_ANG = 12;
export const J_C0_LIN = 16;
export const J_C0_ANG = 20;
export const J_RA = 24;
export const J_RB = 28;
export const J_REST = 32;
export const J_REST_START = 36;
export const J_YIELD = J_C0_ANG + 3;
export const J_BREAK_BEND = J_RB + 3;

export const MANIFOLD_WORDS = 8;
export const M_IDS = 0;
export const M_GEO = 4;

export const CONTACT_WORDS = 16;
export const K_RA = 0;
export const K_RB = 4;
export const K_PEN = 8;
export const K_LAM = 12;
export const STICK_BIT = 0x80000000;
export const SPHERE_FEATURE = 3 << 24;
export const SDF_ROLLING_BIT = 0x20000000;

export const C_MANIFOLDS = 6;
export const C_PREV_MANIFOLDS = 7;
export const C_TAIL_BODIES = 8;
export const C_CLASHING_COLORS = 9;

export const SHAPE_BOX = 0;
export const SHAPE_SPHERE = 1;
export const SHAPE_SAIL = 2;
export const SHAPE_HULL = 3;

export const T_JOINT = 1;
export const T_SPRING = 2;

export const FLAG_MATCH_NEAREST = 1;
export const FLAG_FACE_BIAS = 2;
export const FLAG_REUSE_CONTACTS = 4;
export const FLAG_START_AT_REST = 8;
export const FLAG_MASS_PENALTY = 16;
export const FLAG_REUSE_MANIFOLDS = 64;
export const FLAG_SPARSE_COLORS = 32;
export const SPARSE_COLOR_START = 16;
export const REST_SPEED = 0.1;
export const REUSE_LIN_TOL = 0.002;
export const REUSE_ANG_TOL = 0.002;
export const NEAREST_FRACTION = 0.05;

export const PARAM_WORDS = 48;

export const PRELUDE_3D = `
${LIFECYCLE_FLAGS_WGSL}
${CORE_WGSL}
const T_JOINT = ${T_JOINT};
const T_SPRING = ${T_SPRING};

const PENALTY_MIN = 1.0;
const PENALTY_MAX = 1e10;
const PIVOT_FLOOR = 1e-5;
const STICK_THRESH = 0.00001;

const SHAPE_SPHERE = ${SHAPE_SPHERE}.0;
const SHAPE_SAIL = ${SHAPE_SAIL}.0;
const SHAPE_HULL = ${SHAPE_HULL}.0;
const STICK_BIT = ${STICK_BIT}u;
const C_MANIFOLDS = ${C_MANIFOLDS}u;
const C_PREV_MANIFOLDS = ${C_PREV_MANIFOLDS}u;
const C_CLASHING_COLORS = ${C_CLASHING_COLORS}u;
const SPHERE_FEATURE = ${SPHERE_FEATURE}u;
const SDF_ROLLING_BIT = ${SDF_ROLLING_BIT}u;

const FLAG_MATCH_NEAREST = ${FLAG_MATCH_NEAREST}u;
const FLAG_FACE_BIAS = ${FLAG_FACE_BIAS}u;
const FLAG_REUSE_CONTACTS = ${FLAG_REUSE_CONTACTS}u;
const FLAG_START_AT_REST = ${FLAG_START_AT_REST}u;
const FLAG_MASS_PENALTY = ${FLAG_MASS_PENALTY}u;
const FLAG_REUSE_MANIFOLDS = ${FLAG_REUSE_MANIFOLDS}u;
const FLAG_SPARSE_COLORS = ${FLAG_SPARSE_COLORS}u;
const SPARSE_COLOR_START = ${SPARSE_COLOR_START}u;
const REST_SPEED = ${REST_SPEED};
const NEAREST_FRACTION = ${NEAREST_FRACTION};

struct Body {
  pos: vec4f,
  rot: vec4f,
  initialPos: vec4f,
  initialRot: vec4f,
  size: vec4f,
  moment: vec4f,
  inertialPos: vec4f,
  inertialRot: vec4f,
  vel: vec4f,
  angVel: vec4f,
}

struct Joint {
  penLin: vec4f,
  penAng: vec4f,
  lamLin: vec4f,
  lamAng: vec4f,
  c0Lin: vec4f,
  c0Ang: vec4f,
  rA: vec4f,
  rB: vec4f,
  rest: vec4f,
  restStart: vec4f,
}

struct Manifold {
  ids: vec4u,
  geo: vec4f,
}

fn pairCount(m: Manifold) -> u32 {
  return m.ids.w & 15u;
}

struct Contact {
  rA: vec3f,
  key: u32,
  rB: vec3f,
  c0x: f32,
  pen: vec3f,
  c0y: f32,
  lam: vec3f,
  c0z: f32,
}

struct Params {
  dt: f32,
  gravity: f32,
  betaLin: f32,
  betaAng: f32,
  gamma: f32,
  alpha: f32,
  flags: u32,
  bodyCount: u32,
  jointCount: u32,
  colorCap: u32,
  cellSize: f32,
  tableMask: u32,
  maxSmallRadius: f32,
  largeCount: u32,
  noCollideCount: u32,
  pairCapacity: u32,
  contactCapacity: u32,
  hashMask: u32,
  adjFillOffset: u32,
  adjListOffset: u32,
  gridCursorOffset: u32,
  gridSortedOffset: u32,
  gridCellOffset: u32,
  stateBOffset: u32,
  colorHistOffset: u32,
  colorStartOffset: u32,
  colorGroups: u32,
  colorBodiesOffset: u32,
  rounds: u32,
  manifoldCapacity: u32,
  step: u32,
  primalLanes: u32,
  wind: vec4f,
  gust: f32,
  contactMargin: f32,
  pad0: f32,
  pad1: f32,
  up: vec4f,
  fineGrid: vec4f,
}

fn qmul(a: vec4f, b: vec4f) -> vec4f {
  return vec4f(
    a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}

fn qconj(q: vec4f) -> vec4f {
  return vec4f(-q.xyz, q.w);
}

fn qsub(a: vec4f, b: vec4f) -> vec3f {
  return qmul(a, qconj(b) / dot(b, b)).xyz * 2.0;
}

fn qadd(a: vec4f, v: vec3f) -> vec4f {
  return normalize(a + qmul(vec4f(v, 0.0), a) * 0.5);
}

fn qrotate(q: vec4f, v: vec3f) -> vec3f {
  let t = cross(q.xyz, v) * 2.0;
  return v + t * q.w + cross(q.xyz, t);
}

fn orthonormal(n: vec3f) -> mat3x3f {
  var t1 = select(vec3f(0.0, -n.z, n.y), vec3f(-n.y, n.x, 0.0), abs(n.x) > abs(n.z));
  t1 = normalize(t1);
  return mat3x3f(n, t1, cross(n, t1));
}
`;

export const TOPOLOGY_ACCESSORS_3D = `
${BODY_LIFECYCLE_WGSL}
alias TopoItem = Manifold;

@group(0) @binding(8) var<storage, read> contactPoints: array<Contact>;
fn topoSecondary(i: u32) -> u32 {
  let m=contacts[i];
  if((m.ids.w&15u)==0u) { return 0u; }
  return contactPoints[m.ids.z].key & ~STICK_BIT;
}

fn topoCount() -> u32 {
  return min(atomicLoad(&counters[C_MANIFOLDS]), params.manifoldCapacity);
}

fn dynamicBody(i: i32) -> bool {
  return i >= 0 && bodies[i].size.w > 0.0 && bodyEnabled(u32(i));
}

fn jointActive(j: u32) -> bool {
  let k = joints[j];
  return info[j].x != T_NONE && (k.penLin.w != 0.0 || k.penAng.w != 0.0)
    && (info[j].y < 0 || bodyEnabled(u32(info[j].y))) && bodyEnabled(u32(info[j].z));
}
`;

export const PRIMAL_LANES_WGSL = `
fn lanesFor(bodies: u32) -> u32 {
  let rule = params.primalLanes;
  if (bodies >= (1u << (rule & 255u))) { return 1u; }
  if (bodies >= (1u << ((rule >> 8u) & 255u))) { return 2u; }
  if (bodies >= (1u << ((rule >> 16u) & 255u))) { return 4u; }
  return 8u;
}

fn colorThreads(bodies: u32) -> u32 {
  return bodies * lanesFor(bodies);
}
`;

export const ARGS_ITEMS_3D = {
  counter: 'C_MANIFOLDS',
  prevCounter: 'C_PREV_MANIFOLDS',
  capacity: 'params.manifoldCapacity',
  colorThreads: PRIMAL_LANES_WGSL,
};
