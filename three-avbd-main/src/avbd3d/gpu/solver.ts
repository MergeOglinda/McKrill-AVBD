import { makeArgsWGSL, ARGS_WORDS, BIG, COLOR_WG, C_CLASHES, C_CONTACTS, C_NUM_COLORS, C_OVERFLOW, C_PAIRS, COUNTER_WORDS, IA_COLOR, IA_CONSTRAINTS, IA_CONTACTS, IA_PAIRS, IA_PREV, MAX_COLORS, NO_COLOR, PASS_STRIDE, T_NONE, WORKGROUP_SIZE } from '../../avbd2d/gpu/layout.ts';
import { checkWorldAnchorPolicy, checkWorldAnchorCoordinates, worldAnchorFloor, type WorldAnchorPolicy, type WorldAnchorMaterial } from './world-anchor-policy.ts';
import { worldAnchorPolicyWGSL } from './wgsl-world-anchor-policy.ts';
import { WORLD_ANCHOR_INERTIAL_HARD } from './layout.ts';
import type { BodyField } from '../../lib/body-commands.ts';
import { PrefixScan } from '../../avbd2d/gpu/scan.ts';
import { type GpuCounters, PHASES, type StepProfile } from '../../avbd2d/gpu/layout.ts';
import { makeTopologyWGSL } from '../../avbd2d/gpu/wgsl-topology.ts';
import type { Rigid } from '../ref/body.ts';
import { IgnoreCollision, Joint, Spring } from '../ref/forces.ts';
import { Manifold } from '../ref/manifold.ts';
import { defaultParams, type Solver, type SolverParams } from '../ref/solver.ts';
import {
  BODY_DIRTY, BODY_DISABLED, BODY_COLD, ARGS_ITEMS_3D, B_ANGVEL, B_INERTIAL_POS, B_INERTIAL_ROT, B_INITIAL_POS, B_INITIAL_ROT, B_MOMENT, B_POS, B_ROT, B_SIZE, B_VEL, BODY_FLOATS,
  C_CLASHING_COLORS, C_MANIFOLDS, C_TAIL_BODIES, CONTACT_WORDS, FLAG_FACE_BIAS, FLAG_SPARSE_COLORS, FLAG_MASS_PENALTY, FLAG_MATCH_NEAREST, FLAG_REUSE_CONTACTS, FLAG_REUSE_MANIFOLDS, FLAG_START_AT_REST, J_C0_ANG, J_C0_LIN, J_LAM_ANG, K_LAM, K_PEN, K_RA, K_RB, M_GEO, MANIFOLD_WORDS, SDF_ROLLING_BIT, SPARSE_COLOR_START, STICK_BIT,
  J_BREAK_BEND, J_LAM_LIN, J_PEN_ANG, J_PEN_LIN, J_RA, J_RB, J_REST, J_REST_START, J_YIELD, JOINT_FLOATS, PARAM_WORDS, PRELUDE_3D, SHAPE_BOX, SHAPE_HULL, SHAPE_SAIL, SHAPE_SPHERE, T_JOINT, T_SPRING,
  TOPOLOGY_ACCESSORS_3D, A_ANGULAR_DAMPING, A_GRAVITY_SCALE, A_LINEAR_DAMPING, BODY_AUX_BINDING, BODY_AUX_DEFAULT, BODY_AUX_FLOATS,
} from './layout.ts';
import { hullOf, isSail, isSphere, type HullShape } from '../shapes.ts';
import { rotate, vec3 } from '../ref/math.ts';
import { broadphaseWGSL, contactsHullWGSL, contactsWGSL, sensorProofContactsWGSL, nativeSensorContactsWGSL, nativeSensorContactsHullWGSL, refsWGSL } from './wgsl-collision.ts';
import { solveBodyAuxWGSL, sensorProofSolveWGSL, nativeSensorSolveWGSL } from './wgsl-solve.ts';
import { LARGE_FACTOR, largestSmall } from './radii.ts';
import { IGNORE_SLOT, NoCollideTable } from './no-collide.ts';
import { type FixedStoragePlan, hullVec4s as hullSize, StorageCapacityError } from '../../lib/storage-budget.ts';
import { sensorPreparationWGSL, STANDARD_SENSOR_BIT } from './sensor-preparation.ts';

export { PHASES, type StepProfile };

export interface GpuStepOptions {
  reuseManifolds?: boolean;
}

export interface GpuCounters3D extends GpuCounters {
  pairs: number;
  tailBodies?: number;
  manifolds: number;
}

export interface GpuContact {
  a: number;
  b: number;
  feature: number;
  stick: boolean;
  rolling?: boolean;
  rA: number[];
  rB: number[];
  pen: number[];
  lam: number[];
  normal: number[];
}

export interface JointSpec {
  a: number;
  b: number;
  rA: ArrayLike<number>;
  rB: ArrayLike<number>;
  angular?: number;
  fracture?: number;
  linear?: boolean;
  rest?: ArrayLike<number>;
  yield?: number;
  breakBend?: number;
}

const finite = (x: number): number => (x === Infinity ? BIG : x === -Infinity ? -BIG : x);
const groups = (n: number): number => Math.ceil(n / WORKGROUP_SIZE);
const pow2AtLeast = (n: number): number => 2 ** Math.ceil(Math.log2(Math.max(n, 2)));
const log2 = (x: number): number => Math.min(31, Math.max(0, Math.round(Math.log2(x))));

function freshJoint(o: Float32Array): void {
  o[J_LAM_LIN + 3] = BIG;
  o[J_YIELD] = BIG;
  o[J_BREAK_BEND] = BIG;
  o[J_REST + 3] = 1;
  o[J_REST_START + 3] = 1;
}

export function unitRotation(q: ArrayLike<number>, what: string): [number, number, number, number] {
  const l = q.length === 4 ? Math.hypot(q[0], q[1], q[2], q[3]) : NaN;
  if (!(l > 0) || !Number.isFinite(l)) throw new Error(`${what}: a rotation is four finite numbers (x, y, z, w), not all zero`);
  return [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
}

export function checkBreakBend(angle: number, what: string): void {
  if (angle !== Infinity && !(angle >= 0 && angle <= Math.PI)) throw new Error(`${what}: breakBend is an angle from 0 to π (rad), not ${angle}`);
}

export const bodyBufferSize = (n: number): number => Math.max(n, 1) * BODY_FLOATS * 4;

const MAX_MANIFOLD_POINTS = 8;
const COLOR_SPARE = 3;
const MIN_START_COLORS = 8;
const START_HEADROOM = 1.6;
const GROW_AT = 0.8;
const GROW_TO = 2;

export interface GpuParams3D extends SolverParams {
  matchNearest: boolean;
  faceBias: boolean;
  reuseContacts: boolean;
  startAtRest: boolean;
  massPenalty: boolean;
  contactMargin: number;
  windSpeed: number;
  windAngle: number;
  windGust: number;
  windPressure: number;
  up: [number, number, number];
}

export const REF_UP: [number, number, number] = [0, 0, 1];

export const gpuParams3D = (): GpuParams3D => ({
  ...defaultParams(),
  matchNearest: true,
  faceBias: true,
  reuseContacts: true,
  startAtRest: true,
  massPenalty: true,
  contactMargin: 0.01,
  windSpeed: 0,
  windAngle: 0,
  windGust: 0.4,
  windPressure: 0.72,
  up: [0, 1, 0],
});

export interface GpuSolverOptions {
  bodyBuffer?: GPUBuffer;
  bodyCapacity?: number;
  colorRounds?: number;
  spatialSort?: boolean;
  capacity?: { contacts?: number; pairs?: number; manifolds?: number; colors?: number; joints?: number };
  shaders?: { contacts?: string; solve?: string };
  sensorProof?: boolean;
  hulls?: boolean;
  fixed?: FixedStoragePlan;
}

interface BodyInfo extends WorldAnchorMaterial {
  sensorProofEligible: boolean;
  nativeShape: 'box' | 'sphere' | 'hull' | 'unsupported';
  radius: number;
  dynamic: boolean;
  sphere: boolean;
  size: [number, number, number];
  hull?: HullShape;
}

interface HullSlot {
  offset: number;
  size: number;
  refs: number;
}

type HullBlock = { offset: number; size: number };

const hullBlock = (free: readonly HullBlock[], size: number): number => free.findIndex((b) => b.size >= size);

function mergeFree(free: readonly HullBlock[], block: HullBlock): HullBlock[] {
  const sorted = [...free, block].sort((a, b) => a.offset - b.offset);
  const merged: HullBlock[] = [];
  for (const b of sorted) {
    const last = merged[merged.length - 1];
    if (last && last.offset + last.size === b.offset) last.size += b.size;
    else merged.push({ ...b });
  }
  return merged;
}

function packHull(shape: HullShape, at: number): Float32Array<ArrayBuffer> {
  const V = shape.vertices.length / 3;
  const F = shape.faces.length;
  const indexCount = shape.faces.reduce((n, f) => n + f.verts.length, 0);
  const I = Math.ceil(indexCount / 4);
  const E = shape.edges.length;
  const out = new Float32Array((2 + V + 2 * F + I + E) * 4);
  const u = new Uint32Array(out.buffer);
  const vs = at + 2;
  const fs = vs + V;
  const is = fs + 2 * F;
  const es = is + I;
  u.set([vs, V, fs, F, es, E, is, 0], 0);
  for (let v = 0; v < V; v++) out.set(shape.vertices.subarray(v * 3, v * 3 + 3), (2 + v) * 4);
  let index = 0;
  shape.faces.forEach((f, k) => {
    const o = (2 + V + 2 * k) * 4;
    out.set(f.normal, o);
    out[o + 3] = f.d;
    u[o + 4] = index;
    u[o + 5] = f.verts.length;
    for (const v of f.verts) u[(2 + V + 2 * F) * 4 + index++] = v;
  });
  shape.edges.forEach((e, k) => u.set(e, (2 + V + 2 * F + I + k) * 4));
  return out;
}

const TOUCH_TOLERANCE = 1e-3;

function estimatePairs(bodies: Rigid[], degree: Int32Array): { pairs: number; touching: number } {
  const n = bodies.length;
  const axes = bodies.map((b) =>
    [0, 1, 2].map((k) => {
      const e = [0, 0, 0];
      e[k] = 1;
      return rotate(vec3(), b.positionAng, e);
    }),
  );
  const half = bodies.map((b, i) => {
    if (isSphere(b)) return [b.radius, b.radius, b.radius];
    const h = [0, 0, 0];
    for (let k = 0; k < 3; k++) for (let c = 0; c < 3; c++) h[c] += b.size[k] * 0.5 * Math.abs(axes[i][k][c]);
    return h;
  });
  const maxSmall = largestSmall(Float64Array.from(bodies, (b) => b.radius));
  const cell = Math.max(2 * maxSmall, 1e-3);
  const overlap = (i: number, j: number) => {
    const a = bodies[i];
    const b = bodies[j];
    if (a.mass <= 0 && b.mass <= 0) return false;
    const d = [0, 1, 2].map((k) => a.positionLin[k] - b.positionLin[k]);
    const r = a.radius + b.radius;
    if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > r * r) return false;
    return d.every((x, k) => Math.abs(x) <= half[i][k] + half[j][k]);
  };
  const dot = (u: ArrayLike<number>, v: ArrayLike<number>) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  const touches = (i: number, j: number) => {
    const a = bodies[i];
    const b = bodies[j];
    const d = [0, 1, 2].map((k) => b.positionLin[k] - a.positionLin[k]);
    const [sa, sb] = [isSphere(a), isSphere(b)];
    if (sa && sb) return Math.hypot(d[0], d[1], d[2]) <= a.radius + b.radius + TOUCH_TOLERANCE;
    if (sa || sb) {
      const [box, r, sign] = sa ? [j, a.radius, -1] : [i, b.radius, 1];
      let distSq = 0;
      for (let k = 0; k < 3; k++) {
        const out = Math.abs(sign * dot(d, axes[box][k])) - bodies[box].size[k] * 0.5;
        if (out > 0) distSq += out * out;
      }
      return distSq <= (r + TOUCH_TOLERANCE) ** 2;
    }
    const radius = (body: number, axis: ArrayLike<number>) =>
      bodies[body].size[0] * 0.5 * Math.abs(dot(axes[body][0], axis)) +
      bodies[body].size[1] * 0.5 * Math.abs(dot(axes[body][1], axis)) +
      bodies[body].size[2] * 0.5 * Math.abs(dot(axes[body][2], axis));
    const separated = (axis: ArrayLike<number>) => {
      const len = Math.hypot(axis[0], axis[1], axis[2]);
      if (len < 1e-6) return false;
      return Math.abs(dot(d, axis)) - radius(i, axis) - radius(j, axis) > TOUCH_TOLERANCE * len;
    };
    for (let k = 0; k < 3; k++) if (separated(axes[i][k]) || separated(axes[j][k])) return false;
    for (const u of axes[i]) {
      for (const v of axes[j]) if (separated([u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]])) return false;
    }
    return true;
  };
  const large = new Set<number>();
  const grid = new Map<number, number[]>();
  const key = (x: number, y: number, z: number) => ((x * 73856093) ^ (y * 19349663) ^ (z * 83492791)) >>> 0;
  const cellOf = (i: number) => [0, 1, 2].map((k) => Math.floor(bodies[i].positionLin[k] / cell));
  for (let i = 0; i < n; i++) {
    if (bodies[i].radius > maxSmall) {
      large.add(i);
      continue;
    }
    const [x, y, z] = cellOf(i);
    const k = key(x, y, z);
    const list = grid.get(k);
    if (list) list.push(i);
    else grid.set(k, [i]);
  }
  let count = 0;
  let touching = 0;
  for (let i = 0; i < n; i++) {
    if (large.has(i)) continue;
    const [x, y, z] = cellOf(i);
    for (let dz = -1; dz <= 1; dz++)
      for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++) {
          for (const j of grid.get(key(x + dx, y + dy, z + dz)) ?? []) {
            if (j < i && overlap(i, j)) {
              count++;
              if (touches(i, j)) {
                touching++;
                degree[i]++;
                degree[j]++;
              }
            }
          }
        }
  }
  for (const l of large) {
    for (let j = 0; j < n; j++) {
      if (j !== l && (!large.has(j) || j < l) && overlap(l, j)) {
        count++;
        if (touches(l, j)) {
          touching++;
          degree[l]++;
          degree[j]++;
        }
      }
    }
  }
  return { pairs: count, touching };
}

function mortonOrder(bodies: Rigid[]): number[] {
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (const b of bodies) {
    for (let k = 0; k < 3; k++) {
      lo[k] = Math.min(lo[k], b.positionLin[k]);
      hi[k] = Math.max(hi[k], b.positionLin[k]);
    }
  }
  const spread = (v: number) => {
    let x = v & 0x3ff;
    x = (x | (x << 16)) & 0x30000ff;
    x = (x | (x << 8)) & 0x300f00f;
    x = (x | (x << 4)) & 0x30c30c3;
    x = (x | (x << 2)) & 0x9249249;
    return x;
  };
  const code = bodies.map((b) => {
    const q = [0, 1, 2].map((k) => Math.min(1023, Math.floor(((b.positionLin[k] - lo[k]) / Math.max(hi[k] - lo[k], 1e-9)) * 1024)));
    return (spread(q[0]) | (spread(q[1]) << 1) | (spread(q[2]) << 2)) >>> 0;
  });
  return bodies.map((_, i) => i).sort((a, b) => code[a] - code[b] || a - b);
}

const storageUsage = () => GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;

export interface GpuCollisionBackend3D {
  prepare(solver: GpuSolver3D): void;
  encode(pass: GPUComputePassEncoder, context: GpuCollisionContext3D): void;
  destroy(): void;
}
export interface GpuCollisionContext3D {
  bodies: GPUBuffer; params: GPUBuffer; counters: GPUBuffer;
  statics: GPUBuffer; joints: GPUBuffer; filters: GPUBuffer;
  contacts: GPUBuffer; previousContacts: GPUBuffer; manifolds: GPUBuffer;
}

export class GpuSolver3D {
  readonly device: GPUDevice;
  readonly fixed: FixedStoragePlan | null;
  private assembled = false;
  private readonly hullPins = new Map<HullShape, number>();
  private collisionBackend: GpuCollisionBackend3D | null = null;
  get activeCollisionBackend(): GpuCollisionBackend3D | null { return this.collisionBackend; }
  readonly params: GpuParams3D = gpuParams3D();

  bodyCount = 0;
  readonly bodyCapacity: number;
  readonly lifecycle: Uint8Array;
  readonly customShaders: boolean;
  lifecyclePending: (() => boolean) | null = null;
  readonly bodies: BodyInfo[] = [];
  readonly hulls: boolean;
  private hullBuffer: GPUBuffer;
  get hullStorage(): GPUBuffer {
    return this.hullBuffer;
  }
  private hullCapacity = 4096;
  private hullTop = 0;
  private readonly hullSlots = new Map<HullShape, HullSlot>();
  private contactShaders!: { make: (code: string) => void; custom: boolean };
  private hullShaders = false;
  private hullFree: Array<{ offset: number; size: number }> = [];
  readonly refToGpu: Int32Array;
  jointCount = 0;
  private jointCapacity = 0;
  private info = new Int32Array(0);
  pairCapacity = 0;
  manifoldCapacity = 0;
  contactCapacity = 0;
  colorCap = 12;
  fixedColors: Uint32Array<ArrayBuffer> | null = null;
  primalLanes: [number, number, number] = [2 ** 31, 2 ** 15, 2 ** 12];
  splitPasses = false;
  fuseSparseColors = false;
  private useSparseColors = false;
  private tailBodies = Infinity;
  private shrinkVotes = 0;
  colorRounds: number;

  private get colorHistOffset(): number {
    return 3 * this.bodyCapacity + 65;
  }

  readonly bodyBuffer: GPUBuffer;
  private readonly ownsBodyBuffer: boolean;
  private jointBuffer!: GPUBuffer;
  private infoBuffer!: GPUBuffer;
  private contactBuffers!: [GPUBuffer, GPUBuffer];
  private manifoldBuffers!: [GPUBuffer, GPUBuffer];
  private pairBuffer!: GPUBuffer;
  private tableBuffer!: GPUBuffer;
  private readonly gridBuffer: GPUBuffer;
  private staticBuffer: GPUBuffer | null = null;
  private readonly filterBuffer: GPUBuffer;
  get filterStorage(): GPUBuffer {
    return this.filterBuffer;
  }
  private readonly sensorProof: boolean;
  private sensorFlags: Uint8Array;
  private nativeSensors = false;
  private sensorLayout: GPUBindGroupLayout | null = null;
  private sensorGroups: GPUBindGroup[] = [];
  private readonly auxBuffer: GPUBuffer;
  private integrateGroup: GPUBindGroup | null = null;
  private worldAnchorPipeline: GPUComputePipeline | null = null;
  private readonly worldAnchorRows = new Map<number, { b: number; local: number[] }>();

  private prepareWorldAnchorPipeline(): void {
    if (this.worldAnchorPipeline) return;
    const module = this.device.createShaderModule({ code: worldAnchorPolicyWGSL });
    const layout = this.device.createPipelineLayout({ bindGroupLayouts: [this.layouts.solve, this.layouts.pass] });
    this.worldAnchorPipeline = this.device.createComputePipeline({ label: 'prepareWorldAnchors', layout, compute: { module, entryPoint: 'prepareWorldAnchors' } });
  }
  get supportsBodyAux(): boolean {
    return !this.customShaders && this.integrateGroup !== null;
  }
  get supportsNativeSensors(): boolean {
    return !this.destroyed && !this.sensorProof && !this.customShaders && !this.collisionBackend;
  }
  get nativeSensorsActive(): boolean { return this.nativeSensors; }
  private readonly counterBuffer: GPUBuffer;
  get contactStorage(): { manifolds: GPUBuffer; contacts: GPUBuffer; counters: GPUBuffer } {
    const last = 1 - this.parity;
    return { manifolds: this.manifoldBuffers[last], contacts: this.contactBuffers[last], counters: this.counterBuffer };
  }
  contactStorages(): [{ manifolds: GPUBuffer; contacts: GPUBuffer; counters: GPUBuffer }, { manifolds: GPUBuffer; contacts: GPUBuffer; counters: GPUBuffer }] {
    return [0, 1].map((i) => ({ manifolds: this.manifoldBuffers[i], contacts: this.contactBuffers[i], counters: this.counterBuffer })) as [
      { manifolds: GPUBuffer; contacts: GPUBuffer; counters: GPUBuffer },
      { manifolds: GPUBuffer; contacts: GPUBuffer; counters: GPUBuffer },
    ];
  }
  private readonly argsBuffer: GPUBuffer;
  private adjBuffer: GPUBuffer | null = null;
  private readonly colorBuffer: GPUBuffer;
  private readonly paramsBuffer: GPUBuffer;
  private readonly refBuffer: GPUBuffer;
  private stepCount = 0;
  private manifoldsValid = false;
  private passBuffer: GPUBuffer | null = null;
  private passEntries = 0;
  private passAlpha = NaN;
  private readonly paramData = new ArrayBuffer(PARAM_WORDS * 4);
  private readonly paramF32 = new Float32Array(this.paramData);
  private readonly paramU32 = new Uint32Array(this.paramData);
  private passData = new ArrayBuffer(0);
  private passU32 = new Uint32Array(0);
  private passF32 = new Float32Array(0);
  private readonly passOffset = new Uint32Array(1);

  private parity = 0;
  private readonly tableSize: number;
  private hashSize = 0;
  private cellSize = 1;
  private coarseDynamic = false;
  private fineCellSize = 1;
  private fineRadius = 0;
  private maxSmallRadius = 0;
  private largeCount = 0;
  private noCollideCount = 0;
  private radiiDirty = true;
  private large: number[] = [];
  private readonly noCollideTable = new NoCollideTable();
  private freeSlots: number[] = [];

  private readonly layouts: Record<'broad' | 'contacts' | 'topo' | 'solve' | 'integrate' | 'pass' | 'args' | 'refs', GPUBindGroupLayout>;
  private readonly pipes: Record<string, GPUComputePipeline> = {};
  private groups!: {
    broad: GPUBindGroup;
    contacts: [GPUBindGroup, GPUBindGroup];
    topo: [GPUBindGroup, GPUBindGroup];
    solve: [GPUBindGroup, GPUBindGroup];
    args: GPUBindGroup;
    refs: GPUBindGroup;
  };
  private passGroup: GPUBindGroup | null = null;
  private readonly gridScan: PrefixScan;
  private readonly colorHistScan: PrefixScan;
  private readonly colorGroups: number;
  private adjScan: PrefixScan | null = null;

  private readonly timing: { querySet: GPUQuerySet; resolve: GPUBuffer; read: GPUBuffer } | null;
  private timingCallback: ((profile: StepProfile) => void) | null = null;
  private timingBusy = false;
  private destroyed = false;
  get isDestroyed(): boolean {return this.destroyed;}

  constructor(device: GPUDevice, ref: Solver, options: GpuSolverOptions = {}) {
    if (options.sensorProof !== undefined && typeof options.sensorProof !== 'boolean') throw new Error('sensorProof must be boolean');
    if (options.sensorProof && (options.hulls !== false || options.shaders !== undefined)) throw new Error('sensorProof requires explicit hulls:false and built-in shaders');
    this.sensorProof = options.sensorProof ?? false;
    if (options.shaders?.solve !== undefined && !/\bfn\s+primalChunks\s*\(/.test(options.shaders.solve)) {
      throw new Error('GpuSolver3D shaders.solve must retain primalChunks and serialize clashing colours in primal/primalSparse; derive the module from the current solveWGSL.');
    }
    this.device = device;
    this.customShaders = options.shaders !== undefined;
    const { dt, gravity, iterations, alpha, betaLin, betaAng, gamma } = ref;
    Object.assign(this.params, { dt, gravity, iterations, alpha, betaLin, betaAng, gamma, up: REF_UP });
    this.bodyCount = ref.bodies.length;
    this.colorRounds = options.colorRounds ?? 16;
    const plan = (this.fixed = options.fixed ?? null);
    this.hulls = (options.hulls ?? true) && device.limits.maxStorageBuffersPerShaderStage >= 9;
    if (plan) this.checkFixedScene(plan, ref, options);

    this.ownsBodyBuffer = !options.bodyBuffer;
    this.bodyCapacity = plan
      ? plan.bodies
      : options.bodyBuffer
        ? Math.floor(options.bodyBuffer.size / (BODY_FLOATS * 4))
        : Math.max(options.bodyCapacity ?? this.bodyCount + 1024, this.bodyCount, 1);
    this.lifecycle = new Uint8Array(this.bodyCapacity);
    this.sensorFlags = new Uint8Array(this.sensorProof ? this.bodyCapacity : 0);
    if (this.bodyCapacity < this.bodyCount) throw new Error('body buffer too small');
    this.bodyBuffer = options.bodyBuffer ?? device.createBuffer({ label: 'bodies 3d', size: bodyBufferSize(this.bodyCapacity), usage: storageUsage() });
    try {
      this.filterBuffer = device.createBuffer({ label: 'collision filters', size: Math.max(this.bodyCapacity, 1) * 8, usage: storageUsage() });
      device.queue.writeBuffer(this.filterBuffer, 0, new Uint32Array(Math.max(this.bodyCapacity, 1) * 2).fill(0xffffffff));
      const auxSlots = Math.max(this.bodyCapacity, 1);
      this.auxBuffer = device.createBuffer({ label: 'body aux', size: auxSlots * BODY_AUX_FLOATS * 4, usage: storageUsage() });
      const aux = new Float32Array(auxSlots * BODY_AUX_FLOATS);
      for (let i = 0; i < aux.length; i += BODY_AUX_FLOATS) aux.set(BODY_AUX_DEFAULT, i);
      device.queue.writeBuffer(this.auxBuffer, 0, aux);

      const cap = this.bodyCapacity;
      this.tableSize = pow2AtLeast(2 * cap);
      this.gridBuffer = device.createBuffer({ label: 'grid 3d', size: (2 * this.tableSize + 1 + 4 * cap) * 4, usage: storageUsage() });
      this.counterBuffer = device.createBuffer({ label: 'counters', size: COUNTER_WORDS * 4, usage: storageUsage() });
      this.argsBuffer = device.createBuffer({ label: 'indirect args', size: (ARGS_WORDS + 3) * 4, usage: storageUsage() | GPUBufferUsage.INDIRECT });
      this.colorGroups = Math.ceil(cap / COLOR_WG);
      this.colorBuffer = device.createBuffer({ label: 'colours', size: (3 * cap + 65 + MAX_COLORS * this.colorGroups + 1) * 4, usage: storageUsage() });
      this.paramsBuffer = device.createBuffer({ label: 'params 3d', size: PARAM_WORDS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.refBuffer = device.createBuffer({ label: 'reference poses', size: cap * 32, usage: storageUsage() });
      if (plan) this.hullCapacity = plan.hullVec4s;
      this.hullBuffer = device.createBuffer({ label: 'hulls', size: this.hullCapacity * 16, usage: storageUsage() });
      device.queue.writeBuffer(this.colorBuffer, 0, new Uint32Array(cap).fill(NO_COLOR));

      const stamps = 2 * PHASES.length;
      this.timing = device.features.has('timestamp-query')
        ? {
            querySet: device.createQuerySet({ type: 'timestamp', count: stamps }),
            resolve: device.createBuffer({ size: stamps * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }),
            read: device.createBuffer({ size: stamps * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
          }
        : null;

      this.layouts = this.createLayouts();
      this.createPipelines(options.shaders ?? {});
      this.gridScan = new PrefixScan(device, this.gridBuffer, 0, this.tableSize + 1);
      this.colorHistScan = new PrefixScan(device, this.colorBuffer, this.colorHistOffset, MAX_COLORS * this.colorGroups + 1);
      if (plan) {
        this.staticBuffer = device.createBuffer({ label: 'statics', size: plan.staticWords * 4, usage: storageUsage() });
        this.passBuffer = device.createBuffer({ label: 'pass constants', size: plan.passEntries * PASS_STRIDE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        this.passEntries = plan.passEntries;
        this.passGroup = device.createBindGroup({ layout: this.layouts.pass, entries: [{ binding: 0, resource: { buffer: this.passBuffer, size: 16 } }] });
        this.passData = new ArrayBuffer(plan.passEntries * PASS_STRIDE);
        this.passU32 = new Uint32Array(this.passData);
        this.passF32 = new Float32Array(this.passData);
      }

      const order = options.spatialSort === false ? ref.bodies.map((_, i) => i) : mortonOrder(ref.bodies);
      this.refToGpu = new Int32Array(order.length);
      order.forEach((r, g) => (this.refToGpu[r] = g));
      const index = new Map<Rigid, number>(ref.bodies.map((b, i) => [b, this.refToGpu[i]]));
      const joints = ref.forces.filter((f): f is Joint | Spring => f instanceof Joint || f instanceof Spring);
      for (const f of ref.forces) {
        if (!(f instanceof IgnoreCollision)) continue;
        const a = index.get(f.bodyA!)!;
        const b = index.get(f.bodyB)!;
        this.noCollideTable.add(a, b, IGNORE_SLOT);
      }
      this.allocateJoints(plan ? plan.joints : Math.max(joints.length + 256, options.capacity?.joints ?? 0));
      for (const f of joints) this.writeJoint(this.jointCount++, f, index);
      const degree = new Int32Array(ref.bodies.length);
      const { pairs, touching } = estimatePairs(ref.bodies, degree);
      const refIndex = new Map<Rigid, number>(ref.bodies.map((b, i) => [b, i]));
      for (const f of joints) {
        if (f.bodyA) degree[refIndex.get(f.bodyA)!]++;
        degree[refIndex.get(f.bodyB)!]++;
      }
      let maxDegree = 0;
      ref.bodies.forEach((b, i) => {
        if (b.mass > 0) maxDegree = Math.max(maxDegree, degree[i]);
      });
      this.colorCap = Math.min(MAX_COLORS, Math.max(MIN_START_COLORS, maxDegree + 1 + COLOR_SPARE, options.capacity?.colors ?? 0));
      const least = options.capacity ?? {};
      if (plan) this.allocateContacts(plan.contacts, plan.pairs, plan.manifolds, true);
      else {
        this.allocateContacts(
          Math.max(8192, 4 * cap, MAX_MANIFOLD_POINTS * touching, least.contacts ?? 0),
          Math.max(4096, 4 * cap, 2 * pairs, least.pairs ?? 0),
          Math.max(4096, cap, START_HEADROOM * touching, least.manifolds ?? 0),
        );
      }
      this.writeBodies(0, order.map((r) => ref.bodies[r]));
    } catch (error) {
      this.destroy();
      throw error;
    }
    this.assembled = true;
  }

  private checkFixedScene(plan: FixedStoragePlan, ref: Solver, options: GpuSolverOptions): void {
    if (options.bodyBuffer && Math.floor(options.bodyBuffer.size / (BODY_FLOATS * 4)) !== plan.bodies) {
      throw new Error(`GpuSolver3D: a fixed plan's body buffer holds exactly ${plan.bodies} bodies, not ${Math.floor(options.bodyBuffer.size / (BODY_FLOATS * 4))}`);
    }
    if (options.bodyCapacity !== undefined && options.bodyCapacity !== plan.bodies) {
      throw new Error(`GpuSolver3D: bodyCapacity ${options.bodyCapacity} differs from the fixed plan's ${plan.bodies} bodies`);
    }
    if (ref.bodies.length > plan.bodies) throw new StorageCapacityError('bodies', ref.bodies.length, plan.bodies);
    if (ref.forces.some((f) => f instanceof IgnoreCollision)) {
      throw new Error('GpuSolver3D: a fixed plan budgets no IgnoreCollision pairs (only joints keep bodies apart)');
    }
    const joints = ref.forces.filter((f) => f instanceof Joint || f instanceof Spring).length;
    if (joints > plan.joints) throw new StorageCapacityError('joints', joints, plan.joints);
    if (!this.hulls) return;
    let need = 0;
    for (const shape of new Set(ref.bodies.map(hullOf))) if (shape) need += hullSize(shape);
    if (need > plan.hullVec4s) throw new StorageCapacityError('hullVec4s', need, plan.hullVec4s);
  }

  gpuIndex(i: number): number {
    return i < this.refToGpu.length ? this.refToGpu[i] : i;
  }

  private createLayouts() {
    const d = this.device;
    const layout = (label: string, types: GPUBufferBindingType[]) =>
      d.createBindGroupLayout({
        label,
        entries: types.map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })),
      });
    const R: GPUBufferBindingType = 'read-only-storage';
    const W: GPUBufferBindingType = 'storage';
    const U: GPUBufferBindingType = 'uniform';
    return {
      broad: layout('broadphase 3d', [U, R, W, W, W, R, R, R]),
      contacts: layout('contacts 3d', [U, R, R, W, R, W, R, W, W, ...(this.hulls ? [R] : [])]),
      topo: layout('topology 3d', [U, R, R, R, R, W, W, W, R]),
      solve: layout('solve 3d', [U, W, W, R, W, R, R, R, R]),
      integrate: d.createBindGroupLayout({
        label: 'integrate 3d',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: U } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: W } },
          { binding: BODY_AUX_BINDING, visibility: GPUShaderStage.COMPUTE, buffer: { type: R } },
        ],
      }),
      pass: d.createBindGroupLayout({
        label: 'pass',
        entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 16 } }],
      }),
      args: layout('args 3d', [U, R, R, W]),
      refs: layout('refs 3d', [U, W, W]),
    };
  }

  private createPipelines(shaders: NonNullable<GpuSolverOptions['shaders']>): void {
    const d = this.device;
    const make = (code: string, layouts: GPUBindGroupLayout[], entries: string[], module = d.createShaderModule({ code })) => {
      const layout = d.createPipelineLayout({ bindGroupLayouts: layouts });
      for (const entryPoint of entries) this.pipes[entryPoint] = d.createComputePipeline({ label: entryPoint, layout, compute: { module, entryPoint } });
      return module;
    };
    const L = this.layouts;
    if (this.sensorProof) {
      const types: GPUBufferBindingType[] = ['uniform', 'read-only-storage', 'read-only-storage', 'read-only-storage', 'read-only-storage', 'storage'];
      this.sensorLayout = d.createBindGroupLayout({
        label: 'sensor preparation',
        entries: types.map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })),
      });
      make(sensorPreparationWGSL, [this.sensorLayout], ['prepareSensors']);
    }
    make(broadphaseWGSL, [L.broad], ['beginFrame', 'gridCount', 'gridScatter', 'findPairs', 'findFixedLarge']);
    make(refsWGSL, [L.refs], ['updateRefs']);
    const contactEntries = ['hashInsert', 'narrowphase', ...(!shaders.contacts ? ['reuseManifolds'] : [])];
    make(shaders.contacts ?? (this.sensorProof ? sensorProofContactsWGSL : contactsWGSL), [L.contacts], contactEntries);
    this.contactShaders = { make: (code) => make(code, [L.contacts], contactEntries), custom: !!shaders.contacts };
    make(makeTopologyWGSL(PRELUDE_3D, TOPOLOGY_ACCESSORS_3D, `atomicStore(&counters[${C_TAIL_BODIES}u], atomicLoad(&color[params.colorHistOffset + MAX_COLORS * params.colorGroups]) - atomicLoad(&color[params.colorHistOffset + ${SPARSE_COLOR_START}u * params.colorGroups]));`, C_CLASHING_COLORS), [L.topo], [
      'degreeJoints', 'degreeContacts', 'fillJoints', 'fillContacts', 'sortAdjacency',
      'colorCompact', 'colorMark', 'colorRoundAB', 'colorRoundBA', 'colorCount', 'colorStarts', 'colorScatter',
    ]);
    const solveCode = shaders.solve ?? (this.sensorProof ? sensorProofSolveWGSL : solveBodyAuxWGSL);
    const integrate = !shaders.solve;
    const solveModule = make(solveCode, [L.solve, L.pass], ['warmStartJoints', ...(integrate ? [] : ['warmStartBodies']), 'primal', 'dual', 'updateVelocities', ...(!shaders.solve ? ['primalSparse'] : [])]);
    if (integrate) {
      make(solveCode, [L.integrate, L.pass], ['warmStartBodies'], solveModule);
      this.integrateGroup = d.createBindGroup({
        label: 'integrate 3d',
        layout: L.integrate,
        entries: [
          { binding: 0, resource: { buffer: this.paramsBuffer } },
          { binding: 1, resource: { buffer: this.bodyBuffer } },
          { binding: BODY_AUX_BINDING, resource: { buffer: this.auxBuffer } },
        ],
      });
    }
    make(makeArgsWGSL(PRELUDE_3D, { ...ARGS_ITEMS_3D, colors: `
      let sparse = (params.flags & FLAG_SPARSE_COLORS) != 0u;
      let n = colorThreads(color[params.colorStartOffset + c + 1u] - color[params.colorStartOffset + c]);
      let clashing = (counters[C_CLASHING_COLORS + (c >> 5u)] & (1u << (c & 31u))) != 0u;
      setArgs(IA_COLOR + 3u * c, select(n, 64u, clashing));
      if (c == 0u) {
        let total = color[params.colorStartOffset + max(params.colorCap, SPARSE_COLOR_START)] - color[params.colorStartOffset + SPARSE_COLOR_START];
        setArgs(${ARGS_WORDS}u, select(0u, 64u, sparse && total > 0u));
      }
    ` }), [L.args], ['argsPrev', 'argsPairs', 'argsContacts', 'argsColors']);
  }

  private assertCanAllocate(what: string): void {
    if (this.fixed && this.assembled) throw new Error(`GpuSolver3D: fixed storage cannot reallocate (${what})`);
  }

  private allocateJoints(capacity: number): void {
    this.assertCanAllocate('joints');
    const d = this.device;
    const joints = d.createBuffer({ label: 'joints 3d', size: Math.max(capacity, 1) * JOINT_FLOATS * 4, usage: storageUsage() });
    const infoBuffer = d.createBuffer({ label: 'joint info', size: Math.max(capacity, 1) * 16, usage: storageUsage() });
    if (this.jointBuffer) {
      const encoder = d.createCommandEncoder();
      encoder.copyBufferToBuffer(this.jointBuffer, 0, joints, 0, this.jointCapacity * JOINT_FLOATS * 4);
      encoder.copyBufferToBuffer(this.infoBuffer, 0, infoBuffer, 0, this.jointCapacity * 16);
      d.queue.submit([encoder.finish()]);
      this.jointBuffer.destroy();
      this.infoBuffer.destroy();
    }
    const info = new Int32Array(capacity * 4);
    info.set(this.info.subarray(0, Math.min(this.info.length, info.length)));
    this.info = info;
    this.jointBuffer = joints;
    this.infoBuffer = infoBuffer;
    this.jointCapacity = capacity;
    if (this.contactBuffers) this.rebuildBindings();
  }

  private allocateContacts(requestedContacts: number, requestedPairs: number, requestedManifolds: number, exact = false): void {
    this.assertCanAllocate('contacts');
    this.manifoldsValid = false;
    const d = this.device;
    const maxBinding = d.limits.maxStorageBufferBindingSize;
    const capacity = exact ? requestedContacts : Math.min(Math.ceil(requestedContacts), Math.floor(maxBinding / (CONTACT_WORDS * 4)));
    const pairCapacity = exact ? requestedPairs : Math.min(Math.ceil(requestedPairs), Math.floor(maxBinding / 8));
    const manifoldCapacity = exact ? requestedManifolds : Math.min(Math.ceil(requestedManifolds), pairCapacity, Math.floor(maxBinding / (MANIFOLD_WORDS * 4)));
    const old = { contacts: this.contactBuffers, manifolds: this.manifoldBuffers, contactCapacity: this.contactCapacity, manifoldCapacity: this.manifoldCapacity };
    for (const b of [this.pairBuffer, this.tableBuffer]) b?.destroy();
    this.contactCapacity = capacity;
    this.pairCapacity = pairCapacity;
    this.manifoldCapacity = manifoldCapacity;
    this.hashSize = pow2AtLeast(2 * manifoldCapacity);
    this.pairBuffer = d.createBuffer({ label: 'pairs', size: pairCapacity * 8, usage: storageUsage() });
    this.tableBuffer = d.createBuffer({ label: 'manifold hash', size: this.hashSize * 4, usage: storageUsage() });
    this.contactBuffers = [0, 1].map((i) =>
      d.createBuffer({ label: `contacts 3d ${i}`, size: capacity * CONTACT_WORDS * 4, usage: storageUsage() }),
    ) as [GPUBuffer, GPUBuffer];
    this.manifoldBuffers = [0, 1].map((i) =>
      d.createBuffer({ label: `manifolds 3d ${i}`, size: manifoldCapacity * MANIFOLD_WORDS * 4, usage: storageUsage() }),
    ) as [GPUBuffer, GPUBuffer];
    if (old.contacts) {
      const encoder = d.createCommandEncoder();
      const contactBytes = Math.min(old.contactCapacity, capacity) * CONTACT_WORDS * 4;
      const manifoldBytes = Math.min(old.manifoldCapacity, manifoldCapacity) * MANIFOLD_WORDS * 4;
      old.contacts.forEach((buffer, i) => encoder.copyBufferToBuffer(buffer, 0, this.contactBuffers[i], 0, contactBytes));
      old.manifolds.forEach((buffer, i) => encoder.copyBufferToBuffer(buffer, 0, this.manifoldBuffers[i], 0, manifoldBytes));
      d.queue.submit([encoder.finish()]);
      [...old.contacts, ...old.manifolds].forEach((buffer) => buffer.destroy());
    }
    this.rebuildBindings();
  }

  private rebuildBindings(): void {
    this.assertCanAllocate('bindings');
    const d = this.device;
    const cap = this.bodyCapacity;
    this.adjBuffer?.destroy();
    this.adjBuffer = d.createBuffer({ label: 'adjacency', size: (2 * cap + 1 + 2 * (this.jointCapacity + this.manifoldCapacity)) * 4, usage: storageUsage() });
    this.adjScan?.destroy();
    this.adjScan = new PrefixScan(d, this.adjBuffer, 0, (this.fixed ? cap : this.bodyCount) + 1);
    this.staticBuffer ??= d.createBuffer({ label: 'statics', size: 16, usage: storageUsage() });

    const group = (layout: GPUBindGroupLayout, buffers: GPUBuffer[]) =>
      d.createBindGroup({ layout, entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const P = this.paramsBuffer;
    const [c0, c1] = this.contactBuffers;
    const [m0, m1] = this.manifoldBuffers;
    const adj = this.adjBuffer;
    const T = this.tableBuffer;
    const C = this.counterBuffer;
    if (this.sensorLayout) this.sensorGroups = [0, 1].map(i => group(this.sensorLayout!, [P, this.bodyBuffer, this.auxBuffer, [m0, m1][i], C, [c0, c1][i]]));
    this.groups = {
      broad: group(this.layouts.broad, [P, this.bodyBuffer, this.gridBuffer, this.pairBuffer, C, this.staticBuffer, this.jointBuffer, this.filterBuffer]),
      contacts: [
        group(this.layouts.contacts, [P, this.bodyBuffer, this.pairBuffer, c0, c1, m0, m1, T, C, ...(this.hulls ? [this.hullBuffer] : [])]),
        group(this.layouts.contacts, [P, this.bodyBuffer, this.pairBuffer, c1, c0, m1, m0, T, C, ...(this.hulls ? [this.hullBuffer] : [])]),
      ],
      topo: [m0, m1].map((m, i) =>
        group(this.layouts.topo, [P, this.bodyBuffer, this.jointBuffer, this.infoBuffer, m, C, adj, this.colorBuffer, [c0, c1][i]]),
      ) as [GPUBindGroup, GPUBindGroup],
      solve: [0, 1].map((i) =>
        group(this.layouts.solve, [P, this.bodyBuffer, this.jointBuffer, this.infoBuffer, [c0, c1][i], adj, this.colorBuffer, C, [m0, m1][i]]),
      ) as [GPUBindGroup, GPUBindGroup],
      args: group(this.layouts.args, [P, this.counterBuffer, this.colorBuffer, this.argsBuffer]),
      refs: group(this.layouts.refs, [P, this.bodyBuffer, this.refBuffer]),
    };
  }

  private writeBodies(first: number, bodies: Rigid[], resetContacts = true): void {
    if (this.nativeSensors) for (const b of bodies) this.assertNativeShape(this.nativeShape(b));
    this.manifoldsValid = false;
    const f = new Float32Array(Math.max(bodies.length, 1) * BODY_FLOATS);
    bodies.forEach((b, k) => {
      const info = this.pack(b, f, k * BODY_FLOATS, this.bodies[first + k]?.hull);
      if (!resetContacts) f[k * BODY_FLOATS + B_INITIAL_POS + 3] = this.nativeSensors ? BODY_DIRTY | this.lifecycle[first + k] : 0;
      else this.lifecycle[first + k] = 0;
      if (this.bodies[first + k]?.radius !== info.radius || this.bodies[first + k]?.dynamic !== info.dynamic) this.radiiDirty = true;
      this.bodies[first + k] = info;
      if (this.nativeSensors) this.writeNativeFlag(first + k, false);
    });
    this.device.queue.writeBuffer(this.bodyBuffer, first * BODY_FLOATS * 4, f, 0, bodies.length * BODY_FLOATS);
  }

  patchBody(index: number, fields: ReadonlySet<BodyField>, body: Rigid, fixed = false, marker = true): void {
    const f = new Float32Array(BODY_FLOATS);
    const info = this.pack(body, f, 0, this.bodies[index]?.hull, this.bodies[index]);
    const write = (offset: number, count: number) => this.device.queue.writeBuffer(this.bodyBuffer, (index * BODY_FLOATS + offset) * 4, f, offset, count);
    if (fields.has('position')) {
      for (const offset of [B_POS, B_INITIAL_POS, B_INERTIAL_POS]) {
        f.set(body.positionLin, offset); write(offset, 3);
      }
    }
    if (fields.has('rotation')) {
      for (const offset of [B_ROT, B_INITIAL_ROT, B_INERTIAL_ROT]) {
        f.set(body.positionAng, offset); write(offset, 4);
      }
    }
    if (fields.has('velocity')) write(B_VEL, 3);
    if (fields.has('angularVelocity')) write(B_ANGVEL, 3);
    if (fixed) {
      write(B_SIZE + 3, 1); write(B_MOMENT, 3);
      this.bodies[index].dynamic = info.dynamic;
      this.bodies[index].mass = info.mass;
      this.bodies[index].moments = info.moments;
      this.radiiDirty = true;
      this.device.queue.writeBuffer(this.colorBuffer, index * 4, new Uint32Array([NO_COLOR]));
    }
    if (marker) {
      f[B_INITIAL_POS + 3] = BODY_DIRTY | this.lifecycle[index];
      write(B_INITIAL_POS + 3, 1);
    }
    this.manifoldsValid = false;
  }

  rewriteFixed(indices: ArrayLike<number>, positions: ArrayLike<number>, size: ArrayLike<number>, friction: number, rotations?: ArrayLike<number>): void {
    this.manifoldsValid = false;
    if (!indices.length) return;
    const template = new Float32Array(BODY_FLOATS);
    const box = {
      positionLin: [0, 0, 0],
      positionAng: [0, 0, 0, 1],
      initialLin: [0, 0, 0],
      initialAng: [0, 0, 0, 1],
      inertialLin: [0, 0, 0],
      inertialAng: [0, 0, 0, 1],
      velocityLin: [0, 0, 0],
      prevVelocityLin: [0, 0, 0],
      velocityAng: [0, 0, 0],
      size: [size[0], size[1], size[2]],
      mass: 0,
      moment: [0, 0, 0],
      friction,
      radius: Math.hypot(size[0] / 2, size[1] / 2, size[2] / 2),
    } as unknown as Rigid;
    const info = this.pack(box, template, 0);
    for (let k = 0; k < indices.length; ) {
      let e = k + 1;
      while (e < indices.length && indices[e] === indices[e - 1] + 1) e++;
      const f = new Float32Array((e - k) * BODY_FLOATS);
      for (let i = k; i < e; i++) {
        const o = (i - k) * BODY_FLOATS;
        f.set(template, o);
        for (let a = 0; a < 3; a++) f[o + B_POS + a] = positions[3 * i + a];
        if (rotations) for (let a = 0; a < 4; a++) f[o + B_ROT + a] = rotations[4 * i + a];
        this.lifecycle[indices[i]] = 0;
        if (this.nativeSensors) this.writeNativeFlag(indices[i], false);
        const was = this.bodies[indices[i]];
        if (was?.radius !== info.radius || was?.dynamic !== info.dynamic) this.radiiDirty = true;
        if (was?.hull) this.releaseHull(was.hull);
        this.bodies[indices[i]] = { ...info, size: [...info.size] as [number, number, number] };
      }
      this.device.queue.writeBuffer(this.bodyBuffer, indices[k] * BODY_FLOATS * 4, f);
      this.device.queue.writeBuffer(this.colorBuffer, indices[k] * 4, new Uint32Array(e - k).fill(NO_COLOR));
      k = e;
    }
  }

  private pack(b: Rigid, f: Float32Array, o: number, old?: HullShape, current?: BodyInfo): BodyInfo {
    {
      f.set(b.positionLin, o + B_POS);
      f[o + B_POS + 3] = b.friction;
      f.set(b.positionAng, o + B_ROT);
      f.set(b.size, o + B_SIZE);
      f[o + B_SIZE + 3] = b.mass;
      f.set(b.moment, o + B_MOMENT);
      f[o + B_MOMENT + 3] = b.radius;
      f.set(b.initialLin, o + B_INITIAL_POS);
      f[o + B_INITIAL_POS + 3] = 1;
      f.set(b.initialAng, o + B_INITIAL_ROT);
      f.set(b.inertialLin, o + B_INERTIAL_POS);
      f.set(b.inertialAng, o + B_INERTIAL_ROT);
      f.set(b.velocityLin, o + B_VEL);
      const up = this.params.up;
      f[o + B_VEL + 3] = b.prevVelocityLin[0] * up[0] + b.prevVelocityLin[1] * up[1] + b.prevVelocityLin[2] * up[2];
      f.set(b.velocityAng, o + B_ANGVEL);
      if (current) return { ...current, mass: Math.fround(b.mass), moments: Array.from(b.moment, Math.fround), dynamic: b.mass > 0 };
      const sphere = isSphere(b);
      const shape = this.hulls ? hullOf(b) : undefined;
      if (old && old !== shape) this.releaseHull(old);
      const hullAt = shape ? (old === shape ? this.hullSlots.get(shape)!.offset : this.acquireHull(shape)) : -1;
      f[o + B_ANGVEL + 3] = sphere ? SHAPE_SPHERE : hullAt >= 0 ? SHAPE_HULL + hullAt : isSail(b) ? SHAPE_SAIL : SHAPE_BOX;
      return { mass: Math.fround(b.mass), moments: Array.from(b.moment, Math.fround), nativeShape: this.nativeShape(b), sensorProofEligible: this.sensorProof && b.mass === 0 && !sphere && !hullOf(b) && !isSail(b) && [...b.velocityLin, ...b.velocityAng].every(v => v === 0), radius: b.radius, dynamic: b.mass > 0, sphere, size: [b.size[0], b.size[1], b.size[2]], hull: shape };
    }
  }

  private writeJoint(slot: number, f: Joint | Spring, index: Map<Rigid, number>): void {
    const o = new Float32Array(JOINT_FLOATS);
    const a = f.bodyA ? index.get(f.bodyA)! : -1;
    const b = index.get(f.bodyB)!;
    if (f instanceof Joint) {
      o.set(f.penaltyLin, J_PEN_LIN);
      o[J_PEN_LIN + 3] = finite(f.broken ? 0 : f.stiffnessLin);
      o.set(f.penaltyAng, J_PEN_ANG);
      o[J_PEN_ANG + 3] = finite(f.broken ? 0 : f.stiffnessAng);
      o.set(f.lambdaLin, J_LAM_LIN);
      o[J_LAM_LIN + 3] = f.fractureLinear ? -finite(f.fracture) : finite(f.fracture);
      o.set(f.lambdaAng, J_LAM_ANG);
      o[J_LAM_ANG + 3] = f.torqueArm;
      o.set(f.C0Lin, J_C0_LIN);
      o.set(f.C0Ang, J_C0_ANG);
      o[J_YIELD] = finite(f.yield);
      o[J_BREAK_BEND] = finite(f.breakBend);
      o.set(f.rest ?? [0, 0, 0, 1], J_REST);
      o.set(f.restStart ?? f.rest ?? [0, 0, 0, 1], J_REST_START);
      o.set(f.rA, J_RA);
      o.set(f.rB, J_RB);
    } else {
      o[J_PEN_LIN + 3] = f.stiffness;
      o.set(f.rA, J_RA);
      o[J_RA + 3] = f.rest;
      o.set(f.rB, J_RB);
    }
    this.info.set([f instanceof Joint ? T_JOINT : T_SPRING, a, b, 0], slot * 4);
    this.device.queue.writeBuffer(this.jointBuffer, slot * JOINT_FLOATS * 4, o);
    this.device.queue.writeBuffer(this.infoBuffer, slot * 16, this.info, slot * 4, 4);
    this.noCollide(a, b, slot);
  }

  private noCollide(a: number, b: number, slot: number): void {
    this.manifoldsValid = false;
    if (a < 0) return;
    this.noCollideTable.add(a, b, slot);
  }

  private uploadStatics(): void {
    if (this.radiiDirty) {
      const n = this.bodyCount;
      const radii = new Float64Array(n);
      for (let i = 0; i < n; i++) radii[i] = this.bodies[i].radius;
      const maxSmall = largestSmall(radii);
      let minLarge = Infinity;
      for (let i = 0; i < n; i++) if (radii[i] > maxSmall) minLarge = Math.min(minLarge, radii[i]);
      const threshold = minLarge === Infinity ? maxSmall * 1.5 : (maxSmall + minLarge) / 2;
      this.maxSmallRadius = threshold;
      this.cellSize = Math.max(2 * maxSmall * (1 + 1e-4), 1e-3);
      const moving = Float64Array.from(this.bodies.slice(0, n).filter(b => b.dynamic), b => b.radius);
      const target = moving.length ? Math.min(maxSmall, LARGE_FACTOR * largestSmall(moving)) : maxSmall;
      let fine = 0;
      for (let i = 0; i < n; i++) if (radii[i] <= target) fine = Math.max(fine, radii[i]);
      this.fineCellSize = this.cellSize;
      this.fineRadius = threshold;
      if (fine > 0 && fine * 2 < maxSmall) {
        let next = Infinity;
        for (let i = 0; i < n; i++) if (radii[i] > fine) next = Math.min(next, radii[i]);
        this.fineCellSize = Math.max(2 * fine * (1 + 1e-4), 1e-3);
        this.fineRadius = (fine + next) / 2;
      }
      this.coarseDynamic = this.fineCellSize < this.cellSize && this.bodies.slice(0, n).some(b => b.dynamic && b.radius > this.fineRadius && b.radius <= threshold);
      this.large = [];
      for (let i = 0; i < n; i++) if (this.bodies[i].radius > threshold) this.large.push(i);
      this.radiiDirty = false;
    }
    const entries = this.noCollideTable.flush();
    const { large } = this;
    this.largeCount = large.length;
    this.noCollideCount = entries.length;
    const data = new Uint32Array(Math.max(large.length + 3 * entries.length, 4));
    data.set(large, 0);
    entries.forEach((e, k) => data.set(e, large.length + 3 * k));
    if (this.staticBuffer!.size < data.byteLength) {
      if (this.fixed) throw new StorageCapacityError('statics', data.length, this.fixed.staticWords);
      this.staticBuffer!.destroy();
      this.staticBuffer = this.device.createBuffer({ label: 'statics', size: data.byteLength, usage: storageUsage() });
      this.rebuildBindings();
    }
    this.device.queue.writeBuffer(this.staticBuffer!, 0, data);
  }

  seedFrom(ref: Solver): void {
    if (this.refToGpu.some((g, i) => g !== i)) throw new Error('seedFrom needs spatialSort: false');
    const index = new Map<Rigid, number>(ref.bodies.map((b, i) => [b, i]));
    this.preflightHulls(ref.bodies.length, (k) => k, (k) => ref.bodies[k]);
    this.writeBodies(0, ref.bodies, false);
    let slot = 0;
    for (const f of ref.forces) if (f instanceof Joint || f instanceof Spring) this.writeJoint(slot++, f, index);
    if (slot !== this.jointCount) throw new Error('seedFrom: joints differ from the reference');

    const manifolds = ref.forces.filter((f): f is Manifold => f instanceof Manifold);
    const n = manifolds.reduce((sum, m) => sum + m.contacts.length, 0);
    if (n > this.contactCapacity || manifolds.length > this.manifoldCapacity) throw new Error('seedFrom: too many contacts');
    const cWords = new ArrayBuffer(Math.max(n, 1) * CONTACT_WORDS * 4);
    const cu = new Uint32Array(cWords);
    const cf = new Float32Array(cWords);
    const mWords = new ArrayBuffer(Math.max(manifolds.length, 1) * MANIFOLD_WORDS * 4);
    const mu = new Uint32Array(mWords);
    const mf = new Float32Array(mWords);
    let k = 0;
    manifolds.forEach((m, i) => {
      mu.set([index.get(m.bodyA!)!, index.get(m.bodyB)!, k, m.contacts.length], i * MANIFOLD_WORDS);
      mf.set([m.basis[0], m.basis[1], m.basis[2], m.friction], i * MANIFOLD_WORDS + M_GEO);
      for (const c of m.contacts) {
        const o = k++ * CONTACT_WORDS;
        cf.set(c.rA, o + K_RA);
        cu[o + K_RA + 3] = (c.feature >>> 0) | (c.stick ? STICK_BIT : 0);
        cf.set([...c.rB, c.C0[0]], o + K_RB);
        cf.set([...c.penalty, c.C0[1]], o + K_PEN);
        cf.set([...c.lambda, c.C0[2]], o + K_LAM);
      }
    });
    this.device.queue.writeBuffer(this.contactBuffers[1 - this.parity], 0, cWords);
    this.device.queue.writeBuffer(this.manifoldBuffers[1 - this.parity], 0, mWords);
    const counters = new Uint32Array(COUNTER_WORDS);
    counters[C_CONTACTS] = n;
    counters[C_MANIFOLDS] = manifolds.length;
    this.device.queue.writeBuffer(this.counterBuffer, 0, counters);
  }

  sequentialColors(): Uint32Array<ArrayBuffer> {
    const colors = new Uint32Array(this.bodyCount).fill(NO_COLOR);
    let next = 0;
    for (let i = this.bodyCount - 1; i >= 0; i--) if (this.bodies[i].dynamic && !(this.lifecycle[i] & BODY_DISABLED)) colors[i] = next++;
    if (next > MAX_COLORS) throw new Error(`sequentialColors: ${next} dynamic bodies, at most ${MAX_COLORS}`);
    return colors;
  }

  private acquireHull(shape: HullShape): number {
    const slot = this.hullSlots.get(shape);
    if (!slot && this.fixed) this.fixedHullFit(this.hullFree, this.hullTop, hullSize(shape));
    if (!this.hullShaders && !this.contactShaders.custom) {
      this.contactShaders.make(this.nativeSensors ? nativeSensorContactsHullWGSL : contactsHullWGSL);
      this.hullShaders = true;
    }
    if (slot) {
      slot.refs++;
      return slot.offset;
    }
    const size = hullSize(shape);
    let offset = -1;
    const free = hullBlock(this.hullFree, size);
    if (free >= 0) {
      const block = this.hullFree[free];
      offset = block.offset;
      if (block.size === size) this.hullFree.splice(free, 1);
      else Object.assign(block, { offset: block.offset + size, size: block.size - size });
    } else {
      offset = this.hullTop;
      this.hullTop += size;
      if (this.hullTop > this.hullCapacity) this.growHulls(this.hullTop);
    }
    if (offset + SHAPE_HULL >= 2 ** 24) throw new Error('hull buffer beyond 2^24 vec4s');
    this.device.queue.writeBuffer(this.hullBuffer, offset * 16, packHull(shape, offset));
    this.hullSlots.set(shape, { offset, size, refs: 1 });
    return offset;
  }

  private releaseHull(shape: HullShape): void {
    const slot = this.hullSlots.get(shape);
    if (!slot || --slot.refs > 0) return;
    this.hullSlots.delete(shape);
    this.hullFree = mergeFree(this.hullFree, { offset: slot.offset, size: slot.size });
  }

  canPinHull(shape: HullShape): boolean {
    if (!this.hulls) return false;
    if (this.hullSlots.has(shape)) return true;
    if (!this.fixed) return true;
    try {
      this.fixedHullFit(this.hullFree, this.hullTop, hullSize(shape));
      return true;
    } catch (error) {
      if (error instanceof StorageCapacityError) return false;
      throw error;
    }
  }

  pinHull(shape: HullShape): void {
    if (!this.hulls) throw new Error('GpuSolver3D.pinHull: hulls collide as boxes on this device (GpuSolver3D.hulls)');
    this.acquireHull(shape);
    this.hullPins.set(shape, (this.hullPins.get(shape) ?? 0) + 1);
  }

  unpinHull(shape: HullShape): void {
    const pins = this.hullPins.get(shape);
    if (!pins) throw new Error('GpuSolver3D.unpinHull: this shape is not pinned');
    if (pins > 1) this.hullPins.set(shape, pins - 1);
    else this.hullPins.delete(shape);
    this.releaseHull(shape);
  }

  private fixedHullFit(free: readonly HullBlock[], top: number, size: number): number {
    const block = hullBlock(free, size);
    const offset = block >= 0 ? free[block].offset : top;
    if (block < 0 && top + size > this.hullCapacity) {
      throw new StorageCapacityError('hullVec4s', size, Math.max(this.hullCapacity - top, ...free.map((b) => b.size)));
    }
    if (offset + SHAPE_HULL >= 2 ** 24) throw new StorageCapacityError('hullOffset', offset + SHAPE_HULL, 2 ** 24 - 1);
    return offset;
  }

  private preflightHulls(count: number, slot: (k: number) => number, body: (k: number) => Rigid): void {
    if (this.nativeSensors) for (let k = 0; k < count; k++) this.assertNativeShape(this.nativeShape(body(k)));
    if (!this.fixed || !this.hulls) return;
    let sim: { slots: Map<HullShape, HullSlot>; free: HullBlock[]; top: number; written: Map<number, HullShape | undefined> } | null = null;
    for (let k = 0; k < count; k++) {
      const index = slot(k);
      const shape = hullOf(body(k));
      const old = sim?.written.has(index) ? sim.written.get(index) : this.bodies[index]?.hull;
      if (old === shape) continue;
      sim ??= {
        slots: new Map([...this.hullSlots].map(([s, h]) => [s, { ...h }])),
        free: this.hullFree.map((b) => ({ ...b })),
        top: this.hullTop,
        written: new Map(),
      };
      sim.written.set(index, shape);
      const was = old && sim.slots.get(old);
      if (was && --was.refs <= 0) {
        sim.slots.delete(old);
        sim.free = mergeFree(sim.free, { offset: was.offset, size: was.size });
      }
      if (!shape) continue;
      const held = sim.slots.get(shape);
      if (held) {
        held.refs++;
        continue;
      }
      const size = hullSize(shape);
      const offset = this.fixedHullFit(sim.free, sim.top, size);
      const block = hullBlock(sim.free, size);
      if (block < 0) sim.top += size;
      else if (sim.free[block].size === size) sim.free.splice(block, 1);
      else Object.assign(sim.free[block], { offset: sim.free[block].offset + size, size: sim.free[block].size - size });
      sim.slots.set(shape, { offset, size, refs: 1 });
    }
  }

  private growHulls(needed: number): void {
    this.assertCanAllocate('hulls');
    let capacity = this.hullCapacity;
    while (capacity < needed) capacity *= 2;
    const buffer = this.device.createBuffer({ label: 'hulls', size: capacity * 16, usage: storageUsage() });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(this.hullBuffer, 0, buffer, 0, this.hullCapacity * 16);
    this.device.queue.submit([encoder.finish()]);
    this.hullBuffer.destroy();
    this.hullBuffer = buffer;
    this.hullCapacity = capacity;
    if (this.contactBuffers) this.rebuildBindings();
  }

  addBody(body: Rigid): number {
    return this.addBodies([body]);
  }

  addBodies(bodies: Rigid[]): number {
    const n = Math.min(bodies.length, this.bodyCapacity - this.bodyCount);
    if (n <= 0) return -1;
    const first = this.bodyCount;
    this.preflightHulls(n, (k) => first + k, (k) => bodies[k]);
    this.bodyCount += n;
    this.writeBodies(first, bodies.slice(0, n));
    this.device.queue.writeBuffer(this.colorBuffer, first * 4, new Uint32Array(n).fill(NO_COLOR));
    if (this.fixed) return first;
    this.adjScan!.destroy();
    this.adjScan = new PrefixScan(this.device, this.adjBuffer!, 0, this.bodyCount + 1);
    return first;
  }

  appendJoint(a: number, b: number, rA: ArrayLike<number>, rB: ArrayLike<number>, stiffnessLin: number, stiffnessAng: number): number {
    const fill = (o: Float32Array) => {
      freshJoint(o);
      o[J_PEN_LIN + 3] = finite(stiffnessLin);
      o[J_PEN_ANG + 3] = finite(stiffnessAng);
      o.set([rA[0], rA[1], rA[2]], J_RA);
      o.set([rB[0], rB[1], rB[2]], J_RB);
      const sa = a >= 0 ? this.bodies[a].size : [0, 0, 0];
      const sb = this.bodies[b].size;
      o[J_LAM_ANG + 3] = (sa[0] + sb[0]) ** 2 + (sa[1] + sb[1]) ** 2 + (sa[2] + sb[2]) ** 2;
    };
    if (this.fixed) {
      this.checkEndpoints('appendJoint', [{ a, b }]);
      return this.appendConstraints(1, (_, o) => {
        fill(o);
        return [T_JOINT, a, b];
      })[0];
    }
    const slot = this.jointCount;
    if (slot >= this.jointCapacity) this.allocateJoints(this.jointCapacity * 2);
    this.jointCount++;
    const o = new Float32Array(JOINT_FLOATS);
    fill(o);
    this.info.set([T_JOINT, a, b, 0], slot * 4);
    this.device.queue.writeBuffer(this.jointBuffer, slot * JOINT_FLOATS * 4, o);
    this.device.queue.writeBuffer(this.infoBuffer, slot * 16, this.info, slot * 4, 4);
    this.noCollide(a, b, slot);
    return slot;
  }

  appendWorldJoint(b: number, anchorWorld: ArrayLike<number>, anchorBody: ArrayLike<number>, policy: WorldAnchorPolicy = 'legacy'): number {
    if (this.destroyed) throw new Error('Solver is destroyed');
    checkWorldAnchorPolicy(policy);
    if (policy === 'inertial-hard' && !this.supportsNativeSensors) throw new Error('World-anchor policy requires built-in standard shaders');
    this.checkEndpoints('appendWorldJoint', [{ a: -1, b }]);
    const copy = (v: ArrayLike<number>): number[] => {
      if (v == null || v.length !== 3) throw new TypeError('appendWorldJoint: anchors need three finite f32 numbers');
      const out = [v[0], v[1], v[2]];
      if (!out.every(x => typeof x === 'number' && Number.isFinite(Math.fround(x)))) throw new TypeError('appendWorldJoint: anchors need three finite f32 numbers');
      return out;
    };
    const rA = copy(anchorWorld), rB = copy(anchorBody);
    const sb = this.bodies[b].size;
    const torqueArm = sb[0] ** 2 + sb[1] ** 2 + sb[2] ** 2;
    if (!Number.isFinite(Math.fround(torqueArm))) throw new RangeError('appendWorldJoint: torque arm must be finite as f32');
    if (this.fixed && !this.freeSlots.length && this.jointCount >= this.jointCapacity) throw new StorageCapacityError('joints', this.jointCount + 1, this.jointCapacity);
    if (policy === 'inertial-hard') {
      checkWorldAnchorCoordinates([0, 0, 0], rA, rB);
      worldAnchorFloor(this.bodies[b], this.params.dt, rB);
      this.prepareWorldAnchorPipeline();
    }
    const slot = this.appendConstraints(1, (_, o) => {
      freshJoint(o);
      o[J_PEN_LIN + 3] = BIG;
      o.set(rA, J_RA);
      o.set(rB, J_RB);
      o[J_LAM_ANG + 3] = torqueArm;
      return [T_JOINT, -1, b];
    }, policy === 'inertial-hard' ? WORLD_ANCHOR_INERTIAL_HARD : 0)[0];
    if (policy === 'inertial-hard') this.worldAnchorRows.set(slot, { b, local: rB });
    return slot;
  }

  appendJoints(joints: JointSpec[], fracture = Infinity, linear = false): number[] {
    const rests = joints.map((j) => (j.rest ? unitRotation(j.rest, 'appendJoints: rest') : null));
    const bodies = this.bodyCount;
    for (const [k, j] of joints.entries()) {
      for (const [end, index] of [['a', j.a], ['b', j.b]] as const) {
        if (!(Number.isInteger(index) && index >= 0 && index < bodies)) throw new Error(`appendJoints: spec ${k}: ${end} must be the index of a body in the solver (an integer below ${bodies}), not ${index}`);
      }
      const limit = j.fracture ?? fracture;
      if (!(limit >= 0)) throw new Error(`appendJoints: fracture is a force of at least 0 (a pull is limited with linear), not ${limit}`);
      if (j.rest && j.angular === 0) throw new Error('appendJoints: rest needs an angle lock to hold it: a ball joint (angular: 0) has none');
      if (j.breakBend !== undefined) {
        checkBreakBend(j.breakBend, 'appendJoints');
        if (j.breakBend < Infinity && !(j.yield !== undefined && j.yield < Infinity)) throw new Error('appendJoints: breakBend limits how far a plastic joint bends: it needs a yield');
      }
      if (j.yield === undefined) continue;
      if (!(j.yield >= 0)) throw new Error(`appendJoints: yield is a force of at least 0, not ${j.yield}`);
      if (j.angular !== undefined) throw new Error('appendJoints: yield needs a rigid angle lock (leave angular out): a ball joint has none to bend');
    }
    return this.appendConstraints(joints.length, (k, o) => {
      const spec = joints[k];
      const { a, b, rA, rB, angular } = spec;
      freshJoint(o);
      o[J_PEN_LIN + 3] = BIG;
      o[J_PEN_ANG + 3] = angular === undefined ? BIG : finite(angular);
      const limit = finite(spec.fracture ?? fracture);
      o[J_LAM_LIN + 3] = (spec.linear ?? linear) ? -limit : limit;
      if (spec.yield !== undefined) o[J_YIELD] = finite(spec.yield);
      if (spec.breakBend !== undefined) o[J_BREAK_BEND] = finite(spec.breakBend);
      const rest = rests[k];
      if (rest) {
        o.set(rest, J_REST);
        o.set(rest, J_REST_START);
      }
      o.set([rA[0], rA[1], rA[2]], J_RA);
      o.set([rB[0], rB[1], rB[2]], J_RB);
      const [sa, sb] = [this.bodies[a].size, this.bodies[b].size];
      o[J_LAM_ANG + 3] = (sa[0] + sb[0]) ** 2 + (sa[1] + sb[1]) ** 2 + (sa[2] + sb[2]) ** 2;
      return [T_JOINT, a, b];
    });
  }

  appendSprings(springs: { a: number; b: number; rA: ArrayLike<number>; rB: ArrayLike<number>; stiffness: number; rest: number }[]): number[] {
    if (this.fixed) this.checkEndpoints('appendSprings', springs);
    return this.appendConstraints(springs.length, (k, o) => {
      const { a, b, rA, rB, stiffness, rest } = springs[k];
      o[J_PEN_LIN + 3] = finite(stiffness);
      o.set([rA[0], rA[1], rA[2], rest], J_RA);
      o.set([rB[0], rB[1], rB[2]], J_RB);
      return [T_SPRING, a, b];
    });
  }

  private checkEndpoints(what: string, ends: readonly { a: number; b: number }[]): void {
    const body = (i: number) => Number.isInteger(i) && i >= 0 && i < this.bodyCount;
    for (const { a, b } of ends) {
      if (!(a === -1 || body(a)) || !body(b)) throw new Error(`${what}: bodies ${a} and ${b} are not both bodies in the solver (a may be -1, the world)`);
    }
  }

  private appendConstraints(n: number, fill: (k: number, record: Float32Array) => [number, number, number], metadata = 0): number[] {
    if (this.fixed && n > this.freeSlots.length + this.jointCapacity - this.jointCount) {
      throw new StorageCapacityError('joints', this.jointCount - this.freeSlots.length + n, this.jointCapacity);
    }
    const slots: number[] = [];
    if (this.freeSlots.length) {
      this.freeSlots.sort((x, y) => y - x);
      while (slots.length < n && this.freeSlots.length) slots.push(this.freeSlots.pop()!);
    }
    const fresh = n - slots.length;
    let capacity = this.jointCapacity;
    while (this.jointCount + fresh > capacity) capacity *= 2;
    if (capacity > this.jointCapacity) this.allocateJoints(capacity);
    for (let k = 0; k < fresh; k++) slots.push(this.jointCount++);
    const o = new Float32Array(n * JOINT_FLOATS);
    for (let k = 0; k < n; k++) {
      const [type, a, b] = fill(k, o.subarray(k * JOINT_FLOATS, (k + 1) * JOINT_FLOATS));
      this.info.set([type, a, b, metadata], slots[k] * 4);
      this.noCollide(a, b, slots[k]);
    }
    for (let k = 0; k < n; ) {
      let e = k + 1;
      while (e < n && slots[e] === slots[e - 1] + 1) e++;
      this.device.queue.writeBuffer(this.jointBuffer, slots[k] * JOINT_FLOATS * 4, o, k * JOINT_FLOATS, (e - k) * JOINT_FLOATS);
      this.device.queue.writeBuffer(this.infoBuffer, slots[k] * 16, this.info, slots[k] * 4, (e - k) * 4);
      k = e;
    }
    return slots;
  }

  releaseJoints(slots: ArrayLike<number>): void {
    this.manifoldsValid = false;
    const order = [...new Set(Array.from(slots))].filter((slot) => slot < this.jointCount && this.info[slot * 4] !== T_NONE).sort((x, y) => x - y);
    if (!order.length) return;
    for (const slot of order) {
      this.worldAnchorRows.delete(slot);
      this.info.set([T_NONE, -1, -1, 0], slot * 4);
      this.freeSlots.push(slot);
    }
    this.noCollideTable.release(order);
    let zeros = new Float32Array(0);
    for (let k = 0; k < order.length; ) {
      let e = k + 1;
      while (e < order.length && order[e] === order[e - 1] + 1) e++;
      if (zeros.length < (e - k) * JOINT_FLOATS) zeros = new Float32Array((e - k) * JOINT_FLOATS);
      this.device.queue.writeBuffer(this.jointBuffer, order[k] * JOINT_FLOATS * 4, zeros, 0, (e - k) * JOINT_FLOATS);
      this.device.queue.writeBuffer(this.infoBuffer, order[k] * 16, this.info, order[k] * 4, (e - k) * 4);
      k = e;
    }
  }

  rewriteBodies(indices: ArrayLike<number>, bodies: Rigid[]): void {
    this.preflightHulls(indices.length, (k) => indices[k], (k) => bodies[k]);
    for (let k = 0; k < indices.length; ) {
      let e = k + 1;
      while (e < indices.length && indices[e] === indices[e - 1] + 1) e++;
      this.writeBodies(indices[k], bodies.slice(k, e));
      this.device.queue.writeBuffer(this.colorBuffer, indices[k] * 4, new Uint32Array(e - k).fill(NO_COLOR));
      k = e;
    }
  }

  setFilters(indices: ArrayLike<number>, groups: ArrayLike<number>, collidesWith: ArrayLike<number>): void {
    this.manifoldsValid = false;
    for (let k = 0; k < indices.length; ) {
      let e = k + 1;
      while (e < indices.length && indices[e] === indices[e - 1] + 1) e++;
      const f = new Uint32Array(2 * (e - k));
      for (let i = k; i < e; i++) f.set([groups[i] >>> 0, collidesWith[i] >>> 0], 2 * (i - k));
      this.device.queue.writeBuffer(this.filterBuffer, indices[k] * 8, f);
      k = e;
    }
  }

  setBodyAux(indices: ArrayLike<number>, scales: ArrayLike<number>, linear?: ArrayLike<number>, angular?: ArrayLike<number>): void {
    if (this.customShaders || !this.integrateGroup) throw new Error('GpuSolver3D.setBodyAux: per-body gravity scale requires the built-in solve shaders');
    if (indices.length !== scales.length) throw new Error('GpuSolver3D.setBodyAux: one scale per index');
    if ((linear === undefined) !== (angular === undefined)) throw new Error('GpuSolver3D.setBodyAux: pass both damping rate arrays or neither');
    const rates = linear !== undefined && angular !== undefined;
    if (rates && (linear.length !== indices.length || angular.length !== indices.length)) throw new Error('GpuSolver3D.setBodyAux: one damping pair per index');
    const rate = (r: number) => typeof r === 'number' && Number.isFinite(Math.fround(r)) && r >= 0;
    for (let k = 0; k < indices.length; k++) {
      const i = indices[k];
      if (!Number.isInteger(i) || i < 0 || i >= this.bodyCapacity) throw new Error(`GpuSolver3D.setBodyAux: slot ${i} is outside the body capacity`);
      if (!Number.isFinite(Math.fround(scales[k]))) throw new Error('GpuSolver3D.setBodyAux: scales must be finite (as f32)');
      if (rates && !(rate(linear[k]) && rate(angular[k]))) throw new Error('GpuSolver3D.setBodyAux: damping rates must be finite (as f32) and at least 0');
    }
    const stride = BODY_AUX_FLOATS * 4;
    for (let k = 0; k < indices.length; ) {
      let e = k + 1;
      while (e < indices.length && indices[e] === indices[e - 1] + 1) e++;
      if (e - k === 1 && !rates) {
        this.device.queue.writeBuffer(this.auxBuffer, indices[k] * stride + A_GRAVITY_SCALE * 4, new Float32Array([scales[k]]));
      } else {
        const f = new Float32Array((e - k) * BODY_AUX_FLOATS);
        for (let i = k; i < e; i++) {
          const at = (i - k) * BODY_AUX_FLOATS;
          f.set(BODY_AUX_DEFAULT, at);
          if (this.sensorProof || this.nativeSensors) f[at + 3] = this.sensorFlags[indices[i]];
          f[at + A_GRAVITY_SCALE] = scales[i];
          if (rates) { f[at + A_LINEAR_DAMPING] = linear[i]; f[at + A_ANGULAR_DAMPING] = angular[i]; }
        }
        this.device.queue.writeBuffer(this.auxBuffer, indices[k] * stride, f);
      }
      k = e;
    }
  }

  private nativeShape(body: Rigid): BodyInfo['nativeShape'] {
    if (isSail(body)) return 'unsupported';
    if (hullOf(body)) return this.hulls ? 'hull' : 'unsupported';
    return isSphere(body) ? 'sphere' : 'box';
  }

  private assertNativeShape(shape: BodyInfo['nativeShape']): void {
    if (shape === 'unsupported') throw new Error('Native sensors require standard boxes, spheres or native hulls');
  }

  ensureNativeSensors(): void {
    if (this.destroyed) throw new Error('Solver is destroyed');
    if (this.sensorProof || this.customShaders || this.collisionBackend) throw new Error('Native sensors require built-in standard shaders, outside sensorProof');
    if (this.nativeSensors) return;
    for (const body of this.bodies) this.assertNativeShape(body.nativeShape);
    const d = this.device, L = this.layouts;
    const pipes: Record<string, GPUComputePipeline> = {};
    const make = (code: string, layouts: GPUBindGroupLayout[], entries: string[]) => {
      const module = d.createShaderModule({ code });
      const layout = d.createPipelineLayout({ bindGroupLayouts: layouts });
      for (const entryPoint of entries) pipes[entryPoint] = d.createComputePipeline({ label: entryPoint, layout, compute: { module, entryPoint } });
    };
    make(this.hullShaders ? nativeSensorContactsHullWGSL : nativeSensorContactsWGSL, [L.contacts], ['narrowphase']);
    make(nativeSensorSolveWGSL, [L.solve, L.pass], ['primal', 'dual', 'primalSparse']);
    const types: GPUBufferBindingType[] = ['uniform', 'read-only-storage', 'read-only-storage', 'read-only-storage', 'read-only-storage', 'storage'];
    const layout = d.createBindGroupLayout({ label: 'sensor preparation', entries: types.map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })) });
    make(sensorPreparationWGSL, [layout], ['prepareSensors']);
    const groups = [0, 1].map(i => d.createBindGroup({ layout, entries: [this.paramsBuffer, this.bodyBuffer, this.auxBuffer, this.manifoldBuffers[i], this.counterBuffer, this.contactBuffers[i]].map((buffer, binding) => ({ binding, resource: { buffer } })) }));
    const flags = new Uint8Array(this.bodyCapacity);
    Object.assign(this.pipes, pipes);
    this.sensorLayout = layout;
    this.sensorGroups = groups;
    this.sensorFlags = flags;
    this.nativeSensors = true;
    this.manifoldsValid = false;
  }

  private writeNativeFlag(index: number, flag: boolean): void {
    const value = Number(flag);
    if (this.sensorFlags[index] === value) return;
    this.sensorFlags[index] = value;
    this.device.queue.writeBuffer(this.auxBuffer, index * BODY_AUX_FLOATS * 4 + 12, new Float32Array([value]));
    this.device.queue.writeBuffer(this.bodyBuffer, (index * BODY_FLOATS + B_INITIAL_POS + 3) * 4, new Float32Array([BODY_DIRTY | this.lifecycle[index]]));
    this.manifoldsValid = false;
  }

  setNativeSensorFlags(indices: ArrayLike<number>, flags: ArrayLike<boolean>): void {
    if (this.destroyed) throw new Error('Solver is destroyed');
    if (this.sensorProof || this.customShaders || this.collisionBackend) throw new Error('Native sensors require built-in standard shaders, outside sensorProof');
    const slots = Array.from(indices), values = Array.from(flags);
    if (slots.length !== values.length) throw new Error('One sensor boolean per index');
    for (let k = 0; k < slots.length; k++) {
      const i = slots[k];
      if (!Number.isInteger(i) || i < 0 || i >= this.bodyCount || typeof values[k] !== 'boolean') throw new Error('Invalid sensor boolean/index');
      this.assertNativeShape(this.bodies[i].nativeShape);
    }
    const batch = new Map(slots.map((i, k) => [i, values[k]]));
    if (!this.nativeSensors && ![...batch.values()].some(Boolean)) return;
    this.ensureNativeSensors();
    for (const [i, flag] of batch) this.writeNativeFlag(i, flag);
  }

  setSensorFlags(indices: ArrayLike<number>, flags: ArrayLike<boolean>): void {
    if (this.destroyed) throw new Error('Solver is destroyed');
    if (!this.sensorProof || this.collisionBackend) throw new Error('setSensorFlags requires standard sensorProof mode');
    const slots = Array.from(indices);
    const values = Array.from(flags);
    if (slots.length !== values.length) throw new Error('One sensor boolean per index');
    for (let k = 0; k < slots.length; k++) {
      const i = slots[k];
      if (!Number.isInteger(i) || i < 0 || i >= this.bodyCount || typeof values[k] !== 'boolean') throw new Error('Invalid sensor boolean/index');
      if (values[k] && (this.bodies[i].dynamic || !this.bodies[i].sensorProofEligible)) throw new Error('sensorProof requires a stationary fixed box');
    }
    for (let k = 0; k < slots.length; k++) {
      const i = slots[k], value = Number(values[k]);
      if (this.sensorFlags[i] === value) continue;
      this.sensorFlags[i] = value;
      this.device.queue.writeBuffer(this.auxBuffer, i * BODY_AUX_FLOATS * 4 + 12, new Float32Array([value]));
      this.device.queue.writeBuffer(this.bodyBuffer, (i * BODY_FLOATS + B_INITIAL_POS + 3) * 4, new Float32Array([BODY_DIRTY | this.lifecycle[i]]));
      this.manifoldsValid = false;
    }
  }

  setWorldAnchor(slot: number, p: ArrayLike<number>): void {
    this.device.queue.writeBuffer(this.jointBuffer, (slot * JOINT_FLOATS + J_RA) * 4, new Float32Array([p[0], p[1], p[2]]));
  }

  disableConstraint(slot: number): void {
    this.manifoldsValid = false;
    this.device.queue.writeBuffer(this.jointBuffer, (slot * JOINT_FLOATS + J_PEN_LIN) * 4, new Float32Array(8));
    this.device.queue.writeBuffer(this.jointBuffer, (slot * JOINT_FLOATS + J_LAM_LIN) * 4, new Float32Array(3));
    this.device.queue.writeBuffer(this.jointBuffer, (slot * JOINT_FLOATS + J_LAM_ANG) * 4, new Float32Array(3));
  }

  profileNextStep(callback: (profile: StepProfile) => void): void {
    if (this.timing && !this.timingBusy) this.timingCallback = callback;
  }

  private writeParams(reuseManifolds = false): void {
    const p = this.params;
    if (!Number.isFinite(Math.fround(p.contactMargin)) || p.contactMargin < 0) throw new Error('Invalid contactMargin');
    const cap = this.bodyCapacity;
    const f = this.paramF32;
    const u = this.paramU32;
    f[0] = p.dt;
    f[1] = p.gravity;
    f[2] = p.betaLin;
    f[3] = p.betaAng;
    f[4] = p.gamma;
    f[5] = p.alpha;
    u[6] = (p.matchNearest ? FLAG_MATCH_NEAREST : 0) | (p.faceBias ? FLAG_FACE_BIAS : 0) | (!this.sensorProof && !this.nativeSensors && p.reuseContacts ? FLAG_REUSE_CONTACTS : 0) | (p.startAtRest ? FLAG_START_AT_REST : 0) | (p.massPenalty ? FLAG_MASS_PENALTY : 0) | (reuseManifolds ? FLAG_REUSE_MANIFOLDS : 0) | (this.useSparseColors ? FLAG_SPARSE_COLORS : 0);
    u[7] = this.bodyCount;
    u[8] = this.jointCount;
    u[9] = this.colorCap;
    f[10] = this.cellSize;
    u[11] = this.tableSize - 1;
    f[12] = this.maxSmallRadius;
    u[13] = this.largeCount;
    u[14] = this.noCollideCount;
    u[15] = this.pairCapacity;
    u[16] = this.contactCapacity;
    u[17] = this.hashSize - 1;
    u[18] = cap + 1;
    u[19] = 2 * cap + 1;
    u[20] = this.tableSize + 1;
    u[21] = 2 * this.tableSize + 1;
    u[22] = 2 * this.tableSize + 1 + cap;
    u[23] = cap;
    u[24] = this.colorHistOffset;
    u[25] = 2 * cap;
    u[26] = this.colorGroups;
    u[27] = 2 * cap + 65;
    u[28] = this.colorRounds;
    u[29] = this.manifoldCapacity;
    u[30] = this.stepCount;
    u[31] = log2(this.primalLanes[0]) | (log2(this.primalLanes[1]) << 8) | (log2(this.primalLanes[2]) << 16);
    f[32] = p.windSpeed * Math.cos(p.windAngle);
    f[33] = p.windSpeed * Math.sin(p.windAngle);
    f[34] = 0;
    f[35] = p.windPressure;
    f[36] = p.windGust;
    f[37] = p.contactMargin;
    f[40] = p.up[0];
    f[41] = p.up[1];
    f[42] = p.up[2];
    f[43] = 0;
    f[44] = this.fineCellSize;
    f[45] = this.fineRadius;
    f[46] = Number(this.coarseDynamic);
    f[47] = 0;
    this.device.queue.writeBuffer(this.paramsBuffer, 0, this.paramData);
  }

  private writePassConstants(alpha: number): void {
    const entries = this.colorCap + 1;
    if (entries > this.passEntries || !this.passGroup) {
      this.assertCanAllocate('pass constants');
      this.passBuffer?.destroy();
      this.passBuffer = this.device.createBuffer({ label: 'pass constants', size: entries * PASS_STRIDE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.passEntries = entries;
      this.passAlpha = NaN;
      this.passGroup = this.device.createBindGroup({ layout: this.layouts.pass, entries: [{ binding: 0, resource: { buffer: this.passBuffer, size: 16 } }] });
    }
    if (this.passAlpha === alpha) return;
    const bytes = this.passEntries * PASS_STRIDE;
    if (bytes > this.passData.byteLength) {
      this.passData = new ArrayBuffer(bytes);
      this.passU32 = new Uint32Array(this.passData);
      this.passF32 = new Float32Array(this.passData);
    }
    const u32 = this.passU32;
    const f32 = this.passF32;
    for (let col = 0; col < this.passEntries; col++) {
      const w = (col * PASS_STRIDE) / 4;
      u32[w] = col;
      f32[w + 1] = alpha;
    }
    this.device.queue.writeBuffer(this.passBuffer!, 0, this.passData, 0, bytes);
    this.passAlpha = alpha;
  }

  reserveCollisionCapacity(points: number): void {
    const limit=Math.min(this.device.limits.maxBufferSize,this.device.limits.maxStorageBufferBindingSize);
    if(!Number.isSafeInteger(points)||points<1||points*CONTACT_WORDS*4>limit) throw new Error('Invalid collision capacity');
    if (this.fixed) {
      if (points > this.contactCapacity) throw new StorageCapacityError('contacts', points, this.contactCapacity);
      if (points > this.manifoldCapacity) throw new StorageCapacityError('manifolds', points, this.manifoldCapacity);
      return;
    }
    if(points>this.contactCapacity||points>this.manifoldCapacity) {
      this.allocateContacts(Math.max(points,this.contactCapacity),Math.max(points,this.pairCapacity),Math.max(points,this.manifoldCapacity));
    }
  }

  assertBackendSwitchAllowed(): void {
    if (this.sensorProof) throw new Error('sensorProof refuses collision backends');
    if (this.nativeSensors) throw new Error('Native sensors refuse collision backends');
    if (this.fixed) throw new Error('Fixed storage: collision backends are not available (a fixed solver keeps the standard narrowphase; use adaptive storage for SDF collisions)');
    if (this.lifecycle.some(bits => bits !== 0) || this.lifecyclePending?.()) throw new Error('Submit an enabled standard step before switching collision backends: pending body lifecycle state');
  }

  setLifecycle(index: number, bits: number): void {
    if (!Number.isInteger(index) || index < 0 || index >= this.bodyCount || !Number.isInteger(bits) || bits < 0 || bits > 6 || (bits & ~(BODY_DISABLED | BODY_COLD)) !== 0) throw new Error('Invalid body lifecycle flags/index');
    if (this.collisionBackend || this.customShaders) throw new Error('Body lifecycle requires built-in standard shaders');
    this.lifecycle[index] = bits;
    this.device.queue.writeBuffer(this.bodyBuffer, (index * BODY_FLOATS + B_INITIAL_POS + 3) * 4, new Float32Array([BODY_DIRTY | bits]));
    this.device.queue.writeBuffer(this.colorBuffer, index * 4, new Uint32Array([NO_COLOR]));
    this.manifoldsValid = false;
  }

  setCollisionBackend(backend: GpuCollisionBackend3D | null): void {
    if (this.destroyed) throw new Error('Solver is destroyed');
    if (backend === this.collisionBackend) return;
    this.assertBackendSwitchAllowed();
    backend?.prepare(this);
    this.collisionBackend?.destroy();
    this.collisionBackend = backend;
    this.manifoldsValid = false;
    const encoder = this.device.createCommandEncoder();
    encoder.clearBuffer(this.counterBuffer);
    this.device.queue.submit([encoder.finish()]);
  }

  private setPass(pass: GPUComputePassEncoder, entry: number): void {
    this.passOffset[0] = entry * PASS_STRIDE;
    pass.setBindGroup(1, this.passGroup!, this.passOffset, 0, 1);
  }

  private run(pass: GPUComputePassEncoder, name: string, group: GPUBindGroup, x: number): void {
    if (x <= 0) return;
    pass.setPipeline(this.pipes[name]);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(x);
  }

  private runIndirect(pass: GPUComputePassEncoder, name: string, group: GPUBindGroup, argsWord: number): void {
    pass.setPipeline(this.pipes[name]);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroupsIndirect(this.argsBuffer, argsWord * 4);
  }

  step(options: GpuStepOptions = {}): void {
    if (this.destroyed) throw new Error('Solver is destroyed');
    let liveWorldAnchors = false;
    for (const { b, local } of this.worldAnchorRows.values()) {
      worldAnchorFloor(this.bodies[b], this.params.dt, local);
      if (this.bodies[b].dynamic && !(this.lifecycle[b] & BODY_DISABLED)) liveWorldAnchors = true;
    }
    this.collisionBackend?.prepare(this);
    const reuseManifolds = !this.sensorProof && !this.nativeSensors && !this.collisionBackend && !!options.reuseManifolds && this.manifoldsValid && !!this.pipes.reuseManifolds;
    if (this.radiiDirty || this.noCollideTable.dirty) this.uploadStatics();
    const p = this.params;
    if (this.fixedColors) {
      const colors = this.fixedColors.map((color, index) => (this.lifecycle[index] & BODY_DISABLED) ? NO_COLOR : color);
      this.device.queue.writeBuffer(this.colorBuffer, 0, colors);
      this.colorCap = Math.max(1, ...colors.map((c) => (c === NO_COLOR ? 0 : c + 1)));
    }
    let active = 0;
    this.useSparseColors = false;
    if (this.fuseSparseColors && this.pipes.primalSparse && this.colorCap > SPARSE_COLOR_START) {
      for (let i = 0; i < this.bodyCount && active <= 1024; i++) if (this.bodies[i].dynamic && !(this.lifecycle[i] & BODY_DISABLED)) active++;
      let tail = this.tailBodies;
      if (this.fixedColors) {
        tail = 0;
        for (let i = 0; i < this.bodyCount; i++) {
          if (this.bodies[i].dynamic && !(this.lifecycle[i] & BODY_DISABLED) && this.fixedColors[i] !== NO_COLOR && this.fixedColors[i] >= SPARSE_COLOR_START) tail++;
        }
      }
      this.useSparseColors = active <= 128 || (active <= 1024 && tail <= 128);
    }
    this.stepCount++;
    this.writeParams(reuseManifolds);
    this.writePassConstants(p.alpha);

    const cur = this.parity;
    const cap = this.bodyCapacity;
    const N = this.bodyCount;
    const J = this.jointCount;
    const encoder = this.device.createCommandEncoder({ label: 'avbd3d step' });
    if (!reuseManifolds) {
      encoder.clearBuffer(this.gridBuffer, 0, (2 * this.tableSize + 1) * 4);
      encoder.clearBuffer(this.tableBuffer);
    }
    encoder.clearBuffer(this.adjBuffer!, 0, (2 * cap + 1) * 4);

    const timed = this.timingCallback !== null && this.timing !== null;
    let pass!: GPUComputePassEncoder;
    let phase = 0;
    const split = timed || this.splitPasses;
    const beginPhase = () => {
      if (pass && !split) return;
      pass?.end();
      pass = encoder.beginComputePass({
        label: split ? PHASES[phase] : 'avbd3d step',
        timestampWrites: timed ? { querySet: this.timing!.querySet, beginningOfPassWriteIndex: 2 * phase, endOfPassWriteIndex: 2 * phase + 1 } : undefined,
      });
      phase++;
    };
    const G = this.groups;

    beginPhase();
    this.run(pass, 'beginFrame', G.broad, 1);
    if (this.collisionBackend) {
      this.collisionBackend.encode(pass, {
        bodies: this.bodyBuffer, params: this.paramsBuffer, counters: this.counterBuffer,
        statics: this.staticBuffer!, joints: this.jointBuffer, filters: this.filterBuffer,
        contacts: this.contactBuffers[cur], previousContacts: this.contactBuffers[1-cur],
        manifolds: this.manifoldBuffers[cur],
      });
    } else {
      if (!this.sensorProof && !this.nativeSensors && p.reuseContacts) this.run(pass, 'updateRefs', G.refs, groups(N));
      this.run(pass, 'argsPrev', G.args, 1);
      if (reuseManifolds) {
        this.runIndirect(pass, 'reuseManifolds', G.contacts[cur], IA_PREV);
      } else {
        this.runIndirect(pass, 'hashInsert', G.contacts[cur], IA_PREV);
        this.run(pass, 'gridCount', G.broad, groups(N));
        this.gridScan.encode(pass);
        this.run(pass, 'gridScatter', G.broad, groups(N));
        this.run(pass, 'findPairs', G.broad, groups(N));
        if (this.coarseDynamic || this.large.some(i => this.bodies[i]?.dynamic)) this.run(pass, 'findFixedLarge', G.broad, groups(N));
        this.run(pass, 'argsPairs', G.args, 1);
        this.runIndirect(pass, 'narrowphase', G.contacts[cur], IA_PAIRS);
      }
    }
    this.run(pass, 'argsContacts', G.args, 1);
    if (this.sensorProof || this.nativeSensors) this.runIndirect(pass, 'prepareSensors', this.sensorGroups[cur], IA_CONTACTS);

    beginPhase();
    this.run(pass, 'degreeJoints', G.topo[cur], groups(J));
    this.runIndirect(pass, 'degreeContacts', G.topo[cur], IA_CONTACTS);
    this.adjScan!.encode(pass);
    this.run(pass, 'fillJoints', G.topo[cur], groups(J));
    this.runIndirect(pass, 'fillContacts', G.topo[cur], IA_CONTACTS);
    this.run(pass, 'sortAdjacency', G.topo[cur], groups(N));

    beginPhase();
    if (!this.fixedColors) {
      this.run(pass, 'colorCompact', G.topo[cur], groups(N));
      this.run(pass, 'colorMark', G.topo[cur], groups(N));
      for (let r = 0; r < this.colorRounds; r++) this.run(pass, r % 2 === 0 ? 'colorRoundAB' : 'colorRoundBA', G.topo[cur], groups(N));
    }
    this.run(pass, 'colorCount', G.topo[cur], this.colorGroups);
    this.colorHistScan.encode(pass);
    this.run(pass, 'colorStarts', G.topo[cur], 1);
    this.run(pass, 'colorScatter', G.topo[cur], this.colorGroups);
    this.run(pass, 'argsColors', G.args, 1);

    beginPhase();
    pass.setBindGroup(0, G.solve[cur]);
    this.setPass(pass, 0);
    if (J > 0) {
      pass.setPipeline(this.pipes.warmStartJoints);
      pass.dispatchWorkgroups(groups(J));
    }
    if (liveWorldAnchors) {
      pass.setPipeline(this.worldAnchorPipeline!);
      pass.dispatchWorkgroups(groups(J));
    }
    pass.setPipeline(this.pipes.warmStartBodies);
    if (this.integrateGroup) pass.setBindGroup(0, this.integrateGroup);
    this.setPass(pass, 0);
    pass.dispatchWorkgroups(groups(N));
    pass.setBindGroup(0, G.solve[cur]);
    this.setPass(pass, 0);
    for (let it = 0; it < p.iterations; it++) {
      pass.setPipeline(this.pipes.primal);
      for (let col = 0; col < (this.useSparseColors ? SPARSE_COLOR_START : this.colorCap); col++) {
        this.setPass(pass, col);
        pass.dispatchWorkgroupsIndirect(this.argsBuffer, (IA_COLOR + 3 * col) * 4);
      }
      if (this.useSparseColors) {
        pass.setPipeline(this.pipes.primalSparse);
        pass.dispatchWorkgroupsIndirect(this.argsBuffer, ARGS_WORDS * 4);
      }
      this.setPass(pass, this.colorCap);
      pass.setPipeline(this.pipes.dual);
      pass.dispatchWorkgroupsIndirect(this.argsBuffer, IA_CONSTRAINTS * 4);
    }
    pass.setPipeline(this.pipes.updateVelocities);
    pass.dispatchWorkgroups(groups(N));
    pass.end();

    const stamps = 2 * PHASES.length;
    if (timed) {
      const { querySet, resolve, read } = this.timing!;
      encoder.resolveQuerySet(querySet, 0, stamps, resolve, 0);
      encoder.copyBufferToBuffer(resolve, 0, read, 0, stamps * 8);
    }
    this.device.queue.submit([encoder.finish()]);
    this.parity = 1 - cur;
    this.manifoldsValid = true;

    if (timed) {
      const callback = this.timingCallback!;
      this.timingCallback = null;
      this.timingBusy = true;
      const read = this.timing!.read;
      read.mapAsync(GPUMapMode.READ).then(() => {
        const t = new BigUint64Array(read.getMappedRange()).slice();
        read.unmap();
        this.timingBusy = false;
        if (this.destroyed) return this.releaseTiming();
        const ms = (a: number, b: number) => Number(t[b] - t[a]) / 1e6;
        const profile = { total: ms(0, stamps - 1) } as StepProfile;
        PHASES.forEach((name, i) => (profile[name] = ms(2 * i, 2 * i + 1)));
        callback(profile);
      }, () => {
        this.timingBusy = false;
        if (this.destroyed) this.releaseTiming();
      });
    }
  }

  async readBodies(): Promise<Float32Array> {
    return new Float32Array(await this.read(this.bodyBuffer, this.bodyCount * BODY_FLOATS * 4));
  }

  async readJoints(): Promise<Float32Array> {
    return new Float32Array(await this.read(this.jointBuffer, this.jointCount * JOINT_FLOATS * 4));
  }

  async readCounters(): Promise<GpuCounters3D> {
    const c = new Uint32Array(await this.read(this.counterBuffer, COUNTER_WORDS * 4));
    return { tailBodies: c[C_TAIL_BODIES], pairs: c[C_PAIRS], contacts: c[C_CONTACTS], manifolds: c[C_MANIFOLDS], overflow: c[C_OVERFLOW], clashes: c[C_CLASHES], colors: c[C_NUM_COLORS] };
  }

  async readContactList(): Promise<GpuContact[]> {
    const counters = await this.readCounters();
    const pairs = Math.min(counters.manifolds, this.manifoldCapacity);
    const points = Math.min(counters.contacts, this.contactCapacity);
    const last = 1 - this.parity;
    const [mw, cw] = await Promise.all([
      this.read(this.manifoldBuffers[last], pairs * MANIFOLD_WORDS * 4),
      this.read(this.contactBuffers[last], points * CONTACT_WORDS * 4),
    ]);
    const mu = new Uint32Array(mw);
    const mf = new Float32Array(mw);
    const cu = new Uint32Array(cw);
    const cf = new Float32Array(cw);
    const out: GpuContact[] = [];
    for (let m = 0; m < pairs; m++) {
      const o = m * MANIFOLD_WORDS;
      const normal = [...mf.subarray(o + M_GEO, o + M_GEO + 3)];
      for (let c = mu[o + 2]; c < mu[o + 2] + (mu[o + 3] & 15); c++) {
        const k = c * CONTACT_WORDS;
        const key = cu[k + K_RA + 3];
        out.push({
          a: mu[o],
          b: mu[o + 1],
          feature: (key & ~(STICK_BIT | SDF_ROLLING_BIT | ((this.sensorProof || this.nativeSensors) && !this.collisionBackend ? STANDARD_SENSOR_BIT : 0))) >>> 0,
          stick: (key & STICK_BIT) !== 0,
          rolling: (key & SDF_ROLLING_BIT) !== 0,
          rA: [...cf.subarray(k + K_RA, k + K_RA + 3)],
          rB: [...cf.subarray(k + K_RB, k + K_RB + 3)],
          pen: [...cf.subarray(k + K_PEN, k + K_PEN + 3)],
          lam: [...cf.subarray(k + K_LAM, k + K_LAM + 3)],
          normal,
        });
      }
    }
    return out;
  }

  async readPairs(): Promise<Uint32Array> {
    const { pairs } = await this.readCounters();
    return new Uint32Array(await this.read(this.pairBuffer, Math.min(pairs, this.pairCapacity) * 8));
  }

  jointInfo(): Int32Array {
    return this.info.subarray(0, this.jointCount * 4);
  }

  adapt(counters: GpuCounters3D): void {
    this.adaptColors(counters);
    if (this.fixedColors || this.fixed) return;
    const want = (demand: number, capacity: number, bit: number) =>
      (counters.overflow & bit) !== 0 || demand > GROW_AT * capacity ? Math.max(GROW_TO * demand, 1.25 * capacity) : capacity;
    const contacts = want(counters.contacts, this.contactCapacity, 2);
    const pairs = want(counters.pairs, this.pairCapacity, 1);
    const manifolds = want(counters.manifolds, this.manifoldCapacity, 4);
    if (this.capacityCanGrow(contacts, pairs, manifolds)) this.allocateContacts(contacts, pairs, manifolds);
  }

  adaptColors(counters: GpuCounters3D): void {
    this.tailBodies = counters.tailBodies ?? Infinity;
    if (this.fixedColors) return;
    const used = counters.colors;
    if (counters.clashes > 0) this.colorRounds = Math.min(32, this.colorRounds * 2);
    if (counters.clashes > 0 || this.colorCap - used < 2) {
      this.colorCap = Math.min(MAX_COLORS, Math.max(used + COLOR_SPARE + 2, this.colorCap + 4));
      this.shrinkVotes = 0;
    } else if (used + COLOR_SPARE + 2 < this.colorCap || this.colorRounds > 4) {
      if (++this.shrinkVotes >= 3) {
        this.colorCap = Math.min(MAX_COLORS, used + COLOR_SPARE);
        this.colorRounds = Math.max(4, this.colorRounds - 4);
        this.shrinkVotes = 0;
      }
    } else {
      this.shrinkVotes = 0;
    }
  }

  private capacityCanGrow(contacts: number, pairs: number, manifolds: number): boolean {
    const maxBinding = this.device.limits.maxStorageBufferBindingSize;
    return (
      Math.min(contacts, maxBinding / (CONTACT_WORDS * 4)) > this.contactCapacity ||
      Math.min(pairs, maxBinding / 8) > this.pairCapacity ||
      Math.min(manifolds, pairs, maxBinding / (MANIFOLD_WORDS * 4)) > this.manifoldCapacity
    );
  }

  private async read(buffer: GPUBuffer, size: number): Promise<ArrayBuffer> {
    if (size === 0) return new ArrayBuffer(0);
    const staging = this.device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, staging, 0, size);
    this.device.queue.submit([encoder.finish()]);
    try {
      await staging.mapAsync(GPUMapMode.READ);
      return staging.getMappedRange().slice(0);
    } finally {
      staging.destroy();
    }
  }

  private releaseTiming(): void {
    this.timing?.resolve.destroy();
    this.timing?.read.destroy();
    this.timing?.querySet.destroy();
  }

  destroy(): void {
    this.worldAnchorRows.clear();
    this.worldAnchorPipeline = null;
    this.collisionBackend?.destroy();
    this.collisionBackend = null;
    if (this.ownsBodyBuffer) this.bodyBuffer.destroy();
    const buffers = [
      this.jointBuffer, this.infoBuffer, ...(this.contactBuffers ?? []), ...(this.manifoldBuffers ?? []), this.pairBuffer, this.tableBuffer, this.gridBuffer, this.staticBuffer,
      this.counterBuffer, this.argsBuffer, this.adjBuffer, this.colorBuffer, this.paramsBuffer, this.refBuffer, this.hullBuffer, this.passBuffer, this.filterBuffer,
      this.auxBuffer,
    ];
    for (const b of buffers) b?.destroy();
    this.destroyed = true;
    if (!this.timingBusy) this.releaseTiming();
    this.gridScan?.destroy();
    this.colorHistScan?.destroy();
    this.adjScan?.destroy();
  }
}
