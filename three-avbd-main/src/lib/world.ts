import { checkWorldAnchorPolicy, checkWorldAnchorCoordinates, worldAnchorFloor, type WorldAnchorPolicy } from '../avbd3d/gpu/world-anchor-policy.ts';
import type { SdfBroadphaseOptions } from '../avbd3d/gpu/sdf-broadphase.ts';
import type { SdfCollisionBridge } from '../avbd3d/gpu/sdf-bridge.ts';

import * as THREE from 'three/webgpu';
import { releaseStorageAttribute } from './storage.ts';
import { bodyFields, copyBodyPatch, observedField, assignBodyPatch, type BodyField, type BodyPatch } from './body-commands.ts';
import { checkBodyMaterial, checkBodySize, checkDamping, checkDelta, checkDt, checkEffectiveDamping, checkEffectiveGravity, checkGravity, checkGravityScale, checkIterations, checkMaxSubsteps, checkRadius, checkSensor, type BodyDamping, type DampingOptions } from './world-validation.ts';
import { deviceCapabilities, worldCapabilities, checkRequiredHulls, type WorldCapabilities } from './capabilities.ts';
import { BodyReset } from '../avbd3d/gpu/body-reset.ts';
import { BodyDisabledError, BodyLifecycleError, UnsupportedLifecycleError, checkEnabled, resetBodyPatch } from './lifecycle.ts';
import { BodyMover } from '../avbd3d/gpu/body-mover.ts';
import { B_ANGVEL, B_POS, B_ROT, B_VEL, BODY_FLOATS, BODY_DISABLED, BODY_COLD } from '../avbd3d/gpu/layout.ts';
import { decodeJoint, type JointState } from '../avbd3d/gpu/joints.ts';
import { checkBreakBend, GpuSolver3D, gpuParams3D, unitRotation, type GpuCounters3D, type GpuStepOptions } from '../avbd3d/gpu/solver.ts';
import { Rigid } from '../avbd3d/ref/body.ts';
import { Solver } from '../avbd3d/ref/solver.ts';
import { convexHull, hull, type HullShape, sphere } from '../avbd3d/shapes.ts';
import { BodyIds, RetiredBodies, assertOwner, sameReadStep, orderedEvents } from './identity.ts';
import { BEGIN, ContactWatch } from './contacts.ts';
import { addImpulse, noPush, Pusher, type Pushes } from './push.ts';
import { type Ray, Raycaster } from './raycast.ts';
import { resolveFixedStorage, StorageCapacityError, type FixedStoragePlan, type WorldStorageOptions } from './storage-budget.ts';
import { AnalyticField, type Field } from '../avbd3d/ref/sdf/shapes.ts';
import { snapshotSdfField } from '../avbd3d/gpu/sdf-snapshot.ts';
import type { CollisionParams } from '../avbd3d/ref/sdf/manifold.ts';

export type Vec3 = [number, number, number];
export type Quat = [number, number, number, number];

export interface SdfBodyBinding { body: Body; field: Field; scale?: number; rotation?: Quat }
export type StepOptions = GpuStepOptions;

export interface WorldOptions {
  renderer?: THREE.WebGPURenderer;
  device?: GPUDevice;
  maxBodies: number;
  requireHulls?: boolean;
  gravity?: Vec3;
  dt?: number;
  iterations?: number;
  maxContactPairs?: number;
  maxContactEvents?: number;
  storage?: WorldStorageOptions;
}

export interface BodyState {
  position?: Vec3;
  rotation?: Quat;
  velocity?: Vec3;
  angularVelocity?: Vec3;
}

export interface BodyOptions extends BodyState {
  enabled?: boolean;
  massProperties?: { mass: number; moments: Vec3 };
  density?: number;
  friction?: number;
  fixed?: boolean;
  group?: number;
  collidesWith?: number;
  reportContacts?: boolean;
  sensor?: boolean;
  gravityScale?: number;
  damping?: DampingOptions;
}

export interface BoxOptions extends BodyOptions {
  size: Vec3;
}

export interface SphereOptions extends BodyOptions {
  radius: number;
}

export interface HullOptions extends BodyOptions {
  points?: ArrayLike<number>;
  shape?: HullShape;
}

export interface RayHit {
  body: Body | null;
  distance: number;
  point: Vec3;
  normal: Vec3;
}

export interface RaycastOptions {
  maxDistance?: number;
  ignore?: Body[];
  collidesWith?: number;
}

export interface JointOptions {
  anchorA?: Vec3;
  anchorB?: Vec3;
  type?: 'fixed' | 'ball';
  breakForce?: number;
  breakOnPull?: boolean;
  rest?: Quat | 'current';
  yieldForce?: number;
  breakBend?: number;
}

export interface SpringOptions {
  anchorA?: Vec3;
  anchorB?: Vec3;
  stiffness: number;
  rest?: number;
}

export interface ContactEvent {
  type: 'begin' | 'end';
  a: Body;
  b: Body;
  point: Vec3;
  normal: Vec3;
  impulse: number;
  step: number;
}

const ADAPT_EVERY = 10;
const PARK = 1e5;

const DEFAULTS = { density: 1, friction: 0.5 };

function normalised(q: ArrayLike<number>): Quat {
  const l = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  return [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
}

function multiply(a: ArrayLike<number>, b: ArrayLike<number>): Quat {
  return [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ];
}

function relativeRotation(a: ArrayLike<number>, b: ArrayLike<number>): Quat {
  return normalised(multiply([-a[0], -a[1], -a[2], a[3]], b));
}

function rotate(q: ArrayLike<number>, v: ArrayLike<number>): Vec3 {
  const [x, y, z, w] = [q[0], q[1], q[2], q[3]];
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
}

export interface ReadResult { step: number }
interface ReadOutcome { step: number; listenerError?: { error: unknown } }

export interface Reservation {
  readonly capacity: number;
  readonly indices: readonly number[];
  readonly vacant: number[];
  readonly live: Set<Body>;
  readonly hull: HullShape | null;
  readonly gravityScale: number;
  readonly dampingRate: number;
  readonly sensor: boolean;
  state: 'active' | 'disposed';
}

export type ReserveFailure = 'capacity' | 'unsupported-backend' | 'resource-limit' | 'fixed-storage-required';

export class Body {
  readonly id: number;
  readonly world: World;
  readonly index: number;
  readonly shape: 'box' | 'sphere' | 'hull';
  readonly hull: HullShape | null;
  readonly size: Vec3;
  readonly density: number;
  readonly massProperties?: Readonly<{ mass: number; moments: Readonly<Vec3> }>;
  readonly friction: number;
  state: Required<BodyState>;
  written = 0;
  revisions: Record<BodyField, number> = { position: 0, rotation: 0, velocity: 0, angularVelocity: 0 };
  addedAt = 0;
  private reports: boolean;
  private senses: boolean;
  private scale: number;
  private dampingPair: BodyDamping;
  private groups: number;
  private mask: number;
  private isFixed: boolean;
  private isAlive = true;
  enabledState = true;
  frozen: Required<BodyState> | null = null;
  solverHull: HullShape | null;
  owner: Reservation | null = null;

  constructor(world: World, index: number, shape: 'box' | 'sphere' | 'hull', size: Vec3, options: BodyOptions, hullShape: HullShape | null = null) {
    if (options.massProperties) {
      const { mass, moments } = options.massProperties;
      if (!Array.isArray(moments) || moments.length !== 3 || ![mass, ...moments].every(v => Math.fround(v) > 0 && Number.isFinite(Math.fround(v)))) throw new Error('Mass and principal moments must be finite and positive');
      this.massProperties = Object.freeze({ mass, moments: Object.freeze([...moments] as Vec3) });
    }
    this.world = world;
    this.enabledState = options.enabled ?? true;
    this.id = world.allocateBodyId();
    this.index = index;
    this.shape = shape;
    this.hull = hullShape;
    this.solverHull = hullShape;
    this.size = size;
    this.density = options.density ?? DEFAULTS.density;
    this.friction = options.friction ?? DEFAULTS.friction;
    this.isFixed = options.fixed ?? false;
    this.groups = options.group ?? 1;
    this.mask = options.collidesWith ?? 0xffffffff;
    this.reports = options.reportContacts ?? false;
    this.senses = options.sensor ?? false;
    this.scale = options.gravityScale ?? 1;
    this.dampingPair = Object.freeze({ linear: options.damping?.linear ?? 0, angular: options.damping?.angular ?? 0 });
    this.state = {
      position: options.position ?? [0, 0, 0],
      rotation: options.rotation ?? [0, 0, 0, 1],
      velocity: options.velocity ?? [0, 0, 0],
      angularVelocity: options.angularVelocity ?? [0, 0, 0],
    };
  }

  get enabled(): boolean { return this.alive && !this.world.isDestroyed && this.enabledState; }
  setEnabled(enabled: boolean): void { this.world.setEnabled(this, enabled); }
  reset(state: BodyState = {}): void { this.world.resetBody(this, state); }

  get fixed(): boolean {
    return this.isFixed;
  }
  get group(): number {
    return this.groups;
  }
  get collidesWith(): number {
    return this.mask;
  }

  setCollisionGroups(group: number, collidesWith: number = this.mask): void {
    this.world.assertLive('Body.setCollisionGroups');
    this.groups = group;
    this.mask = collidesWith;
    this.world.refilter(this);
  }
  get sensor(): boolean { return this.senses; }
  setSensor(sensor: boolean): void {
    this.world.assertLive('Body.setSensor');
    checkSensor(sensor, 'Body.setSensor');
    if (sensor === this.senses) return;
    if (this.alive) this.world.prepareSensor(sensor, this.shape === 'hull');
    this.senses = sensor;
    this.world.reaux(this);
  }
  get gravityScale(): number {
    return this.scale;
  }
  setGravityScale(scale: number): void {
    this.world.assertLive('Body.setGravityScale');
    this.world.checkGravityScale(scale, 'Body.setGravityScale');
    this.scale = scale;
    this.world.reaux(this);
  }
  get damping(): BodyDamping {
    return this.dampingPair;
  }
  setDamping(damping: { linear: number; angular: number }): void {
    this.world.assertLive('Body.setDamping');
    this.dampingPair = this.world.checkDamping(damping, 'Body.setDamping', true);
    this.world.reaux(this);
  }
  get reportContacts(): boolean {
    return this.reports;
  }
  set reportContacts(on: boolean) {
    this.world.assertLive('Body.reportContacts');
    this.reports = on;
    this.world.rewatch(this);
  }
  get alive(): boolean {
    return this.isAlive;
  }

  get position(): Vec3 {
    return this.world.stateOf(this, B_POS, 3) as Vec3;
  }
  get rotation(): Quat {
    return this.world.stateOf(this, B_ROT, 4) as Quat;
  }
  get velocity(): Vec3 {
    return this.world.stateOf(this, B_VEL, 3) as Vec3;
  }
  get angularVelocity(): Vec3 {
    return this.world.stateOf(this, B_ANGVEL, 3) as Vec3;
  }

  set(state: BodyState): void {
    this.world.assertLive('Body.set');
    const patch = copyBodyPatch(state);
    if (!Object.keys(patch).length || !this.alive) return;
    this.world.write(this, patch);
  }

  moveTo(position: Vec3, rotation?: Quat): void {
    this.world.assertLive('Body.moveTo');
    if (!this.isAlive) return;
    if (!this.isFixed) return this.set({ position, rotation });
    if (!this.enabled) throw new BodyDisabledError();
    const patch = copyBodyPatch({ position, rotation });
    this.world.validateWorldAnchorBody(this, patch);
    this.world.move(this, patch.position as Vec3, patch.rotation as Quat | undefined);
  }

  target: { position: Vec3; rotation?: Quat } | null = null;

  setFixed(fixed: boolean): void {
    this.world.assertLive('Body.setFixed');
    if (fixed === this.isFixed) return;
    if (!this.alive) return;
    this.world.validateWorldAnchorBody(this, {}, fixed);
    this.isFixed = fixed;
    this.world.write(this, { velocity: [0, 0, 0], angularVelocity: [0, 0, 0] }, true);
  }

  applyImpulse(impulse: Vec3, point?: Vec3): void {
    this.world.assertLive('Body.applyImpulse');
    if (this.isAlive) addImpulse(this.world.pushesOf(this, false), impulse, point);
  }

  applyAngularImpulse(impulse: Vec3): void {
    this.world.assertLive('Body.applyAngularImpulse');
    if (this.isAlive) this.world.pushesOf(this, false).moment.forEach((_, a, m) => (m[a] += impulse[a]));
  }

  applyForce(force: Vec3, point?: Vec3): void {
    this.world.assertLive('Body.applyForce');
    if (this.isAlive) addImpulse(this.world.pushesOf(this, true), force, point);
  }

  applyTorque(torque: Vec3): void {
    this.world.assertLive('Body.applyTorque');
    if (this.isAlive) this.world.pushesOf(this, true).moment.forEach((_, a, m) => (m[a] += torque[a]));
  }

  clearForces(): void {
    this.world.assertLive('Body.clearForces');
    this.world.clearForces(this);
  }

  remove(): void {
    if (!this.isAlive) return;
    this.world.assertMutableTopology();
    this.isAlive = false;
    this.world.removeBody(this);
  }
}

export interface WorldJointOptions {
  anchorWorld: Vec3;
  anchorBody?: Vec3;
  policy?: WorldAnchorPolicy;
}

function worldAnchor(value: Vec3, what: string): Vec3 {
  if (value == null || value.length !== 3) throw new TypeError(`${what}: anchor must have three finite f32 numbers`);
  const copy: Vec3 = [value[0], value[1], value[2]];
  if (!copy.every(x => typeof x === 'number' && Number.isFinite(Math.fround(x)))) throw new TypeError(`${what}: anchor must have three finite f32 numbers`);
  return copy;
}

export class WorldJoint {
  readonly type = 'ball';
  private readonly selectedPolicy: WorldAnchorPolicy;
  readonly world: World;
  readonly body: Body;
  slot = -1;
  private removed = false;
  private target: Vec3;
  private readonly local: Vec3;

  constructor(world: World, body: Body, anchorWorld: Vec3, anchorBody: Vec3, policy: WorldAnchorPolicy = 'legacy') {
    this.world = world;
    this.body = body;
    this.selectedPolicy = policy;
    this.target = [...anchorWorld];
    this.local = [...anchorBody];
  }
  get policy(): WorldAnchorPolicy { return this.selectedPolicy; }
  get anchorWorld(): Vec3 { return [...this.target]; }
  get anchorBody(): Vec3 { return [...this.local]; }
  get holding(): boolean { return this.world.holdsWorldJoint(this); }
  get suspended(): boolean { return this.holding && !this.body.enabled; }

  setWorldAnchor(point: Vec3): void { this.world.retargetWorldJoint(this, point); }
  remove(): void {
    if (this.removed) return;
    this.world.assertLive('WorldJoint.remove');
    this.world.removeWorldJoint(this);
  }
  setTarget(point: Vec3): void { this.target = point; }
  markRemoved(): void { this.removed = true; }
}

interface JointInit {
  spring?: boolean;
  anchorA?: Vec3;
  anchorB?: Vec3;
  type?: 'fixed' | 'ball';
  breakForce?: number;
  breakOnPull?: boolean;
  restRotation?: Quat;
  yieldForce?: number;
  breakBend?: number;
  stiffness?: number;
  restLength?: number;
}

export class Joint {
  readonly world: World;
  readonly a: Body;
  readonly b: Body;
  readonly type: 'fixed' | 'ball' | 'spring';
  readonly anchorA: Vec3;
  readonly anchorB: Vec3;
  readonly breakForce: number;
  readonly breakOnPull: boolean;
  readonly restRotation: Quat | null;
  readonly yieldForce: number;
  readonly breakBend: number;
  readonly stiffness: number;
  readonly rest: number;
  slot = -1;
  placed = 0;
  private state: 'held' | 'broken' | 'removed' = 'held';
  private pull = 0;
  private torque = 0;
  private bent = 0;

  constructor(world: World, a: Body, b: Body, options: JointInit) {
    this.world = world;
    this.a = a;
    this.b = b;
    this.type = options.spring ? 'spring' : (options.type ?? 'fixed');
    this.anchorA = options.anchorA ?? [0, 0, 0];
    this.anchorB = options.anchorB ?? [0, 0, 0];
    this.breakForce = options.spring ? Infinity : (options.breakForce ?? Infinity);
    this.breakOnPull = options.breakOnPull ?? false;
    this.restRotation = options.restRotation ?? null;
    this.yieldForce = options.yieldForce ?? Infinity;
    this.breakBend = options.breakBend ?? Infinity;
    this.stiffness = options.stiffness ?? Infinity;
    this.rest = options.restLength ?? 0;
  }

  get force(): { linear: number; angular: number } {
    return { linear: this.pull, angular: this.torque };
  }

  get bend(): number {
    return this.bent;
  }

  get breakable(): boolean {
    return this.breakForce < Infinity || this.breakBend < Infinity;
  }

  update(state: JointState): void {
    this.pull = state.linear;
    this.torque = state.angular;
    this.bent = state.bend;
  }

  get broken(): boolean {
    return this.state === 'broken';
  }
  get suspended(): boolean { return this.holding && (!this.a.enabled || !this.b.enabled); }
  get holding(): boolean {
    return this.state === 'held';
  }

  remove(): void {
    if (this.state !== 'held') return;
    this.world.assertLive('Joint.remove');
    this.state = 'removed';
    this.world.removeJoint(this);
  }

  markBroken(): void {
    this.state = 'broken';
  }
}

export async function recommendedLimits(): Promise<Record<string, number>> {
  const adapter = typeof navigator !== 'undefined' ? await navigator.gpu?.requestAdapter() : null;
  if (!adapter) return {};
  const { maxStorageBuffersPerShaderStage, maxStorageBufferBindingSize, maxBufferSize } = adapter.limits;
  return { maxStorageBuffersPerShaderStage, maxStorageBufferBindingSize, maxBufferSize };
}

export class World {
  readonly solver: GpuSolver3D;
  readonly device: GPUDevice;
  readonly bodyAttribute: THREE.StorageInstancedBufferAttribute | null;
  readonly maxBodies: number;
  private substeps = 4;
  get maxSubsteps(): number {
    return this.substeps;
  }
  set maxSubsteps(n: number) {
    this.substeps = checkMaxSubsteps(n);
  }
  readbackEvery = 0;

  private readonly slots: (Body | null)[] = [];
  private readonly free: number[] = [];
  private appends: (Body | null)[] = [];
  private readonly rewrites = new Map<number, Body | null>();
  private readonly owners: (Reservation | null)[] = [];
  private readonly reservations = new Set<Reservation>();
  private readonly vacancies = new Set<number>();
  private readonly hullPins = new Map<Body, HullShape>();
  private readonly fixed: FixedStoragePlan | null;
  private readonly patches = new Map<Body, { fields: Set<BodyField>; fixed: boolean }>();
  private mover: BodyMover | null = null;
  private resetter: BodyReset | null = null;
  private readonly resets = new Set<Body>();
  private readonly lifecycleDirty = new Set<Body>();
  private readonly coldBodies = new Set<Body>();
  private pendingJoints: Joint[] = [];
  private pendingWorldJoints: WorldJoint[] = [];
  private readonly worldJoints = new Set<WorldJoint>();
  private readonly worldRetargets = new Map<WorldJoint, Vec3>();
  private readonly joints = new Set<Joint>();
  private placements = 0;
  private readonly warned = new Set<string>();
  private readonly scratch = new Solver();
  private readonly breakListeners = new Set<(joint: Joint) => void>();
  private readonly contactListeners = new Set<(event: ContactEvent) => void>();
  private contactWatch: ContactWatch | null = null;
  private retiredWatch: ContactWatch | null = null;
  private contactGrowTo = 0;
  private contactOverflows = 0;
  private readonly rewatches = new Set<number>();
  private readonly reporting = new Set<Body>();
  private contactsLive = false;
  private droppedEvents = 0;
  private readonly bodyIds = new BodyIds();
  private readonly retiredBodies = new RetiredBodies<Body>();
  private readonly contactOptions: { pairs: number; events: number };
  private readonly refilters = new Set<number>();
  private readonly reauxes = new Set<number>();
  private readonly moves = new Set<Body>();
  private readonly sliding = new Map<Body, number>();
  private stepsThisUpdate = 1;
  private readonly impulses = new Map<Body, Pushes>();
  private readonly forces = new Map<Body, Pushes>();
  private readonly pusher: Pusher;
  private raycaster: Raycaster | null = null;
  private readonly snapshot: Float32Array;
  private readonly readAt: Float64Array;
  private tracked: Body[] | null = null;
  private writes = 0;
  private steps = 0;
  private owed = 0;
  private dropped = 0;
  private reading: Promise<ReadOutcome> | null = null;
  private readingResult: Promise<ReadResult> | null = null;
  private readingSlots: Set<number> | null = null;
  private readingWrites = 0;
  private readingStep = 0;
  private jointsWanted = false;
  private adapting = false;
  private liveVersion = 0;
  private sdfBridge: SdfCollisionBridge | null = null;
  private sdfBindings=new Map<Body,{field:Field;scale?:number;rotation?:Quat}>();
  private sdfBroadphase:SdfBroadphaseOptions={};
  private sdfDirty=false;
  private sdfError:Error|null=null;
  private sdfState: 'off' | 'preparing' | 'on' = 'off';
  private destroyed = false;
  private gpuError: Error | null = null;
  private readonly storageReleases = new Set<() => void>();
  private readonly renderer: THREE.WebGPURenderer | undefined;

  private constructor(device: GPUDevice, options: WorldOptions, attribute: THREE.StorageInstancedBufferAttribute | null, buffer: GPUBuffer | undefined, fixed: FixedStoragePlan | null) {
    this.device = device;
    this.renderer = options.renderer;
    this.maxBodies = options.maxBodies;
    this.bodyAttribute = attribute;
    this.fixed = fixed;
    this.solver = new GpuSolver3D(device, this.scratch, { bodyBuffer: buffer, bodyCapacity: options.maxBodies, ...(fixed ? { fixed } : {}) });
    this.solver.lifecyclePending = () => this.resets.size > 0 || this.lifecycleDirty.size > 0;
    Object.assign(this.solver.params, gpuParams3D(), { dt: options.dt ?? 1 / 60, iterations: options.iterations ?? 10 });
    this.gravity = options.gravity ?? [0, -9.81, 0];
    this.contactOptions = { pairs: options.maxContactPairs ?? 8192, events: options.maxContactEvents ?? 4096 };
    let pusher: Pusher | undefined;
    try {
      this.pusher = pusher = new Pusher(device, this.solver.bodyBuffer, fixed ? fixed.bodies : undefined);
      if (fixed) {
        this.raycaster = new Raycaster(device);
        this.mover = new BodyMover(device, this.solver.bodyBuffer, this.maxBodies);
        this.resetter = new BodyReset(device, this.solver.bodyBuffer, this.maxBodies);
        this.contactWatch = new ContactWatch(device, this.solver.bodyBuffer, this.maxBodies, this.contactOptions.pairs, this.contactOptions.events);
        this.contactWatch.prewarm(this.solver.contactStorages());
      }
    } catch (error) {
      for (const helper of [this.contactWatch, this.resetter, this.mover]) helper?.destroy();
      pusher?.destroy();
      this.solver.destroy();
      throw error;
    }
    this.snapshot = new Float32Array(options.maxBodies * BODY_FLOATS);
    this.readAt = new Float64Array(options.maxBodies).fill(-1);
    const weak = new WeakRef(this);
    void device.lost.then(info => {
      const world = weak.deref();
      if (world && !world.destroyed) world.gpuError ??= new Error(`WebGPU device lost (${info.reason}): ${info.message}. Recreate the device and World.`);
    });
  }

  static async create(options: WorldOptions): Promise<World> {
    if (!Number.isSafeInteger(options.maxBodies) || options.maxBodies <= 0) throw new Error('World.create: maxBodies must be a positive safe integer');
    if (options.dt !== undefined) checkDt(options.dt, 'World.create: dt');
    if (options.iterations !== undefined) checkIterations(options.iterations, 'World.create: iterations');
    if (options.gravity !== undefined) checkGravity(options.gravity, 'World.create: gravity');
    const growth = options.storage?.growth ?? 'adaptive';
    if (growth !== 'adaptive' && growth !== 'fixed') throw new Error(`World.create: storage.growth must be 'adaptive' or 'fixed', not ${String(growth)}`);
    const plan = (device: GPUDevice) => options.storage?.growth === 'fixed' ? resolveFixedStorage(options, options.storage, device.limits) : null;
    if (options.renderer) {
      const renderer = options.renderer;
      try {
        await renderer.init();
      } catch (cause) {
        const detail = cause instanceof Error ? cause.message : String(cause);
        throw new Error(`World.create: renderer initialization failed: ${detail}. Check hardware WebGPU availability and use localhost or HTTPS. The caller retains renderer ownership.`, { cause });
      }
      const backend = renderer.backend as unknown as {
        device?: GPUDevice;
        createStorageAttribute(attribute: THREE.BufferAttribute): void;
        get(object: object): { buffer?: GPUBuffer };
      };
      if (!backend.device) throw new Error('World.create: the renderer has no WebGPU device (WebGPU unavailable, or the WebGL fallback in use)');
      checkRequiredHulls(deviceCapabilities(backend.device), options.requireHulls);
      const fixed = plan(backend.device);
      const attribute = new THREE.StorageInstancedBufferAttribute(new Float32Array(options.maxBodies * BODY_FLOATS), 4);
      try {
        backend.createStorageAttribute(attribute);
        const buffer = backend.get(attribute).buffer;
        if (!buffer) throw new Error('World.create: Three.js made no GPU buffer for the bodies');
        const world = new World(backend.device, options, attribute, buffer, fixed);
        world.ownStorageAttribute(attribute);
        return world;
      } catch (error) {
        releaseStorageAttribute(renderer, attribute);
        throw error;
      }
    }
    if (!options.device) throw new Error('World.create: pass a renderer or a device');
    checkRequiredHulls(deviceCapabilities(options.device), options.requireHulls);
    return new World(options.device, options, null, undefined, plan(options.device));
  }

  get capabilities(): Readonly<WorldCapabilities> {
    const backend = this.solver.activeCollisionBackend;
    return worldCapabilities(deviceCapabilities(this.device), backend ? backend === this.sdfBridge ? 'sdf' : 'custom' : 'standard', this.solver.hulls, this.solver.customShaders, this.fixed !== null && !this.destroyed && !this.gpuError, this.solver.supportsBodyAux, this.solver.supportsNativeSensors);
  }

  get storageInfo(): Readonly<FixedStoragePlan> | Readonly<{ growth: 'adaptive' }> {
    return this.fixed ?? Object.freeze({ growth: 'adaptive' as const });
  }

  get gravity(): Vec3 {
    const { up, gravity } = this.solver.params;
    return [up[0] * gravity, up[1] * gravity, up[2] * gravity];
  }
  set gravity(value: Vec3) {
    const g = checkGravity(value);
    const size = Math.hypot(g[0], g[1], g[2]);
    checkEffectiveGravity(-size, this.maxGravityScale(), 'World.gravity');
    const p = this.solver.params;
    p.gravity = -size;
    if (size > 0) p.up = [-g[0] / size, -g[1] / size, -g[2] / size];
  }
  get dt(): number {
    return this.solver.params.dt;
  }
  set dt(dt: number) {
    checkDt(dt);
    checkEffectiveDamping(this.maxDampingRate(), dt, 'World.dt');
    for (const j of [...this.worldJoints, ...this.pendingWorldJoints]) if (j.policy === 'inertial-hard') this.validateWorldAnchor(j.body, j.anchorWorld, j.anchorBody, dt);
    this.solver.params.dt = dt;
  }
  get iterations(): number {
    return this.solver.params.iterations;
  }
  set iterations(n: number) {
    this.solver.params.iterations = checkIterations(n);
  }

  async enableSdfCollisions(bindings: readonly SdfBodyBinding[] = [], params: Partial<CollisionParams> = {}, broadphase: SdfBroadphaseOptions = {}): Promise<void> {
    if(this.destroyed || this.sdfState!=='off') throw new Error('SDF collisions already enabled/preparing, or World destroyed');
    if (this.pendingWorldJoints.length || this.worldJoints.size) throw new Error('Remove world joints before enabling SDF collisions');
    if(this.fixed) throw new Error("SDF collisions need an adaptive-storage World: this one has storage.growth 'fixed'");
    this.solver.assertBackendSwitchAllowed();
    await this.installSdfCollisions(bindings,params,broadphase);
  }
  async updateSdfCollisions(bindings:readonly SdfBodyBinding[]=[],broadphase:SdfBroadphaseOptions={}):Promise<void> {
    if(this.destroyed||this.sdfState!=='on'||!this.sdfBridge)throw new Error('SDF collisions must be enabled and not preparing');
    await this.installSdfCollisions(bindings,{...this.sdfBridge.params},{...this.sdfBroadphase,...broadphase});
  }
  private async installSdfCollisions(bindings:readonly SdfBodyBinding[],params:Partial<CollisionParams>,broadphase:SdfBroadphaseOptions):Promise<void> {
    const previous=this.sdfBridge, options={...broadphase}, collision={...params};
    this.sdfState='preparing';
    try {
      if(options.maxPairs!==undefined&&(!Number.isSafeInteger(options.maxPairs)||options.maxPairs<1))throw new Error('Invalid SDF broadphase pair capacity');
      const assigned=new Map([...this.sdfBindings].filter(([body])=>body.alive));
      const seen=new Set<Body>(), snapshots=new Map<Field,Field>();
      for(const binding of bindings) {
        if(binding.body.world!==this || !binding.body.alive || seen.has(binding.body)) throw new Error('Invalid or duplicate SDF body binding');
        seen.add(binding.body);
        let field=snapshots.get(binding.field);
        if(!field){field=snapshotSdfField(binding.field,collision.meshVertexContacts);snapshots.set(binding.field,field);}
        assigned.set(binding.body,{field,scale:binding.scale,rotation:binding.rotation ? normalised(binding.rotation) : undefined});
      }
      this.flush();
      if(!this.solver.bodyCount)throw new Error('SDF collisions require at least one allocated body slot');
      const vacant=new AnalyticField({kind:'sphere',radius:.05});
      const retained:boolean[]=[],dead:number[]=[];
      const fields=Array.from({length:this.solver.bodyCount},(_,i)=>{
        const body=this.slots[i];
        retained.push(!!body&&assigned.has(body)&&assigned.get(body)===this.sdfBindings.get(body));
        if(!body){dead.push(i);return {field:vacant};}
        let binding=assigned.get(body);
        if(!binding) {
          if(body.shape==='sphere')binding={field:new AnalyticField({kind:'sphere',radius:body.size[0]/2})};
          else if(body.shape==='box')binding={field:new AnalyticField({kind:'box',halfExtents:body.size.map(v=>v/2) as Vec3})};
          else throw new Error('SDF mode requires an explicit field for each hull in its principal-axis frame');
          assigned.set(body,binding);
        }
        return binding;
      });
      const {SdfCollisionBridge}=await import('../avbd3d/gpu/sdf-bridge.ts');
      if(this.destroyed)throw new Error('World destroyed during SDF setup');
      const {sdfBroadphaseOptions}=await import('../avbd3d/gpu/sdf-broadphase.ts');
      const capacity=sdfBroadphaseOptions(this.device,fields,options).maxPairs;
      const setupOptions=previous?{...options,maxPairs:Math.max(capacity,previous.capacity)}:options;
      if(this.destroyed)throw new Error('World destroyed during SDF setup');
      const bridge=await SdfCollisionBridge.createAutomatic(this.solver,fields,collision,setupOptions);
      try {
        if(this.destroyed)throw new Error('World destroyed during SDF setup');
        if(previous)bridge.inheritHistory(previous,retained);
        if(dead.length)this.solver.setFilters(dead,dead.map(()=>0),dead.map(()=>0));
        this.solver.setCollisionBackend(bridge);this.sdfBridge=bridge;
        this.sdfBindings=assigned;this.sdfBroadphase=options;this.sdfDirty=false;this.sdfError=null;
      } catch(error){bridge.destroy();throw error;}
    } finally {this.sdfState=this.sdfBridge?'on':'off';}
  }
  async readSdfResults() {
    this.assertSdfReady();
    if (!this.sdfBridge) throw new Error('SDF collisions are not enabled');
    return this.sdfBridge.readResults();
  }
  get sdfCollisionsEnabled(): boolean {return this.sdfBridge!==null&&!this.destroyed;}
  get sdfCollisionsNeedUpdate():boolean {return this.sdfDirty;}
  get sdfCollisionCapacity():number {return this.sdfBridge?.capacity??0;}
  get sdfCollisionError():Error|null {return this.sdfError;}
  async adaptSdfCollisions(read?:GpuCounters3D):Promise<boolean> {
    const bridge=this.sdfBridge;
    if(this.destroyed||!bridge||this.sdfState!=='on'||this.sdfDirty)return false;
    const counters=read??await this.solver.readCounters();
    if(this.destroyed||this.sdfBridge!==bridge||this.sdfState!=='on'||this.sdfDirty)return false;
    if(counters.pairs<=bridge.capacity)return false;
    const next=bridge.grown(counters.pairs);
    try {this.solver.setCollisionBackend(next);this.sdfBridge=next;this.sdfError=null;}
    catch(error){next.destroy();throw error;}
    return true;
  }
  disableSdfCollisions(): void {
    if(this.sdfState==='preparing')throw new Error('Await SDF setup before disabling it');
    if(this.sdfBridge)this.solver.setCollisionBackend(null);
    this.sdfBridge=null;this.sdfState='off';this.sdfBindings.clear();this.sdfDirty=false;this.sdfError=null;
  }
  assertMutableTopology(): void {
    this.assertLive('adding or removing bodies');
    if(this.sdfState==='preparing')throw new Error('Await SDF setup before adding or removing bodies');
  }
  assertLive(what: string): void {
    if (this.destroyed) throw new Error(`World destroyed: ${what} after destroy()`);
    if (this.gpuError) throw this.gpuError;
  }

  get isDestroyed(): boolean { return this.destroyed; }

  get error(): Error | null { return this.gpuError; }

  ownStorageAttribute(attribute: THREE.StorageInstancedBufferAttribute): () => void {
    this.assertLive('creating render storage');
    const renderer = this.renderer;
    if (!renderer) throw new Error('World has no renderer');
    const release = () => {
      if (!this.storageReleases.delete(release)) return;
      releaseStorageAttribute(renderer, attribute);
    };
    this.storageReleases.add(release);
    return release;
  }
  private assertSdfReady():void {
    if(this.sdfState==='preparing'||this.sdfDirty)throw new Error('Await updateSdfCollisions before stepping or querying changed SDF bodies');
  }

  addBox(options: BoxOptions): Body | null {
    return this.add('box', options.size, options);
  }

  addSphere(options: SphereOptions): Body | null {
    const d = checkRadius(options.radius, 'addSphere');
    return this.add('sphere', [d, d, d], options);
  }

  addHull(options: HullOptions): Body | null {
    this.assertLive('addHull');
    const shape = options.shape ?? (options.points ? convexHull(options.points) : null);
    if (!shape) throw new Error('addHull: no hull (pass a shape, or points that aren\'t flat or all in one place)');
    const pose = copyBodyPatch({ position: options.position, rotation: options.rotation });
    const q = pose.rotation ?? [0, 0, 0, 1];
    const p = pose.position ?? [0, 0, 0];
    const c = rotate(q, shape.center);
    const position: Vec3 = [p[0] + c[0], p[1] + c[1], p[2] + c[2]];
    const rotation = multiply(q, shape.rotation);
    const body = this.add('hull', shape.size, { ...options, position, rotation }, shape);
    if (body && this.capabilities.hullCollisions === 'box-fallback') this.warnOnce('hull-fallback', 'addHull: this GPUDevice supports only bounding-box hull collisions; use requireHulls: true to reject this fallback at World.create');
    return body;
  }

  get hullsEnabled(): boolean {
    return this.solver.hulls;
  }

  allocateBodyId(): number { return this.bodyIds.allocate(); }

  checkGravityScale(scale: unknown, what: string): number {
    checkGravityScale(scale, what);
    checkEffectiveGravity(this.solver.params.gravity, scale as number, what);
    return scale as number;
  }

  checkDamping(value: unknown, what: string, full = false): BodyDamping {
    const pair = checkDamping(value, what, full);
    checkEffectiveDamping(Math.max(pair.linear, pair.angular), this.solver.params.dt, what);
    return pair;
  }

  private maxDampingRate(): number {
    let most = 0;
    for (const body of this.slots) if (body?.alive) most = Math.max(most, body.damping.linear, body.damping.angular);
    for (const reservation of this.reservations) if (reservation.state === 'active') most = Math.max(most, reservation.dampingRate);
    return most;
  }

  private maxGravityScale(): number {
    let most = 1;
    for (const body of this.slots) if (body?.alive) most = Math.max(most, Math.abs(body.gravityScale));
    for (const reservation of this.reservations) if (reservation.state === 'active') most = Math.max(most, Math.abs(reservation.gravityScale));
    return most;
  }

  prepareSensor(sensor: boolean, hull: boolean): void {
    const active = this.solver.nativeSensorsActive;
    if (sensor) {
      if (this.sdfState !== 'off' || !this.solver.supportsNativeSensors) throw new Error('Sensors require built-in standard collisions, outside SDF preparation');
      if (!this.solver.hulls && (hull || this.slots.some(b => b?.alive && b.shape === 'hull') || [...this.reservations].some(r => r.state === 'active' && r.hull))) {
        throw new Error('Sensors cannot mix with fallback hulls');
      }
      try {
        this.solver.ensureNativeSensors();
      } catch (error) {
        if (error instanceof Error && error.message === 'Native sensors require standard boxes, spheres or native hulls') {
          throw new Error('Sensors require standard boxes, spheres or native hulls; removed unsupported uploaded slots need an explicit normal flushCommands() before activation', { cause: error });
        }
        throw error;
      }
    } else if (active && hull && !this.solver.hulls) throw new Error('Native sensors cannot mix with fallback hulls');
  }

  private add(shape: 'box' | 'sphere' | 'hull', size: Vec3, options: BodyOptions, hullShape: HullShape | null = null): Body | null {
    this.assertMutableTopology();
    if (options.enabled !== undefined) checkEnabled(options.enabled);
    if (options.enabled === false) this.assertLifecycle();
    const what = shape === 'box' ? 'addBox' : shape === 'sphere' ? 'addSphere' : 'addHull';
    size = checkBodySize(size, what);
    checkBodyMaterial(options, what);
    if (options.gravityScale !== undefined) this.checkGravityScale(options.gravityScale, what);
    const damping = this.checkDamping(options.damping, what);
    const sensor = checkSensor(options.sensor, what, true);
    const properties = options.massProperties;
    let massProperties: BodyOptions['massProperties'];
    if (properties) {
      const { mass, moments } = properties;
      if (!Array.isArray(moments) || moments.length !== 3 || ![mass, ...moments].every(v => Math.fround(v) > 0 && Number.isFinite(Math.fround(v)))) throw new Error('Mass and principal moments must be finite and positive');
      massProperties = { mass, moments: [...moments] as Vec3 };
    }
    options = { ...options, ...copyBodyPatch(options), damping, sensor, massProperties } as BodyOptions;
    const index = this.free.length ? this.free[this.free.length - 1] : this.solver.bodyCount + this.appends.length;
    if (index >= this.maxBodies) return null;
    if (this.bodyIds.remaining < 1) throw new Error('Body lifetime IDs exhausted');
    if (this.fixed && hullShape && this.solver.hulls && !this.solver.canPinHull(hullShape)) this.solver.pinHull(hullShape);
    this.prepareSensor(sensor, shape === 'hull');
    const pin = this.fixed && hullShape && this.solver.hulls ? hullShape : null;
    if (pin) this.solver.pinHull(pin);
    let body: Body;
    try {
      body = new Body(this, index, shape, size, options, hullShape);
    } catch (error) {
      if (pin) this.solver.unpinHull(pin);
      throw error;
    }
    if (pin) this.hullPins.set(body, pin);
    if (this.free.length) this.free.pop();
    this.occupy(body);
    return body;
  }

  private occupy(body: Body): void {
    const index = body.index;
    this.slots[index] = body;
    this.vacancies.delete(index);
    body.written = ++this.writes;
    for (const field of bodyFields) body.revisions[field] = body.written;
    body.addedAt = this.steps + 1;
    this.rewatches.add(index);
    this.stage(index, body);
    this.refilters.add(index);
    this.reauxes.add(index);
    if (!body.enabledState) this.lifecycleDirty.add(body);
    if(this.sdfBridge)this.sdfDirty=true;
    this.liveVersion++;
  }

  private stage(index: number, body: Body | null): void {
    if (index >= this.solver.bodyCount) this.appends[index - this.solver.bodyCount] = body;
    else this.rewrites.set(index, body);
  }

  private staged(body: Body): boolean {
    const i = body.index;
    return i >= this.solver.bodyCount ? this.appends[i - this.solver.bodyCount] === body : this.rewrites.get(i) === body;
  }

  reserveBodies(capacity: number, hull: HullShape | null, gravityScale = 1, dampingRate = 0, sensor = false): Reservation | ReserveFailure {
    this.assertLive('BodyPool.create');
    checkSensor(sensor, 'BodyPool.create');
    this.checkGravityScale(gravityScale, 'BodyPool.create');
    this.checkDamping({ linear: dampingRate }, 'BodyPool.create');
    if (!this.fixed) return 'fixed-storage-required';
    if (this.sdfState !== 'off' || this.solver.activeCollisionBackend || this.solver.customShaders) return 'unsupported-backend';
    if (hull && !this.solver.hulls) return 'resource-limit';
    if (!sensor && !this.solver.nativeSensorsActive && hull && !this.solver.canPinHull(hull)) this.flush();
    const tail = this.maxBodies - (this.solver.bodyCount + this.appends.length);
    if (this.free.length + tail < capacity) return 'capacity';
    if (hull && !this.solver.canPinHull(hull)) return 'resource-limit';
    if (sensor && !this.solver.supportsNativeSensors) return 'unsupported-backend';
    this.prepareSensor(sensor, hull !== null);
    if (hull) this.solver.pinHull(hull);
    const indices: number[] = [];
    while (indices.length < capacity && this.free.length) indices.push(this.free.pop()!);
    while (indices.length < capacity) {
      indices.push(this.solver.bodyCount + this.appends.length);
      this.appends.push(null);
    }
    const reservation: Reservation = { capacity, indices: Object.freeze(indices), vacant: [...indices].reverse(), live: new Set(), hull, gravityScale, dampingRate, sensor, state: 'active' };
    for (const index of indices) {
      this.owners[index] = reservation;
      this.stage(index, null);
      this.vacancies.add(index);
      this.rewatches.add(index);
      this.reauxes.add(index);
    }
    this.reservations.add(reservation);
    return reservation;
  }

  async prewarmReservation(reservation: Reservation): Promise<void> {
    const device = this.device;
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    try {
      this.flush();
    } catch (error) {
      void Promise.all([device.popErrorScope(), device.popErrorScope()]).catch(() => undefined);
      throw error;
    }
    const scopes = Promise.all([device.popErrorScope(), device.popErrorScope()]);
    const [errors] = await Promise.all([scopes, device.queue.onSubmittedWorkDone()]);
    const error = errors.find(e => e);
    if (error && !this.destroyed) this.gpuError ??= new Error(`three-avbd: GPU error preparing a body pool: ${error.message}. Recreate the World.`);
    if (this.destroyed || this.gpuError || reservation.state !== 'active') throw this.gpuError ?? new Error('World destroyed during BodyPool.create');
  }

  acquireReserved(reservation: Reservation, shape: 'box' | 'sphere' | 'hull', size: Vec3, options: BodyOptions, publicHull: HullShape | null): Body | 'capacity' | 'id-exhausted' | 'disposed' {
    if (reservation.state !== 'active' || this.destroyed || this.gpuError) return 'disposed';
    if (!reservation.vacant.length) return 'capacity';
    if (this.bodyIds.remaining < 1) return 'id-exhausted';
    if (options.gravityScale !== undefined) this.checkGravityScale(options.gravityScale, 'BodyPool.tryAcquire');
    const damping = this.checkDamping(options.damping, 'BodyPool.tryAcquire');
    const sensor = checkSensor(options.sensor, 'BodyPool.tryAcquire', true);
    this.prepareSensor(sensor, shape === 'hull');
    const index = reservation.vacant[reservation.vacant.length - 1];
    const body = new Body(this, index, shape, [size[0], size[1], size[2]], { ...options, damping, sensor, enabled: true }, publicHull);
    reservation.vacant.pop();
    body.solverHull = reservation.hull ?? publicHull;
    body.owner = reservation;
    reservation.live.add(body);
    this.occupy(body);
    return body;
  }

  releaseReservation(reservation: Reservation): void {
    if (reservation.state !== 'active') return;
    const usable = !this.destroyed && !this.gpuError;
    if (usable) for (const body of [...reservation.live]) body.remove();
    else for (const joint of [...this.worldJoints, ...this.pendingWorldJoints]) {
      if (reservation.live.has(joint.body)) this.removeWorldJoint(joint);
    }
    reservation.state = 'disposed';
    reservation.live.clear();
    reservation.vacant.length = 0;
    this.reservations.delete(reservation);
    if (!usable) return;
    for (const index of reservation.indices) {
      this.owners[index] = null;
      this.free.push(index);
    }
    if (reservation.hull) this.solver.unpinHull(reservation.hull);
  }

  get bodies(): Body[] {
    return this.slots.filter((b): b is Body => b !== null && b !== undefined);
  }

  get bodyStats() {
    const bodies = this.bodies;
    const enabled = bodies.filter(body => body.enabled).length;
    let reserved = 0, reservedAvailable = 0, pooled = 0;
    for (const r of this.reservations) { reserved += r.capacity; reservedAvailable += r.vacant.length; pooled += r.live.size; }
    const ordinary = bodies.length - pooled;
    return Object.freeze({ capacity: this.maxBodies, live: bodies.length, enabled, disabled: bodies.length - enabled,
      available: this.maxBodies - ordinary - reserved, reserved, reservedAvailable,
      allocatedSlots: this.solver.bodyCount + this.appends.length, remainingBodyIds: this.bodyIds.remaining });
  }

  private assertLifecycle(body?: Body): void {
    this.assertLive('body lifecycle');
    if (body) {
      assertOwner(this, body);
      if (!body.alive) throw new BodyLifecycleError('Body was removed');
    }
    if (this.sdfState === 'preparing' || !this.capabilities.bodyActivation) throw new UnsupportedLifecycleError();
  }

  setEnabled(body: Body, enabled: boolean): void {
    checkEnabled(enabled);
    this.assertLifecycle(body);
    if (body.enabledState === enabled) return;
    this.validateWorldAnchorBody(body);
    body.enabledState = enabled;
    body.written = ++this.writes;
    this.coldBodies.add(body);
    this.lifecycleDirty.add(body);
    this.liveVersion++;
  }

  resetBody(body: Body, state: BodyState): void {
    this.assertLifecycle(body);
    const patch = resetBodyPatch(state);
    this.write(body, patch);
    this.impulses.delete(body);
    this.forces.delete(body);
    this.resets.add(body);
    this.coldBodies.add(body);
    this.lifecycleDirty.add(body);
    const pending = this.patches.get(body) ?? { fields: new Set<BodyField>(), fixed: false };
    for (const field of bodyFields) if (patch[field]) pending.fields.add(field);
    this.patches.set(body, pending);
  }

  get version(): number {
    return this.liveVersion;
  }

  write(body: Body, patch: BodyPatch, fixed = false): void {
    assertOwner(this, body);
    if (!body.alive) return;
    this.validateWorldAnchorBody(body, patch);
    if (this.sliding.has(body)) patch = { velocity: [0, 0, 0], angularVelocity: [0, 0, 0], ...patch };
    this.moves.delete(body);
    this.sliding.delete(body);
    body.target = null;
    body.written = ++this.writes;
    assignBodyPatch(body.state, body.revisions, patch, body.written);
    if (this.staged(body)) return;
    const pending = this.patches.get(body) ?? { fields: new Set<BodyField>(), fixed: false };
    for (const field of bodyFields) if (patch[field]) pending.fields.add(field);
    pending.fixed ||= fixed;
    this.patches.set(body, pending);
  }

  removeBody(body: Body): void {
    assertOwner(this, body);
    this.assertMutableTopology();
    body.frozen = { position: body.position, rotation: body.rotation, velocity: body.velocity, angularVelocity: body.angularVelocity };
    this.resets.delete(body);
    this.lifecycleDirty.delete(body);
    this.coldBodies.delete(body);
    for (const j of [...this.joints, ...this.pendingJoints]) if (j.a === body || j.b === body) j.remove();
    for (const j of [...this.worldJoints, ...this.pendingWorldJoints]) if (j.body === body) this.removeWorldJoint(j);
    this.patches.delete(body);
    this.moves.delete(body);
    this.sliding.delete(body);
    body.target = null;
    this.impulses.delete(body);
    this.forces.delete(body);
    this.slots[body.index] = null;
    this.retiredBodies.retire(body, this.steps);
    this.reporting.delete(body);
    this.rewatches.add(body.index);
    this.reauxes.add(body.index);
    const pin = this.hullPins.get(body);
    if (pin) { this.hullPins.delete(body); this.solver.unpinHull(pin); }
    body.state = { position: [PARK + 2 * body.index, PARK, PARK], rotation: [0, 0, 0, 1], velocity: [0, 0, 0], angularVelocity: [0, 0, 0] };
    body.written = ++this.writes;
    const owner = body.owner;
    if (owner && owner.state === 'active' && this.owners[body.index] === owner) {
      owner.live.delete(body);
      owner.vacant.push(body.index);
      this.vacancies.add(body.index);
      this.stage(body.index, null);
    } else {
      this.free.push(body.index);
      this.stage(body.index, body);
    }
    if(this.sdfBridge)this.sdfDirty=true;
    this.liveVersion++;
  }

  addJoint(a: Body, b: Body, options: JointOptions = {}): Joint {
    this.checkPair(a, b, 'addJoint');
    const { rest, yieldForce, breakBend, ...others } = options;
    if (options.type === 'ball' && (rest !== undefined || yieldForce !== undefined || breakBend !== undefined)) {
      throw new Error("addJoint: a ball joint has no angle lock to hold a turn or to bend: 'rest', 'yieldForce' and 'breakBend' are for fixed joints");
    }
    if (yieldForce !== undefined && !(yieldForce >= 0)) throw new Error(`addJoint: yieldForce is a force of at least 0, not ${yieldForce}`);
    if (breakBend !== undefined) {
      checkBreakBend(breakBend, 'addJoint');
      if (breakBend < Infinity && !(yieldForce !== undefined && yieldForce < Infinity)) throw new Error('addJoint: breakBend limits how far a plastic joint bends: it needs a yieldForce');
    }
    const breakForce = options.breakForce ?? Infinity;
    if (!(breakForce >= 0)) throw new Error(`addJoint: breakForce is a force of at least 0, not ${breakForce}`);
    const restRotation =
      rest == null ? undefined
      : rest === 'current' ? unitRotation(relativeRotation(a.rotation, b.rotation), "addJoint: rest 'current' (from the bodies' rotations)")
      : unitRotation(rest, 'addJoint: rest');
    if (yieldForce !== undefined && yieldForce < Infinity && breakForce < Infinity) {
      if (yieldForce >= breakForce) {
        this.warnOnce('never yields', `addJoint: yieldForce (${yieldForce}) is not below breakForce (${breakForce}), so the joint breaks before it can yield and never bends: lower yieldForce, or raise breakForce`);
      } else if (!options.breakOnPull && !(breakBend !== undefined && breakBend < Infinity)) {
        this.warnOnce('sudden jumps only', `addJoint: breakForce (${breakForce}) is above yieldForce (${yieldForce}), and a joint that yields is cut back to its yield every iteration: it breaks only on a sudden jump of its torque, never under a sustained overload. Add breakBend (the bend, in radians, past which it breaks) or breakOnPull (breakForce then limits its pull too, in newtons) to have a load tear it`);
      }
    }
    this.checkJointRoom();
    const joint = new Joint(this, a, b, { ...others, restRotation, yieldForce, breakBend });
    this.pendingJoints.push(joint);
    return joint;
  }

  addSpring(a: Body, b: Body, options: SpringOptions): Joint {
    this.checkPair(a, b, 'addSpring');
    const anchorA = options.anchorA ?? [0, 0, 0];
    const anchorB = options.anchorB ?? [0, 0, 0];
    const at = (body: Body, anchor: Vec3) => {
      const r = rotate(body.rotation, anchor);
      const p = body.position;
      return [p[0] + r[0], p[1] + r[1], p[2] + r[2]];
    };
    const [pa, pb] = [at(a, anchorA), at(b, anchorB)];
    const rest = options.rest ?? Math.hypot(pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]);
    this.checkJointRoom();
    const spring = new Joint(this, a, b, { anchorA, anchorB, stiffness: options.stiffness, restLength: rest, spring: true });
    this.pendingJoints.push(spring);
    return spring;
  }

  addWorldJoint(body: Body, options: WorldJointOptions): WorldJoint {
    this.assertWorldJointBody(body, 'addWorldJoint');
    if (options === null || typeof options !== 'object' || Array.isArray(options)) throw new TypeError('addWorldJoint: options must be an object');
    for (let object: object | null = options; object && object !== Object.prototype; object = Object.getPrototypeOf(object)) {
      for (const key of Reflect.ownKeys(object)) if (key !== 'anchorWorld' && key !== 'anchorBody' && key !== 'policy') throw new TypeError(`addWorldJoint: unsupported option ${String(key)}`);
    }
    const policy = options.policy === undefined ? 'legacy' : options.policy;
    checkWorldAnchorPolicy(policy);
    if (policy === 'inertial-hard' && !this.solver.supportsNativeSensors) throw new Error('World-anchor policy requires built-in standard shaders');
    const target = worldAnchor(options.anchorWorld, 'addWorldJoint.anchorWorld');
    const local = worldAnchor(options.anchorBody === undefined ? [0, 0, 0] : options.anchorBody, 'addWorldJoint.anchorBody');
    const size = body.size;
    if (!Number.isFinite(Math.fround(size[0] ** 2 + size[1] ** 2 + size[2] ** 2))) throw new RangeError('addWorldJoint: torque arm must be finite as f32');
    if (policy === 'inertial-hard') this.validateWorldAnchor(body, target, local);
    this.checkJointRoom();
    const joint = new WorldJoint(this, body, target, local, policy);
    this.pendingWorldJoints.push(joint);
    return joint;
  }

  private validateWorldAnchor(body: Body, target: Vec3, local: Vec3, dt = this.dt, fixed = body.fixed, patch: BodyPatch = {}): void {
    checkWorldAnchorCoordinates(patch.position ?? body.state.position, target, local);
    const r = this.rigid(body, fixed);
    worldAnchorFloor({ mass: r.mass, moments: r.moment }, dt, local);
  }

  validateWorldAnchorBody(body: Body, patch: BodyPatch = {}, fixed = body.fixed): void {
    for (const j of [...this.worldJoints, ...this.pendingWorldJoints]) if (j.body === body && j.policy === 'inertial-hard') {
      this.validateWorldAnchor(body, j.anchorWorld, j.anchorBody, this.dt, fixed, patch);
    }
  }

  private assertWorldJointBody(body: Body, what: string): void {
    this.assertLive(what);
    if (!(body instanceof Body) || body.world !== this || !body.alive || this.slots[body.index] !== body) throw new Error(`${what}: body must be a live body owned by this World`);
    if (this.sdfState !== 'off' || this.solver.activeCollisionBackend || this.solver.customShaders) throw new Error(`${what}: world joints require built-in standard shaders, outside SDF preparation`);
  }

  holdsWorldJoint(joint: WorldJoint): boolean {
    return !this.destroyed && (this.worldJoints.has(joint) || this.pendingWorldJoints.includes(joint));
  }

  retargetWorldJoint(joint: WorldJoint, point: Vec3): void {
    this.assertWorldJointBody(joint.body, 'WorldJoint.setWorldAnchor');
    if (!this.holdsWorldJoint(joint)) throw new Error('WorldJoint was removed');
    const copy = worldAnchor(point, 'WorldJoint.setWorldAnchor');
    if (joint.policy === 'inertial-hard') this.validateWorldAnchor(joint.body, copy, joint.anchorBody);
    joint.setTarget(copy);
    if (joint.slot >= 0) this.worldRetargets.set(joint, copy);
  }

  removeWorldJoint(joint: WorldJoint): void {
    this.pendingWorldJoints = this.pendingWorldJoints.filter(j => j !== joint);
    this.worldRetargets.delete(joint);
    const placed = this.worldJoints.delete(joint);
    joint.markRemoved();
    if (placed && !this.destroyed && !this.gpuError) this.solver.releaseJoints([joint.slot]);
  }

  private warnOnce(kind: string, message: string): void {
    if (this.warned.has(kind)) return;
    this.warned.add(kind);
    console.warn(`three-avbd: ${message}`);
  }

  private checkJointRoom(): void {
    const used = this.pendingJoints.length + this.joints.size + this.pendingWorldJoints.length + this.worldJoints.size;
    if (this.fixed && used >= this.fixed.joints) throw new StorageCapacityError('joints', used + 1, this.fixed.joints);
  }

  private checkPair(a: Body, b: Body, what: string): void {
    this.assertLive(what);
    assertOwner(this, a);
    assertOwner(this, b);
    if (!a.alive || !b.alive) throw new Error(`${what}: both bodies must be in the world`);
  }

  onBreak(listener: (joint: Joint) => void): () => void {
    this.breakListeners.add(listener);
    return () => this.breakListeners.delete(listener);
  }

  onContact(listener: (event: ContactEvent) => void): () => void {
    this.contactListeners.add(listener);
    return () => this.contactListeners.delete(listener);
  }

  get droppedContactEvents(): number {
    return this.droppedEvents;
  }

  get contactSetOverflows(): number {
    return this.contactOverflows;
  }

  rewatch(body: Body): void {
    assertOwner(this, body);
    if (body.alive) this.rewatches.add(body.index);
  }

  removeJoint(joint: Joint): void {
    if (joint.slot < 0) {
      this.pendingJoints = this.pendingJoints.filter((j) => j !== joint);
      return;
    }
    this.joints.delete(joint);
    this.solver.releaseJoints([joint.slot]);
  }

  get stepCount(): number {
    return this.steps;
  }

  get droppedTime(): number {
    return this.dropped;
  }

  update(seconds: number): number {
    this.assertLive('update');
    this.owed += checkDelta(seconds);
    this.stepsThisUpdate = Math.max(1, Math.min(this.maxSubsteps, Math.floor(this.owed / this.dt)));
    let n = 0;
    while (this.owed >= this.dt && n < this.maxSubsteps) {
      this.step();
      this.owed -= this.dt;
      n++;
    }
    this.stepsThisUpdate = 1;
    const carried = Math.min(this.owed, this.dt);
    this.dropped += this.owed - carried;
    this.owed = carried;
    return n;
  }

  step(options: StepOptions = {}): void {
    this.assertLive('step');
    this.assertSdfReady();
    const movingKinematics = [...this.moves, ...this.sliding.keys()].some(body => body.enabled);
    this.flush();
    this.slide();
    this.push();
    this.solver.step(movingKinematics ? {} : options);
    for (const body of this.coldBodies) if (body.enabled) {
      this.solver.lifecycle[body.index] = 0;
      this.coldBodies.delete(body);
    }
    this.arrive();
    this.steps++;
    if (this.contactGrowTo && !this.reading && !this.retiredWatch) this.growContactWatch();
    if (this.contactWatch && (this.reporting.size || this.contactsLive)) {
      this.contactWatch.run(this.sdfBridge?.contactEventStorage() ?? this.solver.contactStorage, this.solver.manifoldCapacity, this.steps, this.dt);
      this.contactsLive = this.reporting.size > 0;
    }
    if (this.steps % ADAPT_EVERY === 0 && !this.adapting) {
      this.adapting = true;
      const bridge=this.sdfBridge;
      const counters=this.solver.readCounters();
      void counters.catch(error=>{
        if(!this.destroyed)this.gpuError ??= error instanceof Error?error:new Error(String(error));
      });
      const adaptation=bridge
        ? counters.then(counters=>{
          if(this.destroyed||this.sdfBridge!==bridge)return false;
          this.solver.adaptColors(counters);
          return this.sdfBroadphase.autoGrow!==false&&!this.sdfError ? this.adaptSdfCollisions(counters) : false;
        })
        : counters.then(counters=>{
          if(!this.destroyed&&!this.sdfBridge&&this.sdfState==='off')this.solver.adapt(counters);
        });
      const settled=adaptation.catch(error=>{
        if(this.destroyed || this.sdfBridge!==bridge)return;
        const failure=error instanceof Error?error:new Error(String(error));
        if(bridge)this.sdfError=failure;
        else this.gpuError ??= failure;
      });
      void settled.finally(()=>{this.adapting=false;});
    }
    if (this.readbackEvery > 0 && this.steps % this.readbackEvery === 0 && !this.reading) {
      void this.beginRead(this.tracked ?? undefined).then((outcome) => {
        if (outcome.listenerError) console.error('three-avbd: an onContact/onBreak listener threw during an automatic readback (the readback completed):', outcome.listenerError.error);
      }, (error) => {
        if (!this.destroyed) this.gpuError ??= error instanceof Error ? error : new Error(String(error));
      });
    }
  }

  private growContactWatch(): void {
    const old = this.contactWatch!;
    const pairs = this.contactGrowTo;
    this.contactGrowTo = 0;
    const next = new ContactWatch(this.device, this.solver.bodyBuffer, this.maxBodies, pairs, this.contactOptions.events);
    const bodies = this.bodies;
    next.setWatched(bodies.map(b => b.index), bodies.map(b => b.id), bodies.map(b => b.reportContacts));
    this.retiredWatch = old;
    this.contactWatch = next;
    this.contactOptions.pairs = pairs;
  }

  private planContactGrowth(watch: ContactWatch): void {
    if (watch !== this.contactWatch || this.fixed) return;
    const limits = this.device.limits;
    const limit = ContactWatch.maxPairs(Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize));
    const target = Math.min(this.solver.manifoldCapacity, limit);
    if (target > watch.pairs) this.contactGrowTo = Math.max(this.contactGrowTo, target);
  }

  pushesOf(body: Body, standing: boolean): Pushes {
    assertOwner(this, body);
    if (!body.enabled) throw new BodyDisabledError();
    const map = standing ? this.forces : this.impulses;
    let p = map.get(body);
    if (!p) map.set(body, (p = noPush()));
    return p;
  }

  move(body: Body, position: Vec3, rotation?: Quat): void {
    assertOwner(this, body);
    body.target = { position, rotation };
    this.moves.add(body);
  }

  refilter(body: Body): void {
    assertOwner(this, body);
    if (body.alive) this.refilters.add(body.index);
  }

  reaux(body: Body): void {
    assertOwner(this, body);
    if (body.alive) this.reauxes.add(body.index);
  }

  clearForces(body: Body): void {
    assertOwner(this, body);
    this.forces.delete(body);
  }

  private push(): void {
    if (!this.impulses.size && !this.forces.size) return;
    const all = new Map<number, Pushes>();
    for (const [body, p] of this.impulses) if (body.enabled) all.set(body.index, p);
    const dt = this.dt;
    for (const [body, f] of this.forces) {
      if (!body.enabled) continue;
      const p = all.get(body.index) ?? noPush();
      for (let a = 0; a < 3; a++) {
        p.lin[a] += f.lin[a] * dt;
        p.offLin[a] += f.offLin[a] * dt;
        p.moment[a] += f.moment[a] * dt;
      }
      all.set(body.index, p);
    }
    this.pusher.apply(all);
    for (const body of this.impulses.keys()) if (body.enabled) this.impulses.delete(body);
  }

  flushCommands(): void { this.assertLive('flushCommands'); this.flush(); }

  private flush(): void {
    for (const j of [...this.worldJoints, ...this.pendingWorldJoints]) if (j.policy === 'inertial-hard') this.validateWorldAnchor(j.body, j.anchorWorld, j.anchorBody);
    const full = [...this.appends, ...this.rewrites.values()].filter((b): b is Body => b !== null);
    if (this.appends.length) {
      const count = this.solver.bodyCount;
      const first = this.solver.addBodies(this.appends.map((b, k) => b ? this.rigid(b) : this.vacantRigid(count + k)));
      if (first !== count) throw new Error('three-avbd: body slots out of step with the solver');
      this.appends = [];
    }
    if (this.rewrites.size) {
      const list = [...this.rewrites].sort((x, y) => x[0] - y[0]);
      this.solver.rewriteBodies(
        list.map(([index]) => index),
        list.map(([index, b]) => b ? this.rigid(b) : this.vacantRigid(index)),
      );
      this.rewrites.clear();
    }
    for (const body of full) this.reauxes.add(body.index);
    for (const body of full) if (body.alive && (!body.enabledState || this.coldBodies.has(body))) this.lifecycleDirty.add(body);
    const resetting = [...this.resets].filter(body => body.alive);
    if (resetting.length) {
      this.resetter ??= new BodyReset(this.device, this.solver.bodyBuffer, this.maxBodies);
      this.resetter.apply(resetting.map(body => body.index));
    }
    this.resets.clear();
    for (const [body, patch] of this.patches) {
      if (body.alive) this.solver.patchBody(body.index, patch.fields, this.rigid(body), patch.fixed);
    }
    this.patches.clear();
    for (const body of this.lifecycleDirty) if (body.alive) {
      this.solver.setLifecycle(body.index, (body.enabledState ? 0 : BODY_DISABLED) | (this.coldBodies.has(body) ? BODY_COLD : 0));
    }
    this.lifecycleDirty.clear();
    if (this.vacancies.size) {
      const list = [...this.vacancies].filter(index => !this.slots[index]).sort((x, y) => x - y);
      for (const index of list) this.solver.setLifecycle(index, BODY_DISABLED);
      this.solver.setFilters(list, list.map(() => 0), list.map(() => 0));
      this.vacancies.clear();
    }
    if (this.rewatches.size) {
      const list = [...this.rewatches];
      for (const index of list) {
        const b = this.slots[index];
        if (b?.reportContacts) this.reporting.add(b);
        else if (b) this.reporting.delete(b);
      }
      const creating = !this.contactWatch && this.reporting.size > 0;
      if (creating) this.contactWatch = new ContactWatch(this.device, this.solver.bodyBuffer, this.maxBodies, this.contactOptions.pairs, this.contactOptions.events);
      if (this.contactWatch) {
        const indices = creating ? this.bodies.map(b => b.index) : list;
        const bodies = indices.map(index => this.slots[index]);
        this.contactWatch.setWatched(indices, bodies.map(b => b?.id ?? 0), bodies.map(b => !!b?.reportContacts));
      }
      this.rewatches.clear();
    }
    if (this.refilters.size) {
      const list = [...this.refilters].map(index => this.slots[index]).filter((b): b is Body => !!b?.alive).sort((x, y) => x.index - y.index);
      this.solver.setFilters(
        list.map((b) => b.index),
        list.map((b) => b.group),
        list.map((b) => b.collidesWith),
      );
      this.refilters.clear();
    }
    if (this.reauxes.size) {
      const list = [...this.reauxes].sort((x, y) => x - y);
      const occupant = (index: number) => { const b = this.slots[index]; return b?.alive ? b : null; };
      this.solver.setBodyAux(
        list,
        list.map(index => occupant(index)?.gravityScale ?? 1),
        list.map(index => occupant(index)?.damping.linear ?? 0),
        list.map(index => occupant(index)?.damping.angular ?? 0),
      );
      if (this.solver.nativeSensorsActive) this.solver.setNativeSensorFlags(list, list.map(index => occupant(index)?.sensor ?? false));
      this.reauxes.clear();
    }
    if (this.pendingJoints.length) {
      const pending = this.pendingJoints;
      this.pendingJoints = [];
      try {
        const springs = pending.filter((j) => j.type === 'spring');
        const joints = pending.filter((j) => j.type !== 'spring');
        const placed = (list: Joint[], slots: number[]) =>
          list.forEach((j, k) => {
            j.slot = slots[k];
            j.placed = ++this.placements;
            this.joints.add(j);
          });
        if (joints.length) {
          placed(
            joints,
            this.solver.appendJoints(
              joints.map((j) => ({
                a: j.a.index,
                b: j.b.index,
                rA: j.anchorA,
                rB: j.anchorB,
                angular: j.type === 'ball' ? 0 : undefined,
                fracture: j.breakForce,
                linear: j.breakOnPull,
                rest: j.restRotation ?? undefined,
                yield: j.yieldForce < Infinity ? j.yieldForce : undefined,
                breakBend: j.breakBend < Infinity ? j.breakBend : undefined,
              })),
            ),
          );
        }
        if (springs.length) placed(springs, this.solver.appendSprings(springs.map((j) => ({ a: j.a.index, b: j.b.index, rA: j.anchorA, rB: j.anchorB, stiffness: j.stiffness, rest: j.rest }))));
      } finally {
        for (const j of pending) if (j.slot < 0) j.remove();
      }
    }
    if (this.pendingWorldJoints.length) {
      const pending = this.pendingWorldJoints;
      this.pendingWorldJoints = [];
      try {
        for (const joint of pending) {
          joint.slot = this.solver.appendWorldJoint(joint.body.index, joint.anchorWorld, joint.anchorBody, joint.policy);
          this.worldJoints.add(joint);
        }
      } finally {
        for (const joint of pending) if (joint.slot < 0) this.removeWorldJoint(joint);
      }
    }
    for (const [joint, point] of this.worldRetargets) {
      if (this.worldJoints.has(joint)) this.solver.setWorldAnchor(joint.slot, point);
    }
    this.worldRetargets.clear();
  }

  private slide(): void {
    for (const b of this.moves) {
      if (b.enabled && b.target) { this.sliding.set(b, this.stepsThisUpdate); this.moves.delete(b); }
    }
    if (!this.sliding.size) return;
    this.mover ??= new BodyMover(this.device, this.solver.bodyBuffer, this.maxBodies);
    this.mover.apply([...this.sliding].filter(([body]) => body.enabled).map(([body, left]) => ({ index: body.index, ...body.target!, left, dt: this.dt })));
  }

  private arrive(): void {
    for (const [body, left] of this.sliding) {
      if (!body.enabled) continue;
      if (left > 1) { this.sliding.set(body, left - 1); continue; }
      const target = body.target!;
      const patch = { position: target.position, ...(target.rotation ? { rotation: target.rotation } : {}), velocity: [0, 0, 0], angularVelocity: [0, 0, 0] };
      const fields = new Set<BodyField>(['position', 'velocity', 'angularVelocity']);
      if (target.rotation) fields.add('rotation');
      body.state = { ...body.state, ...patch } as Required<BodyState>;
      this.solver.patchBody(body.index, fields, this.rigid(body), false, false);
      body.written = ++this.writes;
      for (const field of fields) body.revisions[field] = body.written;
      body.target = null;
      this.sliding.delete(body);
    }
  }

  private rigid(body: Body, fixed = body.fixed): Rigid {
    const parked = !body.alive;
    const density = fixed || parked ? 0 : body.density;
    const { position, rotation, velocity, angularVelocity } = body.state;
    const r =
      parked ? new Rigid(this.scratch, [0.1, 0.1, 0.1], 0, 0, position)
      : body.shape === 'sphere' ? sphere(this.scratch, body.size[0] / 2, density, body.friction, position, velocity)
      : body.solverHull ? hull(this.scratch, body.solverHull, density, body.friction, position, rotation, velocity)
      : new Rigid(this.scratch, body.size, density, body.friction, position, velocity);
    if (!parked && !fixed && body.massProperties) {
      r.mass = body.massProperties.mass; r.moment.set(body.massProperties.moments);
    }
    r.positionAng.set(normalised(rotation));
    if (!parked) r.velocityAng.set(angularVelocity);
    this.scratch.bodies.length = 0;
    return r;
  }

  private vacantRigid(index: number): Rigid {
    const r = new Rigid(this.scratch, [0.1, 0.1, 0.1], 0, 0, [PARK + 2 * index, PARK, PARK]);
    this.scratch.bodies.length = 0;
    return r;
  }

  async raycast(origin: Vec3, direction: Vec3, options: RaycastOptions = {}): Promise<RayHit | null> {
    return (await this.raycasts([{ origin, direction, maxDistance: options.maxDistance }], options))[0];
  }

  async raycasts(rays: Ray[], options: { ignore?: Body[]; collidesWith?: number } = {}): Promise<(RayHit | null)[]> {
    this.assertLive('raycasts');
    for (const body of options.ignore ?? []) assertOwner(this, body);
    this.assertSdfReady();
    this.flush();
    const queriedBodies=this.slots.slice(0,this.solver.bodyCount);
    const ignored = (options.ignore ?? []).filter(b => b.alive && queriedBodies[b.index] === b).map(b => b.index);
    if(!this.sdfBridge) this.raycaster ??= new Raycaster(this.device);
    const raw = await (this.sdfBridge ? this.sdfBridge.raycasts(rays, ignored, options.collidesWith ?? 0xffffffff) : this.raycaster!.cast(
      this.solver.bodyBuffer,
      this.solver.hullStorage,
      this.solver.filterStorage,
      this.solver.bodyCount,
      rays,
      ignored,
      options.collidesWith ?? 0xffffffff,
    ));
    return raw.map((h) => (h ? { body: queriedBodies[h.index] ?? null, distance: h.distance, point: h.point, normal: h.normal } : null));
  }

  read(bodies?: Body[]): Promise<ReadResult> {
    const outcome = this.beginRead(bodies);
    if (outcome === this.reading && this.readingResult) return this.readingResult;
    const result = outcome.then((landed) => {
      if (landed.listenerError) throw landed.listenerError.error;
      return { step: landed.step };
    });
    if (outcome === this.reading) this.readingResult = result;
    return result;
  }

  private beginRead(bodies?: Body[]): Promise<ReadOutcome> {
    for (const body of bodies ?? []) assertOwner(this, body);
    bodies = bodies?.slice();
    if (this.destroyed) return Promise.reject(new Error('World destroyed: read after destroy()'));
    if (this.gpuError) return Promise.reject(this.gpuError);
    if (this.reading) {
      if (this.readCovers(bodies)) return this.reading;
      return this.reading.catch(() => undefined).then(() => this.beginRead(bodies));
    }
    this.flush();
    const writes = this.writes;
    this.readingSlots = bodies ? new Set(bodies.map((b) => b.index)) : null;
    this.readingWrites = writes;
    const step = this.readingStep = this.steps;
    const watched = this.jointsWanted || [...this.joints].some((j) => j.breakable || j.yieldForce < Infinity);
    this.jointsWanted = false;
    const placed = this.placements;
    const watch = this.contactWatch;
    const retired = this.retiredWatch;
    const identities = watch || retired ? this.retiredBodies.snapshot(this.bodies) : null;
    this.reading = (async () => {
      const [, joints, before, now] = await Promise.all([
        this.readBodies(bodies, writes),
        watched ? this.solver.readJoints() : Promise.resolve(null),
        retired?.read() ?? Promise.resolve(null),
        watch?.read() ?? Promise.resolve(null),
      ]);
      if (retired && this.retiredWatch === retired) {
        retired.destroy();
        this.retiredWatch = null;
      }
      if (this.destroyed) throw new Error('World destroyed: read in flight at destroy()');
      const breakListeners = [...this.breakListeners], contactListeners = [...this.contactListeners];
      let listenerError: { error: unknown } | undefined;
      const call = <T>(listener: (value: T) => void, value: T) => {
        try {
          listener(value);
        } catch (error) {
          if (listenerError) console.error('three-avbd: another onContact/onBreak listener threw in the same readback:', error);
          else listenerError = { error };
        }
      };
      const contacts = before && now ? { events: [...before.events, ...now.events], dropped: before.dropped + now.dropped, full: before.full || now.full } : (now ?? before);
      if (contacts?.full) {
        this.contactOverflows++;
        if (now?.full && watch) this.planContactGrowth(watch);
      }
      if (joints) {
        const broken: Joint[] = [];
        const state: JointState = { linear: 0, angular: 0, broken: false, rest: [0, 0, 0, 1], bend: 0 };
        for (const j of this.joints) {
          if (j.type === 'spring' || j.placed > placed) continue;
          decodeJoint(joints, j.slot, state);
          j.update(state);
          if (state.broken && j.breakable) broken.push(j);
        }
        if (broken.length) {
          for (const j of broken) {
            this.joints.delete(j);
            j.markBroken();
          }
          this.solver.releaseJoints(broken.map((j) => j.slot));
          for (const j of broken) for (const listener of breakListeners) call(listener, j);
        }
      }
      if (contacts) {
        this.droppedEvents += contacts.dropped;
        const events: ContactEvent[] = [];
        for (const e of orderedEvents(contacts.events)) {
          const a = identities?.get(e.a), b = identities?.get(e.b);
          if (!a || !b) { this.droppedEvents++; continue; }
          events.push({ type: e.kind === BEGIN ? 'begin' : 'end', a, b, point: e.point, normal: e.normal, impulse: e.impulse, step: e.step });
        }
        for (const event of events) for (const listener of contactListeners) call(listener, event);
      }
      this.retiredBodies.drain(step);
      return listenerError ? { step, listenerError } : { step };
    })().finally(() => {
      this.reading = null;
      this.readingResult = null;
      this.readingSlots = null;
    });
    return this.reading;
  }

  private readCovers(bodies: Body[] | undefined): boolean {
    if (!sameReadStep(this.steps, this.readingStep)) return false;
    if (!bodies) return this.readingSlots === null && this.readingWrites === this.writes;
    return bodies.every((b) => !b.alive || (b.written <= this.readingWrites && (this.readingSlots === null || this.readingSlots.has(b.index))));
  }

  async readJoints(): Promise<void> {
    this.assertLive('readJoints');
    while (this.reading) await this.reading;
    this.jointsWanted = true;
    await this.read([]);
  }

  track(bodies: Body[] | null): void {
    for (const body of bodies ?? []) assertOwner(this, body);
    this.tracked = bodies?.slice() ?? null;
  }

  private async readBodies(bodies: Body[] | undefined, writes: number): Promise<void> {
    if (!bodies) {
      const data = await this.solver.readBodies();
      if (this.destroyed) return;
      this.snapshot.set(data);
      this.readAt.fill(writes, 0, data.length / BODY_FLOATS);
      return;
    }
    const indices = [...new Set(bodies.filter((b) => b.alive && b.index < this.solver.bodyCount).map((b) => b.index))].sort((x, y) => x - y);
    if (!indices.length) return;
    const bytes = BODY_FLOATS * 4;
    const staging = this.device.createBuffer({ size: indices.length * bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = this.device.createCommandEncoder({ label: 'read bodies' });
    for (let k = 0; k < indices.length; ) {
      let e = k + 1;
      while (e < indices.length && indices[e] === indices[e - 1] + 1) e++;
      encoder.copyBufferToBuffer(this.solver.bodyBuffer, indices[k] * bytes, staging, k * bytes, (e - k) * bytes);
      k = e;
    }
    this.device.queue.submit([encoder.finish()]);
    let data: Float32Array;
    try {
      await staging.mapAsync(GPUMapMode.READ);
      data = new Float32Array(staging.getMappedRange().slice(0));
    } finally {
      staging.destroy();
    }
    if (this.destroyed) return;
    indices.forEach((index, k) => {
      this.snapshot.set(data.subarray(k * BODY_FLOATS, (k + 1) * BODY_FLOATS), index * BODY_FLOATS);
      this.readAt[index] = writes;
    });
  }

  stateOf(body: Body, offset: number, n: number): number[] {
    assertOwner(this, body);
    const field: BodyField = offset === B_POS ? 'position' : offset === B_ROT ? 'rotation' : offset === B_VEL ? 'velocity' : 'angularVelocity';
    if (body.frozen) return [...body.frozen[field]];
    const o = body.index * BODY_FLOATS + offset;
    return observedField(body.state[field], body.revisions[field], this.snapshot.subarray(o, o + n), this.readAt[body.index]);
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed=true;
    this.pendingWorldJoints = [];
    this.worldJoints.clear();
    this.worldRetargets.clear();
    for (const reservation of [...this.reservations]) this.releaseReservation(reservation);
    this.hullPins.clear();
    this.pusher.destroy();
    this.mover?.destroy();
    this.resetter?.destroy();
    this.contactWatch?.destroy();
    this.retiredWatch?.destroy();
    this.retiredWatch = null;
    this.solver.destroy();
    for (const release of this.storageReleases) release();
  }
}
