import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, World, recommendedLimits, type Vec3 } from '../src/lib/index.ts';
import { bakeVoxelSdfAsync, finalizeSdf } from '../src/lib/sdf.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const MODULE = .15, DEPTH = .32, INPUT_TEETH = 24, OUTPUT_TEETH = 16;
const DISTANCE = MODULE * (INPUT_TEETH + OUTPUT_TEETH) / 2;
const CENTERS: Vec3[] = [[-DISTANCE / 2, 0, 0], [DISTANCE / 2, 0, 0]];
const rotationZ = (a: number): [number, number, number, number] => [0, 0, Math.sin(a / 2), Math.cos(a / 2)];

function gearShape(teeth: number) {
  const pitch = MODULE * teeth / 2, base = pitch * Math.cos(25 * Math.PI / 180);
  const root = Math.max(base, pitch - 1.25 * MODULE), tip = pitch + MODULE;
  const inv = (r: number) => { const t = Math.sqrt(Math.max(0, (r / base) ** 2 - 1)); return t - Math.atan(t); };
  const flank = (r: number) => Math.PI / (2 * teeth) - .012 / pitch + inv(pitch) - inv(r);
  const points: [number, number][] = [];
  const point = (r: number, a: number) => points.push([r * Math.cos(a), r * Math.sin(a)]);
  for (let k = 0; k < teeth; k++) {
    const a = k * 2 * Math.PI / teeth;
    point(pitch - 1.25 * MODULE, a - Math.PI / teeth);
    for (let j = 0; j <= 8; j++) { const r = root + (tip - root) * j / 8; point(r, a - flank(r)); }
    for (let j = 8; j >= 0; j--) { const r = root + (tip - root) * j / 8; point(r, a + flank(r)); }
  }
  const shape = new THREE.Shape(points.map(([x, y]) => new THREE.Vector2(x, y)));
  shape.closePath();
  const geometry = new THREE.ExtrudeGeometry(shape, { depth: DEPTH, bevelEnabled: false });
  geometry.translate(0, 0, -DEPTH / 2);
  return geometry;
}

async function prepare(teeth: number) {
  const geometry = gearShape(teeth);
  const baked = await bakeVoxelSdfAsync(geometry, { resolution: 80 });
  if (!baked.watertight) throw new Error(`Gear bake: ${baked.warnings.join(', ')}`);
  const props = finalizeSdf(baked.field, { candidateCount: 1200 });
  const com = props.centerOfMass;
  geometry.translate(-com[0], -com[1], -com[2]);
  const density = 1;
  const massProperties = { mass: props.volume * density, moments: [0, 4, 8].map(i => props.inertia[i] * density) as Vec3 };
  return { geometry, field: baked.field, massProperties };
}

const startup = startExample(status);
try {
  requireWebGpu();
  const renderer = startup.own(new THREE.WebGPURenderer({ antialias: true, requiredLimits: await recommendedLimits() }), releaseRenderer);
  renderer.setPixelRatio(devicePixelRatio);
  renderer.setSize(innerWidth, innerHeight);
  document.body.append(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x101216);
  const camera = new THREE.PerspectiveCamera(40, innerWidth / innerHeight, .1, 100);
  camera.position.set(0, -2, 7);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  scene.add(new THREE.HemisphereLight(0xdde8ff, 0x302820, 2));
  const sun = new THREE.DirectionalLight(0xffffff, 2.5);
  sun.position.set(-3, 5, 8);
  scene.add(sun);

  const gears = [await prepare(INPUT_TEETH), await prepare(OUTPUT_TEETH)];
  status.textContent = 'Starting…';
  const world = startup.own(await World.create({ renderer, maxBodies: 4, gravity: [0, 0, 0], iterations: 20, dt: 1 / 120 }), w => w.destroy());

  const angles = [0, Math.PI - Math.PI / OUTPUT_TEETH];
  const support = world.addBox({ size: [1, 1, 1], fixed: true, collidesWith: 0, group: 0 })!;
  const [input, output] = gears.map((gear, i) => world.addBox({
    size: [1, 1, 1],
    position: CENTERS[i], rotation: rotationZ(angles[i]), fixed: i === 0,
    massProperties: gear.massProperties, friction: .05,
  })!);
  for (const z of [-.65, .65]) world.addJoint(support, output, { type: 'ball', anchorA: [CENTERS[1][0], 0, z], anchorB: [0, 0, z] });

  await world.enableSdfCollisions([{ body: input, field: gears[0].field }, { body: output, field: gears[1].field }], {
    cacheSize: 4, randomSamples: 1, maxIterations: 60, tolerance: .001, epsilon: .0004,
    margin: .008, allowedPenetration: .001, alpha: .001, meshVertexContacts: true, refreshDeeperContacts: true,
  });

  const colors = [0xeac46a, 0x74bed0];
  gears.forEach((gear, i) => scene.add(new BodyMesh(world, { bodies: [[input, output][i]], geometry: gear.geometry,
    material: new THREE.MeshStandardNodeMaterial({ color: colors[i], metalness: .4, roughness: .35 }) })));

  const SPEED = 2 * Math.PI / 10;
  let angle = 0, owed = 0, reading = false, last = performance.now();
  await startup.animate(renderer, (time) => {
    owed = Math.min(owed + (time - last) / 1000, 4 * world.dt);
    last = time;
    while (owed >= world.dt) {
      angle += SPEED * world.dt;
      input.moveTo(CENTERS[0], rotationZ(angles[0] + angle));
      world.step();
      owed -= world.dt;
    }
    if (!reading) {
      reading = true;
      startup.guard(world.read([output]).then(() => {
        if (startup.stopped) return;
        const ratio = output.angularVelocity[2] / SPEED;
        status.textContent = `input ${(SPEED * 60 / (2 * Math.PI)).toFixed(1)} rpm · output ${(output.angularVelocity[2] * 60 / (2 * Math.PI)).toFixed(1)} rpm · ratio ${ratio.toFixed(2)}`;
        setTimeout(() => { reading = false; }, 250);
      }));
    }
    controls.update();
    renderer.render(scene, camera);
  });
  const resize = () => {
    if (startup.stopped) return;
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(innerWidth, innerHeight);
  };
  addEventListener('resize', resize);
  startup.own(resize, callback => removeEventListener('resize', callback));
  Object.assign(window, { world });
} catch (error) {
  await startup.fail(error);
}
