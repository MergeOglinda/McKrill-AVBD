import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, World, recommendedLimits, type Body, type Vec3 } from '../src/lib/index.ts';
import { AnalyticField, curvatureSeeds } from '../src/lib/sdf.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const MAJOR = 1.4, MINOR = .35, BALL = .16, COUNT = 40;
const HOLE = MAJOR - MINOR;

const startup = startExample(status);
try {
  requireWebGpu();
  const renderer = startup.own(new THREE.WebGPURenderer({ antialias: true, requiredLimits: await recommendedLimits() }), releaseRenderer);
  renderer.setPixelRatio(devicePixelRatio);
  renderer.setSize(innerWidth, innerHeight);
  renderer.shadowMap.enabled = true;
  document.body.append(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x101216);
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, .1, 100);
  camera.position.set(3.5, 4.5, 5);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  controls.target.set(0, .5, 0);
  scene.add(new THREE.HemisphereLight(0xdde8ff, 0x302820, 1.8));
  const sun = new THREE.DirectionalLight(0xffffff, 2.5);
  sun.position.set(3, 8, 4);
  sun.castShadow = true;
  scene.add(sun);

  const world = startup.own(await World.create({ renderer, maxBodies: COUNT + 4, iterations: 12 }), w => w.destroy());
  world.maxSubsteps = 2;
  const floor = world.addBox({ size: [10, 1, 10], position: [0, -.5, 0], fixed: true })!;

  const torusField = new AnalyticField({ kind: 'torus', majorRadius: MAJOR, minorRadius: MINOR });
  torusField.seeds = curvatureSeeds(torusField, { candidateCount: 500 });
  const ring = world.addBox({ size: [1, 1, 1], position: [0, MINOR, 0], fixed: true })!;

  const start = (i: number): Vec3 => {
    const layer = Math.floor(i / 9), shift = layer % 2 ? .1 : -.1;
    return [(i % 3 - 1) * .4 + shift, 1.2 + layer * .4, (Math.floor(i / 3) % 3 - 1) * .4 + shift];
  };
  const balls: Body[] = [];
  for (let i = 0; i < COUNT; i++) balls.push(world.addSphere({ radius: BALL, position: start(i), friction: .4 })!);

  await world.enableSdfCollisions([{ body: ring, field: torusField }]);

  const ringGeometry = new THREE.TorusGeometry(MAJOR, MINOR, 24, 64);
  ringGeometry.rotateX(Math.PI / 2);
  const ringMesh = new BodyMesh(world, { bodies: [ring], geometry: ringGeometry,
    material: new THREE.MeshStandardNodeMaterial({ color: 0x68c2bc, roughness: .35, metalness: .2 }) });
  const floorMesh = new BodyMesh(world, { bodies: [floor], material: new THREE.MeshStandardNodeMaterial({ color: 0x2b3640, roughness: .9 }) });
  const ballMesh = new BodyMesh(world, { bodies: 'sphere', material: new THREE.MeshStandardNodeMaterial({ color: 0xe3ad60, roughness: .4 }) });
  ringMesh.castShadow = ballMesh.castShadow = true;
  floorMesh.receiveShadow = ringMesh.receiveShadow = true;
  scene.add(ringMesh, floorMesh, ballMesh);

  document.getElementById('again')!.addEventListener('click', () => {
    balls.forEach((ball, i) => ball.set({ position: start(i), velocity: [0, 0, 0], angularVelocity: [0, 0, 0] }));
  });

  let reading = false;
  await startup.animate(renderer, () => {
    world.update(1 / 60);
    if (!reading) {
      reading = true;
      startup.guard(world.read(balls).then(() => {
        if (startup.stopped) return;
        const inside = balls.filter(b => Math.hypot(b.position[0], b.position[2]) < HOLE && b.position[1] < 2 * MINOR).length;
        const above = balls.filter(b => b.position[1] >= 2 * MINOR).length;
        status.textContent = `${inside} inside the ring · ${above} above the rim · ${COUNT - inside - above} escaped`;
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
