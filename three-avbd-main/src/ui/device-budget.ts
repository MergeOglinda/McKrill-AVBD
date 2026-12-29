import type { Dimension } from './scene-menu.ts';

export interface DeviceBudget {
  realtime: number;
  limit: number;
  ceiling: number;
  probeMs: number;
  probeBodies: number;
  gpu: string;
}

const REALTIME_MS = 12;
const LIMIT_MS = 28;
const CEILING_MS = 250;
const KEY = (dim: Dimension) => `avbd-device-budget-${dim}-v2`;

export async function timeSteps(device: GPUDevice, step: () => void): Promise<number> {
  const run = async (steps: number) => {
    const t0 = performance.now();
    for (let i = 0; i < steps; i++) step();
    await device.queue.onSubmittedWorkDone();
    return (performance.now() - t0) / steps;
  };
  await run(3);
  return Math.min(await run(8), await run(8), await run(8));
}

export const adapterName = (adapter: GPUAdapter | null): string =>
  adapter?.info ? [adapter.info.vendor, adapter.info.architecture, adapter.info.device, adapter.info.description].filter(Boolean).join(' · ') : 'unknown';

const load = (dim: Dimension): DeviceBudget | null => {
  try {
    return JSON.parse(localStorage.getItem(KEY(dim)) ?? 'null');
  } catch {
    return null;
  }
};
const save = (dim: Dimension, budget: DeviceBudget): void => {
  try {
    localStorage.setItem(KEY(dim), JSON.stringify(budget));
  } catch {
  }
};

export async function deviceBudget(dim: Dimension, gpu: string, probe: (bodies: number) => Promise<number>, sizes: number[]): Promise<DeviceBudget> {
  const cached = load(dim);
  if (cached && cached.gpu === gpu) return cached;
  const notice = document.createElement('div');
  notice.className = 'panel calibrating';
  notice.textContent = 'Measuring this GPU…';
  document.body.append(notice);
  let [bodies, ms] = [sizes[0], await probe(sizes[0])];
  for (const size of sizes.slice(1)) {
    if (ms >= 4) break;
    [bodies, ms] = [size, await probe(size)];
  }
  notice.remove();
  ms = Math.max(ms, 0.05);
  const perBody = ms / bodies;
  const budget = { realtime: Math.floor(REALTIME_MS / perBody), limit: Math.floor(LIMIT_MS / perBody), ceiling: Math.floor(CEILING_MS / perBody), probeMs: ms, probeBodies: bodies, gpu };
  save(dim, budget);
  return budget;
}

export function lowerBudget(dim: Dimension): void {
  const b = load(dim);
  if (b) save(dim, { ...b, realtime: Math.floor(b.realtime / 2), limit: Math.floor(b.limit / 2), ceiling: Math.floor(b.ceiling / 2), probeMs: b.probeMs * 2 });
}

export function forgetBudget(dim: Dimension): void {
  try {
    localStorage.removeItem(KEY(dim));
  } catch {
  }
}

export function bodiesInName(name: string): number {
  const m = /\((\d+(?:\.\d+)?)k\)/.exec(name);
  return m ? Math.round(Number(m[1]) * 1000) : 0;
}

export const stepMs = (budget: DeviceBudget, bodies: number): number => (budget.probeMs * bodies) / budget.probeBodies;

export function heaviness(budget: DeviceBudget | null, bodies: number): string | undefined {
  if (!budget || bodies <= budget.realtime) return undefined;
  return bodies <= budget.limit ? 'slow here' : 'too heavy here';
}

export function confirmHeavy(budget: DeviceBudget | null, name: string, bodies: number): boolean {
  if (!budget || bodies <= budget.limit) return true;
  const ms = stepMs(budget, bodies);
  const rate = ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`;
  const fps = Math.max(1, Math.floor(1000 / (ms + 4)));
  return confirm(
    `${name} is heavy for this device: about ${rate} a step, so around ${fps} fps in slow motion ` +
      `(${bodies.toLocaleString('en')} bodies; this GPU runs about ${budget.realtime.toLocaleString('en')} in real time).\n\n` +
      'Very heavy scenes can freeze the page, or make the system reset the GPU. Load it anyway?',
  );
}

export function watchDeviceLoss(dim: Dimension, device: GPUDevice, scene: () => string): void {
  device.lost.then((info) => {
    if (info.reason === 'destroyed') return;
    lowerBudget(dim);
    const panel = document.createElement('div');
    panel.className = 'panel gpu-lost';
    panel.innerHTML =
      '<strong>The GPU stopped responding</strong><p></p><button type="button">Reload</button>';
    panel.querySelector('p')!.textContent =
      `It was running ${scene()}, which may be too heavy for this device. Reload to continue: this device's limits are now set lower.`;
    panel.querySelector('button')!.addEventListener('click', () => location.reload());
    document.body.append(panel);
  });
}
