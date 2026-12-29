import type { Dimension } from './scene-menu.ts';

interface Rate {
  base: number;
  perBody: number;
}
type Stage = 'build' | 'solver' | 'warm';

const DEFAULTS: Record<Dimension, Record<Stage, Rate>> = {
  '3d': { build: { base: 20, perBody: 0.0015 }, solver: { base: 40, perBody: 0.026 }, warm: { base: 250, perBody: 0.001 } },
  '2d': { build: { base: 20, perBody: 0.004 }, solver: { base: 40, perBody: 0.006 }, warm: { base: 150, perBody: 0.0005 } },
};
const KEY = (dim: Dimension) => `avbd-build-rates-${dim}-v1`;

const nextFrame = () => new Promise<void>((r) => requestAnimationFrame(() => setTimeout(r, 0)));

export class BuildProgress {
  private readonly root: HTMLElement;
  private readonly text: HTMLElement;
  private readonly fill: HTMLElement;
  private readonly rates: Record<Stage, Rate>;
  private current: { stage: Stage; t0: number; bodies: number } | null = null;

  private readonly dim: Dimension;

  constructor(dim: Dimension) {
    this.dim = dim;
    this.root = document.querySelector<HTMLElement>('#building') ?? document.body.appendChild(document.createElement('div'));
    this.root.id = 'building';
    this.root.className = 'panel build-progress';
    this.root.setAttribute('role', 'progressbar');
    this.root.setAttribute('aria-label', 'Building the scene');
    this.root.innerHTML = '<span class="text"></span><div class="track"><div class="fill"></div></div>';
    this.root.hidden = true;
    this.text = this.root.querySelector('.text')!;
    this.fill = this.root.querySelector('.fill')!;
    let saved: Partial<Record<Stage, Rate>> = {};
    try {
      saved = JSON.parse(localStorage.getItem(KEY(dim)) ?? '{}');
    } catch {
    }
    this.rates = { ...DEFAULTS[dim], ...saved };
  }

  begin(): void {
    this.current = null;
    this.fill.style.transition = 'none';
    this.fill.style.transform = 'scaleX(0)';
    this.root.hidden = false;
    void this.fill.offsetWidth;
  }

  async stage(stage: Stage, text: string, to: number, bodies: number): Promise<void> {
    this.learn();
    const rate = this.rates[stage];
    const ms = rate.base + rate.perBody * bodies;
    this.text.textContent = text;
    this.fill.style.transition = `transform ${Math.round(ms * 1.15)}ms cubic-bezier(0.25, 0.7, 0.35, 1)`;
    this.fill.style.transform = `scaleX(${to})`;
    this.root.setAttribute('aria-valuenow', String(Math.round(to * 100)));
    this.root.setAttribute('aria-valuetext', text);
    this.current = { stage, t0: performance.now(), bodies };
    await nextFrame();
  }

  set(fraction: number, text: string): void {
    this.current = null;
    this.text.textContent = text;
    this.fill.style.transition = 'transform 150ms linear';
    this.fill.style.transform = `scaleX(${fraction})`;
    this.root.setAttribute('aria-valuenow', String(Math.round(fraction * 100)));
    this.root.setAttribute('aria-valuetext', text);
  }

  done(): void {
    this.learn();
    this.root.hidden = true;
  }

  private learn(): void {
    if (!this.current) return;
    const { stage, t0, bodies } = this.current;
    this.current = null;
    if (bodies < 10_000) return;
    const ms = performance.now() - t0;
    const rate = this.rates[stage];
    const perBody = Math.max(0, ms - rate.base) / Math.max(bodies, 1);
    this.rates[stage] = { base: rate.base, perBody: 0.5 * rate.perBody + 0.5 * perBody };
    try {
      localStorage.setItem(KEY(this.dim), JSON.stringify(this.rates));
    } catch {
    }
  }
}
