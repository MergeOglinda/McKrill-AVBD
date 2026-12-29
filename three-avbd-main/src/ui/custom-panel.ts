import { confirmHeavy, type DeviceBudget } from './device-budget.ts';
import type { PanelSpec } from './scene-panel.ts';

export const bodies = (n: number): string =>
  n >= 1e6 ? `${Number((n / 1e6).toPrecision(3))}M` : n >= 1e3 ? `${Number((n / 1e3).toPrecision(3))}k` : String(Math.round(n));

export interface CustomContext {
  current(): { kind: number; bodies: number };
  build(kind: number, bodies: number): void;
  bodyCount(): number;
}

export function customPanel(title: string, kinds: string[], max: number, budget: DeviceBudget | null, ctx: CustomContext): PanelSpec {
  const top = Math.max(2000, Math.min(max, budget?.ceiling ?? max));
  const pending = { ...ctx.current(), bodies: Math.min(ctx.current().bodies, top) };
  return {
    title,
    items: [
      { kind: 'select', label: 'Scene', options: kinds.map((label, value) => ({ label, value })), get: () => pending.kind, set: (v) => (pending.kind = v) },
      { kind: 'range', label: 'Bodies', min: 1000, max: top, log: true, get: () => pending.bodies, set: (v) => (pending.bodies = Math.round(v)), format: bodies },
      ...(budget ? [{ kind: 'readout' as const, label: 'Real time on this GPU', value: () => `up to ${bodies(budget.realtime)}` }] : []),
      { kind: 'readout', label: 'Built', value: () => `${ctx.bodyCount().toLocaleString('en')} bodies` },
      { kind: 'action', label: 'Build', run: () => confirmHeavy(budget, `${kinds[pending.kind]} at ${bodies(pending.bodies)} bodies`, pending.bodies) && ctx.build(pending.kind, pending.bodies) },
    ],
  };
}
