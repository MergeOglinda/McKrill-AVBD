export interface Progress {
  readonly step: number;
  readonly dt: number;
  readonly paused: boolean;
  readonly pushes: number;
  readonly pushQueued: boolean;
}

export function progressLine(p: Progress): string {
  const parts = [`step ${p.step} · t = ${(p.step * p.dt).toFixed(2)} s · ${p.paused ? 'paused' : 'live'}`];
  if (p.pushes > 0) parts.push(`${p.pushes} ${p.pushes === 1 ? 'push' : 'pushes'}`);
  if (p.pushQueued && p.paused) parts.push('push queued: the lower ring moves when you press Play');
  return parts.join(' · ');
}

export const PROGRESS_MIN_INTERVAL_MS = 250;

export function shouldWriteProgress(shown: string, next: string, shownAt: number, now: number | undefined): boolean {
  if (next === shown) return false;
  return now === undefined || now - shownAt >= PROGRESS_MIN_INTERVAL_MS;
}
