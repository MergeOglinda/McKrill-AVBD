export interface ShortcutEvent {
  code: string;
  key: string;
  metaKey: boolean;
  ctrlKey: boolean;
  altKey: boolean;
  target: EventTarget | null;
}

interface TargetLike {
  tagName?: string;
  isContentEditable?: boolean;
  getAttribute?(name: string): string | null;
  matches?(selector: string): boolean;
}

const TEXT_ENTRY = new Set(['INPUT', 'SELECT', 'TEXTAREA']);
const SPACE_TAGS = new Set(['BUTTON', 'SUMMARY']);
const SPACE_ROLES = new Set(['button', 'switch', 'checkbox', 'radio', 'menuitem', 'menuitemcheckbox', 'menuitemradio', 'option', 'tab']);

export function shortcut(e: ShortcutEvent): string | null {
  if (e.metaKey || e.ctrlKey || e.altKey) return null;
  const t = e.target as TargetLike | null;
  if (t && ((t.tagName !== undefined && TEXT_ENTRY.has(t.tagName)) || t.isContentEditable === true)) return null;
  const space = e.code === 'Space' || e.key === ' ';
  if (space && t && operatedBySpace(t) && keyboardFocused(t)) return null;
  return space ? 'Space' : e.code;
}

function operatedBySpace(t: TargetLike): boolean {
  if (t.tagName !== undefined && SPACE_TAGS.has(t.tagName)) return true;
  const role = t.getAttribute?.('role');
  return role !== null && role !== undefined && SPACE_ROLES.has(role);
}

function keyboardFocused(t: TargetLike): boolean {
  try {
    return t.matches?.(':focus-visible') ?? true;
  } catch {
    return true;
  }
}

export function solverUnavailable(solver: string, scene: { gpuOnly?: boolean }, gpuAvailable: boolean): string | null {
  if (solver === 'gpu') return gpuAvailable ? null : 'needs WebGPU';
  return scene.gpuOnly ? 'GPU-only scene' : null;
}

export type Backend3D = 'ref' | 'gpu';

export const backendParams3D = (backend: Backend3D): { matchNearest: boolean; faceBias: boolean } => ({
  matchNearest: backend === 'gpu',
  faceBias: backend === 'gpu',
});
