import { execFileSync } from 'node:child_process';
import { realpathSync } from 'node:fs';

export interface GitChangeCounts {
  entries: number;
  tracked: number;
  untracked: number;
  staged: number;
  unstaged: number;
  renamed: number;
  conflicted: number;
}

export type GitProvenance =
  | { source: 'git'; head: string; dirty: boolean; changes: GitChangeCounts }
  | { source: 'unknown'; head: null; dirty: null; reason: string };

const UNMERGED = new Set(['DD', 'AU', 'UD', 'UA', 'DU', 'AA', 'UU']);

export function countStatusEntries(porcelainZ: string): GitChangeCounts {
  const c: GitChangeCounts = { entries: 0, tracked: 0, untracked: 0, staged: 0, unstaged: 0, renamed: 0, conflicted: 0 };
  const tokens = porcelainZ.split('\0');
  for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i];
    if (token.length === 0) continue;
    const xy = token.slice(0, 2), x = xy[0], y = xy[1];
    if (xy === '!!') continue;
    if (x === 'R' || x === 'C' || y === 'R' || y === 'C') { i++; c.renamed++; }
    c.entries++;
    if (xy === '??') { c.untracked++; continue; }
    c.tracked++;
    if (UNMERGED.has(xy)) { c.conflicted++; continue; }
    if (x !== ' ') c.staged++;
    if (y !== ' ') c.unstaged++;
  }
  return c;
}

function unavailableReason(e: unknown): string {
  const err = e as { stderr?: string; code?: string; message?: string };
  if (err.code === 'ENOENT') return 'git not found';
  if (err.code === 'ENOBUFS') return 'git status output too large';
  if (err.message === NOT_ROOT) return NOT_ROOT;
  if (/not a git repository/i.test(err.stderr ?? '')) return 'not a Git checkout';
  return 'git metadata unreadable';
}
const NOT_ROOT = 'not the root of a Git checkout';

export function gitProvenance(root: string): GitProvenance {
  const git = (...args: string[]) => execFileSync('git', ['-C', root, ...args], {
    encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], maxBuffer: 16 * 1024 * 1024, env: { ...process.env, LC_ALL: 'C' },
  });
  try {
    if (realpathSync(git('rev-parse', '--show-toplevel').trim()) !== realpathSync(root)) throw new Error(NOT_ROOT);
    const head = git('rev-parse', 'HEAD').trim();
    const changes = countStatusEntries(git('status', '--porcelain=v1', '-z', '--untracked-files=normal'));
    return { source: 'git', head, dirty: changes.entries > 0, changes };
  } catch (e) {
    return { source: 'unknown', head: null, dirty: null, reason: unavailableReason(e) };
  }
}
