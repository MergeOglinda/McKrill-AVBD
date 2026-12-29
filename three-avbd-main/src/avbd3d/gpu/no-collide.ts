export const IGNORE_SLOT = 0xffffffff;

export type NoCollideEntry = [hi: number, lo: number, slot: number];

const by = (x: NoCollideEntry, y: NoCollideEntry) => x[0] - y[0] || x[1] - y[1];

export class NoCollideTable {
  private entries: NoCollideEntry[] = [];
  private pending: NoCollideEntry[] = [];
  private released = new Set<number>();
  dirty = true;

  add(a: number, b: number, slot: number): void {
    this.pending.push([Math.max(a, b), Math.min(a, b), slot]);
    this.dirty = true;
  }

  release(slots: Iterable<number>): void {
    const gone = new Set(slots);
    if (!gone.size) return;
    for (const slot of gone) this.released.add(slot);
    if (this.pending.length) this.pending = this.pending.filter((e) => !gone.has(e[2]));
    this.dirty = true;
  }

  flush(): readonly NoCollideEntry[] {
    if (!this.dirty) return this.entries;
    const kept = this.released.size ? this.entries.filter((e) => !this.released.has(e[2])) : this.entries;
    this.released.clear();
    const fresh = this.pending.sort(by);
    this.pending = [];
    const merged: NoCollideEntry[] = [];
    for (let i = 0, k = 0; i < kept.length || k < fresh.length; ) {
      if (k >= fresh.length || (i < kept.length && by(kept[i], fresh[k]) <= 0)) merged.push(kept[i++]);
      else merged.push(fresh[k++]);
    }
    this.entries = merged;
    this.dirty = false;
    return merged;
  }
}
