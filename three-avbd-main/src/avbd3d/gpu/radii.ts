export const LARGE_FACTOR = 2;
export const MAX_LARGE = 64;

export function select(a: Float64Array, k: number): number {
  let lo = 0;
  let hi = a.length - 1;
  while (lo < hi) {
    const pivot = a[k];
    let i = lo;
    let j = hi;
    do {
      while (a[i] < pivot) i++;
      while (pivot < a[j]) j--;
      if (i <= j) {
        const t = a[i];
        a[i] = a[j];
        a[j] = t;
        i++;
        j--;
      }
    } while (i <= j);
    if (j < k) lo = i;
    if (k < i) hi = j;
  }
  return a[k];
}

export function largestSmall(radii: Float64Array): number {
  const n = radii.length;
  const median = n > 0 ? select(radii, n >> 1) : 1;
  let maxSmall = 0;
  for (let i = 0; i < n; i++) if (radii[i] <= LARGE_FACTOR * median) maxSmall = Math.max(maxSmall, radii[i]);
  if (n > MAX_LARGE) maxSmall = Math.max(maxSmall, select(radii, n - MAX_LARGE - 1));
  return maxSmall;
}
