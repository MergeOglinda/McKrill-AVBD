import { writeFileSync } from 'node:fs';
import { BENCH_CASES, type BenchReport, type BenchResult, measureCase } from '../src/avbd3d/bench-cases.ts';
import { PHASES } from '../src/avbd3d/gpu/solver.ts';
import { device, skip } from './gpu-device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const args = process.argv.slice(2);
const option = (name: string) => {
  const i = args.indexOf(name);
  return i >= 0 ? args.splice(i, 2)[1] : undefined;
};
const jsonPath = option('--json');
const machine = option('--machine');
const only = (args[0] ?? 'small,paper').split(',');
const info = device.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.device, info?.description].filter(Boolean).join(' · ') || 'unknown adapter';
console.log(`adapter: ${adapter}`);

const results: BenchResult[] = [];
for (const c of BENCH_CASES) {
  if (!only.includes(c.tier) && !only.includes(c.name)) continue;
  const r = await measureCase(device, c);
  results.push(r);
  const gpu = r.gpu ? `GPU ${r.gpu.total.toFixed(2)} = ${PHASES.map((p) => `${p} ${r.gpu![p].toFixed(2)}`).join(', ')}` : 'GPU —';
  console.log(
    `${r.scene.padEnd(30)} ${String(r.iterations).padStart(2)} it ${String(r.bodies).padStart(7)} bodies ${String(r.contacts).padStart(8)} contacts ` +
      `${String(r.colors).padStart(2)} colours (clashes ${r.clashes}, overflow ${r.overflow}): wall ${r.wallMs.toFixed(2)} ms/step | ${gpu}` +
      `${r.paper ? ` | paper ${r.paper}` : ''}${r.error ? ` | ERROR ${r.error}` : ''} [${(r.gpuBytes / 2 ** 20).toFixed(0)} MB of buffers, built in ${(r.buildMs / 1000).toFixed(1)} s]`,
  );
}
if (jsonPath) {
  const report: BenchReport = {
    machine: machine ?? adapter,
    adapter,
    source: `headless: Node ${process.version}, Dawn (webgpu package)`,
    date: new Date().toISOString().slice(0, 10),
    timestamps: device.features.has('timestamp-query'),
    results,
  };
  writeFileSync(jsonPath, `${JSON.stringify(report, null, 1)}\n`);
  console.log(`wrote ${jsonPath}`);
}
process.exit(0);
