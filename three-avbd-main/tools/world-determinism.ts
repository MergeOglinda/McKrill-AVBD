import { lstatSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { arch, cpus, platform, release } from 'node:os';
import { dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { assessAdapter, sanitizeMessage, type AdapterRecord } from '../src/comparison/interlocking-trial.ts';
import { gitProvenance } from '../scripts/git-provenance.ts';
import { finalizeProbeReport, parseProbeArgs, ProbeRefusal, refusedReport, runWorldDeterminism, USAGE, type ProbeConfig, type ProbeHost, type ProbeReport, type ProbeWorld, type WorldSetup } from './world-determinism-core.ts';

export { USAGE };

export function checkOutputTarget(out: string): void {
  let existing = false;
  try { lstatSync(out); existing = true; } catch (e) { if ((e as { code?: string }).code !== 'ENOENT') throw new ProbeRefusal('input', '--json cannot be inspected'); }
  if (existing) throw new ProbeRefusal('input', '--json target already exists; reports never overwrite files');
  try { if (!statSync(dirname(out)).isDirectory()) throw new Error('not a directory'); } catch { throw new ProbeRefusal('input', "--json's directory does not exist"); }
}

export async function worldFactory(device: GPUDevice): Promise<(setup: WorldSetup) => Promise<ProbeWorld>> {
  const { World } = await import('../src/lib/index.ts');
  return async (setup) => World.create({ device, maxBodies: setup.maxBodies, dt: setup.dt, iterations: setup.iterations, gravity: [...setup.gravity], storage: setup.storage });
}

async function main() {
  const root = fileURLToPath(new URL('..', import.meta.url));
  const exit = (code: number): never => process.exit(code);
  let parsed: ReturnType<typeof parseProbeArgs>;
  try { parsed = parseProbeArgs(process.argv.slice(2)); } catch (e) { console.error(sanitizeMessage(e)); return exit(e instanceof ProbeRefusal ? 2 : 1); }
  if (parsed.help) { console.log(USAGE); return exit(0); }
  const { config, json } = parsed;
  if (json !== undefined) {
    try { checkOutputTarget(json); } catch (e) { console.error(sanitizeMessage(e)); return exit(e instanceof ProbeRefusal ? 2 : 1); }
  }

  const pkg = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8')) as { name: string; version: string; devDependencies: Record<string, string> };
  let installedWebgpu: string | null = null;
  try { installedWebgpu = (JSON.parse(readFileSync(new URL('../node_modules/webgpu/package.json', import.meta.url), 'utf8')) as { version?: string }).version ?? null; } catch { }
  const source = { package: { name: pkg.name, version: pkg.version }, git: gitProvenance(root),
    declaredDependencies: Object.fromEntries(['three', 'typescript', 'webgpu'].map(k => [k, pkg.devDependencies[k] ?? null])) };
  const environment: Record<string, unknown> = { runtime: process.version, platform: platform(), osRelease: release(), arch: arch(), cpu: cpus()[0]?.model ?? null,
    backend: 'Node + Dawn (webgpu binding); no browser, no rendering', webgpu: installedWebgpu };

  const emit = async (report: ProbeReport) => {
    const text = JSON.stringify(report, null, 2) + '\n';
    if (json !== undefined) { writeFileSync(json, text, { flag: 'wx' }); console.error('Saved report (new file; never overwritten)'); }
    else await new Promise<void>((resolve, reject) => { process.stdout.write(text, error => error ? reject(error) : resolve()); });
  };

  const keep: unknown[] = [];
  (globalThis as { __worldDeterminismDawn?: unknown }).__worldDeterminismDawn = keep;
  const gpuErrors: string[] = [];
  let device: GPUDevice | undefined, code = 0, report: ProbeReport | undefined;
  const teardownErrors: string[] = [];
  try {
    const refuse = async (reason: string, record: AdapterRecord | null) => {
      await emit(refusedReport(reason, { source, environment: { ...environment, adapter: record }, config, now: new Date() }));
      console.error(`Refused: ${reason}`); return exit(3);
    };
    let create: (typeof import('webgpu'))['create'], globals: (typeof import('webgpu'))['globals'];
    try { ({ create, globals } = await import('webgpu')); } catch { return await refuse('The webgpu (Dawn) package could not be loaded: nothing ran', null); }
    Object.assign(globalThis, globals);
    const gpu = create([]); keep.push(gpu);
    const adapter = await gpu.requestAdapter();
    if (!adapter) return await refuse('No WebGPU adapter available: nothing ran', null);
    keep.push(adapter);
    const assessment = assessAdapter((adapter as { info?: unknown }).info, (adapter as { isFallbackAdapter?: unknown }).isFallbackAdapter);
    if (!assessment.ok) return await refuse(`${assessment.reason}: nothing ran`, assessment.record);
    const requiredLimits = { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize,
      maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage };
    device = await adapter.requestDevice({ requiredLimits });
    keep.push(device);
    const d = device;
    d.addEventListener('uncapturederror', e => gpuErrors.push(e.error.message));
    void d.lost.then(info => { if (info.reason !== 'destroyed') gpuErrors.push(`Device lost: ${info.message}`); });
    environment.adapter = assessment.record;
    environment.requiredFeatures = [];
    environment.requiredLimits = requiredLimits;

    const make = await worldFactory(d);
    const host: ProbeHost = {
      createWorld: setup => make(setup),
      settle: () => d.queue.onSubmittedWorkDone(),
      check: () => { if (gpuErrors.length) throw new Error(`GPU error: ${gpuErrors[0]}`); },
      yieldTurn: () => new Promise<void>(resolve => setImmediate(resolve)),
      now: () => new Date(),
    };
    report = await runWorldDeterminism(config satisfies ProbeConfig, host, { source, environment });
  } catch (e) {
    console.error(sanitizeMessage(e));
    code = e instanceof ProbeRefusal ? (e.code === 'gpu' ? 3 : 2) : 1;
  } finally {
    if (device) {
      try { await device.queue.onSubmittedWorkDone(); } catch (e) { teardownErrors.push(`Device drain failed: ${sanitizeMessage(e)}`); }
      try { device.destroy(); await device.lost; } catch (e) { teardownErrors.push(`Device cleanup failed: ${sanitizeMessage(e)}`); }
    }
  }
  if (report) {
    report = finalizeProbeReport(report, gpuErrors, teardownErrors);
    try { await emit(report); } catch (e) { console.error(`Report output failed: ${sanitizeMessage(e)}`); return exit(1); }
    if (report.error) console.error(`Probe failed in ${report.error.phase}${report.error.run === null ? '' : ` (run ${report.error.run})`}: ${report.error.message}`);
    else console.error(report.verdict);
    code = report.status === 'failed' ? 1 : report.status === 'mismatch' ? 4 : 0;
  } else if (teardownErrors.length) {
    teardownErrors.forEach(e => console.error(e));
    code ||= 1;
  }
  return exit(code);
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) await main();
