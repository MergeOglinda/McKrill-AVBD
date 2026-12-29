import { recommendedLimits } from '../src/lib/index.ts';

export async function runHeadless(example: (device: GPUDevice) => Promise<unknown>) {
  const output = document.getElementById('output')!;
  try {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error('WebGPU is unavailable in this browser.');
    const device = await adapter.requestDevice({ requiredLimits: await recommendedLimits() });
    try {
      const started = performance.now();
      const result = await example(device);
      output.textContent = `Finished in ${(performance.now() - started).toFixed(0)} ms\n\n${JSON.stringify(result, null, 2)}`;
    } finally {
      device.destroy();
    }
  } catch (error) {
    output.textContent = `Failed: ${String(error)}`;
    console.error(error);
  }
}
