import { create, globals } from 'webgpu';

Object.assign(globalThis, globals);

export const { device, skip } = await (async (): Promise<{ device: GPUDevice | null; skip: string | false }> => {
  if (process.env.GPU_TESTS_SKIP) return { device: null, skip: 'GPU_TESTS_SKIP is set' };
  try {
    const gpu = create([]);
    const adapter = await gpu.requestAdapter();
    if (!adapter) return { device: null, skip: 'no WebGPU adapter available' };
    const requiredFeatures = (['timestamp-query'] as GPUFeatureName[]).filter((f) => adapter.features.has(f));
    const requiredLimits = {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
      maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage,
    };
    const device = await adapter.requestDevice({ requiredFeatures, requiredLimits });
    (globalThis as { __dawn?: unknown }).__dawn = [gpu, adapter, device];
    device.onuncapturederror = (e) => console.error(e.error.message);
    return { device, skip: false };
  } catch (e) {
    return { device: null, skip: `WebGPU unavailable: ${e instanceof Error ? e.message : String(e)}` };
  }
})();
