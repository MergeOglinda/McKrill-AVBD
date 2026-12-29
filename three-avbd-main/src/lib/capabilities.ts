export interface DeviceCapabilities {
  readonly maxStorageBuffersPerShaderStage: number;
  readonly standardHullCollisions: boolean;
}

export function deviceCapabilities(device: { readonly limits: Pick<GPUSupportedLimits, 'maxStorageBuffersPerShaderStage'> }): Readonly<DeviceCapabilities> {
  const maxStorageBuffersPerShaderStage = device.limits.maxStorageBuffersPerShaderStage;
  return Object.freeze({ maxStorageBuffersPerShaderStage, standardHullCollisions: maxStorageBuffersPerShaderStage >= 9 });
}

export interface WorldCapabilities extends DeviceCapabilities {
  readonly bodyActivation: boolean;
  readonly bodyReset: boolean;
  readonly bodyPooling: boolean;
  readonly nativeSleeping: false;
  readonly lifecycleAbi: 1;
  readonly backend: 'standard' | 'sdf' | 'custom';
  readonly hullCollisions: 'native' | 'box-fallback' | 'explicit-sdf-field' | 'unknown';
  readonly boxes: boolean;
  readonly spheres: boolean;
  readonly sdfFields: boolean;
  readonly capsules: false;
  readonly compounds: false;
  readonly sensors: boolean;
  readonly gravityScale: boolean;
  readonly damping: boolean;
}

export function worldCapabilities(device: DeviceCapabilities, backend: WorldCapabilities['backend'], hulls: boolean, customShaders = false, fixedStorage = false, bodyAux = !customShaders, nativeSensors = !customShaders): Readonly<WorldCapabilities> {
  return Object.freeze({ ...device, backend,
    bodyActivation: backend === 'standard' && !customShaders, bodyReset: backend === 'standard' && !customShaders,
    bodyPooling: fixedStorage && backend === 'standard' && !customShaders, nativeSleeping: false, lifecycleAbi: 1,
    hullCollisions: backend === 'sdf' ? 'explicit-sdf-field' : backend === 'custom' ? 'unknown' : hulls ? 'native' : 'box-fallback',
    boxes: backend !== 'custom', spheres: backend !== 'custom', sdfFields: backend === 'sdf',
    capsules: false, compounds: false, sensors: backend === 'standard' && !customShaders && nativeSensors,
    gravityScale: !customShaders && bodyAux,
    damping: !customShaders && bodyAux,
  });
}

export function checkRequiredHulls(device: DeviceCapabilities, requireHulls = false): void {
  if (requireHulls && !device.standardHullCollisions) {
    throw new Error('World.create: requireHulls needs maxStorageBuffersPerShaderStage >= 9 on the supplied GPUDevice; request that limit when creating the renderer/device');
  }
}
