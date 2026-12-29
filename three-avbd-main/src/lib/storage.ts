import type * as THREE from 'three/webgpu';

export function releaseStorageAttribute(renderer: THREE.WebGPURenderer, attribute: THREE.StorageInstancedBufferAttribute): void {
  attribute.dispose();
  const bridge = renderer as unknown as {
    _attributes: { delete(attribute: THREE.BufferAttribute): unknown };
    backend: {
      has(attribute: THREE.BufferAttribute): boolean;
      get(attribute: THREE.BufferAttribute): { buffer?: GPUBuffer };
      destroyAttribute(attribute: THREE.BufferAttribute): void;
    };
  };
  bridge._attributes.delete(attribute);
  if (bridge.backend.has(attribute) && bridge.backend.get(attribute).buffer) bridge.backend.destroyAttribute(attribute);
}
