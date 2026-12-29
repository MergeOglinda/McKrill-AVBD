import { DisposableScope } from './interlocking-rapier-lifecycle.ts';

interface RendererLike { readonly initialized: boolean; readonly domElement: { remove(): void }; dispose(): unknown }

export function requireWebGpu() {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable. Use a hardware WebGPU browser on localhost or HTTPS.');
}

export function releaseRenderer(renderer: RendererLike) {
  renderer.domElement.remove();
  return renderer.initialized ? renderer.dispose() : undefined;
}

interface LoopHost { setAnimationLoop(callback: ((time: number) => void) | null): unknown }

export function startExample(status: HTMLElement) {
  const scope = new DisposableScope(error => console.error('Cleanup after failed startup:', error));
  const stop = async (error: unknown) => {
    if (scope.disposed) { console.error('Ignored after the example stopped:', error); return; }
    console.error(error);
    status.setAttribute('role', 'alert');
    status.textContent = `Stopped: ${error instanceof Error ? error.message : String(error)}. The simulation is no longer running; reload the page to restart.`;
    for (const cleanup of await scope.dispose()) console.error('Cleanup after runtime failure:', cleanup);
  };
  return {
    get stopped() { return scope.disposed; },
    own<T>(resource: T, release: (resource: T) => unknown): T {
      scope.add(() => release(resource));
      return resource;
    },
    async fail(error: unknown) {
      console.error(error);
      status.setAttribute('role', 'alert');
      status.textContent = `Could not start: ${error instanceof Error ? error.message : String(error)}`;
      for (const cleanup of await scope.dispose()) console.error('Cleanup after failed startup:', cleanup);
    },
    async animate(renderer: LoopHost, frame: (time: number) => void) {
      await renderer.setAnimationLoop(time => {
        if (scope.disposed) return;
        try { frame(time); } catch (error) { void stop(error); }
      });
      scope.add(() => renderer.setAnimationLoop(null));
    },
    guard(pending: PromiseLike<unknown>) {
      pending.then(undefined, error => { void stop(error); });
    },
  };
}
