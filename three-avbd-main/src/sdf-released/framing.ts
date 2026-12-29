export class FramingPolicy {
  #framed: number | null = null;

  needsFraming(scene: number): boolean { return this.#framed !== scene; }

  markFramed(scene: number): void { this.#framed = scene; }
}
