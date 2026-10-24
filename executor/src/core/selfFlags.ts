/**
 * Tri-state self flags: `true`, `false`, or `null` when the underlying value is
 * unknown. 1.21.6 does not always expose self state (for example `onFire`), so
 * folding unknown into `false` is not allowed: callers record `null` instead.
 */
export class SelfFlags {
  private readonly flags = new Map<string, boolean | null>();

  set(name: string, value: boolean | null): void {
    if (typeof name !== 'string' || name.length === 0) {
      throw new TypeError('SelfFlags.set: flag name must be a non-empty string');
    }
    if (value !== true && value !== false && value !== null) {
      throw new TypeError('SelfFlags.set: value must be true, false or null');
    }
    this.flags.set(name, value);
  }

  /** Known value, or null when never set / recorded as unknown. */
  get(name: string): boolean | null {
    return this.flags.get(name) ?? null;
  }

  /** True when the flag was explicitly recorded (including `null`). */
  has(name: string): boolean {
    return this.flags.has(name);
  }

  snapshot(): Record<string, boolean | null> {
    const out: Record<string, boolean | null> = {};
    for (const [name, value] of this.flags) out[name] = value;
    return out;
  }

  clear(): void {
    this.flags.clear();
  }
}
