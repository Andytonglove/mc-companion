/**
 * Numeric metrics for the executor.
 *
 * Three independent shapes share one snapshot:
 *  - counters (`increment`) used by the scheduler for submitted/succeeded/...;
 *  - observation samples (`observe`) used for latency percentiles;
 *  - outcome tallies (`recordOutcome`) used for success rates.
 *
 * Percentiles are nearest-rank and are computed from every recorded sample:
 * slow samples are never trimmed to make P95 look better. Success rates keep
 * failed/timeout/missing-action attempts in the denominator because those are
 * recorded as `ok = false` outcomes, not by dropping them.
 */

function assertName(name: string, method: string): void {
  if (typeof name !== 'string' || name.length === 0) {
    throw new TypeError(`${method}: metric name must be a non-empty string`);
  }
}

function finite(value: number, method: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new TypeError(`${method}: value must be a finite number`);
  }
  return value;
}

export class Metrics {
  private readonly counters = new Map<string, number>();
  private readonly samples = new Map<string, number[]>();
  private readonly outcomes = new Map<string, { success: number; total: number }>();

  increment(name: string, by = 1): void {
    assertName(name, 'increment');
    finite(by, 'increment');
    this.counters.set(name, (this.counters.get(name) ?? 0) + by);
  }

  /** Returns the current value of a counter (0 when never incremented). */
  count(name: string): number {
    return this.counters.get(name) ?? 0;
  }

  observe(name: string, value: number): void {
    assertName(name, 'observe');
    finite(value, 'observe');
    const list = this.samples.get(name);
    if (list) list.push(value);
    else this.samples.set(name, [value]);
  }

  /** Number of recorded samples for `name`. */
  sampleCount(name: string): number {
    return this.samples.get(name)?.length ?? 0;
  }

  /**
   * Records one attempt outcome. `ok = false` covers failures, timeouts and
   * missing-action samples alike; all of them stay in the denominator.
   */
  recordOutcome(name: string, ok: boolean): void {
    assertName(name, 'recordOutcome');
    const entry = this.outcomes.get(name) ?? { success: 0, total: 0 };
    entry.total += 1;
    if (ok) entry.success += 1;
    this.outcomes.set(name, entry);
  }

  /** Success rate in 0..1, or null when no outcome has been recorded. */
  successRate(name: string): number | null {
    const entry = this.outcomes.get(name);
    if (!entry || entry.total === 0) return null;
    return entry.success / entry.total;
  }

  /** Nearest-rank percentile (p in 0..100); null when there are no samples. */
  percentile(name: string, p: number): number | null {
    const values = this.samples.get(name);
    if (!values || values.length === 0) return null;
    if (typeof p !== 'number' || !Number.isFinite(p)) return null;
    const clamped = Math.min(100, Math.max(0, p));
    const sorted = [...values].sort((a, b) => a - b);
    const rank = Math.max(1, Math.ceil((clamped / 100) * sorted.length));
    const value = sorted[rank - 1];
    return value === undefined ? null : value;
  }

  /**
   * Flattens everything into `Record<string, number>`:
   *  - counters keep their own name;
   *  - each sample series contributes `name.count|min|max|mean|p50|p95`;
   *  - each outcome series contributes `name.total|success|successRate`.
   */
  snapshot(): Record<string, number> {
    const out: Record<string, number> = {};
    for (const [name, value] of this.counters) out[name] = value;
    for (const [name, values] of this.samples) {
      if (values.length === 0) continue;
      const sorted = [...values].sort((a, b) => a - b);
      const min = sorted[0] ?? 0;
      const max = sorted[sorted.length - 1] ?? 0;
      const sum = sorted.reduce((acc, v) => acc + v, 0);
      out[`${name}.count`] = sorted.length;
      out[`${name}.min`] = min;
      out[`${name}.max`] = max;
      out[`${name}.mean`] = sum / sorted.length;
      out[`${name}.p50`] = this.percentile(name, 50) ?? min;
      out[`${name}.p95`] = this.percentile(name, 95) ?? max;
    }
    for (const [name, entry] of this.outcomes) {
      out[`${name}.total`] = entry.total;
      out[`${name}.success`] = entry.success;
      out[`${name}.successRate`] = entry.total === 0 ? 0 : entry.success / entry.total;
    }
    return out;
  }

  reset(): void {
    this.counters.clear();
    this.samples.clear();
    this.outcomes.clear();
  }
}
