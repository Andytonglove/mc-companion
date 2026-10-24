/**
 * Terminal-result ledger (spec section 6.3).
 *
 * - First write wins: a second `put` for the same task id never replaces the
 *   authoritative terminal result (late run/cancel resolutions cannot rewrite
 *   history).
 * - Result bodies expire after `resultTtlMs` (default 24h) but the *identity*
 *   is kept forever: an expired task still answers 410 ("identity known"), never
 *   404, and is never re-executed.
 * - Capacity is counted over identities (default 10000). When full, new work is
 *   rejected by throwing `LedgerCapacityError`; existing identities are never
 *   evicted to make room.
 */
import type { TaskResult } from './types.js';

export const DEFAULT_LEDGER_CAPACITY = 10_000;
export const DEFAULT_RESULT_TTL_MS = 24 * 60 * 60 * 1000;

export class LedgerCapacityError extends Error {
  readonly code = 'LEDGER_CAPACITY';

  constructor(message = 'task result ledger is at capacity') {
    super(message);
    this.name = 'LedgerCapacityError';
  }
}

export type LedgerLookupState = 'known' | 'expired' | 'unknown';

export interface LedgerLookup {
  state: LedgerLookupState;
  result?: TaskResult;
}

interface LedgerEntry {
  result: TaskResult;
  expiresAt: number;
}

function copyResult(result: TaskResult): TaskResult {
  const copy: TaskResult = { ...result };
  if (result.metrics) copy.metrics = { ...result.metrics };
  if (result.data) copy.data = { ...result.data };
  return copy;
}

export class TaskLedger {
  private readonly capacity: number;
  private readonly resultTtlMs: number;
  private readonly now: () => number;
  /** Every identity ever written; survives body expiry. */
  private readonly identities = new Set<string>();
  /** Result bodies, oldest first (insertion order is not required, Map preserves it). */
  private readonly bodies = new Map<string, LedgerEntry>();

  constructor(opts: { capacity?: number; resultTtlMs?: number; now?: () => number } = {}) {
    this.capacity =
      Number.isInteger(opts.capacity) && (opts.capacity as number) > 0
        ? (opts.capacity as number)
        : DEFAULT_LEDGER_CAPACITY;
    this.resultTtlMs =
      typeof opts.resultTtlMs === 'number' && Number.isFinite(opts.resultTtlMs) && opts.resultTtlMs > 0
        ? opts.resultTtlMs
        : DEFAULT_RESULT_TTL_MS;
    this.now = opts.now ?? Date.now;
  }

  /** Records a terminal result; the first write for a task id wins. */
  put(result: TaskResult): void {
    if (!result || typeof result !== 'object' || typeof result.taskId !== 'string' || result.taskId.length === 0) {
      throw new TypeError('TaskLedger.put: result.taskId must be a non-empty string');
    }
    const taskId = result.taskId;
    if (this.identities.has(taskId)) return;
    if (this.identities.size >= this.capacity) {
      throw new LedgerCapacityError(`task result ledger is full (${this.capacity} identities)`);
    }
    // Expiry cleanup runs when a terminal is written, not on every GET.
    this.pruneExpiredBodies();
    this.identities.add(taskId);
    this.bodies.set(taskId, { result: copyResult(result), expiresAt: this.now() + this.resultTtlMs });
  }

  get(taskId: string): TaskResult | null {
    const entry = this.bodies.get(taskId);
    if (!entry) return null;
    if (entry.expiresAt <= this.now()) return null;
    return copyResult(entry.result);
  }

  /** True when a live terminal body is available. */
  hasTerminal(taskId: string): boolean {
    return this.get(taskId) !== null;
  }

  /** True even after the body expired: the task id was executed by this process. */
  identityKnown(taskId: string): boolean {
    return this.identities.has(taskId);
  }

  lookup(taskId: string): LedgerLookup {
    if (!this.identities.has(taskId)) return { state: 'unknown' };
    const result = this.get(taskId);
    if (!result) return { state: 'expired' };
    return { state: 'known', result };
  }

  /** Number of known identities (capacity accounting). */
  size(): number {
    return this.identities.size;
  }

  /** Number of result bodies currently retained (expired bodies may still be counted). */
  bodyCount(): number {
    return this.bodies.size;
  }

  capacityLimit(): number {
    return this.capacity;
  }

  atCapacity(): boolean {
    return this.identities.size >= this.capacity;
  }

  private pruneExpiredBodies(): void {
    const now = this.now();
    for (const [taskId, entry] of this.bodies) {
      if (entry.expiresAt <= now) this.bodies.delete(taskId);
    }
  }
}
