/**
 * In-process telemetry with per-kind detail caps (spec sections 4.4 and 6.3).
 *
 * Every event is stamped with the run id and the live session id. At most
 * `maxPerKind` details are retained per kind; once a kind is full the detail is
 * dropped, a per-kind drop counter is bumped, and an explicit `event:dropped`
 * event is recorded so nobody mistakes a missing detail for "nothing happened".
 * `event:dropped` is itself capped (and silently counted when full) so the drop
 * report can never recurse forever.
 */
import type { TelemetryEvent, TelemetryOptions, TelemetrySink } from './types.js';

export const DEFAULT_MAX_PER_KIND = 5000;
export const DROPPED_KIND = 'event:dropped';

export class Telemetry implements TelemetrySink {
  private readonly runId: string;
  private readonly maxPerKind: number;
  private readonly sessionIdOf: () => string;
  private readonly byKind = new Map<string, TelemetryEvent[]>();
  private readonly all: TelemetryEvent[] = [];
  private readonly countsByKind = new Map<string, number>();
  private readonly droppedByKind = new Map<string, number>();

  constructor(opts: TelemetryOptions) {
    this.runId = typeof opts.runId === 'string' ? opts.runId : '';
    this.sessionIdOf = typeof opts.sessionId === 'function' ? opts.sessionId : () => '';
    const cap = opts.maxPerKind ?? DEFAULT_MAX_PER_KIND;
    this.maxPerKind = Number.isInteger(cap) && cap > 0 ? cap : DEFAULT_MAX_PER_KIND;
  }

  private session(): string {
    try {
      const value = this.sessionIdOf();
      return typeof value === 'string' ? value : '';
    } catch {
      return '';
    }
  }

  mark(kind: string, data?: Record<string, unknown>): void {
    if (typeof kind !== 'string' || kind.length === 0) return;
    const list = this.byKind.get(kind) ?? [];
    if (list.length >= this.maxPerKind) {
      this.droppedByKind.set(kind, (this.droppedByKind.get(kind) ?? 0) + 1);
      this.recordDropNotice(kind);
      return;
    }
    this.store(kind, list, data);
  }

  private store(kind: string, list: TelemetryEvent[], data?: Record<string, unknown>): void {
    const event: TelemetryEvent = {
      kind,
      ts: Date.now(),
      runId: this.runId,
      sessionId: this.session(),
    };
    if (data !== undefined) event.data = { ...data };
    list.push(event);
    this.byKind.set(kind, list);
    this.all.push(event);
    this.countsByKind.set(kind, (this.countsByKind.get(kind) ?? 0) + 1);
  }

  private recordDropNotice(droppedKind: string): void {
    const list = this.byKind.get(DROPPED_KIND) ?? [];
    if (list.length >= this.maxPerKind) {
      this.droppedByKind.set(DROPPED_KIND, (this.droppedByKind.get(DROPPED_KIND) ?? 0) + 1);
      return;
    }
    this.store(DROPPED_KIND, list, {
      kind: droppedKind,
      dropped: this.droppedByKind.get(droppedKind) ?? 0,
      limit: this.maxPerKind,
    });
  }

  /** Details for one kind (insertion order), or every event when omitted. */
  events(kind?: string): TelemetryEvent[] {
    if (kind !== undefined) return [...(this.byKind.get(kind) ?? [])];
    return [...this.all];
  }

  /** Accepted detail count per kind (dropped details are counted separately). */
  counts(): Record<string, number> {
    const out: Record<string, number> = {};
    for (const [kind, count] of this.countsByKind) out[kind] = count;
    return out;
  }

  dropped(kind: string): number {
    return this.droppedByKind.get(kind) ?? 0;
  }
}
