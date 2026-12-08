/**
 * Daily-rotated JSONL decision & companion-event trace writer (Stage 0).
 *
 * Records trusted chat routing, host timeline/change signals, proactive
 * decisions, task outcomes and player interrupts into `var/traces/YYYY-MM-DD.jsonl`
 * so real companion sessions can be replayed and tuned offline.
 *
 * Design rules:
 *  - never throws or blocks the body loop; I/O errors are counted (`dropped`);
 *  - captures compact observation summaries (never raw full dumps);
 *  - supports in-memory / disabled mode for tests.
 */
import { appendFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import type { Observation, TaskResult } from './types.js';

export type TraceKind =
  | 'chat_route'
  | 'host_signal'
  | 'proactive_decision'
  | 'task_end'
  | 'plan_event'
  | 'host_feedback';

export interface CompactTraceState {
  pos: [number, number, number];
  health: number;
  food: number;
  timeOfDay?: number;
  dayPhase?: string;
  inventory: Record<string, number>;
  hostPresent: boolean;
  hostDistance?: number;
  hostActivity?: string;
  hostTimeline?: string[];
}

export interface TraceRecord {
  ts: string;
  kind: TraceKind;
  sessionId: string;
  intentRevision: number;
  text?: string;
  router?: string;
  trigger?: string;
  jev?: {
    route: string;
    confidence: number;
    probabilities?: Record<string, number>;
  };
  state?: CompactTraceState;
  decision?: Record<string, unknown>;
  outcome?: {
    status: string;
    effectState?: string;
    durationMs?: number;
    reason?: string;
  };
  feedback?: {
    interruptedByHost?: boolean;
    hostFollowUp?: string;
    accepted?: boolean;
  };
  extra?: Record<string, unknown>;
}

export interface DecisionTraceOptions {
  /** Directory where `YYYY-MM-DD.jsonl` files are written. Omit to run memory-only. */
  dir?: string | null;
  /** Disable all recording when false. Defaults to true. */
  enabled?: boolean;
  /** Keep up to N recent entries in memory for quick inspection/tests. */
  memoryLimit?: number;
  now?: () => Date;
  log?: (message: string, extra?: Record<string, unknown>) => void;
}

const DEFAULT_MEMORY_LIMIT = 200;

function round1(value: number): number {
  return Number.isFinite(value) ? Math.round(value * 10) / 10 : 0;
}

function formatDateYmd(date: Date): string {
  const year = date.getUTCFullYear();
  const month = String(date.getUTCMonth() + 1).padStart(2, '0');
  const day = String(date.getUTCDate()).padStart(2, '0');
  return `${year}-${month}-${day}`;
}

/** Compresses a live Observation into a small, deterministic trace snapshot. */
export function compactObservationForTrace(obs: Observation | null | undefined): CompactTraceState | undefined {
  if (!obs) return undefined;
  const inv: Record<string, number> = {};
  for (const stack of obs.inventory ?? []) {
    if (!stack?.name) continue;
    inv[stack.name] = (inv[stack.name] ?? 0) + (Number.isFinite(stack.count) ? stack.count : 0);
  }
  const state: CompactTraceState = {
    pos: [round1(obs.bot.position.x), round1(obs.bot.position.y), round1(obs.bot.position.z)],
    health: round1(obs.bot.health),
    food: round1(obs.bot.food),
    inventory: inv,
    hostPresent: Boolean(obs.host?.present),
  };
  if (obs.world?.timeOfDay !== undefined) state.timeOfDay = obs.world.timeOfDay;
  if (obs.world?.dayPhase) state.dayPhase = obs.world.dayPhase;
  if (obs.host?.distance !== undefined) state.hostDistance = round1(obs.host.distance);
  if (obs.host?.activity) state.hostActivity = obs.host.activity;
  if (obs.host?.timeline && obs.host.timeline.length > 0) {
    state.hostTimeline = obs.host.timeline.slice(-8);
  }
  return state;
}

/** Converts a terminal TaskResult into a trace outcome object. */
export function outcomeFromTaskResult(result: TaskResult): NonNullable<TraceRecord['outcome']> {
  return {
    status: result.status,
    ...(result.effectState ? { effectState: result.effectState } : {}),
    durationMs: result.durationMs,
    ...(result.reason ? { reason: result.reason } : {}),
  };
}

export class DecisionTrace {
  private readonly dir: string | null;
  private readonly enabled: boolean;
  private readonly memoryLimit: number;
  private readonly now: () => Date;
  private readonly log?: DecisionTraceOptions['log'];
  private readonly buffer: TraceRecord[] = [];
  private dirReady = false;
  private writtenCount = 0;
  private droppedCount = 0;

  constructor(opts: DecisionTraceOptions = {}) {
    this.dir = typeof opts.dir === 'string' && opts.dir.trim().length > 0 ? opts.dir.trim() : null;
    this.enabled = opts.enabled ?? true;
    this.memoryLimit =
      typeof opts.memoryLimit === 'number' && Number.isFinite(opts.memoryLimit) && opts.memoryLimit >= 0
        ? Math.floor(opts.memoryLimit)
        : DEFAULT_MEMORY_LIMIT;
    this.now = opts.now ?? (() => new Date());
    this.log = opts.log;
  }

  record(input: Omit<TraceRecord, 'ts'> & { ts?: string }): TraceRecord | null {
    if (!this.enabled) return null;
    const nowDate = this.now();
    const entry: TraceRecord = {
      ...input,
      ts: input.ts ?? nowDate.toISOString(),
    };
    if (this.memoryLimit > 0) {
      this.buffer.push(entry);
      while (this.buffer.length > this.memoryLimit) this.buffer.shift();
    }
    if (this.dir) {
      try {
        if (!this.dirReady) {
          mkdirSync(this.dir, { recursive: true });
          this.dirReady = true;
        }
        const filePath = join(this.dir, `${formatDateYmd(nowDate)}.jsonl`);
        appendFileSync(filePath, `${JSON.stringify(entry)}\n`, 'utf8');
        this.writtenCount += 1;
      } catch (err) {
        this.droppedCount += 1;
        this.log?.('decision trace write failed', {
          error: err instanceof Error ? err.message : String(err),
        });
      }
    } else {
      this.writtenCount += 1;
    }
    return entry;
  }

  recent(limit = this.memoryLimit): TraceRecord[] {
    if (limit <= 0) return [];
    return this.buffer.slice(Math.max(0, this.buffer.length - limit));
  }

  stats(): { written: number; dropped: number; buffered: number } {
    return {
      written: this.writtenCount,
      dropped: this.droppedCount,
      buffered: this.buffer.length,
    };
  }
}
