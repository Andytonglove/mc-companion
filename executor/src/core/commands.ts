/**
 * Trusted command log (spec sections 5.3, 6.1-6.3).
 *
 * The chat router appends `control`/`chat`/`query` records. The planner long-polls
 * this log, claims exactly one command per `requestId`, then acks it. `chat` and
 * `query` commands are read-only: a claim may succeed (the planner can use the
 * text as context) but `isClaimAuthoritativeForPlan` returns false so the plan
 * layer must refuse to authorise a body plan from them.
 *
 * Capacity is 1000 records; the oldest records roll off and `page()` reports
 * `gap: true` so a consumer never mistakes a lost history for "no commands".
 */
import type {
  CommandKind,
  CommandPage,
  CommandRecord,
  CommandStatus,
} from './types.js';

export const DEFAULT_COMMAND_CAPACITY = 1000;
export const MAX_ACK_DETAIL = 1000;

export interface CommandLogOptions {
  capacity?: number;
  now?: () => number;
  /** Optional live identity getters (usually wired to the scheduler). */
  sessionId?: () => string;
  intentRevision?: () => number;
}

export interface CommandAppendInput {
  kind: CommandKind;
  text: string;
  from: string;
  sessionId: string;
  intentRevision: number;
  handledByRule?: boolean;
}

export interface ClaimRequest {
  requestId: string;
  sessionId: string;
  intentRevision: number;
}

export interface ClaimOutcome {
  ok: boolean;
  duplicate: boolean;
  command?: CommandRecord;
  /** Mirrors `command.kind` so callers can refuse non-control claims. */
  kind?: CommandKind;
  code?: 'unknown' | 'conflict' | 'stale' | 'not_claimable';
  reasons: string[];
}

export interface AckRequest {
  requestId: string;
  sessionId: string;
  intentRevision: number;
  status: 'no_plan' | 'failed' | 'done';
  detail?: string;
}

export interface AckOutcome {
  ok: boolean;
  duplicate: boolean;
  command?: CommandRecord;
  code?: string;
  reasons: string[];
}

interface Waiter {
  after: number;
  pendingOnly: boolean;
  resolve: (page: CommandPage) => void;
  timer?: ReturnType<typeof setTimeout>;
}

interface AckInfo {
  requestId: string;
  status: AckRequest['status'];
  detail: string;
}

const KINDS: readonly CommandKind[] = ['control', 'chat', 'query'];
const ACK_STATUSES: readonly AckRequest['status'][] = ['no_plan', 'failed', 'done'];

function cloneRecord(record: CommandRecord): CommandRecord {
  return { ...record };
}

function trimDetail(detail: string | undefined): string | undefined {
  if (typeof detail !== 'string') return undefined;
  const text = detail.trim();
  return text.length > 0 ? text : undefined;
}

/**
 * True only for a claimed control command. `chat`/`query` commands can be
 * claimed for context but must never authorise a body plan.
 */
export function isClaimAuthoritativeForPlan(command: CommandRecord | null | undefined): boolean {
  return command != null && command.kind === 'control';
}

export class CommandLog {
  private readonly capacity: number;
  private readonly now: () => number;
  private readonly sessionIdOf?: () => string;
  private readonly intentRevisionOf?: () => number;
  private readonly records: CommandRecord[] = [];
  private readonly waiters: Waiter[] = [];
  private readonly acks = new Map<number, AckInfo>();
  private nextId = 1;
  /** Highest command id that rolled off the log; used for gap detection. */
  private gapFloor = 0;
  private liveSessionId = '';
  private liveIntentRevision = 0;
  private hasRecordedIdentity = false;

  constructor(opts: CommandLogOptions = {}) {
    this.capacity =
      Number.isInteger(opts.capacity) && (opts.capacity as number) > 0
        ? (opts.capacity as number)
        : DEFAULT_COMMAND_CAPACITY;
    this.now = opts.now ?? Date.now;
    this.sessionIdOf = opts.sessionId;
    this.intentRevisionOf = opts.intentRevision;
  }

  append(input: CommandAppendInput): CommandRecord {
    if (!input || typeof input !== 'object') throw new TypeError('CommandLog.append: input object required');
    if (!KINDS.includes(input.kind)) throw new TypeError(`CommandLog.append: invalid kind ${String(input.kind)}`);
    if (typeof input.text !== 'string') throw new TypeError('CommandLog.append: text must be a string');
    if (typeof input.from !== 'string' || input.from.length === 0) {
      throw new TypeError('CommandLog.append: from must be a non-empty string');
    }
    if (typeof input.sessionId !== 'string' || input.sessionId.length === 0) {
      throw new TypeError('CommandLog.append: sessionId must be a non-empty string');
    }
    if (!Number.isInteger(input.intentRevision) || input.intentRevision < 0) {
      throw new TypeError('CommandLog.append: intentRevision must be a non-negative integer');
    }

    const ts = this.now();
    const record: CommandRecord = {
      id: this.nextId++,
      kind: input.kind,
      text: input.text,
      from: input.from,
      sessionId: input.sessionId,
      intentRevision: input.intentRevision,
      createdAt: ts,
      status: 'pending',
    };
    if (input.handledByRule === true) {
      // A rule already acted on the command: it must never be claimed again.
      record.handledByRule = true;
      record.status = 'done';
      record.finishedAt = ts;
    }
    this.records.push(record);
    this.liveSessionId = input.sessionId;
    this.liveIntentRevision = input.intentRevision;
    this.hasRecordedIdentity = true;

    while (this.records.length > this.capacity) {
      const dropped = this.records.shift();
      if (dropped) this.gapFloor = dropped.id;
    }

    this.wakeWaiters();
    return cloneRecord(record);
  }

  async page(opts: { after: number; waitMs: number; pending?: boolean }): Promise<CommandPage> {
    const after = this.validateCursor(opts?.after);
    const waitMs = this.validateWaitMs(opts?.waitMs);
    const pendingOnly = opts?.pending === true;

    const immediate = this.buildPage(after, pendingOnly);
    if (immediate.commands.length > 0 || waitMs <= 0) return immediate;

    return new Promise<CommandPage>((resolve) => {
      const waiter: Waiter = {
        after,
        pendingOnly,
        resolve: (page) => {
          if (waiter.timer) clearTimeout(waiter.timer);
          resolve(page);
        },
      };
      this.waiters.push(waiter);
      if (waitMs > 0) {
        waiter.timer = setTimeout(() => {
          const index = this.waiters.indexOf(waiter);
          if (index >= 0) this.waiters.splice(index, 1);
          resolve(this.buildPage(after, pendingOnly));
        }, waitMs);
      }
    });
  }

  claim(commandId: number, req: ClaimRequest): ClaimOutcome {
    const record = this.findById(commandId);
    if (!record) {
      return { ok: false, duplicate: false, code: 'unknown', reasons: [`unknown command ${commandId}`] };
    }
    const stale = this.staleReason(req, record);
    if (stale) {
      return { ok: false, duplicate: false, code: 'stale', kind: record.kind, reasons: [stale] };
    }
    if (record.requestId !== undefined) {
      if (record.requestId === req.requestId) {
        return { ok: true, duplicate: true, command: cloneRecord(record), kind: record.kind, reasons: [] };
      }
      return {
        ok: false,
        duplicate: false,
        code: 'conflict',
        kind: record.kind,
        reasons: [`command ${commandId} already claimed by ${record.requestId}`],
      };
    }
    if (record.status !== 'pending') {
      return {
        ok: false,
        duplicate: false,
        code: 'not_claimable',
        kind: record.kind,
        reasons: [`command ${commandId} status ${record.status} cannot be claimed`],
      };
    }
    record.status = 'claimed';
    record.requestId = req.requestId;
    record.claimedAt = this.now();
    return { ok: true, duplicate: false, command: cloneRecord(record), kind: record.kind, reasons: [] };
  }

  ack(commandId: number, req: AckRequest): AckOutcome {
    if (!ACK_STATUSES.includes(req?.status)) {
      return { ok: false, duplicate: false, code: 'invalid', reasons: [`invalid ack status ${String(req?.status)}`] };
    }
    const detail = trimDetail(req.detail);
    if (detail !== undefined && detail.length > MAX_ACK_DETAIL) {
      return {
        ok: false,
        duplicate: false,
        code: 'invalid',
        reasons: [`detail exceeds ${MAX_ACK_DETAIL} characters`],
      };
    }
    const record = this.findById(commandId);
    if (!record) {
      return { ok: false, duplicate: false, code: 'unknown', reasons: [`unknown command ${commandId}`] };
    }
    const stale = this.staleReason(req, record);
    if (stale) return { ok: false, duplicate: false, code: 'stale', reasons: [stale] };

    const prior = this.acks.get(commandId);
    if (prior) {
      if (prior.requestId === req.requestId && prior.status === req.status && (prior.detail || '') === (detail ?? '')) {
        return { ok: true, duplicate: true, command: cloneRecord(record), reasons: [] };
      }
      return {
        ok: false,
        duplicate: false,
        code: 'conflict',
        reasons: [`command ${commandId} was already acked with different content`],
      };
    }

    if (record.requestId !== req.requestId) {
      return {
        ok: false,
        duplicate: false,
        code: record.requestId === undefined ? 'not_claimable' : 'conflict',
        reasons: [
          record.requestId === undefined
            ? `command ${commandId} has not been claimed`
            : `command ${commandId} is claimed by ${record.requestId}`,
        ],
      };
    }
    if (record.status === 'done' || record.status === 'failed') {
      return {
        ok: false,
        duplicate: false,
        code: 'conflict',
        reasons: [`command ${commandId} already finished as ${record.status}`],
      };
    }

    const terminal: CommandStatus = req.status === 'failed' ? 'failed' : 'done';
    record.status = terminal;
    record.finishedAt = this.now();
    if (detail !== undefined) record.detail = detail;
    this.acks.set(commandId, { requestId: req.requestId, status: req.status, detail: detail ?? '' });
    return { ok: true, duplicate: false, command: cloneRecord(record), reasons: [] };
  }

  markDone(commandId: number, detail?: string): void {
    this.markTerminal(commandId, 'done', detail);
  }

  markFailed(commandId: number, detail?: string): void {
    this.markTerminal(commandId, 'failed', detail);
  }

  get(commandId: number): CommandRecord | null {
    const record = this.findById(commandId);
    return record ? cloneRecord(record) : null;
  }

  /** Live identity for pages; can be overridden by the setters below. */
  noteIdentity(sessionId: string, intentRevision: number): void {
    if (typeof sessionId === 'string') this.liveSessionId = sessionId;
    if (Number.isInteger(intentRevision) && intentRevision >= 0) this.liveIntentRevision = intentRevision;
    this.hasRecordedIdentity = true;
  }

  size(): number {
    return this.records.length;
  }

  private markTerminal(commandId: number, status: CommandStatus, detail?: string): void {
    const record = this.findById(commandId);
    if (!record) return;
    if (record.status === 'done' || record.status === 'failed') return;
    record.status = status;
    record.finishedAt = this.now();
    const text = trimDetail(detail);
    if (text !== undefined) record.detail = text.slice(0, MAX_ACK_DETAIL);
  }

  private findById(commandId: number): CommandRecord | undefined {
    if (!Number.isInteger(commandId) || commandId < 1) return undefined;
    // The log is ordered by id and small (<= capacity), a scan is fine and keeps
    // rolling-window bookkeeping in one place.
    for (const record of this.records) {
      if (record.id === commandId) return record;
    }
    return undefined;
  }

  private staleReason(req: { sessionId: string; intentRevision: number }, record: CommandRecord): string | null {
    if (req.sessionId !== record.sessionId) {
      return `stale session: command belongs to ${record.sessionId}, request has ${String(req.sessionId)}`;
    }
    if (req.intentRevision !== record.intentRevision) {
      return `stale intent revision: command belongs to ${record.intentRevision}, request has ${String(req.intentRevision)}`;
    }
    const liveSession = this.sessionIdOf ? this.sessionIdOf() : this.hasRecordedIdentity ? this.liveSessionId : undefined;
    if (liveSession !== undefined && liveSession.length > 0 && req.sessionId !== liveSession) {
      return `stale session: live session is ${liveSession}`;
    }
    const liveIntent = this.intentRevisionOf
      ? this.intentRevisionOf()
      : this.hasRecordedIdentity
        ? this.liveIntentRevision
        : undefined;
    if (liveIntent !== undefined && req.intentRevision !== liveIntent) {
      return `stale intent revision: live revision is ${liveIntent}`;
    }
    return null;
  }

  private buildPage(after: number, pendingOnly: boolean): CommandPage {
    const lastId = this.nextId - 1;
    let gap = after < this.gapFloor;
    let effective = after;
    if (after > lastId) {
      // A cursor from a previous process (or ahead of the log) can never be
      // satisfied; report the loss and resume from the current tail.
      gap = true;
      effective = lastId;
    }
    const scanned = this.records.filter((record) => record.id > effective);
    const selected = pendingOnly
      ? scanned.filter((record) => record.status === 'pending' || record.status === 'claimed')
      : scanned;
    const lastScanned = scanned.length > 0 ? scanned[scanned.length - 1] : undefined;
    const nextCursor = lastScanned ? lastScanned.id : effective;
    const sessionId = this.sessionIdOf ? this.sessionIdOf() : this.liveSessionId;
    const intentRevision = this.intentRevisionOf ? this.intentRevisionOf() : this.liveIntentRevision;
    return {
      commands: selected.map(cloneRecord),
      nextCursor,
      gap,
      sessionId,
      intentRevision,
    };
  }

  private wakeWaiters(): void {
    if (this.waiters.length === 0) return;
    const pending = this.waiters.splice(0, this.waiters.length);
    for (const waiter of pending) {
      if (waiter.timer) clearTimeout(waiter.timer);
      waiter.resolve(this.buildPage(waiter.after, waiter.pendingOnly));
    }
  }

  private validateCursor(after: unknown): number {
    if (typeof after !== 'number' || !Number.isInteger(after) || after < 0) {
      throw new TypeError('CommandLog.page: after must be a non-negative integer');
    }
    return after;
  }

  private validateWaitMs(waitMs: unknown): number {
    if (typeof waitMs !== 'number' || !Number.isInteger(waitMs) || waitMs < 0 || waitMs > 1000) {
      throw new TypeError('CommandLog.page: waitMs must be an integer in 0..1000');
    }
    return waitMs;
  }
}
